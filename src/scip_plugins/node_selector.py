"""
SCIP Node Selector Plugin using Learned Policy.

Implements a PySCIPOpt Nodesel subclass that uses the learned
pi_N policy for node selection during Branch-and-Bound.

This is the critical integration point: SCIP calls nodeselect()
at each node selection step, and we intercept it with our model.

Key SCIP Nodesel methods:
- nodeselect(): Called when SCIP needs to choose the next B&B node.
  Must return a dict with 'selnode' pointing to the chosen node.
- nodecomp(): Optional, for comparing two nodes' priorities.
"""

import numpy as np
import torch
import pyscipopt as scip

from .state_extractor import SCIPStateExtractor


class LearnedNodeSelector(scip.Nodesel):
    """
    SCIP node selector powered by a learned pi_N policy.

    This class inherits from PySCIPOpt's Nodesel base class,
    making it a proper SCIP plugin that gets called during B&B.

    During each node selection, it:
    1. Extracts the open-node frontier state (S^N)
    2. Feeds it through phi_N encoder and F_N predictor
    3. Scores open nodes via pi_N (successor-feature or MLP head)
    4. Returns the best-scored node to SCIP
    """

    def __init__(self,
                 model_dict=None,
                 device='cpu',
                 candidate_mode='topk_bound',
                 top_k: int = 50,
                 exploration_frac: float = 0.0,
                 random_seed: int = 0,
                 static_embeddings=None,
                 skip_rate: int = 0,
                 max_candidates: int = 200):
        """
        Parameters
        ----------
        model_dict : dict
            Trained models.
        device : str
            Inference device.
        candidate_mode : str
            How to filter large open-node sets.
        top_k : int
            Max candidates to score.
        exploration_frac : float
            Fraction of random exploration nodes.
        skip_rate : int
            Call learned model every K steps; use estimate ordering otherwise.
            0 = always call model. 5 = call every 5th step.
        max_candidates : int
            Maximum number of open nodes to even consider.
        """
        super().__init__()
        self.model_dict = model_dict or {}
        self.device = device
        self.candidate_mode = candidate_mode
        self.top_k = top_k
        self.exploration_frac = exploration_frac
        self.random_seed = random_seed
        self.skip_rate = skip_rate
        self.max_candidates = max_candidates

        self.extractor = SCIPStateExtractor()
        self.state_buffer = {}
        self.rng = np.random.RandomState(random_seed)
        self._precomputed_static = static_embeddings
        self._call_counter = 0
        self.model_calls = 0
        self.trivial_calls = 0
        self.skipped_calls = 0

        for key in ['static_encoder', 'node_encoder', 'F_N',
                     'node_policy', 'task_encoder']:
            m = self.model_dict.get(key)
            if m is not None:
                m.eval()

    def nodeinit(self):
        """Called when B&B starts. Initialize state buffer."""
        self.state_buffer = {}
        if self._precomputed_static is not None:
            self.state_buffer['static_n_vars'] = self._precomputed_static[0].shape[0]
            self.state_buffer['static_n_cons'] = self._precomputed_static[1].shape[0]
        self.rng = np.random.RandomState(self.random_seed)
        self._call_counter = 0
        self.model_calls = 0
        self.trivial_calls = 0
        self.skipped_calls = 0
        # Pre-computed embeddings are cached in state_buffer for _get_static_embeddings

    def nodeselect(self):
        """
        SCIP calls this to decide which open node to process next.

        This is THE key method — it replaces SCIP's default estimate-oriented
        node selection with our learned policy.

        With skip_rate > 0, only calls the learned model every K steps,
        using estimate ordering as a fast fallback. This dramatically reduces
        inference overhead.

        Returns
        -------
        dict with 'selnode': the chosen SCIP node
        """
        self._call_counter += 1

        # Get all open nodes from SCIP
        open_nodes_raw = self.model.getOpenNodes()

        # Handle tuple return type (leaves, children, siblings)
        if isinstance(open_nodes_raw, tuple):
            open_nodes = []
            for group in open_nodes_raw:
                if group:
                    open_nodes.extend(group)
        else:
            open_nodes = open_nodes_raw

        if not open_nodes:
            return {}

        if len(open_nodes) == 1:
            self.trivial_calls += 1
            return {"selnode": open_nodes[0]}

        # ── Fast path: skip learned model, use SCIP's estimate direction ──
        if self.skip_rate > 0 and self._call_counter % self.skip_rate != 0:
            self.skipped_calls += 1
            best = min(open_nodes, key=lambda n: (
                n.getEstimate(), n.getLowerbound(), -n.getDepth()))
            return {"selnode": best}

        # ── Limit candidate set for performance ──
        if len(open_nodes) > self.max_candidates:
            # Sort by bound and keep best + random subset
            sorted_nodes = sorted(
                open_nodes,
                key=lambda n: n.getLowerbound() if hasattr(n, 'getLowerbound') else 1e20)
            open_nodes = sorted_nodes[:self.max_candidates]

        # ── Step 1: Filter candidates for scalability ──
        candidates = self._filter_candidates(open_nodes)

        if len(candidates) == 0:
            return {"selnode": open_nodes[0]}

        # ── Step 2: Extract state S^N ──
        state = self.extractor.extract_node_state(
            self.model, self.state_buffer, candidates)

        n_open = state['n_open']
        if n_open != len(candidates):
            raise RuntimeError(
                f'candidate/feature mismatch: {len(candidates)} candidates, '
                f'{n_open} feature rows')

        # ── Step 3: Get static embeddings (cached) ──
        var_emb, cons_emb = self._get_static_embeddings()
        if var_emb is None:
            return {"selnode": candidates[0]}

        # ── Step 4: Forward pass through models ──
        with torch.no_grad():
            # Node state encoding
            open_t = torch.from_numpy(
                state['open_node_features']).float().to(self.device)
            global_t = torch.from_numpy(
                state['global_features']).float().unsqueeze(0).to(self.device)

            phi_N = self.model_dict['node_encoder'](
                var_emb, cons_emb,
                torch.tensor([state['n_vars']], device=self.device),
                torch.tensor([state['n_cons']], device=self.device),
                open_t,
                torch.tensor([n_open], device=self.device),
                global_t,
            ).squeeze(0)  # (emb_size,)

            # Per-node embeddings
            node_embeds = self.model_dict['node_encoder'].get_open_node_embeddings(
                open_t)  # (n_open, emb_size)

            # Successor-feature inference is optional.  Direct IL policies do
            # not execute the unused task encoder or latent predictor.
            policy = self.model_dict['node_policy']
            z = None
            F_N_values = None
            if policy.use_successor_feature:
                z = self.model_dict['task_encoder'].encode_z(
                    torch.zeros(1, 8, device=self.device))
                F_N_values = self.model_dict['F_N'](
                    phi_N.unsqueeze(0),
                    node_embeds,
                    z.expand(n_open, -1),
                )  # (n_open, latent_dim)

            # ── Step 5: Select node via policy ──
            selected_idx = policy.select_node(
                phi_N, node_embeds,
                F_N_values=F_N_values,
                z=z.squeeze(0) if z is not None else None,
                greedy=(self.exploration_frac == 0.0 or
                        self.rng.rand() >= self.exploration_frac),
            )
            self.model_calls += 1

        # ── Step 6: Return selected node ──
        if 0 <= selected_idx < len(candidates):
            chosen = candidates[selected_idx]
        else:
            chosen = candidates[0]

        return {"selnode": chosen}

    def nodecomp(self, node1, node2):
        """
        Compare two nodes for priority-queue ordering.

        Returns
        -------
        int: <0 if node1 better, >0 if node2 better, 0 if equal
        """
        # Match SCIP's estimate-oriented default between learned decisions.
        try:
            key1 = (node1.getEstimate(), node1.getLowerbound(),
                    -node1.getDepth())
            key2 = (node2.getEstimate(), node2.getLowerbound(),
                    -node2.getDepth())
            if key1 < key2:
                return -1
            elif key1 > key2:
                return 1
            return 0
        except Exception:
            return 0

    def _filter_candidates(self, open_nodes):
        """Reduce open-node set for efficient inference."""
        n_open = len(open_nodes)

        if n_open <= self.top_k:
            return open_nodes

        if self.candidate_mode == 'topk_bound_random':
            sorted_nodes = sorted(
                open_nodes,
                key=lambda n: n.getLowerbound() if hasattr(n, 'getLowerbound') else 1e20)
            n_exploit = max(1, int(self.top_k * (1 - self.exploration_frac)))
            exploit = sorted_nodes[:n_exploit]

            remaining = sorted_nodes[n_exploit:]
            n_explore = min(self.top_k - n_exploit, len(remaining))
            if n_explore > 0 and len(remaining) > 0:
                explore_idx = self.rng.choice(
                    len(remaining), n_explore, replace=False)
                explore = [remaining[i] for i in explore_idx]
            else:
                explore = []

            return exploit + explore

        elif self.candidate_mode == 'topk_bound':
            sorted_nodes = sorted(
                open_nodes,
                key=lambda n: n.getLowerbound() if hasattr(n, 'getLowerbound') else 1e20)
            return sorted_nodes[:self.top_k]

        return open_nodes

    def _get_static_embeddings(self):
        """Get cached static MILP embeddings."""
        if 'static_var_emb' not in self.state_buffer:
            # Use pre-computed embeddings if available
            if self._precomputed_static is not None:
                self.state_buffer['static_var_emb'] = self._precomputed_static[0]
                self.state_buffer['static_cons_emb'] = self._precomputed_static[1]
            else:
                try:
                    cf, ef, vf, _ = self.extractor.extract_bipartite_state(
                        self.model, self.state_buffer)
                except Exception:
                    return None, None

                with torch.no_grad():
                    var_emb, cons_emb = self.model_dict['static_encoder'](
                        torch.from_numpy(cf['values']).float().to(self.device),
                        torch.from_numpy(ef['indices']).long().to(self.device),
                        torch.from_numpy(ef['values']).float().to(self.device),
                        torch.from_numpy(vf['values']).float().to(self.device),
                        int(cf['values'].shape[0]),
                        int(vf['values'].shape[0]),
                    )
                self.state_buffer['static_var_emb'] = var_emb
                self.state_buffer['static_cons_emb'] = cons_emb

        return (self.state_buffer['static_var_emb'],
                self.state_buffer['static_cons_emb'])
