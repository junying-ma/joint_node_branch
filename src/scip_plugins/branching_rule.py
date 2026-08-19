"""
SCIP Branching Rule Plugin using Learned Policy.

Implements a PySCIPOpt Branchrule subclass that uses the learned
pi_B policy for variable selection during Branch-and-Bound.

This is the integration point where our model replaces SCIP's default
branching (pseudocost/reliability) with learned decisions.

Key SCIP Branchrule methods:
- branchexeclp(): Called after LP is solved at current node.
  Must select a fractional variable to branch on.
- branchinit(): Called at B&B initialization.
"""

import numpy as np
import torch
import pyscipopt as scip

from .state_extractor import SCIPStateExtractor


class LearnedBranchingRule(scip.Branchrule):
    """
    SCIP branching rule powered by a learned pi_B policy.

    Inherits from PySCIPOpt's Branchrule base class, making it a
    proper SCIP plugin that intercepts branching decisions.

    During each branching decision, it:
    1. Extracts the post-LP branch state (S^B)
    2. Feeds it through phi_B encoder and F_B predictor
    3. Scores candidate variables via pi_B (successor-feature or MLP)
    4. Branches on the best-scored variable
    """

    def __init__(self,
                 model_dict=None,
                 device='cpu',
                 static_embeddings=None,
                 confidence_threshold=0.0,
                 margin_threshold=0.0,
                 skip_rate=0):
        """
        Parameters
        ----------
        model_dict : dict
            Trained models: 'static_encoder', 'branch_encoder',
            'F_B', 'branch_policy', 'task_encoder'.
        device : str
            Inference device.
        """
        super().__init__()
        self.model_dict = model_dict or {}
        self.device = device

        self.extractor = SCIPStateExtractor()
        self.state_buffer = {}
        self.khalil_root_buffer = {}
        self._precomputed_static = static_embeddings
        self.confidence_threshold = confidence_threshold
        self.margin_threshold = margin_threshold
        self.skip_rate = skip_rate
        self._call_counter = 0
        self.model_calls = 0
        self.trivial_calls = 0
        self.fallback_calls = 0
        self.skipped_calls = 0
        self.confidence_sum = 0.0

        # Set all models to eval mode
        for key in ['static_encoder', 'branch_encoder', 'F_B',
                     'branch_policy', 'task_encoder']:
            m = self.model_dict.get(key)
            if m is not None:
                m.eval()

    def branchinit(self):
        """Called at B&B start."""
        self.state_buffer = {}
        self.khalil_root_buffer = {}
        self._call_counter = 0
        self.model_calls = 0
        self.trivial_calls = 0
        self.fallback_calls = 0
        self.skipped_calls = 0
        self.confidence_sum = 0.0

    def branchexeclp(self, allowaddcons):
        """
        SCIP calls this after solving the LP at the current node.

        We must select a fractional variable to branch on and call
        model.branchVar() on it.

        Parameters
        ----------
        allowaddcons : bool
            Whether we can add constraints.

        Returns
        -------
        dict with 'result': SCIP_BRANCHED or SCIP_DIDNOTRUN
        """
        # ── Step 1: Get the LP fractional candidates from SCIP ──
        cands, cand_sols, cand_fracs, ncands, npriocands, nfracimpl = \
            self.model.getLPBranchCands()
        cands = cands[:npriocands]
        cand_sols = cand_sols[:npriocands]
        cand_fracs = cand_fracs[:npriocands]
        if not cands:
            return {"result": scip.SCIP_RESULT.DIDNOTRUN}

        if len(cands) == 1:
            self.trivial_calls += 1
            self.model.branchVar(cands[0])
            return {"result": scip.SCIP_RESULT.BRANCHED}

        self._call_counter += 1
        if (self.skip_rate > 0 and
                self._call_counter % self.skip_rate != 0):
            self.skipped_calls += 1
            return {"result": scip.SCIP_RESULT.DIDNOTRUN}

        # ── Step 2: Extract branch state S^B ──
        try:
            state = self.extractor.extract_branch_state(
                self.model, cands, self.khalil_root_buffer,
                candidate_solutions=cand_sols,
                candidate_fractionalities=cand_fracs)
        except Exception:
            return {"result": scip.SCIP_RESULT.DIDNOTRUN}

        n_cands = len(cands)
        if n_cands == 0:
            return {"result": scip.SCIP_RESULT.DIDNOTRUN}

        # ── Step 3: Get static embeddings (cached) ──
        var_emb, cons_emb = self._get_static_embeddings()
        if var_emb is None:
            return {"result": scip.SCIP_RESULT.DIDNOTRUN}

        # ── Step 4: Forward pass through models ──
        with torch.no_grad():
            # Branch state encoding
            cand_idx_t = torch.from_numpy(
                state['candidate_indices']).long().to(self.device)
            cand_feat_t = torch.from_numpy(
                state['candidate_features']).float().to(self.device)
            lp_t = torch.from_numpy(
                state['lp_features']).float().unsqueeze(0).to(self.device)
            node_ctx_t = torch.from_numpy(
                state['node_context']).float().unsqueeze(0).to(self.device)

            phi_B = self.model_dict['branch_encoder'](
                var_emb,
                torch.tensor([state['n_vars']], device=self.device),
                cand_idx_t,
                cand_feat_t,
                torch.tensor([n_cands], device=self.device),
                lp_t,
                node_ctx_t,
            ).squeeze(0)  # (emb_size,)

            # Per-candidate variable embeddings
            cand_embeds = self.model_dict['branch_encoder'].get_candidate_embeddings(
                var_emb, cand_idx_t, cand_feat_t)  # (n_cands, emb_size)

            # Direct IL policies bypass the unused task encoder and F_B.
            policy = self.model_dict['branch_policy']
            z = None
            F_B_values = None
            if policy.use_successor_feature:
                z = self.model_dict['task_encoder'].encode_z(
                    torch.zeros(1, 8, device=self.device))
                F_B_values = self.model_dict['F_B'](
                    phi_B.unsqueeze(0),
                    cand_embeds,
                    z.expand(n_cands, -1),
                )  # (n_cands, latent_dim)

            # ── Step 5: Score candidates and optionally defer to SCIP ──
            scores = policy.score_variables(
                phi_B, cand_embeds,
                F_B_values=F_B_values,
                z=z.squeeze(0) if z is not None else None)
            if not torch.isfinite(scores).all():
                self.fallback_calls += 1
                return {"result": scip.SCIP_RESULT.DIDNOTRUN}

            probabilities = torch.softmax(scores, dim=0)
            confidence, selected = probabilities.max(dim=0)
            top_values = probabilities.topk(min(2, n_cands)).values
            margin = (top_values[0] - top_values[1]
                      if n_cands > 1 else top_values[0])
            self.model_calls += 1
            self.confidence_sum += float(confidence.item())

            if (confidence.item() < self.confidence_threshold or
                    margin.item() < self.margin_threshold):
                self.fallback_calls += 1
                return {"result": scip.SCIP_RESULT.DIDNOTRUN}
            selected_idx = int(selected.item())

        # ── Step 6: Execute branching ──
        if 0 <= selected_idx < len(cands):
            self.model.branchVar(cands[selected_idx])
            return {"result": scip.SCIP_RESULT.BRANCHED}

        # Let SCIP continue to the next registered branching rule.
        return {"result": scip.SCIP_RESULT.DIDNOTRUN}

    def _get_static_embeddings(self):
        """Get cached static MILP embeddings."""
        if 'static_var_emb' not in self.state_buffer:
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
