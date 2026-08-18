"""
SCIP-based trajectory collector for alternating Node-Branch transitions.

Uses PySCIPOpt to intercept node selection and branching decisions,
recording alternating (S^N, n, S^B, cost) and (S^B, v, S^N', cost) transitions.
"""

import os
import sys
import time
import pickle
import gzip
import multiprocessing as mp
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np

from .dataset import (
    NodeState, BranchState,
    NodeTransition, BranchTransition,
    AlternatingTrajectory,
)


# ──────────────────────────────────────────────────────────────
# SCIP State Extraction Utilities
# ──────────────────────────────────────────────────────────────

def init_scip_params(model, seed: int,
                     heuristics: bool = True,
                     presolving: bool = True,
                     separating: bool = True,
                     conflict: bool = True):
    """Initialize SCIP parameters for reproducibility."""
    seed = seed % 2147483648

    model.setBoolParam('randomization/permutevars', True)
    model.setIntParam('randomization/permutationseed', seed)
    model.setIntParam('randomization/randomseedshift', seed)

    model.setIntParam('separating/maxrounds', 0)

    model.setIntParam('presolving/maxrestarts', 0)

    if not presolving:
        model.setIntParam('presolving/maxrounds', 0)
        model.setIntParam('presolving/maxrestarts', 0)
    if not separating:
        model.setIntParam('separating/maxroundsroot', 0)
    if not conflict:
        model.setBoolParam('conflict/enable', False)
    if not heuristics:
        model.setHeuristics(scip.SCIP_PARAMSETTING.OFF)


def extract_bipartite_state(model, buffer: Optional[dict] = None) -> Tuple:
    """
    Extract the bipartite graph representation of the current solver state.

    Based on Gasse et al. (2019) Exact Combinatorial Optimization with GCNN.

    Returns
    -------
    (constraint_features, edge_features, variable_features)
    Each is a dict with 'names', 'values' (and 'indices' for edges).
    """
    import scipy.sparse as sp
    import pyscipopt as scip

    if buffer is None or model.getNNodes() == 1:
        buffer = {}

    s = model.getState(buffer.get('scip_state'))
    buffer['scip_state'] = s

    if 'state' in buffer:
        obj_norm = buffer['state']['obj_norm']
    else:
        obj_norm = np.linalg.norm(s['col']['coefs'])
        obj_norm = 1.0 if obj_norm <= 0 else obj_norm

    row_norms = s['row']['norms']
    row_norms[row_norms == 0] = 1.0

    n_cols = len(s['col']['types'])

    # ── Column (variable) features ──
    if 'state' in buffer:
        col_feats = buffer['state']['col_feats']
    else:
        col_feats = {}
        col_feats['type'] = np.zeros((n_cols, 4))
        col_feats['type'][np.arange(n_cols), s['col']['types']] = 1
        col_feats['coef_normalized'] = s['col']['coefs'].reshape(-1, 1) / obj_norm

    col_feats['has_lb'] = (~np.isnan(s['col']['lbs'])).reshape(-1, 1).astype(float)
    col_feats['has_ub'] = (~np.isnan(s['col']['ubs'])).reshape(-1, 1).astype(float)
    col_feats['sol_is_at_lb'] = s['col']['sol_is_at_lb'].reshape(-1, 1)
    col_feats['sol_is_at_ub'] = s['col']['sol_is_at_ub'].reshape(-1, 1)
    col_feats['sol_frac'] = s['col']['solfracs'].reshape(-1, 1)
    col_feats['sol_frac'][s['col']['types'] == 3] = 0
    col_feats['basis_status'] = np.zeros((n_cols, 4))
    col_feats['basis_status'][np.arange(n_cols), s['col']['basestats']] = 1
    col_feats['reduced_cost'] = s['col']['redcosts'].reshape(-1, 1) / obj_norm
    col_feats['age'] = s['col']['ages'].reshape(-1, 1) / (s['stats']['nlps'] + 5)
    col_feats['sol_val'] = s['col']['solvals'].reshape(-1, 1)
    col_feats['inc_val'] = s['col']['incvals'].reshape(-1, 1)
    col_feats['avg_inc_val'] = s['col']['avgincvals'].reshape(-1, 1)

    col_feat_vals = np.concatenate(list(col_feats.values()), axis=-1).astype(np.float32)

    variable_features = {
        'names': [],
        'values': col_feat_vals,
    }

    # ── Row (constraint) features ──
    has_lhs = np.nonzero(~np.isnan(s['row']['lhss']))[0]
    has_rhs = np.nonzero(~np.isnan(s['row']['rhss']))[0]

    if 'state' not in buffer:
        row_feats = {}
        row_feats['obj_cosine_similarity'] = np.concatenate((
            -s['row']['objcossims'][has_lhs],
            +s['row']['objcossims'][has_rhs])).reshape(-1, 1)
        row_feats['bias'] = np.concatenate((
            -(s['row']['lhss'] / row_norms)[has_lhs],
            +(s['row']['rhss'] / row_norms)[has_rhs])).reshape(-1, 1)

    row_feats = {}
    row_feats['is_tight'] = np.concatenate((
        s['row']['is_at_lhs'][has_lhs],
        s['row']['is_at_rhs'][has_rhs])).reshape(-1, 1)
    row_feats['age'] = np.concatenate((
        s['row']['ages'][has_lhs],
        s['row']['ages'][has_rhs])).reshape(-1, 1) / (s['stats']['nlps'] + 5)
    tmp = s['row']['dualsols'] / (row_norms * obj_norm)
    row_feats['dualsol_val_normalized'] = np.concatenate((
        -tmp[has_lhs],
        +tmp[has_rhs])).reshape(-1, 1)

    row_feat_vals = np.concatenate(list(row_feats.values()), axis=-1).astype(np.float32)

    constraint_features = {
        'names': [],
        'values': row_feat_vals,
    }

    # ── Edge features ──
    if 'state' not in buffer:
        coef_matrix = sp.csr_matrix(
            (s['nzrcoef']['vals'] / row_norms[s['nzrcoef']['rowidxs']],
             (s['nzrcoef']['rowidxs'], s['nzrcoef']['colidxs'])),
            shape=(len(s['row']['nnzrs']), len(s['col']['types'])))
        coef_matrix = sp.vstack((
            -coef_matrix[has_lhs, :],
            coef_matrix[has_rhs, :])).tocoo(copy=False)

        edge_row_idxs = coef_matrix.row
        edge_col_idxs = coef_matrix.col
        edge_feat_vals = coef_matrix.data.reshape(-1, 1).astype(np.float32)

    edge_feat_indices = np.vstack([edge_row_idxs, edge_col_idxs]).astype(np.int64)

    edge_features = {
        'names': [],
        'indices': edge_feat_indices,
        'values': edge_feat_vals,
    }

    if 'state' not in buffer:
        buffer['state'] = {
            'obj_norm': obj_norm,
            'col_feats': col_feats,
            'row_feats': row_feats,
            'has_lhs': has_lhs,
            'has_rhs': has_rhs,
            'edge_row_idxs': edge_row_idxs,
            'edge_col_idxs': edge_col_idxs,
            'edge_feat_vals': edge_feat_vals,
        }

    return constraint_features, edge_features, variable_features, buffer


def get_open_node_info(model) -> np.ndarray:
    """
    Get information about all open nodes in the B&B tree.

    Returns
    -------
    open_nodes : np.ndarray, shape (n_open, 5)
        Columns: [node_id, depth, lower_bound, estimate, parent_id]
    """
    open_nodes_data = []
    open_nodes = model.getOpenNodes()

    for node in open_nodes:
        try:
            node_id = node.getNumber()
            depth = node.getDepth()
            lower_bound = node.getLowerbound()
            estimate = model.getNodeSoleEstimate(node) if hasattr(model, 'getNodeSoleEstimate') else lower_bound
            parent = node.getParent()
            parent_id = parent.getNumber() if parent is not None else -1
            open_nodes_data.append([node_id, depth, lower_bound, estimate, parent_id])
        except Exception:
            continue

    if not open_nodes_data:
        return np.zeros((0, 5))

    return np.array(open_nodes_data)


def build_node_state(model, buffer, instance_id: str) -> NodeState:
    """Build a NodeState from the current SCIP model state."""
    constraint_features, edge_features, variable_features, buffer = \
        extract_bipartite_state(model, buffer)

    open_nodes = get_open_node_info(model)

    return NodeState(
        constraint_features=constraint_features['values'],
        edge_indices=edge_features['indices'],
        edge_features=edge_features['values'],
        variable_features=variable_features['values'],
        open_nodes=open_nodes,
        global_lower_bound=model.getDualbound(),
        global_upper_bound=model.getPrimalbound(),
        n_nodes_total=model.getNNodes(),
        n_nodes_open=len(open_nodes),
        tree_depth_max=model.getDepth() if hasattr(model, 'getDepth') else 0,
        instance_id=instance_id,
    )


def get_candidate_features(model, candidates, state_buffer) -> np.ndarray:
    """
    Extract features for branching candidate variables.

    Includes: LP value, fractionality, reduced cost, pseudocost, locks,
    objective coefficient, and static embedding context.
    """
    try:
        scip_state = model.getKhalilState(
            state_buffer.get('khalil_root_buffer', {}), candidates)
    except Exception:
        # Fallback: minimal features
        n_cands = len(candidates)
        return np.zeros((n_cands, 10))

    feature_names = sorted(scip_state)
    features = np.stack([scip_state[name] for name in feature_names], axis=1)
    return features.astype(np.float32)


def build_branch_state(model, buffer, selected_node, instance_id: str) -> BranchState:
    """Build a BranchState after LP solve at the selected node."""
    constraint_features, edge_features, variable_features, buffer = \
        extract_bipartite_state(model, buffer)

    # Get LP solution
    try:
        sol = model.getSols()[0]  # best solution so far
        lp_sol = np.array([sol.getVal(model.getVars()[j])
                           for j in range(len(model.getVars()))])
    except Exception:
        lp_sol = np.zeros(len(model.getVars()))

    # Get branching candidates
    try:
        cands, cand_scores, npriocands, bestcand = model.getPseudoBranchCands()
        candidate_indices = np.array([c.getCol().getLPPos() for c in cands])
    except Exception:
        candidate_indices = np.array([], dtype=int)
        cand_scores = np.array([])

    # Candidate features
    candidate_features = get_candidate_features(model, cands, buffer)

    # Reduced costs and basis status
    n_vars = len(model.getVars())
    try:
        reduced_costs = np.array([model.getVar(j).getRedcost()
                                   for j in range(len(model.getVars()))])
        basis_status = np.array([model.getColBasisStatus(j)
                                  for j in range(len(model.getVars()))])
    except Exception:
        reduced_costs = np.zeros(n_vars)
        basis_status = np.zeros(n_vars)

    return BranchState(
        constraint_features=constraint_features['values'],
        edge_indices=edge_features['indices'],
        edge_features=edge_features['values'],
        variable_features=variable_features['values'],
        node_id=selected_node.getNumber() if selected_node else -1,
        node_depth=selected_node.getDepth() if selected_node else -1,
        node_lower_bound=selected_node.getLowerbound() if selected_node else -1,
        lp_objective=model.getLPObjVal() if hasattr(model, 'getLPObjVal') else 0,
        lp_solution=lp_sol,
        lp_iterations=model.getNLPIterations() if hasattr(model, 'getNLPIterations') else 0,
        lp_time=0.0,  # will be set by the collector
        candidate_indices=candidate_indices,
        candidate_features=candidate_features,
        reduced_costs=reduced_costs,
        basis_status=basis_status,
        incumbent_value=model.getPrimalbound(),
        instance_id=instance_id,
    )


# ──────────────────────────────────────────────────────────────
# SCIP Plugin for Trajectory Collection
# ──────────────────────────────────────────────────────────────

class TrajectoryCollector:
    """
    Collects alternating Node-Branch trajectories from SCIP B&B.

    This wraps the SCIP solving process and records:
    - Node state S^N before each node selection
    - Selected node n
    - Branch state S^B after LP solve
    - Selected branching variable v
    - Next node state S^N' after branching

    Usage:
        collector = TrajectoryCollector(
            node_policy='bestbound',
            branch_policy='pscost',
            out_dir='trajectories/',
        )
        traj = collector.collect(instance_path, seed=42)
    """

    def __init__(self,
                 node_policy: str = 'bestbound',
                 branch_policy: str = 'pscost',
                 time_limit: float = 3600.0,
                 record_prob: float = 1.0):
        """
        Parameters
        ----------
        node_policy : str
            Node selection strategy: 'bestbound', 'bestest', 'depthfirst',
            'breadthfirst', 'random'.
        branch_policy : str
            Branching strategy: 'pscost', 'relpscost', 'fullstrong',
            'random', 'mostinf'.
        time_limit : float
            Time limit per instance (seconds).
        record_prob : float
            Probability of recording each transition (for subsampling).
        """
        self.node_policy = node_policy
        self.branch_policy = branch_policy
        self.time_limit = time_limit
        self.record_prob = record_prob
        self.rng = np.random.RandomState()

    def set_seed(self, seed: int):
        self.rng = np.random.RandomState(seed)

    def collect(self, instance_path: str, seed: int = 0) -> AlternatingTrajectory:
        """
        Run SCIP on an instance and collect the alternating trajectory.
        """
        import pyscipopt as scip

        self.set_seed(seed)
        instance_id = os.path.basename(instance_path)

        traj = AlternatingTrajectory(
            instance_id=instance_id,
            instance_path=instance_path,
        )

        # ── Setup model ──
        model = scip.Model()
        model.setIntParam('display/verblevel', 0)
        model.readProblem(instance_path)
        init_scip_params(model, seed=seed)
        model.setIntParam('timing/clocktype', 2)
        model.setRealParam('limits/time', self.time_limit)

        # Configure strong branching for feature collection
        model.setBoolParam('branching/vanillafullstrong/integralcands', True)
        model.setBoolParam('branching/vanillafullstrong/scoreall', True)
        model.setBoolParam('branching/vanillafullstrong/collectscores', True)
        model.setBoolParam('branching/vanillafullstrong/donotbranch', True)
        model.setBoolParam('branching/vanillafullstrong/idempotent', True)

        # ── State buffer ──
        buffer = {'khalil_root_buffer': {}}

        # ── Event handlers ──
        # We use SCIP event handlers to intercept node selection and branching
        prev_node_state = None
        prev_branch_state = None
        prev_node = None
        step_count = 0

        # Include custom node selector
        model.includeNodesel(
            nodesel=self._make_nodesel(traj, buffer),
            name="traj_nodesel",
            desc="Trajectory-collecting node selector",
            priority=666666, maxstdpriority=666666,
            memsavepriority=0, savedatapriority=0)

        # Include custom branching rule
        model.includeBranchrule(
            branchrule=self._make_branchrule(traj, buffer),
            name="traj_branchrule",
            desc="Trajectory-collecting branching rule",
            priority=666666, maxdepth=-1, maxbounddist=1)

        # ── Solve ──
        t_start = time.time()
        model.optimize()
        t_end = time.time()

        traj.total_time = t_end - t_start
        traj.total_nodes = model.getNNodes()
        traj.solved = (model.getStatus() == 'optimal')

        try:
            traj.optimal_value = model.getObjVal()
        except Exception:
            traj.optimal_value = None

        model.freeProb()

        return traj

    def _make_nodesel(self, traj: AlternatingTrajectory, buffer: dict):
        """Create a SCIP node selector that records node transitions."""
        import pyscipopt as scip
        collector = self

        class CollectingNodeSelector(scip.Nodesel):
            def __init__(self):
                super().__init__()
                self.last_node_state = None
                self.selected_node = None

            def nodeselect(self):
                # Record S^N before node selection
                if collector.rng.rand() < collector.record_prob:
                    try:
                        node_state = build_node_state(
                            self.model, buffer, traj.instance_id)
                        self.last_node_state = node_state
                    except Exception:
                        self.last_node_state = None
                else:
                    self.last_node_state = None

                # Select node according to policy
                open_nodes = self.model.getOpenNodes()
                if not open_nodes:
                    return {}

                if collector.node_policy == 'bestbound':
                    best_node = min(open_nodes, key=lambda n: n.getLowerbound())
                elif collector.node_policy == 'bestest':
                    best_node = min(open_nodes,
                        key=lambda n: self.model.getNodeSoleEstimate(n)
                            if hasattr(self.model, 'getNodeSoleEstimate')
                            else n.getLowerbound())
                elif collector.node_policy == 'depthfirst':
                    best_node = max(open_nodes, key=lambda n: n.getDepth())
                elif collector.node_policy == 'breadthfirst':
                    best_node = min(open_nodes, key=lambda n: n.getDepth())
                elif collector.node_policy == 'random':
                    best_node = open_nodes[collector.rng.randint(
                        0, len(open_nodes))]
                else:
                    best_node = min(open_nodes, key=lambda n: n.getLowerbound())

                self.selected_node = best_node
                # Select this node (set as next to process)
                self.model.setCurrentNode(best_node)
                return {"selnode": best_node}

            def nodeselectexit(self):
                # After node LP solve, record S^B
                if self.last_node_state is not None and self.selected_node is not None:
                    try:
                        branch_state = build_branch_state(
                            self.model, buffer, self.selected_node, traj.instance_id)

                        # Find the node index in open_nodes (from the state)
                        open_nodes_arr = self.last_node_state.open_nodes
                        selected_id = self.selected_node.getNumber()
                        node_idx = -1
                        for i, on in enumerate(open_nodes_arr):
                            if int(on[0]) == selected_id:
                                node_idx = i
                                break

                        nt = NodeTransition(
                            node_state=self.last_node_state,
                            selected_node_idx=node_idx,
                            selected_node_id=selected_id,
                            branch_state=branch_state,
                            cost=branch_state.lp_iterations,  # proxy cost
                        )
                        traj.node_transitions.append(nt)

                        # Store for branching rule
                        self.model.data = getattr(self.model, 'data', {})
                        if not hasattr(self.model, '_traj_data'):
                            self.model._traj_data = {}
                        self.model._traj_data['last_branch_state'] = branch_state
                        self.model._traj_data['last_node_transition'] = nt
                    except Exception:
                        pass

                return {}

        return CollectingNodeSelector()

    def _make_branchrule(self, traj: AlternatingTrajectory, buffer: dict):
        """Create a SCIP branching rule that records branch transitions."""
        import pyscipopt as scip
        collector = self

        class CollectingBranchRule(scip.Branchrule):
            def __init__(self):
                super().__init__()
                self.khalil_root_buffer = {}

            def branchinit(self):
                self.khalil_root_buffer = {}

            def branchexeclp(self, allowaddcons):
                # Get the current branch state
                branch_state = getattr(self.model, '_traj_data', {}).get(
                    'last_branch_state', None)
                prev_node_state = getattr(self.model, '_traj_data', {}).get(
                    'last_node_transition', None)

                # Execute the actual branching policy
                if collector.branch_policy == 'fullstrong':
                    result = self.model.executeBranchRule(
                        'vanillafullstrong', allowaddcons)
                    cands, scores, npriocands, bestcand = \
                        self.model.getVanillafullstrongData()
                    self.model.branchVar(cands[bestcand])
                    selected_var_idx = bestcand
                    selected_var = cands[bestcand].getCol().getLPPos()
                elif collector.branch_policy == 'pscost':
                    # Pseudocost branching (SCIP default)
                    result = scip.SCIP_RESULT.DIDNOTRUN
                    # Let SCIP use its default pseudocost
                    return {"result": result}
                elif collector.branch_policy == 'random':
                    result = self.model.executeBranchRule(
                        'vanillafullstrong', allowaddcons)
                    cands, scores, npriocands, bestcand = \
                        self.model.getVanillafullstrongData()
                    rand_idx = collector.rng.randint(0, len(cands))
                    self.model.branchVar(cands[rand_idx])
                    selected_var_idx = rand_idx
                    selected_var = cands[rand_idx].getCol().getLPPos()
                else:
                    # Default: let SCIP handle it
                    result = scip.SCIP_RESULT.DIDNOTRUN
                    return {"result": result}

                # Record branch transition
                if branch_state is not None:
                    try:
                        # Get next node state S^N' after children are created
                        next_node_state = build_node_state(
                            self.model, buffer, traj.instance_id)

                        bt = BranchTransition(
                            branch_state=branch_state,
                            selected_variable=selected_var_idx,
                            next_node_state=next_node_state,
                            cost=0.0,
                        )
                        traj.branch_transitions.append(bt)
                    except Exception:
                        pass

                if result == scip.SCIP_RESULT.DIDNOTRUN:
                    return {"result": scip.SCIP_RESULT.BRANCHED}
                return {"result": result}

        return CollectingBranchRule()


# ──────────────────────────────────────────────────────────────
# Batch Collection
# ──────────────────────────────────────────────────────────────

def collect_trajectories(instance_paths: List[str],
                         out_dir: str,
                         node_policies: List[str],
                         branch_policies: List[str],
                         n_seeds: int = 3,
                         time_limit: float = 3600.0,
                         n_jobs: int = 1,
                         seed: int = 0) -> List[str]:
    """
    Collect trajectories for multiple (node_policy, branch_policy) combinations.

    Parameters
    ----------
    instance_paths : list of str
        Paths to MILP instance files.
    out_dir : str
        Output directory for trajectory files.
    node_policies : list of str
        Node selection policies to use.
    branch_policies : list of str
        Branching policies to use.
    n_seeds : int
        Number of random seeds per combination.
    time_limit : float
        Time limit per instance (seconds).
    n_jobs : int
        Number of parallel workers.
    seed : int
        Base random seed.

    Returns
    -------
    output_files : list of str
        Paths to saved trajectory files.
    """
    os.makedirs(out_dir, exist_ok=True)

    tasks = []
    for npol in node_policies:
        for bpol in branch_policies:
            for inst in instance_paths:
                for s in range(n_seeds):
                    tasks.append((inst, npol, bpol, seed + s))

    rng = np.random.RandomState(seed)
    rng.shuffle(tasks)

    output_files = []

    if n_jobs <= 1:
        for i, (inst, npol, bpol, task_seed) in enumerate(tasks):
            collector = TrajectoryCollector(
                node_policy=npol,
                branch_policy=bpol,
                time_limit=time_limit,
            )
            try:
                traj = collector.collect(inst, seed=task_seed)
                fname = f"traj_{npol}_{bpol}_{os.path.basename(inst)}_{task_seed}.pkl.gz"
                fpath = os.path.join(out_dir, fname)
                with gzip.open(fpath, 'wb') as f:
                    pickle.dump(traj, f)
                output_files.append(fpath)
            except Exception as e:
                print(f"Error on {inst} with ({npol}, {bpol}): {e}")
                continue
    else:
        # Parallel collection using multiprocessing
        in_queue = mp.Queue()
        out_queue = mp.Queue()

        # ... (parallel implementation omitted for brevity)
        raise NotImplementedError("Parallel collection not yet implemented")

    return output_files


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 3:
        print("Usage: python trajectory_collector.py <instance_dir> <out_dir> "
              "[--node-policies bestbound bestest dfs] "
              "[--branch-policies pscost fullstrong random]")
        sys.exit(1)

    instance_dir = sys.argv[1]
    out_dir = sys.argv[2]

    instance_paths = [
        os.path.join(instance_dir, f)
        for f in os.listdir(instance_dir) if f.endswith('.lp')
    ]

    node_policies = ['bestbound']
    branch_policies = ['pscost']

    args = sys.argv[3:]
    if '--node-policies' in args:
        idx = args.index('--node-policies')
        node_policies = args[idx + 1:idx + 5]  # up to 5

    if '--branch-policies' in args:
        idx = args.index('--branch-policies')
        branch_policies = args[idx + 1:idx + 5]

    print(f"Collecting trajectories for {len(instance_paths)} instances")
    print(f"  Node policies: {node_policies}")
    print(f"  Branch policies: {branch_policies}")

    files = collect_trajectories(
        instance_paths, out_dir, node_policies, branch_policies,
        n_seeds=1, n_jobs=1)
    print(f"Collected {len(files)} trajectories.")
