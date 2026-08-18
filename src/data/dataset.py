"""
Data structures for alternating Node-Branch transitions.

Defines:
  - NodeTransition:  (S^N, n, S^B, cost_LP)
  - BranchTransition: (S^B, v, S^N', cost_branch)
  - AlternatingTrajectory: complete B&B trajectory as alternating sequence
  - AlternatingTrajectoryDataset: PyTorch Dataset for training
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union
import pickle
import gzip
import os
import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class NodeState:
    """
    Global B&B node-selection state (S^N).

    Captures the open-node frontier, global bounds, search tree topology,
    and search history before a node is selected.
    """
    # Global MILP structure (static, can be shared across states)
    # constraint features: (n_cons, cons_nfeats)
    constraint_features: np.ndarray
    # edge indices: (2, n_edges), edge features: (n_edges, edge_nfeats)
    edge_indices: np.ndarray
    edge_features: np.ndarray
    # variable features: (n_vars, var_nfeats)
    variable_features: np.ndarray

    # Open node frontier information
    # For each open node: (node_id, depth, lower_bound, estimate, parent_id)
    open_nodes: np.ndarray  # shape: (n_open, 5)

    # Global bounds
    global_lower_bound: float
    global_upper_bound: float  # incumbent

    # Tree statistics
    n_nodes_total: int
    n_nodes_open: int
    tree_depth_max: int

    # Search history (aggregated)
    primal_bound_history: List[float] = field(default_factory=list)
    dual_bound_history: List[float] = field(default_factory=list)

    # Instance identifier
    instance_id: str = ""


@dataclass
class BranchState:
    """
    Post-LP branch state (S^B).

    Captures the LP solution at the selected node, candidate branching
    variables, and their features.
    """
    # Static MILP features (shared reference)
    constraint_features: np.ndarray
    edge_indices: np.ndarray
    edge_features: np.ndarray
    variable_features: np.ndarray

    # Selected node info
    node_id: int
    node_depth: int
    node_lower_bound: float

    # LP solution at this node
    lp_objective: float
    lp_solution: np.ndarray  # shape: (n_vars,)
    lp_iterations: int
    lp_time: float

    # Branching candidates
    # candidate variable indices (in variable_features)
    candidate_indices: np.ndarray  # shape: (n_cands,)
    # candidate features: (n_cands, cand_nfeats) - includes LP values, pseudocosts, etc.
    candidate_features: np.ndarray

    # Variable-level LP info
    reduced_costs: np.ndarray  # shape: (n_vars,)
    basis_status: np.ndarray  # shape: (n_vars,)

    # Incumbent info at this point
    incumbent_value: float
    incumbent_solution: Optional[np.ndarray] = None

    # Instance identifier
    instance_id: str = ""


@dataclass
class NodeTransition:
    """
    A single node selection transition: (S^N, n, S^B, cost).
    """
    node_state: NodeState
    selected_node_idx: int  # index into node_state.open_nodes
    selected_node_id: int   # global node id
    branch_state: BranchState  # resulting branch state after LP solve
    cost: float  # LP solving cost (time or iterations)


@dataclass
class BranchTransition:
    """
    A single branching transition: (S^B, v, S^N', cost).
    """
    branch_state: BranchState
    selected_variable: int  # index into branch_state.candidate_indices
    next_node_state: NodeState  # resulting node state after branching
    cost: float  # branching cost

    # Child node info
    child_left_id: int = -1
    child_right_id: int = -1


@dataclass
class AlternatingTrajectory:
    """
    A complete B&B trajectory stored as alternating node and branch transitions.

    Sequence: S^N_0 -> n_0 -> S^B_0 -> v_0 -> S^N_1 -> n_1 -> S^B_1 -> ...
    """
    instance_id: str
    instance_path: str

    # The sequence of alternating states and actions
    node_transitions: List[NodeTransition] = field(default_factory=list)
    branch_transitions: List[BranchTransition] = field(default_factory=list)

    # Final outcome
    solved: bool = False
    total_time: float = 0.0
    total_nodes: int = 0
    optimal_value: Optional[float] = None

    def __len__(self):
        return len(self.node_transitions) + len(self.branch_transitions)

    def iter_alternating(self):
        """Yield alternating (NodeTransition, BranchTransition) pairs."""
        for i in range(min(len(self.node_transitions),
                           len(self.branch_transitions))):
            yield self.node_transitions[i], self.branch_transitions[i]


class AlternatingTrajectoryDataset(Dataset):
    """
    PyTorch Dataset that yields individual transitions from a collection
    of alternating B&B trajectories.

    Each item is either a NodeTransition or BranchTransition, used for
    training the encoders and TD-JEPA predictors.
    """

    def __init__(self, trajectory_dir: str, transition_type: str = 'all',
                 max_transitions: Optional[int] = None):
        """
        Parameters
        ----------
        trajectory_dir : str
            Directory containing trajectory .pkl.gz files.
        transition_type : str
            'node', 'branch', or 'all'.
        max_transitions : int, optional
            Limit number of transitions.
        """
        self.trajectory_dir = trajectory_dir
        self.transition_type = transition_type
        self.max_transitions = max_transitions

        # Discover trajectory files
        self.files = sorted([
            f for f in os.listdir(trajectory_dir)
            if f.endswith('.pkl.gz') or f.endswith('.pkl')
        ])

        # Build transition index
        self._transitions = []
        self._build_index()

    def _build_index(self):
        """Scan all trajectory files and build an index of transitions."""
        for fname in self.files:
            fpath = os.path.join(self.trajectory_dir, fname)
            try:
                with gzip.open(fpath, 'rb') as f:
                    traj = pickle.load(f)
            except Exception:
                continue

            if self.transition_type in ('node', 'all'):
                for i, nt in enumerate(traj.node_transitions):
                    self._transitions.append(('node', fname, i))
            if self.transition_type in ('branch', 'all'):
                for i, bt in enumerate(traj.branch_transitions):
                    self._transitions.append(('branch', fname, i))

            if (self.max_transitions is not None and
                    len(self._transitions) >= self.max_transitions):
                break

    def __len__(self):
        return len(self._transitions)

    def __getitem__(self, idx):
        trans_type, fname, trans_idx = self._transitions[idx]
        fpath = os.path.join(self.trajectory_dir, fname)

        with gzip.open(fpath, 'rb') as f:
            traj = pickle.load(f)

        if trans_type == 'node':
            return self._encode_node_transition(traj.node_transitions[trans_idx])
        else:
            return self._encode_branch_transition(traj.branch_transitions[trans_idx])

    def _encode_node_transition(self, nt: NodeTransition) -> dict:
        """Encode a NodeTransition into tensors for model input."""
        return {
            'type': 'node',
            # Node state features
            'constraint_features': torch.from_numpy(
                nt.node_state.constraint_features).float(),
            'edge_indices': torch.from_numpy(
                nt.node_state.edge_indices).long(),
            'edge_features': torch.from_numpy(
                nt.node_state.edge_features).float(),
            'variable_features': torch.from_numpy(
                nt.node_state.variable_features).float(),
            'open_nodes': torch.from_numpy(
                nt.node_state.open_nodes).float(),
            'n_open': len(nt.node_state.open_nodes),
            # Selected node
            'selected_node_idx': nt.selected_node_idx,
            'selected_node_id': nt.selected_node_id,
            # Resulting branch state
            'branch_candidate_indices': torch.from_numpy(
                nt.branch_state.candidate_indices).long(),
            'branch_candidate_features': torch.from_numpy(
                nt.branch_state.candidate_features).float(),
            'branch_lp_objective': nt.branch_state.lp_objective,
            'branch_lp_time': nt.branch_state.lp_time,
            # Cost
            'cost': nt.cost,
        }

    def _encode_branch_transition(self, bt: BranchTransition) -> dict:
        """Encode a BranchTransition into tensors for model input."""
        return {
            'type': 'branch',
            # Branch state features
            'constraint_features': torch.from_numpy(
                bt.branch_state.constraint_features).float(),
            'edge_indices': torch.from_numpy(
                bt.branch_state.edge_indices).long(),
            'edge_features': torch.from_numpy(
                bt.branch_state.edge_features).float(),
            'variable_features': torch.from_numpy(
                bt.branch_state.variable_features).float(),
            'candidate_indices': torch.from_numpy(
                bt.branch_state.candidate_indices).long(),
            'candidate_features': torch.from_numpy(
                bt.branch_state.candidate_features).float(),
            # Selected variable
            'selected_variable': bt.selected_variable,
            # Next node state
            'next_open_nodes': torch.from_numpy(
                bt.next_node_state.open_nodes).float(),
            # Cost
            'cost': bt.cost,
        }


def collate_alternating(batch: List[dict]) -> dict:
    """
    Custom collate function for alternating transitions.
    Handles variable-sized graphs and candidate sets.
    """
    if not batch:
        return {}

    batch_type = batch[0]['type']
    result = {'type': batch_type}

    # Keys to concatenate along dim=0
    concat_keys = []
    # Keys to keep as list
    list_keys = ['n_open']

    if batch_type == 'node':
        concat_keys = [
            'constraint_features', 'edge_features', 'variable_features',
            'branch_candidate_features',
        ]
        list_keys += ['selected_node_idx', 'selected_node_id',
                       'branch_lp_objective', 'branch_lp_time', 'cost']
    else:
        concat_keys = [
            'constraint_features', 'edge_features', 'variable_features',
            'candidate_features',
        ]
        list_keys += ['selected_variable', 'cost']

    # Handle tensors that need concatenation with offset adjustment
    for key in concat_keys:
        if key in batch[0]:
            result[key] = torch.cat([b[key] for b in batch], dim=0)

    # Handle edge indices (need offset adjustment per sample)
    if 'edge_indices' in batch[0]:
        all_edges = []
        n_cons_offset = 0
        n_vars_offset = 0
        for b in batch:
            edges = b['edge_indices'].clone()
            edges[0] += n_cons_offset
            edges[1] += n_vars_offset
            all_edges.append(edges)
            n_cons_offset += b['constraint_features'].shape[0]
            n_vars_offset += b['variable_features'].shape[0]
        result['edge_indices'] = torch.cat(all_edges, dim=1)

    # Handle candidate indices (need variable offset adjustment)
    if 'candidate_indices' in batch[0]:
        all_cands = []
        n_vars_offset = 0
        for b in batch:
            cands = b['candidate_indices'].clone()
            cands = cands + n_vars_offset
            all_cands.append(cands)
            n_vars_offset += b['variable_features'].shape[0]
        result['candidate_indices'] = torch.cat(all_cands, dim=0)

    # List-type keys
    for key in list_keys:
        if key in batch[0]:
            result[key] = [b[key] for b in batch]

    return result
