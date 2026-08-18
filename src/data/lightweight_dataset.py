"""
PyTorch Dataset for lightweight trajectory data.

Loads trajectories collected by collect_lightweight_trajectories.py.
Each trajectory file contains:
  - static: constraint/variable/edge features (shared per instance)
  - transitions: list of dynamic state transitions
"""

import os
import pickle
import gzip
import numpy as np
import torch
from torch.utils.data import Dataset


class LightweightTrajectoryDataset(Dataset):
    """
    Dataset that yields individual transitions from lightweight trajectory files.

    Each item is a dict containing:
    - Static features (once per instance, but replicated per transition for batching)
    - Dynamic features (S^N, S^B, action, cost)
    """

    def __init__(self, trajectory_dir, max_transitions=None):
        self.trajectory_dir = trajectory_dir
        self.max_transitions = max_transitions

        # Load all trajectory files
        self.files = sorted([
            f for f in os.listdir(trajectory_dir) if f.endswith('.pkl.gz')
        ])

        # Build flat index: (file_idx, transition_idx)
        self.index = []
        self.trajectories = []

        for fidx, fname in enumerate(self.files):
            fpath = os.path.join(trajectory_dir, fname)
            try:
                with gzip.open(fpath, 'rb') as f:
                    traj = pickle.load(f)
            except Exception:
                continue

            self.trajectories.append(traj)
            n_trans = len(traj['transitions'])
            for tidx in range(n_trans):
                self.index.append((len(self.trajectories) - 1, tidx))
                if max_transitions and len(self.index) >= max_transitions:
                    break
            if max_transitions and len(self.index) >= max_transitions:
                break

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        traj_idx, trans_idx = self.index[idx]
        traj = self.trajectories[traj_idx]
        trans = traj['transitions'][trans_idx]
        static = traj['static']

        return {
            # Static features
            'cons_feats': torch.from_numpy(static['cons_feats']).float(),
            'edge_idx': torch.from_numpy(static['edge_idx']).long(),
            'edge_feats': torch.from_numpy(static['edge_feats']).float(),
            'var_feats': torch.from_numpy(static['var_feats']).float(),

            # Dynamic: S^N
            'n_open_before': trans['n_open_before'],
            'lb': trans['lb'],
            'ub': trans['ub'],
            'n_nodes': trans['n_nodes'],
            'sel_node_id': trans['sel_node_id'],

            # Dynamic: S^B
            'n_cands': trans['n_cands'],
            'candidate_indices': torch.from_numpy(
                trans['candidate_indices']).long(),
            'lp_objective': trans['lp_objective'],
            'node_depth': trans['node_depth'],
            'node_bound': trans['node_bound'],
            'incumbent': trans['incumbent'],

            # Action
            'selected_variable': trans['selected_variable'],

            # Cost
            'cost': trans['cost'],

            # Metadata
            'instance_id': traj['instance_id'],
        }


def collate_lightweight(batch):
    """
    Custom collate for lightweight trajectory batches.
    Batches static graphs and variable-length candidate indices.
    """
    if not batch:
        return {}

    # Cumulative indices for graph batching
    n_cons_cum = np.cumsum([0] + [b['cons_feats'].shape[0] for b in batch])
    n_vars_cum = np.cumsum([0] + [b['var_feats'].shape[0] for b in batch])

    # Concatenate static features
    cons_feats = torch.cat([b['cons_feats'] for b in batch], dim=0)
    var_feats = torch.cat([b['var_feats'] for b in batch], dim=0)

    # Adjust edge indices
    edge_idx_list = []
    edge_feats_list = []
    for i, b in enumerate(batch):
        ei = b['edge_idx'].clone()
        ei[0] += n_cons_cum[i]
        ei[1] += n_vars_cum[i]
        edge_idx_list.append(ei)
        edge_feats_list.append(b['edge_feats'])
    edge_idx = torch.cat(edge_idx_list, dim=1)
    edge_feats = torch.cat(edge_feats_list, dim=0)

    # Adjust candidate indices
    cand_idx_list = []
    for i, b in enumerate(batch):
        ci = b['candidate_indices'].clone()
        ci = ci + n_vars_cum[i]
        cand_idx_list.append(ci)
    cand_indices = torch.cat(cand_idx_list, dim=0)

    # Scalars
    n_cands_per_sample = torch.tensor([b['n_cands'] for b in batch])
    n_vars_per_sample = torch.tensor(
        [b['var_feats'].shape[0] for b in batch])
    n_cons_per_sample = torch.tensor(
        [b['cons_feats'].shape[0] for b in batch])

    # S^N features: [n_open_before, lb, ub, n_nodes, sel_node_id]
    s_n_feats = torch.tensor([
        [b['n_open_before'], b['lb'], b['ub'],
         b['n_nodes'], b['sel_node_id']] for b in batch
    ]).float()

    # S^B features: [lp_objective, node_depth, node_bound, incumbent]
    s_b_feats = torch.tensor([
        [b['lp_objective'], b['node_depth'],
         b['node_bound'], b['incumbent']] for b in batch
    ]).float()

    return {
        # Static graph (batched)
        'cons_feats': cons_feats,
        'edge_idx': edge_idx,
        'edge_feats': edge_feats,
        'var_feats': var_feats,
        'n_cons_per_sample': n_cons_per_sample,
        'n_vars_per_sample': n_vars_per_sample,

        # Candidates
        'candidate_indices': cand_indices,
        'n_cands_per_sample': n_cands_per_sample,

        # State features
        's_N_feats': s_n_feats,
        's_B_feats': s_b_feats,

        # Actions and costs
        'selected_variable': torch.tensor(
            [b['selected_variable'] for b in batch]).long(),
        'cost': torch.tensor([b['cost'] for b in batch]).float(),
    }
