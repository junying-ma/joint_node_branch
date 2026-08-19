#!/usr/bin/env python3
"""
Stage 3: IL Warm-start Training.

Trains π_N to imitate best-bound node selection and
π_B to imitate max-fractionality variable selection.

Uses IL-labeled trajectories collected by collect_trajectories_il.py.

After IL warm-start, the policies have basic discrimination ability
(no longer near-uniform), providing a strong initialization for
TD-JEPA joint training (Stage 4).
"""

import os, sys, time, argparse, pickle, gzip
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.encoders.static_milp_encoder import StaticMILPEncoder
from src.encoders.node_state_encoder import NodeStateEncoder
from src.encoders.branch_state_encoder import BranchStateEncoder
from src.encoders.task_encoder import TaskEncoder
from src.predictors.node_predictor import NodePredictor, NodeTargetPredictor
from src.predictors.branch_predictor import BranchPredictor, BranchTargetPredictor
from src.policies.node_policy import NodePolicy
from src.policies.branch_policy import BranchPolicy
from src.scip_plugins.dynamic_features import (
    BRANCH_FEATURE_NAMES,
    DYNAMIC_FEATURE_SCHEMA_VERSION,
)


class ILTrajectoryDataset(Dataset):
    """Dataset for IL warm-start from labeled trajectories."""

    def __init__(self, trajectory_dir, max_transitions=None):
        trajectory_dirs = ([trajectory_dir] if isinstance(trajectory_dir, str)
                           else trajectory_dir)
        self.files = [
            (directory, fname)
            for directory in trajectory_dirs
            for fname in sorted(os.listdir(directory))
            if fname.endswith('.pkl.gz')
        ]
        self.index = []
        self.trajectories = []

        for directory, fname in self.files:
            fpath = os.path.join(directory, fname)
            with gzip.open(fpath, 'rb') as f:
                traj = pickle.load(f)
            schema_version = traj.get('feature_schema_version', 1)
            if schema_version != DYNAMIC_FEATURE_SCHEMA_VERSION:
                raise ValueError(
                    f'{fpath} uses feature schema {schema_version}; expected '
                    f'{DYNAMIC_FEATURE_SCHEMA_VERSION}. Recollect trajectories '
                    'before training.')
            for tidx, trans in enumerate(traj['transitions']):
                if 'expert_node_idx' in trans and 'expert_variable_idx' in trans:
                    self.index.append((len(self.trajectories), tidx))
                if max_transitions and len(self.index) >= max_transitions:
                    break
            self.trajectories.append(traj)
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
            'cons_feats': torch.from_numpy(static['cons_feats']).float(),
            'edge_idx': torch.from_numpy(static['edge_idx']).long(),
            'edge_feats': torch.from_numpy(static['edge_feats']).float(),
            'var_feats': torch.from_numpy(static['var_feats']).float(),
            'n_open': trans['node_features'].shape[0],
            'node_features': torch.from_numpy(trans['node_features']).float(),
            'global_features': torch.from_numpy(trans['global_features']).float(),
            'next_node_features': torch.from_numpy(trans['next_node_features']).float(),
            'next_global_features': torch.from_numpy(trans['next_global_features']).float(),
            'next_n_open': trans['next_node_features'].shape[0],
            'n_cands': trans['n_cands'],
            'candidate_indices': torch.from_numpy(trans['candidate_indices']).long(),
            'candidate_features': torch.from_numpy(trans['candidate_features']).float(),
            'lp_features': torch.from_numpy(trans['lp_features']).float(),
            'node_context': torch.from_numpy(trans['node_context']).float(),
            # Expert labels
            'expert_node_idx': trans['expert_node_idx'],
            'expert_variable_idx': trans['expert_variable_idx'],
            'selected_variable': trans['selected_variable'],
            'cost': trans['cost'],
        }


def collate_il(batch):
    if not batch:
        return {}

    n_cons_cum = np.cumsum([0] + [b['cons_feats'].shape[0] for b in batch])
    n_vars_cum = np.cumsum([0] + [b['var_feats'].shape[0] for b in batch])

    cons_feats = torch.cat([b['cons_feats'] for b in batch], dim=0)
    var_feats = torch.cat([b['var_feats'] for b in batch], dim=0)
    edge_idx_list, edge_feats_list = [], []
    for i, b in enumerate(batch):
        ei = b['edge_idx'].clone()
        ei[0] += n_cons_cum[i]
        ei[1] += n_vars_cum[i]
        edge_idx_list.append(ei)
        edge_feats_list.append(b['edge_feats'])
    edge_idx = torch.cat(edge_idx_list, dim=1)
    edge_feats = torch.cat(edge_feats_list, dim=0)

    cand_idx_list = []
    for i, b in enumerate(batch):
        ci = b['candidate_indices'].clone()
        ci = ci + n_vars_cum[i]
        cand_idx_list.append(ci)
    cand_indices = torch.cat(cand_idx_list, dim=0)

    # Keep the real variable-size open-node and candidate sets.  The encoders
    # already consume per-sample counts, so padding would create fake actions.
    open_feats = torch.cat([b['node_features'] for b in batch], dim=0)
    next_open_feats = torch.cat([b['next_node_features'] for b in batch], dim=0)
    cand_feats = torch.cat([b['candidate_features'] for b in batch], dim=0)
    n_open = torch.tensor([b['n_open'] for b in batch]).long()
    next_n_open = torch.tensor([b['next_n_open'] for b in batch]).long()
    n_cands = torch.tensor([b['n_cands'] for b in batch]).long()
    lp_features = torch.stack([b['lp_features'] for b in batch]).float()
    node_context = torch.stack([b['node_context'] for b in batch]).float()
    global_features = torch.stack([b['global_features'] for b in batch]).float()
    next_global_features = torch.stack([b['next_global_features'] for b in batch]).float()

    return {
        'cons_feats': cons_feats,
        'edge_idx': edge_idx,
        'edge_feats': edge_feats,
        'var_feats': var_feats,
        'n_cons': torch.tensor([b['cons_feats'].shape[0] for b in batch]),
        'n_vars': torch.tensor([b['var_feats'].shape[0] for b in batch]),
        'cand_indices': cand_indices,
        'cand_feats': cand_feats,
        'n_cands': n_cands,
        'n_open': n_open,
        'open_feats': open_feats,
        'next_open_feats': next_open_feats,
        'next_n_open': next_n_open,
        'global_features': global_features,
        'next_global_features': next_global_features,
        'lp_features': lp_features,
        'node_context': node_context,
        'selected_variable': torch.tensor(
            [b.get('selected_variable', b['expert_variable_idx']) for b in batch]).long(),
        'cost': torch.tensor([b.get('cost', 1.0) for b in batch]).float(),
        'expert_node_idx': torch.tensor([b['expert_node_idx'] for b in batch]).long(),
        'expert_variable_idx': torch.tensor([b['expert_variable_idx'] for b in batch]).long(),
    }


def build_models(emb_size=64, latent_dim=32, z_dim=16):
    node_predictor = NodePredictor(emb_size, latent_dim, z_dim)
    branch_predictor = BranchPredictor(emb_size, latent_dim, z_dim)
    models = {
        'static_encoder': StaticMILPEncoder(emb_size=emb_size),
        'node_encoder': NodeStateEncoder(emb_size=emb_size),
        'branch_encoder': BranchStateEncoder(emb_size=emb_size),
        'task_encoder': TaskEncoder(emb_size=emb_size, latent_dim=latent_dim,
                                     z_dim=z_dim, use_z=True),
        'F_N': node_predictor,
        'F_B': branch_predictor,
        'F_N_target': NodeTargetPredictor(node_predictor),
        'F_B_target': BranchTargetPredictor(branch_predictor),
        'node_policy': NodePolicy(emb_size, latent_dim, z_dim,
                                   use_successor_feature=False),
        'branch_policy': BranchPolicy(emb_size, latent_dim, z_dim,
                                       use_successor_feature=False),
    }
    return models


def train_il(models, dataloader, optimizer, device):
    """One epoch of IL training for both policies."""
    for m in models.values():
        m.train()

    total_loss_n, total_loss_b, n_batches = 0.0, 0.0, 0
    ce_loss = nn.CrossEntropyLoss()

    pbar = tqdm(dataloader, desc="IL Train")
    for batch in pbar:
        cons = batch['cons_feats'].to(device)
        eidx = batch['edge_idx'].to(device)
        efeat = batch['edge_feats'].to(device)
        vfeat = batch['var_feats'].to(device)
        n_cons = batch['n_cons'].to(device)
        n_vars = batch['n_vars'].to(device)
        cand_idx = batch['cand_indices'].to(device)
        cand_feat = batch['cand_feats'].to(device)
        n_cands = batch['n_cands'].to(device)
        n_open = batch['n_open'].to(device)
        open_feats = batch['open_feats'].to(device)
        expert_node = batch['expert_node_idx'].to(device)
        expert_var = batch['expert_variable_idx'].to(device)

        B = len(n_vars)
        n_cons_total = n_cons.sum().item()
        n_vars_total = n_vars.sum().item()

        # Static encoding
        var_emb, cons_emb = models['static_encoder'](
            cons, eidx, efeat, vfeat, n_cons_total, n_vars_total)

        # ── Node policy IL loss ──
        global_feats = batch['global_features'].to(device)
        phi_N = models['node_encoder'](
            var_emb, cons_emb, n_vars, n_cons,
            open_feats, n_open, global_feats)
        node_embeds = models['node_encoder'].get_open_node_embeddings(open_feats)

        node_log_probs = models['node_policy'](
            phi_N, node_embeds, n_open.tolist())

        loss_n = ce_loss(node_log_probs, expert_node)

        # ── Branch policy IL loss ──
        lp_feats = batch['lp_features'].to(device)
        node_ctx = batch['node_context'].to(device)

        phi_B = models['branch_encoder'](
            var_emb, n_vars, cand_idx, cand_feat,
            n_cands, lp_feats, node_ctx)

        cand_embeds = models['branch_encoder'].get_candidate_embeddings(
            var_emb, cand_idx, cand_feat)

        branch_log_probs = models['branch_policy'](
            phi_B, cand_embeds, n_cands.tolist())

        loss_b = ce_loss(branch_log_probs, expert_var)

        # ── Backprop (combined to avoid graph reuse issues) ──
        total_loss = loss_n + loss_b
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        total_loss_n += loss_n.item()
        total_loss_b += loss_b.item()
        n_batches += 1
        pbar.set_postfix({'L_N_IL': f'{loss_n.item():.3f}',
                           'L_B_IL': f'{loss_b.item():.3f}'})

    return total_loss_n / max(1, n_batches), total_loss_b / max(1, n_batches)


def evaluate_accuracy(models, dataloader, device):
    """Evaluate top-1 and top-3 accuracy of IL-trained policies."""
    for m in models.values():
        m.eval()

    node_acc1, node_acc3 = 0.0, 0.0
    branch_acc1, branch_acc3 = 0.0, 0.0
    n_samples = 0

    with torch.no_grad():
        for batch in dataloader:
            cons = batch['cons_feats'].to(device)
            eidx = batch['edge_idx'].to(device)
            efeat = batch['edge_feats'].to(device)
            vfeat = batch['var_feats'].to(device)
            n_cons = batch['n_cons'].to(device)
            n_vars = batch['n_vars'].to(device)
            cand_idx = batch['cand_indices'].to(device)
            cand_feat = batch['cand_feats'].to(device)
            n_cands = batch['n_cands'].to(device)
            n_open = batch['n_open'].to(device)
            open_feats = batch['open_feats'].to(device)
            expert_node = batch['expert_node_idx'].to(device)
            expert_var = batch['expert_variable_idx'].to(device)

            B = len(n_vars)
            n_cons_total = n_cons.sum().item()
            n_vars_total = n_vars.sum().item()
            var_emb, cons_emb = models['static_encoder'](
                cons, eidx, efeat, vfeat, n_cons_total, n_vars_total)

            # Node accuracy
            global_feats = batch['global_features'].to(device)
            phi_N = models['node_encoder'](
                var_emb, cons_emb, n_vars, n_cons,
                open_feats, n_open, global_feats)
            node_embeds = models['node_encoder'].get_open_node_embeddings(open_feats)
            node_log_probs = models['node_policy'](
                phi_N, node_embeds, n_open.tolist())

            for i in range(B):
                en = expert_node[i].item()
                _, topk = node_log_probs[i, :n_open[i]].topk(min(3, n_open[i].item()))
                if topk[0].item() == en:
                    node_acc1 += 1
                if en in topk.tolist():
                    node_acc3 += 1
                n_samples += 1

            # Branch accuracy
            lp_feats = batch['lp_features'].to(device)
            node_ctx = batch['node_context'].to(device)
            phi_B = models['branch_encoder'](
                var_emb, n_vars, cand_idx, cand_feat, n_cands, lp_feats, node_ctx)
            cand_embeds = models['branch_encoder'].get_candidate_embeddings(
                var_emb, cand_idx, cand_feat)
            branch_log_probs = models['branch_policy'](
                phi_B, cand_embeds, n_cands.tolist())

            for i in range(B):
                ev = expert_var[i].item()
                _, topk = branch_log_probs[i, :n_cands[i]].topk(min(3, n_cands[i].item()))
                if topk[0].item() == ev:
                    branch_acc1 += 1
                if ev in topk.tolist():
                    branch_acc3 += 1

    n = max(1, n_samples)
    return node_acc1 / n, node_acc3 / n, branch_acc1 / n, branch_acc3 / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trajectory-dir', nargs='+', required=True)
    parser.add_argument('--validation-trajectory-dir', nargs='+', default=None)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--emb-size', type=int, default=64)
    parser.add_argument('--latent-dim', type=int, default=32)
    parser.add_argument('--z-dim', type=int, default=16)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--max-transitions', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--selection-target', default='joint',
                        choices=['joint', 'node', 'branch'],
                        help='Validation metric used to select the checkpoint')
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print(f"Device: {device}")
    print(f"Trajectory dir: {args.trajectory_dir}")

    dataset = ILTrajectoryDataset(args.trajectory_dir, args.max_transitions)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                             collate_fn=collate_il, num_workers=0)
    print(f"Training samples: {len(dataset)}")

    evaluation_loader = dataloader
    evaluation_name = 'train'
    validation_dataset = None
    if args.validation_trajectory_dir:
        validation_dataset = ILTrajectoryDataset(
            args.validation_trajectory_dir, max_transitions=None)
        evaluation_loader = DataLoader(
            validation_dataset, batch_size=args.batch_size, shuffle=False,
            collate_fn=collate_il, num_workers=0)
        evaluation_name = 'validation'
        print(f"Validation samples: {len(validation_dataset)}")

    models = build_models(args.emb_size, args.latent_dim, args.z_dim)
    for k, m in models.items():
        models[k] = m.to(device)

    # Combined optimizer for all trainable params
    all_params = (list(models['static_encoder'].parameters()) +
                  list(models['node_encoder'].parameters()) +
                  list(models['branch_encoder'].parameters()) +
                  list(models['node_policy'].parameters()) +
                  list(models['branch_policy'].parameters()))
    optimizer = optim.Adam(all_params, lr=args.lr)

    print(f"\nTraining for {args.epochs} epochs...")
    best_score = -float('inf')
    best_epoch = 0
    best_metrics = None
    best_state = None
    history = {'L_N_IL': [], 'L_B_IL': [],
               'node_acc1': [], 'branch_acc1': []}

    for epoch in range(1, args.epochs + 1):
        l_n, l_b = train_il(models, dataloader, optimizer, device)

        history['L_N_IL'].append(l_n)
        history['L_B_IL'].append(l_b)

        # Evaluate every 5 epochs
        if epoch % 5 == 0:
            na1, na3, ba1, ba3 = evaluate_accuracy(
                models, evaluation_loader, device)
            history['node_acc1'].append(na1)
            history['branch_acc1'].append(ba1)
            if args.selection_target == 'node':
                selection_score = na1
            elif args.selection_target == 'branch':
                selection_score = ba1
            else:
                selection_score = na1 + ba1
            if selection_score > best_score:
                best_score = selection_score
                best_epoch = epoch
                best_metrics = {
                    'node_acc1': na1,
                    'node_acc3': na3,
                    'branch_acc1': ba1,
                    'branch_acc3': ba3,
                }
                best_state = {
                    name: {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    for name, model in models.items()
                }
            print(f"Epoch {epoch:3d}: L_N_IL={l_n:.4f}, L_B_IL={l_b:.4f} | "
                  f"{evaluation_name} "
                  f"NodeAcc@1={na1:.1%}@3={na3:.1%} "
                  f"BranchAcc@1={ba1:.1%}@3={ba3:.1%}")
        else:
            print(f"Epoch {epoch:3d}: L_N_IL={l_n:.4f}, L_B_IL={l_b:.4f}")

    if best_state is not None:
        for name, model in models.items():
            model.load_state_dict(best_state[name])

    # Save the validation-selected IL checkpoint.
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    torch.save({
        'args': vars(args),
        'history': history,
        'models': {k: v.state_dict() for k, v in models.items()},
        'stage': 'il_warmstart',
        'policy_mode': 'direct',
        'feature_schema_version': DYNAMIC_FEATURE_SCHEMA_VERSION,
        'branch_feature_names': BRANCH_FEATURE_NAMES,
        'n_train_samples': len(dataset),
        'n_validation_samples': (
            len(validation_dataset) if validation_dataset is not None else 0),
        'accuracy_split': evaluation_name,
        'selected_epoch': best_epoch if best_state is not None else args.epochs,
        'selection_metric': args.selection_target,
        'selected_metrics': best_metrics,
    }, args.output)

    print(f"\nIL warm-start complete. Checkpoint saved to {args.output}")
    print(f"Final: L_N_IL={history['L_N_IL'][-1]:.4f}, "
          f"L_B_IL={history['L_B_IL'][-1]:.4f}")
    if best_metrics is not None:
        print(f"Selected epoch {best_epoch}: "
              f"NodeAcc@1={best_metrics['node_acc1']:.1%}, "
              f"BranchAcc@1={best_metrics['branch_acc1']:.1%}")


if __name__ == '__main__':
    main()
