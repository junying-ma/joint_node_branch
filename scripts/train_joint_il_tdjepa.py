#!/usr/bin/env python3
"""
Stage 4: TD-JEPA Joint Training from IL Warm-start.

Loads IL-warm-started checkpoint, then continues training with:
  - Cross-phase TD-JEPA loss (L_N + L_B)
  - Auxiliary imitation losses that keep both direct policies aligned with
    the recorded expert actions while the encoders change
  - Static encoder can be frozen for stability

Input: IL warm-start checkpoint + trajectory data
Output: Joint TD-JEPA checkpoint
"""

import os, sys, time, argparse, pickle, gzip
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
from src.training.td_jepa_loss import AlternatingTDJEPALoss


def load_il_checkpoint(path, device, policy_mode='direct'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    schema_version = ckpt.get('feature_schema_version', 1)
    if schema_version != DYNAMIC_FEATURE_SCHEMA_VERSION:
        raise ValueError(
            f'IL checkpoint uses feature schema {schema_version}; expected '
            f'{DYNAMIC_FEATURE_SCHEMA_VERSION}. Recollect and retrain IL first.')
    policy_mode = ckpt.get('policy_mode', 'direct')
    if policy_mode != 'direct':
        raise ValueError('TD training currently requires a direct IL policy')

    a = ckpt['args']
    models = {
        'static_encoder': StaticMILPEncoder(emb_size=a['emb_size']),
        'node_encoder': NodeStateEncoder(emb_size=a['emb_size']),
        'branch_encoder': BranchStateEncoder(emb_size=a['emb_size']),
        'task_encoder': TaskEncoder(emb_size=a['emb_size'],
                                     latent_dim=a['latent_dim'],
                                     z_dim=a['z_dim'], use_z=True),
        'F_N': NodePredictor(a['emb_size'], a['latent_dim'], a['z_dim']),
        'F_B': BranchPredictor(a['emb_size'], a['latent_dim'], a['z_dim']),
    }
    use_successor_feature = policy_mode == 'successor_feature'
    models['node_policy'] = NodePolicy(
        a['emb_size'], a['latent_dim'], a['z_dim'],
        use_successor_feature=use_successor_feature)
    models['branch_policy'] = BranchPolicy(
        a['emb_size'], a['latent_dim'], a['z_dim'],
        use_successor_feature=use_successor_feature)
    for k, m in models.items():
        m.load_state_dict(ckpt['models'][k])
        m.to(device)

    # Start EMA targets from the loaded online predictors.  The IL stage does
    # not train predictors, so its independently stored target weights are not
    # meaningful TD initialization.
    models['F_N_target'] = NodeTargetPredictor(models['F_N']).to(device)
    models['F_B_target'] = BranchTargetPredictor(models['F_B']).to(device)
    return models


class TDJEPATrainer:
    def __init__(self, models, device, gamma_n=0.95, gamma_b=0.95,
                 freeze_static=False, ema_tau=0.005, il_weight=1.0,
                 cost_lambda=0.01):
        self.models = models
        self.device = device
        self.td_loss = AlternatingTDJEPALoss(
            gamma_n, gamma_b, use_cost_aware_discount=True,
            cost_lambda=cost_lambda)
        self.ema_tau = ema_tau
        self.il_weight = il_weight

        if freeze_static:
            for p in models['static_encoder'].parameters():
                p.requires_grad = False

    def train_epoch(self, dataloader, optimizer):
        for name, model in self.models.items():
            if name.endswith('_target'):
                model.eval()
            else:
                model.train()
        if not any(p.requires_grad for p in self.models['static_encoder'].parameters()):
            self.models['static_encoder'].eval()

        total_l_n, total_l_b = 0.0, 0.0
        total_il_n, total_il_b, n_batches = 0.0, 0.0, 0

        pbar = tqdm(dataloader, desc="TD-JEPA")
        for batch in pbar:
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            B = len(batch['n_vars'])

            # Static encoding
            var_emb, cons_emb = self.models['static_encoder'](
                batch['cons_feats'], batch['edge_idx'],
                batch['edge_feats'], batch['var_feats'],
                batch['n_cons'].sum().item(), batch['n_vars'].sum().item())

            # Node state
            phi_N = self.models['node_encoder'](
                var_emb, cons_emb, batch['n_vars'], batch['n_cons'],
                batch['open_feats'], batch['n_open'],
                batch['global_features'])

            # Branch state
            lp_feats = batch['lp_features']
            node_ctx = batch['node_context']
            phi_B = self.models['branch_encoder'](
                var_emb, batch['n_vars'], batch['cand_indices'],
                batch['cand_feats'], batch['n_cands'],
                lp_feats, node_ctx)

            # Task representations
            psi_N = self.models['task_encoder'].compute_psi_N(phi_N)
            psi_B = self.models['task_encoder'].compute_psi_B(phi_B)
            z = self.models['task_encoder'].encode_z(
                torch.zeros(B, 8, device=self.device))

            # Node and candidate embeddings
            n_emb = self.models['node_encoder'].get_open_node_embeddings(
                batch['open_feats'])
            c_emb = self.models['branch_encoder'].get_candidate_embeddings(
                var_emb, batch['cand_indices'], batch['cand_feats'])

            # Use the recorded actions rather than mean embeddings.
            n_cum = torch.cat([torch.zeros(1, dtype=torch.long, device=self.device),
                               batch['n_open'].cumsum(0)[:-1]])
            c_cum = torch.cat([torch.zeros(1, dtype=torch.long, device=self.device),
                               batch['n_cands'].cumsum(0)[:-1]])
            n_selected_idx = n_cum + batch['expert_node_idx']
            c_selected_idx = c_cum + batch['selected_variable']
            n_selected = n_emb[n_selected_idx]
            c_selected = c_emb[c_selected_idx]

            # Encode the actual post-branch node frontier for the branch TD
            # target.  The next node action is the best-bound index in that
            # recorded frontier, matching the collection policy.
            phi_N_next = self.models['node_encoder'](
                var_emb, cons_emb, batch['n_vars'], batch['n_cons'],
                batch['next_open_feats'], batch['next_n_open'],
                batch['next_global_features'])
            next_n_emb = self.models['node_encoder'].get_open_node_embeddings(
                batch['next_open_feats'])
            next_cum = torch.cat([
                torch.zeros(1, dtype=torch.long, device=self.device),
                batch['next_n_open'].cumsum(0)[:-1],
            ])
            next_selected = torch.stack([
                next_n_emb[next_cum[i] + batch['next_open_feats'][
                    next_cum[i]:next_cum[i] + batch['next_n_open'][i], 2
                ].argmin()]
                for i in range(B)
            ])

            # F_N and F_B predictions.  Successor-feature policy mode scores
            # every available action, so the deployed policy is trained on
            # the same cross-phase predictors optimized by the TD objective.
            use_sf = self.models['node_policy'].use_successor_feature
            F_N_all = None
            F_B_all = None
            if use_sf:
                phi_N_all = torch.repeat_interleave(
                    phi_N, batch['n_open'], dim=0)
                phi_B_all = torch.repeat_interleave(
                    phi_B, batch['n_cands'], dim=0)
                z_N_all = torch.repeat_interleave(
                    z, batch['n_open'], dim=0)
                z_B_all = torch.repeat_interleave(
                    z, batch['n_cands'], dim=0)
                F_N_all = self.models['F_N'](phi_N_all, n_emb, z_N_all)
                F_B_all = self.models['F_B'](phi_B_all, c_emb, z_B_all)
                F_N_pred = F_N_all[n_selected_idx]
                F_B_pred = F_B_all[c_selected_idx]
            else:
                F_N_pred = self.models['F_N'](phi_N, n_selected, z)
                F_B_pred = self.models['F_B'](phi_B, c_selected, z)

            # Target predictions (EMA)
            with torch.no_grad():
                F_B_tgt = self.models['F_B_target'](phi_B, c_selected, z)
                F_N_tgt = self.models['F_N_target'](
                    phi_N_next, next_selected, z)

            # TD losses
            losses = self.td_loss(
                F_N_pred, psi_B, F_B_tgt, torch.ones(B, device=self.device),
                F_B_pred, self.models['task_encoder'].compute_psi_N(phi_N_next),
                F_N_tgt, batch['cost'])

            # Keep the deployed direct policies trained while TD updates their
            # shared encoders.  This also makes policy parameter updates in the
            # joint stage explicit and testable.
            node_log_probs = self.models['node_policy'](
                phi_N, n_emb, batch['n_open'].tolist(),
                F_N_values=F_N_all, z=z if use_sf else None)
            branch_log_probs = self.models['branch_policy'](
                phi_B, c_emb, batch['n_cands'].tolist(),
                F_B_values=F_B_all, z=z if use_sf else None)
            il_node = F.nll_loss(
                node_log_probs, batch['expert_node_idx'])
            il_branch = F.nll_loss(
                branch_log_probs, batch['expert_variable_idx'])

            loss = (losses['total'] +
                    self.il_weight * (il_node + il_branch))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # EMA update
            with torch.no_grad():
                for tp, p in zip(self.models['F_N_target'].parameters(),
                                  self.models['F_N'].parameters()):
                    tp.data.copy_(self.ema_tau * p + (1 - self.ema_tau) * tp)
                for tp, p in zip(self.models['F_B_target'].parameters(),
                                  self.models['F_B'].parameters()):
                    tp.data.copy_(self.ema_tau * p + (1 - self.ema_tau) * tp)

            total_l_n += losses['L_N'].item()
            total_l_b += losses['L_B'].item()
            total_il_n += il_node.item()
            total_il_b += il_branch.item()
            n_batches += 1
            pbar.set_postfix({'L_N': f'{losses["L_N"].item():.4f}',
                               'L_B': f'{losses["L_B"].item():.4f}',
                               'IL_N': f'{il_node.item():.3f}',
                               'IL_B': f'{il_branch.item():.3f}'})

        return (total_l_n / n_batches, total_l_b / n_batches,
                total_il_n / n_batches, total_il_b / n_batches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--il-checkpoint', required=True)
    parser.add_argument('--trajectory-dir', nargs='+', required=True)
    parser.add_argument('--validation-trajectory-dir', nargs='+', default=None)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--output', required=True)
    parser.add_argument('--freeze-static', action='store_true')
    parser.add_argument('--max-transitions', type=int, default=500)
    parser.add_argument('--il-weight', type=float, default=1.0)
    parser.add_argument('--cost-lambda', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--policy-mode', default='direct',
                        choices=['direct', 'successor_feature'],
                        help='Policy scoring used during joint training/deployment')
    parser.add_argument('--selection-target', default='joint',
                        choices=['joint', 'node', 'branch'],
                        help='Validation metric used to select the checkpoint')
    args = parser.parse_args()

    device = args.device
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print(f"Loading IL checkpoint: {args.il_checkpoint}")
    models = load_il_checkpoint(
        args.il_checkpoint, device, policy_mode=args.policy_mode)

    # Load trajectory data
    from scripts.train_il_warmstart import (
        ILTrajectoryDataset,
        collate_il,
        evaluate_accuracy,
    )
    dataset = ILTrajectoryDataset(args.trajectory_dir, args.max_transitions)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                             collate_fn=collate_il, num_workers=0)
    print(f"Training samples: {len(dataset)}")
    validation_loader = None
    validation_dataset = None
    if args.validation_trajectory_dir:
        validation_dataset = ILTrajectoryDataset(
            args.validation_trajectory_dir, max_transitions=None)
        validation_loader = DataLoader(
            validation_dataset, batch_size=args.batch_size, shuffle=False,
            collate_fn=collate_il, num_workers=0)
        print(f"Validation samples: {len(validation_dataset)}")

    # Optimizer (all trainable params)
    trainable = [p for m in models.values() for p in m.parameters()
                 if p.requires_grad]
    optimizer = optim.Adam(trainable, lr=args.lr)

    trainer = TDJEPATrainer(
        models, device, freeze_static=args.freeze_static,
        il_weight=args.il_weight, cost_lambda=args.cost_lambda)

    print(f"TD-JEPA training for {args.epochs} epochs...")
    history = {
        'L_N': [], 'L_B': [], 'L_N_IL': [], 'L_B_IL': [],
        'validation_node_acc1': [], 'validation_branch_acc1': [],
    }
    best_score = -float('inf')
    best_epoch = 0
    best_metrics = None
    best_state = None

    for epoch in range(1, args.epochs + 1):
        l_n, l_b, il_n, il_b = trainer.train_epoch(dataloader, optimizer)
        history['L_N'].append(l_n)
        history['L_B'].append(l_b)
        history['L_N_IL'].append(il_n)
        history['L_B_IL'].append(il_b)

        validation_text = ''
        if validation_loader is not None and epoch % 5 == 0:
            na1, na3, ba1, ba3 = evaluate_accuracy(
                models, validation_loader, device)
            history['validation_node_acc1'].append(na1)
            history['validation_branch_acc1'].append(ba1)
            validation_text = (
                f", ValNode@1={na1:.1%}, ValBranch@1={ba1:.1%}")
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

        if epoch % 5 == 0:
            print(f"  Epoch {epoch:3d}: L_N={l_n:.4f}, L_B={l_b:.4f}, "
                  f"IL_N={il_n:.4f}, IL_B={il_b:.4f}{validation_text}")
        else:
            if epoch <= 5 or epoch == args.epochs:
                print(f"  Epoch {epoch:3d}: L_N={l_n:.4f}, L_B={l_b:.4f}, "
                      f"IL_N={il_n:.4f}, IL_B={il_b:.4f}")

    if best_state is not None:
        for name, model in models.items():
            model.load_state_dict(best_state[name])

    # Save validation-selected joint checkpoint.
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    torch.save({
        'args': vars(args),
        'history': history,
        'models': {k: v.state_dict() for k, v in models.items()},
        'il_checkpoint': args.il_checkpoint,
        'stage': 'joint_il_tdjepa',
        'policy_mode': args.policy_mode,
        'feature_schema_version': DYNAMIC_FEATURE_SCHEMA_VERSION,
        'branch_feature_names': BRANCH_FEATURE_NAMES,
        'n_train_samples': len(dataset),
        'n_validation_samples': (
            len(validation_dataset) if validation_dataset is not None else 0),
        'selected_epoch': best_epoch if best_state is not None else args.epochs,
        'selection_metric': args.selection_target,
        'selected_metrics': best_metrics,
    }, args.output)

    print(f"\nJoint IL+TD-JEPA saved to {args.output}")
    print(f"Final: L_N={history['L_N'][-1]:.4f}, L_B={history['L_B'][-1]:.4f}")
    if best_metrics is not None:
        print(f"Selected epoch {best_epoch}: "
              f"NodeAcc@1={best_metrics['node_acc1']:.1%}, "
              f"BranchAcc@1={best_metrics['branch_acc1']:.1%}")


if __name__ == '__main__':
    main()
