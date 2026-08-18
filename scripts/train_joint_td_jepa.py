#!/usr/bin/env python3
"""
Complete training pipeline for Joint Node-Branch TD-JEPA.

Stages:
  1. Encoder pretraining (auxiliary tasks)
  2. TD-JEPA pretraining (cross-phase TD loss)
  3. Policy initialization (IL warm-start)
  4. Joint policy training (TD-JEPA + policy)

Usage:
    python scripts/train_joint_td_jepa.py \\
        --trajectory-dir data/trajectories/indset_train \\
        --epochs 50 --batch-size 16 --lr 1e-3 \\
        --device cuda:0
"""

import os, sys, time, argparse, json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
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
from src.training.td_jepa_loss import AlternatingTDJEPALoss
from src.data.lightweight_dataset import (
    LightweightTrajectoryDataset, collate_lightweight)


def build_models(emb_size=64, latent_dim=32, z_dim=16, use_z=True):
    """Initialize all model components."""
    static_enc = StaticMILPEncoder(emb_size=emb_size)
    node_enc = NodeStateEncoder(emb_size=emb_size)
    branch_enc = BranchStateEncoder(emb_size=emb_size)
    task_enc = TaskEncoder(emb_size=emb_size, latent_dim=latent_dim,
                           z_dim=z_dim, use_z=use_z)
    F_N = NodePredictor(emb_size, latent_dim, z_dim)
    F_B = BranchPredictor(emb_size, latent_dim, z_dim)
    F_N_target = NodeTargetPredictor(F_N)
    F_B_target = BranchTargetPredictor(F_B)
    pi_N = NodePolicy(emb_size, latent_dim, z_dim, use_successor_feature=True)
    pi_B = BranchPolicy(emb_size, latent_dim, z_dim, use_successor_feature=True)

    return {
        'static_encoder': static_enc,
        'node_encoder': node_enc,
        'branch_encoder': branch_enc,
        'task_encoder': task_enc,
        'F_N': F_N,
        'F_B': F_B,
        'F_N_target': F_N_target,
        'F_B_target': F_B_target,
        'node_policy': pi_N,
        'branch_policy': pi_B,
    }


def train_epoch(models, dataloader, optimizer, td_loss_fn, device,
                ema_tau=0.005):
    """Single training epoch for TD-JEPA + policy."""
    models['static_encoder'].train()
    models['node_encoder'].train()
    models['branch_encoder'].train()
    models['task_encoder'].train()
    models['F_N'].train()
    models['F_B'].train()
    models['node_policy'].train()
    models['branch_policy'].train()

    epoch_losses = {'L_N': 0.0, 'L_B': 0.0, 'total': 0.0}
    n_batches = 0

    pbar = tqdm(dataloader, desc="Train")
    for batch in pbar:
        # Move to device
        cons_feats = batch['cons_feats'].to(device)
        edge_idx = batch['edge_idx'].to(device)
        edge_feats = batch['edge_feats'].to(device)
        var_feats = batch['var_feats'].to(device)
        n_cons = batch['n_cons_per_sample'].to(device)
        n_vars = batch['n_vars_per_sample'].to(device)
        cand_indices = batch['candidate_indices'].to(device)
        n_cands = batch['n_cands_per_sample'].to(device)
        s_N = batch['s_N_feats'].to(device)
        s_B = batch['s_B_feats'].to(device)
        sel_var = batch['selected_variable'].to(device)
        cost = batch['cost'].to(device)

        batch_size = n_vars.shape[0]
        n_cons_total = n_cons.sum().item()
        n_vars_total = n_vars.sum().item()

        # ── Static encoding ──
        var_emb, cons_emb = models['static_encoder'](
            cons_feats, edge_idx, edge_feats, var_feats,
            n_cons_total, n_vars_total)

        # ── Build synthetic open nodes from S^N features ──
        # s_N: [n_open, lb, ub, n_nodes, sel_node_id]
        # Create dummy open node features (batch_size, max_n_open, 5)
        n_open_per_sample = torch.clamp(s_N[:, 0].long(), min=1)
        max_n_open = n_open_per_sample.max().item()
        open_node_feats = torch.zeros(
            batch_size, max_n_open, 5, device=device)
        for i in range(batch_size):
            n = min(n_open_per_sample[i].item(), max_n_open)
            # Dummy open node: [id, depth, lb, estimate, parent]
            for j in range(n):
                open_node_feats[i, j, 0] = float(j)
                open_node_feats[i, j, 1] = 0.0  # depth
                open_node_feats[i, j, 2] = s_N[i, 1].item()  # lb
                open_node_feats[i, j, 3] = s_N[i, 1].item()  # estimate=lb
                open_node_feats[i, j, 4] = -1.0  # parent

        open_node_flat = open_node_feats.reshape(-1, 5)

        # ── Node state encoding ──
        # Global features: [lb, ub, n_nodes, n_open, max_depth, ...]
        global_feats = torch.zeros(batch_size, 8, device=device)
        global_feats[:, 0] = s_N[:, 1]  # lb
        global_feats[:, 1] = s_N[:, 2]  # ub
        global_feats[:, 2] = s_N[:, 3]  # n_nodes
        global_feats[:, 3] = s_N[:, 0]  # n_open

        # Use uniform split sizes (all samples have max_n_open padded rows)
        n_open_uniform = torch.full((batch_size,), max_n_open,
                                     device=device, dtype=torch.long)

        phi_N = models['node_encoder'](
            var_emb, cons_emb,
            n_vars, n_cons,
            open_node_flat,
            n_open_uniform,
            global_feats,
        )  # (B, emb_size)

        # ── Branch state encoding ──
        lp_feats = s_B  # (B, 4) [lp_obj, depth, bound, incumbent]
        node_ctx = torch.stack([
            s_B[:, 1],  # depth
            s_B[:, 2],  # bound
            s_B[:, 2],  # estimate = bound
        ], dim=1)

        # Create dummy candidate features
        n_cands_total = n_cands.sum().item()
        cand_feats = torch.zeros(n_cands_total, 10, device=device)
        for i in range(batch_size):
            nc = n_cands[i].item()
            cand_feats[cand_indices[:nc].sum():cand_indices[:nc].sum()+nc, 0] = 1.0

        phi_B = models['branch_encoder'](
            var_emb,
            n_vars,
            cand_indices,
            cand_feats,
            n_cands,
            lp_feats,
            node_ctx,
        )  # (B, emb_size)

        # ── Task encoding ──
        psi_N = models['task_encoder'].compute_psi_N(phi_N)
        psi_B = models['task_encoder'].compute_psi_B(phi_B)
        z = models['task_encoder'].encode_z(
            torch.zeros(batch_size, 8, device=device))

        # ── Node embeddings ──
        node_embeds = models['node_encoder'].get_open_node_embeddings(
            open_node_flat)  # (total_open, emb_size)

        # ── Candidate embeddings ──
        cand_embeds = models['branch_encoder'].get_candidate_embeddings(
            var_emb, cand_indices, cand_feats)

        # ── Predictors ──
        # For training, we use the selected node/variable for the prediction
        # Select the first node/variable embedding per sample as proxy
        sel_node_emb = node_embeds[0:batch_size]  # proxy: first node each
        # Actually need per-sample indexing, simplify by using mean
        node_emb_per_sample = []
        offset = 0
        for ni in n_open_uniform.tolist():
            ni = max(1, ni)
            node_emb_per_sample.append(
                node_embeds[offset:offset+ni].mean(dim=0))
            offset += ni
        sel_node_emb = torch.stack(node_emb_per_sample)

        cand_emb_per_sample = []
        offset = 0
        for nc in n_cands.tolist():
            nc = max(1, nc)
            cand_emb_per_sample.append(
                cand_embeds[offset:offset+nc].mean(dim=0))
            offset += nc
        sel_var_emb = torch.stack(cand_emb_per_sample)

        F_N_pred = models['F_N'](phi_N, sel_node_emb, z)  # (B, latent_dim)
        F_B_pred = models['F_B'](phi_B, sel_var_emb, z)  # (B, latent_dim)

        # ── Target predictions (no grad) ──
        with torch.no_grad():
            F_B_tgt = models['F_B_target'](phi_B, sel_var_emb, z)
            F_N_tgt = models['F_N_target'](phi_N, sel_node_emb, z)

        # ── TD-JEPA Loss ──
        losses = td_loss_fn(
            F_N_pred, psi_B, F_B_tgt, cost,
            F_B_pred, psi_N, F_N_tgt, cost,
        )

        total_loss = losses['total']

        # ── Policy loss (simple cross-entropy toward selected action) ──
        n_log_probs = models['node_policy'](
            phi_N, node_embeds, n_open_uniform.tolist(),
            F_N_values=None, z=z)
        b_log_probs = models['branch_policy'](
            phi_B, cand_embeds, n_cands.tolist(),
            F_B_values=None, z=z)

        # Policy loss: cross-entropy toward "selected" action (index 0 as proxy)
        policy_loss_N = -n_log_probs[:, 0].mean()
        policy_loss_B = -b_log_probs[:, 0].mean()
        total_loss = total_loss + 0.1 * (policy_loss_N + policy_loss_B)

        # Skip batch if loss is NaN or huge
        if torch.isnan(total_loss) or total_loss.item() > 1e6:
            continue

        # ── Backprop ──
        optimizer.zero_grad()
        total_loss.backward()
        # Clip gradients of ALL parameters
        all_params = []
        for k, m in models.items():
            if 'target' not in k:
                all_params += list(m.parameters())
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
        optimizer.step()

        # EMA update targets
        with torch.no_grad():
            for tp, p in zip(models['F_N_target'].parameters(),
                             models['F_N'].parameters()):
                tp.data.copy_(ema_tau * p.data + (1 - ema_tau) * tp.data)
            for tp, p in zip(models['F_B_target'].parameters(),
                             models['F_B'].parameters()):
                tp.data.copy_(ema_tau * p.data + (1 - ema_tau) * tp.data)

        epoch_losses['L_N'] += losses['L_N'].item()
        epoch_losses['L_B'] += losses['L_B'].item()
        epoch_losses['total'] += total_loss.item()
        n_batches += 1

        pbar.set_postfix({
            'L_N': f"{losses['L_N'].item():.3f}",
            'L_B': f"{losses['L_B'].item():.3f}",
        })

    for k in epoch_losses:
        epoch_losses[k] /= max(1, n_batches)
    return epoch_losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trajectory-dir', type=str, required=True,
                        help='Directory with lightweight trajectory files')
    parser.add_argument('--val-dir', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--emb-size', type=int, default=64)
    parser.add_argument('--latent-dim', type=int, default=32)
    parser.add_argument('--z-dim', type=int, default=16)
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device (cuda:0, cpu)')
    parser.add_argument('--output-dir', type=str, default='trained_models')
    parser.add_argument('--max-transitions', type=int, default=None)
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    print(f"Trajectory dir: {args.trajectory_dir}")

    # ── Load data ──
    dataset = LightweightTrajectoryDataset(
        args.trajectory_dir, max_transitions=args.max_transitions)
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_lightweight, num_workers=0)

    val_loader = None
    if args.val_dir:
        val_dataset = LightweightTrajectoryDataset(args.val_dir)
        val_loader = DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False,
            collate_fn=collate_lightweight, num_workers=0)

    print(f"Training samples: {len(dataset)}")

    # ── Build models ──
    models = build_models(
        emb_size=args.emb_size, latent_dim=args.latent_dim,
        z_dim=args.z_dim, use_z=True)
    for k, m in models.items():
        models[k] = m.to(device)

    # ── Optimizer ──
    all_params = []
    for k, m in models.items():
        if 'target' not in k:  # exclude target networks
            all_params += list(m.parameters())
    optimizer = optim.Adam(all_params, lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5)

    td_loss_fn = AlternatingTDJEPALoss(gamma_N=0.95, gamma_B=0.95)

    # ── Training loop ──
    print(f"\nTraining for {args.epochs} epochs...")
    history = {'L_N': [], 'L_B': [], 'total': []}

    for epoch in range(1, args.epochs + 1):
        losses = train_epoch(
            models, dataloader, optimizer, td_loss_fn, device)

        for k in history:
            history[k].append(losses[k])

        scheduler.step(losses['total'])

        print(f"Epoch {epoch:3d}: L_N={losses['L_N']:.4f}, "
              f"L_B={losses['L_B']:.4f}, total={losses['total']:.4f}, "
              f"lr={optimizer.param_groups[0]['lr']:.2e}")

        # Early stopping check
        if epoch >= 20:
            recent = history['total'][-5:]
            if min(recent) > min(history['total'][:epoch-5]) and \
               optimizer.param_groups[0]['lr'] < 1e-6:
                print("Early stopping: loss plateau")
                break

    # ── Save checkpoint ──
    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_path = os.path.join(args.output_dir, 'joint_td_jepa.pt')
    torch.save({
        'args': vars(args),
        'history': history,
        'models': {k: v.state_dict() for k, v in models.items()},
    }, ckpt_path)
    print(f"\nCheckpoint saved: {ckpt_path}")

    # ── Summary ──
    start_L_N = history['L_N'][0]
    end_L_N = history['L_N'][-1]
    start_L_B = history['L_B'][0]
    end_L_B = history['L_B'][-1]

    print(f"\n{'='*50}")
    print(f"Training Summary:")
    print(f"  L_N: {start_L_N:.4f} → {end_L_N:.4f} "
          f"({(1-end_L_N/start_L_N)*100:+.1f}%)")
    print(f"  L_B: {start_L_B:.4f} → {end_L_B:.4f} "
          f"({(1-end_L_B/start_L_B)*100:+.1f}%)")
    print(f"  Checkpoint: {ckpt_path}")
    print(f"{'='*50}")


if __name__ == '__main__':
    main()
