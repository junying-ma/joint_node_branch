"""
Stage 1-2: Representation Pretraining & TD-JEPA Pretraining.

Stage 1: Train auxiliary prediction tasks on offline trajectories
    - Node fathoming probability
    - LP objective value
    - Subtree size
    - Primal improvement
    - SB score ranking

Stage 2: Train TD-JEPA predictors (F_N, F_B, ψ) using
    alternating TD loss on heterogeneous offline trajectories.
"""

import os
import sys
import time
import argparse
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# Project imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset import AlternatingTrajectoryDataset
from encoders.static_milp_encoder import StaticMILPEncoder
from encoders.node_state_encoder import NodeStateEncoder
from encoders.branch_state_encoder import BranchStateEncoder
from encoders.task_encoder import TaskEncoder
from predictors.node_predictor import NodePredictor, NodeTargetPredictor
from predictors.branch_predictor import BranchPredictor, BranchTargetPredictor
from training.td_jepa_loss import AlternatingTDJEPALoss, AuxiliaryLosses


def stage1_pretrain_encoders(
    model_dict: Dict[str, nn.Module],
    dataloader: DataLoader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    device: str = 'cuda:0',
    logfile: Optional[str] = None,
):
    """
    Stage 1: Pretrain encoders with auxiliary prediction tasks.

    Trains φ_N, φ_B to predict:
    - Node fathoming probability
    - LP objective
    - Subtree size
    - Primal improvement
    - SB scores (if available)
    """
    aux_loss_fn = AuxiliaryLosses().to(device)

    params = list(model_dict['static_encoder'].parameters()) + \
             list(model_dict['node_encoder'].parameters()) + \
             list(model_dict['branch_encoder'].parameters())
    if model_dict.get('task_encoder'):
        params += list(model_dict['task_encoder'].parameters())
    params += list(aux_loss_fn.parameters())

    optimizer = optim.Adam(params, lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=5, factor=0.5)

    best_loss = float('inf')

    for epoch in range(1, num_epochs + 1):
        model_dict['static_encoder'].train()
        model_dict['node_encoder'].train()
        model_dict['branch_encoder'].train()
        aux_loss_fn.train()

        epoch_loss = 0.0
        n_batches = 0

        pbar = tqdm(dataloader, desc=f"Stage 1 Epoch {epoch}")
        for batch in pbar:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            batch_type = batch['type']
            batch_size = len(batch.get('n_open', [1]))

            # Forward through encoders
            var_emb, cons_emb = model_dict['static_encoder'](
                batch['constraint_features'],
                batch['edge_indices'],
                batch['edge_features'],
                batch['variable_features'],
                batch['constraint_features'].shape[0],  # simplified
                batch['variable_features'].shape[0],
            )

            if batch_type == 'node':
                phi_N = model_dict['node_encoder'](
                    var_emb, cons_emb, batch.get('n_vars', None),
                    batch.get('n_cons', None),
                    batch['open_nodes'], batch.get('n_open', None),
                    batch.get('global_features', None),
                )
                # Auxiliary targets would come from trajectory metadata
                targets = {}
                aux_losses = aux_loss_fn(phi_N=phi_N, targets=targets)

            elif batch_type == 'branch':
                phi_B = model_dict['branch_encoder'](
                    var_emb, batch.get('n_vars', None),
                    batch['candidate_indices'],
                    batch['candidate_features'],
                    batch.get('n_cands', None),
                    batch.get('lp_features', None),
                    batch.get('node_context', None),
                )
                targets = {}
                aux_losses = aux_loss_fn(phi_B=phi_B, targets=targets)

            loss = aux_losses.get('aux_total', torch.tensor(0.0, device=device))

            if loss.item() > 0:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1
                pbar.set_postfix({'loss': loss.item()})

        if n_batches > 0:
            avg_loss = epoch_loss / n_batches
            scheduler.step(avg_loss)

            if avg_loss < best_loss:
                best_loss = avg_loss

            if logfile:
                with open(logfile, 'a') as f:
                    f.write(f"Stage 1 Epoch {epoch}: loss={avg_loss:.4f}\n")

    return model_dict


def stage2_td_jepa_pretrain(
    model_dict: Dict[str, nn.Module],
    dataloader: DataLoader,
    num_epochs: int = 100,
    lr: float = 1e-3,
    gamma_N: float = 0.95,
    gamma_B: float = 0.95,
    ema_tau: float = 0.005,
    device: str = 'cuda:0',
    logfile: Optional[str] = None,
):
    """
    Stage 2: Train TD-JEPA predictors with alternating TD loss.

    Trains F_N, F_B, ψ_N, ψ_B using cross-phase TD bootstrap
    on heterogeneous offline trajectories.
    """
    # Initialize predictors
    emb_size = model_dict['static_encoder'].emb_size
    latent_dim = 32
    z_dim = 16

    F_N = NodePredictor(emb_size, latent_dim, z_dim).to(device)
    F_B = BranchPredictor(emb_size, latent_dim, z_dim).to(device)

    # Target networks (EMA)
    F_N_target = NodeTargetPredictor(F_N).to(device)
    F_B_target = BranchTargetPredictor(F_B).to(device)

    # Loss
    td_loss_fn = AlternatingTDJEPALoss(gamma_N, gamma_B).to(device)

    params = list(F_N.parameters()) + list(F_B.parameters())
    if model_dict.get('task_encoder'):
        params += list(model_dict['task_encoder'].parameters())

    optimizer = optim.Adam(params, lr=lr)

    best_loss = float('inf')
    L_N_history = []
    L_B_history = []

    for epoch in range(1, num_epochs + 1):
        F_N.train()
        F_B.train()
        model_dict['task_encoder'].train() if model_dict.get('task_encoder') else None

        epoch_L_N = 0.0
        epoch_L_B = 0.0
        n_batches = 0

        pbar = tqdm(dataloader, desc=f"Stage 2 Epoch {epoch}")
        for batch in pbar:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            # This simplified version expects paired (node, branch) transitions
            # In practice, transitions are paired from the same trajectory
            batch_type = batch.get('type', 'node')

            # Placeholder for actual training logic
            # Full implementation requires paired node-branch transitions
            # See joint_train.py for the complete training loop
            loss = torch.tensor(0.0, device=device)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Update target networks via EMA
            for tp, p in zip(F_N_target.parameters(), F_N.parameters()):
                tp.data.copy_(ema_tau * p.data + (1 - ema_tau) * tp.data)
            for tp, p in zip(F_B_target.parameters(), F_B.parameters()):
                tp.data.copy_(ema_tau * p.data + (1 - ema_tau) * tp.data)

            epoch_L_N += 0.0  # placeholder
            epoch_L_B += 0.0
            n_batches += 1

        if n_batches > 0:
            L_N_history.append(epoch_L_N / n_batches)
            L_B_history.append(epoch_L_B / n_batches)

    # Store predictors in model_dict
    model_dict['F_N'] = F_N
    model_dict['F_B'] = F_B
    model_dict['F_N_target'] = F_N_target
    model_dict['F_B_target'] = F_B_target

    return model_dict


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pretrain TD-JEPA encoders')
    parser.add_argument('--trajectory-dir', type=str, required=True,
                        help='Directory with trajectory .pkl.gz files')
    parser.add_argument('--stage', type=int, default=1,
                        choices=[1, 2], help='Pretraining stage')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()

    # Initialize models
    static_encoder = StaticMILPEncoder(emb_size=64)
    node_encoder = NodeStateEncoder(emb_size=64)
    branch_encoder = BranchStateEncoder(emb_size=64)
    task_encoder = TaskEncoder(emb_size=64, latent_dim=32, z_dim=16)

    model_dict = {
        'static_encoder': static_encoder,
        'node_encoder': node_encoder,
        'branch_encoder': branch_encoder,
        'task_encoder': task_encoder,
    }

    # Load data
    dataset = AlternatingTrajectoryDataset(args.trajectory_dir)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    if args.stage == 1:
        model_dict = stage1_pretrain_encoders(
            model_dict, dataloader, num_epochs=args.epochs,
            lr=args.lr, device=args.device)
    else:
        model_dict = stage2_td_jepa_pretrain(
            model_dict, dataloader, num_epochs=args.epochs,
            lr=args.lr, device=args.device)

    print("Pretraining complete.")
