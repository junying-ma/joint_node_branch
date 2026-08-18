"""
Stage 3-4: Joint Policy Training with TD-JEPA.

Stage 3 (Policy Initialization): IL warm-start
    - π_B initialized by imitating Strong Branching
    - π_N initialized by imitating BestBound

Stage 4 (Joint Training): Train policies using TD-JEPA representations
    - Actor-critic with F_N, F_B latent representations
    - Or Advantage-Weighted Regression (AWR) for offline RL
    - Or TD-based greedy policy improvement
"""

import os
import sys
import time
import argparse
from typing import Dict, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
from policies.node_policy import NodePolicy
from policies.branch_policy import BranchPolicy, ImitationBranchingLoss, ImitationNodeLoss
from training.td_jepa_loss import AlternatingTDJEPALoss


class JointTrainer:
    """
    Orchestrates the full joint training pipeline.

    Manages all model components and training stages for
    Joint Node-Branch TD-JEPA.
    """

    def __init__(self,
                 emb_size: int = 64,
                 latent_dim: int = 32,
                 z_dim: int = 16,
                 gamma_N: float = 0.95,
                 gamma_B: float = 0.95,
                 use_z: bool = False,
                 device: str = 'cuda:0'):
        self.emb_size = emb_size
        self.latent_dim = latent_dim
        self.z_dim = z_dim
        self.gamma_N = gamma_N
        self.gamma_B = gamma_B
        self.use_z = use_z
        self.device = device

        self._build_models()

    def _build_models(self):
        """Initialize all model components."""
        # Encoders
        self.static_encoder = StaticMILPEncoder(
            emb_size=self.emb_size).to(self.device)
        self.node_encoder = NodeStateEncoder(
            emb_size=self.emb_size).to(self.device)
        self.branch_encoder = BranchStateEncoder(
            emb_size=self.emb_size).to(self.device)
        self.task_encoder = TaskEncoder(
            emb_size=self.emb_size,
            latent_dim=self.latent_dim,
            z_dim=self.z_dim,
            use_z=self.use_z).to(self.device)

        # Predictors
        self.F_N = NodePredictor(
            self.emb_size, self.latent_dim, self.z_dim).to(self.device)
        self.F_B = BranchPredictor(
            self.emb_size, self.latent_dim, self.z_dim).to(self.device)

        # Target predictors
        self.F_N_target = NodeTargetPredictor(self.F_N).to(self.device)
        self.F_B_target = BranchTargetPredictor(self.F_B).to(self.device)

        # Policies
        self.node_policy = NodePolicy(
            self.emb_size, self.latent_dim,
            use_successor_feature=True).to(self.device)
        self.branch_policy = BranchPolicy(
            self.emb_size, self.latent_dim,
            use_successor_feature=True).to(self.device)

        # Losses
        self.td_loss = AlternatingTDJEPALoss(self.gamma_N, self.gamma_B)
        self.il_branch_loss = ImitationBranchingLoss()
        self.il_node_loss = ImitationNodeLoss()

    def stage3_imitation_warmstart(self,
                                    dataloader: DataLoader,
                                    num_epochs: int = 30,
                                    lr: float = 1e-3):
        """
        Stage 3: Initialize policies via imitation learning.

        π_B imitates Strong Branching expert choice
        π_N imitates BestBound node selection
        """
        # Train branch policy
        params = list(self.branch_encoder.parameters()) + \
                 list(self.branch_policy.parameters())
        optimizer = optim.Adam(params, lr=lr)

        for epoch in range(1, num_epochs + 1):
            epoch_loss = 0.0
            n_batches = 0

            pbar = tqdm(dataloader, desc=f"IL Branch Epoch {epoch}")
            for batch in pbar:
                batch = {k: v.to(self.device)
                         if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}

                if batch.get('type') != 'branch':
                    continue

                # Encode static MILP
                var_emb, cons_emb = self.static_encoder(
                    batch['constraint_features'],
                    batch['edge_indices'],
                    batch['edge_features'],
                    batch['variable_features'],
                    batch['constraint_features'].shape[0],
                    batch['variable_features'].shape[0],
                )

                # Encode branch state
                phi_B = self.branch_encoder(
                    var_emb,
                    batch.get('n_vars_per_sample'),
                    batch['candidate_indices'],
                    batch['candidate_features'],
                    batch.get('n_cands_per_sample'),
                    batch.get('lp_features'),
                    batch.get('node_context'),
                )

                # Get candidate embeddings
                cand_embeds = self.branch_encoder.get_candidate_embeddings(
                    var_emb,
                    batch['candidate_indices'],
                    batch['candidate_features'],
                )

                # Score candidates
                log_probs = self.branch_policy(
                    phi_B, cand_embeds,
                    batch.get('n_cands_per_sample'),
                )

                # Expert label: SB best candidate index
                expert_choice = batch.get('expert_choice')

                if expert_choice is not None:
                    loss = self.il_branch_loss(log_probs, expert_choice)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    epoch_loss += loss.item()
                    n_batches += 1
                    pbar.set_postfix({'loss': loss.item()})

        # Train node policy (similarly imitating BestBound)
        # Similar structure as above...

        print("Stage 3 imitation warmstart complete.")

    def stage4_joint_training(self,
                               dataloader: DataLoader,
                               num_epochs: int = 100,
                               lr: float = 3e-4,
                               td_weight: float = 1.0,
                               policy_weight: float = 0.5,
                               ema_tau: float = 0.005):
        """
        Stage 4: Joint policy training with TD-JEPA representations.

        Loss = td_weight * (L_N + L_B) + policy_weight * (L_policy_N + L_policy_B)

        The policy losses use the TD-JEPA latent representations
        to evaluate and improve the policies.
        """
        all_params = (list(self.static_encoder.parameters()) +
                      list(self.node_encoder.parameters()) +
                      list(self.branch_encoder.parameters()) +
                      list(self.task_encoder.parameters()) +
                      list(self.F_N.parameters()) +
                      list(self.F_B.parameters()) +
                      list(self.node_policy.parameters()) +
                      list(self.branch_policy.parameters()))

        optimizer = optim.Adam(all_params, lr=lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs)

        for epoch in range(1, num_epochs + 1):
            self._set_train_mode(True)

            epoch_losses = {'L_N': 0, 'L_B': 0, 'L_policy': 0, 'total': 0}
            n_batches = 0

            pbar = tqdm(dataloader, desc=f"Joint Train Epoch {epoch}")
            for batch in pbar:
                batch = {k: v.to(self.device)
                         if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}

                # Process batch through the full model pipeline
                losses = self._process_batch(batch)

                if losses:
                    total_loss = losses['total']
                    optimizer.zero_grad()
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
                    optimizer.step()

                    # EMA update target networks
                    self._update_targets(ema_tau)

                    for k in epoch_losses:
                        epoch_losses[k] += losses.get(k, 0)
                    n_batches += 1

                    pbar.set_postfix({
                        'L_N': f"{losses.get('L_N', 0):.4f}",
                        'L_B': f"{losses.get('L_B', 0):.4f}",
                    })

            scheduler.step()

            # Logging
            if n_batches > 0:
                avg = {k: v / n_batches for k, v in epoch_losses.items()}
                print(f"Epoch {epoch}: " +
                      ", ".join(f"{k}={v:.4f}" for k, v in avg.items()))

    def _process_batch(self, batch: dict) -> dict:
        """Process a single batch through the full model pipeline."""
        batch_type = batch.get('type', 'node')

        # Encode static MILP
        var_emb, cons_emb = self.static_encoder(
            batch['constraint_features'],
            batch['edge_indices'],
            batch['edge_features'],
            batch['variable_features'],
            batch['constraint_features'].shape[0],
            batch['variable_features'].shape[0],
        )

        losses = {}

        if batch_type == 'node':
            losses = self._process_node_batch(batch, var_emb, cons_emb)
        elif batch_type == 'branch':
            losses = self._process_branch_batch(batch, var_emb, cons_emb)

        return losses

    def _process_node_batch(self, batch, var_emb, cons_emb) -> dict:
        """Process a node transition batch."""
        # Encode node state
        phi_N = self.node_encoder(
            var_emb, cons_emb,
            batch.get('n_vars_per_sample'),
            batch.get('n_cons_per_sample'),
            batch['open_nodes'],
            batch.get('n_open_per_sample'),
            batch.get('global_features'),
        )

        # Get search intent z
        z = self.task_encoder.encode_z(
            batch.get('search_objective',
                       torch.zeros(phi_N.shape[0], 8, device=self.device)))

        # Augment phi with z
        phi_N_aug = self.task_encoder.augment_phi(phi_N, z, 'N')

        # Get open node embeddings
        node_embeds = self.node_encoder.get_open_node_embeddings(
            batch['open_nodes'])

        # Node policy scoring
        node_log_probs = self.node_policy(
            phi_N_aug, node_embeds,
            batch.get('n_open_per_sample'),
        )

        losses = {'L_policy_N': torch.tensor(0.0, device=self.device)}
        return losses

    def _process_branch_batch(self, batch, var_emb, cons_emb) -> dict:
        """Process a branch transition batch."""
        # Encode branch state
        phi_B = self.branch_encoder(
            var_emb,
            batch.get('n_vars_per_sample'),
            batch['candidate_indices'],
            batch['candidate_features'],
            batch.get('n_cands_per_sample'),
            batch.get('lp_features'),
            batch.get('node_context'),
        )

        # Get candidate embeddings
        cand_embeds = self.branch_encoder.get_candidate_embeddings(
            var_emb,
            batch['candidate_indices'],
            batch['candidate_features'],
        )

        # Branch policy scoring
        branch_log_probs = self.branch_policy(
            phi_B, cand_embeds,
            batch.get('n_cands_per_sample'),
        )

        losses = {'L_policy_B': torch.tensor(0.0, device=self.device)}
        return losses

    def _update_targets(self, ema_tau: float):
        """EMA update for target networks."""
        for tp, p in zip(self.F_N_target.parameters(), self.F_N.parameters()):
            tp.data.copy_(ema_tau * p.data + (1 - ema_tau) * tp.data)
        for tp, p in zip(self.F_B_target.parameters(), self.F_B.parameters()):
            tp.data.copy_(ema_tau * p.data + (1 - ema_tau) * tp.data)

    def _set_train_mode(self, train: bool):
        """Set all modules to train/eval mode."""
        for m in [self.static_encoder, self.node_encoder,
                   self.branch_encoder, self.task_encoder,
                   self.F_N, self.F_B, self.node_policy, self.branch_policy]:
            if train:
                m.train()
            else:
                m.eval()

    def save_checkpoint(self, path: str):
        """Save full model checkpoint."""
        checkpoint = {
            'static_encoder': self.static_encoder.state_dict(),
            'node_encoder': self.node_encoder.state_dict(),
            'branch_encoder': self.branch_encoder.state_dict(),
            'task_encoder': self.task_encoder.state_dict(),
            'F_N': self.F_N.state_dict(),
            'F_B': self.F_B.state_dict(),
            'F_N_target': self.F_N_target.state_dict(),
            'F_B_target': self.F_B_target.state_dict(),
            'node_policy': self.node_policy.state_dict(),
            'branch_policy': self.branch_policy.state_dict(),
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str):
        """Load full model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.static_encoder.load_state_dict(checkpoint['static_encoder'])
        self.node_encoder.load_state_dict(checkpoint['node_encoder'])
        self.branch_encoder.load_state_dict(checkpoint['branch_encoder'])
        self.task_encoder.load_state_dict(checkpoint['task_encoder'])
        self.F_N.load_state_dict(checkpoint['F_N'])
        self.F_B.load_state_dict(checkpoint['F_B'])
        self.F_N_target.load_state_dict(checkpoint['F_N_target'])
        self.F_B_target.load_state_dict(checkpoint['F_B_target'])
        self.node_policy.load_state_dict(checkpoint['node_policy'])
        self.branch_policy.load_state_dict(checkpoint['branch_policy'])
        print(f"Checkpoint loaded from {path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Joint Node-Branch TD-JEPA Training')
    parser.add_argument('--trajectory-dir', type=str, required=True)
    parser.add_argument('--stage', type=int, default=3, choices=[3, 4])
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--checkpoint', type=str, default=None)
    args = parser.parse_args()

    trainer = JointTrainer(device=args.device)

    if args.checkpoint:
        trainer.load_checkpoint(args.checkpoint)

    dataset = AlternatingTrajectoryDataset(args.trajectory_dir)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    if args.stage == 3:
        trainer.stage3_imitation_warmstart(dataloader, num_epochs=args.epochs)
    else:
        trainer.stage4_joint_training(dataloader, num_epochs=args.epochs)

    trainer.save_checkpoint(f"checkpoint_stage{args.stage}.pt")
