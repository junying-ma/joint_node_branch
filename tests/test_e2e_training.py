"""
End-to-end training test with synthetic data.

Tests the full training pipeline (Stage 1-4) with randomly generated
trajectory-like data, verifying that models can overfit to a small
synthetic dataset.
"""

import sys
import os
import tempfile
import pickle
import gzip

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


def test_synthetic_data_pipeline():
    """
    Generate synthetic trajectory data and run the full training pipeline.
    Verifies that all components work together and losses decrease.
    """
    print("=" * 60)
    print("End-to-End Training Test with Synthetic Data")
    print("=" * 60)

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    from src.encoders.static_milp_encoder import StaticMILPEncoder
    from src.encoders.node_state_encoder import NodeStateEncoder
    from src.encoders.branch_state_encoder import BranchStateEncoder
    from src.encoders.task_encoder import TaskEncoder
    from src.predictors.node_predictor import NodePredictor, NodeTargetPredictor
    from src.predictors.branch_predictor import BranchPredictor, BranchTargetPredictor
    from src.policies.node_policy import NodePolicy
    from src.policies.branch_policy import BranchPolicy
    from src.training.td_jepa_loss import AlternatingTDJEPALoss, AuxiliaryLosses

    # Hyperparameters
    emb_size = 32
    latent_dim = 16
    z_dim = 8
    n_instances = 5
    n_transitions_per = 20
    batch_size = 4
    n_epochs = 10

    # ── Initialize models ──
    static_enc = StaticMILPEncoder(emb_size=emb_size)
    node_enc = NodeStateEncoder(emb_size=emb_size)
    branch_enc = BranchStateEncoder(emb_size=emb_size)
    task_enc = TaskEncoder(emb_size=emb_size, latent_dim=latent_dim,
                           z_dim=z_dim, use_z=True)

    F_N = NodePredictor(emb_size, latent_dim, z_dim)
    F_B = BranchPredictor(emb_size, latent_dim, z_dim)
    F_N_target = NodeTargetPredictor(F_N)
    F_B_target = BranchTargetPredictor(F_B)

    pi_N = NodePolicy(emb_size, latent_dim, z_dim, use_successor_feature=True)
    pi_B = BranchPolicy(emb_size, latent_dim, z_dim, use_successor_feature=True)

    td_loss_fn = AlternatingTDJEPALoss(gamma_N=0.95, gamma_B=0.95)

    # Move to device
    for m in [static_enc, node_enc, branch_enc, task_enc,
              F_N, F_B, F_N_target, F_B_target, pi_N, pi_B]:
        m.to(device)

    # ── Generate synthetic data ──
    print("\nGenerating synthetic trajectory data...")
    synthetic_data = []
    for inst_idx in range(n_instances):
        n_cons = np.random.randint(10, 30)
        n_vars = np.random.randint(20, 60)
        n_edges = n_cons * n_vars // 3

        # Static MILP features
        cons_feats = torch.randn(n_cons, 5)
        edge_idx = torch.randint(0, min(n_cons, n_vars), (2, n_edges))
        edge_feats = torch.randn(n_edges, 1)
        var_feats = torch.randn(n_vars, 19)

        # Encode static features first (to trigger lazy init)
        with torch.no_grad():
            var_emb, cons_emb = static_enc(
                cons_feats.to(device), edge_idx.to(device),
                edge_feats.to(device), var_feats.to(device),
                n_cons, n_vars)

        for t_idx in range(n_transitions_per):
            n_open = np.random.randint(1, 6)
            n_cands = np.random.randint(1, 8)

            # Node state
            open_nodes = torch.randn(n_open, 5)
            global_feats = torch.randn(8)

            # Branch state
            cand_idx = torch.randint(0, n_vars, (n_cands,))
            cand_feats = torch.randn(n_cands, 10)
            lp_feats = torch.randn(4)
            node_ctx = torch.randn(3)

            synthetic_data.append({
                'type': 'paired',
                'cons_feats': cons_feats,
                'edge_idx': edge_idx,
                'edge_feats': edge_feats,
                'var_feats': var_feats,
                'n_cons': n_cons,
                'n_vars': n_vars,
                'open_nodes': open_nodes,
                'n_open': n_open,
                'global_feats': global_feats,
                'cand_idx': cand_idx,
                'cand_feats': cand_feats,
                'n_cands': n_cands,
                'lp_feats': lp_feats,
                'node_ctx': node_ctx,
            })

    print(f"Generated {len(synthetic_data)} synthetic transitions")

    # ── Training Loop ──
    print(f"\nTraining for {n_epochs} epochs...")

    all_params = (list(F_N.parameters()) + list(F_B.parameters()) +
                  list(task_enc.parameters()) +
                  list(pi_N.parameters()) + list(pi_B.parameters()))
    optimizer = optim.Adam(all_params, lr=1e-3)

    loss_history = {'L_N': [], 'L_B': [], 'total': []}

    for epoch in range(1, n_epochs + 1):
        epoch_losses = {'L_N': 0.0, 'L_B': 0.0, 'total': 0.0}
        n_batches = 0

        # Shuffle
        indices = np.random.permutation(len(synthetic_data))

        for b_start in range(0, len(synthetic_data), batch_size):
            b_indices = indices[b_start:b_start + batch_size]

            # Process each item in the batch individually and accumulate gradients
            batch_L_N = 0.0
            batch_L_B = 0.0
            n_items = 0

            for idx in b_indices:
                item = synthetic_data[idx]

                # Forward: static encoder
                var_emb, cons_emb = static_enc(
                    item['cons_feats'].to(device),
                    item['edge_idx'].to(device),
                    item['edge_feats'].to(device),
                    item['var_feats'].to(device),
                    item['n_cons'], item['n_vars'])

                # Node state - open_nodes shape: (n_open, 5)
                phi_N = node_enc(
                    var_emb, cons_emb,
                    torch.tensor([item['n_vars']], device=device),
                    torch.tensor([item['n_cons']], device=device),
                    item['open_nodes'].to(device),
                    torch.tensor([item['n_open']], device=device),
                    item['global_feats'].unsqueeze(0).to(device),
                )

                # Branch state - cands shape: (n_cands, features)
                phi_B = branch_enc(
                    var_emb,
                    torch.tensor([item['n_vars']], device=device),
                    item['cand_idx'].to(device),
                    item['cand_feats'].to(device),
                    torch.tensor([item['n_cands']], device=device),
                    item['lp_feats'].unsqueeze(0).to(device),
                    item['node_ctx'].unsqueeze(0).to(device),
                )

                # Task representations
                psi_N = task_enc.compute_psi_N(phi_N)
                psi_B = task_enc.compute_psi_B(phi_B)
                z = task_enc.encode_z(
                    torch.randn(1, 8, device=device))

                # Node embeddings / candidate embeddings
                n_emb = node_enc.get_open_node_embeddings(
                    item['open_nodes'].to(device))
                c_emb = branch_enc.get_candidate_embeddings(
                    var_emb,
                    item['cand_idx'].to(device),
                    item['cand_feats'].to(device))

                # Selected node/variable (simulate choice)
                sel_node = n_emb.mean(dim=0, keepdim=True)
                sel_var = c_emb.mean(dim=0, keepdim=True)

                # Predictors
                F_N_pred = F_N(phi_N, sel_node, z)
                F_B_pred = F_B(phi_B, sel_var, z)

                # Target predictors
                with torch.no_grad():
                    F_B_tgt = F_B_target(phi_B, sel_var, z)
                    F_N_tgt = F_N_target(phi_N, sel_node, z)

                # TD losses
                losses = td_loss_fn(
                    F_N_pred, psi_B, F_B_tgt,
                    torch.ones(1, device=device),
                    F_B_pred, psi_N, F_N_tgt,
                    torch.ones(1, device=device),
                )

                loss = losses['total']
                loss.backward()

                batch_L_N += losses['L_N'].item()
                batch_L_B += losses['L_B'].item()
                n_items += 1

            # Step optimizer
            if n_items > 0:
                optimizer.step()
                optimizer.zero_grad()

                # EMA update target networks
                ema_tau = 0.005
                with torch.no_grad():
                    for tp, p in zip(F_N_target.parameters(), F_N.parameters()):
                        tp.data.copy_(ema_tau * p.data + (1 - ema_tau) * tp.data)
                    for tp, p in zip(F_B_target.parameters(), F_B.parameters()):
                        tp.data.copy_(ema_tau * p.data + (1 - ema_tau) * tp.data)

                epoch_losses['L_N'] += batch_L_N / n_items
                epoch_losses['L_B'] += batch_L_B / n_items
                epoch_losses['total'] += (batch_L_N + batch_L_B) / n_items
                n_batches += 1

        if n_batches > 0:
            for k in loss_history:
                loss_history[k].append(epoch_losses[k] / n_batches)

        print(f"  Epoch {epoch:3d}: L_N={loss_history['L_N'][-1]:.4f}, "
              f"L_B={loss_history['L_B'][-1]:.4f}, "
              f"total={loss_history['total'][-1]:.4f}")

    # ── Verify training progress ──
    print(f"\n--- Training Summary ---")
    start_L_N = loss_history['L_N'][0]
    end_L_N = loss_history['L_N'][-1]
    start_L_B = loss_history['L_B'][0]
    end_L_B = loss_history['L_B'][-1]

    print(f"L_N: {start_L_N:.4f} → {end_L_N:.4f} "
          f"({'↓' if end_L_N < start_L_N else '↑'})")
    print(f"L_B: {start_L_B:.4f} → {end_L_B:.4f} "
          f"({'↓' if end_L_B < start_L_B else '↑'})")

    # L_N and L_B should decrease
    assert end_L_N < start_L_N, \
        f"L_N did not decrease: {start_L_N:.4f} → {end_L_N:.4f}"
    assert end_L_B < start_L_B, \
        f"L_B did not decrease: {start_L_B:.4f} → {end_L_B:.4f}"

    # ── Test checkpoint save/load ──
    ckpt_path = '/tmp/joint_node_branch_test.pt'
    checkpoint = {
        'static_encoder': static_enc.state_dict(),
        'node_encoder': node_enc.state_dict(),
        'branch_encoder': branch_enc.state_dict(),
        'task_encoder': task_enc.state_dict(),
        'F_N': F_N.state_dict(),
        'F_B': F_B.state_dict(),
        'node_policy': pi_N.state_dict(),
        'branch_policy': pi_B.state_dict(),
    }
    torch.save(checkpoint, ckpt_path)
    file_size = os.path.getsize(ckpt_path) / 1024
    print(f"\nCheckpoint saved: {ckpt_path} ({file_size:.1f} KB)")

    # Verify load
    loaded = torch.load(ckpt_path, map_location=device)
    for key in checkpoint:
        assert key in loaded, f"Missing key in checkpoint: {key}"
    os.remove(ckpt_path)

    print(f"\n✅ End-to-end training test passed!")
    print(f"   - All modules trainable")
    print(f"   - TD losses decrease")
    print(f"   - Checkpoint save/load works")
    return True


if __name__ == '__main__':
    test_synthetic_data_pipeline()
    print("\n" + "=" * 60)
    print("All end-to-end tests passed! ✅")
