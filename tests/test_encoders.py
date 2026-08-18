"""
Unit tests for encoder modules.

Verifies input/output dimensions, forward pass correctness,
and static embedding caching.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np

from src.encoders.static_milp_encoder import StaticMILPEncoder
from src.encoders.node_state_encoder import NodeStateEncoder
from src.encoders.branch_state_encoder import BranchStateEncoder
from src.encoders.task_encoder import TaskEncoder


def test_static_encoder_shapes():
    """Test StaticMILPEncoder output dimensions."""
    emb_size = 64
    encoder = StaticMILPEncoder(emb_size=emb_size)

    # Dummy inputs: 1 instance
    n_cons, n_vars, n_edges = 10, 20, 50
    cons_feats = torch.randn(n_cons, 5)
    edge_indices = torch.randint(0, min(n_cons, n_vars), (2, n_edges))
    edge_feats = torch.randn(n_edges, 1)
    var_feats = torch.randn(n_vars, 19)

    var_emb, cons_emb = encoder(
        cons_feats, edge_indices, edge_feats, var_feats,
        n_cons, n_vars)

    assert var_emb.shape == (n_vars, emb_size), \
        f"Expected var_emb ({n_vars}, {emb_size}), got {var_emb.shape}"
    assert cons_emb.shape == (n_cons, emb_size), \
        f"Expected cons_emb ({n_cons}, {emb_size}), got {cons_emb.shape}"
    print("✓ Static encoder shape test passed")


def test_node_state_encoder_shape():
    """Test NodeStateEncoder output dimensions."""
    emb_size = 64
    encoder = NodeStateEncoder(emb_size=emb_size)

    batch_size = 2
    n_vars_total = 40
    n_cons_total = 20
    n_open_total = 8

    var_emb = torch.randn(n_vars_total, emb_size)
    cons_emb = torch.randn(n_cons_total, emb_size)
    n_vars_per_sample = torch.tensor([20, 20])
    n_cons_per_sample = torch.tensor([10, 10])
    open_nodes = torch.randn(n_open_total, 5)  # 5 open node features
    n_open_per_sample = torch.tensor([4, 4])
    global_feats = torch.randn(batch_size, 8)

    phi_N = encoder(
        var_emb, cons_emb,
        n_vars_per_sample, n_cons_per_sample,
        open_nodes, n_open_per_sample,
        global_feats)

    assert phi_N.shape == (batch_size, emb_size), \
        f"Expected phi_N ({batch_size}, {emb_size}), got {phi_N.shape}"
    print("✓ Node state encoder shape test passed")


def test_branch_state_encoder_shape():
    """Test BranchStateEncoder output dimensions."""
    emb_size = 64
    encoder = BranchStateEncoder(emb_size=emb_size)

    batch_size = 2
    n_vars_total = 40
    n_cands_total = 10

    var_emb = torch.randn(n_vars_total, emb_size)
    n_vars_per_sample = torch.tensor([20, 20])
    cand_indices = torch.randint(0, n_vars_total, (n_cands_total,))
    cand_feats = torch.randn(n_cands_total, 10)
    n_cands_per_sample = torch.tensor([5, 5])
    lp_feats = torch.randn(batch_size, 4)
    node_context = torch.randn(batch_size, 3)

    phi_B = encoder(
        var_emb,
        n_vars_per_sample,
        cand_indices,
        cand_feats,
        n_cands_per_sample,
        lp_feats,
        node_context)

    assert phi_B.shape == (batch_size, emb_size), \
        f"Expected phi_B ({batch_size}, {emb_size}), got {phi_B.shape}"
    print("✓ Branch state encoder shape test passed")


def test_task_encoder():
    """Test TaskEncoder projections."""
    emb_size = 64
    latent_dim = 32
    z_dim = 16
    encoder = TaskEncoder(emb_size=emb_size, latent_dim=latent_dim,
                           z_dim=z_dim, use_z=True)

    batch_size = 4

    # Test ψ projections
    phi_N = torch.randn(batch_size, emb_size)
    phi_B = torch.randn(batch_size, emb_size)

    psi_N = encoder.compute_psi_N(phi_N)
    psi_B = encoder.compute_psi_B(phi_B)

    assert psi_N.shape == (batch_size, latent_dim)
    assert psi_B.shape == (batch_size, latent_dim)

    # Test z encoding
    search_obj = torch.randn(batch_size, 8)
    z = encoder.encode_z(search_obj)
    assert z.shape == (batch_size, z_dim)

    # Test augmentation
    phi_N_aug = encoder.augment_phi(phi_N, z, 'N')
    assert phi_N_aug.shape == (batch_size, emb_size)
    assert not torch.allclose(phi_N_aug, phi_N)  # should be different

    print("✓ Task encoder test passed")


def test_node_policy_output():
    """Test NodePolicy forward pass."""
    from src.policies.node_policy import NodePolicy

    emb_size = 64
    latent_dim = 32
    z_dim = 16

    policy = NodePolicy(emb_size, latent_dim, use_successor_feature=True)

    batch_size = 2
    phi_N = torch.randn(batch_size, emb_size)
    node_embeds = torch.randn(6, emb_size)  # total candidates
    n_cands_per_sample = [3, 3]
    F_N_values = torch.randn(6, latent_dim)
    z = torch.randn(batch_size, z_dim)

    log_probs = policy(phi_N, node_embeds, n_cands_per_sample,
                        F_N_values=F_N_values, z=z)

    assert log_probs.shape == (batch_size, max(n_cands_per_sample))
    assert torch.all(torch.isfinite(log_probs))

    print("✓ Node policy test passed")


def test_td_jepa_loss():
    """Test alternating TD-JEPA loss computation."""
    from src.training.td_jepa_loss import AlternatingTDJEPALoss

    loss_fn = AlternatingTDJEPALoss(gamma_N=0.95, gamma_B=0.95)

    batch_size = 4
    latent_dim = 32

    F_N_pred = torch.randn(batch_size, latent_dim)
    psi_B = torch.randn(batch_size, latent_dim)
    F_B_target = torch.randn(batch_size, latent_dim)
    node_cost = torch.rand(batch_size)

    F_B_pred = torch.randn(batch_size, latent_dim)
    psi_N_next = torch.randn(batch_size, latent_dim)
    F_N_target = torch.randn(batch_size, latent_dim)
    branch_cost = torch.rand(batch_size)

    losses = loss_fn(
        F_N_pred, psi_B, F_B_target, node_cost,
        F_B_pred, psi_N_next, F_N_target, branch_cost)

    assert 'L_N' in losses
    assert 'L_B' in losses
    assert 'total' in losses
    assert losses['L_N'].item() > 0
    assert losses['L_B'].item() > 0
    assert torch.isfinite(losses['total'])

    print("✓ TD-JEPA loss test passed")


if __name__ == '__main__':
    test_static_encoder_shapes()
    test_node_state_encoder_shape()
    test_branch_state_encoder_shape()
    test_task_encoder()
    test_node_policy_output()
    test_td_jepa_loss()
    print("\n✅ All tests passed!")
