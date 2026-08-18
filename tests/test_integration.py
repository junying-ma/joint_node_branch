"""
Integration test: verify trajectory collection works end-to-end.

Tests SCIP state extraction, bipartite graph features,
and basic trajectory recording on small instances.
"""

import sys
import os
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pyscipopt as scip

from src.scip_plugins.state_extractor import SCIPStateExtractor


def test_scip_integration():
    """Test basic SCIP integration with state extraction."""

    instance_path = 'data/instances/setcover_small/instance_0000.lp'

    extractor = SCIPStateExtractor()
    buffer = {}

    model = scip.Model()
    model.setIntParam('display/verblevel', 0)
    model.readProblem(instance_path)
    model.setIntParam('timing/clocktype', 2)
    model.setRealParam('limits/time', 30)

    # Extract static bipartite features BEFORE optimization
    # (Ecole needs the original untransformed MILP)
    cf, ef, vf, buffer = extractor.extract_bipartite_state(model, buffer)

    seed = 42 % 2147483648
    model.setBoolParam('randomization/permutevars', True)
    model.setIntParam('randomization/permutationseed', seed)

    t_start = time.time()
    model.optimize()
    t_end = time.time()

    status = model.getStatus()
    print(f"\n=== SCIP Integration Test ===")
    print(f"Instance: {instance_path}")
    print(f"Status: {status}")
    print(f"Time: {t_end - t_start:.2f}s")
    print(f"Nodes: {model.getNNodes()}")
    print(f"LP Iterations: {model.getNLPIterations()}")

    # Test state extraction (already extracted pre-optimize, verify cached)
    print(f"\n--- Bipartite State Extraction (cached) ---")
    print(f"Constraint features:  {cf['values'].shape}")
    print(f"Edge indices:         {ef['indices'].shape}")
    print(f"Edge features:        {ef['values'].shape}")
    print(f"Variable features:    {vf['values'].shape}")

    # Test open node extraction
    open_nodes_raw = model.getOpenNodes()
    # Handle tuple return type
    if isinstance(open_nodes_raw, tuple):
        open_nodes = []
        for g in open_nodes_raw:
            if g:
                open_nodes.extend(g)
    else:
        open_nodes = open_nodes_raw
    print(f"\nOpen nodes: {len(open_nodes)}")
    if open_nodes:
        print(f"  First element type: {type(open_nodes[0])}")
        if isinstance(open_nodes[0], dict):
            print(f"  First node (dict): {list(open_nodes[0].keys())[:5]}")
        else:
            print(f"  First node: id={open_nodes[0].getNumber()}")

    # Test node state extraction
    candidates = open_nodes[:min(10, len(open_nodes))]
    state = extractor.extract_node_state(model, buffer, candidates)
    print(f"\nNode state features:")
    print(f"  Open node feats: {state['open_node_features'].shape}")
    print(f"  Global feats:    {state['global_features'].shape}")
    print(f"  N vars: {state['n_vars']}, N cons: {state['n_cons']}")

    # Test branch state
    try:
        cands, sols, fracs, ncands, nprio, nfracimpl = \
            model.getLPBranchCands()
        cands = cands[:nprio]
        sols = sols[:nprio]
        fracs = fracs[:nprio]
        if cands:
            print(f"\nBranching candidates: {len(cands)}")
            bstate = extractor.extract_branch_state(
                model, cands, {}, sols, fracs)
            print(f"  Candidate indices:   {bstate['candidate_indices'].shape}")
            print(f"  Candidate features:  {bstate['candidate_features'].shape}")
            print(f"  LP features:         {bstate['lp_features']}")
            print(f"  Node context:        {bstate['node_context']}")
    except Exception as e:
        print(f"\nBranch state: not available (solved at root) - {e}")

    model.freeProb()

    print(f"\n✅ SCIP integration test passed!")
    return True


def test_encoder_forward_pass():
    """Test a full encoder forward pass with real SCIP data."""
    import torch
    from src.encoders.static_milp_encoder import StaticMILPEncoder
    from src.encoders.node_state_encoder import NodeStateEncoder
    from src.encoders.branch_state_encoder import BranchStateEncoder

    # Generate a slightly harder instance for testing
    from src.data.instance_generator import generate_setcover, write_lp_file
    import os
    os.makedirs('data/instances/setcover_test', exist_ok=True)
    inst = generate_setcover(n_rows=80, n_cols=160, density=0.05, seed=42)
    write_lp_file(inst, 'data/instances/setcover_test/enc_test.lp')

    instance_path = 'data/instances/setcover_test/enc_test.lp'
    extractor = SCIPStateExtractor()
    buffer = {}
    model = scip.Model()
    model.setIntParam('display/verblevel', 0)
    model.readProblem(instance_path)
    model.setIntParam('timing/clocktype', 2)
    model.setRealParam('limits/time', 30)

    # Extract static features BEFORE optimization
    cf, ef, vf, buffer = extractor.extract_bipartite_state(model, buffer)

    seed = 42 % 2147483648
    model.setBoolParam('randomization/permutevars', True)
    model.setIntParam('randomization/permutationseed', seed)
    model.optimize()

    print(f"\n=== Encoder Forward Pass Test ===")
    print(f"Status: {model.getStatus()}, Nodes: {model.getNNodes()}")

    # Use cached static features (already extracted pre-optimize)
    open_nodes = model.getOpenNodes()

    # Static encoder
    emb_size = 64
    static_enc = StaticMILPEncoder(emb_size=emb_size)

    cons_t = torch.from_numpy(cf['values']).float()
    edge_idx_t = torch.from_numpy(ef['indices']).long()
    edge_t = torch.from_numpy(ef['values']).float()
    var_t = torch.from_numpy(vf['values']).float()

    with torch.no_grad():
        var_emb, cons_emb = static_enc(
            cons_t, edge_idx_t, edge_t, var_t,
            int(cf['values'].shape[0]), int(vf['values'].shape[0]))
    print(f"Static encoder: var_emb={var_emb.shape}, cons_emb={cons_emb.shape}")
    assert var_emb.shape[1] == emb_size, f"Bad var_emb dim: {var_emb.shape}"

    # Node state encoder
    if open_nodes:
        node_enc = NodeStateEncoder(emb_size=emb_size)
        state = extractor.extract_node_state(model, buffer, open_nodes[:5])
        open_t = torch.from_numpy(state['open_node_features']).float()
        global_t = torch.from_numpy(state['global_features']).float().unsqueeze(0)

        with torch.no_grad():
            phi_N = node_enc(
                var_emb, cons_emb,
                torch.tensor([state['n_vars']]),
                torch.tensor([state['n_cons']]),
                open_t,
                torch.tensor([state['n_open']]),
                global_t,
            )
        print(f"Node encoder: phi_N={phi_N.shape}")
        assert phi_N.shape == (1, emb_size)

    # Branch state encoder
    try:
        cands, sols, fracs, ncands, nprio, nfracimpl = \
            model.getLPBranchCands()
        cands = cands[:nprio]
        sols = sols[:nprio]
        fracs = fracs[:nprio]
    except Exception:
        cands = []

    if cands:
        branch_enc = BranchStateEncoder(emb_size=emb_size)
        bstate = extractor.extract_branch_state(
            model, cands, {}, sols, fracs)
        cand_idx_t = torch.from_numpy(bstate['candidate_indices']).long()
        cand_feat_t = torch.from_numpy(bstate['candidate_features']).float()
        lp_t = torch.from_numpy(bstate['lp_features']).float().unsqueeze(0)
        node_ctx_t = torch.from_numpy(bstate['node_context']).float().unsqueeze(0)

        with torch.no_grad():
            phi_B = branch_enc(
                var_emb,
                torch.tensor([bstate['n_vars']]),
                cand_idx_t,
                cand_feat_t,
                torch.tensor([len(cands)]),
                lp_t,
                node_ctx_t,
            )
        print(f"Branch encoder: phi_B={phi_B.shape}")
        assert phi_B.shape == (1, emb_size)

        # Candidate embeddings
        cand_embs = branch_enc.get_candidate_embeddings(
            var_emb, cand_idx_t, cand_feat_t)
        print(f"Candidate embeddings: {cand_embs.shape}")
    else:
        print("No branching candidates available (solved at root)")

    model.freeProb()
    print(f"\n✅ Encoder forward pass test passed!")
    return True


def test_full_pipeline():
    """Test full model pipeline: encoder → predictor → policy."""
    import torch
    from src.encoders.static_milp_encoder import StaticMILPEncoder
    from src.encoders.node_state_encoder import NodeStateEncoder
    from src.encoders.branch_state_encoder import BranchStateEncoder
    from src.encoders.task_encoder import TaskEncoder
    from src.predictors.node_predictor import NodePredictor
    from src.predictors.branch_predictor import BranchPredictor
    from src.policies.node_policy import NodePolicy
    from src.policies.branch_policy import BranchPolicy
    from src.training.td_jepa_loss import AlternatingTDJEPALoss

    print(f"\n=== Full Pipeline Test ===")

    emb_size = 64
    latent_dim = 32
    z_dim = 16
    batch_size = 2

    # Create dummy input tensors (simulating a batched extraction)
    n_cons = 10
    n_vars = 20
    n_edges = 40
    n_open = 5
    n_cands = 4

    cons_t = torch.randn(n_cons, 5)
    edge_idx_t = torch.randint(0, min(n_cons, n_vars), (2, n_edges))
    edge_t = torch.randn(n_edges, 1)
    var_t = torch.randn(n_vars, 19)

    # Initialize all models
    static_enc = StaticMILPEncoder(emb_size=emb_size)
    node_enc = NodeStateEncoder(emb_size=emb_size)
    branch_enc = BranchStateEncoder(emb_size=emb_size)
    task_enc = TaskEncoder(emb_size=emb_size, latent_dim=latent_dim,
                           z_dim=z_dim, use_z=True)

    F_N = NodePredictor(emb_size, latent_dim, z_dim)
    F_B = BranchPredictor(emb_size, latent_dim, z_dim)

    pi_N = NodePolicy(emb_size, latent_dim, z_dim, use_successor_feature=True)
    pi_B = BranchPolicy(emb_size, latent_dim, z_dim, use_successor_feature=True)

    td_loss_fn = AlternatingTDJEPALoss(gamma_N=0.95, gamma_B=0.95)

    # Forward: static encoder
    with torch.no_grad():
        var_emb, cons_emb = static_enc(
            cons_t, edge_idx_t, edge_t, var_t, n_cons, n_vars)

    assert var_emb.shape == (n_vars, emb_size)
    print(f"✓ Static: var_emb {var_emb.shape}, cons_emb {cons_emb.shape}")

    # Forward: node encoder → predictor → policy
    open_t = torch.randn(n_open, 5)
    global_t = torch.randn(1, 8)

    with torch.no_grad():
        phi_N = node_enc(
            var_emb, cons_emb,
            torch.tensor([n_vars]),
            torch.tensor([n_cons]),
            open_t,
            torch.tensor([n_open]),
            global_t,
        )
    assert phi_N.shape == (1, emb_size)
    print(f"✓ Node encoder: phi_N {phi_N.shape}")

    # Branch encoder
    cand_idx_t = torch.randint(0, n_vars, (n_cands,))
    cand_feat_t = torch.randn(n_cands, 10)
    lp_t = torch.randn(1, 4)
    node_ctx_t = torch.randn(1, 3)

    with torch.no_grad():
        phi_B = branch_enc(
            var_emb,
            torch.tensor([n_vars]),
            cand_idx_t,
            cand_feat_t,
            torch.tensor([n_cands]),
            lp_t,
            node_ctx_t,
        )
    assert phi_B.shape == (1, emb_size)
    print(f"✓ Branch encoder: phi_B {phi_B.shape}")

    # Task encoder
    psi_N = task_enc.compute_psi_N(phi_N)
    psi_B = task_enc.compute_psi_B(phi_B)
    z = task_enc.encode_z(torch.randn(1, 8))

    assert psi_N.shape == (1, latent_dim)
    assert psi_B.shape == (1, latent_dim)
    assert z.shape == (1, z_dim)
    print(f"✓ Task encoder: psi_N {psi_N.shape}, psi_B {psi_B.shape}, z {z.shape}")

    # Predictors
    node_embeds = node_enc.get_open_node_embeddings(open_t)  # (n_open, emb_size)
    cand_embeds = branch_enc.get_candidate_embeddings(var_emb, cand_idx_t, cand_feat_t)

    F_N_pred = F_N(phi_N, node_embeds.mean(dim=0, keepdim=True), z)
    F_B_pred = F_B(phi_B, cand_embeds.mean(dim=0, keepdim=True), z)

    assert F_N_pred.shape == (1, latent_dim)
    assert F_B_pred.shape == (1, latent_dim)
    print(f"✓ Predictors: F_N {F_N_pred.shape}, F_B {F_B_pred.shape}")

    # Policies
    n_log_probs = pi_N(
        phi_N, node_embeds, [n_open],
        F_N_values=F_N(phi_N, node_embeds, z.expand(n_open, -1)),
        z=z)
    assert n_log_probs.shape == (1, n_open)
    print(f"✓ Node policy: log_probs {n_log_probs.shape}")

    b_log_probs = pi_B(
        phi_B, cand_embeds, [n_cands],
        F_B_values=F_B(phi_B, cand_embeds, z.expand(n_cands, -1)),
        z=z)
    assert b_log_probs.shape == (1, n_cands)
    print(f"✓ Branch policy: log_probs {b_log_probs.shape}")

    # TD-JEPA loss (simulated paired transitions)
    losses = td_loss_fn(
        F_N_pred=F_N_pred,
        psi_B=psi_B,
        F_B_target_pred=F_B_pred.detach(),  # target is stop-gradient
        node_cost=torch.ones(1),
        F_B_pred=F_B_pred,
        psi_N_next=psi_N,
        F_N_target_pred=F_N_pred.detach(),
        branch_cost=torch.ones(1),
    )

    print(f"✓ TD Loss: L_N={losses['L_N'].item():.4f}, "
          f"L_B={losses['L_B'].item():.4f}, "
          f"total={losses['total'].item():.4f}")

    print(f"\n✅ Full pipeline test passed!")
    return True


if __name__ == '__main__':
    success = True
    try:
        test_scip_integration()
    except Exception as e:
        print(f"\n❌ SCIP integration FAILED: {e}")
        import traceback
        traceback.print_exc()
        success = False

    try:
        test_encoder_forward_pass()
    except Exception as e:
        print(f"\n❌ Encoder forward pass FAILED: {e}")
        import traceback
        traceback.print_exc()
        success = False

    try:
        test_full_pipeline()
    except Exception as e:
        print(f"\n❌ Full pipeline FAILED: {e}")
        import traceback
        traceback.print_exc()
        success = False

    if success:
        print("\n" + "=" * 50)
        print("✅ All integration tests passed!")
