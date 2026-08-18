"""
Test SCIP plugin registration and integration.

Verifies that LearnedNodeSelector and LearnedBranchingRule
can be properly registered as SCIP plugins and called during B&B.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import time
import numpy as np
import torch
import pyscipopt as scip

from src.encoders.static_milp_encoder import StaticMILPEncoder
from src.encoders.node_state_encoder import NodeStateEncoder
from src.encoders.branch_state_encoder import BranchStateEncoder
from src.encoders.task_encoder import TaskEncoder
from src.predictors.node_predictor import NodePredictor
from src.predictors.branch_predictor import BranchPredictor
from src.policies.node_policy import NodePolicy
from src.policies.branch_policy import BranchPolicy
from src.scip_plugins.node_selector import LearnedNodeSelector
from src.scip_plugins.branching_rule import LearnedBranchingRule


def build_test_model_dict(emb_size=32, latent_dim=16, z_dim=8):
    """Create a minimal set of trained models for testing."""
    static_enc = StaticMILPEncoder(emb_size=emb_size)
    node_enc = NodeStateEncoder(emb_size=emb_size)
    branch_enc = BranchStateEncoder(emb_size=emb_size)
    task_enc = TaskEncoder(emb_size=emb_size, latent_dim=latent_dim,
                           z_dim=z_dim, use_z=True)
    F_N = NodePredictor(emb_size, latent_dim, z_dim)
    F_B = BranchPredictor(emb_size, latent_dim, z_dim)
    pi_N = NodePolicy(emb_size, latent_dim, z_dim, use_successor_feature=True)
    pi_B = BranchPolicy(emb_size, latent_dim, z_dim, use_successor_feature=True)

    # Do a dummy forward pass to init lazy modules (for static_enc)
    cons_t = torch.randn(5, 5)
    edge_t = torch.randn(10, 1)
    edge_idx_t = torch.randint(0, 5, (2, 10))
    var_t = torch.randn(10, 19)
    with torch.no_grad():
        static_enc(cons_t, edge_idx_t, edge_t, var_t, 5, 10)

    return {
        'static_encoder': static_enc,
        'node_encoder': node_enc,
        'branch_encoder': branch_enc,
        'task_encoder': task_enc,
        'F_N': F_N,
        'F_B': F_B,
        'node_policy': pi_N,
        'branch_policy': pi_B,
    }


def test_nodesel_registration():
    """Test that LearnedNodeSelector can be registered with SCIP."""
    print("\n=== Test Node Selector Registration ===")

    model_dict = build_test_model_dict()
    selector = LearnedNodeSelector(model_dict=model_dict, device='cpu')

    # Verify it's a proper SCIP Nodesel subclass
    assert isinstance(selector, scip.Nodesel), \
        "LearnedNodeSelector must be a scip.Nodesel subclass!"
    print("✓ LearnedNodeSelector is a valid scip.Nodesel subclass")

    # Test with a real SCIP instance
    from src.data.instance_generator import generate_setcover, write_lp_file
    import os
    os.makedirs('data/instances/plugin_test', exist_ok=True)
    inst = generate_setcover(n_rows=30, n_cols=60, density=0.1, seed=0)
    write_lp_file(inst, 'data/instances/plugin_test/test.lp')

    model = scip.Model()
    model.setIntParam('display/verblevel', 0)
    model.readProblem('data/instances/plugin_test/test.lp')
    model.setRealParam('limits/time', 30)

    # Register the learned node selector
    model.includeNodesel(
        selector,
        name="learned_nodesel",
        desc="TD-JEPA Learned Node Selector",
        stdpriority=9999999,  # Highest priority → will be used
        memsavepriority=0,
    )

    model.optimize()
    status = model.getStatus()
    print(f"✓ SCIP solved with learned node selector: status={status}, "
          f"nodes={model.getNNodes()}")
    model.freeProb()

    return True


def test_branchrule_registration():
    """Test that LearnedBranchingRule can be registered with SCIP."""
    print("\n=== Test Branching Rule Registration ===")

    model_dict = build_test_model_dict()
    brancher = LearnedBranchingRule(model_dict=model_dict, device='cpu')

    # Verify it's a proper SCIP Branchrule subclass
    assert isinstance(brancher, scip.Branchrule), \
        "LearnedBranchingRule must be a scip.Branchrule subclass!"
    print("✓ LearnedBranchingRule is a valid scip.Branchrule subclass")

    # Test with a real SCIP instance
    model = scip.Model()
    model.setIntParam('display/verblevel', 0)
    model.readProblem('data/instances/plugin_test/test.lp')
    model.setRealParam('limits/time', 30)

    # Register the learned branching rule
    model.includeBranchrule(
        brancher,
        name="learned_branchrule",
        desc="TD-JEPA Learned Branching Rule",
        priority=9999999,  # Highest priority
        maxdepth=-1,       # All depths
        maxbounddist=1.0,
    )

    model.optimize()
    status = model.getStatus()
    print(f"✓ SCIP solved with learned branching rule: status={status}, "
          f"nodes={model.getNNodes()}")
    model.freeProb()

    return True


def test_joint_plugins():
    """Test that BOTH plugins can be registered together."""
    print("\n=== Test Joint Plugin Registration ===")

    model_dict = build_test_model_dict()
    selector = LearnedNodeSelector(model_dict=model_dict, device='cpu')
    brancher = LearnedBranchingRule(model_dict=model_dict, device='cpu')

    model = scip.Model()
    model.setIntParam('display/verblevel', 0)
    model.readProblem('data/instances/plugin_test/test.lp')
    model.setRealParam('limits/time', 30)

    # Register both learned plugins
    model.includeNodesel(
        selector,
        name="joint_learned_nodesel",
        desc="TD-JEPA Joint Node Selector",
        stdpriority=9999999,
        memsavepriority=0,
    )

    model.includeBranchrule(
        brancher,
        name="joint_learned_branchrule",
        desc="TD-JEPA Joint Branching Rule",
        priority=9999999,
        maxdepth=-1,
        maxbounddist=1.0,
    )

    t_start = time.time()
    model.optimize()
    t_end = time.time()

    status = model.getStatus()
    print(f"✓ SCIP solved with JOINT learned plugins: status={status}")
    print(f"  Nodes: {model.getNNodes()}")
    print(f"  LP Iters: {model.getNLPIterations()}")
    print(f"  Time: {t_end - t_start:.2f}s")
    try:
        print(f"  Objective: {model.getObjVal():.2f}")
    except Exception:
        pass

    model.freeProb()
    return True


if __name__ == '__main__':
    success = True
    try:
        test_nodesel_registration()
    except Exception as e:
        print(f"\n❌ Node selector test FAILED: {e}")
        import traceback
        traceback.print_exc()
        success = False

    try:
        test_branchrule_registration()
    except Exception as e:
        print(f"\n❌ Branching rule test FAILED: {e}")
        import traceback
        traceback.print_exc()
        success = False

    try:
        test_joint_plugins()
    except Exception as e:
        print(f"\n❌ Joint plugins test FAILED: {e}")
        import traceback
        traceback.print_exc()
        success = False

    if success:
        print("\n" + "=" * 50)
        print("✅ All SCIP plugin tests passed!")
