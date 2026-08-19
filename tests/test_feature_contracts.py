import math

import numpy as np
import torch
import torch.nn.functional as F

from scripts.train_il_warmstart import build_models
from src.policies.branch_policy import BranchPolicy
from src.policies.node_policy import NodePolicy
from src.scip_plugins.dynamic_features import branch_features
from src.scip_plugins.state_extractor import SCIPStateExtractor


class FakeNode:
    def __init__(self, number, depth, lower_bound, parent=None,
                 estimate=None):
        self.number = number
        self.depth = depth
        self.lower_bound = lower_bound
        self.estimate = lower_bound if estimate is None else estimate
        self.parent = parent

    def getNumber(self):
        return self.number

    def getDepth(self):
        return self.depth

    def getLowerbound(self):
        return self.lower_bound

    def getEstimate(self):
        return self.estimate

    def getParent(self):
        return self.parent


class FakeNodeModel:
    def getDualbound(self):
        return 2.0

    def getPrimalbound(self):
        return 10.0

    def getNNodes(self):
        return 7


class FakeVariable:
    def __init__(self, name, objective, lower_bound, upper_bound, var_type):
        self.name = name
        self.objective = objective
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.var_type = var_type

    def getObj(self):
        return self.objective

    def getLbLocal(self):
        return self.lower_bound

    def getUbLocal(self):
        return self.upper_bound

    def vtype(self):
        return self.var_type


class FakeBranchModel:
    def __init__(self, reduced_costs):
        self.reduced_costs = reduced_costs

    def getVarRedcost(self, variable):
        return self.reduced_costs[variable.name]


def test_node_state_rows_follow_candidate_object_order():
    parent = FakeNode(4, 0, 2.0)
    first = FakeNode(31, 3, 4.0, parent, estimate=8.0)
    second = FakeNode(9, 2, 3.0, parent, estimate=6.0)
    candidates = [first, second]

    extractor = SCIPStateExtractor()
    extractor.extract_bipartite_state = lambda model, buffer: (
        {'values': np.zeros((2, 5), dtype=np.float32)},
        {'indices': np.zeros((2, 0), dtype=np.int64),
         'values': np.zeros((0, 1), dtype=np.float32)},
        {'values': np.zeros((3, 19), dtype=np.float32)},
        buffer,
    )

    state = extractor.extract_node_state(FakeNodeModel(), {}, candidates)

    assert state['n_open'] == len(candidates)
    assert np.allclose(
        state['open_node_features'][:, 0],
        [math.log1p(first.number), math.log1p(second.number)],
    )
    assert np.allclose(
        state['open_node_features'][:, 3],
        [1.0, 0.0],
    )
    assert np.allclose(
        state['open_node_features'][:, 2],
        [1.0, 0.0],
    )


def test_node_bound_and_estimate_rankings_are_independent():
    first = FakeNode(1, 1, 2.0, estimate=9.0)
    second = FakeNode(2, 1, 4.0, estimate=3.0)
    third = FakeNode(3, 1, 6.0, estimate=6.0)
    extractor = SCIPStateExtractor()
    extractor.extract_bipartite_state = lambda model, buffer: (
        {'values': np.zeros((1, 5), dtype=np.float32)},
        {'indices': np.zeros((2, 0), dtype=np.int64),
         'values': np.zeros((0, 1), dtype=np.float32)},
        {'values': np.zeros((1, 19), dtype=np.float32)},
        buffer,
    )

    state = extractor.extract_node_state(
        FakeNodeModel(), {}, [first, second, third])

    assert np.allclose(state['open_node_features'][:, 2], [0.0, 0.5, 1.0])
    assert np.allclose(state['open_node_features'][:, 3], [1.0, 0.0, 0.5])


def test_branch_features_include_ordered_lp_dynamics():
    variables = [
        FakeVariable('x1', 2.0, 0.0, 1.0, 'BINARY'),
        FakeVariable('x2', -1.0, 0.0, 8.0, 'INTEGER'),
    ]
    model = FakeBranchModel({'x1': 0.25, 'x2': -0.5})
    solutions = [0.4, 3.25]
    fractionalities = [0.4, 0.25]

    features = branch_features(
        model, variables, solutions, fractionalities)

    assert features.shape == (2, 10)
    assert np.allclose(features[:, 4], fractionalities)
    assert np.allclose(features[:, 8], [1.0, 0.0])
    assert np.allclose(features[:, 9], [0.0, 1.0])
    assert features[0, 3] != features[1, 3]
    assert features[0, 5] != features[1, 5]


def test_il_target_predictors_start_from_online_weights():
    models = build_models(emb_size=16, latent_dim=8, z_dim=4)

    for online_name, target_name in (
            ('F_N', 'F_N_target'), ('F_B', 'F_B_target')):
        online = models[online_name].state_dict()
        target = models[target_name].state_dict()
        assert online.keys() == target.keys()
        assert all(torch.equal(online[key], target[key]) for key in online)


def test_direct_policy_imitation_losses_update_scoring_heads():
    node_policy = NodePolicy(
        emb_size=16, latent_dim=8, z_dim=4,
        use_successor_feature=False)
    branch_policy = BranchPolicy(
        emb_size=16, latent_dim=8, z_dim=4,
        use_successor_feature=False)

    node_log_probs = node_policy(
        torch.randn(1, 16), torch.randn(3, 16), [3])
    branch_log_probs = branch_policy(
        torch.randn(1, 16), torch.randn(4, 16), [4])
    loss = (F.nll_loss(node_log_probs, torch.tensor([1])) +
            F.nll_loss(branch_log_probs, torch.tensor([2])))
    loss.backward()

    assert any(parameter.grad is not None
               for parameter in node_policy.scoring_head.parameters())
    assert any(parameter.grad is not None
               for parameter in branch_policy.scoring_head.parameters())
