"""Shared normalization for dynamic SCIP search-state features."""

import math
import numpy as np


BOUND_SENTINEL = 1e19
DYNAMIC_FEATURE_SCHEMA_VERSION = 2
BRANCH_FEATURE_NAMES = (
    'objective',
    'local_lower_bound',
    'local_upper_bound',
    'lp_solution',
    'fractionality',
    'reduced_cost',
    'distance_to_lower_bound',
    'distance_to_upper_bound',
    'is_binary',
    'is_integer',
)


def finite_bound(value, fallback=0.0):
    value = float(value)
    if not math.isfinite(value) or abs(value) >= BOUND_SENTINEL:
        return float(fallback)
    return value


def _node_id(value):
    return math.log1p(max(0.0, float(value)))


def _flatten_nodes(nodes):
    if isinstance(nodes, tuple):
        return [node for group in nodes for node in group]
    return nodes


def _frontier_relative(values):
    """Map a frontier score to [0, 1] while preserving candidate order."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return values
    minimum = float(values.min())
    spread = float(values.max() - minimum)
    if spread <= 1e-12:
        return np.zeros_like(values)
    return (values - minimum) / spread


def node_features(model, nodes):
    nodes = _flatten_nodes(nodes)
    dual = finite_bound(model.getDualbound())
    primal = finite_bound(model.getPrimalbound())
    raw_bounds = [finite_bound(node.getLowerbound(), dual) for node in nodes]
    raw_estimates = [finite_bound(node.getEstimate(), bound)
                     for node, bound in zip(nodes, raw_bounds)]
    relative_bounds = _frontier_relative(raw_bounds)
    relative_estimates = _frontier_relative(raw_estimates)

    rows = []
    for node, bound, estimate in zip(
            nodes, relative_bounds, relative_estimates):
        parent = node.getParent()
        rows.append([
            _node_id(node.getNumber()),
            math.log1p(max(0.0, float(node.getDepth()))),
            bound,
            estimate,
            _node_id(parent.getNumber()) if parent is not None else 0.0,
        ])
    return np.asarray(rows, dtype=np.float32).reshape(-1, 5)


def global_features(model, nodes):
    nodes = _flatten_nodes(nodes)
    dual = finite_bound(model.getDualbound())
    primal = finite_bound(model.getPrimalbound())
    scale = max(1.0, abs(dual), abs(primal))
    max_depth = max((node.getDepth() for node in nodes), default=0)
    gap = (primal - dual) / scale if primal != 0.0 else 1.0
    return np.asarray([
        dual / scale,
        primal / scale,
        math.log1p(max(0.0, float(model.getNNodes()))),
        math.log1p(float(len(nodes))),
        math.log1p(max(0.0, float(max_depth))),
        0.0,
        0.0,
        gap,
    ], dtype=np.float32)


def branch_features(model, candidates, candidate_solutions,
                    candidate_fractionalities):
    """Return dynamic LP-candidate features in candidate-list order.

    The LP solution and fractionality arrays come from ``getLPBranchCands``
    and therefore have exactly the same ordering as ``candidates``.  Keeping
    these arrays together is the identity contract used by the branching
    policy.
    """
    if not (len(candidates) == len(candidate_solutions) ==
            len(candidate_fractionalities)):
        raise ValueError('branch candidate arrays must have identical lengths')

    raw = []
    for cand, solution, fractionality in zip(
            candidates, candidate_solutions, candidate_fractionalities):
        lower_bound = finite_bound(cand.getLbLocal())
        upper_bound = finite_bound(cand.getUbLocal())
        solution = finite_bound(solution)
        raw.append([
            float(cand.getObj()),
            lower_bound,
            upper_bound,
            solution,
            float(fractionality),
            finite_bound(model.getVarRedcost(cand)),
            max(0.0, solution - lower_bound),
            max(0.0, upper_bound - solution),
            float(cand.vtype() == 'BINARY'),
            float(cand.vtype() == 'INTEGER'),
        ])
    values = np.asarray(raw, dtype=np.float32).reshape(-1, 10)
    if len(values):
        magnitude_columns = [0, 1, 2, 3, 5, 6, 7]
        scale = max(1.0, float(np.max(np.abs(values[:, magnitude_columns]))))
        values[:, magnitude_columns] /= scale
    return values


def lp_features(model):
    lp_obj = finite_bound(model.getLPObjVal())
    incumbent = finite_bound(model.getPrimalbound())
    node = model.getCurrentNode()
    node_bound = finite_bound(node.getLowerbound()) if node is not None else 0.0
    node_estimate = (finite_bound(node.getEstimate(), node_bound)
                     if node is not None else 0.0)
    scale = max(1.0, abs(lp_obj), abs(incumbent), abs(node_bound),
                abs(node_estimate))
    node_depth = node.getDepth() if node is not None else 0
    return (
        np.asarray([
            lp_obj / scale,
            math.log1p(max(0.0, float(model.getNLPIterations()))),
            incumbent / scale,
            node_bound / scale,
        ], dtype=np.float32),
        np.asarray([
            math.log1p(max(0.0, float(node_depth))),
            node_bound / scale,
            node_estimate / scale,
        ], dtype=np.float32),
    )
