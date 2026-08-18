"""Evaluation metrics and utilities for B&B solving performance."""

import numpy as np
from typing import List, Dict, Optional


def shifted_geomean(values: List[float], shift: float = 10.0) -> float:
    """
    Shifted geometric mean (standard MILP benchmark metric).

    gmean = exp(mean(log(max(v, 1e-8) + shift))) - shift
    """
    shifted = np.array([max(v, 1e-8) + shift for v in values])
    return np.exp(np.mean(np.log(shifted))) - shift


def compute_metrics(results: List[Dict]) -> Dict[str, float]:
    """
    Compute standard MILP solver evaluation metrics.

    Parameters
    ----------
    results : list of dict
        Each dict should contain:
        - 'solved': bool
        - 'time': float (seconds, or time_limit if unsolved)
        - 'nodes': int
        - 'lp_iterations': int
        - 'gap': float (final optimality gap)
        - 'primal_bound': float
        - 'dual_bound': float
        - 'first_incumbent_time': float, optional
        - 'inference_time': float, optional

    Returns
    -------
    metrics : dict
    """
    n_total = len(results)
    n_solved = sum(1 for r in results if r.get('solved', False))

    times = [r['time'] for r in results]
    nodes = [r.get('nodes', 0) for r in results]
    lp_iters = [r.get('lp_iterations', 0) for r in results]
    gaps = [r.get('gap', 1.0) for r in results]

    metrics = {
        'n_instances': n_total,
        'n_solved': n_solved,
        'solved_fraction': n_solved / n_total if n_total > 0 else 0.0,

        # Shifted geometric means
        'sgm_time': shifted_geomean(times),
        'sgm_nodes': shifted_geomean(nodes),
        'sgm_lp_iterations': shifted_geomean(lp_iters),

        # Primal-dual integral (area under gap curve, simplified)
        'mean_final_gap': np.mean(gaps),

        # Time to first incumbent (if available)
        'mean_first_incumbent_time': np.mean([
            r.get('first_incumbent_time', r['time'])
            for r in results]),

        # Inference overhead
        'mean_inference_time': np.mean([
            r.get('inference_time', 0.0) for r in results]),

        # Peak frontier size
        'mean_peak_frontier': np.mean([
            r.get('peak_frontier', 0) for r in results]),
    }

    # Per-instance statistics
    times_arr = np.array(times)
    metrics.update({
        'min_time': float(np.min(times_arr)),
        'max_time': float(np.max(times_arr)),
        'median_time': float(np.median(times_arr)),
        'std_time': float(np.std(times_arr)),
    })

    return metrics


def compute_synergy_metric(
    Y: np.ndarray,       # (n_instances,) performance values
    N: np.ndarray,       # (n_instances,) learned node indicators (0/1)
    B: np.ndarray,       # (n_instances,) learned branch indicators (0/1)
) -> Dict[str, float]:
    """
    Quantify Node-Branch synergy via interaction regression.

    Y = β_0 + β_N * N + β_B * B + β_NB * (N × B) + ε

    Returns
    -------
    synergy : dict with coefficients and p-values
    """
    from numpy.linalg import lstsq

    X = np.column_stack([
        np.ones_like(Y),  # β_0
        N,                 # β_N
        B,                 # β_B
        N * B,             # β_NB (interaction)
    ])

    coef, residuals, rank, sv = lstsq(X, Y, rcond=None)

    return {
        'beta_0': float(coef[0]),
        'beta_N': float(coef[1]),  # Node-only gain
        'beta_B': float(coef[2]),  # Branch-only gain
        'beta_NB': float(coef[3]), # Synergy term
        'synergy_ratio': float(coef[3] / (abs(coef[1]) + abs(coef[2]) + 1e-8)),
    }
