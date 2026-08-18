"""Evaluation package __init__."""

from .metrics import compute_metrics, compute_synergy_metric, shifted_geomean
from .solver_benchmark import (
    benchmark_single_instance,
    run_benchmark_suite,
    run_cross_play_experiment,
)
