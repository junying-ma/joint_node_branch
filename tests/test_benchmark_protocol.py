from scripts.benchmark_clean import (
    paired_gap_ratio_ci,
    paired_outcome,
    paired_time_ratio_ci,
    pair_run_order,
)


def test_pair_run_order_counterbalances():
    assert pair_run_order('alternate', 0) == ('default', 'learned')
    assert pair_run_order('alternate', 1) == ('learned', 'default')
    assert pair_run_order('default-first', 3) == ('default', 'learned')
    assert pair_run_order('learned-first', 2) == ('learned', 'default')


def test_paired_outcome_prefers_solve_status_then_time_or_gap():
    solved_default = {'solved': True, 'total_time': 4.0, 'gap': 0.0}
    solved_learned = {'solved': True, 'total_time': 3.0, 'gap': 0.0}
    assert paired_outcome(solved_default, solved_learned) == 'learned'

    timeout_default = {'solved': False, 'total_time': 15.0, 'gap': 0.2}
    timeout_learned = {'solved': False, 'total_time': 15.0, 'gap': 0.1}
    assert paired_outcome(timeout_default, timeout_learned) == 'learned'

    solved_learned = {'solved': True, 'total_time': 15.0, 'gap': 0.0}
    assert paired_outcome(timeout_default, solved_learned) == 'learned'


def test_paired_time_ratio_ci_reports_speedup():
    default = [
        {'solved': True, 'total_time': 10.0},
        {'solved': True, 'total_time': 20.0},
    ]
    learned = [
        {'solved': True, 'total_time': 5.0},
        {'solved': True, 'total_time': 10.0},
    ]

    result = paired_time_ratio_ci(
        default, learned, n_resamples=100, seed=0)

    assert result['n_pairs'] == 2
    assert result['geometric_mean_ratio'] == 0.5
    assert result['ci95'] == [0.5, 0.5]


def test_paired_gap_ratio_ci_uses_joint_timeouts():
    default = [
        {'solved': False, 'gap': 0.2},
        {'solved': False, 'gap': 0.4},
        {'solved': True, 'gap': 0.0},
    ]
    learned = [
        {'solved': False, 'gap': 0.1},
        {'solved': False, 'gap': 0.2},
        {'solved': True, 'gap': 0.0},
    ]

    result = paired_gap_ratio_ci(
        default, learned, n_resamples=100, seed=0)

    assert result['n_pairs'] == 2
    assert result['geometric_mean_ratio'] == 0.5
    assert result['ci95'] == [0.5, 0.5]
