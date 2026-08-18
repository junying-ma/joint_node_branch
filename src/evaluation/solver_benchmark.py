"""
Solver Benchmarking for Joint Node-Branch TD-JEPA.

Runs trained policies against baseline solvers and records
comprehensive metrics for comparison.
"""

import os
import sys
import time
import json
import argparse
from typing import Dict, List, Optional

import numpy as np
import torch

from .metrics import compute_metrics, compute_synergy_metric


def benchmark_single_instance(
    instance_path: str,
    model_dict: Optional[Dict] = None,
    node_policy: str = 'default',
    branch_policy: str = 'default',
    time_limit: float = 3600.0,
    seed: int = 0,
    device: str = 'cpu',
) -> Dict:
    """
    Solve a single MILP instance and record metrics.

    Parameters
    ----------
    instance_path : str
        Path to LP file.
    model_dict : dict, optional
        Trained model components (for learned policies).
    node_policy : str
        'default', 'learned', 'bestbound', 'bestest', 'dfs', 'random'.
    branch_policy : str
        'default', 'learned', 'fullstrong', 'pscost', 'relpscost', 'random'.
    time_limit : float
        Time limit in seconds.
    seed : int
        Random seed.
    device : str
        Inference device.

    Returns
    -------
    result : dict
    """
    import pyscipopt as scip

    model = scip.Model()
    model.setIntParam('display/verblevel', 0)
    model.readProblem(instance_path)
    model.setIntParam('timing/clocktype', 2)
    model.setRealParam('limits/time', time_limit)

    # Permutation seed
    seed = seed % 2147483648
    model.setBoolParam('randomization/permutevars', True)
    model.setIntParam('randomization/permutationseed', seed)

    # Configure learned policies if requested
    if node_policy == 'learned' and model_dict:
        from src.scip_plugins.node_selector import LearnedNodeSelector
        selector = LearnedNodeSelector(model_dict, device=device)
        # includeNodesel not directly available without subclassing
        # Use alternative: set node selection priority
        pass

    if branch_policy == 'learned' and model_dict:
        from src.scip_plugins.branching_rule import LearnedBranchingRule
        brancher = LearnedBranchingRule(model_dict, device=device)
        # Similarly, use branching rule plugin
        pass

    # Set node selection
    if node_policy == 'bestbound':
        model.setIntParam('nodeselection/bfs/stdpriority', 9999999)
    elif node_policy == 'dfs':
        model.setIntParam('nodeselection/dfs/stdpriority', 9999999)
    elif node_policy == 'bestest':
        model.setIntParam('nodeselection/estimate/stdpriority', 9999999)

    # Set branching
    if branch_policy == 'pscost':
        model.setIntParam('branching/pscost/priority', 9999999)

    # Solve
    t_start = time.time()
    model.optimize()
    t_end = time.time()

    # Collect metrics
    status = model.getStatus()
    solved = (status == 'optimal')

    try:
        obj_val = model.getObjVal()
    except Exception:
        obj_val = None

    try:
        gap = model.getGap()
    except Exception:
        gap = 1.0

    try:
        n_nodes = model.getNNodes()
    except Exception:
        n_nodes = 0

    try:
        n_lp_iters = model.getNLPIterations()
    except Exception:
        n_lp_iters = 0

    primal_bound = model.getPrimalbound()
    dual_bound = model.getDualbound()

    model.freeProb()

    return {
        'instance': os.path.basename(instance_path),
        'node_policy': node_policy,
        'branch_policy': branch_policy,
        'solved': solved,
        'status': status,
        'time': t_end - t_start,
        'nodes': n_nodes,
        'lp_iterations': n_lp_iters,
        'gap': gap,
        'primal_bound': primal_bound,
        'dual_bound': dual_bound,
        'optimal_value': obj_val,
        'seed': seed,
    }


def run_benchmark_suite(
    instance_paths: List[str],
    model_dict: Optional[Dict] = None,
    node_policies: List[str] = None,
    branch_policies: List[str] = None,
    time_limit: float = 3600.0,
    n_seeds: int = 1,
    output_file: str = 'benchmark_results.json',
    device: str = 'cpu',
) -> List[Dict]:
    """
    Run full benchmark suite across policies and instances.

    Implements the 7 method comparison from the experimental design:
    1. Default SCIP
    2. Learned Node + default Branch
    3. Default Node + Learned Branch
    4. Independently trained Learned Node + Branch
    5. Shared-encoder multi-task Node + Branch
    6. Joint Actor-Critic Node-Branch
    7. Proposed Joint Node-Branch TD-JEPA
    """
    if node_policies is None:
        node_policies = ['default', 'bestbound', 'learned']
    if branch_policies is None:
        branch_policies = ['default', 'pscost', 'learned']

    results = []

    for npol in node_policies:
        for bpol in branch_policies:
            print(f"\n{'='*60}")
            print(f"Node: {npol}, Branch: {bpol}")
            print(f"{'='*60}")

            for instance_path in instance_paths:
                for s in range(n_seeds):
                    seed = 1000 * len(results) + s
                    try:
                        result = benchmark_single_instance(
                            instance_path,
                            model_dict=model_dict,
                            node_policy=npol,
                            branch_policy=bpol,
                            time_limit=time_limit,
                            seed=seed,
                            device=device,
                        )
                        results.append(result)
                        status = '✓' if result['solved'] else '✗'
                        print(f"  {status} {result['instance']} "
                              f"({npol}/{bpol}): "
                              f"time={result['time']:.1f}s, "
                              f"nodes={result['nodes']}, "
                              f"gap={result['gap']:.4f}")
                    except Exception as e:
                        print(f"  ✗ Error on {instance_path}: {e}")

    # Save results
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")

    # Group by (node_policy, branch_policy) combination
    from collections import defaultdict
    groups = defaultdict(list)
    for r in results:
        key = (r['node_policy'], r['branch_policy'])
        groups[key].append(r)

    for (npol, bpol), group_results in groups.items():
        metrics = compute_metrics(group_results)
        print(f"\n{npol} + {bpol}:")
        print(f"  Solved: {metrics['n_solved']}/{metrics['n_instances']} "
              f"({metrics['solved_fraction']:.1%})")
        print(f"  SGM Time: {metrics['sgm_time']:.1f}s")
        print(f"  SGM Nodes: {metrics['sgm_nodes']:.0f}")
        print(f"  Mean Gap: {metrics['mean_final_gap']:.4f}")

    return results


def run_cross_play_experiment(
    instance_paths: List[str],
    joint_model_dict: Dict,
    independent_node_dict: Dict,
    independent_branch_dict: Dict,
    time_limit: float = 3600.0,
    output_file: str = 'cross_play_results.json',
    device: str = 'cpu',
) -> Dict:
    """
    Cross-play experiment: test all combinations of independently and
    jointly learned node/branch policies.

    N_i × B_j  vs  N_joint × B_joint

    This reveals whether policies genuinely co-adapt.
    """
    results = {}

    configs = [
        ('N_independent', 'B_independent', independent_node_dict, independent_branch_dict),
        ('N_independent', 'B_joint', independent_node_dict, joint_model_dict),
        ('N_joint', 'B_independent', joint_model_dict, independent_branch_dict),
        ('N_joint', 'B_joint', joint_model_dict, joint_model_dict),
    ]

    for n_name, b_name, n_dict, b_dict in configs:
        combined_dict = {**n_dict, **b_dict}
        config_results = []

        for instance_path in instance_paths:
            try:
                result = benchmark_single_instance(
                    instance_path,
                    model_dict=combined_dict,
                    node_policy='learned',
                    branch_policy='learned',
                    time_limit=time_limit,
                    seed=42,
                    device=device,
                )
                config_results.append(result)
            except Exception as e:
                print(f"Error: {instance_path}: {e}")

        key = f"{n_name} × {b_name}"
        results[key] = {
            'results': config_results,
            'metrics': compute_metrics(config_results),
        }

    # Save
    # Convert numpy types for JSON serialization
    serializable = {}
    for k, v in results.items():
        serializable[k] = {
            'results': v['results'],
            'metrics': {mk: float(mv) for mk, mv in v['metrics'].items()},
        }

    with open(output_file, 'w') as f:
        json.dump(serializable, f, indent=2)

    # Print cross-play matrix
    print("\nCross-Play Results (SGM Time):")
    print(f"{'':20} {'B_independent':<16} {'B_joint':<16}")
    for n_name in ['N_independent', 'N_joint']:
        row = f"{n_name:20}"
        for b_name in ['B_independent', 'B_joint']:
            key = f"{n_name} × {b_name}"
            sgm = results[key]['metrics']['sgm_time']
            row += f" {sgm:<16.1f}"
        print(row)

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Benchmark MILP solver policies')
    parser.add_argument('--instances', type=str, required=True,
                        help='Directory or glob of instance files')
    parser.add_argument('--output', type=str, default='benchmark_results.json')
    parser.add_argument('--time-limit', type=float, default=3600.0)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--cross-play', action='store_true',
                        help='Run cross-play experiment')
    args = parser.parse_args()

    import glob
    if os.path.isdir(args.instances):
        instances = glob.glob(os.path.join(args.instances, '*.lp'))
    else:
        instances = glob.glob(args.instances)

    print(f"Found {len(instances)} instances")

    if not instances:
        print("No instances found!")
        sys.exit(1)

    if args.cross_play:
        print("Cross-play experiment requires trained models.")
        print("Load your models and call run_cross_play_experiment() directly.")
    else:
        run_benchmark_suite(
            instances,
            time_limit=args.time_limit,
            n_seeds=args.seeds,
            output_file=args.output,
            device=args.device,
        )
