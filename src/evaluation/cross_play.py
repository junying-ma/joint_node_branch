"""
Cross-Play Experiment Runner.

Implements the cross-play evaluation from idea.md Section 15:
  N_i × B_j  across independently and jointly learned policies.

This reveals whether policies genuinely co-adapt through joint training.
"""

import os
import sys
import json
import argparse
from typing import Dict, List, Optional
from collections import defaultdict

import numpy as np
import torch

from .solver_benchmark import benchmark_single_instance
from .metrics import compute_metrics


def run_cross_play(
    instance_paths: List[str],
    joint_model_dict: Dict,
    independent_node_dict: Optional[Dict] = None,
    independent_branch_dict: Optional[Dict] = None,
    baseline_dicts: Optional[Dict[str, Dict]] = None,
    time_limit: float = 3600.0,
    seed: int = 42,
    device: str = 'cpu',
    output_file: str = 'cross_play_results.json',
) -> Dict:
    """
    Run full cross-play experiment.

    Matrix:
              | B_default | B_independent | B_joint
    ----------+-----------+---------------+--------
    N_default |     X     |       X       |    X
    N_indep   |     X     |       X       |    X
    N_joint   |     X     |       X       |    X

    Optionally includes baseline (default/default) comparison.
    """
    configs = []

    # Default columns
    configs.append(('N_default', 'B_default', None))

    # Independent rows/columns
    if independent_node_dict:
        configs.append(('N_independent', 'B_default', independent_node_dict))
        configs.append(('N_independent', 'B_joint',
                        {**independent_node_dict, **joint_model_dict}))

    if independent_branch_dict:
        configs.append(('N_default', 'B_independent', independent_branch_dict))
        configs.append(('N_joint', 'B_independent',
                        {**joint_model_dict, **independent_branch_dict}))

    # Joint row
    configs.append(('N_joint', 'B_default', joint_model_dict))
    configs.append(('N_default', 'B_joint', joint_model_dict))
    configs.append(('N_joint', 'B_joint', joint_model_dict))

    # Remove duplicates
    seen = set()
    unique_configs = []
    for name_n, name_b, md in configs:
        key = (name_n, name_b)
        if key not in seen:
            seen.add(key)
            unique_configs.append((name_n, name_b, md))

    results_by_config = {}
    all_results = []

    for name_n, name_b, model_dict in unique_configs:
        node_pol = 'learned' if 'N_joint' in name_n or 'N_independent' in name_n else 'default'
        branch_pol = 'learned' if 'B_joint' in name_b or 'B_independent' in name_b else 'default'

        npol_override = name_n.replace('N_', '')

        config_results = []
        for instance_path in instance_paths:
            try:
                result = benchmark_single_instance(
                    instance_path,
                    model_dict=model_dict,
                    node_policy=npol_override,
                    branch_policy=branch_pol,
                    time_limit=time_limit,
                    seed=seed,
                    device=device,
                )
                result['config'] = f"{name_n} × {name_b}"
                config_results.append(result)
                all_results.append(result)
            except Exception as e:
                print(f"  Error on {instance_path} ({name_n}×{name_b}): {e}")

        results_by_config[f"{name_n} × {name_b}"] = {
            'results': config_results,
            'metrics': compute_metrics(config_results),
        }

    # Print cross-play matrix
    node_types = sorted(set(k.split(' × ')[0] for k in results_by_config))
    branch_types = sorted(set(k.split(' × ')[1] for k in results_by_config))

    print("\n" + "=" * 70)
    print("CROSS-PLAY RESULTS")
    print("=" * 70)

    # SGM Time matrix
    print("\n--- Shifted Geometric Mean Solving Time (s) ---")
    header = f"{'':16}" + "".join(f"{bt:<14}" for bt in branch_types)
    print(header)
    print("-" * len(header))
    for nt in node_types:
        row = f"{nt:16}"
        for bt in branch_types:
            key = f"{nt} × {bt}"
            if key in results_by_config:
                sgm = results_by_config[key]['metrics']['sgm_time']
                row += f" {sgm:<13.1f}"
            else:
                row += f" {'--':13}"
        print(row)

    # Solved fraction matrix
    print("\n--- Solved Fraction ---")
    print(header)
    print("-" * len(header))
    for nt in node_types:
        row = f"{nt:16}"
        for bt in branch_types:
            key = f"{nt} × {bt}"
            if key in results_by_config:
                sf = results_by_config[key]['metrics']['solved_fraction']
                row += f" {sf:<13.2%}"
            else:
                row += f" {'--':13}"
        print(row)

    # Synergy analysis
    if len(all_results) >= 4:
        synergy = _compute_synergy(all_results, results_by_config)
        if synergy:
            print(f"\n--- Synergy Analysis ---")
            print(f"β_N  (Node only gain):     {synergy['beta_N']:.1f}")
            print(f"β_B  (Branch only gain):   {synergy['beta_B']:.1f}")
            print(f"β_NB (Interaction gain):   {synergy['beta_NB']:.1f}")
            print(f"Synergy ratio:             {synergy['synergy_ratio']:.3f}")
            if synergy['synergy_ratio'] > 0:
                print("  → Positive synergy: joint training beats additive gains")
            else:
                print("  → No positive synergy detected")

    # Save
    serializable = {}
    for k, v in results_by_config.items():
        serializable[k] = {
            'results': v['results'],
            'metrics': {mk: (float(mv) if isinstance(mv, (np.floating, np.integer)) else mv)
                        for mk, mv in v['metrics'].items()},
        }

    with open(output_file, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {output_file}")

    return results_by_config


def _compute_synergy(all_results, results_by_config) -> Optional[Dict]:
    """Compute synergy metric from cross-play results."""
    from .metrics import compute_synergy_metric

    # Extract times per instance for each config
    instances = sorted(set(r['instance'] for r in all_results))
    if len(instances) < 4:
        return None

    Y = []  # performance (negative time = better)
    N = []  # learned node indicator
    B = []  # learned branch indicator

    for r in all_results:
        config = r.get('config', '')
        Y.append(-r['time'])  # negative so higher = better
        N.append(1.0 if 'N_joint' in config or 'N_independent' in config else 0.0)
        B.append(1.0 if 'B_joint' in config or 'B_independent' in config else 0.0)

    Y = np.array(Y)
    N = np.array(N)
    B = np.array(B)

    return compute_synergy_metric(Y, N, B)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Cross-play experiment')
    parser.add_argument('--instances', type=str, required=True)
    parser.add_argument('--joint-model', type=str, required=True,
                        help='Path to joint model checkpoint')
    parser.add_argument('--independent-node-model', type=str, default=None)
    parser.add_argument('--independent-branch-model', type=str, default=None)
    parser.add_argument('--output', type=str, default='cross_play_results.json')
    parser.add_argument('--time-limit', type=float, default=3600.0)
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()

    import glob
    if os.path.isdir(args.instances):
        instances = glob.glob(os.path.join(args.instances, '*.lp'))
    else:
        instances = glob.glob(args.instances)

    # Load models
    joint_dict = torch.load(args.joint_model, map_location=args.device)
    indep_node = (torch.load(args.independent_node_model, map_location=args.device)
                  if args.independent_node_model else None)
    indep_branch = (torch.load(args.independent_branch_model, map_location=args.device)
                    if args.independent_branch_model else None)

    run_cross_play(
        instances,
        joint_dict,
        independent_node_dict=indep_node,
        independent_branch_dict=indep_branch,
        time_limit=args.time_limit,
        device=args.device,
        output_file=args.output,
    )
