#!/usr/bin/env python3
"""
Cross-Play Experiment.

Tests whether Joint TD-JEPA training produces genuinely co-adapted
Node and Branch policies, or whether the gain is just additive.

Matrix:
              B_independent    B_joint
N_independent      X              X
N_joint            X              X

Where:
- "Independent" = IL warm-start (separate CE losses, no coupling)
- "Joint" = IL+TD-JEPA (cross-phase F_N ↔ F_B bootstrap)

Usage:
    python scripts/run_cross_play.py \
        --il-checkpoint trained_models/setcover/il_warmstart.pt \
        --joint-checkpoint trained_models/setcover/joint_il_tdjepa.pt \
        --problem setcover --split valid --device cuda:0
"""

import os, sys, time, json, argparse
import numpy as np
import torch
import pyscipopt as scip
import ecole

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.encoders.static_milp_encoder import StaticMILPEncoder
from src.encoders.node_state_encoder import NodeStateEncoder
from src.encoders.branch_state_encoder import BranchStateEncoder
from src.encoders.task_encoder import TaskEncoder
from src.predictors.node_predictor import NodePredictor
from src.predictors.branch_predictor import BranchPredictor
from src.policies.node_policy import NodePolicy
from src.policies.branch_policy import BranchPolicy
from src.scip_plugins.dynamic_features import DYNAMIC_FEATURE_SCHEMA_VERSION
from src.scip_plugins.node_selector import LearnedNodeSelector
from src.scip_plugins.branching_rule import LearnedBranchingRule


def build_cross_play_models(il_ckpt_path, joint_ckpt_path):
    il_ckpt = torch.load(il_ckpt_path, map_location=device, weights_only=False)
    jt_ckpt = torch.load(joint_ckpt_path, map_location=device, weights_only=False)
    for name, checkpoint in [('IL', il_ckpt), ('joint', jt_ckpt)]:
        schema_version = checkpoint.get('feature_schema_version', 1)
        if schema_version != DYNAMIC_FEATURE_SCHEMA_VERSION:
            raise ValueError(
                f'{name} checkpoint uses feature schema {schema_version}; '
                f'expected {DYNAMIC_FEATURE_SCHEMA_VERSION}')
    il_a = il_ckpt['args']
    jt_a = jt_ckpt['args']
    emb_size = il_a.get('emb_size', jt_a.get('emb_size', 64))
    latent_dim = il_a.get('latent_dim', jt_a.get('latent_dim', 32))
    z_dim = il_a.get('z_dim', jt_a.get('z_dim', 16))

    def make_base(node_use_sf, branch_use_sf):
        return {
            'static_encoder': StaticMILPEncoder(emb_size=emb_size),
            'node_encoder': NodeStateEncoder(emb_size=emb_size),
            'branch_encoder': BranchStateEncoder(emb_size=emb_size),
            'task_encoder': TaskEncoder(emb_size=emb_size, latent_dim=latent_dim,
                                         z_dim=z_dim, use_z=True),
            'F_N': NodePredictor(emb_size, latent_dim, z_dim),
            'F_B': BranchPredictor(emb_size, latent_dim, z_dim),
            'node_policy': NodePolicy(emb_size, latent_dim, z_dim,
                                       use_successor_feature=node_use_sf),
            'branch_policy': BranchPolicy(emb_size, latent_dim, z_dim,
                                           use_successor_feature=branch_use_sf),
        }

    variants = {}
    for np_name, np_src in [('N_indep', il_ckpt), ('N_joint', jt_ckpt)]:
        for bp_name, bp_src in [('B_indep', il_ckpt), ('B_joint', jt_ckpt)]:
            key = f'{np_name}_{bp_name}'
            m = make_base(
                np_src.get('policy_mode', 'direct') == 'successor_feature',
                bp_src.get('policy_mode', 'direct') == 'successor_feature')
            for k in ['static_encoder', 'node_encoder', 'branch_encoder',
                      'task_encoder', 'F_N', 'F_B']:
                if k in jt_ckpt['models']:
                    m[k].load_state_dict(jt_ckpt['models'][k])
                m[k].to(device).eval()
            m['node_policy'].load_state_dict(np_src['models']['node_policy'])
            m['branch_policy'].load_state_dict(bp_src['models']['branch_policy'])
            m['node_policy'].to(device).eval()
            m['branch_policy'].to(device).eval()
            variants[key] = m
    return variants


def precompute_static(inst, model_dict, device):
    m = scip.Model()
    m.setIntParam('display/verblevel', 0)
    m.readProblem(inst)
    em = ecole.core.scip.Model.from_pyscipopt(m)
    obs = ecole.observation.MilpBipartite().extract(em, False)
    cf = np.array(obs.constraint_features, dtype=np.float32)
    vf = np.array(obs.variable_features, dtype=np.float32)
    ef = obs.edge_features
    e_idx = np.array(ef.indices, dtype=np.int64)
    e_val = np.array(ef.values, dtype=np.float32).reshape(-1, 1)
    with torch.no_grad():
        var_emb, cons_emb = model_dict['static_encoder'](
            torch.from_numpy(cf).float().to(device),
            torch.from_numpy(e_idx).long().to(device),
            torch.from_numpy(e_val).float().to(device),
            torch.from_numpy(vf).float().to(device),
            int(cf.shape[0]), int(vf.shape[0]),
        )
    m.freeProb()
    return (var_emb, cons_emb)


def solve_one(inst, model_dict, time_limit, device, seed):
    static_emb = precompute_static(inst, model_dict, device)

    m = scip.Model()
    m.setIntParam('display/verblevel', 0)
    m.readProblem(inst)
    if time_limit:
        m.setRealParam('limits/time', time_limit)
    seed = seed % 2147483648
    m.setBoolParam('randomization/permutevars', True)
    m.setIntParam('randomization/permutationseed', seed)

    t0 = time.time()

    ns = LearnedNodeSelector(model_dict=model_dict, device=device,
                              static_embeddings=static_emb)
    br = LearnedBranchingRule(model_dict=model_dict, device=device,
                               static_embeddings=static_emb)
    m.includeNodesel(ns, 'cp_ns', 'cross-play', 9999999, 0)
    m.includeBranchrule(br, 'cp_br', 'cross-play', 9999999, -1, 1.0)

    m.optimize()
    dt = time.time() - t0

    r = {
        'status': m.getStatus(),
        'solved': m.getStatus() == 'optimal',
        'nodes': m.getNNodes(),
        'time': dt,
        'lp_iterations': m.getNLPIterations(),
    }
    try:
        r['obj'] = m.getObjVal()
    except Exception:
        r['obj'] = None
    m.freeProb()
    return r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--il-checkpoint', required=True)
    parser.add_argument('--joint-checkpoint', required=True)
    parser.add_argument('--problem', required=True)
    parser.add_argument('--split', default='valid')
    parser.add_argument('--time-limit', type=float, default=120)
    parser.add_argument('--n-seeds', type=int, default=3)
    parser.add_argument('--max-instances', type=int, default=5)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()

    global device
    device = args.device

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    inst_dir = os.path.join(project_root, 'data', 'instances',
                             args.problem, args.split)
    inst_paths = sorted([os.path.join(inst_dir, f) for f in os.listdir(inst_dir)
                          if f.endswith('.lp')])[:args.max_instances]

    print(f"Cross-Play Experiment: {len(inst_paths)} {args.problem} × "
          f"{args.n_seeds} seeds = {len(inst_paths)*args.n_seeds*4} solves")
    print(f"IL checkpoint: {args.il_checkpoint}")
    print(f"Joint checkpoint: {args.joint_checkpoint}")

    # Build 4 model variants
    print("\nBuilding cross-play model variants...")
    variants = build_cross_play_models(args.il_checkpoint, args.joint_checkpoint)
    print(f"  Variants: {list(variants.keys())}")

    # Run all combinations
    all_results = {}
    for vname, model_dict in variants.items():
        print(f"\n{'='*50}")
        print(f"  {vname}")
        print(f"{'='*50}")

        results = []
        for inst in inst_paths:
            for s in range(args.n_seeds):
                seed = hash(f"{inst}_{vname}_{s}") % (2**32)
                try:
                    r = solve_one(inst, model_dict, args.time_limit, device, seed)
                    r['instance'] = os.path.basename(inst)
                    r['variant'] = vname
                    r['seed'] = seed
                    results.append(r)
                    status = '✓' if r['solved'] else '✗'
                    print(f"  {status} {r['instance']}: "
                          f"nodes={r['nodes']:5d}, time={r['time']:.1f}s, obj={r['obj']}")
                except Exception as e:
                    print(f"  ✗ {os.path.basename(inst)}: {type(e).__name__}: {e}")
        all_results[vname] = results

    # Summary
    print(f"\n{'='*65}")
    print("CROSS-PLAY RESULTS")
    print(f"{'='*65}")

    # Per-variant summary
    variant_stats = {}
    for vname, results in all_results.items():
        nodes = [r['nodes'] for r in results]
        times = [r['total_time'] if 'total_time' in r else r.get('time', 0)
                 for r in results]
        solved = sum(1 for r in results if r['solved'])
        variant_stats[vname] = {
            'avg_nodes': np.mean(nodes),
            'avg_time': np.mean(times),
            'solved': f"{solved}/{len(results)}",
        }

    # Print matrix
    print(f"\n{'':>20} {'B_independent':>16} {'B_joint':>16}")
    print(f"{'':>20} {'nodes':>7} {'time':>7}  {'nodes':>7} {'time':>7}")
    print(f"{'':>20} {'-------':>7} {'-------':>7}  {'-------':>7} {'-------':>7}")

    for n_type in ['N_indep', 'N_joint']:
        row = f"{n_type:>20}"
        for b_type in ['B_indep', 'B_joint']:
            key = f"{n_type}_{b_type}"
            if key in variant_stats:
                s = variant_stats[key]
                row += f" {s['avg_nodes']:7.1f} {s['avg_time']:6.1f}s "
        print(row)

    # Compute synergy
    print(f"\n--- Synergy Analysis ---")
    n_indep_b_indep = variant_stats['N_indep_B_indep']['avg_nodes']
    n_indep_b_joint = variant_stats['N_indep_B_joint']['avg_nodes']
    n_joint_b_indep = variant_stats['N_joint_B_indep']['avg_nodes']
    n_joint_b_joint = variant_stats['N_joint_B_joint']['avg_nodes']

    # Independent gains
    node_joint_gain = n_indep_b_indep - n_joint_b_indep  # fixing B=indep, improving N
    branch_joint_gain = n_indep_b_indep - n_indep_b_joint  # fixing N=indep, improving B
    joint_both_gain = n_indep_b_indep - n_joint_b_joint   # both jointly trained
    additive_gain = node_joint_gain + branch_joint_gain    # sum of individual gains
    synergy = joint_both_gain - additive_gain              # extra from co-adaptation

    print(f"  N_indep × B_indep (both IL):    {n_indep_b_indep:.1f} nodes")
    print(f"  N_joint × B_joint (both Joint):  {n_joint_b_joint:.1f} nodes")
    print(f"  N-only improvement:              {node_joint_gain:+.1f}")
    print(f"  B-only improvement:              {branch_joint_gain:+.1f}")
    print(f"  Additive sum:                    {additive_gain:+.1f}")
    print(f"  Joint combined improvement:      {joint_both_gain:+.1f}")
    print(f"  SYNERGY (extra beyond additive): {synergy:+.1f}")
    if synergy > 0:
        print(f"  → Positive synergy: joint training produces co-adapted policies ✅")
    else:
        print(f"  → No synergy detected: gains are additive")

    # Save
    if args.output:
        output_path = args.output
        if not os.path.isabs(output_path):
            output_path = os.path.join(project_root, output_path)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump({
                'variant_stats': {k: {kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else str(vv)
                                      for kk, vv in v.items()}
                                  for k, v in variant_stats.items()},
                'results': all_results,
                'synergy': float(synergy),
            }, f, indent=2, default=str)
        print(f"\nResults saved to {output_path}")


if __name__ == '__main__':
    main()
