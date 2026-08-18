#!/usr/bin/env python3
"""
Clean benchmark: Default SCIP vs Joint TD-JEPA (no time limit).

Measures:
  - Total solving time
  - Total nodes
  - LP iterations
  - ML inference overhead (time spent in model calls)
  - NaN fallback rate (% of decisions where model produced NaN)
  - Optimal value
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
from src.predictors.node_predictor import NodePredictor, NodeTargetPredictor
from src.predictors.branch_predictor import BranchPredictor, BranchTargetPredictor
from src.policies.node_policy import NodePolicy
from src.policies.branch_policy import BranchPolicy
from src.scip_plugins.dynamic_features import DYNAMIC_FEATURE_SCHEMA_VERSION
from src.scip_plugins.node_selector import LearnedNodeSelector
from src.scip_plugins.branching_rule import LearnedBranchingRule


# ── Timing instrumentation ──
class TimedNodeSelector(LearnedNodeSelector):
    """Node selector with inference timing."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.total_inference_time = 0.0
        self.total_calls = 0
        self.nan_fallbacks = 0

    def nodeinit(self):
        super().nodeinit()
        self.total_inference_time = 0.0
        self.total_calls = 0
        self.nan_fallbacks = 0

    def nodeselect(self):
        t0 = time.time()
        result = super().nodeselect()
        dt = time.time() - t0
        self.total_inference_time += dt
        self.total_calls += 1
        return result


class TimedBranchRule(LearnedBranchingRule):
    """Branching rule with inference timing."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.total_inference_time = 0.0
        self.total_calls = 0

    def branchinit(self):
        super().branchinit()
        self.total_inference_time = 0.0
        self.total_calls = 0

    def branchexeclp(self, allowaddcons):
        t0 = time.time()
        result = super().branchexeclp(allowaddcons)
        dt = time.time() - t0
        self.total_inference_time += dt
        self.total_calls += 1
        return result


def load_models(ckpt_path, device='cpu'):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    schema_version = ckpt.get('feature_schema_version', 1)
    if schema_version != DYNAMIC_FEATURE_SCHEMA_VERSION:
        raise ValueError(
            f'checkpoint uses feature schema {schema_version}; expected '
            f'{DYNAMIC_FEATURE_SCHEMA_VERSION}. Recollect and retrain first.')
    a = ckpt['args']
    # Handle different checkpoint formats
    if 'emb_size' not in a:
        # Joint IL+TD-JEPA checkpoint - try to infer from model weights
        sd = ckpt['models']['static_encoder']
        emb_size = sd['cons_embedding.1.weight'].shape[0] if 'cons_embedding.1.weight' in sd else 64
        latent_dim = ckpt['models']['F_N'].get('predictor.2.weight', torch.zeros(32, 128)).shape[0] if 'F_N' in ckpt['models'] else 32
        # Try to get args from the IL checkpoint
        il_path = ckpt.get('il_checkpoint', '')
        if il_path and os.path.exists(il_path):
            try:
                il_ckpt = torch.load(il_path, map_location=device, weights_only=False)
                a = il_ckpt['args']
            except Exception:
                pass
        if 'emb_size' not in a:
            a = {'emb_size': emb_size, 'latent_dim': latent_dim, 'z_dim': 16}
    models = {
        'static_encoder': StaticMILPEncoder(emb_size=a['emb_size']),
        'node_encoder': NodeStateEncoder(emb_size=a['emb_size']),
        'branch_encoder': BranchStateEncoder(emb_size=a['emb_size']),
        'task_encoder': TaskEncoder(emb_size=a['emb_size'],
                                     latent_dim=a['latent_dim'],
                                     z_dim=a['z_dim'], use_z=True),
        'F_N': NodePredictor(a['emb_size'], a['latent_dim'], a['z_dim']),
        'F_B': BranchPredictor(a['emb_size'], a['latent_dim'], a['z_dim']),
    }
    models['F_N_target'] = NodeTargetPredictor(models['F_N'])
    models['F_B_target'] = BranchTargetPredictor(models['F_B'])
    policy_mode = ckpt.get('policy_mode', 'direct')
    use_sf = policy_mode == 'successor_feature'
    models['node_policy'] = NodePolicy(a['emb_size'], a['latent_dim'],
                                        a['z_dim'], use_successor_feature=use_sf)
    models['branch_policy'] = BranchPolicy(a['emb_size'], a['latent_dim'],
                                            a['z_dim'], use_successor_feature=use_sf)

    for k, m in models.items():
        m.load_state_dict(ckpt['models'][k])
        m.to(device)
        m.eval()
    return models


def precompute_static(inst, model_dict, device='cpu'):
    """Extract static features via Ecole BEFORE registering plugins."""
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


def solve_one(inst, model_dict=None, time_limit=None, device='cpu', seed=42,
              skip_rate=0, max_candidates=200,
              learned_component='joint'):
    """Solve one instance, return detailed metrics."""
    wall_start = time.time()
    static_emb = None
    node_timer = None
    branch_timer = None
    preprocessing_time = 0.0

    if model_dict:
        preprocessing_start = time.time()
        static_emb = precompute_static(inst, model_dict, device)
        preprocessing_time = time.time() - preprocessing_start

    m = scip.Model()
    m.setIntParam('display/verblevel', 0)
    m.readProblem(inst)
    if time_limit:
        remaining_time = max(0.001, time_limit - (time.time() - wall_start))
        m.setRealParam('limits/time', remaining_time)

    seed = seed % 2147483648
    m.setBoolParam('randomization/permutevars', True)
    m.setIntParam('randomization/permutationseed', seed)

    if model_dict:
        if learned_component in ('node', 'joint'):
            node_timer = TimedNodeSelector(
                model_dict=model_dict, device=device,
                candidate_mode='topk_bound', exploration_frac=0.0,
                random_seed=seed, static_embeddings=static_emb,
                skip_rate=skip_rate, max_candidates=max_candidates)
            m.includeNodesel(node_timer, 't_ns', 'timed', 9999999, 0)
        if learned_component in ('branch', 'joint'):
            branch_timer = TimedBranchRule(
                model_dict=model_dict, device=device,
                static_embeddings=static_emb)
            m.includeBranchrule(
                branch_timer, 't_br', 'timed', 9999999, -1, 1.0)

    solve_start = time.time()
    m.optimize()
    solve_time = time.time() - solve_start
    total_time = time.time() - wall_start

    result = {
        'instance': os.path.basename(inst),
        'learned_component': learned_component if model_dict else 'default',
        'status': m.getStatus(),
        'solved': m.getStatus() == 'optimal',
        'total_time': total_time,
        'solve_time': solve_time,
        'preprocessing_time': preprocessing_time,
        'nodes': m.getNNodes(),
        'lp_iterations': m.getNLPIterations(),
        'primal_bound': m.getPrimalbound(),
        'dual_bound': m.getDualbound(),
        'gap': m.getGap(),
    }
    try:
        result['obj'] = m.getObjVal()
    except Exception:
        result['obj'] = None

    if node_timer:
        result['node_inference_time'] = node_timer.total_inference_time
        result['node_calls'] = node_timer.total_calls
        result['node_avg_ms'] = (node_timer.total_inference_time /
                                  max(1, node_timer.total_calls) * 1000)
    if branch_timer:
        result['branch_inference_time'] = branch_timer.total_inference_time
        result['branch_calls'] = branch_timer.total_calls
        result['branch_avg_ms'] = (branch_timer.total_inference_time /
                                    max(1, branch_timer.total_calls) * 1000)
    result['total_inference_time'] = sum(
        timer.total_inference_time
        for timer in (node_timer, branch_timer)
        if timer is not None)
    result['inference_pct'] = (
        result['total_inference_time'] / total_time * 100
        if total_time > 0 else 0)

    m.freeProb()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--problem', required=True,
                        choices=['setcover', 'indset', 'facilities'])
    parser.add_argument('--split', default='train',
                        choices=['train', 'valid', 'test'])
    parser.add_argument('--model', type=str, default=None,
                        help='Path to model checkpoint (omit for default SCIP only)')
    parser.add_argument('--n-seeds', type=int, default=3)
    parser.add_argument('--max-instances', type=int, default=10)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--time-limit', type=float, default=None,
                        help='Time limit per instance (seconds). None = unlimited.')
    parser.add_argument('--skip-rate', type=int, default=0,
                        help='Call learned model every K steps (0=always)')
    parser.add_argument('--max-candidates', type=int, default=200,
                        help='Max open nodes to consider')
    parser.add_argument('--learned-component', default='joint',
                        choices=['node', 'branch', 'joint'],
                        help='Run a node-only, branch-only, or joint ablation')
    args = parser.parse_args()

    device = args.device
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Load model — resolve relative paths
    model_dict = None
    if args.model:
        model_path = args.model
        if not os.path.isabs(model_path):
            model_path = os.path.join(project_root, model_path)
        print(f'Loading model: {model_path}')
        model_dict = load_models(model_path, device)
        print(f'  emb_size={model_dict["static_encoder"].emb_size}')

    # Find instances
    # Resolve relative to project root
    inst_dir = os.path.join(project_root, 'data', 'instances',
                             args.problem, args.split)
    print(f"Instance dir: {inst_dir}")
    if not os.path.isdir(inst_dir):
        print(f"ERROR: Instance directory not found: {inst_dir}")
        sys.exit(1)
    inst_paths = sorted([
        os.path.join(inst_dir, f) for f in os.listdir(inst_dir)
        if f.endswith('.lp')
    ])[:args.max_instances]

    if not inst_paths:
        print(f'No instances found in {inst_dir}')
        return

    print(f'\nRunning on {len(inst_paths)} {args.problem} instances '
          f'× {args.n_seeds} seeds = {len(inst_paths)*args.n_seeds*2} solves')
    if args.time_limit is None:
        print('No time limit — solving to optimality')
    else:
        print(f'Time limit: {args.time_limit:.1f}s per solve')
    print()

    results_default = []
    results_learned = []

    for i, inst in enumerate(inst_paths):
        for s in range(args.n_seeds):
            seed = (1000 + i * 100 + s) % 2147483648

            # Default
            r_def = solve_one(inst, model_dict=None, time_limit=args.time_limit,
                               device=device, seed=seed)
            r_def['seed'] = seed
            results_default.append(r_def)

            # Learned
            r_learn = solve_one(inst, model_dict=model_dict, time_limit=args.time_limit,
                                 device=device, seed=seed,
                                 skip_rate=args.skip_rate,
                                 max_candidates=args.max_candidates,
                                 learned_component=args.learned_component)
            r_learn['seed'] = seed
            results_learned.append(r_learn)

            # Print per-instance
            d = r_def
            l = r_learn
            node_delta = ((l['nodes'] - d['nodes']) / max(1, d['nodes']) * 100
                           if d['nodes'] > 0 else 0)
            time_delta = ((l['total_time'] - d['total_time']) /
                           max(0.1, d['total_time']) * 100)
            inf_ms = l.get('total_inference_time', 0) * 1000

            status = '✓' if l['solved'] else '✗'
            print(f'  [{i+1}/{len(inst_paths)} s={s}] {status} '
                  f'default: {d["nodes"]:4d}n {d["total_time"]:5.1f}s | '
                  f'learned: {l["nodes"]:4d}n {l["total_time"]:5.1f}s '
                  f'(inf={inf_ms:.0f}ms) | '
                  f'Δnodes={node_delta:+.0f}% Δtime={time_delta:+.0f}%')

    # ── Summary ──
    print(f'\n{"="*65}')
    print(f'SUMMARY: {args.problem} ({len(inst_paths)} instances × {args.n_seeds} seeds)')
    print(f'{"="*65}')

    learned_name = f'TD-JEPA ({args.learned_component})'
    for name, results in [('Default SCIP', results_default),
                          (learned_name, results_learned)]:
        solved = sum(1 for r in results if r['solved'])
        times = [r['total_time'] for r in results]
        nodes = [r['nodes'] for r in results]
        lp = [r['lp_iterations'] for r in results]
        inf_times = [r.get('total_inference_time', 0) for r in results]

        print(f'\n  {name}:')
        print(f'    Solved: {solved}/{len(results)}')
        print(f'    Time:   {np.mean(times):.1f}s (±{np.std(times):.1f}) '
              f'[min={np.min(times):.1f}, max={np.max(times):.1f}]')
        print(f'    Nodes:  {np.mean(nodes):.0f} (±{np.std(nodes):.0f}) '
              f'[min={np.min(nodes)}, max={np.max(nodes)}]')
        print(f'    LP:     {np.mean(lp):.0f} (±{np.std(lp):.0f})')

        if any(t > 0 for t in inf_times):
            print(f'    ML inf: {np.mean(inf_times)*1000:.0f}ms total '
                  f'({np.mean(inf_times)/max(0.001,np.mean(times))*100:.1f}% of solving time)')

    # Per-instance paired comparison
    print(f'\n  Per-instance (averaged over seeds):')
    print(f'  {"Instance":<20s} {"Default":>8s} {"Learned":>8s} {"ΔNodes":>8s} {"ΔTime":>8s}')
    print(f'  {"-"*20} {"-"*8} {"-"*8} {"-"*8} {"-"*8}')
    inst_names = sorted(set(r['instance'] for r in results_default))
    for iname in inst_names:
        d_avg = np.mean([r['nodes'] for r in results_default
                          if r['instance'] == iname])
        l_avg = np.mean([r['nodes'] for r in results_learned
                          if r['instance'] == iname])
        dt_avg = np.mean([r['total_time'] for r in results_default
                           if r['instance'] == iname])
        lt_avg = np.mean([r['total_time'] for r in results_learned
                           if r['instance'] == iname])
        dn = (l_avg - d_avg) / max(1, d_avg) * 100
        dtime = (lt_avg - dt_avg) / max(0.1, dt_avg) * 100
        print(f'  {iname:<20s} {d_avg:8.1f} {l_avg:8.1f} {dn:7.0f}% {dtime:7.0f}%')

    # Save
    if args.output:
        output_path = args.output
        if not os.path.isabs(output_path):
            output_path = os.path.join(project_root, output_path)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump({
                'learned_component': args.learned_component,
                'default': results_default,
                'learned': results_learned,
            }, f, indent=2, default=str)
        print(f'\nResults saved to {args.output}')


if __name__ == '__main__':
    main()
