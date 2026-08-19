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


def warmup_models(model_dict, device):
    """Run one tiny forward pass so framework startup is outside timings."""
    static_encoder = model_dict['static_encoder']
    cons_nfeats = static_encoder.cons_nfeats
    edge_nfeats = static_encoder.edge_nfeats
    var_nfeats = static_encoder.var_nfeats
    with torch.no_grad():
        cons = torch.zeros(2, cons_nfeats, device=device)
        edge_idx = torch.tensor([[0, 1], [0, 1]], device=device)
        edge_values = torch.ones(2, edge_nfeats, device=device)
        variables = torch.zeros(2, var_nfeats, device=device)
        var_emb, cons_emb = static_encoder(
            cons, edge_idx, edge_values, variables, 2, 2)

        open_nodes = torch.zeros(2, 5, device=device)
        global_features = torch.zeros(1, 8, device=device)
        phi_n = model_dict['node_encoder'](
            var_emb, cons_emb,
            torch.tensor([2], device=device),
            torch.tensor([2], device=device),
            open_nodes, torch.tensor([2], device=device), global_features)
        node_emb = model_dict['node_encoder'].get_open_node_embeddings(open_nodes)
        z = model_dict['task_encoder'].encode_z(
            torch.zeros(1, 8, device=device))
        if model_dict['node_policy'].use_successor_feature:
            node_values = model_dict['F_N'](
                phi_n.expand(2, -1), node_emb, z.expand(2, -1))
            model_dict['node_policy'](
                phi_n, node_emb, [2], F_N_values=node_values, z=z)
        else:
            model_dict['node_policy'](phi_n, node_emb, [2])

        candidate_indices = torch.tensor([0, 1], device=device)
        candidate_features = torch.zeros(2, 10, device=device)
        phi_b = model_dict['branch_encoder'](
            var_emb, torch.tensor([2], device=device), candidate_indices,
            candidate_features, torch.tensor([2], device=device),
            torch.zeros(1, 4, device=device),
            torch.zeros(1, 3, device=device))
        candidate_emb = model_dict['branch_encoder'].get_candidate_embeddings(
            var_emb, candidate_indices, candidate_features)
        if model_dict['branch_policy'].use_successor_feature:
            branch_values = model_dict['F_B'](
                phi_b.expand(2, -1), candidate_emb, z.expand(2, -1))
            model_dict['branch_policy'](
                phi_b, candidate_emb, [2],
                F_B_values=branch_values, z=z)
        else:
            model_dict['branch_policy'](phi_b, candidate_emb, [2])

    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


def solve_one(inst, model_dict=None, time_limit=None, device='cpu', seed=42,
              skip_rate=0, max_candidates=200,
              learned_component='joint', branch_confidence_threshold=0.0,
              branch_margin_threshold=0.0, branch_skip_rate=0,
              baseline_branching='default', node_selection='default',
              solver_label=None):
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

    if node_selection != 'default':
        m.setIntParam(
            f'nodeselection/{node_selection}/stdpriority', 9999999)

    if model_dict is None and baseline_branching != 'default':
        m.setIntParam(
            f'branching/{baseline_branching}/priority', 9999999)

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
                static_embeddings=static_emb,
                confidence_threshold=branch_confidence_threshold,
                margin_threshold=branch_margin_threshold,
                skip_rate=branch_skip_rate)
            m.includeBranchrule(
                branch_timer, 't_br', 'timed', 9999999, -1, 1.0)

    solve_start = time.time()
    m.optimize()
    solve_time = time.time() - solve_start
    total_time = time.time() - wall_start

    result = {
        'instance': os.path.basename(inst),
        'learned_component': (
            solver_label or (learned_component if model_dict else 'default')),
        'node_selection': node_selection,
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
        result['node_model_calls'] = node_timer.model_calls
        result['node_trivial_calls'] = node_timer.trivial_calls
        result['node_skipped_calls'] = node_timer.skipped_calls
    if branch_timer:
        result['branch_inference_time'] = branch_timer.total_inference_time
        result['branch_calls'] = branch_timer.total_calls
        result['branch_avg_ms'] = (branch_timer.total_inference_time /
                                    max(1, branch_timer.total_calls) * 1000)
        result['branch_model_calls'] = branch_timer.model_calls
        result['branch_trivial_calls'] = branch_timer.trivial_calls
        result['branch_fallback_calls'] = branch_timer.fallback_calls
        result['branch_skipped_calls'] = branch_timer.skipped_calls
        result['branch_mean_confidence'] = (
            branch_timer.confidence_sum / max(1, branch_timer.model_calls))
    result['total_inference_time'] = sum(
        timer.total_inference_time
        for timer in (node_timer, branch_timer)
        if timer is not None)
    result['inference_pct'] = (
        result['total_inference_time'] / total_time * 100
        if total_time > 0 else 0)

    m.freeProb()
    return result


def pair_run_order(mode, pair_index):
    """Return a counterbalanced execution order for one paired comparison."""
    if mode == 'default-first':
        return ('default', 'learned')
    if mode == 'learned-first':
        return ('learned', 'default')
    if pair_index % 2 == 0:
        return ('default', 'learned')
    return ('learned', 'default')


def paired_outcome(default, learned, tolerance=1e-9):
    """Compare a paired solve using solve status, then time or final gap."""
    if default['solved'] != learned['solved']:
        return 'learned' if learned['solved'] else 'default'

    metric = 'total_time' if default['solved'] else 'gap'
    delta = learned[metric] - default[metric]
    if abs(delta) <= tolerance:
        return 'tie'
    return 'learned' if delta < 0 else 'default'


def paired_time_ratio_ci(default_results, learned_results,
                         n_resamples=10000, seed=0):
    """Bootstrap the paired geometric-mean learned/default time ratio."""
    paired_times = [
        (default['total_time'], learned['total_time'])
        for default, learned in zip(default_results, learned_results)
        if default['solved'] and learned['solved']
    ]
    if not paired_times:
        return None

    log_ratios = np.log([
        learned_time / default_time
        for default_time, learned_time in paired_times
    ])
    ratio = float(np.exp(np.mean(log_ratios)))
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, len(log_ratios), size=(n_resamples, len(log_ratios)))
    bootstrap_ratios = np.exp(np.mean(log_ratios[indices], axis=1))
    low, high = np.percentile(bootstrap_ratios, [2.5, 97.5])
    return {
        'n_pairs': len(paired_times),
        'geometric_mean_ratio': ratio,
        'ci95': [float(low), float(high)],
    }


def paired_gap_ratio_ci(default_results, learned_results,
                        n_resamples=10000, seed=0):
    """Bootstrap paired learned/default gap ratios for jointly unsolved runs."""
    paired_gaps = [
        (default['gap'], learned['gap'])
        for default, learned in zip(default_results, learned_results)
        if (not default['solved'] and not learned['solved'] and
            np.isfinite(default['gap']) and np.isfinite(learned['gap']) and
            default['gap'] > 0.0 and learned['gap'] > 0.0)
    ]
    if not paired_gaps:
        return None

    log_ratios = np.log([
        learned_gap / default_gap
        for default_gap, learned_gap in paired_gaps
    ])
    ratio = float(np.exp(np.mean(log_ratios)))
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, len(log_ratios), size=(n_resamples, len(log_ratios)))
    bootstrap_ratios = np.exp(np.mean(log_ratios[indices], axis=1))
    low, high = np.percentile(bootstrap_ratios, [2.5, 97.5])
    return {
        'n_pairs': len(paired_gaps),
        'geometric_mean_ratio': ratio,
        'ci95': [float(low), float(high)],
    }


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
    parser.add_argument('--instance-offset', type=int, default=0,
                        help='Skip this many sorted instances before evaluation')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--time-limit', type=float, default=None,
                        help='Time limit per instance (seconds). None = unlimited.')
    parser.add_argument('--skip-rate', type=int, default=0,
                        help='Call learned node model every K steps (0=always)')
    parser.add_argument('--branch-skip-rate', type=int, default=0,
                        help='Call learned branch model every K steps (0=always)')
    parser.add_argument('--max-candidates', type=int, default=200,
                        help='Max open nodes to consider')
    parser.add_argument('--learned-component', default='joint',
                        choices=['node', 'branch', 'joint'],
                        help='Run a node-only, branch-only, or joint ablation')
    parser.add_argument('--run-order', default='alternate',
                        choices=['alternate', 'default-first', 'learned-first'],
                        help='Counterbalance paired solver execution order')
    parser.add_argument('--branch-confidence-threshold', type=float,
                        default=0.0,
                        help='Use SCIP branching below this policy confidence')
    parser.add_argument('--branch-margin-threshold', type=float, default=0.0,
                        help='Use SCIP branching below this top-1/top-2 margin')
    parser.add_argument('--baseline-branching', default='default',
                        choices=['default', 'mostinf', 'pscost', 'relpscost',
                                 'fullstrong', 'vanillafullstrong'],
                        help='Native SCIP branching rule used by the baseline')
    parser.add_argument('--candidate-node-selection', default='default',
                        choices=['default', 'bfs', 'breadthfirst', 'dfs',
                                 'estimate', 'hybridestim', 'restartdfs', 'uct'],
                        help='Native node selector enabled only for the candidate')
    parser.add_argument('--no-model-warmup', action='store_true',
                        help='Include one-time framework startup in first solve')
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
        if not args.no_model_warmup:
            warmup_models(model_dict, device)
            print('  model warmup complete')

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
    ])[args.instance_offset:args.instance_offset + args.max_instances]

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
    pair_index = 0

    for i, inst in enumerate(inst_paths):
        for s in range(args.n_seeds):
            seed = (1000 + i * 100 + s) % 2147483648
            order = pair_run_order(args.run_order, pair_index)
            pair_results = {}
            for position, solver_name in enumerate(order):
                if solver_name == 'default':
                    result = solve_one(
                        inst, model_dict=None, time_limit=args.time_limit,
                        device=device, seed=seed,
                        baseline_branching=args.baseline_branching)
                else:
                    solver_label = None
                    if model_dict is None:
                        solver_label = f'native_{args.candidate_node_selection}'
                    result = solve_one(
                        inst, model_dict=model_dict,
                        time_limit=args.time_limit, device=device, seed=seed,
                        skip_rate=args.skip_rate,
                        max_candidates=args.max_candidates,
                        learned_component=args.learned_component,
                        branch_confidence_threshold=(
                            args.branch_confidence_threshold),
                        branch_margin_threshold=args.branch_margin_threshold,
                        branch_skip_rate=args.branch_skip_rate,
                        node_selection=args.candidate_node_selection,
                        solver_label=solver_label)
                result['seed'] = seed
                result['pair_index'] = pair_index
                result['run_position'] = position + 1
                pair_results[solver_name] = result

            r_def = pair_results['default']
            r_learn = pair_results['learned']
            results_default.append(r_def)
            results_learned.append(r_learn)
            pair_index += 1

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
                  f'order={order[0][0].upper()}→{order[1][0].upper()} | '
                  f'default: {d["nodes"]:4d}n {d["total_time"]:5.1f}s | '
                  f'learned: {l["nodes"]:4d}n {l["total_time"]:5.1f}s '
                  f'(inf={inf_ms:.0f}ms) | '
                  f'Δnodes={node_delta:+.0f}% Δtime={time_delta:+.0f}%')

    # ── Summary ──
    print(f'\n{"="*65}')
    print(f'SUMMARY: {args.problem} ({len(inst_paths)} instances × {args.n_seeds} seeds)')
    print(f'{"="*65}')

    if model_dict is None:
        learned_name = f'Native SCIP ({args.candidate_node_selection})'
    else:
        learned_name = f'TD-JEPA ({args.learned_component})'
        if args.candidate_node_selection != 'default':
            learned_name += f' + {args.candidate_node_selection}'
    for name, results in [('Default SCIP', results_default),
                          (learned_name, results_learned)]:
        solved = sum(1 for r in results if r['solved'])
        times = [r['total_time'] for r in results]
        nodes = [r['nodes'] for r in results]
        lp = [r['lp_iterations'] for r in results]
        inf_times = [r.get('total_inference_time', 0) for r in results]
        gaps = [r['gap'] for r in results]
        shifted_gmean = np.exp(np.mean(np.log1p(times))) - 1.0

        print(f'\n  {name}:')
        print(f'    Solved: {solved}/{len(results)}')
        print(f'    Time:   {np.mean(times):.1f}s (±{np.std(times):.1f}) '
              f'[min={np.min(times):.1f}, max={np.max(times):.1f}]')
        print(f'    Time shifted-gmean: {shifted_gmean:.2f}s')
        print(f'    Final gap: {np.mean(gaps):.4f} (±{np.std(gaps):.4f})')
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

    outcomes = [
        paired_outcome(default, learned)
        for default, learned in zip(results_default, results_learned)
    ]
    print('\n  Paired outcome (status, then solved time or timeout gap):')
    print(f'    Learned wins: {outcomes.count("learned")}/{len(outcomes)}')
    print(f'    Default wins: {outcomes.count("default")}/{len(outcomes)}')
    print(f'    Ties:         {outcomes.count("tie")}/{len(outcomes)}')

    time_ratio = paired_time_ratio_ci(results_default, results_learned)
    if time_ratio is not None:
        ratio = time_ratio['geometric_mean_ratio']
        low, high = time_ratio['ci95']
        print('\n  Paired solve-time ratio (learned/default):')
        print(f'    Geometric mean: {ratio:.3f} '
              f'(95% bootstrap CI [{low:.3f}, {high:.3f}], '
              f'n={time_ratio["n_pairs"]})')

    gap_ratio = paired_gap_ratio_ci(results_default, results_learned)
    if gap_ratio is not None:
        ratio = gap_ratio['geometric_mean_ratio']
        low, high = gap_ratio['ci95']
        print('\n  Paired final-gap ratio (learned/default):')
        print(f'    Geometric mean: {ratio:.3f} '
              f'(95% bootstrap CI [{low:.3f}, {high:.3f}], '
              f'n={gap_ratio["n_pairs"]})')

    # Save
    if args.output:
        output_path = args.output
        if not os.path.isabs(output_path):
            output_path = os.path.join(project_root, output_path)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump({
                'learned_component': args.learned_component,
                'protocol': {
                    'run_order': args.run_order,
                    'time_limit': args.time_limit,
                    'n_seeds': args.n_seeds,
                    'max_instances': args.max_instances,
                    'n_instances': len(inst_paths),
                    'instance_offset': args.instance_offset,
                    'device': args.device,
                    'baseline_branching': args.baseline_branching,
                    'candidate_node_selection': (
                        args.candidate_node_selection),
                    'branch_confidence_threshold': (
                        args.branch_confidence_threshold),
                    'branch_margin_threshold': args.branch_margin_threshold,
                    'branch_skip_rate': args.branch_skip_rate,
                    'node_skip_rate': args.skip_rate,
                    'model_warmup': not args.no_model_warmup,
                },
                'paired_time_ratio': time_ratio,
                'paired_gap_ratio': gap_ratio,
                'default': results_default,
                'learned': results_learned,
            }, f, indent=2, default=str)
        print(f'\nResults saved to {args.output}')


if __name__ == '__main__':
    main()
