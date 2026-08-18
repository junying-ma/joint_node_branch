#!/usr/bin/env python3
"""
Collect alternating trajectories WITH expert action labels for IL warm-start.

Records:
  - Standard alternating transitions (S^N → n → S^B → v → S^N')
  - Expert node choice: which node best-bound would select
  - Expert branch choice: which variable max-fractionality would select

These expert labels enable Stage 3 IL warm-start:
  π_N ← imitate best-bound
  π_B ← imitate max-fractionality branching

Usage:
    python scripts/collect_trajectories_il.py \
        --problem setcover --split train \
        --out-dir data/trajectories_il/setcover \
        --time-limit 120 --max-instances 15 --max-transitions 300
"""

import os, sys, time, gzip, pickle, argparse
import numpy as np
import pyscipopt as scip

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.scip_plugins.state_extractor import SCIPStateExtractor
from src.scip_plugins.dynamic_features import (
    BRANCH_FEATURE_NAMES,
    DYNAMIC_FEATURE_SCHEMA_VERSION,
    global_features as normalized_global_features,
    node_features as normalized_node_features,
)

_SHARED = {}


def _open_nodes(model):
    nodes = model.getOpenNodes()
    if isinstance(nodes, tuple):
        nodes = [node for group in nodes if group for node in group]
    return nodes


def _node_features(model, nodes):
    return normalized_node_features(model, nodes)


def _global_features(model, nodes):
    return normalized_global_features(model, nodes)


class ILNodeSelector(scip.Nodesel):
    """Records S^N state + best-bound expert choice."""

    def __init__(self, extractor, transitions_list, max_transitions=500):
        super().__init__()
        self.extractor = extractor
        self.transitions = transitions_list
        self.max_trans = max_transitions
        self.buffer = {}

    def nodeselect(self):
        nodes = _open_nodes(self.model)
        if not nodes:
            return {}

        # ── Expert: best-bound (lowest lower bound) ──
        best_node = min(nodes, key=lambda n: (
            n.getLowerbound() if hasattr(n, 'getLowerbound') else 1e20))
        best_id = best_node.getNumber() if hasattr(best_node, 'getNumber') else -1

        # Find index of best node in open list
        expert_idx = 0
        for k, n in enumerate(nodes):
            nid = n.getNumber() if hasattr(n, 'getNumber') else -1
            if nid == best_id:
                expert_idx = k
                break

        # ── Select node: we use best-bound as the actual policy ──
        chosen = best_node
        chosen_id = best_id

        # ── Record S^N ──
        if len(self.transitions) < self.max_trans:
            _SHARED['S_N'] = {
                'sel_node_id': chosen_id,
                'n_open': len(nodes),
                'lb': self.model.getDualbound(),
                'ub': self.model.getPrimalbound(),
                'n_nodes': self.model.getNNodes(),
                'n_lp_before': self.model.getNLPIterations(),
                # Expert label for IL
                'expert_node_idx': expert_idx,
                # Real ordered open-node features used by the node policy.
                'node_features': _node_features(self.model, nodes),
                'global_features': _global_features(self.model, nodes),
            }
        else:
            _SHARED['S_N'] = None

        return {"selnode": chosen}


class ILBranchRule(scip.Branchrule):
    """Records S^B state + strong branching expert choice."""

    def __init__(self, extractor, transitions_list, max_transitions=500):
        super().__init__()
        self.extractor = extractor
        self.transitions = transitions_list
        self.max_trans = max_transitions
        self.buffer = {}
        self.kbuf = {}

    def branchinit(self):
        self.buffer = {}
        self.kbuf = {}

    def branchexeclp(self, allowaddcons):
        S_N = _SHARED.get('S_N')
        if len(self.transitions) >= self.max_trans:
            return {"result": scip.SCIP_RESULT.DIDNOTRUN}

        # PySCIPOpt 4.3 exposes LP candidates but not SCIP's internal
        # Vanillafullstrong scores.  Use the standard max-fractionality
        # branching rule as the executable expert for this data version.
        cands, sols, fracs, ncands, nprio, nfracimpl = \
            self.model.getLPBranchCands()
        cands = cands[:nprio]
        sols = sols[:nprio]
        fracs = fracs[:nprio]
        frac_scores = np.asarray(fracs, dtype=np.float32)
        if not cands:
            return {"result": scip.SCIP_RESULT.DIDNOTRUN}
        expert_var_idx = int(np.argmax(frac_scores))

        # ── Get branch state ──
        try:
            state = self.extractor.extract_branch_state(
                self.model, cands, self.kbuf,
                candidate_solutions=sols,
                candidate_fractionalities=fracs)
        except Exception:
            return {"result": scip.SCIP_RESULT.DIDNOTRUN}

        # Actual policy follows the same executable baseline as the label.
        selected_idx = expert_var_idx

        # ── Record transition ──
        n_lp_now = self.model.getNLPIterations()
        lp_cost = max(1, n_lp_now - S_N['n_lp_before']) if S_N else 1

        transition = {
            # S^N info
            'sel_node_id': S_N['sel_node_id'] if S_N else -1,
            'n_open_before': S_N['n_open'] if S_N else 0,
            'lb': float(S_N['lb'] if S_N else self.model.getDualbound()),
            'ub': float(S_N['ub'] if S_N else self.model.getPrimalbound()),
            'n_nodes': int(S_N['n_nodes'] if S_N else self.model.getNNodes()),
            # Expert node label (for IL)
            'expert_node_idx': S_N['expert_node_idx'] if S_N else 0,
            'n_open_total': S_N['n_open'] if S_N else 0,
            'node_features': S_N['node_features'].copy() if S_N else _node_features(self.model, _open_nodes(self.model)),
            'global_features': S_N['global_features'].copy() if S_N else _global_features(self.model, _open_nodes(self.model)),

            # S^B info
            'n_cands': len(cands),
            'candidate_indices': state['candidate_indices'].copy(),
            'candidate_features': state['candidate_features'].copy(),
            'lp_features': state['lp_features'].copy(),
            'node_context': state['node_context'].copy(),
            'lp_objective': float(state['lp_features'][0]),
            'node_depth': int(state['node_context'][0]),
            'node_bound': float(state['lp_features'][3]),
            'incumbent': float(state['lp_features'][2]),

            # Expert branch label (for IL) - max fractionality choice
            'expert_variable_idx': int(expert_var_idx),
            'expert_scores': frac_scores.copy(),
            'expert_branch_rule': 'max_fractionality',

            # Actual action
            'selected_variable': int(selected_idx),
            'cost': float(lp_cost),
        }

        # ── Actually branch on the selected variable ──
        self.model.branchVar(cands[selected_idx])

        next_nodes = _open_nodes(self.model)
        transition['next_node_features'] = _node_features(self.model, next_nodes)
        transition['next_global_features'] = _global_features(self.model, next_nodes)
        transition['done'] = int(len(next_nodes) == 0)
        self.transitions.append(transition)

        _SHARED['S_N'] = None
        return {"result": scip.SCIP_RESULT.BRANCHED}


def collect_one(instance_path, time_limit, seed, max_trans=300):
    """Collect one IL-labeled trajectory."""
    extractor = SCIPStateExtractor()
    transitions = []
    _SHARED.clear()

    model = scip.Model()
    model.setIntParam('display/verblevel', 0)
    model.readProblem(instance_path)
    model.setRealParam('limits/time', time_limit)
    seed = seed % 2147483648
    model.setBoolParam('randomization/permutevars', True)
    model.setIntParam('randomization/permutationseed', seed)
    model.setIntParam('separating/maxrounds', 0)
    model.setIntParam('separating/maxroundsroot', 0)

    # Static features
    cf, ef, vf, buf = extractor.extract_bipartite_state(model, {})
    static_data = {
        'cons_feats': cf['values'].copy(),
        'edge_idx': ef['indices'].copy(),
        'edge_feats': ef['values'].copy(),
        'var_feats': vf['values'].copy(),
    }

    # Plugins
    ns = ILNodeSelector(extractor, transitions, max_trans)
    br = ILBranchRule(extractor, transitions, max_trans)
    model.includeNodesel(ns, 'il_ns', 'il', 9999999, 0)
    model.includeBranchrule(br, 'il_br', 'il', 9999999, -1, 1.0)

    t0 = time.time()
    model.optimize()
    dt = time.time() - t0

    result = {
        'instance_id': os.path.basename(instance_path),
        'solved': model.getStatus() == 'optimal',
        'total_nodes': model.getNNodes(),
        'total_time': dt,
        'n_transitions': len(transitions),
        'static': static_data,
        'transitions': transitions,
        'feature_schema_version': DYNAMIC_FEATURE_SCHEMA_VERSION,
        'branch_feature_names': BRANCH_FEATURE_NAMES,
    }
    try:
        result['optimal_value'] = model.getObjVal()
    except Exception:
        result['optimal_value'] = None

    model.freeProb()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--problem', required=True,
                        choices=['setcover', 'facilities', 'indset'])
    parser.add_argument('--split', default='train')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--time-limit', type=float, default=120)
    parser.add_argument('--max-instances', type=int, default=15)
    parser.add_argument('--max-transitions', type=int, default=300)
    parser.add_argument('--n-seeds', type=int, default=2)
    args = parser.parse_args()

    inst_dir = f'data/instances/{args.problem}/{args.split}'
    paths = sorted([os.path.join(inst_dir, f) for f in os.listdir(inst_dir)
                     if f.endswith('.lp')])[:args.max_instances]
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Collecting IL-labeled trajectories from {len(paths)} {args.problem} instances × {args.n_seeds} seeds")
    print(f"Expert labels: node=bestbound, branch=max_fractionality")
    print(f"Actual policy: bestbound + max_fractionality")

    total_trans = 0
    for i, path in enumerate(paths):
        for s in range(args.n_seeds):
            seed = i * args.n_seeds + s + 1
            try:
                traj = collect_one(path, args.time_limit, seed, args.max_transitions)
                fname = f"traj_il_{traj['instance_id'].replace('.lp','')}_{s}.pkl.gz"
                fpath = os.path.join(args.out_dir, fname)
                with gzip.open(fpath, 'wb') as f:
                    pickle.dump(traj, f)

                n_trans = traj['n_transitions']
                total_trans += n_trans
                # Count expert labels
                n_expert_node = sum(1 for t in traj['transitions']
                                    if 'expert_node_idx' in t)
                n_expert_branch = sum(1 for t in traj['transitions']
                                    if 'expert_variable_idx' in t and t.get('expert_scores') is not None)
                print(f"  [{i+1}/{len(paths)} s={s}] {traj['instance_id']}: "
                      f"{n_trans} transitions, {traj['total_nodes']} nodes, "
                      f"expert_node={n_expert_node}, expert_branch={n_expert_branch}, "
                      f"{traj['total_time']:.1f}s")
            except Exception as e:
                print(f"  [{i+1}/{len(paths)} s={s}] {os.path.basename(path)}: ERROR {e}")
                import traceback
                traceback.print_exc()

    print(f"\nTotal: {total_trans} transitions with IL expert labels")


if __name__ == '__main__':
    main()
