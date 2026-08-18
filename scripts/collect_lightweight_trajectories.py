#!/usr/bin/env python3
"""
Collect lightweight alternating Node-Branch trajectories.

Stores static MILP features once per instance, and only dynamic
state changes per transition. Much more memory-efficient.

Static data (per instance): constraint features, edge indices,
  edge features, variable features
Dynamic data (per transition): open node info, selected node/variable,
  LP features, candidate info, costs
"""

import os, sys, time, gzip, pickle, argparse
import numpy as np
import pyscipopt as scip

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.scip_plugins.state_extractor import SCIPStateExtractor
from src.scip_plugins.dynamic_features import (
    BRANCH_FEATURE_NAMES,
    DYNAMIC_FEATURE_SCHEMA_VERSION,
)

# Shared state between node and branch plugins
_SHARED = {}


class LightweightNodeSelector(scip.Nodesel):
    """Records S^N state, selects node via configurable policy."""

    def __init__(self, extractor, transitions_list, max_transitions=500,
                 node_policy='bestbound'):
        super().__init__()
        self.extractor = extractor
        self.transitions = transitions_list
        self.max_trans = max_transitions
        self.buffer = {}
        self.node_policy = node_policy

    def nodeselect(self):
        nodes = self.model.getOpenNodes()
        if isinstance(nodes, tuple):
            nodes = [n for g in nodes if g for n in g]
        if not nodes:
            return {}

        # Select via configured policy
        if self.node_policy == 'bestbound':
            best = min(nodes, key=lambda n: (
                n.getLowerbound() if hasattr(n, 'getLowerbound') else 1e20))
        elif self.node_policy == 'dfs':
            best = max(nodes, key=lambda n: (
                n.getDepth() if hasattr(n, 'getDepth') else 0))
        elif self.node_policy == 'breadthfirst':
            best = min(nodes, key=lambda n: (
                n.getDepth() if hasattr(n, 'getDepth') else 999))
        elif self.node_policy == 'random':
            import random
            best = random.choice(nodes)
        else:
            best = min(nodes, key=lambda n: (
                n.getLowerbound() if hasattr(n, 'getLowerbound') else 1e20))

        # Record S^N (lightweight)
        if len(self.transitions) < self.max_trans:
            sel_id = best.getNumber() if hasattr(best, 'getNumber') else -1
            _SHARED['S_N'] = {
                'sel_node_id': sel_id,
                'n_open': len(nodes),
                'lb': self.model.getDualbound(),
                'ub': self.model.getPrimalbound(),
                'n_nodes': self.model.getNNodes(),
                'n_lp_before': self.model.getNLPIterations(),
            }
        else:
            _SHARED['S_N'] = None

        return {"selnode": best}


class LightweightBranchRule(scip.Branchrule):
    """Records S^B and creates full transitions with configurable policy."""

    def __init__(self, extractor, transitions_list, max_transitions=500,
                 branch_policy='pscost'):
        super().__init__()
        self.extractor = extractor
        self.transitions = transitions_list
        self.max_trans = max_transitions
        self.buffer = {}
        self.kbuf = {}
        self.branch_policy = branch_policy

    def branchinit(self):
        self.buffer = {}
        self.kbuf = {}
        for p in ['vanillafullstrong/integralcands', 'vanillafullstrong/scoreall',
                   'vanillafullstrong/collectscores', 'vanillafullstrong/donotbranch',
                   'vanillafullstrong/idempotent']:
            self.model.setBoolParam(f'branching/{p}', True)

    def branchexeclp(self, allowaddcons):
        S_N = _SHARED.get('S_N')

        # Get candidates
        cands, sols, fracs, ncands, nprio, nfracimpl = \
            self.model.getLPBranchCands()
        cands = cands[:nprio]
        sols = sols[:nprio]
        fracs = fracs[:nprio]
        bestcand = int(np.argmax(fracs)) if fracs else -1

        if not cands or len(self.transitions) >= self.max_trans:
            return {"result": scip.SCIP_RESULT.DIDNOTRUN}

        try:
            state = self.extractor.extract_branch_state(
                self.model, cands, self.kbuf,
                candidate_solutions=sols,
                candidate_fractionalities=fracs)
        except Exception:
            return {"result": scip.SCIP_RESULT.DIDNOTRUN}

        # Select variable based on policy
        if self.branch_policy == 'pscost':
            selected_idx = bestcand if 0 <= bestcand < len(cands) else 0
        elif self.branch_policy == 'random':
            import random
            selected_idx = random.randint(0, len(cands) - 1)
        elif self.branch_policy == 'fullstrong':
            try:
                result = self.model.executeBranchRule('vanillafullstrong', allowaddcons)
                if result == scip.SCIP_RESULT.DIDNOTRUN:
                    fs_cands, fs_scores, fs_nprio, fs_best = \
                        self.model.getVanillafullstrongData()
                    selected_idx = fs_best
            except Exception:
                selected_idx = 0
        else:
            selected_idx = bestcand if 0 <= bestcand < len(cands) else 0

        # Record transition
        n_lp_now = self.model.getNLPIterations()
        lp_cost = max(1, n_lp_now - S_N['n_lp_before']) if S_N else 1

        transition = {
            # S^N info (from node selector)
            'sel_node_id': S_N['sel_node_id'] if S_N else -1,
            'n_open_before': S_N['n_open'] if S_N else 0,
            'lb': float(S_N['lb'] if S_N else self.model.getDualbound()),
            'ub': float(S_N['ub'] if S_N else self.model.getPrimalbound()),
            'n_nodes': int(S_N['n_nodes'] if S_N else self.model.getNNodes()),

            # S^B info
            'n_cands': len(cands),
            'candidate_indices': state['candidate_indices'].copy(),
            'lp_objective': float(state['lp_features'][0]),
            'node_depth': int(state['node_context'][0]),
            'node_bound': float(state['lp_features'][3]),
            'incumbent': float(state['lp_features'][2]),

            # Action: branch on best pseudocost candidate
            'selected_variable': int(selected_idx),

            # Cost
            'cost': float(lp_cost),
        }
        self.transitions.append(transition)

        # Execute branching
        self.model.branchVar(cands[selected_idx])

        _SHARED['S_N'] = None
        return {"result": scip.SCIP_RESULT.BRANCHED}


def collect_one(instance_path, time_limit, seed, max_trans=500,
                node_policy='bestbound', branch_policy='pscost'):
    """Collect lightweight transitions from one instance."""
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

    # Extract static features before solving
    cf, ef, vf, buf = extractor.extract_bipartite_state(model, {})
    static_data = {
        'cons_feats': cf['values'].copy(),
        'edge_idx': ef['indices'].copy(),
        'edge_feats': ef['values'].copy(),
        'var_feats': vf['values'].copy(),
    }

    # Register plugins
    ns = LightweightNodeSelector(extractor, transitions, max_trans, node_policy)
    br = LightweightBranchRule(extractor, transitions, max_trans, branch_policy)
    model.includeNodesel(ns, 'lw_ns', 'lw', 9999999, 0)
    model.includeBranchrule(br, 'lw_br', 'lw', 9999999, -1, 1.0)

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
    parser.add_argument('--max-instances', type=int, default=5)
    parser.add_argument('--max-transitions', type=int, default=500)
    parser.add_argument('--n-seeds', type=int, default=1)
    parser.add_argument('--node-policies', nargs='+',
                        default=['bestbound'],
                        help='Node policies: bestbound dfs random')
    parser.add_argument('--branch-policies', nargs='+',
                        default=['pscost'],
                        help='Branch policies: pscost random fullstrong')
    args = parser.parse_args()

    inst_dir = f'data/instances/{args.problem}/{args.split}'
    paths = sorted([os.path.join(inst_dir, f) for f in os.listdir(inst_dir)
                     if f.endswith('.lp')])[:args.max_instances]

    os.makedirs(args.out_dir, exist_ok=True)
    n_combos = len(args.node_policies) * len(args.branch_policies)
    n_total = len(paths) * n_combos * args.n_seeds
    print(f"Collecting {len(paths)} inst × {n_combos} policy pairs × {args.n_seeds} seeds = {n_total} trajectories")
    print(f"  Node: {args.node_policies}")
    print(f"  Branch: {args.branch_policies}")

    total_trans = 0
    for i, path in enumerate(paths):
        for npol in args.node_policies:
            for bpol in args.branch_policies:
                for s in range(args.n_seeds):
                    seed = hash(f"{path}_{npol}_{bpol}_{s}") % (2**32)
                    try:
                        traj = collect_one(path, args.time_limit, seed,
                                            args.max_transitions,
                                            node_policy=npol,
                                            branch_policy=bpol)
                        fname = f"traj_{traj['instance_id'].replace('.lp','')}_{npol}_{bpol}_{s}.pkl.gz"
                        fpath = os.path.join(args.out_dir, fname)
                        with gzip.open(fpath, 'wb') as f:
                            pickle.dump(traj, f)

                        n_trans = traj['n_transitions']
                        total_trans += n_trans
                        print(f"  [{npol}+{bpol}] {traj['instance_id']}: "
                              f"{n_trans} trans, {traj['total_nodes']} nodes, "
                              f"{traj['total_time']:.1f}s")
                    except Exception as e:
                        print(f"  [{npol}+{bpol}] {os.path.basename(path)}: ERROR {e}")

    print(f"\nTotal: {total_trans} transitions collected")


if __name__ == '__main__':
    main()
