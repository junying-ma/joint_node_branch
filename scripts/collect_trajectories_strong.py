#!/usr/bin/env python3
"""Collect IL trajectories using SCIP's native vanilla full-strong branching.

The native SCIP branching rule performs the strong-branching probes and chooses
the variable.  This collector observes the resulting child nodes from the next
node-selection callback, maps the chosen transformed variable back to the
candidate list, and writes the same transition format as
``collect_trajectories_il.py``.
"""

import argparse
import gzip
import os
import pickle
import sys
import time

import numpy as np
import pyscipopt as scip

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.scip_plugins.dynamic_features import (
    BRANCH_FEATURE_NAMES,
    DYNAMIC_FEATURE_SCHEMA_VERSION,
    global_features,
    node_features,
)
from src.scip_plugins.state_extractor import SCIPStateExtractor


def open_nodes(model):
    nodes = model.getOpenNodes()
    if isinstance(nodes, tuple):
        nodes = [node for group in nodes if group for node in group]
    return nodes


def var_names(variable):
    names = {variable.name}
    if variable.name.startswith('t_'):
        names.add(variable.name[2:])
    else:
        names.add('t_' + variable.name)
    return names


def branch_child_nodes(current, nodes):
    current_id = current.getNumber()
    return [
        node for node in nodes
        if node.getParent() is not None
        and node.getParent().getNumber() == current_id
    ]


class StrongBranchingNodeSelector(scip.Nodesel):
    """Configurable native node policy plus delayed strong-branch labels."""

    def __init__(self, extractor, transitions, max_transitions,
                 node_expert='estimate'):
        super().__init__()
        self.extractor = extractor
        self.transitions = transitions
        self.max_trans = max_transitions
        self.node_expert = node_expert
        self.khalil_buffer = {}
        self.previous_state = None
        self.calls = 0

    def _save_node_selection_state(self, nodes, chosen):
        expert_idx = next(
            index for index, node in enumerate(nodes)
            if node.getNumber() == chosen.getNumber()
        )
        self.previous_state = {
            'sel_node_id': chosen.getNumber(),
            'n_open': len(nodes),
            'lb': self.model.getDualbound(),
            'ub': self.model.getPrimalbound(),
            'n_nodes': self.model.getNNodes(),
            'n_lp_before': self.model.getNLPIterations(),
            'expert_node_idx': expert_idx,
            'node_features': node_features(self.model, nodes),
            'global_features': global_features(self.model, nodes),
        }

    def _record_previous_branch(self, current, nodes):
        if self.previous_state is None:
            return
        if self.previous_state['sel_node_id'] != current.getNumber():
            return

        children = branch_child_nodes(current, nodes)
        if not children:
            return

        branch_vars, branch_bounds, branch_dirs = \
            children[0].getParentBranchings()
        if not branch_vars:
            return

        cands, sols, fracs, ncands, nprio, nfracimpl = \
            self.model.getLPBranchCands()
        cands = cands[:nprio]
        sols = sols[:nprio]
        fracs = fracs[:nprio]
        if not cands:
            return

        state = self.extractor.extract_branch_state(
            self.model, cands, self.khalil_buffer,
            candidate_solutions=sols,
            candidate_fractionalities=fracs)
        chosen_var = branch_vars[0]
        chosen_names = var_names(chosen_var)
        expert_idx = next(
            index for index, candidate in enumerate(cands)
            if var_names(candidate) & chosen_names
        )

        parent_lp = float(self.model.getLPObjVal())
        child_lowerbounds = [float(node.getLowerbound()) for node in children]
        finite_child_bounds = [
            value for value in child_lowerbounds if np.isfinite(value) and abs(value) < 1e19
        ]
        strong_score = float(
            sum(max(0.0, value - parent_lp) for value in finite_child_bounds)
        )
        next_nodes = nodes
        n_lp_now = self.model.getNLPIterations()
        lp_cost = max(1, n_lp_now - self.previous_state['n_lp_before'])

        transition = {
            'sel_node_id': self.previous_state['sel_node_id'],
            'n_open_before': self.previous_state['n_open'],
            'lb': float(self.previous_state['lb']),
            'ub': float(self.previous_state['ub']),
            'n_nodes': int(self.previous_state['n_nodes']),
            'expert_node_idx': self.previous_state['expert_node_idx'],
            'n_open_total': self.previous_state['n_open'],
            'node_features': self.previous_state['node_features'].copy(),
            'global_features': self.previous_state['global_features'].copy(),
            'n_cands': len(cands),
            'candidate_indices': state['candidate_indices'].copy(),
            'candidate_features': state['candidate_features'].copy(),
            'lp_features': state['lp_features'].copy(),
            'node_context': state['node_context'].copy(),
            'lp_objective': float(state['lp_features'][0]),
            'node_depth': int(state['node_context'][0]),
            'node_bound': float(state['lp_features'][3]),
            'incumbent': float(state['lp_features'][2]),
            'expert_variable_idx': int(expert_idx),
            'expert_scores': None,
            'expert_branch_rule': 'native_vanillafullstrong',
            'native_branch_score': strong_score,
            'native_child_lowerbounds': child_lowerbounds,
            'selected_variable': int(expert_idx),
            'cost': float(lp_cost),
            'next_node_features': node_features(self.model, next_nodes),
            'next_global_features': global_features(self.model, next_nodes),
            'done': int(len(next_nodes) == 0),
        }
        self.transitions.append(transition)
        if len(self.transitions) >= self.max_trans:
            self.model.interruptSolve()

    def nodeselect(self):
        self.calls += 1
        nodes = open_nodes(self.model)
        if not nodes:
            return {}

        current = self.model.getCurrentNode()
        if current is not None:
            self._record_previous_branch(current, nodes)

        if self.node_expert == 'bestbound':
            chosen = min(nodes, key=lambda node: (
                node.getLowerbound(), node.getEstimate(), -node.getDepth()))
        else:
            chosen = min(nodes, key=lambda node: (
                node.getEstimate(), node.getLowerbound(), -node.getDepth()))
        if len(self.transitions) < self.max_trans:
            self._save_node_selection_state(nodes, chosen)
        return {'selnode': chosen}


def collect_one(instance_path, time_limit, seed, max_transitions,
                disable_separation=False, node_expert='estimate'):
    extractor = SCIPStateExtractor()
    transitions = []

    model = scip.Model()
    model.setIntParam('display/verblevel', 0)
    model.setRealParam('limits/time', time_limit)
    model.setBoolParam('randomization/permutevars', True)
    model.setIntParam('randomization/permutationseed', seed % 2147483648)
    if disable_separation:
        model.setIntParam('separating/maxrounds', 0)
        model.setIntParam('separating/maxroundsroot', 0)
    model.setIntParam('branching/relpscost/priority', -10000)
    model.setIntParam('branching/pscost/priority', -10001)
    model.setIntParam('branching/inference/priority', -10002)
    model.setIntParam('branching/vanillafullstrong/priority', 20000)
    model.setBoolParam('branching/vanillafullstrong/integralcands', True)
    model.setBoolParam('branching/vanillafullstrong/scoreall', True)
    model.setBoolParam('branching/vanillafullstrong/collectscores', True)
    model.setBoolParam('branching/vanillafullstrong/donotbranch', False)
    model.readProblem(instance_path)

    cf, ef, vf, _ = extractor.extract_bipartite_state(model, {})
    static_data = {
        'cons_feats': cf['values'].copy(),
        'edge_idx': ef['indices'].copy(),
        'edge_feats': ef['values'].copy(),
        'var_feats': vf['values'].copy(),
    }

    selector = StrongBranchingNodeSelector(
        extractor, transitions, max_transitions, node_expert=node_expert)
    model.includeNodesel(selector, 'strong_ns', 'strong', 9999999, 0)

    t0 = time.time()
    model.optimize()
    result = {
        'instance_id': os.path.basename(instance_path),
        'solved': model.getStatus() == 'optimal',
        'total_nodes': model.getNNodes(),
        'total_time': time.time() - t0,
        'n_transitions': len(transitions),
        'static': static_data,
        'transitions': transitions,
        'expert_branch_rule': 'native_vanillafullstrong',
        'expert_node_rule': node_expert,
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
    parser.add_argument('--max-transitions', type=int, default=50)
    parser.add_argument('--n-seeds', type=int, default=1)
    parser.add_argument('--disable-separation', action='store_true',
                        help='Disable SCIP cuts for an explicit ablation')
    parser.add_argument('--node-expert', default='estimate',
                        choices=['estimate', 'bestbound'],
                        help='Native node direction used for imitation labels')
    args = parser.parse_args()

    inst_dir = f'data/instances/{args.problem}/{args.split}'
    paths = sorted(
        os.path.join(inst_dir, name)
        for name in os.listdir(inst_dir)
        if name.endswith('.lp')
    )[:args.max_instances]
    os.makedirs(args.out_dir, exist_ok=True)

    print(
        f'Collecting native full-strong trajectories from '
        f'{len(paths)} {args.problem} instances × {args.n_seeds} seeds'
    )
    print('Expert branch labels: native_vanillafullstrong')

    total = 0
    for index, path in enumerate(paths):
        for seed_index in range(args.n_seeds):
            seed = index * args.n_seeds + seed_index + 1
            trajectory = collect_one(
                path, args.time_limit, seed, args.max_transitions,
                disable_separation=args.disable_separation,
                node_expert=args.node_expert)
            filename = (
                f"traj_strong_{trajectory['instance_id'].replace('.lp', '')}_"
                f'{seed_index}.pkl.gz'
            )
            with gzip.open(os.path.join(args.out_dir, filename), 'wb') as stream:
                pickle.dump(trajectory, stream)
            total += trajectory['n_transitions']
            print(
                f"  [{index + 1}/{len(paths)} s={seed_index}] "
                f"{trajectory['instance_id']}: "
                f"{trajectory['n_transitions']} transitions, "
                f"{trajectory['total_nodes']} nodes, "
                f"{trajectory['total_time']:.1f}s"
            )
    print(f'\nTotal: {total} native full-strong transitions')


if __name__ == '__main__':
    main()
