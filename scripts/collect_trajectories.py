#!/usr/bin/env python3
"""
Collect alternating Node-Branch trajectories from SCIP.

Runs SCIP with different (node_policy, branch_policy) combinations,
intercepting node selection and branching decisions to record
alternating (S^N, n, S^B) and (S^B, v, S^N') transitions.

Usage:
    python scripts/collect_trajectories.py \\
        --problem setcover --split train \\
        --node-policies bestbound dfs \\
        --branch-policies pscost random \\
        --out-dir data/trajectories/setcover \\
        --time-limit 120 --n-jobs 4
"""

import os
import sys
import time
import pickle
import gzip
import argparse
import multiprocessing as mp
from typing import List, Optional, Dict

import numpy as np
import pyscipopt as scip

# Add project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.scip_plugins.state_extractor import SCIPStateExtractor
from src.data.dataset import (
    NodeState, BranchState,
    NodeTransition, BranchTransition,
    AlternatingTrajectory,
)

# Global state sharing between node selector and branching rule plugins.
# Keyed by model memory address since self.model doesn't accept custom attrs.
_traj_shared_state: Dict[int, dict] = {}


def _get_model_key(model) -> int:
    """Get a unique key for a SCIP model instance."""
    try:
        return hash(model)  # or id(model)
    except Exception:
        return 0


class TrajectoryRecordingNodesel(scip.Nodesel):
    """
    Node selector that records S^N before selecting a node.
    Stores state data on model for the branching rule to pick up.
    """

    def __init__(self, underlying_policy: str, extractor, trajectory,
                 record_prob: float = 1.0):
        super().__init__()
        self.policy = underlying_policy
        self.extractor = extractor
        self.trajectory = trajectory
        self.record_prob = record_prob
        self.buffer = {}
        self.rng = np.random.RandomState()

    def nodeinit(self):
        self.buffer = {}
        # Use model data dict to share state between node and branch plugins
        _traj_shared_state[_get_model_key(self.model)] = {}

    def nodeselect(self):
        open_nodes_raw = self.model.getOpenNodes()
        if isinstance(open_nodes_raw, tuple):
            open_nodes = []
            for g in open_nodes_raw:
                if g:
                    open_nodes.extend(g)
        else:
            open_nodes = open_nodes_raw

        if not open_nodes:
            return {}

        # ── Select node using underlying policy ──
        if self.policy == 'bestbound':
            best = min(open_nodes, key=lambda n: (
                n.getLowerbound() if hasattr(n, 'getLowerbound') else 1e20))
        elif self.policy == 'dfs':
            best = max(open_nodes, key=lambda n: (
                n.getDepth() if hasattr(n, 'getDepth') else 0))
        elif self.policy == 'random':
            best = open_nodes[self.rng.randint(0, len(open_nodes))]
        else:
            best = min(open_nodes, key=lambda n: (
                n.getLowerbound() if hasattr(n, 'getLowerbound') else 1e20))

        # ── Record S^N for the branching rule to use ──
        if self.rng.rand() < self.record_prob:
            try:
                cf, ef, vf, _ = self.extractor.extract_bipartite_state(
                    self.model, self.buffer)
                open_feats = self.extractor.get_open_node_info(self.model)

                # Find index of selected node in open list
                sel_id = best.getNumber() if hasattr(best, 'getNumber') else -1
                sel_idx = -1
                for k, row in enumerate(open_feats):
                    if int(row[0]) == sel_id:
                        sel_idx = k
                        break

                _traj_shared_state[_get_model_key(self.model)]['S_N'] = {
                    'cf': cf['values'].copy(),
                    'ef_idx': ef['indices'].copy(),
                    'ef_val': ef['values'].copy(),
                    'vf': vf['values'].copy(),
                    'open_feats': open_feats,
                    'selected_node_idx': sel_idx,
                    'selected_node_id': sel_id,
                    'lb': self.model.getDualbound(),
                    'ub': self.model.getPrimalbound(),
                    'n_nodes': self.model.getNNodes(),
                    'n_open': len(open_feats),
                    'lp_iters_before': self.model.getNLPIterations(),
                }
            except Exception:
                _traj_shared_state[_get_model_key(self.model)]['S_N'] = None
        else:
            _traj_shared_state[_get_model_key(self.model)]['S_N'] = None

        return {"selnode": best}

    def nodecomp(self, n1, n2):
        try:
            lb1 = n1.getLowerbound() if hasattr(n1, 'getLowerbound') else 1e20
            lb2 = n2.getLowerbound() if hasattr(n2, 'getLowerbound') else 1e20
            return -1 if lb1 < lb2 else (1 if lb1 > lb2 else 0)
        except Exception:
            return 0


class TrajectoryRecordingBranchrule(scip.Branchrule):
    """
    Branching rule that records full alternating transitions.
    Reads S^N from shared state dict, records S^B, creates both
    NodeTransition and BranchTransition.
    """

    def __init__(self, underlying_policy: str, extractor, trajectory,
                 record_prob: float = 1.0):
        super().__init__()
        self.policy = underlying_policy
        self.extractor = extractor
        self.trajectory = trajectory
        self.record_prob = record_prob
        self.buffer = {}
        self.khalil_buffer = {}
        self.rng = np.random.RandomState()

    def branchinit(self):
        self.buffer = {}
        self.khalil_buffer = {}
        self.model.setBoolParam('branching/vanillafullstrong/integralcands', True)
        self.model.setBoolParam('branching/vanillafullstrong/scoreall', True)
        self.model.setBoolParam('branching/vanillafullstrong/collectscores', True)
        self.model.setBoolParam('branching/vanillafullstrong/donotbranch', True)
        self.model.setBoolParam('branching/vanillafullstrong/idempotent', True)
        _traj_shared_state[_get_model_key(self.model)] = {}

    def branchexeclp(self, allowaddcons):
        S_N_data = _traj_shared_state[_get_model_key(self.model)].get('S_N')

        # ── Get branching candidates ──
        cands, sols, fracs, ncands, npriocands, nfracimpl = \
            self.model.getLPBranchCands()
        cands = cands[:npriocands]
        sols = sols[:npriocands]
        fracs = fracs[:npriocands]
        bestcand = int(np.argmax(fracs)) if fracs else -1

        if not cands:
            return {"result": scip.SCIP_RESULT.DIDNOTRUN}

        # ── Record S^B ──
        S_B_data = None
        if S_N_data is not None:
            try:
                state = self.extractor.extract_branch_state(
                    self.model, cands, self.khalil_buffer,
                    candidate_solutions=sols,
                    candidate_fractionalities=fracs)
                lp_iters_now = self.model.getNLPIterations()

                S_B_data = {
                    'candidate_indices': state['candidate_indices'].copy(),
                    'candidate_features': state['candidate_features'].copy(),
                    'lp_objective': float(state['lp_features'][0]),
                    'lp_iterations': lp_iters_now,
                    'incumbent': float(state['lp_features'][2]),
                    'node_bound': float(state['lp_features'][3]),
                    'node_depth': int(state['node_context'][0]),
                    'n_vars': state['n_vars'],
                }
            except Exception:
                pass

        # ── Execute branching ──
        selected_var_idx = -1
        if self.policy == 'fullstrong':
            try:
                result = self.model.executeBranchRule(
                    'vanillafullstrong', allowaddcons)
                fs_cands, fs_scores, fs_nprio, fs_best = \
                    self.model.getVanillafullstrongData()
                self.model.branchVar(fs_cands[fs_best])
                selected_var_idx = fs_best
                result = scip.SCIP_RESULT.BRANCHED
            except Exception:
                result = scip.SCIP_RESULT.DIDNOTRUN
        elif self.policy == 'random':
            selected_var_idx = self.rng.randint(0, len(cands))
            self.model.branchVar(cands[selected_var_idx])
            result = scip.SCIP_RESULT.BRANCHED
        else:
            # pscost: let SCIP handle, but record which was best
            result = scip.SCIP_RESULT.DIDNOTRUN
            selected_var_idx = bestcand if bestcand < len(cands) else 0

        # ── Create NodeTransition (S^N → n → S^B) ──
        if S_N_data is not None and S_B_data is not None:
            try:
                node_state = NodeState(
                    constraint_features=S_N_data['cf'],
                    edge_indices=S_N_data['ef_idx'],
                    edge_features=S_N_data['ef_val'],
                    variable_features=S_N_data['vf'],
                    open_nodes=S_N_data['open_feats'],
                    global_lower_bound=float(S_N_data['lb']),
                    global_upper_bound=float(S_N_data['ub']),
                    n_nodes_total=int(S_N_data['n_nodes']),
                    n_nodes_open=int(S_N_data['n_open']),
                    tree_depth_max=0,
                    instance_id=self.trajectory.instance_id,
                )

                branch_state = BranchState(
                    constraint_features=S_N_data['cf'],
                    edge_indices=S_N_data['ef_idx'],
                    edge_features=S_N_data['ef_val'],
                    variable_features=S_N_data['vf'],
                    node_id=int(S_N_data['selected_node_id']),
                    node_depth=int(S_B_data['node_depth']),
                    node_lower_bound=float(S_B_data['node_bound']),
                    lp_objective=float(S_B_data['lp_objective']),
                    lp_solution=np.zeros(S_N_data['vf'].shape[0]),
                    lp_iterations=int(S_B_data['lp_iterations']),
                    lp_time=0.0,
                    candidate_indices=S_B_data['candidate_indices'],
                    candidate_features=S_B_data['candidate_features'],
                    reduced_costs=np.zeros(S_N_data['vf'].shape[0]),
                    basis_status=np.zeros(S_N_data['vf'].shape[0]),
                    incumbent_value=float(S_B_data['incumbent']),
                    instance_id=self.trajectory.instance_id,
                )

                lp_cost = max(1, S_B_data['lp_iterations'] - S_N_data['lp_iters_before'])
                nt = NodeTransition(
                    node_state=node_state,
                    selected_node_idx=int(S_N_data['selected_node_idx']),
                    selected_node_id=int(S_N_data['selected_node_id']),
                    branch_state=branch_state,
                    cost=float(lp_cost),
                )
                self.trajectory.node_transitions.append(nt)
            except Exception:
                pass

        # ── Create BranchTransition (S^B → v → S^N') ──
        if S_B_data is not None and selected_var_idx >= 0:
            try:
                # Record next S^N after children are planned (open nodes update)
                next_open = self.extractor.get_open_node_info(self.model)

                next_node_state = NodeState(
                    constraint_features=S_N_data['cf'] if S_N_data else S_B_data.get('cf_arr', np.zeros((1,1))),
                    edge_indices=S_N_data['ef_idx'] if S_N_data else np.zeros((2,0), dtype=np.int64),
                    edge_features=S_N_data['ef_val'] if S_N_data else np.zeros((0,1)),
                    variable_features=S_N_data['vf'] if S_N_data else np.zeros((1,1)),
                    open_nodes=next_open,
                    global_lower_bound=float(self.model.getDualbound()),
                    global_upper_bound=float(self.model.getPrimalbound()),
                    n_nodes_total=self.model.getNNodes(),
                    n_nodes_open=len(next_open),
                    tree_depth_max=0,
                    instance_id=self.trajectory.instance_id,
                )

                # Reconstruct branch state for the transition
                cf_v = (S_N_data['cf'] if S_N_data
                        else np.zeros((1, 1)))
                ef_i = (S_N_data['ef_idx'] if S_N_data
                         else np.zeros((2, 0), dtype=np.int64))
                ef_v = (S_N_data['ef_val'] if S_N_data
                         else np.zeros((0, 1)))
                vf_v = (S_N_data['vf'] if S_N_data
                         else np.zeros((1, 1)))

                br_state = BranchState(
                    constraint_features=cf_v,
                    edge_indices=ef_i,
                    edge_features=ef_v,
                    variable_features=vf_v,
                    node_id=int(S_N_data['selected_node_id']) if S_N_data else -1,
                    node_depth=int(S_B_data['node_depth']),
                    node_lower_bound=float(S_B_data['node_bound']),
                    lp_objective=float(S_B_data['lp_objective']),
                    lp_solution=np.zeros(vf_v.shape[0]),
                    lp_iterations=int(S_B_data['lp_iterations']),
                    lp_time=0.0,
                    candidate_indices=S_B_data['candidate_indices'],
                    candidate_features=S_B_data['candidate_features'],
                    reduced_costs=np.zeros(vf_v.shape[0]),
                    basis_status=np.zeros(vf_v.shape[0]),
                    incumbent_value=float(S_B_data['incumbent']),
                    instance_id=self.trajectory.instance_id,
                )

                bt = BranchTransition(
                    branch_state=br_state,
                    selected_variable=selected_var_idx,
                    next_node_state=next_node_state,
                    cost=1.0,
                )
                self.trajectory.branch_transitions.append(bt)
            except Exception:
                pass

        # Clear shared state for next iteration
        _traj_shared_state[_get_model_key(self.model)]['S_N'] = None

        return {"result": result}


def collect_one_trajectory(
    instance_path: str,
    node_policy: str,
    branch_policy: str,
    time_limit: float,
    seed: int,
    record_prob: float = 0.2,
) -> Optional[AlternatingTrajectory]:
    """Collect alternating trajectory for a single (instance, policy_pair)."""
    instance_id = os.path.basename(instance_path).replace('.lp', '')

    traj = AlternatingTrajectory(
        instance_id=f"{instance_id}_{node_policy}_{branch_policy}",
        instance_path=instance_path,
    )

    extractor = SCIPStateExtractor()

    model = scip.Model()
    model.setIntParam('display/verblevel', 0)
    model.readProblem(instance_path)

    # Reproducibility
    seed = seed % 2147483648
    model.setBoolParam('randomization/permutevars', True)
    model.setIntParam('randomization/permutationseed', seed)
    model.setIntParam('randomization/randomseedshift', seed)

    model.setIntParam('timing/clocktype', 2)
    model.setRealParam('limits/time', time_limit)

    # No cuts at non-root nodes
    model.setIntParam('separating/maxrounds', 0)
    model.setIntParam('separating/maxroundsroot', 0)

    # Register recording plugins
    node_plugin = TrajectoryRecordingNodesel(
        node_policy, extractor, traj, record_prob)
    branch_plugin = TrajectoryRecordingBranchrule(
        branch_policy, extractor, traj, record_prob)

    model.includeNodesel(
        node_plugin,
        name="traj_nodesel",
        desc="Trajectory-collecting node selector",
        stdpriority=9999999,
        memsavepriority=0,
    )
    model.includeBranchrule(
        branch_plugin,
        name="traj_branchrule",
        desc="Trajectory-collecting branching rule",
        priority=9999999,
        maxdepth=-1,
        maxbounddist=1.0,
    )

    # Solve
    t_start = time.time()
    try:
        model.optimize()
    except Exception:
        model.freeProb()
        return None

    t_end = time.time()

    traj.total_time = t_end - t_start
    traj.total_nodes = model.getNNodes()
    status = model.getStatus()
    traj.solved = (status == 'optimal')
    try:
        traj.optimal_value = model.getObjVal()
    except Exception:
        traj.optimal_value = None

    model.freeProb()
    return traj


def worker_fn(args):
    """Worker for parallel trajectory collection."""
    instance_path, node_policy, branch_policy, time_limit, seed, record_prob, out_dir = args

    try:
        traj = collect_one_trajectory(
            instance_path, node_policy, branch_policy,
            time_limit, seed, record_prob)

        if traj is not None:
            fname = (f"traj_{traj.instance_id}_{seed}.pkl.gz")
            fpath = os.path.join(out_dir, fname)
            with gzip.open(fpath, 'wb') as f:
                pickle.dump(traj, f)

            n_nt = len(traj.node_transitions)
            n_bt = len(traj.branch_transitions)
            n_nodes = traj.total_nodes
            success = (n_nt > 0 or n_bt > 0)
            return (success, traj.instance_id, n_nt, n_bt, n_nodes)
        else:
            return (False, os.path.basename(instance_path), 0, 0, 0)
    except Exception as e:
        return (False, os.path.basename(instance_path), 0, 0, 0)


def main():
    parser = argparse.ArgumentParser(
        description='Collect alternating Node-Branch trajectories')
    parser.add_argument('--problem', type=str, required=True,
                        choices=['setcover', 'facilities', 'indset'])
    parser.add_argument('--split', type=str, default='train',
                        choices=['train', 'valid', 'test'])
    parser.add_argument('--node-policies', type=str, nargs='+',
                        default=['bestbound', 'dfs'],
                        help='Node selection policies')
    parser.add_argument('--branch-policies', type=str, nargs='+',
                        default=['pscost', 'fullstrong'],
                        help='Branching policies')
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--time-limit', type=float, default=120.0)
    parser.add_argument('--n-seeds', type=int, default=2)
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--max-instances', type=int, default=None)
    parser.add_argument('--record-prob', type=float, default=0.2)
    args = parser.parse_args()

    # Find instance files
    inst_dir = f'data/instances/{args.problem}/{args.split}'
    instance_paths = sorted([
        os.path.join(inst_dir, f) for f in os.listdir(inst_dir)
        if f.endswith('.lp')
    ])

    if args.max_instances:
        instance_paths = instance_paths[:args.max_instances]

    print(f"Found {len(instance_paths)} {args.problem} {args.split} instances")
    print(f"Node policies: {args.node_policies}")
    print(f"Branch policies: {args.branch_policies}")
    print(f"Time limit: {args.time_limit}s")
    print(f"Recording probability: {args.record_prob}")

    os.makedirs(args.out_dir, exist_ok=True)

    # Build task list
    tasks = []
    for inst in instance_paths:
        for npol in args.node_policies:
            for bpol in args.branch_policies:
                for s in range(args.n_seeds):
                    seed = hash(f"{inst}_{npol}_{bpol}_{s}") % (2**32)
                    tasks.append((inst, npol, bpol, args.time_limit,
                                   seed, args.record_prob, args.out_dir))

    print(f"Total tasks: {len(tasks)}")

    # Execute tasks
    results = []
    t_start = time.time()

    if args.n_jobs <= 1:
        for i, task in enumerate(tasks):
            ok, name, n_nt, n_bt, n_nodes = worker_fn(task)
            status = '✓' if ok else '✗'
            results.append(ok)
            if i % 10 == 0 or not ok:
                print(f"  [{i+1}/{len(tasks)}] {status} {name}: "
                      f"node_trans={n_nt}, branch_trans={n_bt}, "
                      f"tree_nodes={n_nodes}")
    else:
        with mp.Pool(args.n_jobs) as pool:
            for i, (ok, name, n_nt, n_bt, n_nodes) in enumerate(
                    pool.imap_unordered(worker_fn, tasks)):
                status = '✓' if ok else '✗'
                results.append(ok)
                if i % 10 == 0 or not ok:
                    print(f"  [{i+1}/{len(tasks)}] {status} {name}: "
                          f"node_trans={n_nt}, branch_trans={n_bt}, "
                          f"tree_nodes={n_nodes}")

    t_end = time.time()

    # Summary
    n_success = sum(results)
    traj_files = sorted([
        f for f in os.listdir(args.out_dir) if f.endswith('.pkl.gz')
    ])

    # Sample one trajectory to check stats
    total_transitions = 0
    if traj_files:
        with gzip.open(os.path.join(args.out_dir, traj_files[0]), 'rb') as f:
            sample = pickle.load(f)
        total_transitions = (len(sample.node_transitions) +
                             len(sample.branch_transitions))

    print(f"\n{'='*60}")
    print(f"Collection complete!")
    print(f"  Successful: {n_success}/{len(tasks)}")
    print(f"  Trajectory files: {len(traj_files)}")
    print(f"  Total time: {t_end - t_start:.0f}s")
    print(f"  Sample transitions per file: ~{total_transitions}")
    print(f"  Output: {args.out_dir}")


if __name__ == '__main__':
    main()
