"""
SCIP State Extractor (Hybrid: PySCIPOpt native API + Ecole observations).

Extracts bipartite graph features, open node info, LP state, etc.
from a running SCIP instance.

Uses Ecole's MilpBipartite observation for graph features and
PySCIPOpt's native API for B&B tree state.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pyscipopt as scip
import ecole

from .dynamic_features import (
    branch_features,
    global_features,
    lp_features as extract_lp_features,
    node_features,
)


class SCIPStateExtractor:
    """
    Extracts state representations from SCIP for node selection and
    branching decisions.

    Uses a hybrid approach:
    - Ecole MilpBipartite for static constraint-variable graph features
    - PySCIPOpt native API for dynamic B&B tree state
    """

    def __init__(self):
        self._milp_obs = ecole.observation.MilpBipartite()
        self._static_cache = {}

    def extract_bipartite_state(self, model, buffer: Optional[dict] = None
                                 ) -> Tuple:
        """
        Extract bipartite graph representation using Ecole.

        Parameters
        ----------
        model : pyscipopt.scip.Model
            The SCIP model.
        buffer : dict, optional
            Buffer for caching static features.

        Returns
        -------
        constraint_features : dict with 'values' (n_cons, 5)
        edge_features : dict with 'indices' (2, n_edges), 'values' (n_edges, 1)
        variable_features : dict with 'values' (n_vars, 19)
        buffer : dict
            Updated buffer.
        """
        if buffer is None:
            buffer = {}

        # Use Ecole to extract features from the ORIGINAL MILP (before presolving)
        if 'bipartite' not in buffer:
            # Ecole's MilpBipartite extracts from the original untransformed MILP.
            # Must be called before presolve transforms the problem.
            # Strategy: try Ecole first; if that fails (post-solve), use fallback.
            obs = None
            try:
                ecole_model = ecole.core.scip.Model.from_pyscipopt(model)
                obs = self._milp_obs.extract(ecole_model, False)
            except Exception:
                pass

            if obs is not None:
                # obs.constraint_features: (n_cons, feat_dim)
                cf_vals = np.array(obs.constraint_features, dtype=np.float32)
                # obs.variable_features: (n_vars, feat_dim)
                vf_vals = np.array(obs.variable_features, dtype=np.float32)
                # obs.edge_features: coo_matrix with .indices (2, n_edges) and .values (n_edges,)
                ef = obs.edge_features
                edge_idx = np.array(ef.indices, dtype=np.int64)
                edge_vals = np.array(ef.values, dtype=np.float32).reshape(-1, 1)

                buffer['bipartite'] = {
                    'constraint_features': cf_vals,
                    'variable_features': vf_vals,
                    'edge_indices': edge_idx,
                    'edge_features': edge_vals,
                }
            else:
                # Fallback: extract minimal features from PySCIPOpt API
                buffer['bipartite'] = self._extract_bipartite_fallback(model)

        cached = buffer['bipartite']

        constraint_features = {
            'names': [],
            'values': cached['constraint_features'],
        }
        variable_features = {
            'names': [],
            'values': cached['variable_features'],
        }
        edge_features = {
            'names': [],
            'indices': cached['edge_indices'],
            'values': cached['edge_features'],
        }

        return constraint_features, edge_features, variable_features, buffer

    def _extract_bipartite_fallback(self, model) -> dict:
        """
        Fallback: extract bipartite features from PySCIPOpt native API.
        Produces minimal but sufficient features.
        """
        variables = model.getVars()
        constraints = model.getConss()
        n_vars = len(variables)
        n_cons = len(constraints)

        # Variable features: [type_binary, type_int, type_implint, type_cont,
        #                     obj_coef, has_lb, has_ub, lb, ub, 0...]
        # Pad to 19 features
        var_feats = np.zeros((n_vars, 19), dtype=np.float32)
        for j, v in enumerate(variables):
            vt = v.vtype()
            if vt == 'BINARY':
                var_feats[j, 0] = 1.0
            elif vt == 'INTEGER':
                var_feats[j, 1] = 1.0
            elif vt == 'IMPLINT':
                var_feats[j, 2] = 1.0
            else:
                var_feats[j, 3] = 1.0
            var_feats[j, 4] = v.getObj()
            var_feats[j, 5] = 1.0 if v.getLbLocal() > -1e19 else 0.0
            var_feats[j, 6] = 1.0 if v.getUbLocal() < 1e19 else 0.0
            var_feats[j, 7] = v.getLbLocal()
            var_feats[j, 8] = v.getUbLocal()

        # Constraint features: [is_tight, dual_sol, ...] padded to 5
        cons_feats = np.zeros((n_cons, 5), dtype=np.float32)
        for i, c in enumerate(constraints):
            # Check if constraint is linear
            if c.isLinear():
                try:
                    row_act = model.getRowLPActivity(c)
                    lhs = model.getRhs(c) if hasattr(model, 'getRhs') else 0.0
                    cons_feats[i, 0] = float(abs(row_act - lhs) < 1e-6)
                except Exception:
                    pass

            try:
                ds = model.getRowDualSol(c)
                cons_feats[i, 1] = float(ds)
            except Exception:
                pass
            cons_feats[i, 2] = 1.0 if c.isActive() else 0.0
            cons_feats[i, 3] = 1.0 if c.isInitial() else 0.0
            cons_feats[i, 4] = 1.0 if c.isRemovable() else 0.0

        # Edge features: non-zero coefficients in the constraint matrix
        # Build COO representation
        row_indices = []
        col_indices = []
        edge_vals = []

        for i, c in enumerate(constraints):
            if not c.isLinear():
                continue
            try:
                # Get variables and coefficients in this constraint
                row_vars = c.getVars()
                row_coefs = c.getVals()
                for v, coef in zip(row_vars, row_coefs):
                    # Find variable index
                    j = v.getProbindex()
                    row_indices.append(i)
                    col_indices.append(j)
                    edge_vals.append(float(coef))
            except Exception:
                continue

        if edge_vals:
            edge_indices = np.array([row_indices, col_indices], dtype=np.int64)
            edge_features = np.array(edge_vals, dtype=np.float32).reshape(-1, 1)
        else:
            edge_indices = np.zeros((2, 0), dtype=np.int64)
            edge_features = np.zeros((0, 1), dtype=np.float32)

        return {
            'constraint_features': cons_feats,
            'variable_features': var_feats,
            'edge_indices': edge_indices,
            'edge_features': edge_features,
        }

    def get_open_node_info(self, model) -> np.ndarray:
        """
        Get information about all open nodes.

        Returns
        -------
        open_nodes : (n_open, 5) [node_id, depth, lower_bound, estimate, parent_id]
        """
        nodes = model.getOpenNodes()
        # In some PySCIPOpt versions, getOpenNodes returns tuple of 3 lists
        # Handle both cases
        if isinstance(nodes, tuple):
            # (leaves, children, siblings) - flatten all
            all_nodes = []
            for group in nodes:
                if group:
                    all_nodes.extend(group)
            nodes = all_nodes

        return node_features(model, nodes)

    def extract_node_state(self, model, buffer, candidates) -> dict:
        """
        Extract features for node selection state S^N.

        Parameters
        ----------
        model : pyscipopt.scip.Model
        buffer : dict
            State buffer (for caching static features).
        candidates : list of SCIP nodes
            Candidate open nodes.

        Returns
        -------
        state : dict
        """
        if 'static_n_vars' in buffer and 'static_n_cons' in buffer:
            n_vars = buffer['static_n_vars']
            n_cons = buffer['static_n_cons']
        else:
            cf, ef, vf, buffer = self.extract_bipartite_state(model, buffer)
            n_vars = vf['values'].shape[0]
            n_cons = cf['values'].shape[0]

        # Build features directly from the exact ordered candidate list.  The
        # policy output index can therefore be used on ``candidates`` without
        # recovering node identity from normalized feature values.
        open_feats = node_features(model, candidates)

        # Global features use the same normalized representation as the
        # trajectory collector.
        global_feats = global_features(model, candidates)

        return {
            'open_node_features': open_feats,
            'global_features': global_feats,
            'n_vars': n_vars,
            'n_cons': n_cons,
            'n_open': len(open_feats),
        }

    def extract_branch_state(self, model, candidates, khalil_buffer: dict,
                             candidate_solutions=None,
                             candidate_fractionalities=None) -> dict:
        """
        Extract features for branch state S^B.

        Parameters
        ----------
        model : pyscipopt.scip.Model
        candidates : list of SCIP Variable objects
            Branching candidate variables.
        khalil_buffer : dict
            Buffer for Khalil feature extraction.

        Returns
        -------
        state : dict
        """
        # Candidate indices in the original-variable order used by the
        # Ecole static graph.  LP positions refer to the presolved model and
        # do not index the static variable embedding.
        original_vars = model.getVars(transformed=False)
        original_index = {var.name: i for i, var in enumerate(original_vars)}
        candidate_indices = []
        candidate_features = []

        for cand in candidates:
            name = cand.name
            original_name = name[2:] if name.startswith('t_') else name
            candidate_indices.append(original_index[original_name])

            candidate_features.append(cand)

        if candidate_solutions is None or candidate_fractionalities is None:
            raise ValueError(
                'LP solution values and fractionalities are required for '
                'branch-state extraction')

        candidate_indices = np.array(candidate_indices, dtype=np.int64)
        candidate_features = branch_features(
            model, candidate_features, candidate_solutions,
            candidate_fractionalities)

        lp_features, node_context = extract_lp_features(model)

        return {
            'candidate_indices': candidate_indices,
            'candidate_features': candidate_features,
            'lp_features': lp_features,
            'node_context': node_context,
            'n_vars': len(original_vars),
        }

    def extract_khalil_variable_features(self, model, candidates,
                                          root_buffer: dict) -> np.ndarray:
        """
        Extract Khalil et al. (2016) variable features.

        Uses SCIP's built-in Khalil feature extraction via Ecole.
        """
        try:
            from ecole.observation import Khalil2016
            obs = Khalil2016()
            ecole_model = ecole.core.scip.Model.from_pyscipopt(model)
            result = obs.extract(ecole_model, False)
            if result is not None:
                # result is a matrix of features
                if hasattr(result, 'features'):
                    return result.features.astype(np.float32)
                elif isinstance(result, np.ndarray):
                    return result.astype(np.float32)
        except Exception:
            pass

        # Fallback: return minimal features
        n_cands = len(candidates)
        return np.zeros((n_cands, 10), dtype=np.float32)
