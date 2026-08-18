"""
MILP Instance Generator.

Generates standard MILP benchmark families:
- Set Covering
- Combinatorial Auctions
- Capacitated Facility Location
- Maximum Independent Set
"""

import os
import numpy as np


def generate_setcover(n_rows=500, n_cols=1000, density=0.05, seed=0):
    """
    Generate a Set Covering MILP instance.

    min  c^T x
    s.t. A x >= 1
         x in {0, 1}^n

    Parameters
    ----------
    n_rows : int
        Number of constraints (elements to cover).
    n_cols : int
        Number of variables (sets).
    density : float
        Density of the constraint matrix.
    seed : int
        Random seed.

    Returns
    -------
    instance : dict
        Dictionary with 'c', 'A', 'sense', 'rhs', 'vtype', 'lb', 'ub'.
    """
    rng = np.random.RandomState(seed)

    # Random costs
    c = rng.randint(1, 100, size=n_cols).astype(float)

    # Random constraint matrix
    A = (rng.rand(n_rows, n_cols) < density).astype(float)

    # Ensure each row has at least one entry
    for i in range(n_rows):
        if A[i].sum() == 0:
            j = rng.randint(0, n_cols)
            A[i, j] = 1.0

    return {
        'c': c,
        'A': A,
        'sense': '>=',
        'rhs': np.ones(n_rows),
        'vtype': 'B',
        'lb': np.zeros(n_cols),
        'ub': np.ones(n_cols),
        'name': f'setcover_{n_rows}r_{n_cols}c_{density}d_{seed}',
    }


def generate_cauctions(n_items=100, n_bids=500, seed=0):
    """
    Generate a Combinatorial Auction MILP instance.

    max  sum_j p_j * y_j
    s.t. sum_{j: i in S_j} y_j <= 1  for all items i
         y_j in {0, 1}

    Parameters
    ----------
    n_items : int
        Number of items.
    n_bids : int
        Number of bids.
    seed : int
        Random seed.

    Returns
    -------
    instance : dict
    """
    rng = np.random.RandomState(seed)

    # Random prices
    prices = rng.randint(1, 100, size=n_bids).astype(float)

    # Each bid covers a random subset of items
    A = np.zeros((n_items, n_bids))
    for j in range(n_bids):
        # Each bid covers 1 to min(5, n_items) items
        n_covered = rng.randint(1, min(6, n_items + 1))
        items = rng.choice(n_items, size=n_covered, replace=False)
        A[items, j] = 1.0

    # Ensure each item has at least one bid
    for i in range(n_items):
        if A[i].sum() == 0:
            j = rng.randint(0, n_bids)
            A[i, j] = 1.0

    # Convert to minimization: min -p^T y
    return {
        'c': -prices,
        'A': A,
        'sense': '<=',
        'rhs': np.ones(n_items),
        'vtype': 'B',
        'lb': np.zeros(n_bids),
        'ub': np.ones(n_bids),
        'name': f'cauctions_{n_items}items_{n_bids}bids_{seed}',
    }


def generate_facilities(n_facilities=100, n_customers=100, n_locations=5, seed=0):
    """
    Generate a Capacitated Facility Location MILP instance.

    min  sum_i f_i * z_i + sum_{i,j} c_{i,j} * x_{i,j}
    s.t. sum_i x_{i,j} = 1              for all j
         sum_j d_j * x_{i,j} <= cap_i   for all i
         x_{i,j} <= z_i                 for all i,j
         x_{i,j} in [0,1], z_i in {0,1}

    Parameters
    ----------
    n_facilities : int
        Number of potential facility locations.
    n_customers : int
        Number of customers.
    n_locations : int
        Number of spatial locations (for generating costs).
    seed : int
        Random seed.

    Returns
    -------
    instance : dict
    """
    rng = np.random.RandomState(seed)

    # Random facility locations and customer locations in n_locations-D space
    fac_locs = rng.rand(n_facilities, n_locations)
    cust_locs = rng.rand(n_customers, n_locations)

    # Transportation costs based on Euclidean distances
    c_ij = np.zeros((n_facilities, n_customers))
    for i in range(n_facilities):
        for j in range(n_customers):
            c_ij[i, j] = np.linalg.norm(fac_locs[i] - cust_locs[j])

    # Facility fixed costs
    f_i = rng.randint(100, 1000, size=n_facilities).astype(float)

    # Customer demands
    demands = rng.randint(1, 10, size=n_customers).astype(float)

    # Facility capacities (set so total capacity > total demand)
    total_demand = demands.sum()
    avg_capacity = total_demand * 1.5 / n_facilities
    capacities = rng.uniform(0.5 * avg_capacity, 2 * avg_capacity, size=n_facilities)

    # Build the MILP
    # Variables: z_0 ... z_{F-1}, x_{0,0} ... x_{F-1,C-1}
    # Total: F + F*C variables
    n_z = n_facilities
    n_x = n_facilities * n_customers
    n_vars = n_z + n_x

    # Objective: f_i * z_i + c_{i,j} * x_{i,j}
    c = np.zeros(n_vars)
    c[:n_z] = f_i  # facility fixed costs
    c[n_z:] = c_ij.flatten()  # transportation costs

    # Constraints:
    # C demand constraints: sum_i x_{i,j} = 1
    # F capacity constraints: sum_j d_j * x_{i,j} <= cap_i
    # F*C assignment constraints: x_{i,j} <= z_i
    n_demand_con = n_customers
    n_cap_con = n_facilities
    n_assign_con = n_facilities * n_customers
    n_cons = n_demand_con + n_cap_con + n_assign_con

    # Build sparse constraint matrix
    rows = []
    cols = []
    vals = []
    rhs = np.zeros(n_cons)
    sense = [''] * n_cons

    # Demand constraints: sum_i x_{i,j} = 1
    for j in range(n_customers):
        for i in range(n_facilities):
            rows.append(j)
            cols.append(n_z + i * n_customers + j)
            vals.append(1.0)
        rhs[j] = 1.0
        sense[j] = '='

    # Capacity constraints: sum_j d_j * x_{i,j} <= cap_i
    for i in range(n_facilities):
        con_idx = n_demand_con + i
        for j in range(n_customers):
            rows.append(con_idx)
            cols.append(n_z + i * n_customers + j)
            vals.append(demands[j])
        rhs[con_idx] = capacities[i]
        sense[con_idx] = '<='

    # Assignment constraints: x_{i,j} <= z_i
    for i in range(n_facilities):
        for j in range(n_customers):
            con_idx = n_demand_con + n_cap_con + i * n_customers + j
            # x_{i,j} <= z_i  ->  x_{i,j} - z_i <= 0
            rows.append(con_idx)
            cols.append(n_z + i * n_customers + j)
            vals.append(1.0)
            rows.append(con_idx)
            cols.append(i)
            vals.append(-1.0)
            rhs[con_idx] = 0.0
            sense[con_idx] = '<='

    A = np.zeros((n_cons, n_vars))
    for row_idx, col_idx, val in zip(rows, cols, vals):
        A[row_idx, col_idx] = val

    # Variable bounds and types
    lb = np.zeros(n_vars)
    ub = np.ones(n_vars)  # z_i and x_{i,j} are all in [0,1]
    vtype = ['B'] * n_z + ['C'] * n_x  # z_i binary, x_{i,j} continuous

    return {
        'c': c,
        'A': A,
        'sense': sense,
        'rhs': rhs,
        'vtype': vtype,
        'lb': lb,
        'ub': ub,
        'name': f'facilities_{n_facilities}f_{n_customers}c_{seed}',
    }


def generate_indset(n_nodes=500, degree=4, seed=0):
    """
    Generate a Maximum Independent Set MILP instance.

    max  sum_i x_i
    s.t. x_i + x_j <= 1  for all edges (i,j)
         x_i in {0, 1}

    Converted to minimization: min -sum_i x_i

    Parameters
    ----------
    n_nodes : int
        Number of nodes in the graph.
    degree : int
        Average degree of the graph (Barabasi-Albert model parameter).
    seed : int
        Random seed.

    Returns
    -------
    instance : dict
    """
    rng = np.random.RandomState(seed)

    # Generate random graph using Barabasi-Albert model
    # Start with a small clique
    import scipy.sparse as sp

    # Simple random graph: each node connects to 'degree' random previous nodes
    edges = set()
    for i in range(1, n_nodes):
        # Connect to 'degree' previous nodes (or all if fewer)
        n_neighbors = min(degree, i)
        neighbors = rng.choice(i, size=n_neighbors, replace=False)
        for j in neighbors:
            edges.add((min(i, j), max(i, j)))

    edges = list(edges)
    n_edges = len(edges)

    # Variables: x_i for each node
    n_vars = n_nodes

    # Constraints: x_i + x_j <= 1 for each edge
    n_cons = n_edges

    A = np.zeros((n_cons, n_vars))
    for k, (i, j) in enumerate(edges):
        A[k, i] = 1.0
        A[k, j] = 1.0

    return {
        'c': -np.ones(n_vars),  # minimize -sum x_i
        'A': A,
        'sense': '<=',
        'rhs': np.ones(n_cons),
        'vtype': 'B',
        'lb': np.zeros(n_vars),
        'ub': np.ones(n_vars),
        'name': f'indset_{n_nodes}n_{degree}d_{seed}',
    }


def write_lp_file(instance, filepath):
    """
    Write a MILP instance to LP format file.

    Parameters
    ----------
    instance : dict
        Instance data from generate_* functions.
    filepath : str
        Path to write the LP file.
    """
    c = instance['c']
    A = instance['A']
    sense = instance['sense']
    rhs = instance['rhs']
    vtype = instance['vtype']
    lb = instance['lb']
    ub = instance['ub']
    name = instance.get('name', 'milp')

    n_vars = len(c)
    n_cons = A.shape[0] if hasattr(A, 'shape') else len(rhs)

    lines = []
    lines.append(f"\\ {name}")
    lines.append("Minimize")

    # Objective
    obj_terms = []
    for j in range(n_vars):
        if c[j] != 0:
            sign = '+' if c[j] > 0 else '-'
            val = abs(c[j])
            if j == 0 or c[j] < 0:
                obj_terms.append(f"{c[j]:.6g} x{j+1}")
            else:
                obj_terms.append(f"+{c[j]:.6g} x{j+1}")
    lines.append("  " + " ".join(obj_terms) if obj_terms else "  0 x1")

    lines.append("Subject To")

    # Constraints
    for i in range(n_cons):
        con_terms = []
        start = A.indptr[i] if hasattr(A, 'indptr') else None
        end = A.indptr[i + 1] if hasattr(A, 'indptr') else None

        if hasattr(A, 'indptr'):  # sparse CSR
            for idx in range(A.indptr[i], A.indptr[i + 1]):
                j = A.indices[idx]
                val = A.data[idx]
                if val != 0:
                    con_terms.append(f"{val:+.6g} x{j+1}")
        else:  # dense numpy
            for j in range(n_vars):
                val = A[i, j]
                if val != 0:
                    con_terms.append(f"{val:+.6g} x{j+1}")

        if not con_terms:
            continue

        con_str = "  ".join(con_terms).lstrip('+')
        s = sense[i] if isinstance(sense, (list, np.ndarray)) else sense
        lines.append(f" c{i+1}: {con_str} {s} {rhs[i]:.6g}")

    lines.append("Bounds")

    # Variable bounds — skip default [0,1] for binary/integer (handled by type)
    for j in range(n_vars):
        vt = vtype[j] if isinstance(vtype, (list, np.ndarray)) else vtype
        lj = lb[j]
        uj = ub[j]
        # For binary variables, bounds are implied by type
        if vt == 'B':
            continue
        # For other variables, write non-default bounds
        wrote_lower = False
        if lj > -np.inf and not (lj == 0 and vt == 'I'):
            lines.append(f" {lj:.6g} <= x{j+1}")
            wrote_lower = True
        if uj < np.inf and not (uj == 1 and vt == 'I' and lj == 0):
            lines.append(f" x{j+1} <= {uj:.6g}")
            wrote_lower = True
        # Write "free" for unrestricted continuous variables
        if not wrote_lower and vt == 'C' and lj <= -1e10 and uj >= 1e10:
            lines.append(f" x{j+1} free")

    # Variable types
    if isinstance(vtype, (list, np.ndarray)):
        bin_vars = [j + 1 for j in range(n_vars) if vtype[j] == 'B']
        int_vars = [j + 1 for j in range(n_vars) if vtype[j] == 'I']
    else:
        if vtype == 'B':
            bin_vars = list(range(1, n_vars + 1))
            int_vars = []
        elif vtype == 'I':
            bin_vars = []
            int_vars = list(range(1, n_vars + 1))
        else:
            bin_vars = []
            int_vars = []

    if bin_vars:
        lines.append("Binary")
        lines.append("  " + " ".join(f"x{j}" for j in bin_vars))
    if int_vars:
        lines.append("Integer")
        lines.append("  " + " ".join(f"x{j}" for j in int_vars))

    lines.append("End")

    with open(filepath, 'w') as f:
        f.write("\n".join(lines))


def generate_instances(problem, n_instances, out_dir, seed=0, **kwargs):
    """
    Generate a batch of MILP instances.

    Parameters
    ----------
    problem : str
        Problem type: 'setcover', 'cauctions', 'facilities', 'indset'.
    n_instances : int
        Number of instances to generate.
    out_dir : str
        Output directory for LP files.
    seed : int
        Random seed.

    Returns
    -------
    filepaths : list of str
        Paths to generated LP files.
    """
    os.makedirs(out_dir, exist_ok=True)

    generators = {
        'setcover': generate_setcover,
        'cauctions': generate_cauctions,
        'facilities': generate_facilities,
        'indset': generate_indset,
    }

    if problem not in generators:
        raise ValueError(f"Unknown problem type: {problem}. "
                         f"Choose from {list(generators.keys())}.")

    gen_fn = generators[problem]
    filepaths = []

    for i in range(n_instances):
        inst_seed = seed + i
        instance = gen_fn(seed=inst_seed, **kwargs)
        filepath = os.path.join(out_dir, f"instance_{i:04d}.lp")
        write_lp_file(instance, filepath)
        filepaths.append(filepath)

    return filepaths


if __name__ == '__main__':
    import sys

    problem = sys.argv[1] if len(sys.argv) > 1 else 'setcover'
    n_instances = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    out_dir = sys.argv[3] if len(sys.argv) > 3 else f'data/instances/{problem}'

    print(f"Generating {n_instances} {problem} instances -> {out_dir}")
    paths = generate_instances(problem, n_instances, out_dir)
    print(f"Generated {len(paths)} instances.")
    for p in paths[:3]:
        print(f"  {p}")
    if len(paths) > 3:
        print(f"  ... and {len(paths) - 3} more")
