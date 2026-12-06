import pytest
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from ortools.sat.python import cp_model
from factory_orchestrator.base_dispatcher import generate_20_order_stress_test

def test_20_order_stress_test_generation():
    orders = generate_20_order_stress_test()
    assert len(orders) == 20
    # Exact BOM breakdown check
    ing_counts = {}
    for o in orders:
        ing_counts[o['ingredient']] = ing_counts.get(o['ingredient'], 0) + 1
    assert ing_counts['virginia'] == 8
    assert ing_counts['burley'] == 4
    assert ing_counts['oriental'] == 4
    assert ing_counts['casing'] == 4

def test_hungarian_bipartite_matching():
    # 3 idle robots, 3 candidate orders
    # Cost matrix with distinct costs
    costs = np.array([
        [1.0, 5.0, 9.0],
        [8.0, 2.0, 6.0],
        [4.0, 7.0, 1.0]
    ])
    row_ind, col_ind = linear_sum_assignment(costs)
    # Optimal matches: 0->0 (1.0), 1->1 (2.0), 2->2 (1.0)
    assert list(row_ind) == [0, 1, 2]
    assert list(col_ind) == [0, 1, 2]
    assert costs[row_ind, col_ind].sum() == 4.0

def test_cpsat_solver_50ms_limit():
    model = cp_model.CpModel()
    # 5 robots, 5 orders
    x = {}
    for i in range(5):
        for j in range(5):
            x[i, j] = model.NewBoolVar(f"x_{i}_{j}")

    for i in range(5):
        model.Add(sum(x[i, j] for j in range(5)) <= 1)
    for j in range(5):
        model.Add(sum(x[i, j] for i in range(5)) <= 1)

    # Maximize diagonal preference
    terms = []
    for i in range(5):
        for j in range(5):
            weight = 100 if i == j else 10
            terms.append(x[i, j] * weight)
    model.Maximize(sum(terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 0.050
    status = solver.Solve(model)

    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    # Check that diagonal is matched
    for i in range(5):
        assert solver.Value(x[i, i]) == 1
