import math
import numpy as np
import pytest
import libga


def euclid(a, b) -> float:
    return math.hypot(float(a[0] - b[0]), float(a[1] - b[1]))


def test_geometric_kick_is_optional():
    cfg = libga.TspConfig()
    assert not cfg.geometric_kick
    cfg.geometric_kick = True
    coords = np.random.default_rng(16).uniform(size=(80, 2))
    solver = libga.TspSolver(coords, config=cfg, seed=16)
    solver.run(libga.Budget(30000))
    tour = solver.best
    assert sorted(tour.tolist()) == list(range(80))
    length = np.linalg.norm(np.diff(coords[np.r_[tour, tour[0]]], axis=0), axis=1).sum()
    assert solver.best_score == pytest.approx(length)


def test_tsp_solver_dense_and_islands_and_determinism():
    rng = np.random.default_rng(123)
    coords = rng.uniform(0.0, 100.0, size=(30, 2))

    s1 = libga.TspSolver(coords, seed=7)
    s2 = libga.TspSolver(coords, seed=7)
    s1.run(libga.Budget(5000))
    s2.run(libga.Budget(5000))

    assert s1.size == 30
    assert s1.has_best
    assert s1.best_score == s2.best_score
    np.testing.assert_array_equal(s1.best, s2.best)

    tour = s1.best
    assert sorted(tour.tolist()) == list(range(30))
    # Independent tour length check
    ref_len = sum(euclid(coords[tour[i]], coords[tour[(i + 1) % 30]]) for i in range(30))
    assert math.isclose(s1.best_score, ref_len, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(s1.evaluate(tour), ref_len, rel_tol=1e-12, abs_tol=1e-12)

    # IslandEngine mode
    si = libga.TspSolver(coords, seed=7, islands=3, migration_work=1500)
    si.run(libga.Budget(6000))
    assert si.has_best
    assert sorted(si.best.tolist()) == list(range(30))
    assert si.stats.migrations >= 1


def test_vrptw_solver_and_independent_route_verification():
    depot = np.array([50.0, 50.0, 0.0, 0.0, 500.0, 0.0])
    # 12 customers with clear feasible windows and demands
    customers = np.array([
        [45.0, 55.0, 10.0, 0.0, 200.0, 5.0],
        [40.0, 60.0, 10.0, 0.0, 220.0, 5.0],
        [35.0, 55.0, 10.0, 0.0, 240.0, 5.0],
        [55.0, 60.0, 15.0, 0.0, 200.0, 5.0],
        [60.0, 65.0, 15.0, 0.0, 230.0, 5.0],
        [65.0, 55.0, 10.0, 0.0, 250.0, 5.0],
        [55.0, 40.0, 10.0, 0.0, 200.0, 5.0],
        [60.0, 35.0, 15.0, 0.0, 240.0, 5.0],
        [45.0, 40.0, 10.0, 0.0, 200.0, 5.0],
        [40.0, 35.0, 15.0, 0.0, 230.0, 5.0],
        [50.0, 70.0, 10.0, 0.0, 260.0, 5.0],
        [50.0, 30.0, 10.0, 0.0, 260.0, 5.0],
    ])
    cap = 40
    solver = libga.VrpTwSolver(depot, customers, capacity=cap, seed=9)
    solver.run(libga.Budget(4000))
    sol = solver.decoded_solution()

    assert sol["feasible"]
    assert sol["time_warp"] <= 1e-9
    visited = [u for r in sol["routes"] for u in r]
    assert sorted(visited) == list(range(1, 13))

    # Independent distance + capacity + TW simulation
    nodes = [depot] + [customers[i] for i in range(12)]
    tot_dist = 0.0
    for r in sol["routes"]:
        load = sum(int(nodes[u][2]) for u in r)
        assert load <= cap
        t = nodes[0][3]
        prev = 0
        for u in r:
            d = euclid(nodes[prev], nodes[u])
            tot_dist += d
            t = max(t + d, nodes[u][3])
            assert t <= nodes[u][4] + 1e-9
            t += nodes[u][5]
            prev = u
        d_ret = euclid(nodes[prev], nodes[0])
        tot_dist += d_ret
        assert t + d_ret <= nodes[0][4] + 1e-9
    assert math.isclose(sol["distance"], tot_dist, rel_tol=1e-11, abs_tol=1e-11)


@pytest.mark.parametrize("pair", [False, True])
def test_cvrp_solver_and_independent_verification(pair):
    rng = np.random.default_rng(77)
    n = 15
    customers = np.column_stack([
        rng.uniform(0.0, 100.0, size=n),
        rng.uniform(0.0, 100.0, size=n),
        rng.integers(5, 16, size=n).astype(np.float64),
    ])
    cap = 45
    cfg = libga.CvrpConfig()
    assert cfg.swap_star and not cfg.route_pair_swap_star
    cfg.route_pair_swap_star = pair
    solver = libga.CvrpSolver(50.0, 50.0, customers, capacity=cap, seed=11, config=cfg)
    solver.run(libga.Budget(3000))
    sol = solver.decoded_solution()

    visited = [u for r in sol["routes"] for u in r]
    assert sorted(visited) == list(range(1, n + 1))

    tot_dist = 0.0
    for r, load in zip(sol["routes"], sol["loads"]):
        calc_load = sum(int(customers[u - 1, 2]) for u in r)
        assert calc_load == load <= cap
        prev = (50.0, 50.0)
        for u in r:
            cur = (customers[u - 1, 0], customers[u - 1, 1])
            tot_dist += euclid(prev, cur)
            prev = cur
        tot_dist += euclid(prev, (50.0, 50.0))
    assert math.isclose(sol["cost"], tot_dist, rel_tol=1e-11, abs_tol=1e-11)


def test_pfsp_solver_and_independent_makespan():
    rng = np.random.default_rng(5)
    proc = rng.integers(1, 50, size=(12, 4), dtype=np.int32)
    solver = libga.PfspSolver(proc, seed=3)
    solver.run(libga.Budget(2000))
    perm = solver.best
    assert sorted(perm.tolist()) == list(range(12))

    # Independent flowshop makespan
    m = proc.shape[1]
    comp = [0] * m
    for j in perm:
        comp[0] += int(proc[j, 0])
        for k in range(1, m):
            comp[k] = max(comp[k], comp[k - 1]) + int(proc[j, k])
    assert solver.best_score == float(comp[-1])


def test_gcp_solver_and_independent_conflicts():
    # Petersen graph (10 vertices, chromatic number = 3)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 0),
        (5, 7), (7, 9), (9, 6), (6, 8), (8, 5),
        (0, 5), (1, 6), (2, 7), (3, 8), (4, 9),
    ]
    solver = libga.GcpSolver(10, 3, edges, seed=13)
    solver.run(libga.Budget(3000))
    col = solver.best
    assert col.shape == (10,)
    assert np.all((col >= 0) & (col < 3))
    conflicts = sum(1 for u, v in edges if col[u] == col[v])
    assert solver.best_score == float(conflicts)
    assert conflicts == 0


def test_qap_solver_and_independent_cost():
    rng = np.random.default_rng(21)
    n = 8
    A = rng.uniform(0.0, 10.0, size=(n, n))
    F = 0.5 * (A + A.T)
    np.fill_diagonal(F, 0.0)
    B = rng.uniform(0.0, 10.0, size=(n, n))
    D = 0.5 * (B + B.T)
    np.fill_diagonal(D, 0.0)

    solver = libga.QapSolver(F, D, seed=15)
    solver.run(libga.Budget(2500))
    p = solver.best
    assert sorted(p.tolist()) == list(range(n))
    ref_cost = float(sum(F[i, j] * D[p[i], p[j]] for i in range(n) for j in range(n)))
    assert math.isclose(solver.best_score, ref_cost, rel_tol=1e-11, abs_tol=1e-11)


def test_maxsat_and_maxcut_solvers():
    # Partial Weighted MaxSAT: hard (x1 OR x2), hard (NOT x1 OR NOT x2), soft w=5 (x1), soft w=2 (x2)
    clauses = [
        (None, [1, 2]),
        (None, [-1, -2]),
        (5, [1]),
        (2, [2]),
    ]
    solver = libga.MaxSatSolver(2, clauses, seed=5)
    solver.run(libga.Budget(1000))
    cost = solver.best_score
    assert solver.is_exact_int
    assert cost.feasible()
    assert cost.hard_unsat == 0
    assert cost.soft_unsat_int == 2
    assert solver.best.tolist() == [1, 0]

    # Max-Cut on 4-cycle C4 (optimal cut = 4)
    mc_edges = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)]
    mc = libga.MaxSatSolver.from_maxcut(4, mc_edges, seed=5)
    mc.run(libga.Budget(1000))
    assign = mc.best
    cut_w = sum(w for u, v, w in mc_edges if assign[u] != assign[v])
    assert cut_w == 4.0
    assert mc.best_score.soft_unsat == 0.0


@pytest.mark.parametrize("weight", [2**53 + 1, np.int64(2**53 + 1), np.array(2**63 - 1)])
def test_maxcut_rejects_lossy_integer_weights(weight):
    with pytest.raises(ValueError, match="exactly"):
        libga.MaxSatSolver.from_maxcut(3, [(0, 1, weight)])


def test_maxcut_preserves_exact_weights_and_rejects_invalid_edges():
    for w in (2**53, 2**53 + 2):
        m = libga.MaxSatSolver.from_maxcut(3, [(0, 1, w)])
        assert m.is_exact_int and m.total_soft_weight_int == w
    for bad in [(-1, 0), (0, 3), (1, 1), (0, 2, -1), (0, 2, 0),
                (1, 2, float("nan")), (1, 2, float("inf")), (0, 2, 5e-324)]:
        with pytest.raises(ValueError):
            libga.MaxSatSolver.from_maxcut(3, [(0, 1, 2), bad])


def test_gcp_validates_empty_matrices():
    for edges in ([], (), np.empty((0, 2), dtype=int)):
        assert libga.GcpSolver(4, 3, edges).size == 4
    for edges in (np.empty((2, 0), dtype=int), np.empty((0, 3), dtype=int),
                  np.empty((0, 2), dtype=float), [[], []]):
        with pytest.raises(ValueError):
            libga.GcpSolver(4, 3, edges)
