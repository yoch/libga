import math
import numpy as np
import pytest
import libga


def sphere(x: np.ndarray) -> float:
    return float(np.sum((x - 0.25) ** 2))


def neg_sphere(x: np.ndarray) -> float:
    return -float(np.sum((x - 0.25) ** 2))


def constrained_disk(x: np.ndarray):
    # Minimize (x0 - 1)^2 + (x1 - 1)^2 subject to x0^2 + x1^2 <= 1 (feasible optimum at (1/sqrt(2), 1/sqrt(2)))
    obj = float((x[0] - 1.0) ** 2 + (x[1] - 1.0) ** 2)
    g = np.array([float(x[0] ** 2 + x[1] ** 2 - 1.0), float(-x[0])], dtype=np.float64)
    return obj, g


def zdt1(x: np.ndarray) -> np.ndarray:
    f1 = float(x[0])
    g = 1.0 + 9.0 * float(np.mean(x[1:]))
    f2 = g * (1.0 - math.sqrt(max(0.0, f1 / g)))
    return np.array([f1, f2], dtype=np.float64)


def qd_problem(x: np.ndarray):
    fit = float(np.sum((x - 0.3) ** 2))
    desc = np.clip((x[:2] + 1.0) * 0.5, 0.0, 1.0)
    return fit, desc


def test_budget_primitives():
    b = libga.Budget(50)
    assert b.limit == 50
    assert b.work == 0
    assert not b.is_timed
    assert not b.stopped()
    assert b.remaining == 50
    s = b.slice(15)
    assert s.limit == 15
    libga.LShade(sphere, [-1.0, -1.0], [1.0, 1.0]).run(s)
    assert s.stopped()
    with pytest.raises(AttributeError):
        s.work = 0
    assert s.remaining == 0
    b.absorb(s)
    assert b.work == 15
    assert b.remaining == 35

    bt = libga.Budget.from_seconds(0.05)
    assert bt.is_timed
    assert bt.seconds_left <= 0.06

    bc = libga.Budget.combined(100, 0.5)
    assert bc.is_timed
    assert bc.limit == 100


@pytest.mark.parametrize("cls", [
    libga.LShade,
    libga.SepCmaEs,
    libga.BayesOpt,
    libga.SurrogateLShade,
    libga.SurrogateSepCmaEs,
])
def test_continuous_engines_min_max_and_determinism(cls):
    lo = np.full(4, -2.0)
    hi = np.full(4, 2.0)

    # Before run(): has_best is False, accessing best/best_score raises RuntimeError
    o_empty = cls(sphere, lo, hi, seed=7)
    assert not o_empty.has_best
    with pytest.raises(RuntimeError):
        _ = o_empty.best
    with pytest.raises(RuntimeError):
        _ = o_empty.best_score

    # Deterministic fixed-work reproduction
    o1 = cls(sphere, lo, hi, seed=42)
    o2 = cls(sphere, lo, hi, seed=42)
    o1.run(libga.Budget(60))
    o2.run(libga.Budget(60))

    assert o1.has_best and o2.has_best
    assert o1.evaluations == 60
    assert o1.evaluations == o2.evaluations
    assert o1.best_score == o2.best_score
    np.testing.assert_array_equal(o1.best, o2.best)
    assert np.all(o1.best >= lo) and np.all(o1.best <= hi)
    assert math.isclose(o1.best_score, sphere(o1.best), rel_tol=0.0, abs_tol=1e-15)
    assert o1.best_score < 0.8

    # Maximize mode
    om = cls(neg_sphere, lo, hi, seed=42, objective=libga.Objective.maximize)
    om.run(libga.Budget(60))
    assert om.has_best
    assert om.evaluations == 60
    assert math.isclose(om.best_score, neg_sphere(om.best), rel_tol=0.0, abs_tol=1e-15)
    assert om.best_score > -0.8


def test_chunked_resumption_bit_exact():
    lo = np.full(4, -2.0)
    hi = np.full(4, 2.0)

    # BayesOpt chunk-invariance
    b_full = libga.BayesOpt(sphere, lo, hi, seed=99)
    b_full.run(libga.Budget(45))

    b_chunk = libga.BayesOpt(sphere, lo, hi, seed=99)
    total = libga.Budget(45)
    for step in (12, 13, 20):
        sl = total.slice(step)
        b_chunk.run(sl)
        total.absorb(sl)

    assert b_full.evaluations == b_chunk.evaluations == 45
    assert b_full.best_score == b_chunk.best_score
    np.testing.assert_array_equal(b_full.best, b_chunk.best)
    assert b_full.gp_fits >= 1
    assert b_full.gp_incremental_fits >= 1

    # LShade chunk-invariance with explicit lpsr_evaluations
    cfg = libga.LShadeConfig()
    cfg.lpsr_evaluations = 80
    l1 = libga.LShade(sphere, lo, hi, seed=11, config=cfg)
    l1.run(libga.Budget(80))

    l2 = libga.LShade(sphere, lo, hi, seed=11, config=cfg)
    l2.run(libga.Budget(35))
    l2.run(libga.Budget(45))
    assert l1.best_score == l2.best_score
    np.testing.assert_array_equal(l1.best, l2.best)


@pytest.mark.parametrize("cls", [libga.ConstrainedLShade, libga.ConstrainedBayesOpt])
def test_constrained_engines_feasibility_and_determinism(cls):
    lo = np.array([-1.5, -1.5])
    hi = np.array([1.5, 1.5])
    c1 = cls(constrained_disk, lo, hi, num_constraints=2, seed=17)
    c2 = cls(constrained_disk, lo, hi, num_constraints=2, seed=17)
    c1.run(libga.Budget(55))
    c2.run(libga.Budget(55))

    assert c1.has_best and c1.has_feasible
    assert c1.evaluations == 55
    assert c1.best_score == c2.best_score
    np.testing.assert_array_equal(c1.best, c2.best)
    np.testing.assert_array_equal(c1.best_constraints, c2.best_constraints)

    # Independent witness check
    obj_chk, g_chk = constrained_disk(c1.best)
    assert math.isclose(obj_chk, c1.best_score, rel_tol=0.0, abs_tol=1e-15)
    np.testing.assert_allclose(g_chk, c1.best_constraints, rtol=0.0, atol=1e-15)
    assert np.all(g_chk <= 0.0)
    assert c1.best_violation == 0.0
    assert c1.best_max_violation == 0.0

    # Optimum is (1 - 1/sqrt(2))^2 * 2 ~= 0.17157
    assert c1.best_score < 0.45


@pytest.mark.parametrize("cls,cfg_cls", [
    (libga.MoeaD, libga.MoeadConfig),
    (libga.SurrogateMoeaD, libga.SurrogateMoeadConfig),
])
def test_multiobjective_engines_pareto_and_determinism(cls, cfg_cls):
    lo = np.zeros(4)
    hi = np.ones(4)
    cfg = cfg_cls()
    cfg.subproblems = 16
    cfg.neighborhood = 4

    m1 = cls(zdt1, lo, hi, num_objectives=2, seed=23, config=cfg)
    m2 = cls(zdt1, lo, hi, num_objectives=2, seed=23, config=cfg)
    m1.run(libga.Budget(64))
    m2.run(libga.Budget(64))

    assert m1.evaluations == 64
    X1, F1 = m1.pareto_front()
    X2, F2 = m2.pareto_front()
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(F1, F2)
    assert X1.shape[0] >= 3 and X1.shape[1] == 4
    assert F1.shape == (X1.shape[0], 2)

    # Independent check: every Pareto point recomputes cleanly and is mutually non-dominated
    for i in range(X1.shape[0]):
        assert np.all(X1[i] >= lo) and np.all(X1[i] <= hi)
        np.testing.assert_allclose(zdt1(X1[i]), F1[i], rtol=0.0, atol=1e-15)
        for j in range(X1.shape[0]):
            if i == j:
                continue
            assert not (np.all(F1[j] <= F1[i]) and np.any(F1[j] < F1[i]))


def test_map_elites_qd_archive():
    lo = np.full(3, -1.0)
    hi = np.full(3, 1.0)
    me1 = libga.MapElites(qd_problem, lo, hi, descriptor_dim=2, seed=31, bins_per_dim=5, init_batch=20)
    me2 = libga.MapElites(qd_problem, lo, hi, descriptor_dim=2, seed=31, bins_per_dim=5, init_batch=20)
    me1.run(libga.Budget(80))
    me2.run(libga.Budget(80))

    assert me1.capacity == 25
    assert me1.evaluations == 80
    assert me1.filled_cells >= 5
    assert me1.filled_cells == me2.filled_cells
    assert me1.best_score == me2.best_score
    np.testing.assert_array_equal(me1.best, me2.best)

    for cell in me1.active_cells:
        assert me1.cell_occupied(cell)
        g = me1.cell_genome(cell)
        fit, _ = qd_problem(g)
        assert math.isclose(fit, me1.cell_fitness(cell), rel_tol=0.0, abs_tol=1e-15)

    # Maximize mode
    me_max = libga.MapElites(
        lambda x: (-qd_problem(x)[0], qd_problem(x)[1]),
        lo, hi, descriptor_dim=2, seed=31, bins_per_dim=5, init_batch=16,
        objective=libga.Objective.maximize,
    )
    me_max.run(libga.Budget(50))
    assert me_max.has_best and me_max.best_score <= 0.0


def test_sbx_disables_de_and_preserves_initial_design():
    cfg = libga.SurrogateMoeadConfig()
    assert cfg.variation == libga.MoeadVariation.mixed
    with pytest.raises(TypeError):
        cfg.variation = True
    cfg.pre_candidates = 1
    cfg.max_replacements = 1

    def trace(sbx, factor):
        cfg.variation = libga.MoeadVariation.sbx if sbx else libga.MoeadVariation.mixed
        cfg.de_f = factor
        points = []

        def objective(x):
            points.append(np.array(x, copy=True))
            return [x[0], x[1], np.sum((x - 0.5) ** 2)]

        solver = libga.SurrogateMoeaD(objective, np.zeros(8), np.ones(8),
                                     num_objectives=3, seed=91, config=cfg)
        solver.run(libga.Budget(48))
        return np.asarray(points)

    default = trace(False, 0.5)
    sbx = trace(True, 0.5)
    np.testing.assert_array_equal(sbx[:cfg.subproblems], default[:cfg.subproblems])
    assert not np.array_equal(sbx, default)
    np.testing.assert_array_equal(sbx, trace(True, 0.9))


def test_compact_sbx_is_an_independent_editable_config():
    cfg = libga.SurrogateMoeadConfig.compact_sbx()
    assert cfg.neighborhood == cfg.max_replacements == 4
    assert cfg.subproblems == 6 and cfg.lcb_kappa == 0
    assert cfg.variation == libga.MoeadVariation.sbx_single_mutation
    assert cfg.mut_sigma == 0.025
    cfg.max_replacements = 1
    assert libga.SurrogateMoeadConfig.compact_sbx().max_replacements == 4
    assert libga.SurrogateMoeadConfig().max_replacements == 2


def test_compact_sbx_uses_one_gaussian_step_instead_of_polynomial_mutation():
    cfg = libga.SurrogateMoeadConfig.compact_sbx()
    cfg.pre_candidates = 1

    def trace(prob, sigma):
        cfg.mut_prob, cfg.mut_sigma = prob, sigma
        points = []

        def objective(x):
            points.append(np.array(x, copy=True))
            return [x[0], x[1], x[2]]

        solver = libga.SurrogateMoeaD(objective, np.zeros(8), np.ones(8),
                                     num_objectives=3, seed=91, config=cfg)
        solver.run(libga.Budget(32))
        return np.asarray(points)

    stepped = trace(0.0, 0.025)
    np.testing.assert_array_equal(stepped, trace(1.0, 0.025))
    assert not np.array_equal(stepped, trace(0.0, 0.0))
