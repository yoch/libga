"""Engines and options added in V8.2 and V8.3: CovCmaEs, PowellPolisher, parallel islands, noisy BayesOpt, solver options."""
import gc
import math
import threading
import time
import weakref

import numpy as np
import pytest

import libga

MIN, MAX = libga.Objective.minimize, libga.Objective.maximize
LO, HI = np.full(4, -2.0), np.full(4, 2.0)


def rotated(x: np.ndarray) -> float:
    """Ill-conditioned, non-separable quadratic with its minimum 0 at x = 0.25."""
    d = x - 0.25
    return float(np.sum(d ** 2) + 1000.0 * np.sum(d) ** 2)


def make_cma(func=rotated, lo=LO, hi=HI, objective=MIN, config=None):
    return libga.CovCmaEs(func, lo, hi, seed=42, objective=objective, config=config or libga.CovCmaConfig())


def make_powell(func=rotated, lo=LO, hi=HI, objective=MIN, config=None):
    return libga.PowellPolisher(func, lo, hi, objective=objective, config=config or libga.PowellConfig())


ENGINES = pytest.mark.parametrize("make", [make_cma, make_powell])


@ENGINES
def test_engine_matches_objective_in_both_directions(make):
    opt = make()
    assert not opt.has_best and opt.evaluations == 0
    for name in ("best", "best_score"):
        with pytest.raises(RuntimeError, match="no best solution"):
            getattr(opt, name)

    seen = []

    def traced(x):
        seen.append(rotated(x))
        return seen[-1]

    opt = make(traced)
    opt.run(libga.Budget(300))
    assert opt.evaluations == len(seen) == 300
    assert opt.best_score == min(seen) == rotated(opt.best) < 1.0  # 1000.25 at the box centre
    assert np.all((opt.best >= LO) & (opt.best <= HI))

    # Maximizing -f must follow exactly the same trajectory as minimizing f.
    neg = make(lambda x: -rotated(x), objective=MAX)
    neg.run(libga.Budget(300))
    assert neg.best_score == -opt.best_score
    np.testing.assert_array_equal(neg.best, opt.best)


@ENGINES
def test_engine_is_chunk_invariant(make):
    whole, split = make(), make()
    whole.run(libga.Budget(120))
    for work in (1, 2, 40, 77):
        split.run(libga.Budget(work))
    assert whole.evaluations == split.evaluations == 120
    assert whole.best_score == split.best_score
    np.testing.assert_array_equal(whole.best, split.best)


@ENGINES
def test_engine_errors_guards_and_gc(make):
    with pytest.raises(TypeError):
        make(None)
    with pytest.raises(ValueError, match="callable"):
        make(3)
    with pytest.raises(ValueError):
        make(lo=np.ones(4), hi=-np.ones(4))
    with pytest.raises(ValueError):
        make(lambda x: math.nan).run(libga.Budget(5))

    calls = 0

    def flaky(x):
        nonlocal calls
        calls += 1
        if calls == 20:
            raise KeyError("boom")
        return rotated(x)

    opt = make(flaky)
    with pytest.raises(KeyError, match="boom"):
        opt.run(libga.Budget(100))
    opt.run(libga.Budget(200))  # still usable after a callback error
    assert opt.best_score == rotated(opt.best)

    holder = {}

    def reentrant(x):
        with pytest.raises(RuntimeError, match="busy"):
            holder["opt"].run(libga.Budget(1))
        return rotated(x)

    holder["opt"] = make(reentrant)
    holder["opt"].run(libga.Budget(5))

    class Owner:
        def __init__(self):
            self.opt = make(self.f)

        def f(self, x):
            return rotated(x)

    owner = Owner()
    owner.opt.run(libga.Budget(5))
    ref = weakref.ref(owner)
    del owner
    gc.collect()
    assert ref() is None


def test_cov_cma_state_and_config():
    cfg = libga.CovCmaConfig()
    assert cfg.lambda_ == 0 and cfg.initial_sigma == 0.25
    cfg.lambda_, cfg.initial_sigma = 10, 0.1
    opt = make_cma(config=cfg)
    assert opt.lambda_ == 10
    opt.run(libga.Budget(500))
    assert opt.generations >= 49 and opt.eigen_updates >= 1 and opt.sigma > 0.0
    assert opt.mean.shape == (4,)

    # The full covariance must beat the separable variant on a rotated valley.
    sep = libga.SepCmaEs(rotated, LO, HI, seed=42)
    cov = make_cma()
    sep.run(libga.Budget(1500))
    cov.run(libga.Budget(1500))
    assert cov.best_score < 1e-8 and cov.best_score < 1e-3 * sep.best_score

    cfg.lambda_ = 3
    with pytest.raises(ValueError, match="lambda"):
        make_cma(config=cfg)


def test_powell_seed_from_rounds_and_fixed_coordinates():
    cfg = libga.PowellConfig()
    assert (cfg.initial_step, cfg.tol, cfg.max_cycles) == (0.02, 1e-13, 45)

    coarse = libga.LShade(rotated, LO, HI, seed=3)
    coarse.run(libga.Budget(200))

    warm = make_powell()
    warm.seed_from(coarse.best, coarse.best_score)  # trusted score: no evaluation needed
    assert warm.evaluations == 0 and warm.best_score == coarse.best_score
    np.testing.assert_array_equal(warm.best, coarse.best)
    warm.run(libga.Budget(5000))
    assert warm.converged and warm.best_score < 1e-12 < coarse.best_score

    # A finished round stays finished until seed_from() starts another one.
    done = warm.evaluations
    warm.run(libga.Budget(50))
    assert warm.evaluations == done
    warm.seed_from(warm.best)
    assert not warm.converged
    warm.run(libga.Budget(50))
    assert warm.evaluations == done + 50

    # An out-of-box point is clamped, and its score is not trusted.
    clamped = make_powell()
    clamped.seed_from(np.full(4, 99.0), -1e9)
    assert not clamped.has_best
    clamped.run(libga.Budget(1))
    np.testing.assert_array_equal(clamped.best, HI)

    for args in [(np.zeros(3),), (np.zeros(4), math.nan), (np.array([0.0, 0.0, 0.0, math.inf]),)]:
        with pytest.raises(ValueError):
            make_powell().seed_from(*args)

    fixed = make_powell(lo=[-2.0, 0.5, -2.0, -2.0], hi=[2.0, 0.5, 2.0, 2.0])
    fixed.run(libga.Budget(200))
    assert fixed.best[1] == 0.5

    cfg.max_cycles = 0
    with pytest.raises(ValueError):
        make_powell(config=cfg)


def test_noisy_bayesopt_reports_the_denoised_point():
    def run(noisy, seed):
        noise = np.random.default_rng(seed)
        seen = []

        def f(x):
            seen.append((float(np.sum((x - 0.25) ** 2) + noise.normal(0.0, 0.5)), x.copy()))
            return seen[-1][0]

        cfg = libga.BayesOptConfig()
        assert cfg.noisy_observations is False
        cfg.noisy_observations = noisy
        opt = libga.BayesOpt(f, LO, HI, seed=seed, config=cfg)
        opt.run(libga.Budget(60))
        # Whatever the mode, the incumbent is one of the observed (value, point) pairs. The noisy mode reads the
        # point back from the GP archive in [0, 1]^n coordinates, hence the rounding tolerance.
        assert any(v == opt.best_score and np.allclose(x, opt.best, rtol=0.0, atol=1e-12) for v, x in seen)
        return opt.best_score == min(v for v, _ in seen)

    assert all(run(False, s) for s in range(4))       # default: lowest raw observation
    assert not all(run(True, s) for s in range(4))    # opt-in: lowest posterior mean


def test_opt_in_solver_options_reach_the_engine():
    rng = np.random.default_rng(4)

    def check(solver_cls, args, cfg, field, value, bad):
        assert not getattr(cfg, field), "must be off by default"
        base = solver_cls(*args, seed=5, config=cfg)
        setattr(cfg, field, value)
        opted = solver_cls(*args, seed=5, config=cfg)
        for s in (base, opted):
            s.run(libga.Budget(100_000))
        changed = not np.array_equal(base.best, opted.best) or repr(base.stats) != repr(opted.stats)
        assert changed, f"{field} had no effect"
        if bad is not None:
            setattr(cfg, field, bad)
            with pytest.raises(ValueError):
                solver_cls(*args, config=cfg)
        return opted

    m = rng.integers(0, 10, size=(2, 20, 20)).astype(float)
    flow, dist = (np.triu(a, 1) + np.triu(a, 1).T for a in m)
    qap = check(libga.QapSolver, (flow, dist), libga.QapConfig(), "bls_escapes", 5, -1)
    p = qap.best
    assert qap.best_score == float(np.sum(flow * dist[np.ix_(p, p)]))

    # A ring of 2-literal clauses: parents differ in small independent blocks, which is what the option solves exactly.
    clauses = [(int(rng.integers(1, 10)), [int(a) * (i + 1), int(b) * ((i + 1) % 120 + 1)])
               for i in range(120) for a, b in rng.choice([-1, 1], (3, 2))]
    sat = check(libga.MaxSatSolver, (120, clauses), libga.MaxSatConfig(), "px_exact_block_limit", 8, 13)
    x = sat.best
    assert sat.best_score.soft_unsat_int == sum(
        w for w, lits in clauses if not any((x[abs(v) - 1] == 1) == (v > 0) for v in lits))

    coords = np.concatenate([rng.normal(c, 5.0, size=(60, 2)) for c in ((0, 0), (300, 0), (150, 260))])
    tsp = check(libga.TspSolver, (coords,), libga.TspConfig(), "sparse_alpha_candidates", True, None)
    assert sorted(tsp.best.tolist()) == list(range(180))


def _solvers():
    rng = np.random.default_rng(8)
    xy = rng.uniform(0.0, 100.0, size=(20, 2))
    demand = np.full((20, 1), 5.0)
    window = np.tile([0.0, 400.0, 2.0], (20, 1))
    flow = rng.uniform(0.0, 5.0, size=(10, 10))
    return {
        "tsp": lambda **k: libga.TspSolver(xy, **k),
        "vrptw": lambda **k: libga.VrpTwSolver([50.0, 50.0, 0.0, 0.0, 600.0, 0.0], np.hstack([xy, demand, window]), 30, **k),
        "cvrp": lambda **k: libga.CvrpSolver(50.0, 50.0, np.hstack([xy, demand]), 30, **k),
        "pfsp": lambda **k: libga.PfspSolver(rng.integers(1, 50, size=(12, 4)), **k),
        "gcp": lambda **k: libga.GcpSolver(12, 3, [(i, (i + 1) % 12) for i in range(12)], **k),
        "qap": lambda **k: libga.QapSolver(flow, flow.T, **k),
        "maxsat": lambda **k: libga.MaxSatSolver(4, [(None, [1, 2]), (3, [-1, 3]), (5, [2, -3, 4])], **k),
        "maxcut": lambda **k: libga.MaxSatSolver.from_maxcut(4, [(0, 1), (1, 2), (2, 3), (3, 0)], **k),
    }


@pytest.mark.parametrize("name", list(_solvers()))
def test_parallel_islands_on_every_solver(name):
    make = _solvers()[name]
    s = make(seed=3, islands=4, parallel=True)
    assert not s.has_best
    with pytest.raises(RuntimeError, match="not produced a solution"):
        _ = s.best
    for _ in range(2):
        budget = libga.Budget(100_000)
        s.run(budget)
        assert budget.work >= 100_000
    assert s.has_best and s.best.shape == (s.size,) and s.stats.improvements > 0

    with pytest.raises(ValueError, match="4096"):
        make(islands=4097, parallel=True)
    with pytest.raises(ValueError):
        make(islands=0, parallel=True)


def test_parallel_flag_is_ignored_with_one_island():
    coords = np.random.default_rng(1).uniform(0.0, 100.0, size=(40, 2))
    a = libga.TspSolver(coords, seed=9)
    b = libga.TspSolver(coords, seed=9, parallel=True)
    for s in (a, b):
        s.run(libga.Budget(3000))
    assert a.best_score == b.best_score and repr(a.stats) == repr(b.stats)
    np.testing.assert_array_equal(a.best, b.best)


def test_timed_parallel_run_meets_its_deadline_and_releases_the_gil():
    coords = np.random.default_rng(2).uniform(0.0, 1000.0, size=(200, 2))
    solver = libga.TspSolver(coords, seed=1, islands=3, parallel=True)
    t = threading.Thread(target=lambda: solver.run(libga.Budget.from_seconds(0.25)))
    start = time.monotonic()
    t.start()
    ticks = 0
    while t.is_alive():
        ticks += 1
        time.sleep(0.002)
    t.join()
    assert ticks >= 10
    assert 0.2 < time.monotonic() - start < 5.0  # wide upper bound: shared CI runners
    tour = solver.best
    assert sorted(tour.tolist()) == list(range(200))
    length = float(np.sum(np.hypot(*(coords[tour] - coords[np.roll(tour, -1)]).T)))
    assert math.isclose(solver.best_score, length, rel_tol=1e-12)
