import gc
import math
import signal
import time
import threading
import weakref
import numpy as np
import pytest
import libga


def test_callback_array_ownership_no_aliasing_or_uaf():
    """Callback retains references to every x and mutates x in-place:
    must NEVER corrupt C++ internal buffers or cause use-after-free after GC."""
    lo = np.array([-2.0, -2.0, -2.0])
    hi = np.array([2.0, 2.0, 2.0])

    ref_opt = libga.BayesOpt(lambda x: float(np.sum(x ** 2)), lo, hi, seed=42)
    ref_opt.run(libga.Budget(25))
    ref_best = ref_opt.best.copy()
    ref_score = ref_opt.best_score

    seen = []

    def hostile_cb(x: np.ndarray) -> float:
        val = float(np.sum(x ** 2))
        seen.append(x)
        x[:] = -99999.0
        return val

    opt = libga.BayesOpt(hostile_cb, lo, hi, seed=42)
    opt.run(libga.Budget(25))
    assert opt.best_score == ref_score
    np.testing.assert_array_equal(opt.best, ref_best)
    assert len(seen) == 25

    del opt
    gc.collect()
    for arr in seen:
        assert arr.shape == (3,)
        assert np.all(arr == -99999.0)


def test_noncontiguous_strided_fortran_endian_and_unaligned_inputs():
    # Strided 1D slice and float32 bounds
    raw_lo = np.array([-3.0, 999.0, -2.0, 999.0, -1.0], dtype=np.float32)[::2]
    raw_hi = np.array([3.0, -999.0, 2.0, -999.0, 1.0], dtype=np.float32)[::2]
    assert not raw_lo.flags["C_CONTIGUOUS"]

    opt = libga.LShade(lambda x: float(np.sum(x ** 2)), raw_lo, raw_hi, seed=3)
    opt.run(libga.Budget(40))
    assert opt.has_best and opt.best_score < 2.0

    # Non-native endian float64 bounds and coords (Codex P2)
    be_lo = np.array([-2.0, -2.0], dtype=">f8")
    be_hi = np.array([2.0, 2.0], dtype=">f8")
    opt_be = libga.BayesOpt(lambda x: float(np.sum(x ** 2)), be_lo, be_hi, seed=5)
    opt_be.run(libga.Budget(12))
    assert opt_be.has_best

    # Legal non-element-multiple byte-strided unaligned view via structured dtype (Codex P2)
    dt = np.dtype([("pad", "u1"), ("val", "<f8")], align=False)
    rec = np.zeros(4, dtype=dt)
    rec["val"] = [-1.0, -1.0, 1.0, 1.0]
    unaligned_lo = rec["val"][:2]
    unaligned_hi = rec["val"][2:]
    assert unaligned_lo.strides == (9,)
    opt_un = libga.LShade(lambda x: float(np.sum(x ** 2)), unaligned_lo, unaligned_hi, seed=7)
    opt_un.run(libga.Budget(20))
    assert opt_un.has_best

    # Fortran-order 2D coords for TSP
    rng = np.random.default_rng(9)
    coords_c = rng.uniform(0.0, 10.0, size=(12, 2))
    coords_f = np.asfortranarray(coords_c)
    assert coords_f.flags["F_CONTIGUOUS"] and not coords_f.flags["C_CONTIGUOUS"]

    s_c = libga.TspSolver(coords_c, seed=4)
    s_f = libga.TspSolver(coords_f, seed=4)
    s_c.run(libga.Budget(1000))
    s_f.run(libga.Budget(1000))
    assert s_c.best_score == s_f.best_score
    np.testing.assert_array_equal(s_c.best, s_f.best)

    # Fortran-order tell_batch in BatchBayesOpt
    bo = libga.BatchBayesOpt(None, [-1.0, -1.0], [1.0, 1.0], seed=8)
    X = bo.ask(4)
    X_f = np.asfortranarray(X)
    scores = np.array([float(np.sum(X[i] ** 2)) for i in range(4)])
    bo.tell_batch(X_f, scores)
    assert bo.evaluations == 4


def test_strict_dtype_bounds_overflow_and_maxsat_int64_precision():
    # Invalid bounds including NumPy bool ndarray & complex (Codex P1 #5)
    with pytest.raises(ValueError):
        libga.LShade(lambda x: 0.0, [], [])
    with pytest.raises(ValueError):
        libga.LShade(lambda x: 0.0, [0.0, 0.0], [1.0])
    with pytest.raises(ValueError):
        libga.LShade(lambda x: 0.0, [2.0], [1.0])
    with pytest.raises(ValueError):
        libga.LShade(lambda x: 0.0, [float("nan")], [1.0])
    with pytest.raises(ValueError):
        libga.LShade(lambda x: 0.0, [0.0], [float("inf")])
    with pytest.raises(ValueError):
        libga.LShade(lambda x: 0.0, [True, False], [1.0, 1.0])
    with pytest.raises(ValueError):
        libga.LShade(lambda x: 0.0, np.array([False, False], dtype=np.bool_), np.array([True, True], dtype=np.bool_))
    with pytest.raises(ValueError):
        libga.LShade(lambda x: 0.0, np.array([0.0 + 1j]), np.array([1.0 + 0j]))
    with pytest.raises(ValueError):
        libga.LShade(lambda x: 0.0, ["0.0"], ["1.0"])

    # Reject np.bool_ and np.complex128 callback return values & tell() scores (Codex P1 #5)
    o_bool = libga.BayesOpt(lambda x: np.bool_(True), [0.0, 0.0], [1.0, 1.0], seed=1)
    with pytest.raises(ValueError):
        o_bool.run(libga.Budget(3))

    o_cplx = libga.BayesOpt(lambda x: np.complex128(1.0 + 2.0j), [0.0, 0.0], [1.0, 1.0], seed=1)
    with pytest.raises(ValueError):
        o_cplx.run(libga.Budget(3))

    bo = libga.BatchBayesOpt(None, [0.0, 0.0], [1.0, 1.0], seed=1)
    tok, _ = bo.ask_async()
    with pytest.raises(ValueError):
        bo.try_tell(tok, np.bool_(True))
    with pytest.raises(ValueError):
        bo.try_tell(tok, np.complex128(1j))
    bo.cancel(tok)

    # Unsigned integer overflow rejected in MaxSAT literals & exact int64 > 2^53 preserved (Codex P1 #4)
    with pytest.raises(ValueError):
        libga.MaxSatSolver(2, [(1, np.array([np.uint64(2**64 - 1)], dtype=np.uint64))])

    big_w = np.int64((1 << 53) + 1)
    ms = libga.MaxSatSolver(1, [(big_w, [1])], seed=1)
    assert ms.is_exact_int
    assert ms.total_soft_weight_int == (1 << 53) + 1
    ms.run(libga.Budget(100))
    assert ms.best_score.soft_unsat_int == 0

    # Non-callable objective & wrong shapes
    with pytest.raises(ValueError):
        libga.LShade(123, [0.0], [1.0])
    opt_nan = libga.BayesOpt(lambda x: float("nan"), [0.0, 0.0], [1.0, 1.0], seed=1)
    with pytest.raises(ValueError):
        opt_nan.run(libga.Budget(5))
    c_bad = libga.ConstrainedBayesOpt(lambda x: (0.0, [0.0]), [0.0, 0.0], [1.0, 1.0], num_constraints=2, seed=1)
    with pytest.raises(ValueError):
        c_bad.run(libga.Budget(5))
    mo_bad = libga.SurrogateMoeaD(lambda x: [0.0, 0.0, 0.0], [0.0, 0.0], [1.0, 1.0], num_objectives=2, seed=1)
    with pytest.raises(ValueError):
        mo_bad.run(libga.Budget(5))
    qd_bad = libga.MapElites(lambda x: (0.0, [0.5]), [0.0, 0.0], [1.0, 1.0], descriptor_dim=2, seed=1)
    with pytest.raises(ValueError):
        qd_bad.run(libga.Budget(5))
    with pytest.raises(ValueError):
        libga.TspSolver(np.zeros((1, 2)))
    with pytest.raises(ValueError):
        libga.TspSolver(np.array([[0.0, 0.0], [float("nan"), 1.0]]))
    with pytest.raises(ValueError):
        libga.PfspSolver(np.array([[1.5, 2.0], [3.0, 4.0]]))
    with pytest.raises(ValueError):
        libga.GcpSolver(4, 3, [(0, 0)])
    with pytest.raises(ValueError):
        libga.GcpSolver(4, 3, [(-1, 2)])
    with pytest.raises(ValueError):
        libga.QapSolver(np.zeros((2, 3)), np.zeros((2, 3)))


def test_float_conversion_preserves_keyboard_interrupt_and_custom_errors():
    """Codex P1 #3: exceptions raised inside __float__() (incl. KeyboardInterrupt) must NOT be swallowed."""
    class InterruptingScalar:
        def __float__(self):
            raise KeyboardInterrupt("from __float__")

    opt = libga.BayesOpt(lambda x: InterruptingScalar(), [-1.0, -1.0], [1.0, 1.0], seed=1)
    with pytest.raises(KeyboardInterrupt, match="from __float__"):
        opt.run(libga.Budget(5))


def test_reentrancy_and_concurrent_shutdown_pool_blocked_fail_fast():
    """Codex P0 #1 + P1 #2: calling shutdown_pool()/run()/best from inside callback or another thread
    must fail fast with RuntimeError (never self-join/std::terminate or corrupt state)."""
    cfg = libga.BatchBayesOptConfig()
    cfg.batch_size = 4
    cfg.init_samples = 4

    holder = {}
    reentrant_errors = []

    def cb_reentrant(x: np.ndarray) -> float:
        try:
            holder["opt"].shutdown_pool()
        except RuntimeError as e:
            reentrant_errors.append(str(e))
        try:
            holder["opt"].run(libga.Budget(1))
        except RuntimeError as e:
            reentrant_errors.append(str(e))
        return float(np.sum(x ** 2))

    opt = libga.BatchBayesOpt(cb_reentrant, [-1.0, -1.0], [1.0, 1.0], seed=11, config=cfg)
    holder["opt"] = opt
    opt.run_parallel(libga.Budget(8), num_threads=4)
    assert len(reentrant_errors) >= 8
    assert opt.evaluations == 8

    # Concurrent external thread attempting shutdown_pool() and Budget reuse while run_parallel executes
    entered = threading.Event()
    release = threading.Event()

    def slow_cb(x: np.ndarray) -> float:
        entered.set()
        release.wait(timeout=2.0)
        return float(np.sum(x ** 2))

    opt2 = libga.BatchBayesOpt(slow_cb, [-1.0, -1.0], [1.0, 1.0], seed=12, config=cfg)
    bud = libga.Budget(4)

    def bg_run():
        opt2.run_parallel(bud, num_threads=2)

    t = threading.Thread(target=bg_run)
    t.start()
    assert entered.wait(timeout=2.0)
    with pytest.raises(RuntimeError, match="busy"):
        opt2.shutdown_pool()
    with pytest.raises(RuntimeError, match="busy"):
        _ = opt2.evaluations
    with pytest.raises(RuntimeError, match="in use"):
        _ = bud.work
    release.set()
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert opt2.evaluations == 4
    opt2.shutdown_pool()


def test_immutable_hashable_proposal_token():
    """Codex P2: ProposalToken must be immutable so dict/set hash invariants cannot be broken."""
    bo = libga.BatchBayesOpt(None, [-1.0, -1.0], [1.0, 1.0], seed=3)
    tok, _ = bo.ask_async()
    d = {tok: "job-0"}
    assert d[tok] == "job-0"
    with pytest.raises(AttributeError):
        tok.slot = 99
    with pytest.raises(AttributeError):
        tok.generation = 999
    bo.cancel(tok)


def test_callback_reference_cycle_collected_by_gc():
    """Codex P1 #6: owner -> BatchBayesOpt -> bound method -> owner cycle must be collected by gc.collect()."""
    class Owner:
        def __init__(self):
            cfg = libga.BatchBayesOptConfig()
            cfg.batch_size = 2
            cfg.init_samples = 2
            self.opt = libga.BatchBayesOpt(self.eval, [-1.0, -1.0], [1.0, 1.0], seed=7, config=cfg)
            self.opt.run_parallel(libga.Budget(4), num_threads=2)

        def eval(self, x: np.ndarray) -> float:
            return float(np.sum(x ** 2))

    owner = Owner()
    wr = weakref.ref(owner)
    assert owner.opt.has_active_pool
    del owner
    gc.collect()
    assert wr() is None, "Reference cycle through optimizer callback was not collected by GC!"


def test_exception_propagation_single_and_multithreaded():
    class BoomError(KeyError):
        pass

    o = libga.LShade(lambda x: (_ for _ in ()).throw(BoomError("single-boom")), [-1.0, -1.0], [1.0, 1.0], seed=1)
    with pytest.raises(BoomError, match="single-boom"):
        o.run(libga.Budget(10))

    class MultiBoom(RuntimeError):
        pass

    def always_boom(x: np.ndarray) -> float:
        time.sleep(0.005)
        raise MultiBoom("worker-boom")

    cfg = libga.BatchBayesOptConfig()
    cfg.batch_size = 4
    bo = libga.BatchBayesOpt(always_boom, [-1.0, -1.0], [1.0, 1.0], seed=2, config=cfg)
    with pytest.raises(MultiBoom, match="worker-boom"):
        bo.run_parallel(libga.Budget(8), num_threads=4)
    bo.shutdown_pool()


def test_gil_release_concurrency_tsp_and_batch_parallel():
    # 1. Pure-C++ TspSolver releases GIL: main Python thread increments counter while TSP runs in worker thread
    rng = np.random.default_rng(7)
    coords = rng.uniform(0.0, 1000.0, size=(200, 2))
    solver = libga.TspSolver(coords, seed=1)

    done = threading.Event()

    def run_tsp():
        solver.run(libga.Budget.from_seconds(0.15))
        done.set()

    t = threading.Thread(target=run_tsp)
    t.start()
    ticks = 0
    while not done.is_set():
        ticks += 1
        time.sleep(0.002)
    t.join()
    assert solver.has_best
    assert ticks >= 10, f"expected main thread progress while GIL released, got ticks={ticks}"

    # 2. BatchBayesOpt.run_parallel(threads=4) overlaps GIL-releasing sleep inside Python objective
    # Measure concurrency directly via atomic peak in-flight counter (not scheduler-sensitive wall-clock!)
    cfg = libga.BatchBayesOptConfig()
    cfg.batch_size = 4
    cfg.init_samples = 4
    lock = threading.Lock()
    state = {"cur": 0, "peak": 0}
    barrier = threading.Barrier(4, timeout=2.0)

    def concurrent_obj(x: np.ndarray) -> float:
        with lock:
            state["cur"] += 1
            state["peak"] = max(state["peak"], state["cur"])
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass
        with lock:
            state["cur"] -= 1
        return float(np.sum(x ** 2))

    bo = libga.BatchBayesOpt(concurrent_obj, [-1.0, -1.0], [1.0, 1.0], seed=5, config=cfg)
    bo.run_parallel(libga.Budget(4), num_threads=4)
    bo.shutdown_pool()
    assert bo.evaluations == 4
    assert state["peak"] == 4, f"expected 4 concurrent workers inside run_parallel, got peak={state['peak']}"


def test_timed_combinatorial_services_sigint():
    """Codex P2: timed combinatorial runs slice cooperatively to service Python signals (KeyboardInterrupt)."""
    if not hasattr(signal, "raise_signal"):
        pytest.skip("signal.raise_signal unavailable")
    rng = np.random.default_rng(11)
    coords = rng.uniform(0.0, 1000.0, size=(250, 2))
    solver = libga.TspSolver(coords, seed=1)

    def fire_sigint():
        time.sleep(0.06)
        signal.raise_signal(signal.SIGINT)

    t = threading.Thread(target=fire_sigint)
    t.start()
    t0 = time.perf_counter()
    with pytest.raises(KeyboardInterrupt):
        solver.run(libga.Budget.from_seconds(2.0))
    elapsed = time.perf_counter() - t0
    t.join()
    assert elapsed < 1.0, f"expected prompt KeyboardInterrupt during timed TSP, took {elapsed:.2f}s"
