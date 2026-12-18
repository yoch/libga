import collections
import gc
import math
import signal
import struct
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


def test_c_contiguous_but_unaligned_views_all_four_conversion_paths():
    """R1-A01: C-contiguous views at +1..+7 byte offsets are NOT copied by np.ascontiguousarray()!
    Exercises all 4 buffer conversion paths (read_1d_f64, read_2d_f64, unsigned read_i32, signed read_i32)
    on C_CONTIGUOUS=True, ALIGNED=False views and checks bit-exact parity under UBSan."""
    for offset in (1, 3, 5, 7):
        # 1. Path 1: read_1d_f64 (bounds, BatchBayesOpt.tell, callback constraints/objectives)
        lo_vals = (-2.5, -1.5, -0.5)
        hi_vals = (2.5, 1.5, 0.5)
        buf_lo = bytearray(offset + 8 * len(lo_vals))
        buf_hi = bytearray(offset + 8 * len(hi_vals))
        struct.pack_into("<3d", buf_lo, offset, *lo_vals)
        struct.pack_into("<3d", buf_hi, offset, *hi_vals)
        u_lo = np.frombuffer(memoryview(buf_lo)[offset:], dtype=np.float64)
        u_hi = np.frombuffer(memoryview(buf_hi)[offset:], dtype=np.float64)
        assert u_lo.flags["C_CONTIGUOUS"] and not u_lo.flags["ALIGNED"]
        assert u_hi.flags["C_CONTIGUOUS"] and not u_hi.flags["ALIGNED"]

        def unaligned_cons_cb(x: np.ndarray):
            g_buf = bytearray(offset + 16)
            struct.pack_into("<2d", g_buf, offset, float(x[0] - 0.5), float(-x[1] - 0.5))
            g_view = np.frombuffer(memoryview(g_buf)[offset:], dtype=np.float64)
            assert g_view.flags["C_CONTIGUOUS"] and not g_view.flags["ALIGNED"]
            return float(np.sum(x ** 2)), g_view

        c_un = libga.ConstrainedLShade(unaligned_cons_cb, u_lo, u_hi, num_constraints=2, seed=17)
        c_al = libga.ConstrainedLShade(
            lambda x: (float(np.sum(x ** 2)), np.array([float(x[0] - 0.5), float(-x[1] - 0.5)])),
            np.array(lo_vals), np.array(hi_vals), num_constraints=2, seed=17,
        )
        c_un.run(libga.Budget(40))
        c_al.run(libga.Budget(40))
        assert c_un.best_score == c_al.best_score
        np.testing.assert_array_equal(c_un.best, c_al.best)

        # 2. Path 2: read_2d_f64 (TSP coords & BatchBayesOpt.tell_batch)
        coords_ref = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0], [0.0, 4.0]], dtype=np.float64)
        buf_2d = bytearray(offset + coords_ref.nbytes)
        buf_2d[offset:] = coords_ref.tobytes()
        u_coords = np.frombuffer(memoryview(buf_2d)[offset:], dtype=np.float64).reshape(4, 2)
        assert u_coords.flags["C_CONTIGUOUS"] and not u_coords.flags["ALIGNED"]
        tsp_un = libga.TspSolver(u_coords, seed=9)
        tsp_al = libga.TspSolver(coords_ref, seed=9)
        tsp_un.run(libga.Budget(400))
        tsp_al.run(libga.Budget(400))
        assert tsp_un.best_score == tsp_al.best_score
        np.testing.assert_array_equal(tsp_un.best, tsp_al.best)

        # 3. Path 3: read_i32_from_validated UNSIGNED (uint64 1D tour & 2D PFSP matrix)
        tour_u64_ref = np.array([0, 1, 2, 3], dtype=np.uint64)
        buf_u64 = bytearray(offset + tour_u64_ref.nbytes)
        buf_u64[offset:] = tour_u64_ref.tobytes()
        u_tour_u64 = np.frombuffer(memoryview(buf_u64)[offset:], dtype=np.uint64)
        assert u_tour_u64.flags["C_CONTIGUOUS"] and not u_tour_u64.flags["ALIGNED"]
        assert math.isclose(tsp_un.evaluate(u_tour_u64), 14.0, rel_tol=1e-12)

        pfsp_u64_ref = np.array([[5, 3, 7], [2, 8, 4], [6, 1, 9], [4, 5, 2]], dtype=np.uint64)
        buf_pfsp_u = bytearray(offset + pfsp_u64_ref.nbytes)
        buf_pfsp_u[offset:] = pfsp_u64_ref.tobytes()
        u_pfsp_u64 = np.frombuffer(memoryview(buf_pfsp_u)[offset:], dtype=np.uint64).reshape(4, 3)
        assert u_pfsp_u64.flags["C_CONTIGUOUS"] and not u_pfsp_u64.flags["ALIGNED"]
        pf_u = libga.PfspSolver(u_pfsp_u64, seed=5)
        pf_ref = libga.PfspSolver(pfsp_u64_ref.astype(np.int32), seed=5)
        pf_u.run(libga.Budget(300))
        pf_ref.run(libga.Budget(300))
        assert pf_u.best_score == pf_ref.best_score

        # Unsigned overflow check on C-contiguous unaligned uint64 view
        ov_u64 = np.array([0, (1 << 31)], dtype=np.uint64)
        buf_ov_u = bytearray(offset + ov_u64.nbytes)
        buf_ov_u[offset:] = ov_u64.tobytes()
        u_ov_u64 = np.frombuffer(memoryview(buf_ov_u)[offset:], dtype=np.uint64)
        assert u_ov_u64.flags["C_CONTIGUOUS"] and not u_ov_u64.flags["ALIGNED"]
        with pytest.raises(ValueError, match="overflows 32-bit signed int"):
            libga.MaxSatSolver(2, [(1, u_ov_u64)])

        # 4. Path 4: read_i32_from_validated SIGNED (int64 1D MaxSAT literals/tour & 2D GCP edges)
        lits_i64_ref = np.array([1, -2, 3], dtype=np.int64)
        buf_i64 = bytearray(offset + lits_i64_ref.nbytes)
        buf_i64[offset:] = lits_i64_ref.tobytes()
        u_lits_i64 = np.frombuffer(memoryview(buf_i64)[offset:], dtype=np.int64)
        assert u_lits_i64.flags["C_CONTIGUOUS"] and not u_lits_i64.flags["ALIGNED"]
        ms_un = libga.MaxSatSolver(3, [(None, u_lits_i64), (5, [1]), (2, [-3])], seed=3)
        ms_un.run(libga.Budget(200))
        assert ms_un.best_score.feasible()

        edges_i64_ref = np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int64)
        buf_ed_i = bytearray(offset + edges_i64_ref.nbytes)
        buf_ed_i[offset:] = edges_i64_ref.tobytes()
        u_edges_i64 = np.frombuffer(memoryview(buf_ed_i)[offset:], dtype=np.int64).reshape(3, 2)
        assert u_edges_i64.flags["C_CONTIGUOUS"] and not u_edges_i64.flags["ALIGNED"]
        gcp_un = libga.GcpSolver(3, 3, u_edges_i64, seed=4)
        gcp_un.run(libga.Budget(200))
        assert gcp_un.best_score == 0.0


def test_heterogeneous_sequences_strict_pre_coercion_validation():
    """R1-A04: Python sequences mixing int/float with bool/numpy.bool_ (or int with float on integer inputs)
    must be rejected BEFORE np.asarray() coerces booleans silently into numeric dtypes."""
    # 1D real bounds mixing int/float and bool / np.bool_
    with pytest.raises(ValueError, match="bool"):
        libga.LShade(lambda x: 0.0, [0, False], [1, 1])
    with pytest.raises(ValueError, match="bool"):
        libga.LShade(lambda x: 0.0, [0.0, 0.0], [1.0, True])
    with pytest.raises(ValueError, match="bool"):
        libga.LShade(lambda x: 0.0, [0.0, np.bool_(False)], [1.0, 1.0])
    with pytest.raises(ValueError, match="bool"):
        libga.LShade(lambda x: 0.0, collections.UserList([0.0, True]), [1.0, 1.0])

    # 2D real matrix mixing float and bool (e.g. TSP coords & BatchBayesOpt.tell_batch)
    with pytest.raises(ValueError, match="bool"):
        libga.TspSolver([[0.0, 0.0], [1.0, True], [2.0, 3.0]])
    with pytest.raises(ValueError, match="bool"):
        libga.TspSolver([np.array([0.0, 0.0]), np.array([True, False])])

    bo = libga.BatchBayesOpt(None, [-1.0, -1.0], [1.0, 1.0], seed=1)
    X = bo.ask(2)
    with pytest.raises(ValueError, match="bool"):
        bo.tell_batch([[float(X[0, 0]), True], [float(X[1, 0]), float(X[1, 1])]], [1.0, 2.0])
    with pytest.raises(ValueError, match="bool"):
        bo.tell_batch(X, [1.0, False])
    bo.cancel_ask()

    # 1D & 2D integer-only inputs mixing int with bool or float
    with pytest.raises(ValueError, match="bool"):
        libga.MaxSatSolver(2, [(1, [1, True])])
    with pytest.raises(ValueError, match="bool"):
        libga.MaxSatSolver(2, [(1, (1, np.bool_(False)))])
    with pytest.raises(ValueError, match="float"):
        libga.MaxSatSolver(2, [(1, [1, 2.0])])
    with pytest.raises(ValueError, match="bool"):
        libga.GcpSolver(4, 3, [(0, 1), (1, True)])
    with pytest.raises(ValueError, match="bool"):
        libga.PfspSolver([[1, 2], [3, False]])

    # Self-referential / over-nested Python list rejected cleanly without infinite recursion
    cyc = []
    cyc.append(cyc)
    with pytest.raises(ValueError):
        libga.LShade(lambda x: 0.0, cyc, [1.0])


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


def test_exact_int64_0d_numpy_arrays_scalars_and_domain_checks():
    """R1-A03: Python int, IntEnum, NumPy integer scalars, 0D NumPy integer arrays (aligned & unaligned),
    and PEP-357 __index__ objects must preserve exact 64-bit precision (> 2^53) and enforce domain checks
    before any floating-point conversion."""
    import enum

    exact_val = (1 << 53) + 1  # 9_007_199_254_740_993 (rounds to 2^53 if converted via IEEE-754 float64!)

    class WeightEnum(enum.IntEnum):
        BIG = exact_val

    class CustomIndexInt:
        def __init__(self, val: int):
            self._v = val

        def __index__(self) -> int:
            return self._v

    # Also build an unaligned 0D int64 ndarray view!
    buf0d = bytearray(9)
    struct.pack_into("<q", buf0d, 1, exact_val)
    unaligned_0d = np.frombuffer(memoryview(buf0d)[1:], dtype=np.int64).reshape(())
    assert not unaligned_0d.flags["ALIGNED"] and unaligned_0d.ndim == 0

    candidates = [
        exact_val,
        WeightEnum.BIG,
        np.int64(exact_val),
        np.uint64(exact_val),
        np.array(exact_val, dtype=np.int64),
        np.array(exact_val, dtype=np.uint64),
        unaligned_0d,
        CustomIndexInt(exact_val),
    ]
    for w in candidates:
        ms = libga.MaxSatSolver(2, [(w, [1]), (1, [-1])], seed=1)
        assert ms.is_exact_int, f"expected exact int mode for {type(w)}"
        assert ms.total_soft_weight_int == exact_val + 1, (
            f"precision lost for {type(w)}: got {ms.total_soft_weight_int}, expected {exact_val + 1}"
        )
        ms.run(libga.Budget(100))
        assert ms.best_score.soft_unsat_int == 1

    # Domain checks BEFORE float fallback: uint64 > INT64_MAX (including 0D array!) must raise OverflowError
    for ov in (1 << 63, np.uint64(1 << 63), np.array(1 << 63, dtype=np.uint64), CustomIndexInt(1 << 63)):
        with pytest.raises(OverflowError):
            libga.MaxSatSolver(1, [(ov, [1])])

    # Negative 0D int64 weight must raise ValueError (never fall through to float)
    for neg in (-1, np.int64(-1), np.array(-1, dtype=np.int64), CustomIndexInt(-1)):
        with pytest.raises(ValueError):
            libga.MaxSatSolver(1, [(neg, [1])])

    # 0D bool and >=1D weight arrays must raise ValueError
    with pytest.raises(ValueError):
        libga.MaxSatSolver(1, [(np.array(True), [1])])
    with pytest.raises(ValueError):
        libga.MaxSatSolver(1, [(np.array([1, 2], dtype=np.int64), [1])])

    # MaxSatSolver.from_maxcut accepts 0D integer arrays for vertices and 0D float/int arrays for weight
    mc = libga.MaxSatSolver.from_maxcut(
        3,
        [
            (np.array(0, dtype=np.int64), np.array(1, dtype=np.uint32), np.array(2.5, dtype=np.float64)),
            (CustomIndexInt(1), np.int32(2), np.array(1, dtype=np.int64)),
        ],
        seed=3,
    )
    mc.run(libga.Budget(200))
    assert mc.has_best

    # Custom __index__ KeyboardInterrupt preserved verbatim
    class InterruptingIndex:
        def __index__(self):
            raise KeyboardInterrupt("from __index__")

    with pytest.raises(KeyboardInterrupt, match="from __index__"):
        libga.MaxSatSolver(1, [(InterruptingIndex(), [1])])


def test_mutable_configs_snapshotted_under_gil_concurrent_and_reentrant():
    """R1-A02: Mutable Config objects (def_rw) passed to combinatorial (1-island and multi-island)
    and continuous solvers must be snapshotted by value under the GIL on entry, immune to
    reentrant input-conversion mutation and concurrent multi-threaded mutation during GIL release."""
    rng = np.random.default_rng(123)
    coords = rng.uniform(0.0, 100.0, size=(60, 2))

    # 1. Deterministic reentrant proof: input __array__() mutates passed configs AFTER __init__ entry!
    tsp_cfg = libga.TspConfig()
    tsp_cfg.neighbours = 16
    eng_cfg = libga.EngineConfig()
    eng_cfg.population = 12
    eng_cfg.tournament = 2

    class HostileCoords:
        def __array__(self, dtype=None):
            # Poison the caller's Python Config objects mid-construction (population=0 would throw if read later!)
            eng_cfg.population = 0
            eng_cfg.tournament = 0
            tsp_cfg.neighbours = -999
            return coords if dtype is None else coords.astype(dtype)

    ref_cfg_t = libga.TspConfig()
    ref_cfg_t.neighbours = 16
    ref_cfg_e = libga.EngineConfig()
    ref_cfg_e.population = 12
    ref_cfg_e.tournament = 2

    s_hostile = libga.TspSolver(HostileCoords(), seed=7, config=tsp_cfg, engine_config=eng_cfg, islands=3)
    s_ref = libga.TspSolver(coords, seed=7, config=ref_cfg_t, engine_config=ref_cfg_e, islands=3)
    s_hostile.run(libga.Budget(2000))
    s_ref.run(libga.Budget(2000))
    assert s_hostile.best_score == s_ref.best_score
    np.testing.assert_array_equal(s_hostile.best, s_ref.best)

    # Same deterministic reentrant proof for continuous DualEngineHolder config (LShadeConfig)
    ls_cfg = libga.LShadeConfig()
    ls_cfg.init_pop = 16
    ls_cfg.min_pop = 4

    class HostileBounds:
        def __array__(self, dtype=None):
            ls_cfg.init_pop = 0
            ls_cfg.min_pop = 9999
            arr = np.array([-2.0, -2.0, -2.0], dtype=np.float64)
            return arr if dtype is None else arr.astype(dtype)

    ls_ok = libga.LShade(lambda x: float(np.sum(x ** 2)), HostileBounds(), [2.0, 2.0, 2.0], seed=5, config=ls_cfg)
    ls_ok.run(libga.Budget(32))
    assert ls_ok.has_best

    # 2. Multi-threaded concurrent stress across ALL combinatorial solvers (single-island & 3-island)
    depot = np.array([50.0, 50.0, 0.0, 0.0, 500.0, 0.0])
    vrp_cust = np.column_stack([
        rng.uniform(10.0, 90.0, size=18),
        rng.uniform(10.0, 90.0, size=18),
        np.full(18, 5.0),
        np.zeros(18),
        np.full(18, 400.0),
        np.full(18, 2.0),
    ])
    cvrp_cust = vrp_cust[:, :3].copy()
    pfsp_mat = rng.integers(1, 20, size=(14, 4), dtype=np.int32)
    gcp_edges = [(i, (i + 1) % 12) for i in range(12)]
    qap_f = rng.uniform(0.0, 5.0, size=(8, 8))
    qap_d = rng.uniform(0.0, 5.0, size=(8, 8))
    ms_clauses = [(None, [1, 2]), (3, [-1, 3]), (5, [2, -3, 4])]
    mc_edges = [(0, 1, 1.0), (1, 2, 2.0), (2, 3, 1.5), (3, 0, 1.0)]

    shared_eng = libga.EngineConfig()
    shared_eng.population = 10
    shared_tsp = libga.TspConfig()
    shared_vrp = libga.VrptwConfig()
    shared_cvrp = libga.CvrpConfig()
    shared_pfsp = libga.PfspConfig()
    shared_gcp = libga.GcpConfig()
    shared_qap = libga.QapConfig()
    shared_ms = libga.MaxSatConfig()

    stop_ev = threading.Event()
    errors = []

    def fixed_mutator():
        k = 0
        while not stop_ev.is_set():
            k += 1
            shared_eng.population = 8 + (k % 6)
            shared_eng.stagnation = 50 + (k % 40)
            shared_tsp.neighbours = 8 + (k % 12)
            shared_tsp.lk_depth = 2 + (k % 3)
            shared_vrp.neighbours = 6 + (k % 8)
            shared_cvrp.neighbours = 6 + (k % 8)
            shared_pfsp.ig_destruction = 2 + (k % 3)
            shared_gcp.tabu_steps = 16 + (k % 16)
            shared_qap.tabu_steps = 12 + (k % 12)
            shared_ms.max_flips = 32 + (k % 32)

    def builder_worker(tid: int):
        try:
            for it in range(6):
                n_isl = 3 if (it % 2 == 1) else 1
                sd = 100 * tid + it + 1
                for s in (
                    libga.TspSolver(coords, seed=sd, config=shared_tsp, engine_config=shared_eng, islands=n_isl),
                    libga.VrpTwSolver(depot, vrp_cust, 30, seed=sd, config=shared_vrp, engine_config=shared_eng, islands=n_isl),
                    libga.CvrpSolver(50.0, 50.0, cvrp_cust, 30, seed=sd, config=shared_cvrp, engine_config=shared_eng, islands=n_isl),
                    libga.PfspSolver(pfsp_mat, seed=sd, config=shared_pfsp, engine_config=shared_eng, islands=n_isl),
                    libga.GcpSolver(12, 3, gcp_edges, seed=sd, config=shared_gcp, engine_config=shared_eng, islands=n_isl),
                    libga.QapSolver(qap_f, qap_d, seed=sd, config=shared_qap, engine_config=shared_eng, islands=n_isl),
                    libga.MaxSatSolver(4, ms_clauses, seed=sd, config=shared_ms, engine_config=shared_eng, islands=n_isl),
                    libga.MaxSatSolver.from_maxcut(4, mc_edges, seed=sd, config=shared_ms, engine_config=shared_eng, islands=n_isl),
                ):
                    s.run(libga.Budget(250))
                    assert s.has_best
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    mut_threads = [threading.Thread(target=fixed_mutator) for _ in range(2)]
    work_threads = [threading.Thread(target=builder_worker, args=(i,)) for i in range(3)]
    for t in mut_threads + work_threads:
        t.start()
    for t in work_threads:
        t.join(timeout=15.0)
        assert not t.is_alive()
    stop_ev.set()
    for t in mut_threads:
        t.join(timeout=5.0)
    assert not errors, f"Concurrent config mutation errors: {errors}"


def test_compiled_extension_embedded_source_provenance():
    """R1-B03: Compiled _libga binary must embed 64-hex SHA-256 digests of include/ and python/+pyproject.toml
    both via __build_info__ attributes and as an inspectable .rodata stamp inside the shared library."""
    import hashlib
    from pathlib import Path
    import libga._libga as _ext

    bi = libga.__build_info__
    assert isinstance(bi, dict)
    for k in ("headers_digest", "python_bindings_digest", "source_tree_digest"):
        val = bi[k]
        assert isinstance(val, str) and len(val) == 64
        assert all(c in "0123456789abcdef" for c in val), f"non-hex digest {k}={val!r}"

    assert libga.__headers_digest__ == bi["headers_digest"]
    assert libga.__python_bindings_digest__ == bi["python_bindings_digest"]
    assert libga.__source_tree_digest__ == bi["source_tree_digest"]
    exp_tree = hashlib.sha256(f"{bi['headers_digest']}:{bi['python_bindings_digest']}".encode("ascii")).hexdigest()
    assert bi["source_tree_digest"] == exp_tree

    # Verify the .rodata stamp is physically present inside the loaded shared library binary on disk
    ext_bytes = Path(_ext.__file__).read_bytes()
    stamp = f"LIBGA_V8_1_SOURCE_STAMP:{bi['headers_digest']}:{bi['python_bindings_digest']}:{bi['source_tree_digest']}"
    assert bi["source_stamp"] == stamp
    assert stamp.encode("ascii") in ext_bytes

    # When running from a source tree / unpacked sdist containing include/ and pyproject.toml, verify live match!
    root = Path(__file__).resolve().parents[2]
    if (root / "include/ga/core.hpp").is_file() and (root / "pyproject.toml").is_file():
        h_hdr = hashlib.sha256()
        for p in sorted(x for x in (root / "include").rglob("*.hpp") if x.is_file()):
            h_hdr.update(p.relative_to(root).as_posix().encode("utf-8") + b"\0" + p.read_bytes() + b"\0")
        assert bi["headers_digest"] == h_hdr.hexdigest()

        h_py = hashlib.sha256()
        py_files = [root / "pyproject.toml"]
        py_dir = root / "python"
        for pat in ("CMakeLists.txt", "src/*.hpp", "src/*.cpp", "libga/*.py", "libga/py.typed"):
            py_files.extend(sorted(py_dir.glob(pat)))
        for p in sorted({x for x in py_files if x.is_file()}):
            h_py.update(p.relative_to(root).as_posix().encode("utf-8") + b"\0" + p.read_bytes() + b"\0")
        assert bi["python_bindings_digest"] == h_py.hexdigest()
