import gc
import math
import time
import threading
import numpy as np
import pytest
import libga


def quad4(x: np.ndarray) -> float:
    return float(np.sum((x - 0.3) ** 2))


def test_batch_seq_vs_parallel_bit_exact_and_persistent_pool():
    lo = np.full(4, -2.0)
    hi = np.full(4, 2.0)
    cfg = libga.BatchBayesOptConfig()
    cfg.batch_size = 4
    cfg.init_samples = 12
    cfg.diversity_mode = libga.BatchDiversityMode.posterior_schur
    cfg.persistent_worker_pool = True

    o_seq = libga.BatchBayesOpt(quad4, lo, hi, seed=55, config=cfg)
    o_par = libga.BatchBayesOpt(quad4, lo, hi, seed=55, config=cfg)

    for _ in range(5):
        o_seq.run(libga.Budget(8))
        o_par.run_parallel(libga.Budget(8), num_threads=4)

    assert o_seq.evaluations == 40
    assert o_par.evaluations == 40
    assert o_seq.best_score == o_par.best_score
    np.testing.assert_array_equal(o_seq.best, o_par.best)
    assert o_par.pool_spawns == 1
    assert o_par.pool_reuses == 4
    assert o_par.has_active_pool
    assert o_par.pool_worker_count == 3

    o_par.shutdown_pool()
    assert not o_par.has_active_pool
    assert o_par.pool_worker_count == 0


def test_batch_sync_ask_tell_and_none_func():
    lo = np.full(3, -1.0)
    hi = np.full(3, 1.0)
    cfg = libga.BatchBayesOptConfig()
    cfg.batch_size = 4
    cfg.init_samples = 8

    # Ask/Tell-only instance with func=None
    opt = libga.BatchBayesOpt(None, lo, hi, seed=7, config=cfg)
    with pytest.raises(ValueError):
        opt.run(libga.Budget(4))
    with pytest.raises(ValueError):
        opt.run_parallel(libga.Budget(4), num_threads=2)

    # k=0 no-op preserves idle state
    empty_x = opt.ask(0)
    assert empty_x.shape == (0, 3)
    assert not opt.has_active_external

    # Full ask/tell_batch cycle
    for _ in range(4):
        X = opt.ask()
        assert X.shape == (4, 3)
        assert opt.has_active_external
        scores = np.array([quad4(X[i]) for i in range(4)], dtype=np.float64)
        opt.tell_batch(X, scores)
        assert not opt.has_active_external

    assert opt.evaluations == 16
    assert opt.external_observations == 16
    assert opt.has_best
    assert math.isclose(opt.best_score, quad4(opt.best), rel_tol=0.0, abs_tol=1e-15)

    # Partial ask + slot-by-slot tell + cancel_ask
    X = opt.ask(3)
    assert X.shape == (3, 3)
    # Wrong slot rejected without mutation
    with pytest.raises(ValueError):
        opt.tell(X[1], quad4(X[1]))
    opt.tell(X[0], quad4(X[0]))
    opt.cancel_ask()
    assert not opt.has_active_external
    assert opt.evaluations == 17


def test_batch_async_token_lifecycle_and_coord_ownership():
    lo = np.full(4, -2.0)
    hi = np.full(4, 2.0)
    cfg = libga.BatchBayesOptConfig()
    cfg.batch_size = 4
    cfg.max_in_flight = 4
    cfg.init_samples = 8
    cfg.diversity_mode = libga.BatchDiversityMode.posterior_schur

    opt1 = libga.BatchBayesOpt(None, lo, hi, seed=101, config=cfg)
    opt2 = libga.BatchBayesOpt(None, lo, hi, seed=101, config=cfg)
    assert opt1.instance_id != opt2.instance_id

    toks, X = opt1.ask_async_batch(4)
    assert len(toks) == 4 and X.shape == (4, 4)
    assert opt1.has_active_async and opt1.async_in_flight == 4

    # Copy active coords, then mutate our local array and verify optimizer state is unaffected
    c0 = opt1.active_token_coords(toks[0])
    assert c0 is not None
    np.testing.assert_array_equal(c0, X[0])
    c0_orig = c0.copy()
    c0[:] = 12345.0
    np.testing.assert_array_equal(opt1.active_token_coords(toks[0]), c0_orig)

    # Cross-instance token isolation
    assert opt2.token_state(toks[0]) == libga.AsyncTokenState.invalid
    with pytest.raises(ValueError):
        opt2.try_tell(toks[0], 1.0)

    # Out-of-order completion + cancellation + late reply handling
    assert opt1.try_tell(toks[2], quad4(X[2])) == libga.AsyncTellStatus.accepted
    assert opt1.token_state(toks[2]) == libga.AsyncTokenState.completed
    assert opt1.active_token_coords(toks[2]) is None
    assert opt1.try_tell(toks[2], 999.0) == libga.AsyncTellStatus.already_completed

    assert opt1.cancel(toks[1]) is True
    assert opt1.cancel(toks[1]) is False
    assert opt1.token_state(toks[1]) == libga.AsyncTokenState.cancelled

    # Strict tell() rejects cancelled token without mutation
    stale_before = opt1.async_stale_ignored
    with pytest.raises(ValueError):
        opt1.tell(toks[1], 1.0)
    assert opt1.async_stale_ignored == stale_before

    # Resilient try_tell() ignores late cancelled reply even during a sync ask() batch!
    opt1.tell(toks[0], quad4(X[0]))
    opt1.tell(toks[3], quad4(X[3]))
    assert not opt1.has_active_async

    X_sync = opt1.ask(2)
    assert opt1.has_active_external
    assert opt1.try_tell(toks[1], 1.0) == libga.AsyncTellStatus.cancelled
    assert opt1.async_stale_ignored == stale_before + 1
    opt1.cancel_ask()

    # Continue async into GP busy-Schur conditioning phase
    for _ in range(16):
        tok, x = opt1.ask_async()
        assert tok.valid() and x is not None
        assert opt1.try_tell(tok, quad4(x)) == libga.AsyncTellStatus.accepted

    # Issue 3 concurrent busy proposals and verify busy-Schur conditioning executed
    t_a, x_a = opt1.ask_async()
    t_b, x_b = opt1.ask_async()
    t_c, x_c = opt1.ask_async()
    assert opt1.async_in_flight == 3
    assert opt1.async_busy_conditionings >= 2
    assert opt1.busy_schur_updates_completed >= 2
    assert opt1.cancel_all_async() == 3
    assert opt1.async_in_flight == 0

    # Expired timed ask_async returns (invalid_token, None) cleanly
    expired = libga.Budget.from_seconds(0.0)
    time.sleep(0.002)
    tok_exp, x_exp = opt1.ask_async(expired)
    assert not tok_exp.valid()
    assert x_exp is None

    # Verify copied coords stay valid after optimizer destruction
    saved_coord = x_a.copy()
    del opt1, opt2
    gc.collect()
    np.testing.assert_array_equal(x_a, saved_coord)


def test_batch_parallel_exception_safety_and_recovery():
    lo = np.full(3, -1.0)
    hi = np.full(3, 1.0)
    cfg = libga.BatchBayesOptConfig()
    cfg.batch_size = 4
    cfg.init_samples = 8

    class CustomSimError(RuntimeError):
        pass

    lock = threading.Lock()
    state = {"calls": 0, "fail_once": True}

    def flaky_obj(x: np.ndarray) -> float:
        with lock:
            state["calls"] += 1
            n = state["calls"]
            should_fail = state["fail_once"] and n == 6
            if should_fail:
                state["fail_once"] = False
        if should_fail:
            raise CustomSimError("simulated worker boom #6")
        return float(np.sum(x ** 2))

    opt = libga.BatchBayesOpt(flaky_obj, lo, hi, seed=19, config=cfg)
    with pytest.raises(CustomSimError, match="simulated worker boom #6"):
        opt.run_parallel(libga.Budget(12), num_threads=4)

    assert opt.eval_failed == 1
    assert opt.eval_succeeded >= 4

    # Resume cleanly after worker exception — pool stays alive & reusable
    opt.run_parallel(libga.Budget(12), num_threads=4)
    assert opt.evaluations >= 12
    assert opt.has_best
    opt.shutdown_pool()
