# Libga V8.0b Qualification Report — Asynchronous Token Ask/Tell, Busy-Point Hallucination & Persistent Worker Pool

## 1. Provenance & Qualification Protocol

- **Baseline (pinned Git commit)**: `4c87f960ab144474514b8cbcf6631ab2d254bc85` (V8.0a `main`, headers SHA-256 `25477d957b294ce0...`)
- **Candidate (V8.0b)**: headers SHA-256 `cf81d858138bc9bf...`
- **Harness**: `benchmarks/v8_0b/qual.cpp` (SHA-256 `13dd4b828d52298f...`)
- **Distinct Executables**: baseline `5c3112f4aefc2867...` vs V8.0b `0145df786634770a...`
- **Toolchain / Platform**: `Apple clang version 21.0.0 (clang-2100.5.3.3)` on `Darwin arm64`
- **Verification**: every reported witness coordinate vector (`best_x`, `admissible_x`, `final_x`) is independently recomputed in pure Python (`< 1e-10` relative tolerance); all counters, timing sums, and aggregates are verified by `benchmarks/v8_0b/report.py --verify-git-ref --check --check-md` under both `python3` and `python3 -O`.

---

## 2. Persistent vs Ephemeral `BatchWorkerPool` (Paired AB/BA, Sliced `run_parallel`)

Measures wall-clock latency across sliced `run_parallel(Budget(slice_work), threads)` calls comparing the pinned V8.0a binary (`base`), V8.0b with `persistent_worker_pool = false` (`ephem`), and V8.0b with `persistent_worker_pool = true` (`pers`, default). Every single run is verified bit-for-bit identical in `best_score`, `best_x`, and `surrogate_queries` against V8.0a `4c87f96`.

| Benchmark | `q` | Threads | Slice | Total Evals | Delay (µs) | V8.0a Base (ms) | V8.0b Ephem (ms) | V8.0b Pers (ms) | Speedup vs V8.0a | Speedup vs Ephem | Post-Warmup Allocs | Bit-Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `hartmann6` | 4 | 4 | 4 | 120 | 0 | 4.038 | 3.721 | 2.370 | **1.70x** | 1.57x | 0 | YES |
| `hartmann6` | 4 | 4 | 4 | 120 | 100 | 6.915 | 7.715 | 5.828 | **1.19x** | 1.32x | 0 | YES |
| `hartmann6` | 8 | 8 | 8 | 128 | 0 | 3.112 | 3.097 | 1.753 | **1.77x** | 1.77x | 0 | YES |
| `hartmann6` | 8 | 8 | 8 | 128 | 100 | 5.543 | 5.547 | 4.136 | **1.34x** | 1.34x | 0 | YES |
| `ackley10` | 4 | 4 | 2 | 96 | 0 | 4.107 | 4.067 | 2.025 | **2.03x** | 2.01x | 0 | YES |

---

## 3. Real Multi-Threaded Bimodal Latency (1 ms Fast / 20 ms Slow, 25% Slow, 120 ms Equal Wall-Clock, 10 Seeds)

Compares synchronous barrier batching (`sync_prior`, `sync_schur`) against V8.0b asynchronous token Ask/Tell (`async_prior`, `async_schur`, and ablation `async_none`) on `W = q` real OS worker threads. All scores are strictly **deadline-admissible** (`finish_time <= deadline`; `dispatched_after_deadline == 0` across every run; actual worker start timestamps recorded separately in `results.json`).

| Benchmark | `q` | Mode | Med Admissible Evals | Med Worker Util | Med Admissible Score | Mean Min Busy Dist | Late Worker Starts | Throughput vs Sync |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `hartmann6` | 4 | `sync_prior` | 19.0 | 28.1% | -1.6170 | 0.6534 | 0 | - |
| `hartmann6` | 4 | `sync_schur` | 19.0 | 28.1% | -1.7639 | 0.3737 | 0 | - |
| `hartmann6` | 4 | `async_prior` | 67.0 | 90.6% | -3.0304 | 0.5106 | 0 | **3.53x** |
| `hartmann6` | 4 | `async_schur` | 66.5 | 90.1% | -3.0913 | 0.3766 | 0 | **3.50x** |
| `hartmann6` | 4 | `async_none` | 67.0 | 90.8% | -3.0927 | 0.3508 | 0 | - |
| `hartmann6` | 8 | `sync_prior` | 38.0 | 26.9% | -1.6236 | 0.5972 | 0 | - |
| `hartmann6` | 8 | `sync_schur` | 38.0 | 27.1% | -1.8892 | 0.2858 | 0 | - |
| `hartmann6` | 8 | `async_prior` | 135.0 | 87.1% | -3.1229 | 0.5249 | 0 | **3.55x** |
| `hartmann6` | 8 | `async_schur` | 133.5 | 86.6% | -3.1515 | 0.4244 | 0 | **3.51x** |
| `hartmann6` | 8 | `async_none` | 134.5 | 87.7% | -3.1634 | 0.3883 | 0 | - |
| `ackley10` | 4 | `sync_prior` | 19.0 | 28.2% | 8.3739 | 0.8473 | 0 | - |
| `ackley10` | 4 | `sync_schur` | 19.0 | 28.2% | 8.3990 | 0.4807 | 0 | - |
| `ackley10` | 4 | `async_prior` | 65.5 | 90.0% | 4.5937 | 0.5770 | 0 | **3.45x** |
| `ackley10` | 4 | `async_schur` | 64.5 | 89.4% | 4.2128 | 0.3492 | 0 | **3.39x** |
| `ackley10` | 4 | `async_none` | 67.0 | 91.1% | 3.6296 | 0.3574 | 0 | - |
| `ackley10` | 8 | `sync_prior` | 38.0 | 26.7% | 6.9753 | 0.8053 | 0 | - |
| `ackley10` | 8 | `sync_schur` | 38.0 | 26.9% | 6.2372 | 0.3539 | 0 | - |
| `ackley10` | 8 | `async_prior` | 130.5 | 86.7% | 3.4380 | 0.6611 | 0 | **3.43x** |
| `ackley10` | 8 | `async_schur` | 135.5 | 89.3% | 3.0837 | 0.4466 | 0 | **3.57x** |
| `ackley10` | 8 | `async_none` | 135.5 | 88.8% | 3.0539 | 0.4543 | 0 | - |

---

## 4. Zero-Jitter Discrete-Event Bimodal Ablation (120 Fixed Evals, 1 ms / 20 ms, 20 Seeds)

Isolates equal-evaluation solution quality, exact makespan reduction (`690.0 ms` exact total worker compute across all 120 evals), worker utilization, and busy-point diversity (`mean_min_busy_norm_dist`) without OS scheduling jitter.

| Benchmark | `q` | Mode | Med Best Score | Med Makespan (ms) | Sim Util | Mean Min Busy Dist | Makespan Speedup |
|---|---:|---|---:|---:|---:|---:|---:|
| `hartmann6` | 4 | `sync_prior` | -3.1464 | 600.0 | 28.7% | 0.5960 | - |
| `hartmann6` | 4 | `sync_schur` | -3.1332 | 600.0 | 28.7% | 0.4005 | - |
| `hartmann6` | 4 | `async_prior` | -3.1244 | 182.0 | 94.8% | 0.5153 | **3.30x** |
| `hartmann6` | 4 | `async_schur` | -3.1786 | 182.0 | 94.8% | 0.3290 | **3.30x** |
| `hartmann6` | 4 | `async_none` | -3.1553 | 182.0 | 94.8% | 0.3510 | - |
| `hartmann6` | 8 | `sync_prior` | -3.0570 | 300.0 | 28.7% | 0.6233 | - |
| `hartmann6` | 8 | `sync_schur` | -3.0557 | 300.0 | 28.7% | 0.5250 | - |
| `hartmann6` | 8 | `async_prior` | -3.1097 | 94.0 | 91.8% | 0.5691 | **3.19x** |
| `hartmann6` | 8 | `async_schur` | -3.0971 | 94.0 | 91.8% | 0.4315 | **3.19x** |
| `hartmann6` | 8 | `async_none` | -3.1508 | 94.0 | 91.8% | 0.3648 | - |
| `ackley10` | 4 | `sync_prior` | 3.6897 | 600.0 | 28.7% | 0.5418 | - |
| `ackley10` | 4 | `sync_schur` | 2.6675 | 600.0 | 28.7% | 0.3469 | - |
| `ackley10` | 4 | `async_prior` | 3.0052 | 182.0 | 94.8% | 0.4836 | **3.30x** |
| `ackley10` | 4 | `async_schur` | 3.3034 | 182.0 | 94.8% | 0.2907 | **3.30x** |
| `ackley10` | 4 | `async_none` | 2.5075 | 182.0 | 94.8% | 0.2982 | - |
| `ackley10` | 8 | `sync_prior` | 3.7343 | 300.0 | 28.7% | 0.7424 | - |
| `ackley10` | 8 | `sync_schur` | 4.1249 | 300.0 | 28.7% | 0.5074 | - |
| `ackley10` | 8 | `async_prior` | 3.7664 | 94.0 | 91.8% | 0.6861 | **3.19x** |
| `ackley10` | 8 | `async_schur` | 3.1557 | 94.0 | 91.8% | 0.3968 | **3.19x** |
| `ackley10` | 8 | `async_none` | 3.5569 | 94.0 | 91.8% | 0.3894 | - |
| `rosenbrock10` | 4 | `sync_prior` | 33.7330 | 600.0 | 28.7% | 0.5641 | - |
| `rosenbrock10` | 4 | `sync_schur` | 16.3805 | 600.0 | 28.7% | 0.3730 | - |
| `rosenbrock10` | 4 | `async_prior` | 19.3950 | 182.0 | 94.8% | 0.4717 | **3.30x** |
| `rosenbrock10` | 4 | `async_schur` | 17.8473 | 182.0 | 94.8% | 0.3412 | **3.30x** |
| `rosenbrock10` | 4 | `async_none` | 14.0018 | 182.0 | 94.8% | 0.3242 | - |
| `rosenbrock10` | 8 | `sync_prior` | 58.3088 | 300.0 | 28.7% | 0.7184 | - |
| `rosenbrock10` | 8 | `sync_schur` | 72.1713 | 300.0 | 28.7% | 0.5380 | - |
| `rosenbrock10` | 8 | `async_prior` | 56.5978 | 94.0 | 91.8% | 0.6799 | **3.19x** |
| `rosenbrock10` | 8 | `async_schur` | 68.3076 | 94.0 | 91.8% | 0.4357 | **3.19x** |
| `rosenbrock10` | 8 | `async_none` | 44.5448 | 94.0 | 91.8% | 0.3904 | - |

### Paired 20-Seed Equal-Eval W/T/L Breakdown (Async Diversity Ablation)

| Benchmark | `q` | `async_schur` vs `async_prior` | `async_schur` vs `async_none` | `async_prior` vs `async_none` |
|---|---:|:---:|:---:|:---:|
| `hartmann6` | 4 | 15W/0T/5L | 11W/0T/9L | 6W/0T/14L |
| `hartmann6` | 8 | 13W/0T/7L | 7W/0T/13L | 7W/0T/13L |
| `ackley10` | 4 | 8W/0T/12L | 8W/0T/12L | 8W/0T/12L |
| `ackley10` | 8 | 15W/0T/5L | 13W/0T/7L | 7W/0T/13L |
| `rosenbrock10` | 4 | 11W/0T/9L | 8W/0T/12L | 7W/0T/13L |
| `rosenbrock10` | 8 | 12W/0T/8L | 9W/0T/11L | 8W/0T/12L |
| **Pooled (120 paired runs)** | - | **74W/0T/46L** | **56W/0T/64L** | **43W/0T/77L** |

> Note: `BatchDiversityMode::prior_kernel` remains the default in `BatchBayesOptConfig`; `posterior_schur` is opt-in and provides exact Kriging-Believer Schur conditioning on both in-flight busy points and newly selected batch slots.

---

## 5. Warm-Screening Timed Busy-Point Cancellation Reactivity (Zero Refits, Zero Allocs)

| `M` (GP Fitted) | `B` (Busy) | Mode | Budget (ms) | Refits | Tiles Cancelled | Schur Cancels | Med Overshoot (ms) | Max Overshoot (ms) | Timed Allocs |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | 4 | `posterior_schur` | 0.10 | 0 | 3 | 0 | 0.002 | 0.003 | 0 |
| 64 | 16 | `posterior_schur` | 0.10 | 0 | 2 | 0 | 0.001 | 0.003 | 0 |
| 64 | 128 | `posterior_schur` | 0.35 | 0 | 0 | 3 | 0.001 | 0.002 | 0 |
| 64 | 128 | `posterior_schur` | 0.50 | 0 | 0 | 3 | 0.009 | 0.019 | 0 |
| 256 | 16 | `posterior_schur` | 0.10 | 0 | 3 | 0 | 0.006 | 0.006 | 0 |
| 256 | 16 | `posterior_schur` | 1.00 | 0 | 3 | 0 | 0.004 | 0.007 | 0 |
| 256 | 64 | `posterior_schur` | 1.00 | 0 | 3 | 0 | 0.002 | 0.005 | 0 |
| 512 | 16 | `posterior_schur` | 1.00 | 0 | 3 | 0 | 0.001 | 0.001 | 0 |
| 512 | 16 | `prior_kernel` | 1.00 | 0 | 3 | 0 | 0.002 | 0.005 | 0 |

---

## 6. Multi-Threaded Cancellation & Late-Reply Isolation Stress (5 Seeds × 60 Evals)

| `q` | Target Cancels/Seed | Total Cancellations | Late Replies Injected | Strict `tell()` Rejects | `try_tell()` Ignored | Med Best Score (Hartmann6) |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12 | 60 | 60 | 60 | 60 | -3.1305 |
| 8 | 12 | 60 | 60 | 60 | 60 | -2.9814 |

---

## 7. Scope & Documented Contracts

- **Async coordination threading**: `BatchBayesOpt` itself remains single-threaded on the coordinator side; worker threads execute `evaluate(x)` concurrently and hand `(ProposalToken, score)` back to the coordinator.
- **Bounded FIFO retirement ring**: active tokens are checked in O(1) and remain `AsyncTokenState::active` indefinitely; retired tokens are tracked in a 1,024-entry FIFO circular ring indexed by retirement sequence (so completing a long-running slow token never evicts recent retirements), giving exact `completed`/`cancelled` classification and forgery detection across all active and 1,024 most-recently retired tokens. Older evicted tokens still undergo structural monotonicity checks (`batch_id <= generation`, `(generation - 1) / max_in_flight < batch_id`, `generation - batch_id <= next_gen - next_batch_id`) before classifying as `AsyncTokenState::retired` (rejected by `tell()`, ignored by `try_tell()`).
- **Cooperative deadline contract**: timed `ask_async()` and `run_parallel()` remain cooperative (non-real-time under OS preemption).
