# Libga V8.0b Qualification Report — Asynchronous Token Ask/Tell, Busy-Point Hallucination & Persistent Worker Pool

## 1. Provenance, Authenticity & Qualification Gates

- **Baseline (pinned Git commit)**: `4c87f960ab144474514b8cbcf6631ab2d254bc85` (V8.0a `main`, headers SHA-256 `25477d957b294ce0...`)
- **Candidate (V8.0b)**: headers SHA-256 `a581db99ee451ce3...`
- **Harness**: `benchmarks/v8_0b/qual.cpp` (SHA-256 `2bf5729763f0e60c...`)
- **Distinct Executables**: baseline `b153025c282a022f...` vs V8.0b `a91690bab6bfb12f...`
- **Toolchain / Platform**: `Apple clang version 21.0.0 (clang-2100.5.3.3)` on `Darwin arm64`
- **Qualification Gates**: `ALL PASS (0 failures)` — separated explicitly from internal authenticity verification (`verify_results` accepts authentic unfavorable outcomes while rejecting tampering, physical violations, and trace inconsistencies).
- **Event-Trace Verification**: every real multi-threaded run records a per-job event trace `[seq, is_slow, assigned_ms, enqueue_ms, start_ms, finish_ms, recv_ms, commit_ms, score, cancelled, x]` reconstructed independently in pure Python (coordinate bounds, objective score recomputation, exact latency profile including `spatial_x0_1_20` from `x[0]`, `enqueue <= start <= finish <= recv <= commit`, per-job latency lower bounds, sweep-line `max_concurrency <= W`, windowed `[0, T]` and full-drain utilization `<= 1.0 + 1e-4`, 3-level admissibility with witness-in-events identity, and token conservation).

---

## 2. Persistent vs Ephemeral vs Sequential `BatchWorkerPool` (Ordered Commit Parity & Lifecycle Timings)

Compares sequential `run()` (`seq`), pinned V8.0a (`base`), V8.0b ephemeral (`ephem`), and V8.0b persistent (`pers`, default) in balanced AB/BA order across 5 seeds. Across V8.0b (`seq`, `ephem`, `pers`), exact per-commit logical order parity is verified directly inside `commit_sample_validated()` via `commit_order_fp` (hashing commit index, coordinates, score, and post-commit incumbent for every observation); pinned V8.0a (`base`) is compared via order-independent coordinate/score multisets (`x_xor/sum`, `y_xor/sum`), per-slice commit counts (`slice_commit_count_fp`), slice-boundary incumbents, `surrogate_queries`, `best_score`, and `best_x`. Lifecycle totals explicitly include construction (`build_ms`), first slice (`first_call_ms`), reused slices (`post_warmup_ms`), and teardown (`shutdown_ms`).

| Case | `q` | Threads | Slice / Total | Delay (µs) | Base Life (ms) | Ephem Life (ms) | Pers Life (ms) | Pers 1st / Reuse / Shutdown (ms) | Search Speedup | Life Speedup vs Base | Post-Warmup Allocs | Ordered / Base Parity |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|:---:|
| `single_call_4` | 4 | 4 | 4/4 | 0 | 0.083 | 0.090 | 0.089 | 0.04 / 0.00 / 0.03 | 1.46x | **0.93x** | 0 | YES / YES |
| `two_calls_8` | 4 | 4 | 4/8 | 0 | 0.139 | 0.137 | 0.098 | 0.04 / 0.01 / 0.03 | 2.29x | **1.42x** | 0 | YES / YES |
| `single_large_120` | 4 | 4 | 120/120 | 0 | 2.236 | 2.266 | 2.221 | 2.18 / 0.00 / 0.02 | 1.02x | **1.01x** | 0 | YES / YES |
| `sliced_30x4_0us` | 4 | 4 | 4/120 | 0 | 3.548 | 3.521 | 2.218 | 0.04 / 2.14 / 0.03 | 1.62x | **1.60x** | 0 | YES / YES |
| `sliced_30x4_100us` | 4 | 4 | 4/120 | 100 | 6.727 | 6.668 | 5.359 | 0.15 / 5.17 / 0.03 | 1.26x | **1.26x** | 0 | YES / YES |
| `sliced_16x8_0us` | 8 | 8 | 8/128 | 0 | 3.289 | 3.308 | 1.961 | 0.08 / 1.79 / 0.06 | 1.75x | **1.68x** | 0 | YES / YES |
| `sliced_16x8_100us` | 8 | 8 | 8/128 | 100 | 4.823 | 4.840 | 3.558 | 0.19 / 3.29 / 0.06 | 1.38x | **1.36x** | 0 | YES / YES |
| `sliced_48x2_10d` | 4 | 4 | 2/96 | 0 | 3.997 | 4.006 | 1.965 | 0.04 / 1.88 / 0.02 | 2.07x | **2.03x** | 0 | YES / YES |
| `variable_width_4_2` | 4 | 4<->2 | 4/64 | 0 | 1.259 | 1.245 | 0.844 | 0.04 / 0.77 / 0.02 | 1.53x | **1.49x** | 21 | YES / YES |

> Break-even summary: a single `run_parallel()` call (`single_call_4` / `single_large_120`) pays the full pool creation + teardown cost with zero reuse (`~1.0x` lifecycle), whereas >= 2 sliced calls already amortize spawns and high-slice workloads (`sliced_30x4_0us`, `sliced_48x2_10d`) achieve substantial full-lifecycle speedups with `0` post-warmup heap allocations.

---

## 3. Real Multi-Threaded Bimodal Latency (1 ms / 20 ms, 25% Slow, 120 ms, 10 Seeds)

Uses non-tautological mutex-guarded enqueue timestamps (`dispatch_delay_probe` with 15 ms injected delay detected `1` late enqueues, proving the check is live). Reports BOTH **physically deadline-admissible** (`finish <= T`) and **optimizer-committed admissible** (`commit <= T`) incumbents, plus windowed `[0, T]` vs full-drain worker utilization.

| Benchmark | `q` | Mode | Med Done <= T | Med Commit <= T | Win [0,T] Util | Full-Drain Util | Med Phys Adm Score | Med Commit Adm Score | Mean Busy Dist | Throughput vs Sync |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hartmann6` | 4 | `sync_prior` | 19.0 | 16.0 | 28.5% | 28.1% | -1.6170 | -0.8795 | 0.6534 | - |
| `hartmann6` | 4 | `sync_schur` | 19.0 | 16.0 | 28.5% | 28.2% | -1.9240 | -1.3836 | 0.3630 | - |
| `hartmann6` | 4 | `async_prior` | 68.0 | 68.0 | 99.2% | 92.3% | -3.0430 | -3.0430 | 0.5102 | **3.58x** |
| `hartmann6` | 4 | `async_schur` | 65.5 | 65.5 | 99.2% | 92.2% | -3.0316 | -3.0316 | 0.3603 | **3.45x** |
| `hartmann6` | 4 | `async_none` | 67.5 | 67.5 | 99.4% | 93.5% | -3.1543 | -3.1543 | 0.3676 | - |
| `hartmann6` | 8 | `sync_prior` | 38.0 | 32.0 | 27.6% | 27.2% | -1.6236 | -1.2629 | 0.5972 | - |
| `hartmann6` | 8 | `sync_schur` | 38.0 | 32.0 | 27.3% | 26.9% | -1.8892 | -1.5221 | 0.2858 | - |
| `hartmann6` | 8 | `async_prior` | 130.0 | 129.0 | 96.0% | 87.3% | -3.1342 | -3.1342 | 0.5388 | **3.42x** |
| `hartmann6` | 8 | `async_schur` | 129.5 | 129.0 | 94.7% | 86.6% | -3.1527 | -3.1527 | 0.4419 | **3.41x** |
| `hartmann6` | 8 | `async_none` | 132.0 | 132.0 | 96.4% | 88.6% | -3.0870 | -3.0870 | 0.3630 | - |
| `ackley10` | 4 | `sync_prior` | 19.0 | 16.0 | 28.4% | 28.2% | 8.3739 | 8.7944 | 0.8473 | - |
| `ackley10` | 4 | `sync_schur` | 19.0 | 16.0 | 28.5% | 28.4% | 8.3254 | 8.6976 | 0.4836 | - |
| `ackley10` | 4 | `async_prior` | 67.5 | 67.5 | 99.1% | 91.7% | 4.4002 | 4.4002 | 0.5718 | **3.55x** |
| `ackley10` | 4 | `async_schur` | 66.0 | 66.0 | 98.9% | 91.8% | 4.4208 | 4.4208 | 0.4242 | **3.47x** |
| `ackley10` | 4 | `async_none` | 66.5 | 66.5 | 99.2% | 92.8% | 4.2297 | 4.2297 | 0.3734 | - |
| `ackley10` | 8 | `sync_prior` | 38.0 | 32.0 | 26.6% | 26.3% | 6.6245 | 7.4986 | 0.8032 | - |
| `ackley10` | 8 | `sync_schur` | 38.0 | 32.0 | 27.2% | 26.7% | 6.2372 | 6.7759 | 0.3539 | - |
| `ackley10` | 8 | `async_prior` | 137.5 | 137.5 | 97.9% | 88.4% | 3.4375 | 3.4375 | 0.6645 | **3.62x** |
| `ackley10` | 8 | `async_schur` | 136.0 | 136.0 | 97.4% | 88.9% | 3.1223 | 3.1223 | 0.4815 | **3.58x** |
| `ackley10` | 8 | `async_none` | 139.0 | 139.0 | 98.4% | 91.1% | 2.4855 | 2.4855 | 0.4370 | - |

### 3b. Timed-Ask Cooperative Acquisition (`Budget` Passed to `ask()` / `ask_async()`, 5 Seeds)

| Benchmark | `q` | Mode | Med Done <= T | Med Commit <= T | Med Acq Time (ms) | Med Abandoned Acq (ms) | Max Coord Overshoot (ms) | Pre-Dispatch Abandoned | Med Commit Adm Score |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `hartmann6` | 4 | `sync_prior` | 19.0 | 16.0 | 0.11 | 0.000 | 0.000 | 0 | -0.9375 |
| `hartmann6` | 4 | `sync_schur` | 19.0 | 16.0 | 0.13 | 0.000 | 0.000 | 0 | -1.5424 |
| `hartmann6` | 4 | `async_prior` | 67.0 | 67.0 | 3.41 | 0.000 | 0.000 | 0 | -3.1089 |
| `hartmann6` | 4 | `async_schur` | 68.0 | 68.0 | 3.45 | 0.000 | 0.001 | 0 | -2.9896 |
| `ackley10` | 8 | `sync_prior` | 38.0 | 32.0 | 0.22 | 0.000 | 0.000 | 0 | 7.2685 |
| `ackley10` | 8 | `sync_schur` | 38.0 | 32.0 | 0.25 | 0.000 | 0.000 | 0 | 6.2654 |
| `ackley10` | 8 | `async_prior` | 138.0 | 138.0 | 14.34 | 0.000 | 0.003 | 0 | 3.2221 |
| `ackley10` | 8 | `async_schur` | 137.0 | 137.0 | 18.06 | 0.157 | 0.023 | 0 | 3.1359 |

### 3c. Latency Regime Controls (`hartmann6`, `q=4`, Timed-Ask, 5 Seeds)

Shows where async helps (skewed/bimodal/long-tail/spatial latencies), where it is neutral (`constant_5ms`), and where acquisition overhead dominates (`cheap_50us`).

| Latency Profile | Budget (ms) | `sync_prior` Done<=T | `async_prior` Done<=T | `async_schur` Done<=T | `async_prior` vs Sync | `async_schur` vs Sync | `async_prior` Win Util |
|---|---:|---:|---:|---:|---:|---:|---:|
| `constant_5ms` | 120 | 64.0 | 72.0 | 71.0 | 1.12x | 1.11x | 98.5% |
| `bimodal_prng_5_1_20` | 120 | 75.0 | 180.0 | 185.0 | 2.40x | 2.47x | 92.9% |
| `bimodal_prng_25_1_5` | 120 | 94.0 | 189.0 | 184.0 | 2.01x | 1.96x | 90.8% |
| `bimodal_prng_50_1_20` | 120 | 18.0 | 33.0 | 33.0 | 1.83x | 1.83x | 99.5% |
| `longtail_1_40` | 120 | 49.0 | 134.0 | 134.0 | 2.73x | 2.73x | 96.4% |
| `spatial_x0_1_20` | 120 | 51.0 | 132.0 | 154.0 | 2.59x | 3.02x | 96.9% |
| `cheap_50us` | 60 | 544.0 | 255.0 | 255.0 | 0.47x | 0.47x | 5.3% |

---

## 4. Zero-Overhead Scheduling Model (120 Fixed Evals, 1 ms / 20 ms, 20 Seeds)

Deterministic zero-overhead scheduling model isolating equal-evaluation quality and theoretical barrier-free makespan (`690.0 ms` exact total worker compute, zero acquisition/coordination cost — NOT a wall-clock measurement). Per-cell statistics report paired W/T/L, normalized median paired difference (negative favors first mode), 2,000-resample bootstrap 95% CI, and severe regression rate (`> 0.5 * scale`); 6 cells × 20 seeds are NOT treated as 120 independent experiments.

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

### 4b. Per-Cell Paired Diversity Statistics (20 Seeds, Normalized Diff & Bootstrap 95% CI)

| Benchmark | `q` | `async_schur` vs `async_prior` (W/T/L, Norm Med [95% CI], SevReg) | `async_schur` vs `async_none` (W/T/L, Norm Med [95% CI], SevReg) | `async_prior` vs `async_none` (W/T/L, Norm Med [95% CI], SevReg) |
|---|---:|---|---|---|
| `hartmann6` | 4 | 15W/0T/5L, -0.139 [-0.624, -0.050], 20% | 11W/0T/9L, -0.021 [-0.172, +0.156], 20% | 6W/0T/14L, +0.235 [-0.057, +0.885], 40% |
| `hartmann6` | 8 | 13W/0T/7L, -0.161 [-0.409, +0.240], 20% | 7W/0T/13L, +0.022 [-0.054, +0.395], 25% | 7W/0T/13L, +0.163 [-0.109, +0.593], 35% |
| `ackley10` | 4 | 8W/0T/12L, +0.279 [-0.373, +1.042], 40% | 8W/0T/12L, +0.816 [-0.825, +1.205], 55% | 8W/0T/12L, +0.359 [-0.161, +0.942], 50% |
| `ackley10` | 8 | 15W/0T/5L, -0.484 [-1.051, -0.070], 5% | 13W/0T/7L, -0.739 [-1.104, +0.422], 25% | 7W/0T/13L, +0.291 [-0.287, +1.590], 45% |
| `rosenbrock10` | 4 | 11W/0T/9L, -0.080 [-0.344, +0.709], 35% | 8W/0T/12L, +0.111 [-0.337, +0.957], 30% | 7W/0T/13L, +0.171 [-0.061, +0.345], 15% |
| `rosenbrock10` | 8 | 12W/0T/8L, -0.818 [-1.233, +1.303], 40% | 9W/0T/11L, +0.059 [-0.288, +0.565], 35% | 8W/0T/12L, +0.215 [-0.209, +0.480], 25% |

### 4c. `q = 1` Sync vs Async Control (EI/LCB `batches_completed` Alignment Factor, 5 Seeds)

Sync `ask()/tell_batch()` increments `batches_completed` during LHS batches while async only counts non-LHS windows. Because EI/LCB alternates on `(batches_completed & 3) != 3`, `init_samples % 4 == 0` yields **bit-identical** trajectories at `q = 1`, whereas `init_samples % 4 != 0` shifts the post-LHS EI/LCB phase independently of scheduling.

| Benchmark | `init_samples` | `init % 4 == 0` | Sync `batches_completed` | Async `batches_completed` | Bit-Identical Seeds |
|---|---:|:---:|---:|---:|:---:|
| `hartmann6` | 8 | YES | 60 | 52 | 5/5 |
| `hartmann6` | 10 | NO | 60 | 50 | 0/5 |
| `ackley10` | 8 | YES | 60 | 52 | 5/5 |
| `ackley10` | 10 | NO | 60 | 50 | 0/5 |

---

## 5. Warm-Screening Timed Busy Cancellation (Combined Large Limits & Targeted Phase Gates)

Verifies zero GP refits, zero timed heap allocations, full raw-archive + active-token-coordinate preservation on abort (`preserved_data_fingerprint`), and explicit per-cell phase cancellation gates (`target_phase`: `tile_cancel`, `screening_cancel`, `factor_cancel`, `projection_cancel`) up to `M=2048, B=255, C=4096`. Deterministic `M=2048, B=64` mid-row `busy_factor` and mid-projection `busy_proj` internal loop cancellations are additionally verified via `BasicBudget<StepClock>` in `tests/audit_test.cpp`.

| `M` | `B` | `C` | Mode | Budget (ms) | Target Phase | Busy-Schur Started | Tiles / BScr / BFac / BProj / Slot Cancels | Med Overshoot (ms) | Max Overshoot (ms) | Data Preserved |
|---:|---:|---:|---|---:|---|---:|:---:|---:|---:|:---:|
| 64 | 4 | 256 | `posterior_schur` | 0.10 | `tile_cancel` | 0 | 3/0/0/0/0 | 0.001 | 0.003 | YES |
| 64 | 16 | 256 | `posterior_schur` | 0.10 | `tile_cancel` | 0 | 3/0/0/0/0 | 0.001 | 0.002 | YES |
| 64 | 128 | 256 | `posterior_schur` | 0.50 | `factor_cancel` | 3 | 0/0/3/0/0 | 0.000 | 0.001 | YES |
| 64 | 255 | 256 | `posterior_schur` | 1.00 | `factor_cancel` | 3 | 0/0/3/0/0 | 0.001 | 0.001 | YES |
| 64 | 255 | 256 | `prior_kernel` | 1.00 | - | 0 | 0/0/0/0/0 | 0.000 | 0.000 | YES |
| 256 | 64 | 256 | `posterior_schur` | 1.00 | `tile_cancel` | 0 | 3/0/0/0/0 | 0.001 | 0.006 | YES |
| 256 | 255 | 256 | `posterior_schur` | 1.30 | `screening_cancel` | 0 | 3/3/0/0/0 | 0.006 | 0.007 | YES |
| 256 | 64 | 256 | `posterior_schur` | 2.00 | `projection_cancel` | 3 | 0/0/0/3/0 | 0.000 | 0.000 | YES |
| 512 | 16 | 256 | `posterior_schur` | 1.00 | `tile_cancel` | 0 | 3/0/0/0/0 | 0.002 | 0.005 | YES |
| 512 | 16 | 256 | `prior_kernel` | 1.00 | `tile_cancel` | 0 | 3/0/0/0/0 | 0.001 | 0.004 | YES |
| 1024 | 64 | 256 | `posterior_schur` | 1.00 | `tile_cancel` | 0 | 3/0/0/0/0 | 0.001 | 0.004 | YES |
| 2048 | 128 | 256 | `posterior_schur` | 1.00 | `tile_cancel` | 0 | 3/0/0/0/0 | 0.012 | 0.014 | YES |
| 2048 | 255 | 256 | `posterior_schur` | 5.00 | `tile_cancel` | 0 | 3/0/0/0/0 | 0.005 | 0.006 | YES |
| 64 | 32 | 4096 | `posterior_schur` | 1.00 | `tile_cancel` | 0 | 3/0/0/0/0 | 0.001 | 0.002 | YES |
| 64 | 32 | 4096 | `prior_kernel` | 1.00 | `tile_cancel` | 0 | 3/0/0/0/0 | 0.005 | 0.005 | YES |

### 5b. High-Concurrency Coordination Cost & `prior_kernel` Saturation (`M=64, C=256, d=6`)

| `B` (Busy) | Mode | Med `ask_async` (ms) | Proposals / sec | Est Buffer (KiB) | Mean Busy Dist | Prior Saturations | Hot-Loop Allocs |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `prior_kernel` | 0.0955 | 10466.6 | 61.8 | 0.2092 | 0 | 0 |
| 1 | `posterior_schur` | 0.1028 | 9724.4 | 216.4 | 0.1421 | 0 | 0 |
| 1 | `none` | 0.0902 | 11090.5 | 61.8 | 0.1421 | 0 | 0 |
| 4 | `prior_kernel` | 0.1077 | 9284.4 | 61.8 | 0.2681 | 0 | 0 |
| 4 | `posterior_schur` | 0.1251 | 7994.7 | 216.4 | 0.0969 | 0 | 0 |
| 4 | `none` | 0.0899 | 11121.4 | 61.8 | 0.0969 | 0 | 0 |
| 16 | `prior_kernel` | 0.1582 | 6320.8 | 62.6 | 0.4871 | 0 | 0 |
| 16 | `posterior_schur` | 0.2313 | 4322.8 | 241.6 | 0.0927 | 0 | 0 |
| 16 | `none` | 0.0907 | 11019.3 | 62.6 | 0.0924 | 0 | 0 |
| 64 | `prior_kernel` | 0.3636 | 2750.1 | 67.1 | 0.4559 | 0 | 0 |
| 64 | `posterior_schur` | 0.8703 | 1149.0 | 397.6 | 0.0910 | 0 | 0 |
| 64 | `none` | 0.1032 | 9685.2 | 67.1 | 0.0910 | 0 | 0 |
| 128 | `prior_kernel` | 0.6407 | 1560.8 | 73.1 | 0.4681 | 0 | 0 |
| 128 | `posterior_schur` | 2.1407 | 467.1 | 661.6 | 0.0910 | 0 | 0 |
| 128 | `none` | 0.1197 | 8350.7 | 73.1 | 0.0910 | 0 | 0 |
| 255 | `prior_kernel` | 1.1887 | 841.3 | 85.0 | 0.4730 | 0 | 0 |
| 255 | `posterior_schur` | 6.8889 | 145.2 | 1375.0 | 0.0910 | 0 | 0 |
| 255 | `none` | 0.1472 | 6793.1 | 85.0 | 0.0910 | 0 | 0 |

---

## 6. Mixed Late-Reply Isolation Stress & Fingerprint Invariance (5 Seeds × 60 Evals)

Mixes mid-run cancelled replies, replayed duplicate completed replies, and post-1024-FIFO-wrap retired replies; checks full raw-archive + active-token + LHS-retry + pending-batch + retired-ring `strict_state_fingerprint` (excluding only `async_stale_ignored`) before and after EVERY stale reply.

| `q` | Target Cancels | Stale (Canc / Dup / Wrap) | Strict `tell()` Rejects | `try_tell()` Ignored | State FP Checks / Mismatches | Med Best Score |
|---:|---:|:---:|---:|---:|:---:|---:|
| 4 | 12 | 60 / 30 / 20 | 110 | 110 | 110 / 0 | -3.1273 |
| 8 | 12 | 60 / 30 / 20 | 110 | 110 | 110 / 0 | -2.9890 |

---

## 7. Live Targeted Non-Regression vs Pinned V8.0a (`4c87f96`, 3 Seeds)

| Subtest | Bit-Exact vs V8.0a | Notes |
|---|:---:|---|
| `fixed_prior` | YES (3/3) | Exact multiset x/y, `best_score`, `best_x`, `surrogate_queries` |
| `fixed_schur` | YES (3/3) | Exact multiset x/y, `best_score`, `best_x`, `surrogate_queries` |
| `sync_ask_tell` | YES (3/3) | Exact multiset x/y, `best_score`, `best_x`, `surrogate_queries` |
| `exc_recovery` | YES (3/3) | Exact parity; physical `attempts=109` == `successes=96` + `failures=13` == engine counters |
| `timed_15ms` | N/A (wall-clock) | V8.0a med overshoot 0.005 ms vs V8.0b 0.037 ms (`started_after=0`) |

---

## 8. Documented Contracts & Scope Boundaries

- **Process-local tokens**: `ProposalToken` is a process-local, non-persistent, non-secret correlation handle (not valid across restarts; beyond 1,024 FIFO retirements, structural monotonicity bounds guarantee zero archive mutation without proving exact historical tuple issuance).
- **Borrowed view lifetime**: `active_token_coords(tok)` is valid ONLY while `tok` remains active and no concurrent optimizer call runs; coordinators must copy coordinates into job-owned memory before dispatching to workers.
- **Mode transitions & zero-work no-ops**: `try_tell()` classifies tokens before mode-conflict checks so genuine late replies (`cancelled`, `already_completed`, `retired`) are safely ignored even after switching to sync `ask()` or internal `run()`; a leftover partial async TuRBO TR window is reset ONLY when another protocol actually produces a batch or executes/commits internal work (zero-work no-ops such as `run(Budget(0))`, `run_parallel(Budget(0))`, or `ask(k=0)` preserve it).
- **Prior-kernel saturation recovery**: log-space recovery runs ONLY when all active candidates underflow to zero, reconstructs strictly the factors tracked in `cand_pen` (excluding busy points and earlier slots already Schur-conditioned in hybrid fallbacks), preserves exact log-order for strictly positive product underflows (`zero_factors == 0`), ranks strictly positive products above exact zero kernel factors (`1 - k^2 <= 0`), and uses a regularized `1e-300` floor plateau escape only when all remaining candidates have exact zero factors.
- **Cooperative deadlines & anti-starvation**: timed `ask_async()` performs a final pre-publication deadline check with exact LHS retry/cursor rollback; async anti-starvation guarantees one fallback proposal attempt (not completion). Cooperative deadlines remain non-real-time under OS preemption.
- **Pool vs external async & defaults**: the internal persistent `BatchWorkerPool` (`run_parallel`) and external asynchronous token protocol (`ask_async` / `try_tell`) are independent features; libga does not bundle a distributed scheduler. Defaults remain `BatchDiversityMode::prior_kernel` (`posterior_schur` opt-in) and `persistent_worker_pool = true` (opt-out available).
