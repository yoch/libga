# Libga V8.0b Qualification Report — Asynchronous Token Ask/Tell, Busy-Point Hallucination & Persistent Worker Pool

## 1. Provenance, Authenticity & Qualification Gates

- **Baseline (pinned Git commit)**: `4c87f960ab144474514b8cbcf6631ab2d254bc85` (V8.0a `main`, headers SHA-256 `25477d957b294ce0...`)
- **Candidate (V8.0b)**: headers SHA-256 `aed57062d46457bd...`
- **Harness**: `benchmarks/v8_0b/qual.cpp` (SHA-256 `395bdc0ea492db5f...`)
- **Distinct Executables**: baseline `721938996f736c91...` vs V8.0b `48afcfbcc5e62519...`
- **Toolchain / Platform**: `Apple clang version 21.0.0 (clang-2100.5.3.3)` on `Darwin arm64`
- **Qualification Gates**: `ALL PASS (0 failures)` — separated explicitly from internal authenticity verification (`verify_results` accepts authentic unfavorable outcomes while rejecting tampering, physical violations, and trace inconsistencies).
- **Event-Trace Verification**: every real multi-threaded run records a per-job event trace `[seq, is_slow, assigned_ms, enqueue_ms, start_ms, finish_ms, recv_ms, commit_ms, score, cancelled]` reconstructed independently in pure Python (`enqueue <= start <= finish <= recv <= commit`, per-job latency lower bounds, sweep-line `max_concurrency <= W`, windowed `[0, T]` and full-drain utilization `<= 1.0 + 1e-4`, 3-level admissibility, and token conservation).

---

## 2. Persistent vs Ephemeral vs Sequential `BatchWorkerPool` (Full Trajectory Parity & Lifecycle Timings)

Compares sequential `run()` (`seq`), pinned V8.0a (`base`), V8.0b ephemeral (`ephem`), and V8.0b persistent (`pers`, default) in balanced AB/BA order across 5 seeds. Full trajectory parity verifies exact bit-identity of `real_eval_calls`, order-independent coordinate/score multisets (`x_xor/sum`, `y_xor/sum`), per-slice commit & incumbent traces, `surrogate_queries`, `best_score`, and `best_x`. Lifecycle totals explicitly include construction (`build_ms`), first slice (`first_call_ms`), reused slices (`post_warmup_ms`), and teardown (`shutdown_ms`).

| Case | `q` | Threads | Slice / Total | Delay (µs) | Base Life (ms) | Ephem Life (ms) | Pers Life (ms) | Pers 1st / Reuse / Shutdown (ms) | Search Speedup | Life Speedup vs Base | Post-Warmup Allocs | Full Parity |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|:---:|
| `single_call_4` | 4 | 4 | 4/4 | 0 | 0.079 | 0.097 | 0.090 | 0.04 / 0.00 / 0.03 | 1.51x | **0.87x** | 0 | YES |
| `two_calls_8` | 4 | 4 | 4/8 | 0 | 0.131 | 0.148 | 0.092 | 0.04 / 0.01 / 0.02 | 2.38x | **1.42x** | 0 | YES |
| `single_large_120` | 4 | 4 | 120/120 | 0 | 2.222 | 2.209 | 2.232 | 2.19 / 0.00 / 0.03 | 1.01x | **1.00x** | 0 | YES |
| `sliced_30x4_0us` | 4 | 4 | 4/120 | 0 | 3.514 | 3.591 | 2.248 | 0.04 / 2.15 / 0.03 | 1.59x | **1.56x** | 0 | YES |
| `sliced_30x4_100us` | 4 | 4 | 4/120 | 100 | 6.731 | 6.743 | 5.358 | 0.14 / 5.17 / 0.02 | 1.26x | **1.26x** | 0 | YES |
| `sliced_16x8_0us` | 8 | 8 | 8/128 | 0 | 3.267 | 3.309 | 1.875 | 0.06 / 1.73 / 0.06 | 1.81x | **1.74x** | 0 | YES |
| `sliced_16x8_100us` | 8 | 8 | 8/128 | 100 | 4.860 | 4.919 | 3.558 | 0.18 / 3.27 / 0.06 | 1.39x | **1.37x** | 0 | YES |
| `sliced_48x2_10d` | 4 | 4 | 2/96 | 0 | 3.996 | 3.990 | 1.969 | 0.03 / 1.89 / 0.02 | 2.07x | **2.03x** | 0 | YES |
| `variable_width_4_2` | 4 | 4<->2 | 4/64 | 0 | 1.252 | 1.262 | 0.849 | 0.04 / 0.77 / 0.02 | 1.53x | **1.48x** | 21 | YES |

> Break-even summary: a single `run_parallel()` call (`single_call_4` / `single_large_120`) pays the full pool creation + teardown cost with zero reuse (`~1.0x` lifecycle), whereas >= 2 sliced calls already amortize spawns and high-slice workloads (`sliced_30x4_0us`, `sliced_48x2_10d`) achieve substantial full-lifecycle speedups with `0` post-warmup heap allocations.

---

## 3. Real Multi-Threaded Bimodal Latency (1 ms / 20 ms, 25% Slow, 120 ms, 10 Seeds)

Uses non-tautological mutex-guarded enqueue timestamps (`dispatch_delay_probe` with 15 ms injected delay detected `1` late enqueues, proving the check is live). Reports BOTH **physically deadline-admissible** (`finish <= T`) and **optimizer-committed admissible** (`commit <= T`) incumbents, plus windowed `[0, T]` vs full-drain worker utilization.

| Benchmark | `q` | Mode | Med Done <= T | Med Commit <= T | Win [0,T] Util | Full-Drain Util | Med Phys Adm Score | Med Commit Adm Score | Mean Busy Dist | Throughput vs Sync |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hartmann6` | 4 | `sync_prior` | 23.0 | 20.0 | 28.7% | 28.1% | -2.0209 | -1.8171 | 0.5763 | - |
| `hartmann6` | 4 | `sync_schur` | 23.0 | 20.0 | 28.7% | 28.1% | -2.0553 | -1.7639 | 0.3405 | - |
| `hartmann6` | 4 | `async_prior` | 73.0 | 73.0 | 99.3% | 94.1% | -3.0631 | -3.0631 | 0.5154 | **3.17x** |
| `hartmann6` | 4 | `async_schur` | 73.0 | 73.0 | 99.1% | 94.1% | -3.0927 | -3.0927 | 0.3825 | **3.17x** |
| `hartmann6` | 4 | `async_none` | 73.0 | 73.0 | 99.4% | 95.0% | -3.1323 | -3.1323 | 0.3305 | - |
| `hartmann6` | 8 | `sync_prior` | 43.0 | 40.0 | 27.9% | 27.5% | -1.6236 | -1.2629 | 0.5446 | - |
| `hartmann6` | 8 | `sync_schur` | 42.5 | 36.0 | 27.8% | 27.5% | -2.0166 | -1.5221 | 0.2955 | - |
| `hartmann6` | 8 | `async_prior` | 149.0 | 149.0 | 98.2% | 90.9% | -3.0906 | -3.0906 | 0.5786 | **3.47x** |
| `hartmann6` | 8 | `async_schur` | 149.0 | 149.0 | 97.7% | 91.2% | -3.1673 | -3.1673 | 0.4232 | **3.51x** |
| `hartmann6` | 8 | `async_none` | 149.0 | 149.0 | 98.6% | 92.0% | -3.1308 | -3.1308 | 0.3962 | - |
| `ackley10` | 4 | `sync_prior` | 23.0 | 20.0 | 28.7% | 28.1% | 8.0740 | 8.6717 | 0.7960 | - |
| `ackley10` | 4 | `sync_schur` | 20.0 | 20.0 | 28.6% | 28.1% | 8.3196 | 8.7287 | 0.4703 | - |
| `ackley10` | 4 | `async_prior` | 73.0 | 73.0 | 99.1% | 94.6% | 4.8047 | 4.8047 | 0.5177 | **3.17x** |
| `ackley10` | 4 | `async_schur` | 73.0 | 73.0 | 98.9% | 93.9% | 3.9124 | 3.9124 | 0.3546 | **3.65x** |
| `ackley10` | 4 | `async_none` | 73.0 | 73.0 | 99.2% | 95.3% | 3.6659 | 3.6659 | 0.3253 | - |
| `ackley10` | 8 | `sync_prior` | 38.5 | 32.0 | 27.6% | 27.4% | 6.9753 | 7.2443 | 0.7956 | - |
| `ackley10` | 8 | `sync_schur` | 40.0 | 40.0 | 27.8% | 27.5% | 5.5605 | 6.1280 | 0.3583 | - |
| `ackley10` | 8 | `async_prior` | 139.5 | 139.5 | 91.2% | 83.7% | 3.4372 | 3.4372 | 0.6830 | **3.62x** |
| `ackley10` | 8 | `async_schur` | 140.5 | 140.0 | 90.8% | 84.7% | 2.9387 | 2.9387 | 0.4332 | **3.51x** |
| `ackley10` | 8 | `async_none` | 143.0 | 143.0 | 93.3% | 86.4% | 2.3494 | 2.3494 | 0.3755 | - |

### 3b. Timed-Ask Cooperative Acquisition (`Budget` Passed to `ask()` / `ask_async()`, 5 Seeds)

| Benchmark | `q` | Mode | Med Done <= T | Med Commit <= T | Med Acq Time (ms) | Med Abandoned Acq (ms) | Max Coord Overshoot (ms) | Pre-Dispatch Abandoned | Med Commit Adm Score |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `hartmann6` | 4 | `sync_prior` | 23.0 | 20.0 | 0.48 | 0.000 | 0.000 | 0 | -1.6652 |
| `hartmann6` | 4 | `sync_schur` | 23.0 | 20.0 | 0.62 | 0.000 | 0.000 | 0 | -2.6819 |
| `hartmann6` | 4 | `async_prior` | 73.0 | 73.0 | 11.95 | 0.000 | 0.000 | 0 | -3.0711 |
| `hartmann6` | 4 | `async_schur` | 73.0 | 73.0 | 14.20 | 0.000 | 0.000 | 0 | -3.0993 |
| `ackley10` | 8 | `sync_prior` | 46.0 | 40.0 | 1.18 | 0.000 | 0.000 | 0 | 6.2587 |
| `ackley10` | 8 | `sync_schur` | 38.0 | 32.0 | 0.56 | 0.000 | 0.000 | 0 | 6.1657 |
| `ackley10` | 8 | `async_prior` | 146.0 | 146.0 | 35.25 | 0.000 | 0.012 | 0 | 3.4016 |
| `ackley10` | 8 | `async_schur` | 146.0 | 146.0 | 35.15 | 0.000 | 0.000 | 0 | 2.8097 |

### 3c. Latency Regime Controls (`hartmann6`, `q=4`, Timed-Ask, 5 Seeds)

Shows where async helps (skewed/bimodal/long-tail/spatial latencies), where it is neutral (`constant_5ms`), and where acquisition overhead dominates (`cheap_50us`).

| Latency Profile | Budget (ms) | `sync_prior` Done<=T | `async_prior` Done<=T | `async_schur` Done<=T | `async_prior` vs Sync | `async_schur` vs Sync | `async_prior` Win Util |
|---|---:|---:|---:|---:|---:|---:|---:|
| `constant_5ms` | 120 | 76.0 | 79.0 | 79.0 | 1.04x | 1.04x | 96.3% |
| `bimodal_prng_5_1_20` | 120 | 99.0 | 200.0 | 192.0 | 2.02x | 1.94x | 87.3% |
| `bimodal_prng_25_1_5` | 120 | 111.0 | 192.0 | 194.0 | 1.73x | 1.75x | 85.5% |
| `bimodal_prng_50_1_20` | 120 | 23.0 | 36.0 | 34.0 | 1.57x | 1.48x | 99.1% |
| `longtail_1_40` | 120 | 52.0 | 141.0 | 136.0 | 2.71x | 2.62x | 91.2% |
| `spatial_x0_1_20` | 120 | 55.0 | 130.0 | 135.0 | 2.36x | 2.45x | 91.2% |
| `cheap_50us` | 60 | 568.0 | 264.0 | 255.0 | 0.46x | 0.45x | 5.5% |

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

## 5. Warm-Screening Timed Busy Cancellation (Combined Large Limits & Phase Deltas)

Verifies zero GP refits, zero timed heap allocations, active-token & state-fingerprint immutability on abort, and granular phase cancellation deltas (`tiles`, `busy_screen`, `busy_factor`, `busy_proj`, `slot_select`) up to `M=2048, B=255, C=4096`.

| `M` | `B` | `C` | Mode | Budget (ms) | Busy-Schur Started | Tiles / BScr / BFac / BProj / Slot Cancels | Med Overshoot (ms) | Max Overshoot (ms) | State Preserved |
|---:|---:|---:|---|---:|---:|:---:|---:|---:|:---:|
| 64 | 4 | 256 | `posterior_schur` | 0.10 | 0 | 3/0/0/0/0 | 0.000 | 0.001 | YES |
| 64 | 16 | 256 | `posterior_schur` | 0.10 | 0 | 3/0/0/0/0 | 0.003 | 0.003 | YES |
| 64 | 128 | 256 | `posterior_schur` | 0.50 | 3 | 0/0/3/0/0 | 0.000 | 0.001 | YES |
| 64 | 255 | 256 | `posterior_schur` | 1.00 | 3 | 0/0/3/0/0 | 0.000 | 0.001 | YES |
| 64 | 255 | 256 | `prior_kernel` | 1.00 | 0 | 0/0/0/0/0 | 0.000 | 0.000 | YES |
| 256 | 64 | 256 | `posterior_schur` | 1.00 | 0 | 3/0/0/0/0 | 0.001 | 0.010 | YES |
| 256 | 64 | 256 | `posterior_schur` | 2.00 | 3 | 0/0/0/3/0 | 0.000 | 0.000 | YES |
| 512 | 16 | 256 | `posterior_schur` | 1.00 | 0 | 3/0/0/0/0 | 0.002 | 0.004 | YES |
| 512 | 16 | 256 | `prior_kernel` | 1.00 | 0 | 3/0/0/0/0 | 0.000 | 0.004 | YES |
| 1024 | 64 | 256 | `posterior_schur` | 1.00 | 0 | 3/0/0/0/0 | 0.003 | 0.005 | YES |
| 2048 | 128 | 256 | `posterior_schur` | 1.00 | 0 | 3/0/0/0/0 | 0.008 | 0.009 | YES |
| 2048 | 255 | 256 | `posterior_schur` | 5.00 | 0 | 3/0/0/0/0 | 0.006 | 0.015 | YES |
| 64 | 32 | 4096 | `posterior_schur` | 1.00 | 0 | 3/0/0/0/0 | 0.000 | 0.002 | YES |
| 64 | 32 | 4096 | `prior_kernel` | 1.00 | 0 | 2/0/0/0/0 | 0.002 | 0.002 | YES |

### 5b. High-Concurrency Coordination Cost & `prior_kernel` Saturation (`M=64, C=256, d=6`)

| `B` (Busy) | Mode | Med `ask_async` (ms) | Proposals / sec | Est Buffer (KiB) | Mean Busy Dist | Prior Saturations | Hot-Loop Allocs |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `prior_kernel` | 0.0934 | 10704.7 | 61.8 | 0.2092 | 0 | 0 |
| 1 | `posterior_schur` | 0.1003 | 9966.8 | 216.4 | 0.1421 | 0 | 0 |
| 1 | `none` | 0.0882 | 11342.1 | 61.8 | 0.1421 | 0 | 0 |
| 4 | `prior_kernel` | 0.1054 | 9489.9 | 61.8 | 0.2681 | 0 | 0 |
| 4 | `posterior_schur` | 0.1238 | 8078.1 | 216.4 | 0.0969 | 0 | 0 |
| 4 | `none` | 0.0909 | 10999.0 | 61.8 | 0.0969 | 0 | 0 |
| 16 | `prior_kernel` | 0.1557 | 6420.5 | 62.6 | 0.4871 | 0 | 0 |
| 16 | `posterior_schur` | 0.2291 | 4365.2 | 241.6 | 0.0927 | 0 | 0 |
| 16 | `none` | 0.0907 | 11019.3 | 62.6 | 0.0924 | 0 | 0 |
| 64 | `prior_kernel` | 0.3593 | 2782.9 | 67.1 | 0.4559 | 0 | 0 |
| 64 | `posterior_schur` | 0.8092 | 1235.8 | 397.6 | 0.0910 | 0 | 0 |
| 64 | `none` | 0.0983 | 10169.5 | 67.1 | 0.0910 | 0 | 0 |
| 128 | `prior_kernel` | 0.6409 | 1560.3 | 73.1 | 0.4681 | 0 | 0 |
| 128 | `posterior_schur` | 2.1240 | 470.8 | 661.6 | 0.0910 | 0 | 0 |
| 128 | `none` | 0.1185 | 8435.8 | 73.1 | 0.0910 | 0 | 0 |
| 255 | `prior_kernel` | 1.1829 | 845.4 | 85.0 | 0.4730 | 0 | 0 |
| 255 | `posterior_schur` | 6.8139 | 146.8 | 1375.0 | 0.0910 | 0 | 0 |
| 255 | `none` | 0.1458 | 6857.2 | 85.0 | 0.0910 | 0 | 0 |

---

## 6. Mixed Late-Reply Isolation Stress & Fingerprint Invariance (5 Seeds × 60 Evals)

Mixes mid-run cancelled replies, replayed duplicate completed replies, and post-1024-FIFO-wrap retired replies; checks archive/incumbent/TR `state_fingerprint` before and after EVERY stale reply.

| `q` | Target Cancels | Stale (Canc / Dup / Wrap) | Strict `tell()` Rejects | `try_tell()` Ignored | State FP Checks / Mismatches | Med Best Score |
|---:|---:|:---:|---:|---:|:---:|---:|
| 4 | 12 | 60 / 30 / 20 | 110 | 110 | 110 / 0 | -3.1199 |
| 8 | 12 | 60 / 30 / 20 | 110 | 110 | 110 / 0 | -3.0815 |

---

## 7. Live Targeted Non-Regression vs Pinned V8.0a (`4c87f96`, 3 Seeds)

| Subtest | Bit-Exact vs V8.0a | Notes |
|---|:---:|---|
| `fixed_prior` | YES (3/3) | Exact multiset x/y, `best_score`, `best_x`, `surrogate_queries` |
| `fixed_schur` | YES (3/3) | Exact multiset x/y, `best_score`, `best_x`, `surrogate_queries` |
| `sync_ask_tell` | YES (3/3) | Exact multiset x/y, `best_score`, `best_x`, `surrogate_queries` |
| `exc_recovery` | YES (3/3) | Exact multiset x/y, `best_score`, `best_x`, `surrogate_queries` |
| `timed_15ms` | N/A (wall-clock) | V8.0a med overshoot 0.043 ms vs V8.0b 0.086 ms (`started_after=0`) |

---

## 8. Documented Contracts & Scope Boundaries

- **Process-local tokens**: `ProposalToken` is a process-local, non-persistent, non-secret correlation handle (not valid across restarts; beyond 1,024 FIFO retirements, structural monotonicity bounds guarantee zero archive mutation without proving exact historical tuple issuance).
- **Borrowed view lifetime**: `active_token_coords(tok)` is valid ONLY while `tok` remains active and no concurrent optimizer call runs; coordinators must copy coordinates into job-owned memory before dispatching to workers.
- **Mode transitions**: `try_tell()` classifies tokens before mode-conflict checks so genuine late replies (`cancelled`, `already_completed`, `retired`) are safely ignored even after switching to sync `ask()` or internal `run()`; entering `run()`, `run_parallel()`, or opening a sync `ask()` batch resets any leftover partial async TuRBO TR window.
- **Cooperative deadlines & anti-starvation**: timed `ask_async()` performs a final pre-publication deadline check with exact LHS retry/cursor rollback; async anti-starvation guarantees one fallback proposal attempt (not completion). Cooperative deadlines remain non-real-time under OS preemption.
- **Pool vs external async**: the internal persistent `BatchWorkerPool` (`run_parallel`) and external asynchronous token protocol (`ask_async` / `try_tell`) are independent features; libga does not bundle a distributed scheduler.
