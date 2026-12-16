# libga V6.2: Adaptive Sparse TSP, Real-Time Deadline Control & Workspace Hardening Qualification

Direct A/B qualification comparing exact **V6.1 baseline** (`36c276ee6f59`) against **V6.2** (`sources_digest: 16917ba40d64`) on `macOS-27.2.1-arm64-arm-64bit-Mach-O` (`Apple clang version 21.0.0 (clang-2100.5.3.3)`, `-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Werror`).
All A/B benchmarks execute in **alternating AB/BA paired order**, retain every individual per-rep and per-seed observation in `benchmarks/v6_2/results.json`, and verify **0 hot-loop allocations**.

## Equivalence & Contract Classification

| Component | Contract Classification | Verified Property |
|---|---|---|
| Fixed work `Budget(work)` | **Bit-exact preserved** | Zero clock reads (`AuditSimClock::now_calls == 0`); identical trajectories vs V6.1 on non-coincident TSP and continuous/surrogate engines |
| Sparse TSP KD-tree & contiguous grid | **Exact k-NN preserved** | Bit-identical neighbor IDs & distances under `pair_distance()` vs V6.1 (`nb_fp` and fixed-work `tour_fp` identical on `uniform`, `clustered`, `anisotropic`) |
| Sparse TSP `all_coincident_` fast-path | **Intentional trajectory change** | Identical globally optimal length `0.0` and exact `nb_fp`; replaces quadratic construction/NN init with $O(N \cdot k)$ build, $O(N)$ init, and $O(1)$/`O(N)` `improve()` |
| Timed `Budget(start, seconds)` | **Intentional finer deadline stops** | `evaluation_tick()` polls unconditionally on black-box evaluations; `tick()` adapts between 1/1 and 1/1024 on fine combinatorial kernels; zero phantom ticks on aborted surrogate steps |
| Problem `Workspace` validators & `owner_id` | **Behavior unchanged on valid inputs** | Rejects mismatched `Workspace`/genome sizes with `std::invalid_argument`; auto-resets persistent `Tsp`/`Cvrp` scratch state on cross-instance reuse |
| Standalone CodinGame TSP export | **Byte-exact preserved** | **99,503 bytes** (`cmp -s` identical to V6.1 `codingame/travelling_salesman.cpp`) |

## 1. Adaptive Sparse TSP Build Times (7-Rep AB/BA Median ± IQR) & Builder Diagnostics

| Distribution | $N$ | V6.1 Build Median (IQR) | **V6.2 Build Median (IQR)** | Speedup | V6.2 Builder | Max Cell / KD Depth | Exact Dist Evals | Sq-Rejected |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `uniform` | 2,001 | 1.45 ms (±0.10) | **1.52 ms** (±0.13) | **0.96×** | `uniform_grid` | cell=13 | 71,377 | 94,611 |
| `uniform` | 4,000 | 2.99 ms (±0.17) | **3.21 ms** (±0.16) | **0.93×** | `uniform_grid` | cell=11 | 144,625 | 198,093 |
| `uniform` | 8,000 | 6.11 ms (±0.15) | **6.30 ms** (±0.15) | **0.97×** | `uniform_grid` | cell=12 | 289,392 | 411,454 |
| `uniform` | 15,000 | 12.41 ms (±0.22) | **12.26 ms** (±0.87) | **1.01×** | `uniform_grid` | cell=13 | 538,445 | 795,338 |
| `clustered` | 15,000 | 39.71 ms (±0.23) | **16.18 ms** (±0.20) | **2.45×** | `kdtree` | depth=11 | 667,660 | 625,029 |
| `collinear` | 15,000 | 28.77 ms (±0.72) | **7.82 ms** (±0.16) | **3.68×** | `kdtree` | depth=11 | 507,795 | 99,453 |
| `anisotropic` | 15,000 | 355.88 ms (±2.43) | **9.46 ms** (±0.44) | **37.64×** | `kdtree` | depth=11 | 511,799 | 129,178 |
| `coincident` | 15,000 | 195.30 ms (±1.93) | **0.24 ms** (±0.18) | **812.89×** | `coincident_fast` | coinc | 0 | 0 |
| `single_outlier` | 15,000 | 266.79 ms (±0.80) | **15.96 ms** (±0.31) | **16.71×** | `kdtree` | depth=11 | 669,492 | 649,370 |

## 2. Cross-Version Fixed-Work Equivalence & 15,000-City Search vs E2E Quality / Overshoot

### 2a. Fixed-Work Differential Check (`N = 2,005`, `work = 6M–40M`, seed `701`, V6.1 vs V6.2)

| Distribution | Work | V6.1 Length | V6.2 Length | Children / Accepted (V6.1 vs V6.2) | Full-$N$ k-NN + Dist Match | Full Trajectory Bit-Exact | Note |
|---|---:|---:|---:|---:|:---:|:---:|---|
| `uniform` | 6,000,000 | 333556.54 | 333556.54 | 35/26 vs 35/26 | YES | **YES** | Exact same tour, children, accepted, improvements & work |
| `clustered` | 6,000,000 | 62955.15 | 62955.15 | 18/18 vs 18/18 | YES | **YES** | Exact same tour, children, accepted, improvements & work |
| `anisotropic` | 40,000,000 | 2064166.39 | 2064166.39 | 8/4 vs 8/4 | YES | **YES** | Exact same tour, children, accepted, improvements & work |
| `coincident` | 6,000,000 | 0.00 | 0.00 | 39/0 vs 99/0 | YES | **NO (intentional)** | Optimal 0.0 preserved; fast-path init/improve |

### 2b. Equal-Search-Budget (`0.5 s` search) & Equal-Total-E2E-Budget (`0.5 s` including build) at $N = 15{,}000$ (3 Seeds AB/BA)

Note on overshoot phase decomposition (`G02`): at $N = 15{,}000$ with `0.5 s` budget, `Engine::initialize()` builds 24 nearest-neighbor tours (~7–8 ms each) sequentially before entering evolution (`stop_phase = engine_initialize`). Because `Tsp::initialize()` is an uninterruptible tour-construction step, if the `0.5 s` clock expires mid-`initialize()`, overshoot reflects that final single tour construction (~0–8 ms), independent of the candidate builder.

| Mode | Distribution | V6.1 Mean Length | **V6.2 Mean Length** | V6.1 Overshoot (Mean / Max) | **V6.2 Overshoot (Mean / Max)** | V6.2 Stop Phase |
|---|---|---:|---:|---:|---:|---|
| Search `0.5 s` | `uniform` | 902418.4 | **902418.4** | 0.03 / 0.03 ms | **0.03 / 0.03 ms** | `engine_initialize` |
| Search `0.5 s` | `clustered` | 132729.1 | **132729.1** | 2.53 / 7.19 ms | **0.03 / 0.04 ms** | `engine_initialize` |
| Search `0.5 s` | `collinear` | 19995.7 | **19995.7** | 0.07 / 0.13 ms | **0.03 / 0.04 ms** | `engine_initialize` |
| Search `0.5 s` | `anisotropic` | 3152735.1 | **3152735.1** | 0.03 / 0.04 ms | **0.03 / 0.04 ms** | `engine_initialize` |
| Search `0.5 s` | `coincident` | 0.0 | **0.0** | 95.08 / 97.53 ms | **0.08 / 0.20 ms** | `evolution_loop` |
| Search `0.5 s` | `single_outlier` | 28293029.6 | **28293029.6** | 0.03 / 0.03 ms | **0.03 / 0.03 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `uniform` | 902418.4 | **902418.4** | 0.03 / 0.04 ms | **0.03 / 0.03 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `clustered` | 132729.1 | **132729.1** | 3.46 / 7.42 ms | **2.50 / 7.43 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `collinear` | 19995.7 | **19995.7** | 0.16 / 0.20 ms | **0.04 / 0.04 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `anisotropic` | 3153482.3 | **3152735.1** | 0.04 / 0.04 ms | **0.04 / 0.04 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `coincident` | 0.0 | **0.0** | 130.38 / 132.69 ms | **0.02 / 0.03 ms** | `evolution_loop` |
| Total E2E `0.5 s` | `single_outlier` | 28293035.8 | **28293029.6** | 0.03 / 0.04 ms | **1.10 / 1.81 ms** | `engine_initialize` |

## 3. Direct Timed Surrogate Overshoot & Quality A/B (V6.1 vs V6.2, `T = 150 × c`, 3 Seeds AB/BA)

Caveat (`G03`): synthetic calibrated busy-wait cost on 4 benchmarks × 3 seeds (engine construction excluded; quality measured strictly on incumbents completed before `T`). Table 3a summarizes across all 4 benchmarks for all 3 cost levels (`100 µs`, `1 ms`, `5 ms`); Table 3b breaks out per-benchmark results at `1 ms` and `5 ms`. Paired score difference `V6.2 − V6.1` is negative when V6.2 achieves a lower (better) minimization score.

### 3a. Summary Across 4 Benchmarks (12 Runs per Cost × Solver)

| Cost $c$ (`T`) | Solver | V6.1 Overshoot Mean / Max (Post-DL Evals) | **V6.2 Overshoot Mean / Max (Post-DL Evals)** |
|---|---|---:|---:|
| 100 µs (`15 ms`) | `lshade` | 0.28 / 0.34 ms (30) | **0.03 / 0.05 ms** (0) |
| 100 µs (`15 ms`) | `sepcma` | 0.12 / 0.34 ms (9) | **0.04 / 0.06 ms** (0) |
| 100 µs (`15 ms`) | `bo` | 0.23 / 0.35 ms (10) | **0.01 / 0.05 ms** (0) |
| 100 µs (`15 ms`) | `sa-lshade` | 0.44 / 0.76 ms (39) | **0.04 / 0.10 ms** (0) |
| 100 µs (`15 ms`) | `sa-sepcma` | 0.91 / 1.09 ms (102) | **0.02 / 0.06 ms** (0) |
| 1 ms (`150 ms`) | `lshade` | 2.56 / 3.05 ms (30) | **0.04 / 0.07 ms** (0) |
| 1 ms (`150 ms`) | `sepcma` | 0.82 / 3.04 ms (9) | **0.06 / 0.16 ms** (0) |
| 1 ms (`150 ms`) | `bo` | 0.73 / 1.32 ms (3) | **0.32 / 0.98 ms** (0) |
| 1 ms (`150 ms`) | `sa-lshade` | 1.96 / 4.02 ms (19) | **0.28 / 1.00 ms** (0) |
| 1 ms (`150 ms`) | `sa-sepcma` | 1.89 / 4.21 ms (21) | **0.17 / 0.58 ms** (0) |
| 5 ms (`750 ms`) | `lshade` | 12.61 / 15.27 ms (30) | **0.07 / 0.09 ms** (0) |
| 5 ms (`750 ms`) | `sepcma` | 3.82 / 15.06 ms (9) | **0.13 / 0.76 ms** (0) |
| 5 ms (`750 ms`) | `bo` | 4.29 / 5.38 ms (3) | **3.49 / 4.79 ms** (0) |
| 5 ms (`750 ms`) | `sa-lshade` | 4.74 / 12.15 ms (6) | **2.29 / 2.59 ms** (0) |
| 5 ms (`750 ms`) | `sa-sepcma` | 4.94 / 16.32 ms (9) | **1.19 / 1.32 ms** (0) |

### 3b. Per-Benchmark Breakdown (`1 ms` and `5 ms`)

| Benchmark | Cost $c$ | Solver | V6.1 Overshoot Mean / Max (Post-DL Evals) | **V6.2 Overshoot Mean / Max (Post-DL Evals)** | Paired Score Diff `V6.2 − V6.1` |
|---|---:|---|---:|---:|---:|
| `hartmann6` | 1 ms | `lshade` | 3.04 / 3.04 ms (9) | **0.04 / 0.04 ms** (0) | +0 |
| `hartmann6` | 1 ms | `sepcma` | 3.04 / 3.04 ms (9) | **0.04 / 0.05 ms** (0) | +0 |
| `hartmann6` | 1 ms | `bo` | 1.16 / 1.32 ms (2) | **0.33 / 0.98 ms** (0) | +0 |
| `hartmann6` | 1 ms | `sa-lshade` | 2.21 / 2.23 ms (6) | **0.23 / 0.25 ms** (0) | +0 |
| `hartmann6` | 1 ms | `sa-sepcma` | 4.21 / 4.21 ms (12) | **0.34 / 0.58 ms** (0) | +0 |
| `hartmann6` | 5 ms | `lshade` | 15.07 / 15.07 ms (9) | **0.08 / 0.09 ms** (0) | +0 |
| `hartmann6` | 5 ms | `sepcma` | 15.06 / 15.06 ms (9) | **0.05 / 0.06 ms** (0) | +0 |
| `hartmann6` | 5 ms | `bo` | 4.46 / 4.59 ms (0) | **4.60 / 4.67 ms** (0) | +0 |
| `hartmann6` | 5 ms | `sa-lshade` | 2.35 / 2.43 ms (0) | **2.42 / 2.49 ms** (0) | +0 |
| `hartmann6` | 5 ms | `sa-sepcma` | 16.30 / 16.32 ms (9) | **1.28 / 1.32 ms** (0) | +0 |
| `oscillator8` | 1 ms | `lshade` | 3.04 / 3.05 ms (9) | **0.04 / 0.05 ms** (0) | +0 |
| `oscillator8` | 1 ms | `sepcma` | 0.05 / 0.05 ms (0) | **0.05 / 0.05 ms** (0) | +0 |
| `oscillator8` | 1 ms | `bo` | 0.98 / 1.02 ms (1) | **0.01 / 0.01 ms** (0) | +0 |
| `oscillator8` | 1 ms | `sa-lshade` | 1.35 / 4.02 ms (3) | **0.33 / 0.97 ms** (0) | +0 |
| `oscillator8` | 1 ms | `sa-sepcma` | 1.14 / 1.15 ms (3) | **0.13 / 0.17 ms** (0) | +0 |
| `oscillator8` | 5 ms | `lshade` | 15.14 / 15.27 ms (9) | **0.07 / 0.07 ms** (0) | +0 |
| `oscillator8` | 5 ms | `sepcma` | 0.08 / 0.10 ms (0) | **0.07 / 0.08 ms** (0) | +0 |
| `oscillator8` | 5 ms | `bo` | 4.22 / 4.28 ms (0) | **4.01 / 4.15 ms** (0) | +0 |
| `oscillator8` | 5 ms | `sa-lshade` | 12.12 / 12.15 ms (6) | **2.12 / 2.15 ms** (0) | +0 |
| `oscillator8` | 5 ms | `sa-sepcma` | 1.11 / 1.17 ms (0) | **1.11 / 1.15 ms** (0) | +0 |
| `ackley10` | 1 ms | `lshade` | 2.08 / 2.16 ms (6) | **0.05 / 0.05 ms** (0) | +0 |
| `ackley10` | 1 ms | `sepcma` | 0.07 / 0.09 ms (0) | **0.06 / 0.07 ms** (0) | +0 |
| `ackley10` | 1 ms | `bo` | 0.53 / 0.76 ms (0) | **0.57 / 0.62 ms** (0) | +0 |
| `ackley10` | 1 ms | `sa-lshade` | 2.10 / 2.22 ms (5) | **0.10 / 0.13 ms** (0) | +0 |
| `ackley10` | 1 ms | `sa-sepcma` | 1.10 / 1.11 ms (3) | **0.12 / 0.12 ms** (0) | +0 |
| `ackley10` | 5 ms | `lshade` | 10.16 / 10.32 ms (6) | **0.07 / 0.07 ms** (0) | +0 |
| `ackley10` | 5 ms | `sepcma` | 0.08 / 0.08 ms (0) | **0.30 / 0.76 ms** (0) | +0 |
| `ackley10` | 5 ms | `bo` | 3.11 / 3.31 ms (0) | **3.44 / 3.92 ms** (0) | +0 |
| `ackley10` | 5 ms | `sa-lshade` | 2.13 / 2.25 ms (0) | **2.17 / 2.31 ms** (0) | +0 |
| `ackley10` | 5 ms | `sa-sepcma` | 1.12 / 1.13 ms (0) | **1.13 / 1.13 ms** (0) | +0 |
| `rosenbrock10` | 1 ms | `lshade` | 2.07 / 2.16 ms (6) | **0.04 / 0.07 ms** (0) | +0 |
| `rosenbrock10` | 1 ms | `sepcma` | 0.13 / 0.17 ms (0) | **0.09 / 0.16 ms** (0) | +0 |
| `rosenbrock10` | 1 ms | `bo` | 0.23 / 0.26 ms (0) | **0.38 / 0.58 ms** (0) | +0 |
| `rosenbrock10` | 1 ms | `sa-lshade` | 2.18 / 2.27 ms (5) | **0.45 / 1.00 ms** (0) | +0 |
| `rosenbrock10` | 1 ms | `sa-sepcma` | 1.10 / 1.12 ms (3) | **0.10 / 0.11 ms** (0) | +0 |
| `rosenbrock10` | 5 ms | `lshade` | 10.06 / 10.07 ms (6) | **0.07 / 0.08 ms** (0) | +0 |
| `rosenbrock10` | 5 ms | `sepcma` | 0.08 / 0.09 ms (0) | **0.08 / 0.09 ms** (0) | +0 |
| `rosenbrock10` | 5 ms | `bo` | 5.35 / 5.38 ms (3) | **1.90 / 4.79 ms** (0) | +0 |
| `rosenbrock10` | 5 ms | `sa-lshade` | 2.37 / 2.51 ms (0) | **2.46 / 2.59 ms** (0) | +0 |
| `rosenbrock10` | 5 ms | `sa-sepcma` | 1.23 / 1.26 ms (0) | **1.25 / 1.26 ms** (0) | +0 |

## 4. Intra-Loop Fast-to-Slow Bimodal Transition (`A01`: 260 Fast Evals → 3 ms Evals, `35 ms` Budget, 3 Seeds AB/BA)

Inside a single `run()` loop (`init_pop = 300` / `lambda = 300`, zero `reset_poll()` calls), the first 260 calls return in ~100 ns (ramping adaptive `tick()` masks to 1023) before call #261 suddenly switches to 3 ms/eval. `evaluation_tick()` checks `Clock::now()` unconditionally at every black-box evaluation boundary, eliminating intra-loop mask lag.

| Solver | V6.1 Overshoot Mean / Max (Post-DL Evals) | **V6.2 Overshoot Mean / Max (Post-DL Evals)** |
|---|---:|---:|
| `lshade` | 85.03 / 85.04 ms (84) | **1.02 / 1.03 ms** (0) |
| `sepcma` | 85.06 / 85.07 ms (84) | **1.05 / 1.05 ms** (0) |
| `bo` | 85.28 / 85.28 ms (84) | **1.22 / 1.23 ms** (0) |
| `sa-lshade` | 85.25 / 85.25 ms (84) | **1.20 / 1.22 ms** (0) |
| `sa-sepcma` | 85.30 / 85.32 ms (84) | **1.24 / 1.25 ms** (0) |

## 5. Interruptible Rank-GP Cholesky Factorization (`A02a`, `1 ms` Deadline Across $M = 96..2048$)

| Archive Size $M$ | Full `fit()` (ms) | Timed `1 ms` `fit(&budget)` (ms) | Aborted | `ready()` After Abort | Clean Recovery |
|---:|---:|---:|:---:|:---:|:---:|
| 96 | 0.06 | **0.06** | NO | `true` | PASS |
| 256 | 0.94 | **0.94** | NO | `true` | PASS |
| 512 | 8.09 | **1.01** | YES | `false` | PASS |
| 1024 | 72.21 | **1.04** | YES | `false` | PASS |
| 2048 | 658.78 | **1.04** | YES | `false` | PASS |

## 6. Workspace Precondition Validator Overhead (`F04`, 5-Rep AB/BA Median ns/op on Small Kernels)

| Micro-Kernel | V6.1 Median (ns/op) | V6.2 Median (ns/op) | Ratio `V6.2 / V6.1` |
|---|---:|---:|---:|
| `tsp_n20_eval_dist` | 20.4 | 22.7 | 1.109× |
| `gcp_v15_eval_hash` | 37.8 | 31.8 | 0.842× |
| `pfsp_10x4_eval_hash` | 22.3 | 17.7 | 0.793× |
| `qap_n12_eval_delta` | 70.5 | 54.6 | 0.775× |
| `maxsat_v30_eval_hash` | 91.1 | 93.4 | 1.025× |

## Reproduce V6.2 Qualification

```sh
python3 benchmarks/v6_2/eval.py --base-include /path/to/v61/include --base-sha 36c276ee6f59a6ea877e130967d5d693acf664ba --work-dir /tmp/v62-qual
python3 -O benchmarks/v6_2/report.py --check
```
