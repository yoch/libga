# libga V6.2: Adaptive Sparse TSP, Real-Time Deadline Control & Workspace Hardening Qualification

Direct A/B qualification comparing exact **V6.1 baseline** (`36c276ee6f59`) against **V6.2** (`sources_digest: c62a1339ba80`) on `macOS-27.2.1-arm64-arm-64bit-Mach-O` (`Apple clang version 21.0.0 (clang-2100.5.3.3)`, `-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Werror`).
All A/B benchmarks execute in **per-repetition / per-seed alternating AB/BA paired order**, retain every individual per-rep and per-seed observation in `benchmarks/v6_2/results.json`, and verify **0 hot-loop allocations**.

## Equivalence & Contract Classification

| Component | Contract Classification | Verified Property |
|---|---|---|
| Fixed work `Budget(work)` | **Bit-exact preserved** | Zero clock reads (`AuditSimClock::now_calls == 0`); identical 5-slice checkpoints, final state, and counters vs V6.1 on non-coincident TSP and continuous/surrogate engines |
| Sparse TSP KD-tree & contiguous grid | **Exact k-NN preserved** | Bit-identical neighbor IDs & 64-bit IEEE-754 distances under `pair_distance()` vs V6.1 (`nb_fp` identical across all $N$ vertices) |
| Sparse TSP `all_coincident_` fast-path | **Intentional trajectory change** | Identical globally optimal length `0.0` and exact `nb_fp`; replaces quadratic construction/NN init with $O(N \cdot k)$ build, $O(N)$ init, and $O(1)$/`O(N)` `improve()` |
| Timed `Budget(start, seconds)` | **Cooperative deadline (not hard real-time)** | `evaluation_tick()` polls unconditionally immediately before `problem_.evaluate()` on all 5 continuous/surrogate engines (no hard real-time guarantee against OS preemption or uninterruptible user evaluators); `tick()` adapts 1/1..1/1024 on fine combinatorial kernels; zero phantom ticks on aborted surrogate steps |
| Surrogate anti-starvation fallback | **Explicit per-engine granularity** | Evaluation-level fallback (1 step) on `BayesOpt` and `SurrogateLShade` (`refit_interval >= 1`); generation-level refit bypass on `SurrogateLShade` (`refit_interval == 0`); generation-level unscreened fallback on `SurrogateSepCmaEs` (preserving `eff_chi`). Requires a slice long enough for minimal candidate preparation + 1 evaluation |
| Problem `Workspace` validators & `owner_id` | **Behavior unchanged on valid inputs** | Rejects mismatched `Workspace`/genome sizes with `std::invalid_argument`; auto-resets persistent `Tsp`/`Cvrp` scratch state (including `Tsp::on_polished()`) on cross-instance reuse |
| Standalone CodinGame TSP export | **Byte-exact preserved** | **99,503 bytes** (`cmp -s` identical to V6.1 `codingame/travelling_salesman.cpp`) |

## 1. Adaptive Sparse TSP Build Times (7-Rep Per-Rep AB/BA Median ± IQR) & Builder Diagnostics

Note (`R2-C03`): `SparseBuildStats` counters are incremented only during one-time construction (zero hot-loop search overhead).

| Distribution | $N$ | V6.1 Build Median (IQR) | **V6.2 Build Median (IQR)** | Speedup | V6.2 Builder | Max Cell / KD Depth | Exact Dist Evals | Sq-Rejected |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `uniform` | 2,001 | 1.71 ms (±0.61) | **1.88 ms** (±0.88) | **0.91×** | `uniform_grid` | cell=13 | 71,377 | 94,611 |
| `uniform` | 4,000 | 2.85 ms (±0.05) | **3.04 ms** (±0.10) | **0.94×** | `uniform_grid` | cell=11 | 144,625 | 198,093 |
| `uniform` | 8,000 | 6.11 ms (±0.08) | **6.29 ms** (±0.15) | **0.97×** | `uniform_grid` | cell=12 | 289,392 | 411,454 |
| `uniform` | 15,000 | 11.87 ms (±0.09) | **11.92 ms** (±0.08) | **1.00×** | `uniform_grid` | cell=13 | 538,445 | 795,338 |
| `clustered` | 15,000 | 38.67 ms (±0.26) | **14.93 ms** (±0.22) | **2.59×** | `kdtree` | depth=11 | 667,660 | 625,029 |
| `collinear` | 15,000 | 27.77 ms (±0.24) | **6.93 ms** (±0.07) | **4.01×** | `kdtree` | depth=11 | 507,795 | 99,453 |
| `anisotropic` | 15,000 | 336.47 ms (±3.10) | **9.00 ms** (±0.07) | **37.39×** | `kdtree` | depth=11 | 511,799 | 129,178 |
| `coincident` | 15,000 | 190.34 ms (±4.47) | **0.23 ms** (±0.00) | **825.78×** | `coincident_fast` | coinc | 0 | 0 |
| `single_outlier` | 15,000 | 263.85 ms (±0.75) | **14.94 ms** (±0.15) | **17.67×** | `kdtree` | depth=11 | 669,492 | 649,370 |

## 2. Cross-Version Fixed-Work Equivalence & 15,000-City Search vs E2E Quality / Overshoot

### 2a. Fixed-Work Checkpoints, Final State & Counters Differential Check (`N = 2,005`, `work = 6M–40M`, 5 Slices, seed `701`, V6.1 vs V6.2)

| Distribution | Work | V6.1 Length | V6.2 Length | Children / Accepted (V6.1 vs V6.2) | Full-$N$ k-NN + Dist Match | 5-Slice Checkpoints & State Exact | Note |
|---|---:|---:|---:|---:|:---:|:---:|---|
| `uniform` | 6,000,000 | 333625.08 | 333625.08 | 29/24 vs 29/24 | YES | **YES** | Exact 5-slice step_fp, final tour, children, accepted, improvements & work |
| `clustered` | 6,000,000 | 62977.56 | 62977.56 | 22/16 vs 22/16 | YES | **YES** | Exact 5-slice step_fp, final tour, children, accepted, improvements & work |
| `anisotropic` | 40,000,000 | 2064166.39 | 2064166.39 | 8/4 vs 8/4 | YES | **YES** | Exact 5-slice step_fp, final tour, children, accepted, improvements & work |
| `coincident` | 6,000,000 | 0.00 | 0.00 | 147/0 vs 97/0 | YES | **NO (intentional)** | Optimal 0.0 preserved; fast-path init/improve |

### 2b. Equal-Search-Budget (`0.5 s` search) & Equal-Total-E2E-Budget (`0.5 s` including build) at $N = 15{,}000$ (3 Seeds AB/BA)

Note on overshoot phase decomposition (`G02`): at $N = 15{,}000$ with `0.5 s` budget, `Engine::initialize()` builds 24 nearest-neighbor tours (~7–8 ms each) sequentially before entering evolution (`stop_phase = engine_initialize`). Because `Tsp::initialize()` is an uninterruptible tour-construction step, if the `0.5 s` clock expires mid-`initialize()`, overshoot reflects that final single tour construction (~0–8 ms), independent of the candidate builder.

| Mode | Distribution | V6.1 Mean Length | **V6.2 Mean Length** | V6.1 Overshoot (Mean / Max) | **V6.2 Overshoot (Mean / Max)** | V6.2 Stop Phase |
|---|---|---:|---:|---:|---:|---|
| Search `0.5 s` | `uniform` | 902418.4 | **902418.4** | 0.04 / 0.04 ms | **2.84 / 4.48 ms** | `engine_initialize` |
| Search `0.5 s` | `clustered` | 132729.1 | **132729.1** | 0.03 / 0.04 ms | **3.17 / 9.46 ms** | `engine_initialize` |
| Search `0.5 s` | `collinear` | 19995.7 | **19995.7** | 0.06 / 0.08 ms | **0.03 / 0.04 ms** | `engine_initialize` |
| Search `0.5 s` | `anisotropic` | 3152735.1 | **3152735.1** | 2.12 / 6.28 ms | **0.04 / 0.04 ms** | `engine_initialize` |
| Search `0.5 s` | `coincident` | 0.0 | **0.0** | 73.43 / 81.31 ms | **0.02 / 0.02 ms** | `evolution_loop` |
| Search `0.5 s` | `single_outlier` | 28293029.6 | **28293029.6** | 0.03 / 0.03 ms | **3.17 / 5.90 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `uniform` | 902418.4 | **902418.4** | 0.03 / 0.03 ms | **0.03 / 0.03 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `clustered` | 132729.1 | **132729.1** | 0.03 / 0.03 ms | **2.99 / 8.90 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `collinear` | 19995.7 | **19995.7** | 0.08 / 0.10 ms | **0.03 / 0.04 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `anisotropic` | 3153482.3 | **3152735.1** | 0.58 / 1.68 ms | **0.04 / 0.04 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `coincident` | 0.0 | **0.0** | 112.07 / 114.73 ms | **0.02 / 0.02 ms** | `evolution_loop` |
| Total E2E `0.5 s` | `single_outlier` | 28293035.8 | **28293029.6** | 0.03 / 0.03 ms | **0.03 / 0.03 ms** | `engine_initialize` |

## 3. Direct Timed Surrogate Overshoot & Quality A/B (V6.1 vs V6.2, `T = 150 × c`, 3 Seeds AB/BA)

Scope caveat (`G03`, `R2-E06`): results apply specifically to the 4 tested benchmarks, dimensions (`6–10D`), calibrated synthetic busy-wait costs, 3 seeds, and measurement hardware (`engine construction excluded`; quality measured strictly on incumbents completed before `T`). Observed **0/180** post-deadline evaluation starts in V6.2 (vs **323** in V6.1) is an empirical result for this campaign, not a hard real-time guarantee against OS preemption. Table 3a summarizes across all 4 benchmarks for all 3 cost levels (`100 µs`, `1 ms`, `5 ms`); Table 3b breaks out per-benchmark results at `1 ms` and `5 ms`. Paired score difference `V6.2 − V6.1` is negative when V6.2 achieves a lower (better) minimization score.

### 3a. Summary Across 4 Benchmarks (12 Runs per Cost × Solver)

| Cost $c$ (`T`) | Solver | V6.1 Overshoot Mean / Max (Post-DL Evals) | **V6.2 Overshoot Mean / Max (Post-DL Evals)** |
|---|---|---:|---:|
| 100 µs (`15 ms`) | `lshade` | 0.28 / 0.34 ms (30) | **0.03 / 0.04 ms** (0) |
| 100 µs (`15 ms`) | `sepcma` | 0.12 / 0.34 ms (9) | **0.05 / 0.06 ms** (0) |
| 100 µs (`15 ms`) | `bo` | 0.22 / 0.34 ms (11) | **0.01 / 0.04 ms** (0) |
| 100 µs (`15 ms`) | `sa-lshade` | 0.34 / 0.65 ms (31) | **0.05 / 0.09 ms** (0) |
| 100 µs (`15 ms`) | `sa-sepcma` | 0.90 / 1.11 ms (99) | **0.05 / 0.10 ms** (0) |
| 1 ms (`150 ms`) | `lshade` | 2.56 / 3.09 ms (30) | **0.05 / 0.15 ms** (0) |
| 1 ms (`150 ms`) | `sepcma` | 0.82 / 3.07 ms (9) | **0.06 / 0.10 ms** (0) |
| 1 ms (`150 ms`) | `bo` | 0.63 / 1.34 ms (3) | **0.87 / 1.00 ms** (0) |
| 1 ms (`150 ms`) | `sa-lshade` | 2.59 / 4.01 ms (25) | **0.64 / 0.98 ms** (0) |
| 1 ms (`150 ms`) | `sa-sepcma` | 1.85 / 4.16 ms (21) | **0.79 / 0.93 ms** (0) |
| 5 ms (`750 ms`) | `lshade` | 12.56 / 15.08 ms (30) | **0.06 / 0.10 ms** (0) |
| 5 ms (`750 ms`) | `sepcma` | 3.81 / 15.07 ms (9) | **0.06 / 0.08 ms** (0) |
| 5 ms (`750 ms`) | `bo` | 3.27 / 5.08 ms (1) | **1.48 / 4.41 ms** (0) |
| 5 ms (`750 ms`) | `sa-lshade` | 4.62 / 12.01 ms (6) | **2.10 / 2.49 ms** (0) |
| 5 ms (`750 ms`) | `sa-sepcma` | 4.89 / 16.19 ms (9) | **0.89 / 0.98 ms** (0) |

### 3b. Per-Benchmark Breakdown (`1 ms` and `5 ms`)

| Benchmark | Cost $c$ | Solver | V6.1 Overshoot Mean / Max (Post-DL Evals) | **V6.2 Overshoot Mean / Max (Post-DL Evals)** | Paired Score Diff `V6.2 − V6.1` |
|---|---:|---|---:|---:|---:|
| `hartmann6` | 1 ms | `lshade` | 3.06 / 3.09 ms (9) | **0.04 / 0.06 ms** (0) | +0 |
| `hartmann6` | 1 ms | `sepcma` | 3.05 / 3.07 ms (9) | **0.05 / 0.07 ms** (0) | +0 |
| `hartmann6` | 1 ms | `bo` | 0.88 / 1.34 ms (2) | **0.93 / 1.00 ms** (0) | -0.003607 |
| `hartmann6` | 1 ms | `sa-lshade` | 2.12 / 2.14 ms (6) | **0.40 / 0.85 ms** (0) | +0.01774 |
| `hartmann6` | 1 ms | `sa-sepcma` | 4.14 / 4.16 ms (12) | **0.84 / 0.85 ms** (0) | -0.01054 |
| `hartmann6` | 5 ms | `lshade` | 15.05 / 15.05 ms (9) | **0.05 / 0.07 ms** (0) | +0 |
| `hartmann6` | 5 ms | `sepcma` | 15.05 / 15.07 ms (9) | **0.05 / 0.05 ms** (0) | +0 |
| `hartmann6` | 5 ms | `bo` | 2.07 / 2.28 ms (0) | **2.64 / 2.76 ms** (0) | -0.003547 |
| `hartmann6` | 5 ms | `sa-lshade` | 2.15 / 2.19 ms (0) | **2.24 / 2.49 ms** (0) | +0.01073 |
| `hartmann6` | 5 ms | `sa-sepcma` | 16.18 / 16.19 ms (9) | **0.89 / 0.91 ms** (0) | -0.01054 |
| `oscillator8` | 1 ms | `lshade` | 3.03 / 3.03 ms (9) | **0.04 / 0.04 ms** (0) | +0 |
| `oscillator8` | 1 ms | `sepcma` | 0.05 / 0.06 ms (0) | **0.05 / 0.06 ms** (0) | +0 |
| `oscillator8` | 1 ms | `bo` | 0.98 / 1.18 ms (1) | **1.00 / 1.00 ms** (0) | -0.01007 |
| `oscillator8` | 1 ms | `sa-lshade` | 3.98 / 4.01 ms (9) | **0.96 / 0.97 ms** (0) | +0.0369 |
| `oscillator8` | 1 ms | `sa-sepcma` | 1.05 / 1.05 ms (3) | **0.83 / 0.85 ms** (0) | +0.0003853 |
| `oscillator8` | 5 ms | `lshade` | 15.07 / 15.08 ms (9) | **0.07 / 0.10 ms** (0) | +0 |
| `oscillator8` | 5 ms | `sepcma` | 0.06 / 0.07 ms (0) | **0.07 / 0.08 ms** (0) | +0 |
| `oscillator8` | 5 ms | `bo` | 3.67 / 5.08 ms (1) | **2.95 / 4.41 ms** (0) | -0.01474 |
| `oscillator8` | 5 ms | `sa-lshade` | 11.98 / 12.01 ms (6) | **2.11 / 2.21 ms** (0) | +0.03562 |
| `oscillator8` | 5 ms | `sa-sepcma` | 1.08 / 1.10 ms (0) | **0.85 / 0.87 ms** (0) | +0.0003853 |
| `ackley10` | 1 ms | `lshade` | 2.06 / 2.09 ms (6) | **0.05 / 0.06 ms** (0) | +0 |
| `ackley10` | 1 ms | `sepcma` | 0.08 / 0.13 ms (0) | **0.07 / 0.10 ms** (0) | +0 |
| `ackley10` | 1 ms | `bo` | 0.29 / 0.37 ms (0) | **0.79 / 0.83 ms** (0) | +0.3611 |
| `ackley10` | 1 ms | `sa-lshade` | 2.09 / 2.24 ms (5) | **0.57 / 0.85 ms** (0) | +0.4164 |
| `ackley10` | 1 ms | `sa-sepcma` | 1.10 / 1.12 ms (3) | **0.87 / 0.91 ms** (0) | +0.07871 |
| `ackley10` | 5 ms | `lshade` | 10.06 / 10.07 ms (6) | **0.06 / 0.06 ms** (0) | +0 |
| `ackley10` | 5 ms | `sepcma` | 0.07 / 0.09 ms (0) | **0.07 / 0.08 ms** (0) | +0 |
| `ackley10` | 5 ms | `bo` | 3.30 / 3.39 ms (0) | **0.15 / 0.27 ms** (0) | +0.4856 |
| `ackley10` | 5 ms | `sa-lshade` | 2.13 / 2.26 ms (0) | **2.00 / 2.01 ms** (0) | +0.4937 |
| `ackley10` | 5 ms | `sa-sepcma` | 1.14 / 1.18 ms (0) | **0.89 / 0.92 ms** (0) | +0.07871 |
| `rosenbrock10` | 1 ms | `lshade` | 2.07 / 2.13 ms (6) | **0.07 / 0.15 ms** (0) | +0 |
| `rosenbrock10` | 1 ms | `sepcma` | 0.08 / 0.15 ms (0) | **0.07 / 0.10 ms** (0) | +0 |
| `rosenbrock10` | 1 ms | `bo` | 0.36 / 0.38 ms (0) | **0.74 / 0.75 ms** (0) | -11.89 |
| `rosenbrock10` | 1 ms | `sa-lshade` | 2.19 / 2.30 ms (5) | **0.64 / 0.98 ms** (0) | -8.341 |
| `rosenbrock10` | 1 ms | `sa-sepcma` | 1.12 / 1.13 ms (3) | **0.61 / 0.93 ms** (0) | -12.42 |
| `rosenbrock10` | 5 ms | `lshade` | 10.06 / 10.07 ms (6) | **0.05 / 0.06 ms** (0) | +0 |
| `rosenbrock10` | 5 ms | `sepcma` | 0.06 / 0.06 ms (0) | **0.06 / 0.06 ms** (0) | +0 |
| `rosenbrock10` | 5 ms | `bo` | 4.05 / 4.85 ms (0) | **0.17 / 0.23 ms** (0) | -11.01 |
| `rosenbrock10` | 5 ms | `sa-lshade` | 2.21 / 2.29 ms (0) | **2.04 / 2.10 ms** (0) | -6.256 |
| `rosenbrock10` | 5 ms | `sa-sepcma` | 1.15 / 1.15 ms (0) | **0.95 / 0.98 ms** (0) | -12.42 |

## 4. Intra-Loop Fast-to-Slow Bimodal Transition (`A01`: 260 Fast Evals → 3 ms Evals, `35 ms` Budget, 3 Seeds AB/BA)

Inside a single `run()` loop (`init_pop = 300` / `lambda = 300`, zero `reset_poll()` calls), the first 260 calls return in ~100 ns (ramping adaptive `tick()` masks to 1023) before call #261 suddenly switches to 3 ms/eval. `evaluation_tick()` checks `Clock::now()` unconditionally at every black-box evaluation boundary, eliminating intra-loop mask lag.

| Solver | V6.1 Overshoot Mean / Max (Post-DL Evals) | **V6.2 Overshoot Mean / Max (Post-DL Evals)** |
|---|---:|---:|
| `lshade` | 85.02 / 85.03 ms (84) | **1.01 / 1.01 ms** (0) |
| `sepcma` | 85.06 / 85.06 ms (84) | **1.05 / 1.05 ms** (0) |
| `bo` | 85.27 / 85.28 ms (84) | **1.23 / 1.24 ms** (0) |
| `sa-lshade` | 85.27 / 85.30 ms (84) | **1.21 / 1.22 ms** (0) |
| `sa-sepcma` | 85.30 / 85.30 ms (84) | **1.24 / 1.25 ms** (0) |

## 5. Interruptible Rank-GP Fit Across All Costly Phases (`A02a`, `R2-A02`, `R2-E05`, `1 ms` Deadline Across $M = 96..2048$)

| Archive Size $M$ | Full `fit()` (ms) | Timed `1 ms` `fit(&budget)` (ms) | Aborted | `ready()` After Abort | Recovery Oracle Max Err | Clean Recovery |
|---:|---:|---:|:---:|:---:|---:|:---:|
| 96 | 0.06 | **0.00** | NO | `true` | 0.00e+00 | PASS |
| 256 | 0.97 | **0.00** | NO | `true` | 0.00e+00 | PASS |
| 512 | 8.13 | **0.00** | NO | `true` | 0.00e+00 | PASS |
| 1024 | 72.65 | **0.00** | NO | `true` | 0.00e+00 | PASS |
| 2048 | 658.67 | **0.00** | NO | `true` | 0.00e+00 | PASS |

## 6. Workspace Precondition Validator Overhead (`F04`, 5-Rep AB/BA Median ns/op on Small Kernels)

| Micro-Kernel | V6.1 Median (ns/op) | V6.2 Median (ns/op) | Ratio `V6.2 / V6.1` |
|---|---:|---:|---:|
| `tsp_n20_eval_dist` | 20.8 | 22.7 | 1.093× |
| `gcp_v15_eval_hash` | 36.9 | 28.5 | 0.773× |
| `pfsp_10x4_eval_hash` | 20.5 | 17.6 | 0.857× |
| `qap_n12_eval_delta` | 69.7 | 54.7 | 0.785× |
| `maxsat_v30_eval_hash` | 88.2 | 92.8 | 1.051× |

## Reproduce V6.2 Qualification

```sh
python3 benchmarks/v6_2/eval.py --base-include /path/to/v61/include --base-sha 36c276ee6f59a6ea877e130967d5d693acf664ba --work-dir /tmp/v62-qual
python3 -O benchmarks/v6_2/report.py --verify-git-ref --check
```
