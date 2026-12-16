# libga V6.2: Adaptive Sparse TSP, Real-Time Deadline Control & Workspace Hardening Qualification

Direct A/B qualification comparing exact **V6.1 baseline** (`36c276ee6f59`) against **V6.2** (`sources_digest: 0bd2c07ab391`) on `macOS-27.2.1-arm64-arm-64bit-Mach-O` (`Apple clang version 21.0.0 (clang-2100.5.3.3)`, `-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Werror`).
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
| `uniform` | 2,001 | 1.70 ms (±0.47) | **1.83 ms** (±0.84) | **0.93×** | `uniform_grid` | cell=13 | 71,377 | 94,611 |
| `uniform` | 4,000 | 2.83 ms (±0.07) | **3.08 ms** (±0.06) | **0.92×** | `uniform_grid` | cell=11 | 144,625 | 198,093 |
| `uniform` | 8,000 | 6.14 ms (±0.09) | **6.28 ms** (±0.10) | **0.98×** | `uniform_grid` | cell=12 | 289,392 | 411,454 |
| `uniform` | 15,000 | 11.85 ms (±0.09) | **11.92 ms** (±0.08) | **0.99×** | `uniform_grid` | cell=13 | 538,445 | 795,338 |
| `clustered` | 15,000 | 38.87 ms (±0.20) | **15.04 ms** (±0.19) | **2.58×** | `kdtree` | depth=11 | 667,660 | 625,029 |
| `collinear` | 15,000 | 28.05 ms (±0.41) | **6.97 ms** (±0.13) | **4.03×** | `kdtree` | depth=11 | 507,795 | 99,453 |
| `anisotropic` | 15,000 | 344.90 ms (±6.75) | **9.29 ms** (±1.15) | **37.14×** | `kdtree` | depth=11 | 511,799 | 129,178 |
| `coincident` | 15,000 | 193.10 ms (±4.92) | **0.25 ms** (±0.03) | **777.96×** | `coincident_fast` | coinc | 0 | 0 |
| `single_outlier` | 15,000 | 263.70 ms (±0.42) | **15.01 ms** (±1.40) | **17.57×** | `kdtree` | depth=11 | 669,492 | 649,370 |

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
| Search `0.5 s` | `uniform` | 902418.4 | **902418.4** | 0.92 / 2.69 ms | **0.03 / 0.03 ms** | `engine_initialize` |
| Search `0.5 s` | `clustered` | 132729.1 | **132729.1** | 0.03 / 0.04 ms | **0.60 / 1.72 ms** | `engine_initialize` |
| Search `0.5 s` | `collinear` | 19995.7 | **19995.7** | 0.05 / 0.08 ms | **2.59 / 7.70 ms** | `engine_initialize` |
| Search `0.5 s` | `anisotropic` | 3152735.1 | **3152735.1** | 0.03 / 0.03 ms | **0.03 / 0.04 ms** | `engine_initialize` |
| Search `0.5 s` | `coincident` | 0.0 | **0.0** | 72.65 / 73.44 ms | **0.02 / 0.02 ms** | `evolution_loop` |
| Search `0.5 s` | `single_outlier` | 28293029.6 | **28293029.6** | 0.03 / 0.03 ms | **2.75 / 5.42 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `uniform` | 902418.4 | **902418.4** | 0.44 / 1.26 ms | **0.03 / 0.03 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `clustered` | 132729.1 | **132729.1** | 0.03 / 0.04 ms | **3.33 / 9.93 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `collinear` | 19995.7 | **19995.7** | 0.05 / 0.08 ms | **0.03 / 0.03 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `anisotropic` | 3153482.3 | **3152735.1** | 0.04 / 0.05 ms | **0.03 / 0.03 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `coincident` | 0.0 | **0.0** | 108.46 / 112.95 ms | **0.02 / 0.02 ms** | `evolution_loop` |
| Total E2E `0.5 s` | `single_outlier` | 28293035.8 | **28293029.6** | 0.03 / 0.03 ms | **0.03 / 0.03 ms** | `engine_initialize` |

## 3. Direct Timed Surrogate Overshoot & Quality A/B (V6.1 vs V6.2, `T = 150 × c`, 3 Seeds AB/BA)

Scope caveat (`G03`, `R2-E06`): results apply specifically to the 4 tested benchmarks, dimensions (`6–10D`), calibrated synthetic busy-wait costs, 3 seeds, and measurement hardware (`engine construction excluded`; quality measured strictly on incumbents completed before `T`). Observed **0/180** post-deadline evaluation starts in V6.2 (vs **326** in V6.1) is an empirical result for this campaign, not a hard real-time guarantee against OS preemption. Table 3a summarizes across all 4 benchmarks for all 3 cost levels (`100 µs`, `1 ms`, `5 ms`); Table 3b breaks out per-benchmark results at `1 ms` and `5 ms`. Paired score difference `V6.2 − V6.1` is negative when V6.2 achieves a lower (better) minimization score.

### 3a. Summary Across 4 Benchmarks (12 Runs per Cost × Solver)

| Cost $c$ (`T`) | Solver | V6.1 Overshoot Mean / Max (Post-DL Evals) | **V6.2 Overshoot Mean / Max (Post-DL Evals)** |
|---|---|---:|---:|
| 100 µs (`15 ms`) | `lshade` | 0.28 / 0.34 ms (30) | **0.03 / 0.04 ms** (0) |
| 100 µs (`15 ms`) | `sepcma` | 0.12 / 0.34 ms (9) | **0.05 / 0.09 ms** (0) |
| 100 µs (`15 ms`) | `bo` | 0.23 / 0.34 ms (10) | **0.03 / 0.09 ms** (0) |
| 100 µs (`15 ms`) | `sa-lshade` | 0.40 / 0.75 ms (36) | **0.04 / 0.09 ms** (0) |
| 100 µs (`15 ms`) | `sa-sepcma` | 0.89 / 1.10 ms (99) | **0.06 / 0.11 ms** (0) |
| 1 ms (`150 ms`) | `lshade` | 2.55 / 3.20 ms (30) | **0.08 / 0.16 ms** (0) |
| 1 ms (`150 ms`) | `sepcma` | 0.84 / 3.18 ms (9) | **0.06 / 0.12 ms** (0) |
| 1 ms (`150 ms`) | `bo` | 0.74 / 1.29 ms (5) | **0.62 / 0.97 ms** (0) |
| 1 ms (`150 ms`) | `sa-lshade` | 2.32 / 4.00 ms (23) | **0.48 / 0.97 ms** (0) |
| 1 ms (`150 ms`) | `sa-sepcma` | 1.85 / 4.13 ms (21) | **0.86 / 0.90 ms** (0) |
| 5 ms (`750 ms`) | `lshade` | 12.55 / 15.06 ms (30) | **0.10 / 0.62 ms** (0) |
| 5 ms (`750 ms`) | `sepcma` | 3.81 / 15.05 ms (9) | **0.06 / 0.07 ms** (0) |
| 5 ms (`750 ms`) | `bo` | 2.77 / 3.28 ms (0) | **1.77 / 4.33 ms** (0) |
| 5 ms (`750 ms`) | `sa-lshade` | 4.63 / 12.01 ms (6) | **2.07 / 2.40 ms** (0) |
| 5 ms (`750 ms`) | `sa-sepcma` | 4.87 / 16.17 ms (9) | **0.89 / 0.96 ms** (0) |

### 3b. Per-Benchmark Breakdown (`1 ms` and `5 ms`)

| Benchmark | Cost $c$ | Solver | V6.1 Overshoot Mean / Max (Post-DL Evals) | **V6.2 Overshoot Mean / Max (Post-DL Evals)** | Paired Score Diff `V6.2 − V6.1` |
|---|---:|---|---:|---:|---:|
| `hartmann6` | 1 ms | `lshade` | 3.09 / 3.20 ms (9) | **0.09 / 0.15 ms** (0) | +0 |
| `hartmann6` | 1 ms | `sepcma` | 3.09 / 3.18 ms (9) | **0.04 / 0.04 ms** (0) | +0 |
| `hartmann6` | 1 ms | `bo` | 1.17 / 1.25 ms (3) | **0.88 / 0.97 ms** (0) | -0.003607 |
| `hartmann6` | 1 ms | `sa-lshade` | 2.13 / 2.21 ms (6) | **0.33 / 0.82 ms** (0) | +0.01774 |
| `hartmann6` | 1 ms | `sa-sepcma` | 4.12 / 4.13 ms (12) | **0.84 / 0.86 ms** (0) | -0.01054 |
| `hartmann6` | 5 ms | `lshade` | 15.04 / 15.04 ms (9) | **0.05 / 0.05 ms** (0) | +0 |
| `hartmann6` | 5 ms | `sepcma` | 15.04 / 15.05 ms (9) | **0.05 / 0.05 ms** (0) | +0 |
| `hartmann6` | 5 ms | `bo` | 2.70 / 2.91 ms (0) | **2.64 / 2.80 ms** (0) | -0.003547 |
| `hartmann6` | 5 ms | `sa-lshade` | 2.14 / 2.17 ms (0) | **2.15 / 2.40 ms** (0) | +0.01073 |
| `hartmann6` | 5 ms | `sa-sepcma` | 16.16 / 16.17 ms (9) | **0.86 / 0.88 ms** (0) | -0.01054 |
| `oscillator8` | 1 ms | `lshade` | 3.03 / 3.03 ms (9) | **0.07 / 0.14 ms** (0) | +0 |
| `oscillator8` | 1 ms | `sepcma` | 0.05 / 0.05 ms (0) | **0.08 / 0.12 ms** (0) | +0 |
| `oscillator8` | 1 ms | `bo` | 1.07 / 1.29 ms (2) | **0.05 / 0.13 ms** (0) | -0.01007 |
| `oscillator8` | 1 ms | `sa-lshade` | 2.84 / 4.00 ms (6) | **0.32 / 0.94 ms** (0) | +0.0369 |
| `oscillator8` | 1 ms | `sa-sepcma` | 1.05 / 1.06 ms (3) | **0.83 / 0.86 ms** (0) | +0.0003853 |
| `oscillator8` | 5 ms | `lshade` | 15.05 / 15.06 ms (9) | **0.24 / 0.62 ms** (0) | +0 |
| `oscillator8` | 5 ms | `sepcma` | 0.05 / 0.06 ms (0) | **0.06 / 0.07 ms** (0) | +0 |
| `oscillator8` | 5 ms | `bo` | 2.27 / 2.75 ms (0) | **4.15 / 4.33 ms** (0) | -0.01474 |
| `oscillator8` | 5 ms | `sa-lshade` | 11.99 / 12.01 ms (6) | **1.94 / 1.95 ms** (0) | +0.03562 |
| `oscillator8` | 5 ms | `sa-sepcma` | 1.06 / 1.07 ms (0) | **0.85 / 0.89 ms** (0) | +0.0003853 |
| `ackley10` | 1 ms | `lshade` | 2.06 / 2.09 ms (6) | **0.13 / 0.16 ms** (0) | +0 |
| `ackley10` | 1 ms | `sepcma` | 0.16 / 0.35 ms (0) | **0.08 / 0.10 ms** (0) | +0 |
| `ackley10` | 1 ms | `bo` | 0.33 / 0.36 ms (0) | **0.73 / 0.80 ms** (0) | +0.3611 |
| `ackley10` | 1 ms | `sa-lshade` | 2.10 / 2.24 ms (5) | **0.61 / 0.86 ms** (0) | +0.4164 |
| `ackley10` | 1 ms | `sa-sepcma` | 1.10 / 1.10 ms (3) | **0.86 / 0.90 ms** (0) | +0.07871 |
| `ackley10` | 5 ms | `lshade` | 10.06 / 10.08 ms (6) | **0.06 / 0.06 ms** (0) | +0 |
| `ackley10` | 5 ms | `sepcma` | 0.07 / 0.07 ms (0) | **0.06 / 0.07 ms** (0) | +0 |
| `ackley10` | 5 ms | `bo` | 3.14 / 3.28 ms (0) | **0.07 / 0.13 ms** (0) | +0.4856 |
| `ackley10` | 5 ms | `sa-lshade` | 2.13 / 2.25 ms (0) | **2.10 / 2.21 ms** (0) | +0.4937 |
| `ackley10` | 5 ms | `sa-sepcma` | 1.11 / 1.11 ms (0) | **0.91 / 0.96 ms** (0) | +0.07871 |
| `rosenbrock10` | 1 ms | `lshade` | 2.03 / 2.04 ms (6) | **0.04 / 0.04 ms** (0) | +0 |
| `rosenbrock10` | 1 ms | `sepcma` | 0.07 / 0.10 ms (0) | **0.05 / 0.06 ms** (0) | +0 |
| `rosenbrock10` | 1 ms | `bo` | 0.39 / 0.50 ms (0) | **0.83 / 0.91 ms** (0) | -11.89 |
| `rosenbrock10` | 1 ms | `sa-lshade` | 2.20 / 2.28 ms (6) | **0.65 / 0.97 ms** (0) | -8.341 |
| `rosenbrock10` | 1 ms | `sa-sepcma` | 1.11 / 1.12 ms (3) | **0.89 / 0.90 ms** (0) | -12.42 |
| `rosenbrock10` | 5 ms | `lshade` | 10.06 / 10.07 ms (6) | **0.05 / 0.06 ms** (0) | +0 |
| `rosenbrock10` | 5 ms | `sepcma` | 0.07 / 0.07 ms (0) | **0.07 / 0.07 ms** (0) | +0 |
| `rosenbrock10` | 5 ms | `bo` | 2.98 / 3.04 ms (0) | **0.21 / 0.26 ms** (0) | -11.01 |
| `rosenbrock10` | 5 ms | `sa-lshade` | 2.25 / 2.34 ms (0) | **2.10 / 2.19 ms** (0) | -6.256 |
| `rosenbrock10` | 5 ms | `sa-sepcma` | 1.13 / 1.14 ms (0) | **0.93 / 0.96 ms** (0) | -12.42 |

## 4. Intra-Loop Fast-to-Slow Bimodal Transition (`A01`: 260 Fast Evals → 3 ms Evals, `35 ms` Budget, 3 Seeds AB/BA)

Inside a single `run()` loop (`init_pop = 300` / `lambda = 300`, zero `reset_poll()` calls), the first 260 calls return in ~100 ns (ramping adaptive `tick()` masks to 1023) before call #261 suddenly switches to 3 ms/eval. `evaluation_tick()` checks `Clock::now()` unconditionally at every black-box evaluation boundary, eliminating intra-loop mask lag.

| Solver | V6.1 Overshoot Mean / Max (Post-DL Evals) | **V6.2 Overshoot Mean / Max (Post-DL Evals)** |
|---|---:|---:|
| `lshade` | 85.03 / 85.04 ms (84) | **1.02 / 1.02 ms** (0) |
| `sepcma` | 85.06 / 85.06 ms (84) | **1.04 / 1.05 ms** (0) |
| `bo` | 85.26 / 85.27 ms (84) | **1.22 / 1.22 ms** (0) |
| `sa-lshade` | 85.25 / 85.25 ms (84) | **1.20 / 1.20 ms** (0) |
| `sa-sepcma` | 85.29 / 85.29 ms (84) | **1.24 / 1.24 ms** (0) |

## 5. Interruptible Rank-GP Fit Across All Costly Phases (`A02a`, `R2-A02`, `R2-E05`, `1 ms` Deadline Across $M = 96..2048$)

| Archive Size $M$ | Full `fit()` (ms) | Timed `1 ms` `fit(&budget)` (ms) | Aborted | `ready()` After Abort | Recovery Oracle Max Err | Clean Recovery |
|---:|---:|---:|:---:|:---:|---:|:---:|
| 96 | 0.06 | **0.00** | NO | `true` | 0.00e+00 | PASS |
| 256 | 0.96 | **0.00** | NO | `true` | 0.00e+00 | PASS |
| 512 | 8.00 | **0.00** | NO | `true` | 0.00e+00 | PASS |
| 1024 | 71.70 | **0.00** | NO | `true` | 0.00e+00 | PASS |
| 2048 | 664.47 | **0.00** | NO | `true` | 0.00e+00 | PASS |

## 6. Workspace Precondition Validator Overhead (`F04`, 5-Rep AB/BA Median ns/op on Small Kernels)

| Micro-Kernel | V6.1 Median (ns/op) | V6.2 Median (ns/op) | Ratio `V6.2 / V6.1` |
|---|---:|---:|---:|
| `tsp_n20_eval_dist` | 21.1 | 22.7 | 1.075× |
| `gcp_v15_eval_hash` | 36.1 | 28.5 | 0.790× |
| `pfsp_10x4_eval_hash` | 20.3 | 17.7 | 0.869× |
| `qap_n12_eval_delta` | 70.4 | 55.0 | 0.781× |
| `maxsat_v30_eval_hash` | 89.7 | 94.4 | 1.052× |

## Reproduce V6.2 Qualification

```sh
python3 benchmarks/v6_2/eval.py --base-include /path/to/v61/include --base-sha 36c276ee6f59a6ea877e130967d5d693acf664ba --work-dir /tmp/v62-qual
python3 -O benchmarks/v6_2/report.py --verify-git-ref --check
```
