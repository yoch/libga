# libga V6.2: Adaptive Sparse TSP, Real-Time Deadline Control & Workspace Hardening Qualification

Direct A/B qualification comparing exact **V6.1 baseline** (`36c276ee6f59`) against **V6.2** (`sources_digest: 552ce73580f4`) on `macOS-27.2.1-arm64-arm-64bit-Mach-O` (`Apple clang version 21.0.0 (clang-2100.5.3.3)`, `-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Werror`).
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
| `uniform` | 2,001 | 1.46 ms (±0.97) | **1.62 ms** (±1.58) | **0.90×** | `uniform_grid` | cell=13 | 71,377 | 94,611 |
| `uniform` | 4,000 | 2.91 ms (±0.11) | **3.12 ms** (±0.08) | **0.93×** | `uniform_grid` | cell=11 | 144,625 | 198,093 |
| `uniform` | 8,000 | 6.20 ms (±0.10) | **6.43 ms** (±0.17) | **0.96×** | `uniform_grid` | cell=12 | 289,392 | 411,454 |
| `uniform` | 15,000 | 12.11 ms (±0.08) | **12.10 ms** (±0.19) | **1.00×** | `uniform_grid` | cell=13 | 538,445 | 795,338 |
| `clustered` | 15,000 | 39.51 ms (±0.69) | **15.18 ms** (±0.84) | **2.60×** | `kdtree` | depth=11 | 667,660 | 625,029 |
| `collinear` | 15,000 | 28.32 ms (±0.53) | **7.07 ms** (±0.15) | **4.00×** | `kdtree` | depth=11 | 507,795 | 99,453 |
| `anisotropic` | 15,000 | 342.09 ms (±3.36) | **9.26 ms** (±0.17) | **36.95×** | `kdtree` | depth=11 | 511,799 | 129,178 |
| `coincident` | 15,000 | 191.75 ms (±7.96) | **0.25 ms** (±0.02) | **761.69×** | `coincident_fast` | coinc | 0 | 0 |
| `single_outlier` | 15,000 | 265.19 ms (±2.42) | **15.27 ms** (±0.99) | **17.37×** | `kdtree` | depth=11 | 669,492 | 649,370 |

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
| Search `0.5 s` | `uniform` | 902418.4 | **902418.4** | 0.03 / 0.04 ms | **0.03 / 0.04 ms** | `engine_initialize` |
| Search `0.5 s` | `clustered` | 132729.1 | **132729.1** | 3.59 / 5.81 ms | **0.03 / 0.03 ms** | `engine_initialize` |
| Search `0.5 s` | `collinear` | 19995.7 | **19995.7** | 0.58 / 1.66 ms | **0.04 / 0.06 ms** | `engine_initialize` |
| Search `0.5 s` | `anisotropic` | 3152735.1 | **3152735.1** | 0.04 / 0.05 ms | **0.03 / 0.04 ms** | `engine_initialize` |
| Search `0.5 s` | `coincident` | 0.0 | **0.0** | 84.03 / 85.61 ms | **0.03 / 0.06 ms** | `evolution_loop` |
| Search `0.5 s` | `single_outlier` | 28293029.6 | **28293029.6** | 0.37 / 1.03 ms | **0.03 / 0.03 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `uniform` | 902418.4 | **902418.4** | 0.03 / 0.04 ms | **0.03 / 0.04 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `clustered` | 132729.1 | **132729.1** | 0.36 / 1.01 ms | **0.04 / 0.04 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `collinear` | 19995.7 | **19995.7** | 0.14 / 0.23 ms | **0.04 / 0.04 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `anisotropic` | 3153482.3 | **3152735.1** | 2.86 / 8.52 ms | **0.03 / 0.04 ms** | `engine_initialize` |
| Total E2E `0.5 s` | `coincident` | 0.0 | **0.0** | 116.01 / 119.09 ms | **0.02 / 0.02 ms** | `evolution_loop` |
| Total E2E `0.5 s` | `single_outlier` | 28293035.8 | **28293029.6** | 0.03 / 0.04 ms | **0.03 / 0.04 ms** | `engine_initialize` |

## 3. Direct Timed Surrogate Overshoot & Quality A/B (V6.1 vs V6.2, `T = 150 × c`, 3 Seeds AB/BA)

Scope caveat (`G03`, `R2-E06`): results apply specifically to the 4 tested benchmarks, dimensions (`6–10D`), calibrated synthetic busy-wait costs, 3 seeds, and measurement hardware (`engine construction excluded`; quality measured strictly on incumbents completed before `T`). Observed **0/180** post-deadline evaluation starts in V6.2 (vs **300** in V6.1) is an empirical result for this campaign, not a hard real-time guarantee against OS preemption. Table 3a summarizes across all 4 benchmarks for all 3 cost levels (`100 µs`, `1 ms`, `5 ms`); Table 3b breaks out per-benchmark results at `1 ms` and `5 ms`. Paired score difference `V6.2 − V6.1` is negative when V6.2 achieves a lower (better) minimization score.

### 3a. Summary Across 4 Benchmarks (12 Runs per Cost × Solver)

| Cost $c$ (`T`) | Solver | V6.1 Overshoot Mean / Max (Post-DL Evals) | **V6.2 Overshoot Mean / Max (Post-DL Evals)** |
|---|---|---:|---:|
| 100 µs (`15 ms`) | `lshade` | 0.29 / 0.40 ms (30) | **0.04 / 0.08 ms** (0) |
| 100 µs (`15 ms`) | `sepcma` | 0.15 / 0.34 ms (12) | **0.05 / 0.08 ms** (0) |
| 100 µs (`15 ms`) | `bo` | 0.15 / 0.24 ms (10) | **0.01 / 0.06 ms** (0) |
| 100 µs (`15 ms`) | `sa-lshade` | 0.37 / 0.65 ms (33) | **0.03 / 0.09 ms** (0) |
| 100 µs (`15 ms`) | `sa-sepcma` | 0.73 / 1.11 ms (81) | **0.06 / 0.10 ms** (0) |
| 1 ms (`150 ms`) | `lshade` | 2.54 / 3.03 ms (30) | **0.05 / 0.08 ms** (0) |
| 1 ms (`150 ms`) | `sepcma` | 0.80 / 3.04 ms (9) | **0.05 / 0.06 ms** (0) |
| 1 ms (`150 ms`) | `bo` | 0.69 / 1.43 ms (2) | **0.21 / 0.96 ms** (0) |
| 1 ms (`150 ms`) | `sa-lshade` | 1.74 / 2.29 ms (17) | **0.34 / 0.99 ms** (0) |
| 1 ms (`150 ms`) | `sa-sepcma` | 1.87 / 4.14 ms (21) | **0.90 / 0.96 ms** (0) |
| 5 ms (`750 ms`) | `lshade` | 12.56 / 15.06 ms (30) | **0.12 / 0.49 ms** (0) |
| 5 ms (`750 ms`) | `sepcma` | 3.87 / 15.08 ms (9) | **0.09 / 0.26 ms** (0) |
| 5 ms (`750 ms`) | `bo` | 3.24 / 5.03 ms (1) | **1.55 / 4.97 ms** (0) |
| 5 ms (`750 ms`) | `sa-lshade` | 4.73 / 12.09 ms (6) | **2.29 / 3.48 ms** (0) |
| 5 ms (`750 ms`) | `sa-sepcma` | 5.05 / 17.07 ms (9) | **1.18 / 2.82 ms** (0) |

### 3b. Per-Benchmark Breakdown (`1 ms` and `5 ms`)

| Benchmark | Cost $c$ | Solver | V6.1 Overshoot Mean / Max (Post-DL Evals) | **V6.2 Overshoot Mean / Max (Post-DL Evals)** | Paired Score Diff `V6.2 − V6.1` |
|---|---:|---|---:|---:|---:|
| `hartmann6` | 1 ms | `lshade` | 3.03 / 3.03 ms (9) | **0.04 / 0.05 ms** (0) | +0 |
| `hartmann6` | 1 ms | `sepcma` | 3.04 / 3.04 ms (9) | **0.04 / 0.05 ms** (0) | +0 |
| `hartmann6` | 1 ms | `bo` | 0.25 / 0.43 ms (0) | **0.55 / 0.96 ms** (0) | -0.003607 |
| `hartmann6` | 1 ms | `sa-lshade` | 2.13 / 2.17 ms (6) | **0.48 / 0.94 ms** (0) | +0.01774 |
| `hartmann6` | 1 ms | `sa-sepcma` | 4.13 / 4.14 ms (12) | **0.92 / 0.96 ms** (0) | -0.01054 |
| `hartmann6` | 5 ms | `lshade` | 15.05 / 15.06 ms (9) | **0.06 / 0.06 ms** (0) | +0 |
| `hartmann6` | 5 ms | `sepcma` | 15.06 / 15.08 ms (9) | **0.05 / 0.06 ms** (0) | +0 |
| `hartmann6` | 5 ms | `bo` | 2.72 / 2.79 ms (0) | **0.35 / 0.43 ms** (0) | -0.003547 |
| `hartmann6` | 5 ms | `sa-lshade` | 2.15 / 2.23 ms (0) | **2.28 / 2.39 ms** (0) | +0.01073 |
| `hartmann6` | 5 ms | `sa-sepcma` | 16.50 / 17.07 ms (9) | **1.00 / 1.05 ms** (0) | -0.01054 |
| `oscillator8` | 1 ms | `lshade` | 3.03 / 3.03 ms (9) | **0.05 / 0.06 ms** (0) | +0 |
| `oscillator8` | 1 ms | `sepcma` | 0.06 / 0.08 ms (0) | **0.05 / 0.05 ms** (0) | +0 |
| `oscillator8` | 1 ms | `bo` | 0.98 / 1.43 ms (2) | **0.26 / 0.76 ms** (0) | -0.01007 |
| `oscillator8` | 1 ms | `sa-lshade` | 0.50 / 0.82 ms (0) | **0.19 / 0.42 ms** (0) | +0.03823 |
| `oscillator8` | 1 ms | `sa-sepcma` | 1.14 / 1.21 ms (3) | **0.87 / 0.89 ms** (0) | +0.0003853 |
| `oscillator8` | 5 ms | `lshade` | 15.05 / 15.06 ms (9) | **0.06 / 0.07 ms** (0) | +0 |
| `oscillator8` | 5 ms | `sepcma` | 0.18 / 0.40 ms (0) | **0.08 / 0.12 ms** (0) | +0 |
| `oscillator8` | 5 ms | `bo` | 2.89 / 3.07 ms (0) | **3.62 / 4.97 ms** (0) | -0.01474 |
| `oscillator8` | 5 ms | `sa-lshade` | 12.07 / 12.09 ms (6) | **2.11 / 2.13 ms** (0) | +0.03562 |
| `oscillator8` | 5 ms | `sa-sepcma` | 1.08 / 1.09 ms (0) | **0.85 / 0.87 ms** (0) | +0.0003853 |
| `ackley10` | 1 ms | `lshade` | 2.04 / 2.04 ms (6) | **0.05 / 0.05 ms** (0) | +0 |
| `ackley10` | 1 ms | `sepcma` | 0.06 / 0.06 ms (0) | **0.06 / 0.06 ms** (0) | +0 |
| `ackley10` | 1 ms | `bo` | 0.72 / 0.75 ms (0) | **0.01 / 0.03 ms** (0) | +0.3611 |
| `ackley10` | 1 ms | `sa-lshade` | 2.12 / 2.28 ms (5) | **0.32 / 0.94 ms** (0) | +0.4164 |
| `ackley10` | 1 ms | `sa-sepcma` | 1.11 / 1.12 ms (3) | **0.87 / 0.91 ms** (0) | +0.07871 |
| `ackley10` | 5 ms | `lshade` | 10.06 / 10.07 ms (6) | **0.21 / 0.49 ms** (0) | +0 |
| `ackley10` | 5 ms | `sepcma` | 0.07 / 0.08 ms (0) | **0.14 / 0.26 ms** (0) | +0 |
| `ackley10` | 5 ms | `bo` | 2.94 / 3.83 ms (0) | **1.58 / 3.05 ms** (0) | +0.4856 |
| `ackley10` | 5 ms | `sa-lshade` | 2.39 / 2.78 ms (0) | **2.61 / 3.48 ms** (0) | +0.4937 |
| `ackley10` | 5 ms | `sa-sepcma` | 1.41 / 1.56 ms (0) | **1.24 / 1.60 ms** (0) | +0.07871 |
| `rosenbrock10` | 1 ms | `lshade` | 2.04 / 2.06 ms (6) | **0.05 / 0.08 ms** (0) | +0 |
| `rosenbrock10` | 1 ms | `sepcma` | 0.05 / 0.06 ms (0) | **0.05 / 0.06 ms** (0) | +0 |
| `rosenbrock10` | 1 ms | `bo` | 0.83 / 0.87 ms (0) | **0.01 / 0.02 ms** (0) | -11.89 |
| `rosenbrock10` | 1 ms | `sa-lshade` | 2.22 / 2.29 ms (6) | **0.36 / 0.99 ms** (0) | -8.341 |
| `rosenbrock10` | 1 ms | `sa-sepcma` | 1.12 / 1.12 ms (3) | **0.92 / 0.94 ms** (0) | -12.42 |
| `rosenbrock10` | 5 ms | `lshade` | 10.07 / 10.09 ms (6) | **0.16 / 0.38 ms** (0) | +0 |
| `rosenbrock10` | 5 ms | `sepcma` | 0.15 / 0.34 ms (0) | **0.07 / 0.08 ms** (0) | +0 |
| `rosenbrock10` | 5 ms | `bo` | 4.40 / 5.03 ms (1) | **0.67 / 0.72 ms** (0) | -11.01 |
| `rosenbrock10` | 5 ms | `sa-lshade` | 2.30 / 2.43 ms (0) | **2.16 / 2.24 ms** (0) | -6.256 |
| `rosenbrock10` | 5 ms | `sa-sepcma` | 1.19 / 1.30 ms (0) | **1.61 / 2.82 ms** (0) | -12.42 |

## 4. Intra-Loop Fast-to-Slow Bimodal Transition (`A01`: 260 Fast Evals → 3 ms Evals, `35 ms` Budget, 3 Seeds AB/BA)

Inside a single `run()` loop (`init_pop = 300` / `lambda = 300`, zero `reset_poll()` calls), the first 260 calls return in ~100 ns (ramping adaptive `tick()` masks to 1023) before call #261 suddenly switches to 3 ms/eval. `evaluation_tick()` checks `Clock::now()` unconditionally at every black-box evaluation boundary, eliminating intra-loop mask lag.

| Solver | V6.1 Overshoot Mean / Max (Post-DL Evals) | **V6.2 Overshoot Mean / Max (Post-DL Evals)** |
|---|---:|---:|
| `lshade` | 85.03 / 85.04 ms (84) | **1.01 / 1.01 ms** (0) |
| `sepcma` | 85.06 / 85.06 ms (84) | **1.05 / 1.05 ms** (0) |
| `bo` | 85.27 / 85.27 ms (84) | **1.23 / 1.24 ms** (0) |
| `sa-lshade` | 85.24 / 85.25 ms (84) | **1.21 / 1.22 ms** (0) |
| `sa-sepcma` | 85.30 / 85.30 ms (84) | **1.24 / 1.24 ms** (0) |

## 5. Interruptible Rank-GP Fit Across All Costly Phases (`A02a`, `R2-A02`, `R2-E05`, `1 ms` Deadline Across $M = 96..2048$)

| Archive Size $M$ | Full `fit()` (ms) | Timed `1 ms` `fit(&budget)` (ms) | Aborted | `ready()` After Abort | Recovery Oracle Max Err | Clean Recovery |
|---:|---:|---:|:---:|:---:|---:|:---:|
| 96 | 0.06 | **0.00** | NO | `true` | 0.00e+00 | PASS |
| 256 | 0.98 | **0.00** | NO | `true` | 0.00e+00 | PASS |
| 512 | 8.30 | **0.00** | NO | `true` | 0.00e+00 | PASS |
| 1024 | 74.59 | **0.00** | NO | `true` | 0.00e+00 | PASS |
| 2048 | 686.73 | **0.00** | NO | `true` | 0.00e+00 | PASS |

## 6. Workspace Precondition Validator Overhead (`F04`, 5-Rep AB/BA Median ns/op on Small Kernels)

| Micro-Kernel | V6.1 Median (ns/op) | V6.2 Median (ns/op) | Ratio `V6.2 / V6.1` |
|---|---:|---:|---:|
| `tsp_n20_eval_dist` | 20.9 | 22.8 | 1.092× |
| `gcp_v15_eval_hash` | 36.9 | 31.9 | 0.863× |
| `pfsp_10x4_eval_hash` | 20.9 | 18.0 | 0.862× |
| `qap_n12_eval_delta` | 70.9 | 56.5 | 0.796× |
| `maxsat_v30_eval_hash` | 90.5 | 98.0 | 1.084× |

## Reproduce V6.2 Qualification

```sh
python3 benchmarks/v6_2/eval.py --base-include /path/to/v61/include --base-sha 36c276ee6f59a6ea877e130967d5d693acf664ba --work-dir /tmp/v62-qual
python3 -O benchmarks/v6_2/report.py --verify-git-ref --check
```
