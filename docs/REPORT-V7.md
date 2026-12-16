# Libga V7 — Constrained, Parallel Batch-BO & Surrogate-Assisted Multi-Objective Qualification Report

This report verifies the three major algorithmic extensions introduced in Libga V7:
1. **Constrained black-box optimization (`g_k(x) <= 0`)**: `ConstrainedBayesOpt` (SCBO / constrained TuRBO-1 with rank-warped objective GP + scale-invariant `bilog_standardized` constraint GPs + underflow-safe `log_prob_leq()`) and `ConstrainedLShade` (Deb feasibility rule), benchmarked against a static-penalty `LShade` baseline.
2. **Parallel `q`-Batch Bayesian Optimization (`BatchBayesOpt`)**: Ask/Tell API, exact 1-point Schur-complement variance-deflation batch diversity, zero hot-loop allocations in `run()`, and a reusable preallocated worker pool in `run_parallel(budget, num_threads)` with **bit-for-bit trajectory equivalence** across thread counts on fixed work budgets.
3. **Surrogate-Assisted Multi-Objective Optimization (`SurrogateMoeaD` / SA-MOEA/D)**: MOEA/D Tchebycheff decomposition paired with $M$ independent standardized `RankGpModel` surrogates and standardized LCB Tchebycheff candidate screening.

> Every objective, constraint value, feasibility flag, 2D Hypervolume (`HV`), and `IGD+` figure in this report is independently recomputed in pure Python from the raw decision vectors stored in [`benchmarks/v7/results.json`](../benchmarks/v7/results.json) and enforced under `python3 -O`.

## Provenance

- **Sources digest**: `991e06fea646dd6fcecb69c5d3570c29c17c97806c0bd7e36e058f92f119daa4`
- **Headers digest**: `fc1979ede24a73abe423aa3501fc4a1913acbb3b4ea7751c417225c7cf95c2f6`
- **Qualification binary SHA-256 (`v7_qual`)**: `19c5f48be0f283b6c03f6aa135b28a4b7791f03fd183c2d4a779744689f32b32`
- **Compiler / flags**: `clang++` `-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror -pthread`
- **Host platform**: `Darwin arm64` (15 logical CPUs)

---

## 1. Constrained Black-Box Optimization (120 Real Evaluations × 5 Seeds)

All four standard constrained benchmarks enforce strict inequality feasibility (`g_k(x) <= 0` for all $k$). Every solver runs with **0 hot-loop heap allocations** (`loop_allocations == 0`).

| Benchmark (Dim / Constraints) | Solver | Feasible Runs | Feasible Mean | Feasible Median | Feasible Best | Mean Feasible Evals | Mean Wall (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Spring (3D / 4c, opt ~0.012665) | `cbo` | 5/5 | 0.01383 | 0.01377 | 0.01292 | 23.2 | 122.71 |
| Spring (3D / 4c, opt ~0.012665) | `clshade` | 5/5 | 0.02259 | 0.01769 | 0.01680 | 27.0 | 0.02 |
| Spring (3D / 4c, opt ~0.012665) | `lshade-pen` | 5/5 | 0.01758 | 0.01732 | 0.01520 | 25.6 | 0.02 |
| Pressure Vessel (4D / 4c, opt ~5885.3) | `cbo` | 5/5 | 6235.95 | 6086.79 | 6002.28 | 53.6 | 126.65 |
| Pressure Vessel (4D / 4c, opt ~5885.3) | `clshade` | 5/5 | 20648.17 | 15487.42 | 11766.46 | 63.0 | 0.02 |
| Pressure Vessel (4D / 4c, opt ~5885.3) | `lshade-pen` | 0/5 | N/A | N/A | N/A | 28.0 | 0.02 |
| Welded Beam (4D / 7c, opt ~1.7249) | `cbo` | 5/5 | 1.8008 | 1.8070 | 1.7472 | 41.6 | 201.39 |
| Welded Beam (4D / 7c, opt ~1.7249) | `clshade` | 5/5 | 3.0099 | 2.6907 | 2.0517 | 27.6 | 0.02 |
| Welded Beam (4D / 7c, opt ~1.7249) | `lshade-pen` | 5/5 | 3.2000 | 2.6691 | 1.9996 | 31.0 | 0.02 |
| CEC G08 (2D / 2c, 0.86% feasible, opt ~-0.0958) | `cbo` | 5/5 | -0.04314 | -0.01990 | -0.09519 | 23.0 | 71.94 |
| CEC G08 (2D / 2c, 0.86% feasible, opt ~-0.0958) | `clshade` | 5/5 | -0.08403 | -0.08946 | -0.09505 | 29.2 | 0.02 |
| CEC G08 (2D / 2c, 0.86% feasible, opt ~-0.0958) | `lshade-pen` | 5/5 | -0.08406 | -0.08948 | -0.09458 | 29.6 | 0.02 |

---

## 2. Parallel `q`-Batch Bayesian Optimization (`BatchBayesOpt`)

### 2a. Wall-Clock Speedup & Bit-Exact Thread Parity (64 Evals × 8 ms Calibrated `Hartmann6`, 3 Seeds)

All `(q=4, threads=1)` and `(q=4, threads=4)` runs produce **bit-for-bit identical** `best_score`, `best_x`, `evaluations`, `batches_completed`, and `surrogate_queries` across all 3 seeds (3/3 verified). Single-thread runs record **0 hot-loop allocations**.

| Batch Size `q` | Worker Threads | Median Wall (ms) | IQR Wall (ms) | Speedup vs `q=1` | Mean `Hartmann6` Score |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 517.5 | 0.6 | **1.00×** | -3.2584 |
| 2 | 2 | 259.3 | 0.1 | **2.00×** | -3.2784 |
| 4 | 1 | 513.7 | 0.2 | **1.01×** | -3.0936 |
| 4 | 4 | 138.0 | 0.1 | **3.75×** | -3.0936 |
| 8 | 8 | 73.5 | 0.2 | **7.04×** | -2.9945 |

### 2b. Batch Sample Efficiency (120 Real Evaluations × 5 Seeds, 0 Hot-Loop Allocations)

| Benchmark | `q = 1` Mean (Median) | `q = 2` Mean (Median) | `q = 4` Mean (Median) | `q = 8` Mean (Median) |
|---|---|---|---|---|
| `hartmann6` | -3.2210 (-3.1918) | -3.2648 (-3.3162) | -3.2226 (-3.1903) | -3.0514 (-3.1283) |
| `oscillator8` | 0.0002 (0.0002) | 0.0002 (0.0002) | 0.0007 (0.0006) | 0.0012 (0.0013) |
| `ackley10` | 2.75 (1.81) | 2.06 (1.94) | 2.98 (3.05) | 3.79 (3.96) |
| `rosenbrock10` | 59.96 (70.68) | 45.83 (17.30) | 59.27 (34.09) | 326.52 (237.01) |

---

## 3. Surrogate-Assisted Multi-Objective Optimization (`SurrogateMoeaD` vs `MoeaD` vs Random)

Evaluated across four 10D 2-objective benchmarks at 150 and 250 real evaluations × 5 seeds (`loop_allocations == 0` on all 120 runs). Higher **Hypervolume (`HV`)** and lower **`IGD+`** are strictly better; both metrics are independently recomputed from raw Pareto decision vectors.

| Benchmark (Ref Point) | Real Evals | Solver | Mean HV | Median HV | Mean IGD+ | Median IGD+ | Mean Wall (ms) |
|---|---:|---|---:|---:|---:|---:|---:|
| `zdt1` (1.1, 6.0) | 150 | `sa-moead` | 5.7046 | 5.7411 | 0.4672 | 0.4428 | 12.11 |
| `zdt1` (1.1, 6.0) | 150 | `moead` | 4.2739 | 4.2119 | 1.0485 | 1.0454 | 0.05 |
| `zdt1` (1.1, 6.0) | 150 | `random` | 3.8270 | 3.8765 | 1.6427 | 1.5911 | 0.01 |
| `zdt1` (1.1, 6.0) | 250 | `sa-moead` | 5.7833 | 5.7911 | 0.4071 | 0.4012 | 31.51 |
| `zdt1` (1.1, 6.0) | 250 | `moead` | 4.7594 | 4.6176 | 0.7467 | 0.7195 | 0.08 |
| `zdt1` (1.1, 6.0) | 250 | `random` | 3.9318 | 3.9444 | 1.4742 | 1.5190 | 0.01 |
| `zdt2` (1.1, 6.0) | 150 | `sa-moead` | 5.4836 | 5.4806 | 0.3491 | 0.3518 | 12.09 |
| `zdt2` (1.1, 6.0) | 150 | `moead` | 3.8637 | 4.0432 | 1.5648 | 1.6325 | 0.05 |
| `zdt2` (1.1, 6.0) | 150 | `random` | 2.8320 | 2.8296 | 2.5274 | 2.5212 | 0.01 |
| `zdt2` (1.1, 6.0) | 250 | `sa-moead` | 5.5002 | 5.5000 | 0.3340 | 0.3342 | 31.31 |
| `zdt2` (1.1, 6.0) | 250 | `moead` | 4.3081 | 4.5038 | 1.3498 | 1.2074 | 0.08 |
| `zdt2` (1.1, 6.0) | 250 | `random` | 2.8743 | 2.8846 | 2.4853 | 2.5212 | 0.01 |
| `zdt3` (1.1, 6.0) | 150 | `sa-moead` | 5.8950 | 5.7606 | 0.4332 | 0.5238 | 12.27 |
| `zdt3` (1.1, 6.0) | 150 | `moead` | 4.4461 | 4.5362 | 0.7941 | 0.8009 | 0.05 |
| `zdt3` (1.1, 6.0) | 150 | `random` | 3.9591 | 3.9657 | 1.5048 | 1.5403 | 0.01 |
| `zdt3` (1.1, 6.0) | 250 | `sa-moead` | 5.9876 | 5.7966 | 0.3818 | 0.5023 | 31.45 |
| `zdt3` (1.1, 6.0) | 250 | `moead` | 5.0729 | 5.2495 | 0.5213 | 0.5197 | 0.08 |
| `zdt3` (1.1, 6.0) | 250 | `random` | 4.0885 | 4.1301 | 1.4069 | 1.5095 | 0.01 |
| `dtlz2` (2.5, 2.5) | 150 | `sa-moead` | 5.3500 | 5.3534 | 0.0559 | 0.0533 | 11.92 |
| `dtlz2` (2.5, 2.5) | 150 | `moead` | 4.6423 | 4.5300 | 0.2423 | 0.1997 | 0.05 |
| `dtlz2` (2.5, 2.5) | 150 | `random` | 4.7172 | 4.7281 | 0.3008 | 0.2906 | 0.01 |
| `dtlz2` (2.5, 2.5) | 250 | `sa-moead` | 5.3969 | 5.3940 | 0.0343 | 0.0360 | 31.08 |
| `dtlz2` (2.5, 2.5) | 250 | `moead` | 4.8683 | 4.9037 | 0.1527 | 0.1215 | 0.08 |
| `dtlz2` (2.5, 2.5) | 250 | `random` | 4.7829 | 4.8010 | 0.2853 | 0.2676 | 0.01 |

## Contractual Guarantees Verified

- **Zero hot-loop allocations** across `ConstrainedBayesOpt`, `ConstrainedLShade`, `BatchBayesOpt::run()`, and `SurrogateMoeaD`.
- **Exact bit-for-bit trajectory parity** between `BatchBayesOpt::run(Budget(W))` and `BatchBayesOpt::run_parallel(Budget(W), num_threads)` across thread counts (verified under Clang TSan with 0 data races).
- **Scale-invariant constraint GP probability (`bilog_standardized`)**: positive rescaling of any constraint $g_k(x)$ by $10^{-100}..10^{+6}$ preserves `log_prob_leq(x, 0.0)` to $< 10^{-11}$.
- **Partial-output rejection**: `NaN` pre-fill of constraint and multi-objective output buffers immediately catches hooks that omit writing any component.
- **Honest verification**: `benchmarks/v7/report.py --check` enforces source/binary provenance, independent witness recomputation, non-dominance, and statistical consistency without enforcing performance wins.
