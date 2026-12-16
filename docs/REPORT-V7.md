# Libga V7 — Constrained, Parallel Batch-BO & Surrogate-Assisted Multi-Objective Qualification Report

This report verifies the three major algorithmic extensions introduced in Libga V7:
1. **Constrained black-box optimization (`g_k(x) <= 0`)**: `ConstrainedBayesOpt` (SCBO / constrained TuRBO-1 with rank-warped objective GP + scale-invariant `bilog_standardized` constraint GPs + underflow-safe `log_prob_leq()` + constant-plateau escape) and `ConstrainedLShade` (Deb feasibility rule with overflow-free canonical violation ordering), benchmarked against `cbo-nobilog` (ablation), static-penalty `LShade` (`1e2`, `1e4`, `1e6`), and feasible-selecting random search.
2. **Parallel `q`-Batch Bayesian Optimization (`BatchBayesOpt`)**: Ask/Tell lifecycle protocol with explicit mode isolation & cancellation, approximate kernel-correlation variance deflation (with direct `q=4` no-diversity ablation), zero hot-loop allocations in `run()`, wave-level timed cooperative deadlines, lossless parallel exception recovery, and **bit-for-bit trajectory parity** across thread counts (`eval_set_fp` verified across all 64 evaluated points).
3. **Surrogate-Assisted Multi-Objective Optimization (`SurrogateMoeaD` / SA-MOEA/D)**: scale-invariant ideal/nadir-normalized MOEA/D Tchebycheff decomposition paired with $M$ standardized `RankGpModel` surrogates, full screening ablation (`sa-moead` vs `sa-moead-rand` vs `sa-moead-p1` vs `moead` vs `random`), comparable all-evaluated & population-final fronts, direct equal-wall-clock break-even validation, and 3-objective `DTLZ2`.

> Every objective, constraint, feasibility flag, independent call count, evaluated-point multiset fingerprint, 2D Hypervolume (`HV`), and discretized `IGD+` figure is independently verified in pure Python from [`benchmarks/v7/results.json`](../benchmarks/v7/results.json) under `python3 -O`. Note that `IGD+` is computed against finite reference fronts (200 points + 2,000-point stability check on 2D; 210-point simplex lattice on 3D `DTLZ2`).

## Provenance

- **Sources digest**: `5721697eed1bd3bcac8331ef5ea4de3d9bf28eea90e65066cc7e014595880331`
- **Headers digest**: `d038d79b33e408b899c4587a270fa0a8a539f404c7a9dc21e5ed68407e20afee`
- **Qualification binary SHA-256 (`v7_qual`)**: `70a3fd98db313b154d77ad467a7110c55e2e7302e7b68651f58fc4d740c6dfdf`
- **Compiler**: `clang++` (`Apple clang version 21.0.0 (clang-2100.5.3.3)`)
- **Compile flags**: `-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror -pthread`
- **Host platform**: `Darwin arm64` (15 logical CPUs)

---

## 1. Constrained Black-Box Optimization (120 Real Evaluations × 5 Seeds)

Formulations (`g_k(x) <= 0` feasible, 0 hot-loop allocations, independent `real_eval_calls == 120` verified):
- **Spring (3D / 4c)**: Belegundu/Coello continuous design (`d in [0.05, 2.0]`, `D in [0.25, 1.3]`, `N in [2, 15]`, physical pole guard `D <= d + 1e-9`; opt `~0.012665`).
- **Pressure Vessel (4D / 4c, continuous relaxation)**: Sandgren/Coello continuous variables (`Ts, Th in [0.0625, 6.1875]`, `R, L in [10, 200]`; continuous opt `~5885.33`, distinct from the discrete `0.0625`-step thickness variant).
- **Welded Beam (4D / 7c)**: Coello 2000 7-constraint structural design (opt `~1.7249`).
- **CEC G08 (2D / 2c)**: multimodal nonlinear benchmark on `[0.001, 10]^2` (~0.86% feasible island; opt `~-0.0958`).

> `Feasible` counts seeds whose final incumbent satisfies `g_k(x) <= 0`; `First Feas Eval` is the mean first evaluation index where any feasible point was visited (across seeds that visited one — hence an under-penalized static solver like `lshade-pen-1e2/1e4` on `vessel` can visit a feasible point early yet finish at an infeasible incumbent).

| Benchmark | Solver | Feasible | First Feas Eval | Feasible Mean | Feasible Median | Feasible Best | Min Infeas Viol | Wall (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `spring` | `cbo` | 5/5 | 17.4 | 0.01383 | 0.01377 | 0.01292 | N/A | 124.20 |
| `spring` | `cbo-nobilog` | 5/5 | 23.4 | 0.02595 | 0.02228 | 0.01370 | N/A | 120.20 |
| `spring` | `clshade` | 5/5 | 42.4 | 0.02259 | 0.01769 | 0.01680 | N/A | 0.02 |
| `spring` | `lshade-pen-1e2` | 5/5 | 37.2 | 0.03112 | 0.03468 | 0.01419 | N/A | 0.02 |
| `spring` | `lshade-pen-1e4` | 5/5 | 40.4 | 0.01758 | 0.01732 | 0.01520 | N/A | 0.01 |
| `spring` | `lshade-pen-1e6` | 5/5 | 42.4 | 0.02066 | 0.01769 | 0.01673 | N/A | 0.02 |
| `spring` | `random-feas` | 2/5 | 13.5 | 0.04725 | 0.04725 | 0.03184 | 0.076 | 0.01 |
| `vessel` | `cbo` | 5/5 | 3.4 | 6235.95 | 6086.79 | 6002.28 | N/A | 122.86 |
| `vessel` | `cbo-nobilog` | 5/5 | 3.4 | 6292.45 | 6199.63 | 6004.53 | N/A | 122.73 |
| `vessel` | `clshade` | 5/5 | 3.2 | 20648.17 | 15487.42 | 11766.46 | N/A | 0.02 |
| `vessel` | `lshade-pen-1e2` | 0/5 | 3.2 | N/A | N/A | N/A | 1.18 | 0.02 |
| `vessel` | `lshade-pen-1e4` | 0/5 | 3.2 | N/A | N/A | N/A | 0.0657 | 0.02 |
| `vessel` | `lshade-pen-1e6` | 5/5 | 3.2 | 23945.90 | 20074.51 | 12524.08 | N/A | 0.01 |
| `vessel` | `random-feas` | 5/5 | 3.2 | 32482.49 | 36892.62 | 21733.17 | N/A | 0.01 |
| `beam` | `cbo` | 5/5 | 9.2 | 1.8008 | 1.8070 | 1.7472 | N/A | 196.40 |
| `beam` | `cbo-nobilog` | 5/5 | 9.8 | 1.8002 | 1.8172 | 1.7312 | N/A | 196.70 |
| `beam` | `clshade` | 5/5 | 23.2 | 3.0099 | 2.6907 | 2.0517 | N/A | 0.02 |
| `beam` | `lshade-pen-1e2` | 5/5 | 26.0 | 3.0612 | 2.2410 | 1.9165 | N/A | 0.02 |
| `beam` | `lshade-pen-1e4` | 5/5 | 23.2 | 3.2000 | 2.6691 | 1.9996 | N/A | 0.02 |
| `beam` | `lshade-pen-1e6` | 5/5 | 23.2 | 3.2021 | 2.6798 | 1.9991 | N/A | 0.02 |
| `beam` | `random-feas` | 4/5 | 14.0 | 4.4775 | 4.4920 | 3.5692 | 0.0564 | 0.01 |
| `g08` | `cbo` | 5/5 | 9.8 | -0.04314 | -0.01990 | -0.09519 | N/A | 70.33 |
| `g08` | `cbo-nobilog` | 5/5 | 10.2 | -0.05858 | -0.07656 | -0.09344 | N/A | 70.14 |
| `g08` | `clshade` | 5/5 | 43.6 | -0.08403 | -0.08946 | -0.09505 | N/A | 0.02 |
| `g08` | `lshade-pen-1e2` | 5/5 | 40.6 | -0.08318 | -0.08707 | -0.09461 | N/A | 0.01 |
| `g08` | `lshade-pen-1e4` | 5/5 | 43.6 | -0.08406 | -0.08948 | -0.09458 | N/A | 0.01 |
| `g08` | `lshade-pen-1e6` | 5/5 | 43.6 | -0.08405 | -0.08946 | -0.09458 | N/A | 0.01 |
| `g08` | `random-feas` | 4/5 | 35.0 | -0.00834 | -0.01616 | -0.09260 | 0.383 | 0.01 |

---

## 2. Parallel `q`-Batch Bayesian Optimization (`BatchBayesOpt`)

### 2a. Constant-`q` Parallel Speedup & Evaluated-Multiset Parity (64 Evals × 6 ms Calibrated `Hartmann6`, 3 Seeds)

All **18/18** parallel `(q, threads > 1)` vs `(q, threads=1)` seed pairs match **bit-for-bit** on `best_score`, `best_x`, `real_eval_calls`, `batches_completed`, `surrogate_queries`, AND the exact 64-point evaluated multiset fingerprint `eval_set_fp` (exact ordered commit trajectory parity is verified independently in `audit_v7_r1()`, R2-E01).

| `q` | Threads | Median Wall (ms) | IQR (ms) | Speedup (same `q`) | Parallel Eff. | Speedup vs `q=1` | Mean `Hartmann6` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 389.2 | 0.1 | **1.00×** | 100.0% | 1.00× | -3.2584 |
| 2 | 1 | 386.7 | 0.1 | **1.00×** | 100.0% | 1.01× | -3.2784 |
| 2 | 2 | 195.2 | 0.1 | **1.98×** | 99.0% | 1.99× | -3.2784 |
| 4 | 1 | 385.5 | 0.0 | **1.00×** | 100.0% | 1.01× | -3.0936 |
| 4 | 2 | 193.8 | 0.1 | **1.99×** | 99.5% | 2.01× | -3.0936 |
| 4 | 4 | 103.9 | 0.1 | **3.71×** | 92.8% | 3.75× | -3.0936 |
| 8 | 1 | 385.0 | 0.0 | **1.00×** | 100.0% | 1.01× | -2.9945 |
| 8 | 2 | 193.2 | 0.0 | **1.99×** | 99.6% | 2.01× | -2.9945 |
| 8 | 4 | 103.2 | 0.0 | **3.73×** | 93.3% | 3.77× | -2.9945 |
| 8 | 8 | 55.4 | 0.0 | **6.95×** | 86.9% | 7.02× | -2.9945 |

### 2b. Batch Sample Efficiency & Kernel-Correlation Diversity Ablation (120 Real Evals × 5 Seeds, 0 Allocs)

| Benchmark | `q=1` Mean (Med) | `q=2` Mean (Med) | `q=4` Mean (Med) | `q=4-nodiv` (ablation) | `q=8` Mean (Med) |
|---|---|---|---|---|---|
| `hartmann6` | -3.2210 (-3.1918) | -3.2648 (-3.3162) | -3.2226 (-3.1903) | -3.1973 (-3.1729) | -3.0514 (-3.1283) |
| `oscillator8` | 0.0002 (0.0002) | 0.0002 (0.0002) | 0.0007 (0.0006) | 0.0003 (0.0003) | 0.0012 (0.0013) |
| `ackley10` | 2.75 (1.81) | 2.06 (1.94) | 2.98 (3.05) | 3.02 (3.08) | 3.79 (3.96) |
| `rosenbrock10` | 59.96 (70.68) | 45.83 (17.30) | 59.27 (34.09) | 117.21 (102.36) | 326.52 (237.01) |

---

## 3. Surrogate-Assisted Multi-Objective Optimization (`SurrogateMoeaD`)

### 3a. Screening Ablation & Comparable All-Evaluated vs Population-Final Fronts (10D, 5 Seeds, 0 Allocs)

Every solver is compared on BOTH its **all-evaluated nondominated front** (apples-to-apples against `random`, E02) and its **population-final front**, with `IGD+` stability checked at both 200 and 2,000 reference points (F04) and decomposed search vs front-extraction timings (F06).

| Benchmark | Evals | Solver | All-Eval HV | Pop-Final HV | All-Eval IGD+ (200 / 2000) | Search / Total (ms) |
|---|---:|---|---:|---:|---:|---:|
| `zdt1` | 150 | `sa-moead` | 5.7893 | 5.7843 | 0.3962 / 0.3964 | 11.76 / 11.81 |
| `zdt1` | 150 | `sa-moead-rand` | 4.4360 | 4.3570 | 1.2194 / 1.2197 | 0.69 / 0.74 |
| `zdt1` | 150 | `sa-moead-p1` | 4.0867 | 3.9801 | 1.3107 / 1.3109 | 0.14 / 0.18 |
| `zdt1` | 150 | `moead` | 4.3656 | 4.2739 | 1.0208 / 1.0210 | 0.04 / 0.07 |
| `zdt1` | 150 | `random` | 3.8270 | 3.8270 | 1.6427 / 1.6431 | 0.01 / 0.02 |
| `zdt1` | 250 | `sa-moead` | 5.9063 | 5.9022 | 0.2971 / 0.2973 | 30.65 / 30.72 |
| `zdt1` | 250 | `moead` | 4.8411 | 4.7594 | 0.7196 / 0.7197 | 0.07 / 0.11 |
| `zdt1` | 250 | `random` | 3.9318 | 3.9318 | 1.4742 / 1.4746 | 0.01 / 0.04 |
| `zdt2` | 150 | `sa-moead` | 5.4804 | 5.4804 | 0.3520 / 0.3512 | 11.86 / 11.90 |
| `zdt2` | 150 | `sa-moead-rand` | 3.9160 | 3.8750 | 1.4816 / 1.4806 | 0.71 / 0.75 |
| `zdt2` | 150 | `sa-moead-p1` | 3.4972 | 3.4813 | 1.9849 / 1.9840 | 0.14 / 0.19 |
| `zdt2` | 150 | `moead` | 3.8707 | 3.8637 | 1.5648 / 1.5639 | 0.04 / 0.06 |
| `zdt2` | 150 | `random` | 2.8320 | 2.8320 | 2.5274 / 2.5266 | 0.01 / 0.02 |
| `zdt2` | 250 | `sa-moead` | 5.5029 | 5.5000 | 0.3316 / 0.3308 | 30.60 / 30.67 |
| `zdt2` | 250 | `moead` | 4.3148 | 4.3081 | 1.3493 / 1.3485 | 0.07 / 0.10 |
| `zdt2` | 250 | `random` | 2.8743 | 2.8743 | 2.4853 / 2.4845 | 0.01 / 0.03 |
| `zdt3` | 150 | `sa-moead` | 5.9882 | 5.9835 | 0.3712 / 0.3675 | 11.85 / 11.90 |
| `zdt3` | 150 | `sa-moead-rand` | 4.6548 | 4.5965 | 1.1638 / 1.1605 | 0.71 / 0.76 |
| `zdt3` | 150 | `sa-moead-p1` | 4.4087 | 4.3531 | 1.0543 / 1.0510 | 0.13 / 0.18 |
| `zdt3` | 150 | `moead` | 4.6984 | 4.4461 | 0.7934 / 0.7906 | 0.04 / 0.06 |
| `zdt3` | 150 | `random` | 3.9591 | 3.9591 | 1.5048 / 1.5011 | 0.01 / 0.02 |
| `zdt3` | 250 | `sa-moead` | 6.2050 | 6.2011 | 0.2401 / 0.2369 | 30.54 / 30.62 |
| `zdt3` | 250 | `moead` | 5.2798 | 5.0729 | 0.5131 / 0.5107 | 0.07 / 0.11 |
| `zdt3` | 250 | `random` | 4.0885 | 4.0885 | 1.4069 / 1.4033 | 0.01 / 0.04 |
| `dtlz2` | 150 | `sa-moead` | 5.3435 | 5.3320 | 0.0596 / 0.0596 | 11.65 / 11.71 |
| `dtlz2` | 150 | `sa-moead-rand` | 4.9635 | 4.8922 | 0.2292 / 0.2291 | 0.72 / 0.77 |
| `dtlz2` | 150 | `sa-moead-p1` | 5.0224 | 4.9388 | 0.2007 / 0.2006 | 0.13 / 0.18 |
| `dtlz2` | 150 | `moead` | 4.7155 | 4.6423 | 0.2396 / 0.2395 | 0.04 / 0.06 |
| `dtlz2` | 150 | `random` | 4.7172 | 4.7172 | 0.3008 / 0.3005 | 0.01 / 0.03 |
| `dtlz2` | 250 | `sa-moead` | 5.3996 | 5.3906 | 0.0332 / 0.0332 | 30.27 / 30.35 |
| `dtlz2` | 250 | `moead` | 4.9267 | 4.8683 | 0.1517 / 0.1516 | 0.07 / 0.11 |
| `dtlz2` | 250 | `random` | 4.7829 | 4.7829 | 0.2853 / 0.2851 | 0.01 / 0.05 |

### 3b. Direct Search-Only Equal-Wall-Clock Break-Even (`T = 150 × eval_cost`, Strictly Deadline-Admissible Primary Front, 3 Seeds, 0 Allocs, R2-A03 / R2-E04)

The timer starts after solver construction (`build_ms` reported separately; search-only break-even). Primary HV and IGD+ are computed strictly on evaluations **completed before `T`** (`admissible_pareto`, excluding any straddling evaluation); post-return HV (`all_pareto`) is reported separately.

| Benchmark | Eval Cost | Budget | Solver | Compl / Total | Late Starts | Adm HV (at `T`) | Adm IGD+ (at `T`) | Post-Return HV | Mean / Max Overshoot (ms) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `zdt1` | 100 µs | 15 ms | `sa-moead` | 106.0 / 106.3 | 0 | 5.7742 | 0.4000 | 5.7745 | 0.02 / 0.04 |
| `zdt1` | 100 µs | 15 ms | `moead` | 149.0 / 150.0 | 0 | 4.0369 | 1.2568 | 4.0372 | 0.05 / 0.05 |
| `zdt1` | 1000 µs | 150 ms | `sa-moead` | 140.0 / 141.0 | 0 | 5.8038 | 0.3840 | 5.8038 | 0.70 / 0.81 |
| `zdt1` | 1000 µs | 150 ms | `moead` | 149.0 / 150.0 | 0 | 4.0369 | 1.2568 | 4.0372 | 0.09 / 0.17 |
| `zdt1` | 5000 µs | 750 ms | `sa-moead` | 147.0 / 148.0 | 0 | 5.8039 | 0.3840 | 5.8039 | 0.94 / 1.00 |
| `zdt1` | 5000 µs | 750 ms | `moead` | 149.0 / 150.0 | 0 | 4.0369 | 1.2568 | 4.0372 | 0.07 / 0.07 |
| `dtlz2` | 100 µs | 15 ms | `sa-moead` | 106.0 / 106.7 | 0 | 5.2250 | 0.1146 | 5.2268 | 0.06 / 0.09 |
| `dtlz2` | 100 µs | 15 ms | `moead` | 149.0 / 150.0 | 0 | 4.5904 | 0.2712 | 4.6009 | 0.04 / 0.05 |
| `dtlz2` | 1000 µs | 150 ms | `sa-moead` | 140.0 / 141.0 | 0 | 5.3322 | 0.0653 | 5.3324 | 0.75 / 0.90 |
| `dtlz2` | 1000 µs | 150 ms | `moead` | 149.0 / 150.0 | 0 | 4.5904 | 0.2712 | 4.6009 | 0.05 / 0.05 |
| `dtlz2` | 5000 µs | 750 ms | `sa-moead` | 147.0 / 148.0 | 0 | 5.3439 | 0.0600 | 5.3439 | 1.10 / 1.26 |
| `dtlz2` | 5000 µs | 750 ms | `moead` | 149.0 / 150.0 | 0 | 4.5904 | 0.2712 | 4.6009 | 0.06 / 0.06 |

### 3c. Many-Objective `M = 3` Qualification (`dtlz2_3obj`, 10D, 150 Real Evals × 5 Seeds, E04)

| Solver | All-Eval IGD+ (3D, 210-pt simplex ref) | Pop-Final IGD+ | Mean Wall (ms) |
|---|---:|---:|---:|
| `sa-moead` | 0.1710 | 0.1880 | 17.60 |
| `sa-moead-rand` | 0.3492 | 0.3867 | 0.86 |
| `moead` | 0.3136 | 0.3429 | 0.09 |
| `random` | 0.3613 | 0.3613 | 0.07 |

## Contractual Guarantees & Limitations Documented

- **Zero hot-loop allocations** verified across `ConstrainedBayesOpt`, `ConstrainedLShade`, `BatchBayesOpt::run()`, and `SurrogateMoeaD` (`M = 2..16`).
- **Approximate local diversity penalization (A05, R2-B05)**: `BatchBayesOpt` uses prior-kernel variance deflation `sqrt(max(0, 1 - k(x_c, x_r)^2))` ($O(q \cdot C \cdot d)$ multiplicative updates plus $O(q^2 \cdot C \cdot d)$ intra-batch duplicate checks), distinct from exact conditioned posterior Schur-complement recomputation (verified against a dense Cholesky oracle in `audit_v7_r1()`).
- **Ask/Tell & Parallel Contracts (A01–A04, R2-A01–A04, R2-B02)**: out-of-bounds observations are rejected before mutation; internal `run()`/`run_parallel()` and external `ask()` modes cannot be mixed while a batch is active; active `ask()` batches enforce strict ordered slot identity (`0..k-1`), accurate post-deduplication LHS cursor rollback on `cancel_ask()`/partial `tell_batch()`, and consistent pure-archive idle warm-start (`tell()` == `tell_batch()`). Timed `run_parallel()` enforces cooperative wave-level deadlines (`<= min(remaining, threads)` slots reserved per check; active-wave preemption bounded by `effective_threads`); failed waves preserve valid peer results for lossless resume (including `Budget(0)` prefix drain).
- **Scale-invariant multi-objective normalization (A07, E03, R2-D01–D02)**: `SurrogateMoeaD` screens via standardized GP LCB anchored at `warped_target_of(ideal_[j])` (a positive-scale-invariant GP-dispersion heuristic) and normalizes MOEA/D replacement by `(nadir_[j] - ideal_[j])` (nadir over `population U {candidate}`) with Pareto tie-breaking (verified across 200 orders of magnitude `1e-100` vs `1e100`).
- **Constant-constraint plateaus (A06)**: `RankGpModel::log_prob_leq()` applies deterministic saturation (`0.0` / `-1e6`) when all transformed samples are identical; `ConstrainedBayesOpt` detects flat infeasible plateaus and switches to global space-filling latent-uncertainty exploration until feasibility or gradient variation is discovered.
