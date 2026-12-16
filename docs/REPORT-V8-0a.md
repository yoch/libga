# Libga V8.0a Qualification Report (Incremental GP, SIMD Block TRSM, Exact Schur Batch-BO & Mixed-Plateau CBO)

## 1. Provenance & Pinned Baseline

- **Pinned baseline**: `v7.0.0` (`e8c2788f4c65d04e8bfe206c9b172117d28f5929`, headers digest `d038d79b33e408b8...`)
- **V8.0a headers digest**: `dcba857dab731b8b...` (sources digest `e2cabb26544c734d...`)
- **Compiler / Flags**: `Apple clang version 21.0.0 (clang-2100.5.3.3)` (`-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Werror`)
- **Platform**: `macOS-27.2.1-arm64-arm-64bit-Mach-O` (`arm64`)
- **Qual binaries SHA-256**: base `d8f7757ffdd4929c...`, opt `3c34eba47b22bbf0...`
- **Protocol**: per-rep / per-seed alternating AB/BA (and cyclic per-seed 3-way rotation for batch diversity modes); zero hot-loop heap allocations verified across every run.

## 2. Rank-GP Core Microbenchmark (16 Incremental Appends + 16x256 Screening Queries, d = 6)

Compares V7.0.0 (16 full $O(M^3)$ Cholesky refits + scalar `predict()`) against V8.0a (`ard_refit_interval = 8` $O(M^2)$ incremental Cholesky row appends + 16-wide SIMD-packed `predict_block()` TRSM).

| Archive M | Fit 16x V7 (ms) | Fit 16x V8.0a (ms) | Fit Speedup | Pred 16x256 V7 (ms) | Pred 16x256 V8.0a (ms) | Pred Speedup | Total Speedup | Inc/Full Fits |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.321 | 0.108 | **2.97x** | 2.995 | 1.394 | **2.15x** | **2.21x** | 14/3 |
| 112 | 1.110 | 0.286 | **3.88x** | 7.032 | 2.488 | **2.83x** | **2.93x** | 14/3 |
| 256 | 13.847 | 2.489 | **5.56x** | 40.570 | 10.002 | **4.06x** | **4.36x** | 14/3 |
| 512 | 120.324 | 18.794 | **6.40x** | 186.837 | 35.576 | **5.25x** | **5.65x** | 14/3 |

## 3. End-to-End Transversal Impact Across All 6 Surrogate Engines (5 Seeds, AB/BA)

| Engine | Benchmark | Evals | V7 Median (ms) | V8.0a Median (ms) | Speedup | V7 Feas Med Score | V8.0a Feas Med Score | Feas (V7/V8) | V8.0a Inc/Full Fits | Loop Allocs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bo` | `hartmann6` | 160 | 61.05 | 21.88 | **2.79x** | -3.3147 | -3.3161 | 5/5 vs 5/5 | 635/95 | 0 |
| `batch_bo` | `hartmann6` | 160 | 16.15 | 7.52 | **2.15x** | -3.3129 | -3.3201 | 5/5 vs 5/5 | 139/46 | 0 |
| `sa_lshade` | `ackley10` | 200 | 7.74 | 5.30 | **1.46x** | 1.9672 | 1.9485 | 5/5 vs 5/5 | 162/111 | 0 |
| `sa_sepcma` | `rosenbrock10` | 200 | 3.46 | 2.44 | **1.42x** | 15.846 | 11.617 | 5/5 vs 5/5 | 19/76 | 0 |
| `cbo` | `spring` | 120 | 123.64 | 48.91 | **2.53x** | 0.012746 | 0.01445 | 5/5 vs 5/5 | 2050/700 | 0 |
| `cbo` | `beam` | 140 | 238.67 | 90.90 | **2.63x** | 1.7442 | 1.7729 | 5/5 vs 5/5 | 2880/960 | 0 |
| `sa_moead` | `zdt1_6d` | 160 | 14.56 | 7.06 | **2.06x** | 0.46272 (HV) | 0.46398 (HV) | 5/5 vs 5/5 | 170/212 | 0 |

## 4. BatchBayesOpt Acquisition Comparison: Exact Conditioned Posterior Schur vs V7 Prior-Kernel vs None (8 Seeds)

All three modes run inside V8.0a with identical LHS design, RNG seeds, and SIMD block GP prediction (`q = 2, 4, 8`).

| Benchmark | q | Schur Med | Prior-K Med | None Med | Schur vs Prior-K (W/T/L) | Schur vs None (W/T/L) | Schur MinDist | Prior-K MinDist | None MinDist | Schur (ms) |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| `hartmann6` | 2 | -3.3146 | -3.3153 | -3.3075 | 4/0/4 | 4/0/4 | 0.265 | 0.351 | 0.195 | 6.37 |
| `hartmann6` | 4 | -3.2651 | -3.2666 | -3.2847 | 7/0/1 | 5/0/3 | 0.228 | 0.372 | 0.167 | 3.95 |
| `hartmann6` | 8 | -3.1446 | -3.1535 | -3.2095 | 3/0/5 | 4/0/4 | 0.244 | 0.345 | 0.167 | 2.67 |
| `oscillator8` | 2 | 0.021623 | 0.028459 | 0.016042 | 5/0/3 | 4/0/4 | 0.239 | 0.367 | 0.221 | 9.64 |
| `oscillator8` | 4 | 0.038177 | 0.10628 | 0.038902 | 8/0/0 | 5/0/3 | 0.239 | 0.292 | 0.191 | 5.85 |
| `oscillator8` | 8 | 0.50473 | 0.43747 | 0.4926 | 3/0/5 | 4/0/4 | 0.392 | 0.305 | 0.282 | 3.98 |
| `ackley10` | 2 | 1.5843 | 2.4604 | 2.1528 | 5/0/3 | 4/0/4 | 0.225 | 0.350 | 0.203 | 10.51 |
| `ackley10` | 4 | 1.8333 | 2.6348 | 1.6134 | 5/0/3 | 3/0/5 | 0.178 | 0.259 | 0.212 | 6.39 |
| `ackley10` | 8 | 2.8903 | 3.1739 | 3.1212 | 6/0/2 | 5/0/3 | 0.284 | 0.335 | 0.275 | 4.14 |
| `rosenbrock10` | 2 | 9.98 | 10.979 | 9.7188 | 5/0/3 | 2/0/6 | 0.203 | 0.353 | 0.195 | 10.50 |
| `rosenbrock10` | 4 | 14.397 | 15.543 | 24.67 | 3/0/5 | 6/0/2 | 0.173 | 0.264 | 0.152 | 6.33 |
| `rosenbrock10` | 8 | 80.226 | 38.376 | 51.274 | 1/0/7 | 3/0/5 | 0.288 | 0.336 | 0.236 | 4.17 |

- **Aggregate paired record (96 runs)**: `posterior_schur` vs `prior_kernel` = **55W / 0T / 41L**; `posterior_schur` vs `none` = **49W / 0T / 47L**.

## 5. ConstrainedBayesOpt Mixed-Plateau Acquisition (R2-C01, 10 Seeds, 60 Evals)

Compares V7.0.0 (unweighted `argmax sum_k sd_k(x)` during plateau escape) against V8.0a (`log(max(sum_plateau_sd, 1e-12)) + sum_{j informative} log P(g_j(x) <= 0)`).

| Benchmark | Evals | V7 Feasible (/10) | V8.0a Feasible (/10) | V7 Med 1st Feas Eval | V8.0a Med 1st Feas Eval |
|---|---:|---:|---:|---:|---:|
| `mixed_plateau_2d` | 60 | 10/10 | **10/10** | 20.5 | **14.5** |
| `mixed_plateau_4d` | 60 | 4/10 | **10/10** | 9.0 | **9.0** |

## 6. Contracts & Limitations

- **Mathematical exactness**: incremental Cholesky row append matches dense Cholesky to `< 1e-12` (0-ULP arithmetic order for unchanged lengthscales/nugget); `predict_block` matches scalar `predict` to `< 1e-13`; Schur-complement conditioned batch variances match an independent $(M + q) \times (M + q)$ dense Kriging-Believer GP oracle to `< 1e-11`.
- **Cancellation safety**: incremental append writes strictly to rows `>= m_fit_` and pre-commit scratch `alpha_tmp_`, leaving the prior fitted snapshot 100% bit-exact intact upon cancellation at any checkpoint.
- **ARD amortization scope**: `SurrogateConfig::ard_refit_interval` defaults to `1` on standalone `RankGpModel` (preserving strict V7 backward compatibility), `4` on `ConstrainedBayesOpt`, `8` on `BayesOpt` / `SurrogateMoeaD`, `16` on `BatchBayesOpt` / `SurrogateLShade`, and `24` on `SurrogateSepCmaEs` (~2 generations). `SurrogateMoeaD` and `SurrogateSepCmaEs` also pass `force_ard = true` on ideal/incumbent improvements, reserving $O(M^2)$ incremental Cholesky for non-improving steps. Setting `ard_refit_interval = 1` restores V7 per-step ARD frequency while keeping the full 16-wide SIMD `predict_block()` speedup.
- **Batch conditioning semantics**: `BatchDiversityMode::posterior_schur` implements exact Kriging-Believer variance conditioning (hallucinating pending batch points at their current GP posterior mean $\mu_D(x_r)$ with observation noise `active_nugget()`). It is not a full Monte-Carlo $q$-EI joint integral over pending observations.

