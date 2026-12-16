# libga V6.1: Targeted Performance Optimizations & Extended Scientific Qualification

Measured on `macOS-27.2.1-arm64-arm-64bit-Mach-O` (`Apple clang version 21.0.0 (clang-2100.5.3.3)`, C++17 Release `-O3 -Werror`). Every optimization below is paired against the unmodified pre-V6.1 baseline on the same machine, verifies **zero allocations inside the hot loop**, and preserves exact numerical/algorithmic contracts (including bit-for-bit fixed-work equivalence for VRPTW Split caching and PFSP cached-DP insertion LS).

## 1. VRPTW: Content-Verified 4-Way Split Cache & Selective Pair Monoid Rebuild

A 4-way set-associative Split cache inside `Vrptw::Workspace` (keyed by exact full giant-tour equality, never pointer address or unverified hash, and never caching non-finite Splits) eliminates redundant $O(n^2)$ Split DP runs across `evaluate()`, `hash()`, `distance()`, `recombine()`, and `improve()`. Inter-route `Relocate` and `2-opt*` also copy unchanged routes’ precomputed prefix/suffix monoid slices rather than recomputing all routes.

| Case | Budget | Bit-Exact (Fixed Work) | Splits/Child (Base → Opt) | Cache Hit Rate | Throughput Gain | Mean Dist (Base → Opt) | Feasible |
|---|---:|:---:|---:|---:|---:|---:|---:|
| `solomon50-full` | 0.30 s × 5 | YES | 46.9 → **2.15** | **95.4%** | **1.81×** | 857.63 → **857.63** | 5/5 |
| `solomon100-full` | 0.60 s × 5 | YES | 57.8 → **2.61** | **95.5%** | **2.06×** | 1523.61 → **1519.30** | 5/5 |
| `solomon100-no-ls` | 0.60 s × 5 | YES | 59.4 → **1.41** | **97.3%** | **13.72×** | 2034.31 → **1751.10** | 5/5 |

## 2. GCP: Incremental Conflicting-Vertices List & Lazy Tabu Read

`Gcp::Workspace` maintains a dense list `conf_verts[0..conf_cnt-1]` with inverse index `conf_pos[v]` updated in $O(1)$ per neighbor whose conflict count crosses `0 <-> >0`, reducing each TabuCol move scan from $O(V \cdot K)$ to $O(|C| \cdot K)$ while skipping `tabu[v * K + c]` reads whenever `delta > max(best_delta, fb_delta)`. Verified move-by-move against the independent differential TabuCol oracle.

| Instance | Budget | Base Conflicts | Opt Conflicts | Base Moves/s | Opt Moves/s | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `gcp-120-k10` | 0.30 s × 5 | 0.00 | **0.00** | 1.04M | **1.03M** | **0.99×** |
| `gcp-dsjc140-k18` | 0.60 s × 5 | 1.20 | **1.00** | 1.77M | **1.90M** | **1.07×** |
| `dsjc250-k28` | 0.60 s × 3 | 2.00 | **2.33** | 0.94M | **1.06M** | **1.13×** |
| `dsjc500-k48` | 0.80 s × 3 | 21.00 | **15.67** | 0.21M | **0.29M** | **1.40×** |
| `sparse1000-k10` | 0.60 s × 3 | 0.00 | **0.00** | 0.85M | **1.10M** | **1.29×** |

## 3. PFSP: Cached-Prefix/Suffix Taillard DP, Exact Early-Abort & Pass-Cap Ablation

In `Pfsp::improve()`, caching the current sequence’s forward heads `full_heads[0..n-1]` and backward tails `full_tails[0..n]` cuts head+tail DP work strictly in half (`n - 1` rows per probe instead of `2(n - 1)`) with zero sequence copies on non-improving probes (~97% of probes), while an exact monotonic lower bound (`fj + qt[j] >= cand_best`) prunes hopeless insertion positions early. Removing the redundant adjacent-swap polish after exhaustive 1-job insertion (every adjacent swap is already a 1-job insertion) saves another ~15% CPU. The optional `max_ls_passes` cap resolves the tight-budget stall observed on `N >= 100` instances (including Taillard `ta081`, 100×20).

| Instance | Budget | Bit-Exact | Speedup (Children) | Base Full | No-LS | Opt Full (unlimited) | Opt Capped (1 pass) | Opt Capped (2 pass) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| `pfsp-50x10` | 0.25 s × 5 | YES | **1.80×** | 2892.2 | 2902.8 | **2888.2** (min 2875) | 2895.6 | **2894.4** (min 2893) |
| `pfsp-100x10` | 0.40 s × 5 | YES | **2.11×** | 5782.6 | 5780.4 | **5781.2** (min 5779) | 5779.0 | **5779.8** (min 5779) |
| `ta051-50x20` | 0.50 s × 5 | YES | **1.90×** | 3893.0 | 3896.4 | **3893.0** (min 3893) | 3893.0 | **3893.2** (min 3893) |
| `ta081-100x20` | 0.80 s × 5 | YES | **2.28×** | 6321.8 | 6319.2 | **6312.8** (min 6302) | 6284.6 | **6279.6** (min 6271) |

## 4. Rank-GP Surrogates: Pre-Scaled Immutable Snapshot, Amortized Refit & Rentability Curves

`RankGpModel` now stores an immutable pre-scaled fitted snapshot (`u_fit_scaled_`, `inv_ell_`, `inv_L_diag_`, `m_fit_`), eliminating divisions inside both $O(M^2 d)$ `fit()` and $O(Q M d)$ `predict()` loops and safely supporting amortized refits even across archive evictions. Setting `SurrogateLShadeConfig::refit_interval = 4` (with `refit_on_improvement = true`) reduces measured `sa-lshade` surrogate overhead by **2.50×–2.61×** across the four continuous benchmarks below.

### 4a. Refit Policy Ablation (150 Real Evaluations × 5 Seeds)

| Benchmark | Engine | Policy | Mean Score | Mean GP Fits | Mean Overhead (ms) |
|---|---|---|---:|---:|---:|
| `hartmann6` | `sa-lshade` | `K=1` | -3.246 | 138.0 | 5.43 |
| `hartmann6` | `sa-lshade` | `K=2+imp` | -3.282 | 76.4 | 3.28 |
| `hartmann6` | `sa-lshade` | `K=4+imp` | -3.263 | 44.4 | 2.16 |
| `hartmann6` | `sa-lshade` | `K=8+imp` | -3.261 | 29.6 | 1.69 |
| `hartmann6` | `sa-lshade` | `per-gen+imp` | -3.242 | 37.4 | 2.09 |
| `hartmann6` | `bo` | `K=1` | -3.289 | 136.0 | 43.60 |
| `hartmann6` | `bo` | `K=4+imp` | -3.292 | 42.4 | 38.41 |
| `oscillator8` | `sa-lshade` | `K=1` | 7.019e-05 | 134.0 | 5.39 |
| `oscillator8` | `sa-lshade` | `K=2+imp` | 0.0001235 | 70.4 | 3.10 |
| `oscillator8` | `sa-lshade` | `K=4+imp` | 0.0001651 | 41.0 | 2.08 |
| `oscillator8` | `sa-lshade` | `K=8+imp` | 0.0001126 | 23.4 | 1.44 |
| `oscillator8` | `sa-lshade` | `per-gen+imp` | 0.0001258 | 29.4 | 1.77 |
| `oscillator8` | `bo` | `K=1` | 0.0002506 | 132.0 | 43.34 |
| `oscillator8` | `bo` | `K=4+imp` | 0.0002361 | 39.8 | 38.35 |
| `ackley10` | `sa-lshade` | `K=1` | 2.538 | 130.0 | 5.59 |
| `ackley10` | `sa-lshade` | `K=2+imp` | 2.585 | 70.2 | 3.30 |
| `ackley10` | `sa-lshade` | `K=4+imp` | 1.886 | 41.0 | 2.23 |
| `ackley10` | `sa-lshade` | `K=8+imp` | 2.894 | 23.0 | 1.47 |
| `ackley10` | `sa-lshade` | `per-gen+imp` | 2.38 | 25.8 | 1.69 |
| `ackley10` | `bo` | `K=1` | 2.516 | 128.0 | 44.82 |
| `ackley10` | `bo` | `K=4+imp` | 2.402 | 38.8 | 39.61 |
| `rosenbrock10` | `sa-lshade` | `K=1` | 61.12 | 130.0 | 5.56 |
| `rosenbrock10` | `sa-lshade` | `K=2+imp` | 80.83 | 70.4 | 3.28 |
| `rosenbrock10` | `sa-lshade` | `K=4+imp` | 83.17 | 39.2 | 2.13 |
| `rosenbrock10` | `sa-lshade` | `K=8+imp` | 61.52 | 24.8 | 1.60 |
| `rosenbrock10` | `sa-lshade` | `per-gen+imp` | 62.06 | 29.4 | 1.87 |
| `rosenbrock10` | `bo` | `K=1` | 48.09 | 128.0 | 44.64 |
| `rosenbrock10` | `bo` | `K=4+imp` | 28.82 | 40.4 | 39.63 |

### 4b. Equal Wall-Clock Rentability Curves (`T = 150 × eval_cost`, 10 µs to 100 ms per Evaluation)

| Benchmark | Eval Cost | Wall Budget | `lshade` | `sepcma` | `bo` | `sa-lshade` | `sa-sepcma` | Winner |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `hartmann6` | `10us` | 1.50 ms | -2.811 | -3.187 | -2.874 | -3.239 | -3.156 | **`sa-lshade`** |
| `hartmann6` | `100us` | 15.00 ms | -2.811 | -3.187 | -3.282 | -3.255 | -3.266 | **`bo`** |
| `hartmann6` | `1ms` | 150.00 ms | -2.811 | -3.187 | -3.287 | -3.263 | -3.268 | **`bo`** |
| `hartmann6` | `10ms` | 1500.00 ms | -2.811 | -3.187 | -3.289 | -3.263 | -3.268 | **`bo`** |
| `hartmann6` | `100ms` | 15000.00 ms | -2.811 | -3.187 | -3.289 | -3.263 | -3.268 | **`bo`** |
| `oscillator8` | `10us` | 1.50 ms | 0.0008849 | 0.002795 | 0.008978 | 0.002156 | 0.002929 | **`lshade`** |
| `oscillator8` | `100us` | 15.00 ms | 0.0008849 | 0.002749 | 0.0007095 | 0.0002112 | 0.001107 | **`sa-lshade`** |
| `oscillator8` | `1ms` | 150.00 ms | 0.0008849 | 0.002749 | 0.0002506 | 0.0001702 | 0.0008594 | **`sa-lshade`** |
| `oscillator8` | `10ms` | 1500.00 ms | 0.0008849 | 0.002749 | 0.0002506 | 0.0001702 | 0.0008594 | **`sa-lshade`** |
| `oscillator8` | `100ms` | 15000.00 ms | 0.0008849 | 0.002749 | 0.0002506 | 0.0001702 | 0.0008594 | **`sa-lshade`** |
| `ackley10` | `10us` | 1.50 ms | 4.328 | 3.423 | 6.423 | 4.108 | 3.455 | **`sepcma`** |
| `ackley10` | `100us` | 15.00 ms | 4.328 | 3.423 | 3.425 | 2.492 | 2.531 | **`sa-lshade`** |
| `ackley10` | `1ms` | 150.00 ms | 4.328 | 3.423 | 2.528 | 1.938 | 2.296 | **`sa-lshade`** |
| `ackley10` | `10ms` | 1500.00 ms | 4.328 | 3.423 | 2.516 | 1.922 | 2.286 | **`sa-lshade`** |
| `ackley10` | `100ms` | 15000.00 ms | 4.328 | 3.423 | 2.516 | 1.922 | 2.286 | **`sa-lshade`** |
| `rosenbrock10` | `10us` | 1.50 ms | 318 | 237.8 | 1417 | 298.8 | 216.1 | **`sa-sepcma`** |
| `rosenbrock10` | `100us` | 15.00 ms | 318 | 217.2 | 105.4 | 116.3 | 62.41 | **`sa-sepcma`** |
| `rosenbrock10` | `1ms` | 150.00 ms | 318 | 217.2 | 53.75 | 83.57 | 42.08 | **`sa-sepcma`** |
| `rosenbrock10` | `10ms` | 1500.00 ms | 318 | 217.2 | 48.09 | 83.57 | 42.08 | **`sa-sepcma`** |
| `rosenbrock10` | `100ms` | 15000.00 ms | 318 | 217.2 | 48.09 | 83.57 | 42.08 | **`sa-sepcma`** |

## 5. Sparse TSP Scaling & Adversarial Distributions (2,000 to 15,000 Cities)

Each row runs in a dedicated process (`0.5 s` search budget, `k = 24` neighbors, 0 hot-loop allocations) for exact per-process peak RSS.

| Distribution | Cities ($N$) | Mode | Build (ms) | 1st Tour (ms) | Init Length | Best Length | Overshoot (ms) | Peak RSS (MB) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| `uniform` | 2,000 | Dense | 13.7 | 0.2 | 407011.0 | 327195.8 | 0.00 | 36.3 |
| `uniform` | 2,001 | Sparse | 1.7 | 0.2 | 424053.2 | 331482.5 | 0.00 | 9.0 |
| `uniform` | 4,000 | Sparse | 3.3 | 0.6 | 567279.0 | 468641.2 | 0.01 | 9.6 |
| `uniform` | 8,000 | Sparse | 6.8 | 1.8 | 793567.2 | 659940.2 | 0.02 | 17.2 |
| `uniform` | 15,000 | Sparse | 14.0 | 8.5 | 1083032.0 | 902485.6 | 5.34 | 31.5 |
| `clustered` | 4,000 | Sparse | 7.9 | 0.8 | 92068.2 | 76252.9 | 0.01 | 9.6 |
| `collinear` | 4,000 | Sparse | 6.4 | 0.1 | 19993.6 | 19993.6 | 0.01 | 9.6 |
| `anisotropic` | 4,000 | Sparse | 33.7 | 0.5 | 2823045.7 | 2192905.6 | 0.01 | 9.6 |
| `coincident` | 4,000 | Sparse | 14.2 | 9.4 | 0.0 | 0.0 | 0.00 | 9.6 |
| `single_outlier` | 4,000 | Sparse | 27.0 | 0.6 | 28289760.5 | 28288688.0 | 0.01 | 9.6 |
| `clustered` | 15,000 | Sparse | 41.0 | 8.0 | 157841.5 | 131749.6 | 0.03 | 31.5 |
| `collinear` | 15,000 | Sparse | 32.3 | 1.1 | 19997.5 | 19995.7 | 9.87 | 31.6 |
| `anisotropic` | 15,000 | Sparse | 372.3 | 9.0 | 5673398.8 | 3153720.4 | 0.04 | 31.5 |
| `coincident` | 15,000 | Sparse | 206.4 | 138.2 | 0.0 | 0.0 | 114.32 | 31.5 |
| `single_outlier` | 15,000 | Sparse | 296.3 | 6.9 | 28294898.6 | 28293035.0 | 5.01 | 31.5 |

## 6. MOEA/D & MAP-Elites Algorithmic Quality Qualification

### 6a. MOEA/D on ZDT1–ZDT3 & DTLZ2 (10D, 5 Seeds, Exact 2D Hypervolume & IGD+)

| Benchmark | Budget | MOEA/D HV | Random HV | True Pareto HV | MOEA/D IGD+ | Random IGD+ | Extremes `(min f1, min f2)` |
|---|---:|---:|---:|---:|---:|---:|---|
| `ZDT1` | 2,000 | **0.8443** (96.4%) | 0.0000 | 0.8762 | **0.0169** | 1.1565 | (0.000, 0.095) |
| `ZDT1` | 6,000 | **0.8660** (98.8%) | 0.0000 | 0.8762 | **0.0050** | 1.0690 | (0.000, 0.007) |
| `ZDT2` | 2,000 | **0.5117** (94.3%) | 0.0000 | 0.5428 | **0.0143** | 1.9113 | (0.000, 0.068) |
| `ZDT2` | 6,000 | **0.5351** (98.6%) | 0.0000 | 0.5428 | **0.0039** | 1.8499 | (0.000, 0.000) |
| `ZDT3` | 2,000 | **1.3030** (97.9%) | 0.0567 | 1.3315 | **0.0104** | 0.9567 | (0.000, -0.752) |
| `ZDT3` | 6,000 | **1.3219** (99.3%) | 0.1217 | 1.3315 | **0.0055** | 0.8166 | (0.000, -0.773) |
| `DTLZ2` | 2,000 | **0.4121** (97.1%) | 0.1150 | 0.4242 | **0.0061** | 0.2048 | (0.000, 0.000) |
| `DTLZ2` | 6,000 | **0.4165** (98.2%) | 0.1535 | 0.4242 | **0.0038** | 0.1624 | (0.000, 0.000) |

### 6b. MAP-Elites vs Equal-Budget Random Search (5 Seeds)

| Benchmark | Budget | MAP-Elites Coverage | MAP-Elites QD-Score | Random Coverage | Random QD-Score | QD Gain |
|---|---:|---:|---:|---:|---:|---:|
| `discrete-8x8` | 500 | 100.0% | **56.74** | 100.0% | 57.84 | **0.98×** |
| `discrete-8x8` | 2,000 | 100.0% | **63.22** | 100.0% | 63.00 | **1.00×** |
| `planar-arm-6dof-20x20` | 2,000 | 76.8% | **245.14** | 52.1% | 75.53 | **3.25×** |
| `planar-arm-6dof-20x20` | 10,000 | 83.3% | **301.15** | 67.2% | 137.81 | **2.19×** |

## 7. Ranking BM25F: White-Box Hyperplane Baseline & 5-Fold Out-of-Sample Generalization

Uniform baseline `(1, ..., 1)` achieves **0.51923** NDCG@10. `coord-ascent-*` is an experimental white-box Learning-to-Rank coordinate ascent baseline that reads feature matrices directly to evaluate exact pairwise hyperplane breakpoints; all 6 `libga` engines remain strictly black-box.

| Solver | Full 50q NDCG@10 | Full Time (ms) | 5-Fold Train NDCG | 5-Fold Held-Out Test NDCG | Test Fold Std | Per-Query W/T/L vs Uniform |
|---|---:|---:|---:|---:|---:|---|
| `lshade` | 0.85859 | 3.89 | 0.85686 | 0.84160 | 0.03495 | 48W / 0T / 2L |
| `sepcma` | 0.87708 | 3.80 | 0.87175 | 0.86409 | 0.03032 | 49W / 0T / 1L |
| `brkga` | 0.80457 | 3.73 | 0.79924 | 0.78264 | 0.04445 | 48W / 0T / 2L |
| `bo` | 0.90737 | 85.89 | 0.90521 | 0.87595 | 0.02812 | 49W / 0T / 1L |
| `sa-lshade` | 0.89969 | 7.45 | 0.89851 | 0.87804 | 0.03221 | 49W / 0T / 1L |
| `sa-sepcma` | 0.90501 | 6.55 | 0.90572 | **0.88713** | 0.02784 | 49W / 0T / 1L |
| `coord-ascent-200` | 0.91346 | 4.93 | 0.90237 | 0.88276 | 0.02462 | 49W / 0T / 1L |
| `coord-ascent-full` | 0.92244 | 627.59 | 0.91948 | 0.90016 | 0.01699 | 49W / 0T / 1L |

## Reproduce V6.1 Qualification

```sh
python3 benchmarks/v6_1/eval.py --base-build /path/to/baseline/build --opt-build build
python3 -O benchmarks/v6_1/report.py --check
```
