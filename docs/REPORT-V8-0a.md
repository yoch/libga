# Libga V8.0a Causal & Paired A/B Qualification Report

## 1. Provenance, Hardware & Pinned Baseline

- **Pinned V7.0.0 baseline**: signed tag `v7.0.0` (`e8c2788f4c65d04e8bfe206c9b172117d28f5929`, headers digest `d038d79b33e408b8...`, immutable reference in Git history).
- **V8.0a headers digest**: `f81fe8fc26216b45...` (sources digest `ef6458116a928782...`).
- **CPU / Arch / SIMD**: `Apple M5 Pro` (`arm64`, compiler SIMD macros: `ARM_NEON`).
- **Compiler / Flags**: `Apple clang version 21.0.0 (clang-2100.5.3.3)` (`-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Werror`).
- **Qual binaries SHA-256**: base `7aaeabd17d5759b8...`, opt `1eb5e3faa7b99996...` (identifiers for the two binaries compiled from pinned `v7.0.0` and V8.0a headers).
- **Independent verification**: every engine, ARD sweep, batch diversity, plateau, and wall-clock run emits raw decision/constraint/Pareto witnesses (`best_x`, `best_g`, `pareto_x`, `pareto_f`) independently re-evaluated in pure Python, plus independent `CountingProblem` call counters (`real_eval_calls == evaluations`) and zero hot-loop heap allocations.
- **Historical reports note (F07)**: reports `REPORT-V5-V6.md`, `REPORT-V6-1.md`, `REPORT-V6-2.md`, and `REPORT-V7.md` on this branch are live non-regression runs executed against current V8.0a headers (with explicit current `headers_digest`); the frozen historical V7.0.0 proofs remain preserved immutably at signed tag `v7.0.0` (`e8c2788f4c65`).

## 2. Six-Way GP Causal Ablation + Isotropic Control & SIMD Tile Sweep (A04, C05, R2-B02)

Separates mathematical workload reduction (amortized ARD), identical-model algorithmic speedup (incremental Cholesky at identical ARD), and identical-model SIMD block TRSM (`d = 6`, 5 interleaved reps per size). Per-probe numerical parity (16 common probes evaluated at BOTH mid-append [Step 7, `M-9`] and late-append [Step 15, `M-1`] active-incremental stages, with exact IEEE-754 ULP distance and FNV-1a bit-digest verification) is verified across every mathematically equivalent pair.

| Archive M | V7 Hist (fit/pred ms) | V8 Compat (ms) | V8 SIMD-Only (ms) | V8 ARD-Full Ctrl (ms) | V8 Inc-Scalar (ms) | V8 Full (ms) | V7 Iso -> V8 Iso-Inc (ms) | Total Speedup (V7->V8 Full) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.25 / 2.53 | 2.73 | 1.31 | 0.24 / 2.52 | 0.08 / 2.51 | 0.09 / 1.12 | 2.77 -> 1.17 | **2.31x** |
| 112 | 1.15 / 6.88 | 7.78 | 3.32 | 1.12 / 6.97 | 0.28 / 6.91 | 0.28 / 2.47 | 8.02 -> 2.62 | **2.89x** |
| 256 | 13.84 / 39.65 | 49.21 | 19.65 | 13.90 / 39.61 | 2.49 / 39.58 | 2.47 / 9.93 | 53.35 -> 10.67 | **4.32x** |
| 512 | 120.97 / 183.49 | 269.55 | 121.15 | 122.30 / 183.58 | 18.56 / 183.07 | 18.53 / 35.19 | 305.60 -> 38.82 | **5.65x** |

### Multi-Stage Per-Probe Numerical Parity (`M = 512`, 16 Mid-Append [Step 7] + 16 Late-Append [Step 15] Active-Incremental Probes x 5 Reps, R2-B02)

| Equivalent Pair | Max `|dmu|` | Max `|dvar|` | Max Rel Diff | Max ULP | Bit-Exact Digest |
|---|---:|---:|---:|---:|---|
| `v7_hist vs v8_compat` | 2.686e-13 | 1.027e-15 | 1.216e-11 | 75628 | no |
| `v7_hist vs v8_simd_only` | 2.686e-13 | 9.996e-16 | 1.216e-11 | 75628 | no |
| `v8_ard_full_ctrl vs v8_inc_scalar` | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 | yes |
| `v8_ard_full_ctrl vs v8_full` | 0.000e+00 | 1.110e-15 | 1.667e-13 | 1280 | no |
| `v7_iso vs v8_iso_inc` | 2.860e-13 | 9.992e-16 | 3.826e-11 | 205793 | no |

### SIMD Block TRSM Tile-Width Sweep (`M = 256`, `d = 6`, Identical Posterior, Per-Probe Parity Verified)

| Tile Width B | 1 | 2 | 3 | 4 | 7 | 8 | 15 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Median 16x256 Pred (ms) | 39.71 | 30.22 | 41.80 | 20.81 | 44.21 | 14.38 | 30.74 | 9.99 |
| Speedup vs Scalar (B=1) | **1.00x** | **1.31x** | **0.95x** | **1.91x** | **0.90x** | **2.76x** | **1.29x** | **3.98x** |

### Preallocated Buffer Memory Footprint (`BatchBayesOpt`, C05)

| Config `(C, M, q, d)` | GP Core (KiB) | Default `prior_kernel` Total (KiB) | `posterior_schur` Extra Buffers (KiB) | `posterior_schur` Total (KiB) |
|---|---:|---:|---:|---:|
| `(256, 112, 8, 8)` | 152.9 | 174.4 | 244.5 | 418.9 |
| `(256, 512, 32, 10)` | 2309.9 | 2339.6 | 1100.0 | 3439.6 |
| `(4096, 2048, 256, 10)` | 33809.9 | 34240.1 | 74304.0 | 108544.1 |

## 3. All 6 Surrogate Engines Paired A/B with Decomposed Timings (5 Seeds, AB/BA, F05, R2-E03)

`batch_bo` compares default `prior_kernel` (V7.0.0) vs default `prior_kernel` (V8.0a). Timings are decomposed into measured solver phases (`build_ms`, `search_ms`, `extract_ms`) and their sum `total_ms` (excluding external benchmark-wrapper setup, not full OS process wall time).

| Engine | Benchmark | Evals | V7 Search / Total (ms) | V8.0a Search / Total (ms) | Search Speedup | Total Speedup | V7 Feas Med Score | V8.0a Feas Med Score | V8.0a Inc/Full/Noop Fits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bo` | `hartmann6` | 160 | 59.85 / 59.87 | 21.70 / 21.73 | **2.76x** | **2.76x** | -3.3147 | -3.3161 | 635/95/0 |
| `batch_bo` | `hartmann6` | 160 | 15.67 / 15.71 | 6.55 / 6.58 | **2.39x** | **2.39x** | -3.3129 | -3.3168 | 135/50/0 |
| `sa_lshade` | `ackley10` | 200 | 7.60 / 7.62 | 5.09 / 5.12 | **1.49x** | **1.49x** | 1.9672 | 1.9485 | 162/111/0 |
| `sa_sepcma` | `rosenbrock10` | 200 | 3.37 / 3.39 | 2.42 / 2.44 | **1.40x** | **1.39x** | 15.846 | 11.617 | 19/76/0 |
| `cbo` | `spring` | 120 | 122.89 / 122.97 | 48.65 / 48.72 | **2.53x** | **2.52x** | 0.012746 | 0.01445 | 2050/700/0 |
| `cbo` | `beam` | 140 | 235.99 / 236.06 | 89.66 / 89.74 | **2.63x** | **2.63x** | 1.7442 | 1.7729 | 2880/960/0 |
| `sa_moead` | `zdt1_6d` | 160 | 14.26 / 14.30 | 6.97 / 7.02 | **2.05x** | **2.04x** | 0.46272 (HV) | 0.46398 (HV) | 170/212/0 |

## 4. ARD Amortization Cadence Sensitivity Sweep (A05, R2-E01)

Covers all 6 surrogate engines (`bo`, `batch_bo`, `sa_lshade`, `sa_sepcma`, `cbo`, `sa_moead`) across `ard_refit_interval = 1` (V7 ARD frequency) vs V8.0a defaults vs aggressive cadences on strongly anisotropic (`aniso10`, `aniso32`), curved-valley (`rosenbrock10`), multimodal (`ackley10`, `hartmann6`), constrained (`spring`), multi-objective (`zdt1_6d`, HV), and frequent-eviction (`evict_hartmann6`, `max_archive = 48`) problems. Note: enabling `ard_refit_interval > 1` changes the statistical model and does not preserve V7 trajectories.

| Engine / Benchmark | Evals | Cadence K | Med Score | Med Search (ms) | Mean Inc/Full Fits | Mean ARD Refits |
|---|---:|---:|---:|---:|---:|---:|
| `bo` / `aniso10` | 160 | 1 | 87.976 | 30.20 | 27.2 / 110.8 | 138.0 |
| `bo` / `aniso10` | 160 | 4 | 101.23 | 26.47 | 103.0 / 35.0 | 35.0 |
| `bo` / `aniso10` | 160 | 8 | 90.81 | 25.35 | 120.0 / 18.0 | 18.0 |
| `bo` / `aniso10` | 160 | 16 | 152.09 | 24.70 | 129.0 / 9.0 | 9.0 |
| `sa_sepcma` / `aniso32` | 200 | 1 | 3895.7 | 3.64 | 0.0 / 14.0 | 14.0 |
| `sa_sepcma` / `aniso32` | 200 | 8 | 3895.7 | 3.65 | 0.0 / 14.0 | 14.0 |
| `sa_sepcma` / `aniso32` | 200 | 24 | 3702.4 | 3.52 | 2.8 / 11.2 | 11.2 |
| `sa_sepcma` / `aniso32` | 200 | 48 | 3295.1 | 3.24 | 4.2 / 9.8 | 9.8 |
| `sa_sepcma` / `rosenbrock10` | 200 | 1 | 11.496 | 2.65 | 0.0 / 19.0 | 19.0 |
| `sa_sepcma` / `rosenbrock10` | 200 | 8 | 11.496 | 2.64 | 0.0 / 19.0 | 19.0 |
| `sa_sepcma` / `rosenbrock10` | 200 | 24 | 13.927 | 2.33 | 4.4 / 14.6 | 14.6 |
| `sa_sepcma` / `rosenbrock10` | 200 | 48 | 12.472 | 2.28 | 4.8 / 14.2 | 14.2 |
| `sa_lshade` / `ackley10` | 200 | 1 | 1.5026 | 7.34 | 0.0 / 54.2 | 54.2 |
| `sa_lshade` / `ackley10` | 200 | 4 | 1.8334 | 6.14 | 9.6 / 43.8 | 43.8 |
| `sa_lshade` / `ackley10` | 200 | 16 | 2.0141 | 5.31 | 32.2 / 22.0 | 22.0 |
| `sa_lshade` / `ackley10` | 200 | 32 | 2.0165 | 4.62 | 37.0 / 17.2 | 17.2 |
| `cbo` / `spring` | 120 | 1 | 0.013134 | 55.60 | 111.2 / 438.8 | 550.0 |
| `cbo` / `spring` | 120 | 2 | 0.01352 | 51.53 | 275.0 / 275.0 | 275.0 |
| `cbo` / `spring` | 120 | 4 | 0.013845 | 48.37 | 410.0 / 140.0 | 140.0 |
| `cbo` / `spring` | 120 | 8 | 0.014456 | 46.59 | 480.0 / 70.0 | 70.0 |
| `bo` / `evict_hartmann6` | 120 | 1 | -3.1886 | 6.80 | 1.8 / 104.2 | 106.0 |
| `bo` / `evict_hartmann6` | 120 | 8 | -3.1765 | 6.71 | 30.0 / 76.0 | 76.0 |
| `bo` / `evict_hartmann6` | 120 | 16 | -3.1922 | 6.69 | 32.0 / 74.0 | 74.0 |
| `batch_bo` / `hartmann6` | 160 | 1 | -3.198 | 8.10 | 0.0 / 37.0 | 37.0 |
| `batch_bo` / `hartmann6` | 160 | 8 | -3.1644 | 7.11 | 18.0 / 19.0 | 19.0 |
| `batch_bo` / `hartmann6` | 160 | 16 | -3.1903 | 6.59 | 27.0 / 10.0 | 10.0 |
| `batch_bo` / `hartmann6` | 160 | 32 | -3.194 | 6.23 | 32.0 / 5.0 | 5.0 |
| `sa_moead` / `zdt1_6d` | 160 | 1 | 0.3898 | 8.77 | 2.0 / 75.2 | 77.2 |
| `sa_moead` / `zdt1_6d` | 160 | 4 | 0.3898 | 8.82 | 2.0 / 75.2 | 77.2 |
| `sa_moead` / `zdt1_6d` | 160 | 8 | 0.38976 | 7.25 | 32.8 / 46.4 | 47.2 |
| `sa_moead` / `zdt1_6d` | 160 | 16 | 0.39032 | 6.03 | 48.4 / 30.8 | 31.6 |

## 5. BatchBayesOpt Acquisition Qualification: 20-Seed Diversity Study (A01) & 2x3 Tie-Break Ablation (D02)

Default `BatchBayesOptConfig::diversity_mode` remains `BatchDiversityMode::prior_kernel` (A01); `posterior_schur` is opt-in (greedy Kriging Believer, NOT joint Monte-Carlo $q$-EI). Normalized paired differences `(schur - prior) / IQR(prior)` are negative when `posterior_schur` improves on `prior_kernel`. Severe regression `> 0.25 IQR` denotes `(schur - prior) / IQR(prior) > 0.25` (NOT a 25% relative score degradation, R2-E02); 95% CIs are per-cell conditional paired bootstrap intervals (2,000 deterministic resamples, no multiple-comparison adjustment).

| Benchmark | q | Prior-K Med (Default) | Schur Med (Opt-In) | None Med | Schur vs Prior-K W/T/L | Norm Diff Mean [95% CI] | Severe Reg (>0.25 IQR) | Prior-K / Schur `ask()` (ms) |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `hartmann6` | 2 | -3.3162 | -3.3197 | -3.3138 | 12/0/8 | -0.092 [-0.399, +0.157] | 10% | 5.78 / 6.22 |
| `hartmann6` | 4 | -3.2666 | -3.3113 | -3.3067 | 17/0/3 | -0.218 [-0.436, -0.036] | 5% | 3.32 / 3.83 |
| `hartmann6` | 8 | -3.168 | -3.1926 | -3.2261 | 13/0/7 | +0.078 [-0.237, +0.450] | 30% | 2.11 / 2.66 |
| `hartmann6` | 16 | -3.0233 | -3.0984 | -3.0943 | 14/0/6 | -0.324 [-0.669, +0.042] | 25% | 1.39 / 1.91 |
| `oscillator8` | 2 | 0.033055 | 0.014641 | 0.013972 | 14/0/6 | -0.514 [-0.938, -0.069] | 25% | 9.09 / 9.67 |
| `oscillator8` | 4 | 0.1077 | 0.04062 | 0.033673 | 18/0/2 | -0.530 [-0.792, -0.301] | 5% | 5.19 / 5.90 |
| `oscillator8` | 8 | 0.44409 | 0.54369 | 0.33965 | 9/0/11 | -0.139 [-0.872, +0.509] | 45% | 3.26 / 3.97 |
| `oscillator8` | 16 | 2.3446 | 1.6826 | 1.3773 | 12/0/8 | -0.259 [-0.566, +0.067] | 25% | 2.16 / 2.81 |
| `ackley10` | 2 | 2.4774 | 1.6183 | 2.2406 | 15/0/5 | -0.558 [-1.073, +0.010] | 20% | 9.89 / 10.43 |
| `ackley10` | 4 | 2.4732 | 2.0426 | 1.9268 | 11/0/9 | -0.251 [-0.718, +0.210] | 40% | 5.69 / 6.39 |
| `ackley10` | 8 | 3.2151 | 3.0149 | 3.1212 | 13/0/7 | -0.216 [-0.592, +0.141] | 30% | 3.43 / 4.20 |
| `ackley10` | 16 | 4.3329 | 3.8577 | 3.7985 | 14/0/6 | -1.288 [-2.027, -0.541] | 15% | 2.47 / 3.16 |
| `rosenbrock10` | 2 | 11.533 | 10.067 | 10.639 | 11/0/9 | -0.328 [-3.447, +2.513] | 35% | 9.91 / 10.47 |
| `rosenbrock10` | 4 | 19.998 | 14.808 | 22.247 | 12/0/8 | -0.082 [-0.293, +0.159] | 10% | 5.68 / 6.38 |
| `rosenbrock10` | 8 | 41.69 | 72.465 | 56.956 | 6/0/14 | +0.294 [-0.060, +0.645] | 45% | 3.44 / 4.23 |
| `rosenbrock10` | 16 | 130.83 | 110.65 | 132.05 | 10/0/10 | -0.048 [-0.333, +0.245] | 30% | 2.49 / 3.18 |

### 2x3 Lexicographic LCB Tie-Break Causal Ablation (D02, R2-C03, 10 Seeds)

When `tb = 1`, exact EI ties (both zero-EI and strictly positive-EI ties) are broken lexicographically by larger `-LCB` (`tb0 == tb1` below reflects the absence of exact EI ties on these continuous benchmarks; positive-EI tie divergence is verified deterministically in `audit_v8_0a_r2()`).

| Benchmark | q | Prior-K (tb=0 / tb=1) | Schur (tb=0 / tb=1) | None (tb=0 / tb=1) |
|---|---:|---:|---:|---:|
| `hartmann6` | 4 | -3.2962 / -3.2962 | -3.3196 / -3.3196 | -3.3098 / -3.3098 |
| `hartmann6` | 8 | -3.2246 / -3.2246 | -3.2518 / -3.2518 | -3.2822 / -3.2822 |
| `rosenbrock10` | 4 | 23.296 / 23.296 | 27.904 / 27.904 | 16.641 / 16.641 |
| `rosenbrock10` | 8 | 72.446 / 72.446 | 42.418 / 42.418 | 39.982 / 39.982 |

## 6. ConstrainedBayesOpt Mixed-Plateau Causal Ablation (E01) & Unfavorable Cases (E02)

Isolates `mixed_plateau_weighting = false` (V8 pure plateau exploration, identical ARD & block TRSM) vs `mixed_plateau_weighting = true` (V8 weighted) alongside pinned V7.0.0 (10 seeds each).

| Benchmark | Evals | V7.0.0 Feas (/10, Med 1st) | V8 Pure Plateau (/10, Med 1st) | V8 Mixed-Weighted (/10, Med 1st) |
|---|---:|---|---|---|
| `mixed_plateau_2d` | 60 | 10/10 (20.5) | 10/10 (20.5) | **10/10 (14.5)** |
| `mixed_plateau_4d` | 60 | 4/10 (9.0) | 6/10 (12.5) | **10/10 (9.0)** |

### Unfavorable & Adversarial Plateau Cases (E02, V8 Pure vs V8 Mixed-Weighted, 10 Seeds)

| Adversarial Case | Evals | V8 Pure Plateau (/10, Med 1st) | V8 Mixed-Weighted (/10, Med 1st) |
|---|---:|---|---|
| `disjoint_2pockets` | 60 | 10/10 (22.0) | 10/10 (16.5) |
| `misleading_cons` | 60 | 9/10 (20.0) | 10/10 (21.0) |
| `correlated_cons` | 60 | 2/10 (26.0) | 10/10 (16.5) |
| `impossible_cons` | 40 | 0/10 (n/a) | 0/10 (n/a) |

## 7. Timed Deadline Reactivity: Cold-Refit (A03), Warm-Screening & Public Limits (R2-A01/A03), and Equal-Wall-Clock (F06)

### 7a. Cold-Refit Timed Reactivity (`timed_reactivity_ab` & `timed_reactivity_schur`, 3 Seeds)

Starts timed window immediately after LHS initialization (first step triggers cold GP refit). Every run verifies `delta_real_eval_calls == delta_engine_evaluations == started_before + started_after == completed_before + completed_after`, `0 <= started_before - completed_before <= 1`, and zero clock reads under `Budget(work)`.

| Workload | Param | Budget (ms) | V7 Med / Max Overshoot (ms) | V8.0a Med / Max Overshoot (ms) | V7 / V8 Started After DL |
|---|---:|---:|---:|---:|---:|
| `bo_m` | 64 | 1.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `bo_m` | 64 | 5.0 | 0.01 / 0.01 | 0.00 / 0.00 | 0 / 0 |
| `bo_m` | 256 | 1.0 | 0.00 / 0.01 | 0.00 / 0.01 | 0 / 0 |
| `bo_m` | 256 | 5.0 | 0.01 / 0.01 | 0.00 / 0.01 | 0 / 0 |
| `bo_m` | 512 | 1.0 | 0.03 / 0.04 | 0.03 / 0.04 | 0 / 0 |
| `bo_m` | 512 | 5.0 | 0.06 / 0.07 | 0.05 / 0.06 | 0 / 0 |
| `bo_m` | 1024 | 1.0 | 0.01 / 0.04 | 0.02 / 0.03 | 0 / 0 |
| `bo_m` | 1024 | 5.0 | 0.08 / 0.08 | 0.06 / 0.12 | 0 / 0 |
| `cbo_k` | 1 | 1.0 | 0.00 / 0.01 | 0.00 / 0.00 | 0 / 0 |
| `cbo_k` | 1 | 5.0 | 0.01 / 0.03 | 0.00 / 0.01 | 0 / 0 |
| `cbo_k` | 8 | 1.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `cbo_k` | 8 | 5.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `cbo_k` | 32 | 1.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `cbo_k` | 32 | 5.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `samo_m` | 2 | 1.0 | 0.02 / 0.02 | 0.00 / 0.00 | 0 / 0 |
| `samo_m` | 2 | 5.0 | 0.01 / 0.02 | 0.00 / 0.00 | 0 / 0 |
| `samo_m` | 4 | 1.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `samo_m` | 4 | 5.0 | 0.00 / 0.01 | 0.00 / 0.00 | 0 / 0 |
| `samo_m` | 8 | 1.0 | 0.00 / 0.01 | 0.00 / 0.01 | 0 / 0 |
| `samo_m` | 8 | 5.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `samo_m` | 12 | 1.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `samo_m` | 12 | 5.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `batch_q` | 4 | 1.0 | 0.01 / 0.01 | 0.00 / 0.00 | 0 / 0 |
| `batch_q` | 4 | 5.0 | 0.00 / 0.01 | 0.00 / 0.00 | 0 / 0 |
| `batch_q` | 32 | 1.0 | 0.00 / 0.01 | 0.00 / 0.00 | 0 / 0 |
| `batch_q` | 32 | 5.0 | 0.00 / 0.01 | 0.00 / 0.02 | 0 / 0 |
| `batch_q` | 128 | 1.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `batch_q` | 128 | 5.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `batch_schur_q` | 4 | 1.0 | n/a | 0.00 / 0.00 | n/a / 0 |
| `batch_schur_q` | 4 | 5.0 | n/a | 0.00 / 0.00 | n/a / 0 |
| `batch_schur_q` | 32 | 1.0 | n/a | 0.00 / 0.00 | n/a / 0 |
| `batch_schur_q` | 32 | 5.0 | n/a | 0.00 / 0.00 | n/a / 0 |
| `batch_schur_q` | 128 | 1.0 | n/a | 0.00 / 0.00 | n/a / 0 |
| `batch_schur_q` | 128 | 5.0 | n/a | 0.00 / 0.00 | n/a / 0 |

### 7b. Warm-Screening Non-Vacuous Reactivity & Public-Limit Stress Cases (R2-A01, R2-A03, 3 Seeds)

GP snapshot is pre-fitted and ready BEFORE the timed window (`snapshot_size_before == M`, `delta_gp_fit_attempts == 0`), proving execution directly exercises Block TRSM screening, multi-GP acquisition (`K=64`, `M_obj=16`), `M=2048` 100 us budgets, and `q=256` Schur conditioning (`tiles_started = tiles_completed + tiles_cancelled > 0`).

| Workload | Param | Budget (ms) | Snap M | V7 Med / Max Ov (ms) | V8.0a Med / Max Ov (ms) | V8 Tiles (St/Co/Ca) | V8 SurrQ / AbSteps | V7 / V8 SA |
|---|---:|---:|---:|---:|---:|---|---|---:|
| `bo_m` | 256 | 1.0 | 256 | 0.01 / 0.01 | 0.00 / 0.01 | 97/94/3 | 752 / 3 | 0 / 0 |
| `bo_m` | 512 | 1.0 | 512 | 0.03 / 0.04 | 0.00 / 0.00 | 33/30/3 | 120 / 3 | 0 / 0 |
| `bo_m` | 1024 | 1.0 | 1024 | 0.07 / 0.07 | 0.00 / 0.00 | 12/9/3 | 18 / 3 | 0 / 0 |
| `bo_m` | 2048 | 0.1 | 2048 | 0.86 / 0.87 | 0.00 / 0.00 | 3/0/3 | 0 / 3 | 0 / 0 |
| `bo_m` | 2048 | 1.0 | 2048 | 0.91 / 0.97 | 0.01 / 0.01 | 3/0/3 | 0 / 3 | 0 / 0 |
| `cbo_k` | 8 | 1.0 | 64 | 0.00 / 0.00 | 0.00 / 0.00 | 1546/1543/3 | 6172 / 3 | 0 / 0 |
| `cbo_k` | 32 | 1.0 | 64 | 0.00 / 0.00 | 0.00 / 0.00 | 2303/2300/3 | 4600 / 3 | 0 / 0 |
| `cbo_k` | 64 | 0.1 | 64 | 0.00 / 0.01 | 0.00 / 0.00 | 223/220/3 | 440 / 3 | 0 / 0 |
| `cbo_k` | 64 | 1.0 | 64 | 0.00 / 0.00 | 0.00 / 0.00 | 2186/2183/3 | 4366 / 3 | 0 / 0 |
| `samo_m` | 4 | 1.0 | 64 | 0.00 / 0.00 | 0.00 / 0.00 | 517/514/3 | 8224 / 3 | 0 / 0 |
| `samo_m` | 12 | 1.0 | 64 | 0.00 / 0.00 | 0.00 / 0.00 | 1624/1621/3 | 6484 / 3 | 0 / 0 |
| `samo_m` | 16 | 0.1 | 64 | 0.00 / 0.00 | 0.00 / 0.00 | 155/152/3 | 608 / 3 | 0 / 0 |
| `samo_m` | 16 | 1.0 | 64 | 0.00 / 0.00 | 0.00 / 0.00 | 1614/1611/3 | 6444 / 3 | 0 / 0 |
| `batch_q` | 32 | 1.0 | 64 | 0.00 / 0.01 | 0.00 / 0.00 | 191/190/1 | 3040 / 3 | 0 / 0 |
| `batch_q` | 128 | 1.0 | 64 | 0.01 / 0.01 | 0.00 / 0.00 | 89/86/3 | 1376 / 3 | 0 / 0 |
| `batch_q` | 256 | 0.1 | 64 | 0.01 / 0.01 | 0.00 / 0.00 | 44/41/3 | 656 / 3 | 0 / 0 |
| `batch_q` | 256 | 1.0 | 64 | 0.01 / 0.01 | 0.00 / 0.00 | 48/48/0 | 768 / 0 | 0 / 0 |

| Schur Warm-Screen | q | Budget (ms) | Snap M | Med / Max Ov (ms) | Tiles (St/Co/Ca) | SelEntries / Slots / Upd(St/Co) / CondCa | SA |
|---|---:|---:|---:|---:|---|---|---:|
| `batch_schur_q` | 32 | 1.0 | 64 | 0.00 / 0.00 | 144/144/0 | 9 / 197 / 191/188 / 3 | 0 |
| `batch_schur_q` | 128 | 1.0 | 64 | 0.00 / 0.00 | 48/48/0 | 3 / 229 / 229/226 / 3 | 0 |
| `batch_schur_q` | 256 | 0.1 | 64 | 0.00 / 0.00 | 45/42/3 | 0 / 0 / 0/0 / 0 | 0 |
| `batch_schur_q` | 256 | 1.0 | 64 | 0.00 / 0.00 | 48/48/0 | 3 / 226 / 226/223 / 3 | 0 |
| `batch_schur_q` | 256 | 5.0 | 64 | 0.00 / 0.00 | 96/96/0 | 6 / 1131 / 1128/1126 / 3 | 0 |

### 7c. Equal-Wall-Clock V7.0.0 vs V8.0a (Strictly Deadline-Admissible & Post-Return Witnesses, 3 Engines x 3 Budgets x 2 Delays, 5 Seeds/Cell, F06/R2-D02/R2-E04)

Reports feasible admissible run counts (`feas/5`) before conditional medians; both admissible and post-return witnesses are independently re-evaluated in pure Python with monotonicity and Pareto dominance checks (these 18 cells are conditioned on 3 specific engine/benchmark pairs, not a universal dominance claim).

| Engine / Bench | Budget | Delay | V7 Adm Feas & Med (Comp Before DL) | V8.0a Adm Feas & Med (Comp Before DL) | V7 / V8 Max Overshoot (ms) | V7 / V8 Post-Return Final Score |
|---|---:|---:|---|---|---:|---|
| `bo` / `hartmann6` | 5 ms | 0 us | 5/5, -3.2784 (63 ev) | 5/5, **-3.3117** (79 ev) | 0.01 / 0.00 | -3.2784 / -3.3117 |
| `bo` / `hartmann6` | 5 ms | 100 us | 5/5, -2.7797 (36 ev) | 5/5, **-2.8505** (38 ev) | 0.01 / 0.07 | -2.7797 / -2.8505 |
| `bo` / `hartmann6` | 15 ms | 0 us | 5/5, -3.3089 (98 ev) | 5/5, **-3.3175** (128 ev) | 0.00 / 0.01 | -3.3089 / -3.3175 |
| `bo` / `hartmann6` | 15 ms | 100 us | 5/5, -3.2988 (75 ev) | 5/5, **-3.3117** (88 ev) | 0.10 / 0.07 | -3.2988 / -3.3117 |
| `bo` / `hartmann6` | 50 ms | 0 us | 5/5, -3.3135 (150 ev) | 5/5, **-3.3177** (204 ev) | 0.01 / 0.02 | -3.3135 / -3.3177 |
| `bo` / `hartmann6` | 50 ms | 100 us | 5/5, -3.3135 (135 ev) | 5/5, **-3.3175** (174 ev) | 0.10 / 0.03 | -3.3135 / -3.3175 |
| `cbo` / `spring` | 5 ms | 0 us | 5/5, 0.031571 (32 ev) | 5/5, **0.022527** (41 ev) | 0.02 / 0.00 | 0.031571 / 0.022527 |
| `cbo` / `spring` | 5 ms | 100 us | 4/5, 0.054002 (24 ev) | 5/5, **0.047145** (28 ev) | 0.04 / 0.05 | 0.054002 / 0.047145 |
| `cbo` / `spring` | 15 ms | 0 us | 5/5, 0.016183 (53 ev) | 5/5, **0.014074** (69 ev) | 0.02 / 0.00 | 0.016183 / 0.014074 |
| `cbo` / `spring` | 15 ms | 100 us | 5/5, 0.017444 (46 ev) | 5/5, **0.016149** (56 ev) | 0.08 / 0.06 | 0.017444 / 0.016149 |
| `cbo` / `spring` | 50 ms | 0 us | 5/5, **0.013507** (86 ev) | 5/5, 0.013514 (116 ev) | 0.08 / 0.00 | 0.013507 / 0.013514 |
| `cbo` / `spring` | 50 ms | 100 us | 5/5, 0.013741 (81 ev) | 5/5, **0.013514** (106 ev) | 0.07 / 0.00 | 0.013741 / 0.013514 |
| `sa_moead` / `zdt1_6d` | 5 ms | 0 us | 5/5, 0.31236 (113 ev) | 5/5, **0.49604** (136 ev) | 0.01 / 0.01 | 0.31236 / 0.49604 |
| `sa_moead` / `zdt1_6d` | 5 ms | 100 us | 5/5, 0 (45 ev) | 5/5, 0 (46 ev) | 0.04 / 0.07 | 0 / 0.14555 |
| `sa_moead` / `zdt1_6d` | 15 ms | 0 us | 5/5, 0.31986 (162 ev) | 5/5, **0.53494** (196 ev) | 0.02 / 0.04 | 0.31986 / 0.53494 |
| `sa_moead` / `zdt1_6d` | 15 ms | 100 us | 5/5, 0.31236 (107 ev) | 5/5, **0.49424** (117 ev) | 0.04 / 0.08 | 0.31236 / 0.49424 |
| `sa_moead` / `zdt1_6d` | 50 ms | 0 us | 5/5, 0.68272 (277 ev) | 5/5, **0.86472** (371 ev) | 0.03 / 0.06 | 0.68272 / 0.86472 |
| `sa_moead` / `zdt1_6d` | 50 ms | 100 us | 5/5, 0.56242 (210 ev) | 5/5, **0.75721** (250 ev) | 0.10 / 0.01 | 0.56242 / 0.75721 |

## 8. Contracts, Numerical Accuracy & Scope Boundaries

- **Numerical accuracy (B02, R2-B02/B04)**: `RankGpModel` shares a single `factor_cholesky_row()` helper between incremental and full paths; factorization residual $\|L L^\top - (K + \sigma_n^2 I)\|_\infty < 10^{-12}$ and linear-system residual $\|(K + \sigma_n^2 I)\alpha - y_{\text{warped}}\|_\infty < 10^{-11}$ are verified against an independent dense Cholesky oracle, with `<= 4 ULP` enforced across all compilers in `audit_v8_0a_r1()` (0-ULP observed locally on identical-path AppleClang 21 and GCC 16 builds). Canonical ordered `kernel_corr()` guarantees bit-exact symmetry `k(a,b) == k(b,a)` and exact `k(a,a) == 1.0`, while factorization uses materialized pre-scaled archive coordinates (cross-path differences bounded by covariance residual tests).
- **Escalated-nugget & cancellation contract (B03/B04/B05, R2-B03)**: incremental appends continue at `active_nugget()` (Cauchy interlacing) and fall back cleanly to full Cholesky restarting from `max(1e-9, cfg.nugget)` on instability; cancelling prior to full-Cholesky invalidation preserves every committed snapshot field and prediction bit-exactly; `fit_with_cancel()` returning `FitStatus::success` satisfies exact conservation `full_fits() + incremental_fits() + noop_fits() == gp_fits`. TRSM cancellation is swept across entry, kernel, TRSM, and finalization phases for all tile widths `1..16` with `BlockScratch` reuse and padding-sentinel verification in `audit_v8_0a_r2()`.
- **Batch Schur hybrid fallback & tie-break contracts (C04, R2-C02/C03, R2-A02)**: on Schur numerical anomaly at slot `s`, `select_batch_from_pool()` executes a deterministic hybrid fallback retaining Schur conditioning from already-committed slots `< s` and switching to `prior_kernel` penalization from failing slot `s` onward (Pass 2 is an indivisible atomic commit, verified against a hybrid reference oracle + premature-Pass-1 mutation detector in `audit_v8_0a_r2()`). Under timed budgets, `BatchBayesOpt` routes active candidates in history-filtered sparse tiles through interruptible `count = 1` block TRSM (`R2-A02`). Lexicographic LCB tie-breaking resolves all exact EI ties (both zero-EI and strictly positive-EI).
- **API & migration contracts (C01/C02/D03/E03)**: `predict_block*` requires disjoint buffers, leaves stride padding `[fitted_size()..v_stride-1]` untouched, and performs zero clock reads under `Budget(work)`. `posterior_cov_from_v()` requires whitened vectors from the active committed snapshot. `BatchBayesOpt::run()` dispatches through `invoke_eval_const()` whenever `evaluate() const` is available (matching `run_parallel()`). `ConstrainedBayesOpt` falls back deterministically to `argmax sum_plateau_sd` (or `0.5 / K` scaled mean finite log-PoF) if all candidates saturate to `-inf`.

