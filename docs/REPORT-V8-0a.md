# Libga V8.0a Causal & Paired A/B Qualification Report

## 1. Provenance, Hardware & Pinned Baseline

- **Pinned V7.0.0 baseline**: signed tag `v7.0.0` (`e8c2788f4c65d04e8bfe206c9b172117d28f5929`, headers digest `d038d79b33e408b8...`, immutable reference in Git history).
- **V8.0a headers digest**: `6aead5ee9f86fdc2...` (sources digest `e934730dbfeba575...`).
- **CPU / Arch / SIMD**: `Apple M5 Pro` (`arm64`, compiler SIMD macros: `ARM_NEON`).
- **Compiler / Flags**: `Apple clang version 21.0.0 (clang-2100.5.3.3)` (`-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Werror`).
- **Qual binaries SHA-256**: base `6de245ca81d430be...`, opt `634dbb39e7c74df5...` (identifiers for the two binaries compiled from pinned `v7.0.0` and V8.0a headers).
- **Independent verification**: every engine, ARD sweep, batch diversity, plateau, and wall-clock run emits raw decision/constraint/Pareto witnesses (`best_x`, `best_g`, `pareto_x`, `pareto_f`) independently re-evaluated in pure Python, plus independent `CountingProblem` call counters (`real_eval_calls == evaluations`) and zero hot-loop heap allocations.
- **Historical reports note (F07)**: reports `REPORT-V5-V6.md`, `REPORT-V6-1.md`, `REPORT-V6-2.md`, and `REPORT-V7.md` on this branch are live non-regression runs executed against current V8.0a headers (with explicit current `headers_digest`); the frozen historical V7.0.0 proofs remain preserved immutably at signed tag `v7.0.0` (`e8c2788f4c65`).

## 2. Six-Way GP Causal Ablation + Isotropic Control & SIMD Tile Sweep (A04, C05)

Separates mathematical workload reduction (amortized ARD), identical-model algorithmic speedup (incremental Cholesky at identical ARD), and identical-model SIMD block TRSM (`d = 6`, 5 interleaved reps per size; checksums verified equal across mathematically equivalent variants `v7_hist == v8_compat == v8_simd_only`, `v8_ard_full_ctrl == v8_inc_scalar == v8_full`, and `v7_iso == v8_iso_inc`).

| Archive M | V7 Hist (fit/pred ms) | V8 Compat (ms) | V8 SIMD-Only (ms) | V8 ARD-Full Ctrl (ms) | V8 Inc-Scalar (ms) | V8 Full (ms) | V7 Iso -> V8 Iso-Inc (ms) | Total Speedup (V7->V8 Full) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.25 / 2.51 | 2.69 | 1.30 | 0.25 / 2.57 | 0.08 / 2.47 | 0.08 / 1.09 | 2.77 -> 1.16 | **2.36x** |
| 112 | 1.18 / 7.11 | 7.89 | 3.41 | 1.16 / 7.14 | 0.29 / 7.11 | 0.28 / 2.50 | 8.26 -> 2.65 | **2.97x** |
| 256 | 14.53 / 41.66 | 51.42 | 20.46 | 14.71 / 41.57 | 2.59 / 41.72 | 2.61 / 10.09 | 56.14 -> 10.90 | **4.43x** |
| 512 | 128.12 / 194.38 | 282.81 | 125.49 | 128.23 / 193.70 | 19.56 / 193.47 | 19.61 / 36.07 | 322.20 -> 39.71 | **5.78x** |

### SIMD Block TRSM Tile-Width Sweep (`M = 256`, `d = 6`, Identical Posterior, Checksums Verified Equal)

| Tile Width B | 1 | 2 | 3 | 4 | 7 | 8 | 15 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Median 16x256 Pred (ms) | 41.68 | 31.00 | 48.25 | 21.53 | 45.51 | 14.90 | 32.48 | 10.04 |
| Speedup vs Scalar (B=1) | **1.00x** | **1.34x** | **0.86x** | **1.94x** | **0.92x** | **2.80x** | **1.28x** | **4.15x** |

### Preallocated Buffer Memory Footprint (`BatchBayesOpt`, C05)

| Config `(C, M, q, d)` | GP Core (KiB) | Default `prior_kernel` Total (KiB) | `posterior_schur` Extra Buffers (KiB) | `posterior_schur` Total (KiB) |
|---|---:|---:|---:|---:|
| `(256, 112, 8, 8)` | 152.9 | 174.4 | 244.5 | 418.9 |
| `(256, 512, 32, 10)` | 2309.9 | 2339.6 | 1100.0 | 3439.6 |
| `(4096, 2048, 256, 10)` | 33809.9 | 34240.1 | 74304.0 | 108544.1 |

## 3. All 6 Surrogate Engines Paired A/B with Decomposed Timings (5 Seeds, AB/BA, F05)

`batch_bo` compares default `prior_kernel` (V7.0.0) vs default `prior_kernel` (V8.0a). Timings are explicitly decomposed into `build_ms`, `search_ms`, `extract_ms`, and `total_ms` (never conflating search-only with end-to-end).

| Engine | Benchmark | Evals | V7 Search / Total (ms) | V8.0a Search / Total (ms) | Search Speedup | Total Speedup | V7 Feas Med Score | V8.0a Feas Med Score | V8.0a Inc/Full/Noop Fits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bo` | `hartmann6` | 160 | 61.92 / 61.95 | 22.45 / 22.47 | **2.76x** | **2.76x** | -3.3147 | -3.3161 | 635/95/0 |
| `batch_bo` | `hartmann6` | 160 | 17.56 / 17.58 | 6.81 / 6.83 | **2.58x** | **2.57x** | -3.3129 | -3.3168 | 135/50/0 |
| `sa_lshade` | `ackley10` | 200 | 10.42 / 10.44 | 5.37 / 5.40 | **1.94x** | **1.93x** | 1.9672 | 1.9485 | 162/111/0 |
| `sa_sepcma` | `rosenbrock10` | 200 | 4.35 / 4.37 | 2.52 / 2.55 | **1.72x** | **1.72x** | 15.846 | 11.617 | 19/76/0 |
| `cbo` | `spring` | 120 | 125.06 / 125.12 | 50.11 / 50.19 | **2.50x** | **2.49x** | 0.012746 | 0.01445 | 2050/700/0 |
| `cbo` | `beam` | 140 | 239.78 / 239.85 | 91.85 / 91.94 | **2.61x** | **2.61x** | 1.7442 | 1.7729 | 2880/960/0 |
| `sa_moead` | `zdt1_6d` | 160 | 14.74 / 14.79 | 7.18 / 7.23 | **2.05x** | **2.05x** | 0.46272 (HV) | 0.46398 (HV) | 170/212/0 |

## 4. ARD Amortization Cadence Sensitivity Sweep (A05)

Measures speed/quality trade-offs across `ard_refit_interval = 1` (V7 ARD frequency) vs V8.0a defaults vs aggressive cadences on strongly anisotropic (`aniso10`, `aniso32`), curved-valley (`rosenbrock10`), multimodal (`ackley10`), constrained (`spring`), and frequent-eviction (`evict_hartmann6`, `max_archive = 48`) problems. Note: enabling `ard_refit_interval > 1` changes the statistical model and does not preserve V7 trajectories.

| Engine / Benchmark | Evals | Cadence K | Med Score | Med Search (ms) | Mean Inc/Full Fits | Mean ARD Refits |
|---|---:|---:|---:|---:|---:|---:|
| `bo` / `aniso10` | 160 | 1 | 87.976 | 30.94 | 27.2 / 110.8 | 138.0 |
| `bo` / `aniso10` | 160 | 4 | 101.23 | 27.15 | 103.0 / 35.0 | 35.0 |
| `bo` / `aniso10` | 160 | 8 | 90.81 | 25.85 | 120.0 / 18.0 | 18.0 |
| `bo` / `aniso10` | 160 | 16 | 152.09 | 25.24 | 129.0 / 9.0 | 9.0 |
| `sa_sepcma` / `aniso32` | 200 | 1 | 3895.7 | 3.84 | 0.0 / 14.0 | 14.0 |
| `sa_sepcma` / `aniso32` | 200 | 8 | 3895.7 | 3.82 | 0.0 / 14.0 | 14.0 |
| `sa_sepcma` / `aniso32` | 200 | 24 | 3702.4 | 3.65 | 2.8 / 11.2 | 11.2 |
| `sa_sepcma` / `aniso32` | 200 | 48 | 3295.1 | 3.44 | 4.2 / 9.8 | 9.8 |
| `sa_sepcma` / `rosenbrock10` | 200 | 1 | 11.496 | 2.79 | 0.0 / 19.0 | 19.0 |
| `sa_sepcma` / `rosenbrock10` | 200 | 8 | 11.496 | 2.79 | 0.0 / 19.0 | 19.0 |
| `sa_sepcma` / `rosenbrock10` | 200 | 24 | 13.927 | 2.43 | 4.4 / 14.6 | 14.6 |
| `sa_sepcma` / `rosenbrock10` | 200 | 48 | 12.472 | 2.40 | 4.8 / 14.2 | 14.2 |
| `sa_lshade` / `ackley10` | 200 | 1 | 1.5026 | 7.54 | 0.0 / 54.2 | 54.2 |
| `sa_lshade` / `ackley10` | 200 | 4 | 1.8334 | 6.42 | 9.6 / 43.8 | 43.8 |
| `sa_lshade` / `ackley10` | 200 | 16 | 2.0141 | 5.54 | 32.2 / 22.0 | 22.0 |
| `sa_lshade` / `ackley10` | 200 | 32 | 2.0165 | 4.84 | 37.0 / 17.2 | 17.2 |
| `cbo` / `spring` | 120 | 1 | 0.013134 | 57.14 | 111.2 / 438.8 | 550.0 |
| `cbo` / `spring` | 120 | 2 | 0.01352 | 53.57 | 275.0 / 275.0 | 275.0 |
| `cbo` / `spring` | 120 | 4 | 0.013845 | 50.24 | 410.0 / 140.0 | 140.0 |
| `cbo` / `spring` | 120 | 8 | 0.014456 | 48.43 | 480.0 / 70.0 | 70.0 |
| `bo` / `evict_hartmann6` | 120 | 1 | -3.1886 | 7.18 | 1.8 / 104.2 | 106.0 |
| `bo` / `evict_hartmann6` | 120 | 8 | -3.1765 | 7.14 | 30.0 / 76.0 | 76.0 |
| `bo` / `evict_hartmann6` | 120 | 16 | -3.1922 | 7.09 | 32.0 / 74.0 | 74.0 |

## 5. BatchBayesOpt Acquisition Qualification: 20-Seed Diversity Study (A01) & 2x3 Tie-Break Ablation (D02)

Default `BatchBayesOptConfig::diversity_mode` remains `BatchDiversityMode::prior_kernel` (A01); `posterior_schur` is opt-in (greedy Kriging Believer, NOT joint Monte-Carlo $q$-EI). Normalized paired differences `(schur - prior) / IQR(prior)` are negative when `posterior_schur` improves on `prior_kernel`; 95% CIs come from 2,000 deterministic paired bootstrap resamples.

| Benchmark | q | Prior-K Med (Default) | Schur Med (Opt-In) | None Med | Schur vs Prior-K W/T/L | Norm Diff Mean [95% CI] | Severe Reg (>25% IQR) | Prior-K / Schur `ask()` (ms) |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `hartmann6` | 2 | -3.3162 | -3.3197 | -3.3138 | 12/0/8 | -0.092 [-0.399, +0.157] | 10% | 5.95 / 6.42 |
| `hartmann6` | 4 | -3.2666 | -3.3113 | -3.3067 | 17/0/3 | -0.218 [-0.436, -0.036] | 5% | 3.54 / 4.07 |
| `hartmann6` | 8 | -3.168 | -3.1926 | -3.2261 | 13/0/7 | +0.078 [-0.237, +0.450] | 30% | 2.22 / 2.80 |
| `hartmann6` | 16 | -3.0233 | -3.0984 | -3.0943 | 14/0/6 | -0.324 [-0.669, +0.042] | 25% | 1.46 / 2.01 |
| `oscillator8` | 2 | 0.033055 | 0.014641 | 0.013972 | 14/0/6 | -0.514 [-0.938, -0.069] | 25% | 9.35 / 9.99 |
| `oscillator8` | 4 | 0.1077 | 0.04062 | 0.033673 | 18/0/2 | -0.530 [-0.792, -0.301] | 5% | 5.32 / 6.04 |
| `oscillator8` | 8 | 0.44409 | 0.54369 | 0.33965 | 9/0/11 | -0.139 [-0.872, +0.509] | 45% | 3.38 / 4.13 |
| `oscillator8` | 16 | 2.3446 | 1.6826 | 1.3773 | 12/0/8 | -0.259 [-0.566, +0.067] | 25% | 2.26 / 2.93 |
| `ackley10` | 2 | 2.4774 | 1.6183 | 2.2406 | 15/0/5 | -0.558 [-1.073, +0.010] | 20% | 10.13 / 10.70 |
| `ackley10` | 4 | 2.4732 | 2.0426 | 1.9268 | 11/0/9 | -0.251 [-0.718, +0.210] | 40% | 5.82 / 6.60 |
| `ackley10` | 8 | 3.2151 | 3.0149 | 3.1212 | 13/0/7 | -0.216 [-0.592, +0.141] | 30% | 3.54 / 4.37 |
| `ackley10` | 16 | 4.3329 | 3.8577 | 3.7985 | 14/0/6 | -1.288 [-2.027, -0.541] | 15% | 2.58 / 3.31 |
| `rosenbrock10` | 2 | 11.533 | 10.067 | 10.639 | 11/0/9 | -0.328 [-3.447, +2.513] | 35% | 10.17 / 10.77 |
| `rosenbrock10` | 4 | 19.998 | 14.808 | 22.247 | 12/0/8 | -0.082 [-0.293, +0.159] | 10% | 5.80 / 6.52 |
| `rosenbrock10` | 8 | 41.69 | 72.465 | 56.956 | 6/0/14 | +0.294 [-0.060, +0.645] | 45% | 3.59 / 4.38 |
| `rosenbrock10` | 16 | 130.83 | 110.65 | 132.05 | 10/0/10 | -0.048 [-0.333, +0.245] | 30% | 2.60 / 3.31 |

### 2x3 Zero-EI LCB Tie-Break Causal Ablation (D02, 10 Seeds)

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

## 7. Timed Deadline Reactivity (A03) & Equal-Wall-Clock Comparison (F06)

Verifies that adaptive timed tile widths and interruptible `predict_block_status()` preserve V6.2/V7 cooperative deadline reactivity across large `M`, `K`, `M_obj`, and `q`, with zero clock reads under `Budget(work)`.

| Workload | Param | Budget (ms) | V7 Med / Max Overshoot (ms) | V8.0a Med / Max Overshoot (ms) | V7 / V8 Started After DL |
|---|---:|---:|---:|---:|---:|
| `bo_m` | 64 | 1.0 | 0.01 / 0.01 | 0.00 / 0.00 | 0 / 0 |
| `bo_m` | 64 | 5.0 | 0.00 / 0.02 | 0.00 / 0.00 | 0 / 0 |
| `bo_m` | 256 | 1.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `bo_m` | 256 | 5.0 | 0.01 / 0.01 | 0.00 / 0.01 | 0 / 0 |
| `bo_m` | 512 | 1.0 | 0.01 / 0.01 | 0.01 / 0.02 | 0 / 0 |
| `bo_m` | 512 | 5.0 | 0.08 / 0.10 | 0.06 / 0.07 | 0 / 0 |
| `bo_m` | 1024 | 1.0 | 0.03 / 0.04 | 0.03 / 0.04 | 0 / 0 |
| `bo_m` | 1024 | 5.0 | 0.12 / 0.12 | 0.10 / 0.11 | 0 / 0 |
| `cbo_k` | 1 | 1.0 | 0.01 / 0.02 | 0.00 / 0.00 | 0 / 0 |
| `cbo_k` | 1 | 5.0 | 0.00 / 0.01 | 0.00 / 0.01 | 0 / 0 |
| `cbo_k` | 8 | 1.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `cbo_k` | 8 | 5.0 | 0.00 / 0.01 | 0.00 / 0.01 | 0 / 0 |
| `cbo_k` | 32 | 1.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `cbo_k` | 32 | 5.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `samo_m` | 2 | 1.0 | 0.00 / 0.01 | 0.00 / 0.00 | 0 / 0 |
| `samo_m` | 2 | 5.0 | 0.01 / 0.02 | 0.00 / 0.00 | 0 / 0 |
| `samo_m` | 4 | 1.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `samo_m` | 4 | 5.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `samo_m` | 8 | 1.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `samo_m` | 8 | 5.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `samo_m` | 12 | 1.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `samo_m` | 12 | 5.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `batch_q` | 4 | 1.0 | 0.00 / 0.01 | 0.00 / 0.00 | 0 / 0 |
| `batch_q` | 4 | 5.0 | 0.00 / 0.01 | 0.00 / 0.01 | 0 / 0 |
| `batch_q` | 32 | 1.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `batch_q` | 32 | 5.0 | 0.00 / 0.00 | 0.00 / 0.01 | 0 / 0 |
| `batch_q` | 128 | 1.0 | 0.01 / 0.01 | 0.00 / 0.00 | 0 / 0 |
| `batch_q` | 128 | 5.0 | 0.00 / 0.00 | 0.00 / 0.00 | 0 / 0 |
| `batch_schur_q` | 4 | 1.0 | n/a | 0.00 / 0.00 | n/a / 0 |
| `batch_schur_q` | 4 | 5.0 | n/a | 0.00 / 0.00 | n/a / 0 |
| `batch_schur_q` | 32 | 1.0 | n/a | 0.00 / 0.00 | n/a / 0 |
| `batch_schur_q` | 32 | 5.0 | n/a | 0.00 / 0.00 | n/a / 0 |
| `batch_schur_q` | 128 | 1.0 | n/a | 0.00 / 0.00 | n/a / 0 |
| `batch_schur_q` | 128 | 5.0 | n/a | 0.00 / 0.00 | n/a / 0 |

### Equal-Wall-Clock V7.0.0 vs V8.0a (Strictly Deadline-Admissible Incumbents/Fronts, 5 Seeds, AB/BA, F06)

| Engine / Bench | Budget | Delay | V7 Admissible Med Score (Comp Before DL) | V8.0a Admissible Med Score (Comp Before DL) | V7 / V8 Max Overshoot (ms) | V7 / V8 Post-Return Final Score |
|---|---:|---:|---|---|---:|---|
| `bo` / `hartmann6` | 5 ms | 0 us | -3.2784 (62 ev) | **-3.3095** (78 ev) | 0.01 / 0.00 | -3.2784 / -3.3095 |
| `bo` / `hartmann6` | 5 ms | 100 us | -2.7797 (35 ev) | **-2.8505** (38 ev) | 0.05 / 0.10 | -2.7797 / -2.8505 |
| `bo` / `hartmann6` | 15 ms | 0 us | -3.3089 (97 ev) | **-3.3175** (129 ev) | 0.01 / 0.00 | -3.3089 / -3.3175 |
| `bo` / `hartmann6` | 15 ms | 100 us | -3.2988 (74 ev) | **-3.3117** (86 ev) | 0.01 / 0.06 | -3.2988 / -3.3117 |
| `bo` / `hartmann6` | 50 ms | 0 us | -3.3135 (148 ev) | **-3.3177** (203 ev) | 0.01 / 0.04 | -3.3135 / -3.3177 |
| `bo` / `hartmann6` | 50 ms | 100 us | -3.3135 (133 ev) | **-3.3175** (173 ev) | 0.04 / 0.04 | -3.3135 / -3.3175 |
| `cbo` / `spring` | 5 ms | 0 us | 0.031571 (32 ev) | **0.022652** (42 ev) | 0.02 / 0.00 | 0.031571 / 0.022652 |
| `cbo` / `spring` | 5 ms | 100 us | 0.054002 (24 ev) | **0.047145** (27 ev) | 0.01 / 0.01 | 0.054002 / 0.047145 |
| `cbo` / `spring` | 15 ms | 0 us | 0.016183 (53 ev) | **0.014512** (69 ev) | 0.04 / 0.00 | 0.016183 / 0.014512 |
| `cbo` / `spring` | 15 ms | 100 us | 0.017444 (45 ev) | **0.016149** (52 ev) | 0.06 / 0.03 | 0.017444 / 0.016149 |
| `cbo` / `spring` | 50 ms | 0 us | **0.013507** (86 ev) | 0.013514 (115 ev) | 0.08 / 0.00 | 0.013507 / 0.013514 |
| `cbo` / `spring` | 50 ms | 100 us | 0.013741 (81 ev) | **0.013514** (99 ev) | 0.07 / 0.00 | 0.013741 / 0.013514 |
| `sa_moead` / `zdt1_6d` | 5 ms | 0 us | 0.31236 (112 ev) | **0.50638** (137 ev) | 0.01 / 0.01 | 0.31236 / 0.50638 |
| `sa_moead` / `zdt1_6d` | 5 ms | 100 us | 0 (45 ev) | 0 (46 ev) | 0.05 / 0.08 | 0 / 0.14555 |
| `sa_moead` / `zdt1_6d` | 15 ms | 0 us | 0.31986 (160 ev) | **0.53494** (194 ev) | 0.01 / 0.04 | 0.31986 / 0.53494 |
| `sa_moead` / `zdt1_6d` | 15 ms | 100 us | 0.31228 (107 ev) | **0.49424** (117 ev) | 0.06 / 0.02 | 0.31228 / 0.49424 |
| `sa_moead` / `zdt1_6d` | 50 ms | 0 us | 0.57426 (273 ev) | **0.86437** (367 ev) | 0.04 / 0.01 | 0.57426 / 0.86437 |
| `sa_moead` / `zdt1_6d` | 50 ms | 100 us | 0.56205 (206 ev) | **0.75233** (246 ev) | 0.05 / 0.01 | 0.56205 / 0.75233 |

## 8. Contracts, Numerical Accuracy & Scope Boundaries

- **Numerical accuracy (B02)**: `RankGpModel` shares a single `factor_cholesky_row()` helper between incremental and full paths; factorization residual $\|L L^\top - (K + \sigma_n^2 I)\|_\infty < 10^{-12}$ and linear-system residual $\|(K + \sigma_n^2 I)\alpha - y_{\text{warped}}\|_\infty < 10^{-11}$ are verified against an independent dense Cholesky oracle, with `<= 4 ULP` enforced across all compilers in `audit_v8_0a_r1()` (0-ULP observed locally on identical-path AppleClang 21 and GCC 16 builds).
- **Escalated-nugget & cancellation contract (B03/B04/B05)**: incremental appends continue at `active_nugget()` (Cauchy interlacing) and fall back cleanly to full Cholesky restarting from `max(1e-9, cfg.nugget)` on instability; cancelling prior to full-Cholesky invalidation preserves every committed snapshot field and prediction bit-exactly; `fit_with_cancel()` returning `FitStatus::success` satisfies exact conservation `full_fits() + incremental_fits() + noop_fits() == gp_fits`.
- **API & migration contracts (C01/C02/D03/E03)**: `predict_block*` requires disjoint buffers, leaves stride padding `[fitted_size()..v_stride-1]` untouched, and performs zero clock reads under `Budget(work)`. `posterior_cov_from_v()` requires whitened vectors from the active committed snapshot. `BatchBayesOpt::run()` dispatches through `invoke_eval_const()` whenever `evaluate() const` is available (matching `run_parallel()`). `ConstrainedBayesOpt` falls back deterministically to `argmax sum_plateau_sd` (or mean finite log-PoF) if all candidates saturate to `-inf`.

