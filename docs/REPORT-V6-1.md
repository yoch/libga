# libga V6.1: Targeted Performance Optimizations & Extended Scientific Qualification

Measured on `macOS-27.2.1-arm64-arm-64bit-Mach-O` (`Apple clang version 21.0.0 (clang-2100.5.3.3)`, `-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Werror`).
Baseline snapshot: `64f0851e424b` · Optimized sources digest: `e7b336b7e5dc`.
All A/B combinatorial experiments run in **alternating AB/BA paired order**, record per-seed raw observations, and verify **zero heap allocations inside the hot loop**.

### Equivalence & Compatibility Taxonomy

| Component | Classification | Contract Note |
|---|---|---|
| VRPTW Split Cache & Selective Pair Monoid Rebuild | **Trajectory-identical (exact)** | Bound deterministically via unique monotonic `instance_id_` and exact full giant-tour equality; verified identical stdout, counters, and costs on fixed work |
| PFSP Cached-Prefix/Suffix DP & Early Abort | **Kernel bit-exact · Default changed** | Bit-identical to baseline `--no-swap` on fixed work; default `swap_polish` changed from `true` to `false` (end-to-end default trajectory differs because redundant swap probes are skipped) |
| GCP Incremental Conflict List & Lazy Tabu Read | **Stochastic order changed** | Swap-with-last removal changes vertex scan order and reservoir tie-breaking vs full scan; pure kernel speedup isolated separately via fixed-state microbenchmark |
| Rank-GP Pre-Scaled Immutable Snapshot & Amortized Refit | **Numerically equivalent · `ready()` semantics refined** | Pre-scaled `u * inv_ell` and `inv_L_diag` match unscaled division oracle tightly (not globally bit-identical); `ready()` now reports a valid (possibly stale) snapshot while `fresh()` checks zero pending samples since `fit()` |

## 1. VRPTW: Deterministic Content-Verified 4-Way Split Cache & Selective Pair Monoid Rebuild

A 4-way set-associative Split cache inside `Vrptw::Workspace` — bound deterministically via a unique monotonic `instance_id_` (never a probabilistic hash, safe across destruction/reconstruction at recycled memory addresses) and keyed by exact full giant-tour equality with a dedicated `split_chain` buffer (immune to `ws.temp`/`ws.order` aliasing) — eliminates redundant $O(n^2)$ Split DP runs across `evaluate()`, `hash()`, `distance()`, `recombine()`, and `improve()`. Inter-route `Relocate` and `2-opt*` selectively copy unchanged routes’ precomputed prefix/suffix monoid slices.

| Case | Budget (AB/BA) | Fixed-Work Match | Splits/Child (Base → Opt) | Cache Hit Rate | Paired Throughput Ratio (Mean / Median) | Mean Dist (Base → Opt) | Feasible |
|---|---:|:---:|---:|---:|---:|---:|---:|
| `solomon50-full` | 0.30 s × 5 | Exact floats + stdout | 47.0 → **2.14** | **95.4%** | **1.87×** / 1.88× | 857.63 → **857.63** | 5/5 |
| `solomon100-full` | 0.60 s × 5 | Exact floats + stdout | 57.8 → **2.59** | **95.5%** | **2.12×** / 2.11× | 1523.61 → **1518.88** | 5/5 |
| `solomon100-no-ls` | 0.60 s × 5 | Exact floats + stdout | 59.4 → **1.40** | **97.3%** | **14.27×** / 13.88× | 2033.47 → **1749.06** | 5/5 |

## 2. GCP: Incremental Conflicting-Vertices List & Lazy Tabu Read

`Gcp::Workspace` maintains a dense list `conf_verts[0..conf_cnt-1]` with inverse index `conf_pos[v]` updated in $O(1)$ per neighbor whose conflict count crosses `0 <-> >0`, reducing each TabuCol move scan from $O(V \cdot K)$ to $O(|C| \cdot K)$ while skipping `tabu[v * K + c]` reads whenever `delta > max(best_delta, fb_delta)`. Because swap-with-last removal alters vertex traversal order (and therefore reservoir tie-breaking), Table 2b isolates pure kernel scan speedup on identical fixed states.

### 2a. End-to-End Alternating AB/BA Throughput

| Instance | Budget (AB/BA) | Base Conflicts | Opt Conflicts | Base Moves/s | Opt Moves/s | Paired Speedup (Mean / Median) |
|---|---:|---:|---:|---:|---:|---:|
| `gcp-120-k10` | 0.30 s × 5 | 0.00 | **0.00** | 1.10M | **1.08M** | **0.99×** / 0.99× |
| `gcp-dsjc140-k18` | 0.60 s × 5 | 1.20 | **1.00** | 1.88M | **2.01M** | **1.07×** / 1.07× |
| `dsjc250-k28` | 0.60 s × 3 | 2.00 | **2.33** | 1.01M | **1.14M** | **1.13×** / 1.16× |
| `dsjc500-k48` | 0.80 s × 3 | 20.00 | **15.00** | 0.22M | **0.31M** | **1.41×** / 1.42× |
| `sparse1000-k10` | 0.60 s × 3 | 0.00 | **0.00** | 0.90M | **1.16M** | **1.28×** / 1.28× |

### 2b. Fixed-State Pure Kernel Scan Microbenchmark (Identical State, Zero Order Difference)

| Fixed-State Case | $V$ | $K$ | Conflicting Vertices $|C|$ | Full Scan (ns) | Incremental + Lazy Tabu (ns) | Pure Kernel Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `V500-K48-conf50pct` | 500 | 48 | 250 | 15662.9 | **8096.5** | **1.93×** |
| `V500-K48-conf10pct` | 500 | 48 | 50 | 2402.0 | **1280.9** | **1.88×** |
| `V500-K48-conf2pct` | 500 | 48 | 10 | 579.0 | **223.0** | **2.60×** |
| `V1000-K10-conf10pct` | 1000 | 10 | 100 | 1145.0 | **583.5** | **1.96×** |
| `V1000-K10-conf1pct` | 1000 | 10 | 10 | 389.7 | **42.7** | **9.13×** |

## 3. PFSP: Cached-Prefix/Suffix Taillard DP, Exact Early-Abort & Pass-Cap Ablation

Caching the current sequence’s forward heads `full_heads[0..n-1]` and backward tails `full_tails[0..n]` cuts head+tail DP rows strictly in half (`n - 1` vs `2(n - 1)`) with zero sequence copies on non-improving probes, while the exact monotonic lower bound `fj + qt[j] >= cand_best` prunes non-improving insertion positions early. Changing default `swap_polish` from `true` to `false` removes redundant adjacent-swap probes after exhaustive 1-job insertion (which changes default work consumption vs the historical default; both `vs base default` and `vs base --no-swap` paired ratios are reported below). Taillard `ta051` (50×20, seed `1539989115`) and `ta081` (100×20, seed `450926852`) are generated via Taillard’s 1993 Schrage/Park-Miller LCG in machine-major order (verified machine-0 prefixes `[52, 95, 42, ...]` and `[12, 72, 29, ...]`).

### 3a. End-to-End Alternating AB/BA & Pass-Cap Ablation

| Instance | Budget | Kernel Bit-Exact (`--no-swap`) | Fixed-Work Kernel Speedup | Paired Children/s vs `--no-swap` | Paired Children/s vs Old Default | Base Default | No-LS | Opt Full | Opt 1-Pass | Opt 2-Pass |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pfsp-50x10` | 0.25 s × 5 | YES | **1.19×** | **1.63×** | **1.84×** | 2892.0 | 2902.8 | **2888.2** (min 2875) | 2895.6 | **2894.4** (min 2893) |
| `pfsp-100x10` | 0.40 s × 5 | YES | **1.91×** | **1.88×** | **2.16×** | 5782.6 | 5780.4 | **5781.2** (min 5779) | 5779.0 | **5779.8** (min 5779) |
| `ta051-50x20` | 0.50 s × 5 | YES | **1.74×** | **1.73×** | **1.96×** | 3893.0 | 3896.4 | **3893.0** (min 3893) | 3893.0 | **3893.2** (min 3893) |
| `ta081-100x20` | 0.80 s × 5 | YES | **1.94×** | **2.06×** | **2.34×** | 6321.4 | 6314.2 | **6311.0** (min 6293) | 6283.6 | **6276.8** (min 6264) |

### 3b. PFSP Kernel Probe & Early-Pruning Decomposition (5 Seeds, 50k Work)

| Instance | Probes | Positions Examined | Early-Pruned Positions | Early-Prune Rate | Moves Accepted | DP Rows Saved vs Full Rebuild |
|---|---:|---:|---:|---:|---:|---:|
| `pfsp-100x10` | 1,100 | 108,900 | 108,804 | **99.91%** | 15 | **48.6%** |
| `ta081-100x20` | 2,100 | 207,900 | 207,260 | **99.69%** | 114 | **46.7%** |

## 4. Rank-GP Surrogates: Pre-Scaled Immutable Snapshot, Amortized Refit & Rentability Qualification

`RankGpModel` stores an immutable pre-scaled fitted snapshot (`u_fit_scaled_`, `inv_ell_`, `inv_L_diag_`, `m_fit_`), removing divisions from the $O(M^2 d)$ kernel assembly and $O(Q(M d + M^2))$ full posterior prediction loops while keeping `fit()` at $O(M^2 d + M^3)$ (kernel assembly + dense Cholesky factorization). Migration note: `ready()` now indicates that a valid (possibly slightly stale) fitted snapshot exists, while `fresh()` checks strictly zero pending samples since `fit()`. Setting `SurrogateLShadeConfig::refit_interval = 4` with `refit_on_improvement = true` reduces measured `sa-lshade` surrogate overhead by **2.50×–2.59×** across the four benchmarks.

### 4a. Refit Policy Ablation Separating Interval $K$ and Improvement Trigger (150 Real Evals × 5 Seeds)

| Benchmark | Engine | Policy | Mean Score | Mean GP Fits (Attempts / Failures) | Mean Snapshot Age | Mean Overhead (ms) |
|---|---|---|---:|---:|---:|---:|
| `hartmann6` | `sa-lshade` | `K=1` | -3.246 | 138.0 (138.0 / 0.0) | 0.00 | 5.18 |
| `hartmann6` | `sa-lshade` | `K=2` | -3.261 | 69.0 (69.0 / 0.0) | 0.49 | 2.91 |
| `hartmann6` | `sa-lshade` | `K=2+imp` | -3.282 | 76.4 (76.4 / 0.0) | 0.45 | 3.20 |
| `hartmann6` | `sa-lshade` | `K=4` | -3.265 | 35.0 (35.0 / 0.0) | 1.49 | 1.75 |
| `hartmann6` | `sa-lshade` | `K=4+imp` | -3.263 | 44.4 (44.4 / 0.0) | 1.28 | 2.07 |
| `hartmann6` | `sa-lshade` | `K=8` | -3.224 | 18.0 (18.0 / 0.0) | 3.39 | 1.18 |
| `hartmann6` | `sa-lshade` | `K=8+imp` | -3.261 | 29.6 (29.6 / 0.0) | 2.65 | 1.65 |
| `hartmann6` | `sa-lshade` | `per-gen` | -3.272 | 19.0 (19.0 / 0.0) | 3.56 | 1.34 |
| `hartmann6` | `sa-lshade` | `per-gen+imp` | -3.242 | 37.4 (37.4 / 0.0) | 2.49 | 2.02 |
| `hartmann6` | `bo` | `K=1` | -3.289 | 136.0 (136.0 / 0.0) | 0.00 | 42.52 |
| `hartmann6` | `bo` | `K=4` | -3.292 | 34.0 (34.0 / 0.0) | 1.50 | 37.31 |
| `hartmann6` | `bo` | `K=4+imp` | -3.292 | 42.4 (42.4 / 0.0) | 1.32 | 37.61 |
| `oscillator8` | `sa-lshade` | `K=1` | 7.019e-05 | 134.0 (134.0 / 0.0) | 0.00 | 5.22 |
| `oscillator8` | `sa-lshade` | `K=2` | 0.0001583 | 67.0 (67.0 / 0.0) | 0.49 | 2.91 |
| `oscillator8` | `sa-lshade` | `K=2+imp` | 0.0001235 | 70.4 (70.4 / 0.0) | 0.47 | 3.01 |
| `oscillator8` | `sa-lshade` | `K=4` | 0.0003944 | 34.0 (34.0 / 0.0) | 1.46 | 1.75 |
| `oscillator8` | `sa-lshade` | `K=4+imp` | 0.0001651 | 41.0 (41.0 / 0.0) | 1.33 | 2.05 |
| `oscillator8` | `sa-lshade` | `K=8` | 0.0002399 | 17.0 (17.0 / 0.0) | 3.44 | 1.14 |
| `oscillator8` | `sa-lshade` | `K=8+imp` | 0.0001126 | 23.4 (23.4 / 0.0) | 2.94 | 1.40 |
| `oscillator8` | `sa-lshade` | `per-gen` | 0.0004114 | 16.0 (16.0 / 0.0) | 4.51 | 1.21 |
| `oscillator8` | `sa-lshade` | `per-gen+imp` | 0.0001258 | 29.4 (29.4 / 0.0) | 3.06 | 1.73 |
| `oscillator8` | `bo` | `K=1` | 0.0002506 | 132.0 (132.0 / 0.0) | 0.00 | 42.43 |
| `oscillator8` | `bo` | `K=4` | 0.0001516 | 33.0 (33.0 / 0.0) | 1.50 | 37.41 |
| `oscillator8` | `bo` | `K=4+imp` | 0.0002361 | 39.8 (39.8 / 0.0) | 1.35 | 37.73 |
| `ackley10` | `sa-lshade` | `K=1` | 2.538 | 130.0 (130.0 / 0.0) | 0.00 | 5.35 |
| `ackley10` | `sa-lshade` | `K=2` | 2.679 | 65.0 (65.0 / 0.0) | 0.50 | 2.98 |
| `ackley10` | `sa-lshade` | `K=2+imp` | 2.585 | 70.2 (70.2 / 0.0) | 0.46 | 3.17 |
| `ackley10` | `sa-lshade` | `K=4` | 2.612 | 33.0 (33.0 / 0.0) | 1.45 | 1.82 |
| `ackley10` | `sa-lshade` | `K=4+imp` | 1.886 | 41.0 (41.0 / 0.0) | 1.28 | 2.14 |
| `ackley10` | `sa-lshade` | `K=8` | 2.527 | 17.0 (17.0 / 0.0) | 3.41 | 1.24 |
| `ackley10` | `sa-lshade` | `K=8+imp` | 2.894 | 23.0 (23.0 / 0.0) | 2.89 | 1.45 |
| `ackley10` | `sa-lshade` | `per-gen` | 3.015 | 13.0 (13.0 / 0.0) | 5.43 | 1.17 |
| `ackley10` | `sa-lshade` | `per-gen+imp` | 2.38 | 25.8 (25.8 / 0.0) | 3.50 | 1.63 |
| `ackley10` | `bo` | `K=1` | 2.516 | 128.0 (128.0 / 0.0) | 0.00 | 43.68 |
| `ackley10` | `bo` | `K=4` | 2.377 | 32.0 (32.0 / 0.0) | 1.50 | 38.45 |
| `ackley10` | `bo` | `K=4+imp` | 2.402 | 38.8 (38.8 / 0.0) | 1.35 | 38.74 |
| `rosenbrock10` | `sa-lshade` | `K=1` | 61.12 | 130.0 (130.0 / 0.0) | 0.00 | 5.41 |
| `rosenbrock10` | `sa-lshade` | `K=2` | 72.52 | 65.0 (65.0 / 0.0) | 0.50 | 3.00 |
| `rosenbrock10` | `sa-lshade` | `K=2+imp` | 80.83 | 70.4 (70.4 / 0.0) | 0.45 | 3.17 |
| `rosenbrock10` | `sa-lshade` | `K=4` | 69.63 | 33.0 (33.0 / 0.0) | 1.48 | 1.84 |
| `rosenbrock10` | `sa-lshade` | `K=4+imp` | 83.17 | 39.2 (39.2 / 0.0) | 1.34 | 2.09 |
| `rosenbrock10` | `sa-lshade` | `K=8` | 72.31 | 17.0 (17.0 / 0.0) | 3.46 | 1.23 |
| `rosenbrock10` | `sa-lshade` | `K=8+imp` | 61.52 | 24.8 (24.8 / 0.0) | 2.81 | 1.55 |
| `rosenbrock10` | `sa-lshade` | `per-gen` | 84.29 | 13.0 (13.0 / 0.0) | 5.50 | 1.13 |
| `rosenbrock10` | `sa-lshade` | `per-gen+imp` | 62.06 | 29.4 (29.4 / 0.0) | 3.07 | 1.81 |
| `rosenbrock10` | `bo` | `K=1` | 48.09 | 128.0 (128.0 / 0.0) | 0.00 | 43.72 |
| `rosenbrock10` | `bo` | `K=4` | 51.77 | 32.0 (32.0 / 0.0) | 1.50 | 38.41 |
| `rosenbrock10` | `bo` | `K=4+imp` | 28.82 | 40.4 (40.4 / 0.0) | 1.31 | 38.73 |

### 4b. Trace-Based Estimated Break-Even Curves (`T = 150 × c`, Horizon Capped at 150 Evals)

Reconstructed from recorded 150-evaluation overhead traces (`overhead[k] + (k+1)·c <= T`, checking admissibility of evaluation 0 explicitly). Entries marked `*` lie below the benchmark’s measured native evaluation time (e.g., `oscillator8` RK4 integration naturally takes 24.2 µs/eval) and are purely hypothetical reference curves; direct wall-clock validation follows in Section 4c.

| Benchmark (Native µs/eval) | Hypothetical Cost $c$ | Budget $T$ | `lshade` | `sepcma` | `bo` | `sa-lshade` | `sa-sepcma` | Estimated Winner |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `hartmann6` (0.0 µs) | `10us` | 1.50 ms | -2.811 | -3.187 | -2.874 | -3.239 | -3.179 | **`sa-lshade`** |
| `hartmann6` (0.0 µs) | `100us` | 15.00 ms | -2.811 | -3.187 | -3.282 | -3.255 | -3.266 | **`bo`** |
| `hartmann6` (0.0 µs) | `1ms` | 150.00 ms | -2.811 | -3.187 | -3.287 | -3.263 | -3.268 | **`bo`** |
| `hartmann6` (0.0 µs) | `10ms` | 1500.00 ms | -2.811 | -3.187 | -3.289 | -3.263 | -3.268 | **`bo`** |
| `hartmann6` (0.0 µs) | `100ms` | 15000.00 ms | -2.811 | -3.187 | -3.289 | -3.263 | -3.268 | **`bo`** |
| `oscillator8` (24.2 µs) | `10us`* | 1.50 ms | 0.0008849 | 0.002795 | 0.008978 | 0.001961 | 0.002929 | **`lshade`** |
| `oscillator8` (24.2 µs) | `100us` | 15.00 ms | 0.0008849 | 0.002749 | 0.0007095 | 0.0002112 | 0.001107 | **`sa-lshade`** |
| `oscillator8` (24.2 µs) | `1ms` | 150.00 ms | 0.0008849 | 0.002749 | 0.0002506 | 0.0001702 | 0.0008594 | **`sa-lshade`** |
| `oscillator8` (24.2 µs) | `10ms` | 1500.00 ms | 0.0008849 | 0.002749 | 0.0002506 | 0.0001702 | 0.0008594 | **`sa-lshade`** |
| `oscillator8` (24.2 µs) | `100ms` | 15000.00 ms | 0.0008849 | 0.002749 | 0.0002506 | 0.0001702 | 0.0008594 | **`sa-lshade`** |
| `ackley10` (0.1 µs) | `10us` | 1.50 ms | 4.328 | 3.423 | 6.297 | 4.108 | 3.455 | **`sepcma`** |
| `ackley10` (0.1 µs) | `100us` | 15.00 ms | 4.328 | 3.423 | 3.425 | 2.492 | 2.531 | **`sa-lshade`** |
| `ackley10` (0.1 µs) | `1ms` | 150.00 ms | 4.328 | 3.423 | 2.528 | 1.938 | 2.296 | **`sa-lshade`** |
| `ackley10` (0.1 µs) | `10ms` | 1500.00 ms | 4.328 | 3.423 | 2.516 | 1.922 | 2.286 | **`sa-lshade`** |
| `ackley10` (0.1 µs) | `100ms` | 15000.00 ms | 4.328 | 3.423 | 2.516 | 1.922 | 2.286 | **`sa-lshade`** |
| `rosenbrock10` (0.0 µs) | `10us` | 1.50 ms | 318 | 237.8 | 1417 | 298.8 | 216.1 | **`sa-sepcma`** |
| `rosenbrock10` (0.0 µs) | `100us` | 15.00 ms | 318 | 217.2 | 105.4 | 116.3 | 62.41 | **`sa-sepcma`** |
| `rosenbrock10` (0.0 µs) | `1ms` | 150.00 ms | 318 | 217.2 | 53.75 | 83.57 | 42.08 | **`sa-sepcma`** |
| `rosenbrock10` (0.0 µs) | `10ms` | 1500.00 ms | 318 | 217.2 | 48.09 | 83.57 | 42.08 | **`sa-sepcma`** |
| `rosenbrock10` (0.0 µs) | `100ms` | 15000.00 ms | 318 | 217.2 | 48.09 | 83.57 | 42.08 | **`sa-sepcma`** |

### 4c. Direct Wall-Clock Timed Validation (Calibrated Busy-Wait Objective, Real `ga::Budget`, 3 Seeds)

Each engine runs against a genuine wall-clock deadline `T = 150 × c` with a calibrated busy-wait objective wrapper enforcing at least `c` real wall-clock time per evaluation (pre-allocated engine construction excluded from `T`). Quality reflects strictly the last incumbent completed **before** `T`; overshoot and completed evaluations are reported explicitly.

| Benchmark | Real Cost $c$ | Wall Budget $T$ | `lshade` (evals) | `sepcma` (evals) | `bo` (evals) | `sa-lshade` (evals) | `sa-sepcma` (evals) | Max Mean Overshoot (ms) | Direct Winner |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `hartmann6` | `10us` | 1.5 ms | -2.739 (147) | -3.176 (146) | -3.072 (33) | -3.247 (92) | -3.165 (100) | 0.11 | **`sa-lshade`** |
| `hartmann6` | `100us` | 15.0 ms | -2.739 (149) | -3.176 (149) | -3.268 (75) | -3.259 (134) | -3.24 (140) | 0.39 | **`bo`** |
| `hartmann6` | `1ms` | 150.0 ms | -2.739 (149) | -3.176 (149) | -3.271 (123) | -3.27 (148) | -3.242 (148) | 4.12 | **`bo`** |
| `hartmann6` | `5ms` | 750.0 ms | -2.739 (149) | -3.176 (149) | -3.271 (142) | -3.27 (149) | -3.242 (149) | 16.12 | **`bo`** |
| `oscillator8` | `100us` | 15.0 ms | 0.001184 (149) | 0.004028 (149) | 0.0004881 (75) | 0.0001255 (134) | 0.001513 (140) | 1.00 | **`sa-lshade`** |
| `oscillator8` | `1ms` | 150.0 ms | 0.001184 (149) | 0.004028 (149) | 0.0001273 (123) | 0.0001123 (148) | 0.001226 (148) | 3.02 | **`sa-lshade`** |
| `oscillator8` | `5ms` | 750.0 ms | 0.001184 (149) | 0.004028 (149) | 0.0001273 (142) | 0.0001123 (149) | 0.001226 (149) | 15.05 | **`sa-lshade`** |
| `ackley10` | `10us` | 1.5 ms | 4.052 (147) | 3.454 (145) | 5.473 (36) | 4.164 (92) | 3.353 (100) | 0.17 | **`sa-sepcma`** |
| `ackley10` | `100us` | 15.0 ms | 4.052 (149) | 3.454 (149) | 3.033 (75) | 2.406 (133) | 2.448 (140) | 1.06 | **`sa-lshade`** |
| `ackley10` | `1ms` | 150.0 ms | 4.052 (149) | 3.454 (149) | 2.454 (122) | 1.623 (147) | 2.181 (148) | 2.12 | **`sa-lshade`** |
| `ackley10` | `5ms` | 750.0 ms | 4.052 (149) | 3.454 (149) | 2.435 (142) | 1.623 (149) | 2.165 (149) | 10.03 | **`sa-lshade`** |
| `rosenbrock10` | `10us` | 1.5 ms | 277.8 (148) | 217 (145) | 1201 (36) | 298.8 (91) | 172.7 (100) | 0.15 | **`sa-sepcma`** |
| `rosenbrock10` | `100us` | 15.0 ms | 277.8 (149) | 182.7 (149) | 96.84 (75) | 122.7 (134) | 61.81 (140) | 1.07 | **`sa-sepcma`** |
| `rosenbrock10` | `1ms` | 150.0 ms | 277.8 (149) | 182.7 (149) | 48.93 (122) | 98.83 (147) | 38.49 (148) | 2.02 | **`sa-sepcma`** |
| `rosenbrock10` | `5ms` | 750.0 ms | 277.8 (149) | 182.7 (149) | 47.5 (142) | 98.83 (149) | 38.49 (149) | 10.03 | **`sa-sepcma`** |

## 5. Sparse TSP Scaling & Adversarial Distributions (2,000 to 15,000 Cities)

Each row runs in an isolated process (`0.5 s` search budget, `k = 24` neighbors, 0 hot-loop allocations) for exact per-process peak RSS (reported in binary **MiB**). End-to-end time separates `build_ms` (spatial grid / candidate graph), `engine_init_ms`, and `search_ms`. Note: on `coincident` points at $N=15,000$, all tour lengths are identically `0.0` while the uniform spatial grid hits its worst-case single-cell scan (adaptive grid / coincident fast-path is intentionally scoped to a future PR).

| Distribution | Cities ($N$) | Mode | Build (ms) | Engine Init (ms) | 1st Tour (ms) | Search (ms) | Total E2E (ms) | Best Length | Overshoot (ms) | Peak RSS (MiB) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform` | 2,000 | Dense | 12.1 | 0.1 | 0.2 | 500.0 | 512.2 | 326926.4 | 0.00 | 36.3 |
| `uniform` | 2,001 | Sparse | 1.7 | 0.1 | 0.2 | 500.0 | 501.8 | 331137.5 | 0.00 | 9.0 |
| `uniform` | 4,000 | Sparse | 3.1 | 0.1 | 0.6 | 500.0 | 503.2 | 468641.2 | 0.01 | 9.6 |
| `uniform` | 8,000 | Sparse | 6.3 | 0.2 | 1.8 | 500.0 | 506.6 | 659940.2 | 0.02 | 17.2 |
| `uniform` | 15,000 | Sparse | 12.5 | 0.4 | 5.7 | 500.0 | 513.0 | 902485.6 | 0.03 | 31.5 |
| `clustered` | 4,000 | Sparse | 7.3 | 0.1 | 0.6 | 500.0 | 507.4 | 76248.3 | 0.01 | 9.6 |
| `collinear` | 4,000 | Sparse | 5.5 | 0.1 | 0.1 | 500.0 | 505.6 | 19993.6 | 0.01 | 9.6 |
| `anisotropic` | 4,000 | Sparse | 30.7 | 0.1 | 0.3 | 500.0 | 530.8 | 2192905.6 | 0.01 | 9.6 |
| `coincident` | 4,000 | Sparse | 13.4 | 0.1 | 10.1 | 500.0 | 513.6 | 0.0 | 0.00 | 9.6 |
| `single_outlier` | 4,000 | Sparse | 26.5 | 0.1 | 0.6 | 500.0 | 526.7 | 28288687.8 | 0.01 | 9.6 |
| `clustered` | 15,000 | Sparse | 39.1 | 0.4 | 7.3 | 500.0 | 539.5 | 131749.6 | 0.03 | 31.5 |
| `collinear` | 15,000 | Sparse | 28.4 | 0.4 | 0.5 | 500.0 | 528.9 | 19995.7 | 0.04 | 31.5 |
| `anisotropic` | 15,000 | Sparse | 335.4 | 0.5 | 7.8 | 500.0 | 835.9 | 3153720.4 | 0.04 | 31.5 |
| `coincident` | 15,000 | Sparse | 189.1 | 0.5 | 125.8 | 564.5 | 754.1 | 0.0 | 64.47 | 31.5 |
| `single_outlier` | 15,000 | Sparse | 263.6 | 0.5 | 6.3 | 500.0 | 764.1 | 28293035.0 | 0.03 | 31.5 |

## 6. MOEA/D & MAP-Elites Algorithmic Quality Qualification

### 6a. MOEA/D on ZDT1–ZDT3 & DTLZ2 ($D = 10$, 5 Seeds, Analytical Continuous Pareto HV)

All four problems use decision dimension **$D = 10$** (standard literature often uses $D=30$ for ZDT1–3 and $D=12$ for DTLZ2; compare accordingly). Reference Hypervolume at `(1.1, 1.1)` is **exact analytical** for ZDT1 (`1.21 - 1/3`), ZDT2 (`1.21 - 2/3`), and DTLZ2 (`1.21 - pi/4`), and 40,000-point discretized for ZDT3 (independently recomputed; discretization error bound `< 3e-4`, measured `~2.0e-4`). MOEA/D HV is evaluated on its final population of 60 solutions, whereas equal-budget Random Search retains **all** evaluated points (a comparison slightly favorable to Random).

| Benchmark ($D=10$) | Budget | MOEA/D HV (% of True) | Random HV | True Pareto HV (Kind) | MOEA/D IGD+ | Random IGD+ | Extremes `(min f1, min f2)` |
|---|---:|---:|---:|---:|---:|---:|---|
| `ZDT1` | 2,000 | **0.8443** (96.3%) | 0.0000 | 0.8767 (exact) | **0.0169** | 1.1565 | (0.000, 0.095) |
| `ZDT1` | 6,000 | **0.8660** (98.8%) | 0.0000 | 0.8767 (exact) | **0.0050** | 1.0690 | (0.000, 0.007) |
| `ZDT2` | 2,000 | **0.5117** (94.2%) | 0.0000 | 0.5433 (exact) | **0.0143** | 1.9113 | (0.000, 0.068) |
| `ZDT2` | 6,000 | **0.5351** (98.5%) | 0.0000 | 0.5433 (exact) | **0.0039** | 1.8499 | (0.000, 0.000) |
| `ZDT3` | 2,000 | **1.3030** (97.8%) | 0.0567 | 1.3317 (disc±2.0e-04) | **0.0104** | 0.9567 | (0.000, -0.752) |
| `ZDT3` | 6,000 | **1.3219** (99.3%) | 0.1217 | 1.3317 (disc±2.0e-04) | **0.0055** | 0.8166 | (0.000, -0.773) |
| `DTLZ2` | 2,000 | **0.4121** (97.0%) | 0.1150 | 0.4246 (exact) | **0.0061** | 0.2048 | (0.000, 0.000) |
| `DTLZ2` | 6,000 | **0.4165** (98.1%) | 0.1535 | 0.4246 (exact) | **0.0038** | 0.1624 | (0.000, 0.000) |

### 6b. MAP-Elites vs Equal-Budget Random Search (5 Seeds, Archive Independently Re-Verified)

Every occupied cell’s descriptor, cell index, fitness, and total QD-score are independently recomputed after every run. For `discrete-8x8`, exhaustive enumeration of all `8 × 8 × 16 = 1,024` genotypes empirically confirms exact optimum `QD = 64.0` (64/64 cells).

| Benchmark | Budget | MAP-Elites Coverage | MAP-Elites QD-Score | Random Coverage | Random QD-Score | QD Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `discrete-8x8` | 500 | 100.0% | **56.74** | 100.0% | 57.84 | **0.98×** |
| `discrete-8x8` | 2,000 | 100.0% | **63.22** | 100.0% | 63.00 | **1.00×** |
| `planar-arm-6dof-20x20` | 2,000 | 76.8% | **245.14** | 52.1% | 75.53 | **3.25×** |
| `planar-arm-6dof-20x20` | 10,000 | 83.3% | **301.15** | 67.2% | 137.81 | **2.19×** |

## 7. Ranking BM25F: White-Box Heuristic Coordinate Ascent & 5-Fold Out-of-Sample Generalization

Uniform weights `(1, ..., 1)` achieve **0.51923** NDCG@10 across the 50-query corpus (`F = 12`, `top_k = 10`). Every black-box `libga` run (full 50q and every CV fold × seed, including BRKGA via `decoder_ws.real_evals`) is verified to consume **exact 200 real objective evaluations**. `coord-ascent-200` is an explicitly heuristic white-box baseline using subsampled pairwise hyperplane midpoint intervals (`coord-ascent-full` scans all midpoint intervals `> 1e-7` up to 50k evals without claiming exact optimality over tie breakpoints). Generalization is measured on held-out queries from this 50-query corpus; paired statistics vs `coord-ascent-200` are grouped strictly at the **50-query level** (averaging the 3 seeds per query) with a 2,000-resample query-level paired bootstrap 95% CI.

| Solver | Real Evals (CV) | Full 50q NDCG | Full Time (ms) | 5-Fold Train | 5-Fold Test (±Fold Std) | Query W/T/L vs Uniform | Query W/T/L vs `coord-ascent-200` | Paired Diff vs `coord-ascent-200` (95% Boot CI) |
|---|---:|---:|---:|---:|---:|---|---|---|
| `lshade` | 200 | 0.85859 | 3.53 | 0.85686 | **0.84160** (±0.03495) | 48W/0T/2L | 14W/0T/36L | -0.04116 ([-0.06039, -0.02306]) |
| `sepcma` | 200 | 0.87708 | 3.58 | 0.87175 | **0.86409** (±0.03032) | 49W/0T/1L | 15W/0T/35L | -0.01867 ([-0.03378, -0.00366]) |
| `brkga` | 200 | 0.80457 | 3.56 | 0.79924 | **0.78264** (±0.04445) | 48W/0T/2L | 4W/0T/46L | -0.10012 ([-0.12032, -0.08006]) |
| `bo` | 200 | 0.90737 | 78.31 | 0.90521 | **0.87595** (±0.02812) | 49W/0T/1L | 22W/0T/28L | -0.00681 ([-0.02005, +0.00715]) |
| `sa-lshade` | 200 | 0.89969 | 6.75 | 0.89851 | **0.87804** (±0.03221) | 49W/0T/1L | 24W/0T/26L | -0.00472 ([-0.01812, +0.00944]) |
| `sa-sepcma` | 200 | 0.90501 | 4.96 | 0.90572 | **0.88713** (±0.02784) | 49W/0T/1L | 25W/0T/25L | +0.00437 ([-0.00767, +0.01629]) |
| `coord-ascent-200` | 200 | 0.91346 | 4.51 | 0.90237 | **0.88276** (±0.02462) | 49W/0T/1L | 0W/50T/0L | baseline |
| `coord-ascent-full` | 50000 | 0.92244 | 591.23 | 0.91948 | **0.90016** (±0.01699) | 49W/0T/1L | 33W/0T/17L | +0.01740 ([+0.00653, +0.02871]) |

## Reproduce V6.1 Qualification

```sh
python3 benchmarks/v6_1/eval.py --base-build /path/to/baseline/build --base-sha 64f0851e424b783a46ccd1cd480abb33616092c3 --opt-build build
python3 -O benchmarks/v6_1/report.py --check
```
