# Libga V8.1 Qualification Report — Lightweight Python Bindings (`nanobind`) & External Benchmark vs SciPy / Optuna / OR-Tools

## 1. Provenance & Methodology

- **Schema**: `v8_1_v2`
- **C++ Core Headers SHA-256 (`include/`)**: `5940bbc2c26cb802...` (zero changes to the C++17 header-only core vs V8.0b `afae11b`)
- **Python Bindings & Packaging SHA-256 (`pyproject.toml` + `python/`)**: `34afa38111e2cb48...`
- **Compiled Extension Binary SHA-256 (`_libga`)**: `d8816eba006f6d8c...`
- **Toolchain / Platform**: `Apple clang version 21.0.0 (clang-2100.5.3.3)` on `Darwin arm64`
- **Exact Package Versions**: `libga 8.1.0`, `Python 3.12.16`, `nanobind 3.1.0`, `numpy 2.5.5`, `scipy 1.18.1`, `optuna 5.1.0`, `ortools 9.15.6755`, `torch 2.15.0`
- **Fairness & Verification Contract**:
  - Every continuous, constrained, and multi-objective solver is wrapped by an independent Python call counter (`wrapper_evals`) enforcing an exact evaluation cap. In Suite 3 (constrained), both physical evaluations (`wrapper_evals`) and unique coordinates (`unique_evals`) are recorded; SciPy's `NonlinearConstraint` shares an exact `(f(x), g(x))` coordinate cache so objective and constraint queries on the same `x` are never double-counted.
  - Optuna `GPSampler` runs with `torch` + `greenlet` enabled; Optuna `TPESampler` uses `multivariate=True`; SciPy `dual_annealing` keeps default local search within the exact evaluation cap.
  - OR-Tools Routing (Suite 5) uses **native C++ `RegisterTransitMatrix` / `RegisterUnaryTransitVector`** (zero Python callbacks during Guided Local Search) with **5 repeated timed runs per cell**, compared separately against 1-island `libga_tsp` and 3-island `libga_tsp_3isl`.
  - Every returned witness (`best_x`, `best_g`, Pareto front `(X, F)`, TSP tour, VRPTW routes, and Suite 6c per-job event traces) is independently re-evaluated and validated against canonical manifests in pure Python by `benchmarks/v8_1/report.py --check` (zero external dependencies, `-O`-safe).

---

## 2. Suite 1 — Expensive Continuous Optimization (100 Evaluations, 10 Seeds)

Compares `libga` surrogate engines against Optuna `GPSampler` (PyTorch GP), Optuna `TPESampler` (multivariate), and SciPy `differential_evolution` at equal evaluation count (`100`) and reports total wall-clock solver runtime.

| Benchmark | Solver | Med Best Score | IQR | Med Wall Time (ms) | Evals |
|---|---|---:|---:|---:|---:|
| `hartmann6` | `libga_bo` | -3.3099 | 0.0276 | 7.1 | 100 |
| `hartmann6` | `libga_sa_sepcma` | -3.2414 | 0.1399 | 0.5 | 100 |
| `hartmann6` | `libga_sa_lshade` | -3.2050 | 0.1446 | 0.5 | 100 |
| `hartmann6` | `optuna_gp` | -3.3206 | 0.1187 | 885.9 | 100 |
| `hartmann6` | `optuna_tpe` | -3.1971 | 0.1402 | 59.0 | 100 |
| `hartmann6` | `scipy_de` | -2.4517 | 0.3651 | 1.1 | 100 |
| `ackley10` | `libga_bo` | 2.4812 | 1.4520 | 8.5 | 100 |
| `ackley10` | `libga_sa_sepcma` | 3.5822 | 0.6508 | 0.5 | 100 |
| `ackley10` | `libga_sa_lshade` | 4.0207 | 1.1814 | 0.5 | 100 |
| `ackley10` | `optuna_gp` | 2.7765 | 0.3649 | 884.9 | 100 |
| `ackley10` | `optuna_tpe` | 3.8569 | 1.4027 | 83.4 | 100 |
| `ackley10` | `scipy_de` | 6.5472 | 0.8092 | 1.0 | 100 |
| `rosenbrock10` | `libga_bo` | 17.0716 | 26.2463 | 8.5 | 100 |
| `rosenbrock10` | `libga_sa_sepcma` | 69.7774 | 54.3476 | 0.5 | 100 |
| `rosenbrock10` | `libga_sa_lshade` | 88.4082 | 26.1449 | 0.5 | 100 |
| `rosenbrock10` | `optuna_gp` | 41.3411 | 19.8607 | 1258.9 | 100 |
| `rosenbrock10` | `optuna_tpe` | 94.9122 | 113.2922 | 83.5 | 100 |
| `rosenbrock10` | `scipy_de` | 454.8861 | 208.9035 | 1.0 | 100 |

---

## 3. Suite 2 — Derivative-Free Continuous Optimization (2,000 Evaluations, 10 Seeds)

Compares `libga.LShade` and `libga.SepCmaEs` (via Python callback) against SciPy `differential_evolution`, SciPy `dual_annealing`, and Optuna `CmaEsSampler`.

| Benchmark | Solver | Med Best Score | IQR | Med Evals | Med Wall Time (ms) |
|---|---|---:|---:|---:|---:|
| `ackley10` | `libga_lshade` | 0.0333 | 0.0219 | 2000 | 2.5 |
| `ackley10` | `libga_sepcma` | 0.0000 | 0.0000 | 2000 | 2.7 |
| `ackley10` | `scipy_de` | 0.3100 | 0.5908 | 2000 | 18.1 |
| `ackley10` | `scipy_da` | 0.5832 | 1.1551 | 2000 | 13.4 |
| `ackley10` | `optuna_cmaes` | 0.0000 | 0.0000 | 2000 | 564.9 |
| `rosenbrock10` | `libga_lshade` | 7.7474 | 1.3743 | 2000 | 2.4 |
| `rosenbrock10` | `libga_sepcma` | 6.3006 | 0.6350 | 2000 | 2.5 |
| `rosenbrock10` | `scipy_de` | 8.3429 | 3.8356 | 2000 | 17.6 |
| `rosenbrock10` | `scipy_da` | 0.0000 | 3.9866 | 2000 | 12.9 |
| `rosenbrock10` | `optuna_cmaes` | 4.3487 | 2.3707 | 2000 | 572.5 |
| `rastrigin10` | `libga_lshade` | 23.1921 | 12.4993 | 2000 | 2.4 |
| `rastrigin10` | `libga_sepcma` | 13.9294 | 9.9497 | 2000 | 2.5 |
| `rastrigin10` | `scipy_de` | 44.8470 | 14.2935 | 2000 | 17.7 |
| `rastrigin10` | `scipy_da` | 3.9798 | 1.9899 | 2000 | 13.6 |
| `rastrigin10` | `optuna_cmaes` | 12.4370 | 5.9361 | 2000 | 575.0 |

---

## 4. Suite 3 — Constrained Engineering Optimization (150 Evaluations, 10 Seeds)

Compares `libga.ConstrainedBayesOpt` and `libga.ConstrainedLShade` against Optuna constrained `TPESampler` and SciPy `differential_evolution(NonlinearConstraint)`. Med Feasible Score is computed strictly over feasible seeds (`-` if 0 feasible).

| Benchmark | Solver | Feasible Seeds | Med Feasible Score | Med Phys / Uniq Evals | Med Wall Time (ms) |
|---|---|---:|---:|---:|---:|
| `spring` | `libga_cbo` | 10/10 | 0.0127 | 150 / 150 | 83.6 |
| `spring` | `libga_clshade` | 10/10 | 0.0191 | 150 / 150 | 0.2 |
| `spring` | `optuna_tpe_cons` | 10/10 | 0.0397 | 150 / 150 | 78.8 |
| `spring` | `scipy_de_cons` | 10/10 | 0.0216 | 150 / 150 | 2.4 |
| `vessel` | `libga_cbo` | 10/10 | 6240.4782 | 150 / 150 | 88.4 |
| `vessel` | `libga_clshade` | 10/10 | 11796.1518 | 150 / 150 | 0.2 |
| `vessel` | `optuna_tpe_cons` | 10/10 | 12954.1764 | 150 / 150 | 89.7 |
| `vessel` | `scipy_de_cons` | 10/10 | 13619.4491 | 150 / 150 | 2.2 |
| `beam` | `libga_cbo` | 10/10 | 1.8337 | 150 / 150 | 137.6 |
| `beam` | `libga_clshade` | 10/10 | 2.9728 | 150 / 150 | 0.3 |
| `beam` | `optuna_tpe_cons` | 10/10 | 2.3486 | 150 / 150 | 89.6 |
| `beam` | `scipy_de_cons` | 10/10 | 3.1610 | 150 / 150 | 2.3 |
| `g08` | `libga_cbo` | 10/10 | -0.0280 | 150 / 150 | 48.5 |
| `g08` | `libga_clshade` | 10/10 | -0.0907 | 150 / 149 | 0.2 |
| `g08` | `optuna_tpe_cons` | 10/10 | -0.0875 | 150 / 150 | 64.0 |
| `g08` | `scipy_de_cons` | 10/10 | -0.0956 | 150 / 150 | 2.4 |

---

## 5. Suite 4 — Multi-Objective Optimization (150 Evaluations, 10 Seeds)

Compares all-evaluated 2D Hypervolume (`ref = [1.1, 1.1]` for `zdt1_6d`, `[2.5, 2.5]` for `dtlz2_6d`) across `libga.SurrogateMoeaD`, `libga.MoeaD`, and Optuna `NSGAIISampler`.

| Benchmark | Solver | Med All-Eval HV | Med Pareto Size | Med Wall Time (ms) |
|---|---|---:|---:|---:|
| `zdt1_6d` | `libga_sa_moead` | 0.3355 | 25.5 | 6.5 |
| `zdt1_6d` | `libga_moead` | 0.0894 | 12.0 | 0.3 |
| `zdt1_6d` | `optuna_nsgaii` | 0.0414 | 6.0 | 15.3 |
| `dtlz2_6d` | `libga_sa_moead` | 5.4264 | 32.5 | 6.4 |
| `dtlz2_6d` | `libga_moead` | 5.1708 | 14.0 | 0.3 |
| `dtlz2_6d` | `optuna_nsgaii` | 5.1613 | 10.0 | 15.9 |

---

## 6. Suite 5 — Combinatorial Routing (`TSP` & `VRPTW`) vs Native-Matrix OR-Tools (5 Runs Each)

Pure-C++ GIL-released `libga.TspSolver` (5 seeds, 1-island and 3-island reported separately) and `libga.VrpTwSolver` (5 seeds) vs OR-Tools Routing using native C++ `RegisterTransitMatrix` + `RegisterUnaryTransitVector` (`PATH_CHEAPEST_ARC + GUIDED_LOCAL_SEARCH`, 5 timed repetitions per cell) on exact datasets from `benchmarks/data/`.

### 6a. Euclidean TSP (`EUC_2D` exact integer on TSPLIB; float64 on `final-uniform-300`)

| Instance | Budget (s) | `libga_tsp` (1-isl) Med | `libga_tsp_3isl` Med | `ortools_gls` Med (5 runs) | 1-isl vs OR-Tools | 3-isl vs OR-Tools |
|---|---:|---:|---:|---:|---:|---:|
| `kroA100` | 0.15 | 21282.00 | 21282.00 | 21389.00 | -0.50% | -0.50% |
| `kroA100` | 0.50 | 21282.00 | 21282.00 | 21308.00 | -0.12% | -0.12% |
| `ch150` | 0.15 | 6528.00 | 6528.00 | 6694.00 | -2.48% | -2.48% |
| `ch150` | 0.50 | 6528.00 | 6528.00 | 6665.00 | -2.06% | -2.06% |
| `pr226` | 0.15 | 80369.00 | 80369.00 | 83101.00 | -3.29% | -3.29% |
| `pr226` | 0.50 | 80369.00 | 80369.00 | 83101.00 | -3.29% | -3.29% |
| `a280` | 0.15 | 2579.00 | 2579.00 | 2666.00 | -3.26% | -3.26% |
| `a280` | 0.50 | 2579.00 | 2579.00 | 2629.00 | -1.90% | -1.90% |
| `final-uniform-300` | 0.15 | 13110.18 | 13107.05 | 13910.85 | -5.76% | -5.78% |
| `final-uniform-300` | 0.50 | 13107.05 | 13107.05 | 13779.97 | -4.88% | -4.88% |

### 6b. Solomon VRPTW (Exact Float64 Capacity & Time-Window Validation, 5 Runs Each)

Note: OR-Tools scales distances/times by `10,000` with `ceil` on travel+service times to guarantee strict float64 feasibility.

| Instance | Budget (s) | `libga_vrptw` Feas | `libga_vrptw` Med Dist (Routes) | `ortools_vrptw` Feas | `ortools_vrptw` Med Dist (Routes) | `libga` vs OR-Tools |
|---|---:|:---:|---:|:---:|---:|---:|
| `vrptw-solomon50` | 0.25 | 5/5 | 857.63 (7) | 5/5 | 887.39 (8) | -3.35% |
| `vrptw-solomon50` | 0.50 | 5/5 | 857.63 (7) | 5/5 | 864.77 (8) | -0.83% |
| `vrptw-solomon100` | 0.25 | 5/5 | 1522.86 (12) | 5/5 | 1568.44 (12) | -2.91% |
| `vrptw-solomon100` | 0.50 | 5/5 | 1520.58 (12) | 5/5 | 1568.44 (12) | -3.05% |

---

## 7. Suite 6 — C++ vs Python Parity, Equal-Work GIL Speedup & Event-Traced Async Python

### 7a. C++ Native vs Python Bindings Trajectory Parity & End-to-End Delta (Same Seed & Budget)

Note: the timing delta reflects end-to-end pure-Python objective + nanobind callback marshaling vs compiled C++ objective + engine (not isolated marshaling alone).

| Workload | C++ Best Score | Python Best Score | Abs Diff | C++ Time (ms) | Python Time (ms) | End-to-End Delta (µs/eval) |
|---|---:|---:|---:|---:|---:|---:|
| `LShade` (`ackley10`, 2000 evals, s8601) | 0.042998440668 | 0.042998440668 | 7.11e-15 | 1.18 | 4.88 | 1.85 |
| `BayesOpt` (`hartmann6`, 100 evals, s8601) | -3.311718669436 | -3.311718669436 | 0.00e+00 | 23.69 | 14.53 | -91.53 |

### 7b. Equal-Work GIL Release Computational Scaling (4 × `TspSolver(a280, Budget(10,000,000))`)

- **4 Sequential Fixed-Work Solvers**: `330.2 ms` (scores: `[2579.0, 2579.0, 2579.0, 2579.0]`)
- **4 Python Threads (GIL released, identical fixed work & scores)**: `88.3 ms` -> **`3.74x` equal-work speedup**

### 7c. Event-Traced Python `ThreadPoolExecutor` Sync vs Async Token `BatchBayesOpt` (PRNG 25% Slow 1 ms / 20 ms, `q=4`, 120 ms, 5 Seeds)

Uses identical worker-recorded admissibility (`worker_finish_ms <= 120 ms`), windowed `[0, 120 ms]` utilization, and deterministic per-seed PRNG 25% slow Bernoulli delays (`SplitMix64(seed, job_idx)`).

| Mode | Med Done <= T | Med Admissible Best Score | Med [0,T] Window Util | Throughput vs Sync |
|---|---:|---:|---:|---:|
| `sync_pool` (`ask` + `tell_batch`) | 29.0 | -2.8185 | 42.5% | - |
| `async_tokens` (`ask_async` + `try_tell`) | 66.0 | -3.2285 | 94.1% | **2.28x** |

---

## 8. Scope & Limitations

- **Opt-in packaging**: `pyproject.toml` + `python/CMakeLists.txt` build the `_libga` nanobind extension without modifying the pure header-only C++17 `CMakeLists.txt` or `include/` headers.
- **Safety & lifecycle contracts**: all callback and returned NumPy arrays are freshly owned (`nb::capsule`); non-native-endian and unaligned byte-strided inputs are normalized safely; `bool`, `complex`, and unsigned overflows are rejected strictly; `ProposalToken` is immutable and hashable; per-instance & per-`Budget` fail-fast exclusivity guards prevent reentrant/concurrent corruption or worker self-shutdown; cyclic GC `tp_traverse`/`tp_clear` collects callback reference cycles cleanly; timed combinatorial runs check Python signals cooperatively every ~50 ms (fixed-work runs execute atomically for bit-exact determinism).
- **Benchmark scope**: all external benchmark numbers reflect this exact platform and package versions; on fast pure-Python objectives, Python callback execution adds measurable overhead compared to native C++ or vectorized SciPy internals.
