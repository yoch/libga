# Libga V8.1 Qualification Report — Lightweight Python Bindings (`nanobind`) & External Benchmark vs SciPy / Optuna / OR-Tools

## 1. Provenance & Methodology

- **Schema**: `v8_1_v3`
- **1. Source Snapshot**:
  - C++ Core Headers SHA-256 (`include/`): `5940bbc2c26cb802...` (zero changes to the C++17 header-only core vs V8.0b `afae11b`)
  - Python Bindings & Packaging SHA-256 (`pyproject.toml` + `python/`): `4e0eaeb348c3c774...`
  - Combined Source-Tree SHA-256: `ea2bd2b17fb91b74...`
- **2. Hermetic Build & Artifacts (`scikit_build_core.build`)**:
  - Isolated sdist (`libga-8.1.0.tar.gz`): `5b8a44d3c161cc1a...`
  - Produced wheel (`libga-8.1.0-cp311-cp311-linux_x86_64.whl`): `04d1d87482705fda...` (member `libga/_libga.cpython-311-x86_64-linux-gnu.so` SHA-256 `2a61ba41b4f00dbc...`)
- **3. Loaded Extension & Embedded Compile-Time Stamp**:
  - Loaded Binary (`_libga.cpython-311-x86_64-linux-gnu.so`): `2a61ba41b4f00dbc...` (matches wheel member `100%`)
  - Embedded `.rodata` & `__build_info__` Digests: headers `5940bbc2c26cb802...`, bindings `4e0eaeb348c3c774...`, tree `ea2bd2b17fb91b74...` (`GNU 12.2.0`, `Release`)
- **Toolchain / Platform**: `g++ (Debian 12.2.0-14+deb12u1) 12.2.0` on `Linux x86_64` (`2` logical CPUs)
- **Exact Package Versions**: `libga 8.1.0`, `Python 3.11.2`, `nanobind 3.1.0`, `numpy 2.1.3`, `scipy 1.15.2`, `optuna 5.1.0`, `ortools 9.14.6206`, `torch 2.15.0+cpu`
- **Fairness & Verification Contract**:
  - Every continuous, constrained, and multi-objective solver is wrapped by an independent Python call counter (`wrapper_evals`) enforcing an exact evaluation cap. In Suite 3 (constrained), both physical evaluations (`wrapper_evals`) and unique coordinates (`unique_evals`) are recorded; SciPy's `NonlinearConstraint` shares an exact `(f(x), g(x))` coordinate cache so objective and constraint queries on the same `x` are never double-counted.
  - Optuna `GPSampler` runs with `torch` + `greenlet` enabled; Optuna `TPESampler` uses `multivariate=True`; SciPy `dual_annealing` keeps default local search within the exact evaluation cap.
  - OR-Tools Routing (Suite 5) uses **native C++ `RegisterTransitMatrix` / `RegisterUnaryTransitVector`** (zero Python callbacks during search) configured with `PATH_CHEAPEST_ARC + GUIDED_LOCAL_SEARCH` across **5 repeated timed runs per cell**, compared separately against 1-island `libga_tsp` and 3-island `libga_tsp_3isl`.
  - Every returned witness (`best_x`, `best_g`, Pareto front `(X, F)`, TSP tour, VRPTW routes, Suite 6a full evaluation-sequence traces & warmed timing arrays, Suite 6b 8-run equal-work tours/stats/fingerprints, and Suite 6c sweep-line concurrency & token-lifecycle traces) is independently re-evaluated and validated in pure Python by `benchmarks/v8_1/report.py --check` (zero external dependencies, `-O`-safe).

---

## 2. Suite 1 — Low-Budget Surrogate / Bayesian Optimization (`100` Evaluations, 10 Seeds)

Compares `libga` surrogate engines against Optuna `GPSampler` (PyTorch GP), Optuna `TPESampler` (multivariate), and SciPy `differential_evolution` at equal evaluation count (`100`) on synthetic fast-to-evaluate objectives. **Methodological note**: because the synthetic objectives evaluate in microseconds, the wall-clock ratios below primarily measure **optimizer / acquisition-step overhead** (relevant when evaluating fast physics kernels, learned surrogates, or sub-millisecond rollouts); on multi-second external simulations, end-to-end application speedup is bounded by the objective evaluation time itself while solution quality at fixed evaluation budget remains the primary metric.

| Benchmark | Solver | Med Best Score | IQR | Med Wall Time (ms) | Evals |
|---|---|---:|---:|---:|---:|
| `hartmann6` | `libga_bo` | -3.3099 | 0.0276 | 50.5 | 100 |
| `hartmann6` | `libga_sa_sepcma` | -3.2414 | 0.1399 | 1.8 | 100 |
| `hartmann6` | `libga_sa_lshade` | -3.2050 | 0.1446 | 1.5 | 100 |
| `hartmann6` | `optuna_gp` | -3.3207 | 0.1190 | 5186.2 | 100 |
| `hartmann6` | `optuna_tpe` | -3.1971 | 0.1402 | 194.4 | 100 |
| `hartmann6` | `scipy_de` | -2.4517 | 0.3651 | 3.2 | 100 |
| `ackley10` | `libga_bo` | 2.4812 | 1.4520 | 52.0 | 100 |
| `ackley10` | `libga_sa_sepcma` | 3.5822 | 0.6508 | 1.6 | 100 |
| `ackley10` | `libga_sa_lshade` | 4.0207 | 1.1814 | 1.4 | 100 |
| `ackley10` | `optuna_gp` | 3.0213 | 0.4349 | 5151.2 | 100 |
| `ackley10` | `optuna_tpe` | 3.8569 | 1.4027 | 257.1 | 100 |
| `ackley10` | `scipy_de` | 6.5472 | 0.8092 | 2.8 | 100 |
| `rosenbrock10` | `libga_bo` | 17.0716 | 26.2463 | 51.8 | 100 |
| `rosenbrock10` | `libga_sa_sepcma` | 69.7774 | 54.3476 | 1.5 | 100 |
| `rosenbrock10` | `libga_sa_lshade` | 88.4082 | 26.1449 | 1.4 | 100 |
| `rosenbrock10` | `optuna_gp` | 40.6327 | 23.6587 | 6728.0 | 100 |
| `rosenbrock10` | `optuna_tpe` | 94.9122 | 113.2922 | 258.0 | 100 |
| `rosenbrock10` | `scipy_de` | 454.8861 | 208.9035 | 2.8 | 100 |

---

## 3. Suite 2 — Derivative-Free Continuous Optimization (2,000 Evaluations, 10 Seeds)

Compares `libga.LShade` and `libga.SepCmaEs` (via Python callback) against SciPy `differential_evolution`, SciPy `dual_annealing`, and Optuna `CmaEsSampler`.

| Benchmark | Solver | Med Best Score | IQR | Med Evals | Med Wall Time (ms) |
|---|---|---:|---:|---:|---:|
| `ackley10` | `libga_lshade` | 0.0333 | 0.0219 | 2000 | 6.8 |
| `ackley10` | `libga_sepcma` | 0.0000 | 0.0000 | 2000 | 6.8 |
| `ackley10` | `scipy_de` | 0.3100 | 0.5908 | 2000 | 49.6 |
| `ackley10` | `scipy_da` | 0.5832 | 1.1551 | 2000 | 36.6 |
| `ackley10` | `optuna_cmaes` | 0.0000 | 0.0000 | 2000 | 1997.5 |
| `rosenbrock10` | `libga_lshade` | 7.7474 | 1.3743 | 2000 | 6.4 |
| `rosenbrock10` | `libga_sepcma` | 6.3006 | 0.6350 | 2000 | 6.8 |
| `rosenbrock10` | `scipy_de` | 8.3429 | 3.8356 | 2000 | 47.7 |
| `rosenbrock10` | `scipy_da` | 0.0000 | 3.9866 | 2000 | 34.9 |
| `rosenbrock10` | `optuna_cmaes` | 4.2172 | 2.1583 | 2000 | 2028.7 |
| `rastrigin10` | `libga_lshade` | 23.1921 | 12.4993 | 2000 | 6.6 |
| `rastrigin10` | `libga_sepcma` | 13.9294 | 9.9497 | 2000 | 6.7 |
| `rastrigin10` | `scipy_de` | 44.8470 | 14.2935 | 2000 | 47.5 |
| `rastrigin10` | `scipy_da` | 3.9798 | 1.9899 | 2000 | 36.8 |
| `rastrigin10` | `optuna_cmaes` | 12.4370 | 5.9361 | 2000 | 2116.7 |

---

## 4. Suite 3 — Constrained Engineering Optimization (150 Evaluations, 10 Seeds)

Compares `libga.ConstrainedBayesOpt` and `libga.ConstrainedLShade` against Optuna constrained `TPESampler` and SciPy `differential_evolution(NonlinearConstraint)`. Med Feasible Score is computed strictly over feasible seeds (`-` if 0 feasible).

| Benchmark | Solver | Feasible Seeds | Med Feasible Score | Med Phys / Uniq Evals | Med Wall Time (ms) |
|---|---|---:|---:|---:|---:|
| `spring` | `libga_cbo` | 10/10 | 0.0127 | 150 / 150 | 649.8 |
| `spring` | `libga_clshade` | 10/10 | 0.0191 | 150 / 150 | 0.9 |
| `spring` | `optuna_tpe_cons` | 10/10 | 0.0397 | 150 / 150 | 262.2 |
| `spring` | `scipy_de_cons` | 10/10 | 0.0216 | 150 / 150 | 7.5 |
| `vessel` | `libga_cbo` | 10/10 | 6240.4782 | 150 / 150 | 647.3 |
| `vessel` | `libga_clshade` | 10/10 | 11796.1518 | 150 / 150 | 1.0 |
| `vessel` | `optuna_tpe_cons` | 10/10 | 12954.1764 | 150 / 150 | 285.9 |
| `vessel` | `scipy_de_cons` | 10/10 | 13619.4491 | 150 / 150 | 6.9 |
| `beam` | `libga_cbo` | 10/10 | 1.8337 | 150 / 150 | 1018.3 |
| `beam` | `libga_clshade` | 10/10 | 2.9728 | 150 / 150 | 1.1 |
| `beam` | `optuna_tpe_cons` | 10/10 | 2.3486 | 150 / 150 | 294.5 |
| `beam` | `scipy_de_cons` | 10/10 | 3.1610 | 150 / 150 | 7.2 |
| `g08` | `libga_cbo` | 10/10 | -0.0280 | 150 / 150 | 379.0 |
| `g08` | `libga_clshade` | 10/10 | -0.0907 | 150 / 149 | 0.9 |
| `g08` | `optuna_tpe_cons` | 10/10 | -0.0875 | 150 / 150 | 221.2 |
| `g08` | `scipy_de_cons` | 10/10 | -0.0956 | 150 / 150 | 8.0 |

---

## 5. Suite 4 — Multi-Objective Optimization (150 Evaluations, 10 Seeds)

Compares all-evaluated 2D Hypervolume (`ref = [1.1, 1.1]` for `zdt1_6d`, `[2.5, 2.5]` for `dtlz2_6d`) across `libga.SurrogateMoeaD`, `libga.MoeaD`, and Optuna `NSGAIISampler`.

| Benchmark | Solver | Med All-Eval HV | Med Pareto Size | Med Wall Time (ms) |
|---|---|---:|---:|---:|
| `zdt1_6d` | `libga_sa_moead` | 0.3444 | 25.5 | 30.8 |
| `zdt1_6d` | `libga_moead` | 0.0894 | 12.0 | 0.9 |
| `zdt1_6d` | `optuna_nsgaii` | 0.0414 | 6.0 | 49.6 |
| `dtlz2_6d` | `libga_sa_moead` | 5.4264 | 32.5 | 30.5 |
| `dtlz2_6d` | `libga_moead` | 5.1708 | 14.0 | 1.0 |
| `dtlz2_6d` | `optuna_nsgaii` | 5.1613 | 10.0 | 50.6 |

---

## 6. Suite 5 — Combinatorial Routing (`TSP` & `VRPTW`) vs Native-Matrix OR-Tools GLS (5 Runs Each)

Pure-C++ GIL-released `libga.TspSolver` (5 seeds, 1-island and 3-island reported separately) and `libga.VrpTwSolver` (5 seeds) vs OR-Tools Routing using native C++ `RegisterTransitMatrix` + `RegisterUnaryTransitVector` configured with `FirstSolutionStrategy.PATH_CHEAPEST_ARC` + `LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH` (5 timed repetitions per cell) on exact datasets from `benchmarks/data/`. **Methodological note**: this comparison evaluates a specific standard OR-Tools Routing GLS baseline at sub-second budgets (`0.15–0.50 s`), not every OR-Tools metaheuristic, penalty tuning, CP-SAT model, or multi-minute regime.

### 6a. Euclidean TSP (`EUC_2D` exact integer on TSPLIB; float64 on `final-uniform-300`)

| Instance | Budget (s) | `libga_tsp` (1-isl) Med | `libga_tsp_3isl` Med | `ortools_gls` Med (5 runs) | 1-isl vs OR-Tools GLS | 3-isl vs OR-Tools GLS |
|---|---:|---:|---:|---:|---:|---:|
| `kroA100` | 0.15 | 21282.00 | 21282.00 | 21460.00 | -0.83% | -0.83% |
| `kroA100` | 0.50 | 21282.00 | 21282.00 | 21379.00 | -0.45% | -0.45% |
| `ch150` | 0.15 | 6528.00 | 6528.00 | 6694.00 | -2.48% | -2.48% |
| `ch150` | 0.50 | 6528.00 | 6528.00 | 6676.00 | -2.22% | -2.22% |
| `pr226` | 0.15 | 80369.00 | 80369.00 | 84096.00 | -4.43% | -4.43% |
| `pr226` | 0.50 | 80369.00 | 80369.00 | 83101.00 | -3.29% | -3.29% |
| `a280` | 0.15 | 2579.00 | 2579.00 | 2741.00 | -5.91% | -5.91% |
| `a280` | 0.50 | 2579.00 | 2579.00 | 2658.00 | -2.97% | -2.97% |
| `final-uniform-300` | 0.15 | 13107.05 | 13137.58 | 14379.75 | -8.85% | -8.64% |
| `final-uniform-300` | 0.50 | 13107.05 | 13107.05 | 13816.59 | -5.14% | -5.14% |

### 6b. Solomon VRPTW (Exact Float64 Capacity & Time-Window Validation, 5 Runs Each)

Note: OR-Tools scales distances/times by `10,000` with `ceil` on travel+service times to guarantee strict float64 feasibility.

| Instance | Budget (s) | `libga_vrptw` Feas | `libga_vrptw` Med Dist (Routes) | `ortools_vrptw` Feas | `ortools_vrptw` Med Dist (Routes) | `libga` vs OR-Tools GLS |
|---|---:|:---:|---:|:---:|---:|---:|
| `vrptw-solomon50` | 0.25 | 5/5 | 857.63 (7) | 5/5 | 887.39 (8) | -3.35% |
| `vrptw-solomon50` | 0.50 | 5/5 | 857.63 (7) | 5/5 | 887.39 (8) | -3.35% |
| `vrptw-solomon100` | 0.25 | 5/5 | 1539.75 (13) | 5/5 | 1636.94 (14) | -5.94% |
| `vrptw-solomon100` | 0.50 | 5/5 | 1522.61 (12) | 5/5 | 1624.16 (12) | -6.25% |

### 6c. Cooperative Time-Budget Reactivity (`max(0, solve_ms - budget_ms)` Overshoot)

| Suite | Solver | Runs | Median Overshoot (ms) | Max Overshoot (ms) |
|---|---|---:|---:|---:|
| `TSP` | `libga_tsp` | 50 | 0.018 | 0.030 |
| `TSP` | `libga_tsp_3isl` | 50 | 0.013 | 0.020 |
| `TSP` | `ortools_gls` | 50 | 0.063 | 1.183 |
| `VRPTW` | `libga_vrptw` | 20 | 0.029 | 0.064 |
| `VRPTW` | `ortools_vrptw` | 20 | 2.227 | 88.606 |

---

## 7. Suite 6 — Full Evaluation-Sequence Trajectory Parity, Equal-Work GIL Scaling & Sweep-Verified Async Python

### 7a. C++ Native vs Python Bindings Full Evaluation-Sequence Trajectory Parity & Warmed Timing (`3` Warm-Up + `15` Timed Reps)

Every evaluated point `x^{(k)}` and objective value `f(x^{(k)})` (`k = 0..N-1`) is recorded in an untimed pass and compared step-by-step between C++ and Python (`matched_trajectory_steps`, `max_coord_abs_diff`, `max_eval_score_abs_diff`, and full-sequence SHA-256). Timing medians and IQRs are measured separately in an uninstrumented pass with warm-up in both C++ and Python.

| Workload | Matched Steps | Max `|dx|` | Max `|dy|` | C++ Score | Python Score | C++ Med (IQR) ms | Py Med (IQR) ms | Delta (µs/eval) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `LShade` (`ackley10`, s8601) | 2000/2000 | 0.00e+00 | 0.00e+00 | 0.042998440668 | 0.042998440668 | 0.72 (0.05) | 4.89 (0.30) | +2.08 |
| `BayesOpt` (`hartmann6`, s8601) | 100/100 | 0.00e+00 | 0.00e+00 | -3.311718669436 | -3.311718669436 | 47.82 (1.62) | 48.59 (2.14) | +7.72 |

### 7b. Witness-Verified Equal-Work GIL Release Scaling (4 × `TspSolver(a280, Budget(10,000,000))`)

- **Hardware Concurrency Context**: `4` Python solver threads on `2` logical CPUs (hardware ceiling `2x`)
- **4 Sequential Fixed-Work Solvers**: `824.3 ms` (independently verified `a280` `EUC_2D` tour scores `[2579.0, 2579.0, 2579.0, 2579.0]`, `Budget.work` `[10000000, 10000000, 10000000, 10000000]`, children `[1179, 1190, 1205, 1240]`)
- **4 Parallel Python Threads (GIL released, bit-identical `Budget.work`, `Stats`, 280-city tours & trajectory SHA-256 across all 4 pairs)**: `457.2 ms` -> **`1.80x` equal-work speedup** (`90.1%` of `2`-CPU ceiling)

### 7c. Sweep-Line Verified Python `ThreadPoolExecutor` Sync vs Async Token `BatchBayesOpt` (PRNG 25% Slow 1 ms / 20 ms, `q=4`, 120 ms, 5 Seeds)

Verified via pure-Python temporal sweep-line (`max_active_workers <= 4`, `max_in_flight <= 4`, `max(commit_ms) <= elapsed_ms`, unclamped `[0, 120 ms]` & full-drain utilization, and exact `ProposalToken` / `try_tell()` completed vs accepted vs model-integrated accounting).

| Mode | Med Completed <= T | Med Integrated in GP | Peak Workers | Med Admissible Score | Med [0,T] Util | Throughput vs Sync |
|---|---:|---:|---:|---:|---:|---:|
| `sync_pool` (`ask` + `tell_batch`) | 34.0 | 32.0 | 4/4 | -2.8479 | 42.5% | - |
| `async_tokens` (`ask_async` + `try_tell`) | 73.0 | 73.0 | 4/4 | -3.2133 | 91.5% | **2.15x** |

---

## 8. Scope & Limitations

- **Opt-in packaging & cryptographic binary provenance**: `pyproject.toml` + `python/CMakeLists.txt` build the `_libga` nanobind extension without modifying the pure header-only C++17 `CMakeLists.txt` or `include/` headers, and bake exact SHA-256 digests of `include/` and `pyproject.toml + python/` into `_libga` (`__build_info__` and `.rodata` `LIBGA_V8_1_SOURCE_STAMP`).
- **Safety, alignment & concurrency contracts**: all callback and returned NumPy arrays are freshly owned (`nb::capsule`); input buffers across all 4 conversion paths (`1D/2D float64`, `unsigned/signed int32`) enforce `C_CONTIGUOUS + ALIGNED` normalization and untyped `std::memcpy` (100% UBSan-clean even on C-contiguous unaligned byte views); Python sequences validate initial elements strictly before `np.asarray()` coercion (rejecting heterogeneous `bool` / `numpy.bool_` mixes); Python `int`, `IntEnum`, NumPy integer scalars, 0D NumPy integer arrays, and `__index__` objects share unified exact 64-bit integer conversion with pre-float domain checks (preserving integers `> 2^53` in MaxSAT); all mutable configuration objects (`def_rw`) are copied by value under the GIL on entry before any GIL release; per-instance & per-`Budget` fail-fast exclusivity guards and cyclic GC `tp_traverse`/`tp_clear` protect runtime lifecycle.
- **Methodological scope**: Suite 1 wall-clock speedups vs Optuna `GPSampler` characterize optimizer/surrogate overhead on fast synthetic functions (`100` evals) rather than total wall-clock speedup on multi-second external black-box simulations; Suite 5 characterizes performance against native-matrix OR-Tools `PATH_CHEAPEST_ARC + GUIDED_LOCAL_SEARCH` at `0.15–0.50 s` budgets rather than all OR-Tools solvers or long-horizon runs; all numbers reflect the exact hardware platform and package versions recorded in Section 1.
