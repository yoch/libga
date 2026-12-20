# Libga V8.1 Qualification Report — Lightweight Python Bindings (`nanobind`) & External Benchmark vs SciPy / Optuna / OR-Tools

## 1. Provenance & Methodology

- **Schema**: `v8_1_v4`
- **1. Source Snapshot**:
  - C++ Core Headers SHA-256 (`include/`): `5940bbc2c26cb802...` (zero changes to the C++17 header-only core vs V8.0b `afae11b`)
  - Python Bindings & Packaging SHA-256 (`pyproject.toml` + `python/`): `c6598683a0c9dd39...`
  - Combined Source-Tree SHA-256: `b41b0178946c1185...`
- **2. Hermetic Build & Artifacts (`scikit_build_core.build`)**:
  - Isolated sdist (`libga-8.1.0.tar.gz`): `aca7004d29e6d352...`
  - Produced wheel (`libga-8.1.0-cp312-cp312-linux_x86_64.whl`): `cb8075346ed23d3c...` (member `libga/_libga.cpython-312-x86_64-linux-gnu.so` SHA-256 `f84482d5c4070336...`)
- **3. Loaded Extension & Embedded Compile-Time Stamp**:
  - Loaded Binary (`_libga.cpython-312-x86_64-linux-gnu.so`): `f84482d5c4070336...` (matches wheel member `100%`)
  - Embedded `.rodata` & `__build_info__` Digests: headers `5940bbc2c26cb802...`, bindings `c6598683a0c9dd39...`, tree `b41b0178946c1185...` (`GNU 14.2.0`, `Release`)
- **Toolchain / Platform**: `g++ (Debian 14.2.0-19) 14.2.0` on `Linux x86_64` (`9` logical CPUs)
- **Exact Package Versions**: `libga 8.1.0`, `Python 3.12.16`, `nanobind 3.1.0`, `numpy 2.3.5`, `scipy 1.17.0`, `optuna 5.1.0`, `ortools 9.15.6755`, `torch 2.16.0+cpu`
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
| `hartmann6` | `libga_bo` | -3.3099 | 0.0276 | 16.1 | 100 |
| `hartmann6` | `libga_sa_sepcma` | -3.2414 | 0.1399 | 0.9 | 100 |
| `hartmann6` | `libga_sa_lshade` | -3.2050 | 0.1446 | 1.0 | 100 |
| `hartmann6` | `optuna_gp` | -3.3209 | 0.1191 | 2918.2 | 100 |
| `hartmann6` | `optuna_tpe` | -3.1971 | 0.1402 | 113.8 | 100 |
| `hartmann6` | `scipy_de` | -2.4517 | 0.3651 | 2.1 | 100 |
| `ackley10` | `libga_bo` | 2.4812 | 1.4520 | 18.0 | 100 |
| `ackley10` | `libga_sa_sepcma` | 3.5822 | 0.6508 | 0.9 | 100 |
| `ackley10` | `libga_sa_lshade` | 4.0207 | 1.1814 | 1.0 | 100 |
| `ackley10` | `optuna_gp` | 2.8656 | 0.3918 | 2833.2 | 100 |
| `ackley10` | `optuna_tpe` | 3.8569 | 1.4027 | 160.4 | 100 |
| `ackley10` | `scipy_de` | 6.5472 | 0.8092 | 1.9 | 100 |
| `rosenbrock10` | `libga_bo` | 17.0716 | 26.2463 | 17.7 | 100 |
| `rosenbrock10` | `libga_sa_sepcma` | 69.7774 | 54.3476 | 0.8 | 100 |
| `rosenbrock10` | `libga_sa_lshade` | 88.4082 | 26.1449 | 0.9 | 100 |
| `rosenbrock10` | `optuna_gp` | 47.8706 | 23.3176 | 3984.5 | 100 |
| `rosenbrock10` | `optuna_tpe` | 94.9122 | 113.2922 | 168.4 | 100 |
| `rosenbrock10` | `scipy_de` | 454.8861 | 208.9035 | 1.9 | 100 |

---

## 3. Suite 2 — Derivative-Free Continuous Optimization (2,000 Evaluations, 10 Seeds)

Compares `libga.LShade` and `libga.SepCmaEs` (via Python callback) against SciPy `differential_evolution`, SciPy `dual_annealing`, and Optuna `CmaEsSampler`.

| Benchmark | Solver | Med Best Score | IQR | Med Evals | Med Wall Time (ms) |
|---|---|---:|---:|---:|---:|
| `ackley10` | `libga_lshade` | 0.0333 | 0.0219 | 2000 | 4.9 |
| `ackley10` | `libga_sepcma` | 0.0000 | 0.0000 | 2000 | 5.0 |
| `ackley10` | `scipy_de` | 0.3100 | 0.5908 | 2000 | 32.6 |
| `ackley10` | `scipy_da` | 0.5832 | 1.1551 | 2000 | 26.6 |
| `ackley10` | `optuna_cmaes` | 0.0000 | 0.0000 | 2000 | 1242.6 |
| `rosenbrock10` | `libga_lshade` | 7.7474 | 1.3743 | 2000 | 4.5 |
| `rosenbrock10` | `libga_sepcma` | 6.3006 | 0.6350 | 2000 | 4.6 |
| `rosenbrock10` | `scipy_de` | 8.3429 | 3.8356 | 2000 | 32.9 |
| `rosenbrock10` | `scipy_da` | 0.0000 | 3.9866 | 2000 | 25.7 |
| `rosenbrock10` | `optuna_cmaes` | 4.2172 | 2.1583 | 2000 | 1216.9 |
| `rastrigin10` | `libga_lshade` | 23.1921 | 12.4993 | 2000 | 4.7 |
| `rastrigin10` | `libga_sepcma` | 13.9294 | 9.9497 | 2000 | 4.7 |
| `rastrigin10` | `scipy_de` | 44.8470 | 14.2935 | 2000 | 31.7 |
| `rastrigin10` | `scipy_da` | 3.9798 | 1.9899 | 2000 | 27.0 |
| `rastrigin10` | `optuna_cmaes` | 12.4370 | 5.9361 | 2000 | 1234.8 |

---

## 4. Suite 3 — Constrained Engineering Optimization (150 Evaluations, 10 Seeds)

Compares `libga.ConstrainedBayesOpt` and `libga.ConstrainedLShade` against Optuna constrained `TPESampler` and SciPy `differential_evolution(NonlinearConstraint)`. Med Feasible Score is computed strictly over feasible seeds (`-` if 0 feasible).

| Benchmark | Solver | Feasible Seeds | Med Feasible Score | Med Phys / Uniq Evals | Med Wall Time (ms) |
|---|---|---:|---:|---:|---:|
| `spring` | `libga_cbo` | 10/10 | 0.0127 | 150 / 150 | 203.3 |
| `spring` | `libga_clshade` | 10/10 | 0.0191 | 150 / 150 | 0.8 |
| `spring` | `optuna_tpe_cons` | 10/10 | 0.0397 | 150 / 150 | 189.9 |
| `spring` | `scipy_de_cons` | 10/10 | 0.0216 | 150 / 150 | 5.0 |
| `vessel` | `libga_cbo` | 10/10 | 6240.4782 | 150 / 150 | 209.8 |
| `vessel` | `libga_clshade` | 10/10 | 11796.1518 | 150 / 150 | 0.7 |
| `vessel` | `optuna_tpe_cons` | 10/10 | 12954.1764 | 150 / 150 | 191.6 |
| `vessel` | `scipy_de_cons` | 10/10 | 13619.4491 | 150 / 150 | 4.4 |
| `beam` | `libga_cbo` | 10/10 | 1.8337 | 150 / 150 | 341.2 |
| `beam` | `libga_clshade` | 10/10 | 2.9728 | 150 / 150 | 1.0 |
| `beam` | `optuna_tpe_cons` | 10/10 | 2.3486 | 150 / 150 | 206.6 |
| `beam` | `scipy_de_cons` | 10/10 | 3.1610 | 150 / 150 | 4.7 |
| `g08` | `libga_cbo` | 10/10 | -0.0280 | 150 / 150 | 121.6 |
| `g08` | `libga_clshade` | 10/10 | -0.0907 | 150 / 149 | 0.6 |
| `g08` | `optuna_tpe_cons` | 10/10 | -0.0875 | 150 / 150 | 170.1 |
| `g08` | `scipy_de_cons` | 10/10 | -0.0956 | 150 / 150 | 6.7 |

---

## 5. Suite 4 — Multi-Objective Optimization (150 Evaluations, 10 Seeds)

Compares all-evaluated 2D Hypervolume (`ref = [1.1, 1.1]` for `zdt1_6d`, `[2.5, 2.5]` for `dtlz2_6d`) across `libga.SurrogateMoeaD`, `libga.MoeaD`, and Optuna `NSGAIISampler`.

| Benchmark | Solver | Med All-Eval HV | Med Pareto Size | Med Wall Time (ms) |
|---|---|---:|---:|---:|
| `zdt1_6d` | `libga_sa_moead` | 0.3444 | 25.5 | 13.0 |
| `zdt1_6d` | `libga_moead` | 0.0894 | 12.0 | 0.7 |
| `zdt1_6d` | `optuna_nsgaii` | 0.0414 | 6.0 | 33.6 |
| `dtlz2_6d` | `libga_sa_moead` | 5.4264 | 32.5 | 12.6 |
| `dtlz2_6d` | `libga_moead` | 5.1708 | 14.0 | 0.7 |
| `dtlz2_6d` | `optuna_nsgaii` | 5.1613 | 10.0 | 31.7 |

---

## 6. Suite 5 — Combinatorial Routing (`TSP` & `VRPTW`) vs Native-Matrix OR-Tools GLS (5 Runs Each)

Pure-C++ GIL-released `libga.TspSolver` (5 seeds, 1-island and 3-island reported separately) and `libga.VrpTwSolver` (5 seeds) vs OR-Tools Routing using native C++ `RegisterTransitMatrix` + `RegisterUnaryTransitVector` configured with `FirstSolutionStrategy.PATH_CHEAPEST_ARC` + `LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH` (5 timed repetitions per cell) on exact datasets from `benchmarks/data/`. **Methodological note**: this comparison evaluates a specific standard OR-Tools Routing GLS baseline at sub-second budgets (`0.15–0.50 s`), not every OR-Tools metaheuristic, penalty tuning, CP-SAT model, or multi-minute regime.

### 6a. Euclidean TSP (`EUC_2D` exact integer on TSPLIB; float64 on `final-uniform-300`)

| Instance | Budget (s) | `libga_tsp` (1-isl) Med | `libga_tsp_3isl` Med | `ortools_gls` Med (5 runs) | 1-isl vs OR-Tools GLS | 3-isl vs OR-Tools GLS |
|---|---:|---:|---:|---:|---:|---:|
| `kroA100` | 0.15 | 21282.00 | 21282.00 | 21460.00 | -0.83% | -0.83% |
| `kroA100` | 0.50 | 21282.00 | 21282.00 | 21389.00 | -0.50% | -0.50% |
| `ch150` | 0.15 | 6528.00 | 6528.00 | 6694.00 | -2.48% | -2.48% |
| `ch150` | 0.50 | 6528.00 | 6528.00 | 6676.00 | -2.22% | -2.22% |
| `pr226` | 0.15 | 80369.00 | 80369.00 | 83363.00 | -3.59% | -3.59% |
| `pr226` | 0.50 | 80369.00 | 80369.00 | 83101.00 | -3.29% | -3.29% |
| `a280` | 0.15 | 2579.00 | 2579.00 | 2738.00 | -5.81% | -5.81% |
| `a280` | 0.50 | 2579.00 | 2579.00 | 2658.00 | -2.97% | -2.97% |
| `final-uniform-300` | 0.15 | 13107.05 | 13120.67 | 14152.80 | -7.39% | -7.29% |
| `final-uniform-300` | 0.50 | 13107.05 | 13107.05 | 13779.97 | -4.88% | -4.88% |

### 6b. Solomon VRPTW (Exact Float64 Capacity & Time-Window Validation, 5 Runs Each)

Note: OR-Tools scales distances/times by `10,000` with `ceil` on travel+service times to guarantee strict float64 feasibility.

| Instance | Budget (s) | `libga_vrptw` Feas | `libga_vrptw` Med Dist (Routes) | `ortools_vrptw` Feas | `ortools_vrptw` Med Dist (Routes) | `libga` vs OR-Tools GLS |
|---|---:|:---:|---:|:---:|---:|---:|
| `vrptw-solomon50` | 0.25 | 5/5 | 857.63 (7) | 5/5 | 887.39 (8) | -3.35% |
| `vrptw-solomon50` | 0.50 | 5/5 | 857.63 (7) | 5/5 | 887.39 (8) | -3.35% |
| `vrptw-solomon100` | 0.25 | 5/5 | 1540.10 (13) | 5/5 | 1624.16 (12) | -5.18% |
| `vrptw-solomon100` | 0.50 | 5/5 | 1527.11 (12) | 5/5 | 1568.44 (12) | -2.64% |

### 6c. Cooperative Time-Budget Reactivity (`max(0, solve_ms - budget_ms)` Overshoot)

| Suite | Solver | Runs | Median Overshoot (ms) | Max Overshoot (ms) |
|---|---|---:|---:|---:|
| `TSP` | `libga_tsp` | 50 | 0.029 | 5.560 |
| `TSP` | `libga_tsp_3isl` | 50 | 0.021 | 5.743 |
| `TSP` | `ortools_gls` | 50 | 0.292 | 19.779 |
| `VRPTW` | `libga_vrptw` | 20 | 0.043 | 0.520 |
| `VRPTW` | `ortools_vrptw` | 20 | 6.059 | 32.562 |

---

## 7. Suite 6 — Full Evaluation-Sequence Trajectory Parity, Equal-Work GIL Scaling & Sweep-Verified Async Python

### 7a. C++ Native vs Python Bindings Full Evaluation-Sequence Trajectory Parity & Warmed Timing (`3` Warm-Up + `15` Timed Reps)

Every evaluated point `x^{(k)}` and objective value `f(x^{(k)})` (`k = 0..N-1`) is recorded in an untimed pass and compared step-by-step between C++ and Python (`matched_trajectory_steps`, `max_coord_abs_diff`, `max_eval_score_abs_diff`, and full-sequence SHA-256). Timing medians and IQRs are measured separately in an uninstrumented pass with warm-up in both C++ and Python.

| Workload | Matched Steps | Max abs(dx) | Max abs(dy) | C++ Score | Python Score | C++ Med (IQR) ms | Py Med (IQR) ms | Delta (µs/eval) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `LShade` (`ackley10`, s8601) | 2000/2000 | 0.00e+00 | 0.00e+00 | 0.042998440668 | 0.042998440668 | 0.54 (0.04) | 5.51 (2.04) | +2.49 |
| `BayesOpt` (`hartmann6`, s8601) | 100/100 | 0.00e+00 | 0.00e+00 | -3.311718669436 | -3.311718669436 | 15.72 (1.77) | 16.15 (1.02) | +4.22 |

### 7b. Witness-Verified Equal-Work GIL Release Scaling (4 × `TspSolver(a280, Budget(10,000,000))`)

- **Hardware Concurrency Context**: `4` Python solver threads on `9` logical CPUs (hardware ceiling `4x`)
- **4 Sequential Fixed-Work Solvers**: `628.8 ms` (independently verified `a280` `EUC_2D` tour scores `[2579.0, 2579.0, 2579.0, 2579.0]`, `Budget.work` `[10000000, 10000000, 10000000, 10000000]`, children `[1179, 1190, 1205, 1240]`)
- **4 Parallel Python Threads (GIL released, bit-identical `Budget.work`, `Stats`, 280-city tours & final-state SHA-256 across all 4 pairs)**: `215.6 ms` -> **`2.92x` equal-work speedup** (`72.9%` of `4`-CPU ceiling)

### 7c. Sweep-Line Verified Python `ThreadPoolExecutor` Sync vs Async Token `BatchBayesOpt` (PRNG 25% Slow 1 ms / 20 ms, `q=4`, 120 ms, 5 Seeds)

Verified via pure-Python temporal sweep-line (`max_active_workers <= 4`, `max_in_flight <= 4`, `max(commit_ms) <= elapsed_ms`, unclamped `[0, 120 ms]` & full-drain utilization, and exact `ProposalToken` / `try_tell()` completed vs accepted vs model-integrated accounting).

| Mode | Med Completed <= T | Med Integrated in GP | Peak Workers | Med Admissible Score | Med [0,T] Util | Throughput vs Sync |
|---|---:|---:|---:|---:|---:|---:|
| `sync_pool` (`ask` + `tell_batch`) | 34.0 | 32.0 | 4/4 | -2.8479 | 42.3% | - |
| `async_tokens` (`ask_async` + `try_tell`) | 75.0 | 75.0 | 4/4 | -3.2507 | 95.0% | **2.21x** |

---

## 8. Scope & Limitations

- **Opt-in packaging & cryptographic binary provenance**: `pyproject.toml` + `python/CMakeLists.txt` build the `_libga` nanobind extension without modifying the pure header-only C++17 `CMakeLists.txt` or `include/` headers, and bake exact SHA-256 digests of `include/` and `pyproject.toml + python/` into `_libga` (`__build_info__` and `.rodata` `LIBGA_V8_1_SOURCE_STAMP`).
- **Safety, alignment & concurrency contracts**: all callback and returned NumPy arrays are freshly owned (`nb::capsule`); input buffers across all 4 conversion paths (`1D/2D float64`, `unsigned/signed int32`) enforce `C_CONTIGUOUS + ALIGNED` normalization and untyped `std::memcpy` (100% UBSan-clean even on C-contiguous unaligned byte views); Python sequences validate initial elements strictly before `np.asarray()` coercion (rejecting heterogeneous `bool` / `numpy.bool_` mixes); Python `int`, `IntEnum`, NumPy integer scalars, 0D NumPy integer arrays, and `__index__` objects share unified exact 64-bit integer conversion with pre-float domain checks (preserving integers `> 2^53` in MaxSAT); all mutable configuration objects (`def_rw`) are copied by value under the GIL on entry before any GIL release; per-instance & per-`Budget` fail-fast exclusivity guards and cyclic GC `tp_traverse`/`tp_clear` protect runtime lifecycle.
- **Methodological scope**: Suite 1 wall-clock speedups vs Optuna `GPSampler` characterize optimizer/surrogate overhead on fast synthetic functions (`100` evals) rather than total wall-clock speedup on multi-second external black-box simulations; Suite 5 characterizes performance against native-matrix OR-Tools `PATH_CHEAPEST_ARC + GUIDED_LOCAL_SEARCH` at `0.15–0.50 s` budgets rather than all OR-Tools solvers or long-horizon runs; all numbers reflect the exact hardware platform and package versions recorded in Section 1.
