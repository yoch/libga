# libga

A **header-only C++17** library for evolutionary, memetic, constrained, multi-objective, Quality-Diversity, and parallel surrogate-assisted optimization — with **zero external dependencies** and **11 ready-to-use CLI solvers**.

Built for problems where speed, reproducibility, and numerical reliability matter:

- **Zero dependencies, zero hot-loop allocations** — all scratch buffers are preallocated once at construction (automatically verified across all 11 CLI executables).
- **Reproducibility** — use a fixed seed, work budget and run schedule. Splitting a run may interrupt local search. Parallel islands depend on thread scheduling. See the engine-specific guarantees below.
- **Thread-safe by design** — problem data stays immutable (`const Problem`) while each engine or thread operates on its own private `Workspace`.

---

## Quick Start

### Build and run the test suite

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

### Try a few CLI solvers

```sh
# Euclidean Traveling Salesman Problem (1 to 15,000 cities)
./build/tsp --seed 1 --seconds 1.0 --json < benchmarks/data/berlin52.txt

# Vehicle Routing with Time Windows (VRPTW, Solomon format)
./build/vrptw --seed 1 --work 50000 --json < benchmarks/data/vrptw-solomon50.txt

# Graph Coloring (GCP, DIMACS format)
./build/gcp --seed 1 --work 10000 --json < benchmarks/data/gcp-120-k10.col

# Learning-to-Rank linear weight calibration (NDCG@10, exact 200 real evaluations)
./build/ranking --solver sa-sepcma --work 200 --seed 1 --json < benchmarks/data/ranking-bm25f-50q.txt

# Expensive black-box optimization (coupled-oscillator RK4 inverse calibration, 150 evaluations)
./build/surrogate --benchmark oscillator8 --solver sa-lshade --work 150 --seed 1 --json

# Constrained engineering optimization (Welded Beam 4D / 7 nonlinear constraints, 120 evaluations)
./build/constrained --benchmark beam --solver cbo --work 120 --seed 1 --json
```

---

## Choosing an Engine

`libga` provides a unified family of optimizers under `include/ga/`:

| Use case | Recommended engine | Header |
|---|---|---|
| Custom combinatorial problem (permutations, routing, graphs, assignments) with local search | `ga::Engine` or `ga::IslandEngine` | [`include/ga/core.hpp`](include/ga/core.hpp) |
| Same, using several CPU cores when bit-reproducibility is **not** required | `ga::ParallelIslandEngine` (V8.2, one thread per island) | [`include/ga/core.hpp`](include/ga/core.hpp) |
| Discrete variables with strong epistatic interactions (linkage blocks, MAX-SAT) | `ga::linkage::LinkageTree` (GOMEA) | [`include/ga/linkage.hpp`](include/ga/linkage.hpp) |
| Fast continuous black-box optimization (thousands of cheap evaluations) | `ga::real::LShade` or `ga::real::SepCmaEs` | [`include/ga/real.hpp`](include/ga/real.hpp) |
| Same, on rotated / ill-conditioned (non-separable) landscapes | `ga::real::CovCmaEs` (V8.2, full covariance) | [`include/ga/real.hpp`](include/ga/real.hpp) |
| Local refinement of a good continuous point (warm start from any engine) | `ga::real::PowellPolisher` (V8.2) | [`include/ga/real.hpp`](include/ga/real.hpp) |
| Combinatorial optimization via a `[0, 1]^n` random-key decoder | `ga::real::BrkgaProblem` (+ `ga::Engine`) | [`include/ga/real.hpp`](include/ga/real.hpp) |
| **Expensive** continuous black-box functions (tight budgets: 50–500 real evaluations) | `SurrogateSepCmaEs`, `SurrogateLShade`, or `BayesOpt` | [`include/ga/surrogate.hpp`](include/ga/surrogate.hpp) |
| Same, with **noisy** measurements (simulation, experiments) | `BayesOpt` with `BayesOptConfig::noisy_observations = true` (V8.3) | [`include/ga/surrogate.hpp`](include/ga/surrogate.hpp) |
| **Parallel** expensive black-box optimization (multi-core / Ask-Tell clusters) | `ga::surrogate::BatchBayesOpt` (`q`-BO) | [`include/ga/batch.hpp`](include/ga/batch.hpp) |
| **Constrained** continuous black-box optimization ($g_k(x) \le 0$) | `ConstrainedBayesOpt` (SCBO) or `ConstrainedLShade` (Deb) | [`include/ga/constrained.hpp`](include/ga/constrained.hpp) |
| Multiple competing objectives (cheap budgets: thousands of evals) | `ga::MoeaD` (MOEA/D-DE) | [`include/ga/moqd.hpp`](include/ga/moqd.hpp) |
| **Expensive** multi-objective optimization (100–300 real evals) | `ga::surrogate::SurrogateMoeaD` (SA-MOEA/D) | [`include/ga/surrogate_mo.hpp`](include/ga/surrogate_mo.hpp) |
| Diverse repertoire of high-performing solutions across a behavior grid | `ga::MapElites` (Quality-Diversity) | [`include/ga/moqd.hpp`](include/ga/moqd.hpp) |

> **Practical rule of thumb for Rank-GP surrogates**: on 150-evaluation benchmarks, total surrogate overhead is roughly **1.1 ms** for `SurrogateSepCmaEs`, **2.1–2.2 ms** for `SurrogateLShade` (amortized refit every 4 evaluations), and **42–44 ms** for `BayesOpt`. Both trace-based break-even estimates and direct wall-clock timed validation (`T = 150 × eval_cost`, calibrated busy-wait objective) show surrogates outperforming non-surrogate baselines across **4/4** benchmarks starting at **100 µs/evaluation** (and on 3/3 tested benchmarks in direct timing even at **10 µs/evaluation**; see [V6.1 Report](docs/REPORT-V6-1.md)).

### When to try the optional search modes

All three modes are **off by default**. Pass a configuration explicitly in C++ or Python.

| Mode | When to try it | When to keep the default |
|---|---|---|
| [Compact SBX](benchmarks/v9_1/generalization/README.md) for surrogate MOEA/D | A small evaluation budget on a rugged problem resembling DTLZ1 or DTLZ3. Compare against mixed DE/SBX on your own objectives. | Unknown problem structure or broad front coverage. Mixed DE/SBX had lower median IGD+ in 19 of 20 tests on six other problems. |
| [Route-pair SWAP*](benchmarks/v9_1/README.md#cvrp-route-pair-swap) for CVRP | Granular search stalls and nearby routes overlap around the depot. Compare route costs at equal wall time. | Short or variable deadlines, or little overlap. Scanning route pairs consumes time that the default spends on granular search. |
| [Geometric double bridge](benchmarks/v9_1/review/README.md#routing) for TSP | Set `TspConfig.geometric_kick = true` to test nearby cuts on your own tours. | Keep uniform cuts unless measured gains repeat. Geometric kicks won 39/96 timed pairs and hurt fl1577 at both budgets. |

```python
import libga

mo = libga.SurrogateMoeadConfig.compact_sbx()  # pass config=mo to SurrogateMoeaD
vrp = libga.CvrpConfig()
vrp.route_pair_swap_star = True                # pass config=vrp to CvrpSolver
```

```cpp
auto mo = ga::surrogate::SurrogateMoeadConfig::compact_sbx();
problems::CvrpConfig vrp;
vrp.route_pair_swap_star = true;
```

The existing CVRP `swap_star` switch defaults to true and must remain enabled for
route-pair search. Creating a fresh default configuration restores the original
behavior for either solver.

---

## Included CLI Solvers

Each executable reads a standard instance from `stdin`, prints the best solution to `stdout`, and (when `--json` is passed) emits structured diagnostics to `stderr`.

| Binary | Problem | Core method | Example command |
|---|---|---|---|
| `tsp` | Euclidean TSP (up to **15,000 cities**) | UCB1-guided EAX + GPX2 + Lin-Kernighan; adaptive sparse spatial grid / 2D KD-tree above 2,000 cities | `./build/tsp --islands 3 --work 10000000 --seed 611 --json < benchmarks/data/final-uniform-300.txt` |
| `cvrp` | Capacitated Vehicle Routing | Exact Split + SREX/OX + Top-3 SWAP\* & 2-opt\* | `./build/cvrp --integer --work 1500000 --seed 1 --json < benchmarks/data/cvrp-50.txt` |
| `vrptw` | Vehicle Routing with Time Windows (Solomon) | Exact capacity-feasible Split + $O(1)$ Time-Warp monoid + SREX; 106-bit independent feasibility verifier | `./build/vrptw --work 50000 --seed 1 --json < benchmarks/data/vrptw-solomon50.txt` |
| `pfsp` | Permutation Flowshop Scheduling | NEH + exact Taillard $O(L \cdot m)$ acceleration + SJOX + Iterated Greedy | `./build/pfsp --work 20000 --seed 1 --json < benchmarks/data/pfsp-50x10.txt` |
| `gcp` | Simple Graph Coloring (DIMACS) | Hybrid GPX + TabuCol + permutation-invariant color canonicalization | `./build/gcp --work 10000 --seed 1 --json < benchmarks/data/gcp-120-k10.col` |
| `maxsat` | Partial Weighted MAX-SAT (classic & 2022+ WCNF) | Hard-clause priority, Partition Crossover (PX) + BMS local search | `./build/maxsat --work 150000 --seed 1 --json < benchmarks/data/maxsat-60.wcnf` |
| `qap` | Quadratic Assignment Problem (QAPLIB) | Generalized $O(1)$ Taillard delta (symmetric & asymmetric) + Robust Tabu + Path Relinking | `./build/qap --work 800000 --seed 1 --json < benchmarks/data/qap-20.txt` |
| `ranking` | Non-differentiable Ranking Calibration (NDCG@k) | Fair equal-budget comparison across 6 engines (`lshade`, `sepcma`, `brkga`, `bo`, `sa-lshade`, `sa-sepcma`) | `./build/ranking --solver bo --work 200 --seed 1 --json < benchmarks/data/ranking-bm25f-50q.txt` |
| `surrogate` | Expensive Black-Box Calibration (4 benchmarks + `--stdin` RK4) | Compares `bo`, `sa-lshade`, `sa-sepcma`, `lshade`, `sepcma` | `./build/surrogate --benchmark hartmann6 --solver bo --work 150 --seed 1 --json` |
| `constrained` | Constrained Engineering Optimization (`spring`, `vessel`, `beam`, `g08`) | `ConstrainedBayesOpt` (SCBO) & `ConstrainedLShade` (Deb feasibility rule) | `./build/constrained --benchmark beam --solver cbo --work 120 --seed 1 --json` |
| `assignment` | Historical Linear Assignment Problem | Permutation GA (`const`-safe with `Workspace`) | `./build/assignment 200000 291 < benchmarks/data/assignment-pb2.txt` |

<details>
<summary>Advanced CLI options for <code>tsp</code></summary>

`--seconds` (default `4.8`), `--work`, `--seed`, `--integer` (`EUC_2D` rounding), `--json`, `--mode historical|local|ga`, `--islands` (default `1`), `--migration-work`, `--crossover hybrid|eax|gpx2|ox|none` (`hybrid`), `--brood` (`2`), `--no-block2`, `--population` (`48`), `--neighbours` (`24`), `--mutation` (`0.30`), `--stagnation` (`360`), `--three-opt` (`0`), `--lk-depth` (`4`, range `0..7`), `--no-nonseq`, `--no-alpha`, `--alpha`, `--no-inc-dlb`, `--tournament`, `--crowding`, `--diversity`, `--renewal`, `--no-relocation`.

</details>

---

## Using `libga` in Your C++ Project

`libga` is header-only (C++17, zero external dependencies). The exported CMake target `libga::libga` (alias `libga::ga`) propagates `cxx_std_17` and `Threads::Threads` transitively (for `BatchBayesOpt::run_parallel`) without leaking compiler warning flags to downstream targets. Add `include/` directly to your include path, or consume it via `FetchContent` or `cmake --install` + `find_package`:

```cmake
include(FetchContent)
FetchContent_Declare(libga
  GIT_REPOSITORY https://github.com/yoch/libga.git
  GIT_TAG        v7.0.0
)
FetchContent_MakeAvailable(libga) # builds header-only target only (apps/tests off by default)
target_link_libraries(my_app PRIVATE libga::libga)
```

Or install system-wide / into a local prefix:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --install build --prefix /usr/local
# Downstream CMakeLists.txt:
#   find_package(libga 7.0 CONFIG REQUIRED)
#   target_link_libraries(my_app PRIVATE libga::libga)
```

### Example 1 — Expensive continuous optimization (15 lines)

```cpp
#include "ga/surrogate.hpp"
#include <iostream>

struct Rosenbrock {
    std::size_t size() const noexcept { return 6; }
    double lower(std::size_t) const noexcept { return -3.0; }
    double upper(std::size_t) const noexcept { return  3.0; }

    double evaluate(ga::View<const double> x) const noexcept {
        double s = 0.0;
        for (std::size_t i = 0; i + 1 < x.size; ++i) {
            const double a = x[i + 1] - x[i] * x[i], b = 1.0 - x[i];
            s += 100.0 * a * a + b * b;
        }
        return s;
    }
};

int main() {
    Rosenbrock prob;
    ga::surrogate::SurrogateSepCmaEs<Rosenbrock> opt(prob, /*seed=*/42);
    ga::Budget budget(150); // 150 real objective evaluations
    opt.run(budget);
    std::cout << "Best score: " << opt.best_score() << '\n';
}
```

### Example 2 — Custom combinatorial problem with `ga::IslandEngine`

A minimal combinatorial problem only needs four methods: `size()`, `initialize()`, `evaluate()`, and either `recombine()` or `crossover()` + `mutate()`.

For **thread safety** and **zero allocations**, place mutable scratch buffers in a nested `struct Workspace`, expose `Workspace make_workspace() const`, and mark problem hooks `const`. The engine allocates one private `Workspace` per island/instance and passes it automatically.

```cpp
#include "ga/core.hpp"
#include <iostream>
#include <vector>

struct OneMax {
    std::size_t n;
    struct Workspace { std::vector<int> scratch; }; // private per-engine scratch state

    std::size_t size() const noexcept { return n; }
    Workspace make_workspace() const { return {std::vector<int>(n)}; }

    void initialize(ga::Genes x, Workspace&, ga::Random& rng, std::size_t) const {
        for (int& g : x) g = int(rng.next() & 1);
    }
    double evaluate(ga::ConstGenes x, Workspace&) const noexcept {
        double s = 0.0;
        for (int g : x) s += g;
        return s;
    }
    void crossover(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out,
                   Workspace&, ga::Random& rng, ga::Budget&) const {
        for (std::size_t i = 0; i < n; ++i) out[i] = (rng.next() & 1) ? a[i] : b[i];
    }
    void mutate(ga::Genes x, Workspace&, ga::Random& rng) const {
        const std::size_t i = rng.index(n);
        x[i] ^= 1;
    }
};

int main() {
    const OneMax problem{64};
    ga::IslandConfig cfg;
    cfg.islands = 3;
    ga::IslandEngine<const OneMax, ga::Objective::maximize> engine(problem, /*seed=*/123, cfg);
    ga::Budget budget(5000);
    engine.run(budget);
    std::cout << "Best score: " << engine.best_score() << " / 64\n";
}
```

Optional hooks are detected automatically at compile time: `improve()` (local search), `hash()` ($O(1)$ deduplication), `distance()` (population diversity), `same()`, `valid()`, and `on_polished()`.

### Example 3 — Asynchronous Token Ask/Tell Coordinator (`examples/async_coordinator.cpp`)

For heterogeneous external evaluators (e.g., variable-latency simulations or remote worker pools), [`examples/async_coordinator.cpp`](examples/async_coordinator.cpp) provides a complete, compiled, CI-tested C++17 reference coordinator showing `ask_async_batch()` / `ask_async()` with cooperative `Budget`, copying proposed coordinates into job-owned memory (never retaining borrowed `active_token_coords()` views across threads), concurrent external workers guarded by an RAII `WorkerPoolGuard`, single-coordinator `try_tell()`, mid-flight `cancel()`, late-reply ignoring, deadlock-free refill recovery after timed aborts, and clean drain/shutdown.

> **Scope note**: `libga` does not bundle a general-purpose production or distributed asynchronous scheduler; the internal persistent `BatchWorkerPool` (used by `run_parallel()`) and the external asynchronous `ProposalToken` protocol (`ask_async()` / `try_tell()`) are independent, orthogonal features. The demonstration objective in `examples/async_coordinator.cpp` is `noexcept`; production coordinators calling throwing user objectives should propagate worker exceptions (e.g. via `std::exception_ptr`) and cancel the corresponding token.

---

## Python Bindings (Opt-In, `nanobind`)

`libga` ships strictly opt-in C++17 Python bindings (`pyproject.toml` + `python/CMakeLists.txt`, built via `scikit-build-core` and `nanobind`) with **zero impact** on the pure header-only C++17 CMake build (`CMakeLists.txt` remains free of Python dependencies).

### Install from source

```sh
pip install .
```

The build requires nanobind 3.1.0 or newer. `Budget.work` is read-only. Create a fresh budget to restart or use `slice` and `absorb` to share a work limit.

`MaxSatSolver.from_maxcut` requires distinct, zero-based vertices in range and finite positive edge weights. The native reduction uses half-weights in binary64. Integer inputs that would lose precision during conversion raise `ValueError`. For an edgeless `GcpSolver` graph pass `[]` or an integer array of shape `(0, 2)`.

### Quick examples

```python
import numpy as np
import libga

# 1. Expensive black-box optimization (Trust-Region Rank-GP BayesOpt)
bo = libga.BayesOpt(lambda x: float(np.sum((x - 0.3) ** 2)), [-2.0]*6, [2.0]*6, seed=1)
bo.run(libga.Budget(100))
print("BayesOpt:", bo.best_score, bo.best)

# 2. Asynchronous token Ask/Tell with busy-point Schur conditioning (func=None supported)
cfg = libga.BatchBayesOptConfig()
cfg.batch_size = 4
cfg.diversity_mode = libga.BatchDiversityMode.posterior_schur
opt = libga.BatchBayesOpt(None, [-2.0]*6, [2.0]*6, seed=1, config=cfg)
tok, x = opt.ask_async()
if tok:
    opt.try_tell(tok, float(np.sum((x - 0.3) ** 2)))

# 3. Pure-C++ GIL-released Euclidean TSP (runs concurrently across Python threads)
coords = np.random.default_rng(1).uniform(0.0, 1000.0, size=(200, 2))
tsp = libga.TspSolver(coords, seed=1, islands=3)
tsp.run(libga.Budget.from_seconds(0.25))
print("TSP length:", tsp.best_score, "tour len:", len(tsp.best))
```

All engines (`LShade`, `SepCmaEs`, `BayesOpt`, `SurrogateLShade`, `SurrogateSepCmaEs`, `ConstrainedLShade`, `ConstrainedBayesOpt`, `BatchBayesOpt` sync/parallel/async, `MoeaD`, `SurrogateMoeaD`, `MapElites`) and combinatorial solvers (`TspSolver`, `VrpTwSolver`, `CvrpSolver`, `PfspSolver`, `GcpSolver`, `QapSolver`, `MaxSatSolver` / `MaxSatSolver.from_maxcut`) are exposed with freshly owned NumPy arrays (`nb::capsule`, zero dangling views into C++ scratch buffers), explicit `C_CONTIGUOUS + ALIGNED` buffer normalization with untyped `std::memcpy` across all 1D/2D `float64` and signed/unsigned `int32` paths (UBSan-clean even on C-contiguous unaligned byte views), strict pre-coercion sequence validation rejecting heterogeneous `bool` / `numpy.bool_` mixes before `np.asarray()`, unified exact 64-bit integer conversion across Python `int`, `IntEnum`, NumPy scalars, 0D NumPy arrays, and `__index__` objects with pre-float domain checks (preserving weights `> 2^53` in MaxSAT), value-snapshotted mutable configs (`def_rw`) under the GIL prior to any GIL release, compile-time source SHA-256 provenance baked into `_libga` (`libga.__build_info__` & `.rodata` stamp), and thread-safe Python exception forwarding across `BatchBayesOpt.run_parallel()`.

---

## Performance Highlights

### Reproduce the V8.1 reference campaign

The V8.1 report is frozen at `71f11d5`. The reference run is macOS arm64 (Apple Silicon, AppleClang 21, CPython 3.12.16), from the repository root in an empty virtual environment. The requirements file pins direct dependencies. Timings vary by machine.

```sh
git worktree add --detach /tmp/libga-v81-src 71f11d5
cd /tmp/libga-v81-src
python3.12 -m venv /tmp/libga-v81
. /tmp/libga-v81/bin/activate
python -m pip install -r benchmarks/v8_1/requirements-macos.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/v8_1/report.py --run
python -O benchmarks/v8_1/report.py --check --check-md
```

On Linux x86-64, `benchmarks/v8_1/requirements-linux.txt` (install the CPU build of torch first: `pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.16.0+cpu'`, then `export CC=gcc CXX=g++`) reproduces the external indicator run; its numbers are not the reference.

`--run` builds the sdist and wheel using the environment's build tools, loads the wheel from a temporary directory and replaces the V8.1 results and report after verification. It leaves existing libga installations untouched. To check all frozen reports from the current checkout, use `python3 -O tools/verify_frozen_reports.py` with full Git history. For exploratory runs, `pip install '.[bench]'` installs the benchmark and build dependencies without pinning reference versions.

Full reproducible benchmark campaigns and integrity reports live in `docs/`:

- **Python Bindings vs SciPy, Optuna & OR-Tools (V8.1, [Report](docs/REPORT-V8-1.md))**:
  - **Low-Budget Surrogate / Bayesian Optimization (`100` evals, 10 seeds)**: `libga.BayesOpt` (built at `-O3` via `NOMINSIZE`) exhibits **~105×–145× lower optimizer/acquisition overhead** than Optuna's PyTorch `GPSampler` on fast synthetic objectives (`7.4–8.8 ms` vs `916–1,269 ms`; on multi-second external simulations, end-to-end wall time is bounded by the objective evaluation cost) while matching `hartmann6` (`-3.3099` vs `-3.3206`, tighter IQR `0.0276` vs `0.1187`), leading on `ackley10` (`2.4812` vs `2.7765`), and beating `GPSampler` by **2.4×** on `rosenbrock10` (`17.07` vs `41.34`, Optuna `TPESampler` `94.91`, SciPy DE `454.89`).
  - **Derivative-Free Continuous (`2,000` evals, 10 seeds)**: `libga.LShade` / `libga.SepCmaEs` finish in `2.4–2.7 ms` (**~5–7.5× faster** than SciPy DE/DA, **~215–245× faster** than Optuna `CmaEsSampler`); `libga.SepCmaEs` and Optuna `CmaEsSampler` reach `0.0000` on `ackley10` while SciPy `dual_annealing` (with local L-BFGS-B) leads on smooth `rosenbrock10` (`0.0000`) and `rastrigin10` (`3.98` vs `13.93`).
  - **Constrained Engineering (`150` evals, 10 seeds)**: `libga.ConstrainedBayesOpt` achieves `10/10` feasible solutions on all 4 problems (`50.0–140.1 ms`) and beats both Optuna constrained `TPESampler` and SciPy `differential_evolution(NonlinearConstraint)` on `spring` (`0.0127` vs `0.0397` / `0.0216`), `vessel` (`6240.5` vs `12954` / `13619`), and `beam` (`1.8337` vs `2.3486` / `3.1610`), while `scipy_de_cons` (`-0.0956`) and `libga.ConstrainedLShade` (`-0.0907`, `0.3 ms`) lead on sinusoidal `g08`.
  - **Multi-Objective (`150` evals, 10 seeds)**: `libga.SurrogateMoeaD` achieves **8.1× higher all-evaluated Hypervolume** than Optuna `NSGAIISampler` on `zdt1_6d` (`0.3355` vs `0.0414`) and `5.4264` vs `5.1613` on `dtlz2_6d` while running **~2.3× faster** (`6.6 ms` vs `15.2–15.3 ms`).
  - **Combinatorial Routing vs Native-Matrix OR-Tools GLS (`PATH_CHEAPEST_ARC + GUIDED_LOCAL_SEARCH`, 5 runs/cell)**: compared against this standard native-matrix OR-Tools GLS configuration at sub-second budgets (`0.15–0.50 s`, zero Python callbacks during search), `libga.TspSolver` hits the exact TSPLIB global optimum on all 4 TSPLIB instances (`kroA100`, `ch150`, `pr226`, `a280`) within `0.15 s` and leads on `10/10` cells for both 1-island and 3-island (`-0.12%` to `-5.78%`, cooperative deadline overshoot `<= 0.016 ms` vs `0.990 ms` for OR-Tools), and `libga.VrpTwSolver` leads on `4/4` Solomon VRPTW cells (`-0.83%` to `-3.35%`, `5/5` exact float64 feasibility, max deadline overshoot `0.026 ms` vs `40.1 ms` for OR-Tools VRPTW).
  - **Bit-Exact Trajectory Parity, Witness-Verified Equal-Work GIL Scaling & Sweep-Verified Async Python**: C++ vs Python matches **100% of evaluated points and scores in exact order**, with C++ and Python coordinates recorded independently (`2000/2000` on `LShade/ackley10` and `100/100` on `BayesOpt/hartmann6`, `0.00e+00` max coordinate and score diff; warmed 15-rep end-to-end delta `+0.82 µs/eval` on `LShade` and `+1.58 µs/eval` on `BayesOpt`, the latter within run-to-run timing noise); 4 Python threads running `TspSolver(a280, Budget(10,000,000))` produce bit-identical `Budget.work`, evolutionary `Stats`, 280-city tours (`2579.0`), and final-state SHA-256 fingerprints at **`3.68×` equal-work speedup** (`327.0 ms -> 88.9 ms`, `92.0%` of the 4-thread ceiling); sweep-line verified Python `ThreadPoolExecutor` async token `BatchBayesOpt` (`max_active_workers <= 4`, unclamped utilization, exact `ProposalToken`/`try_tell()` completed vs integrated tracking, dispatch stopped at the deadline) achieves **`2.28×` throughput** (`66.0` vs `29.0` completed `<= 120 ms`, `66.0` vs `28.0` GP-integrated, `94.7%` vs `43.2%` `[0, T]` utilization).

- **Large-scale TSP (up to 15,000 cities)**: the adaptive sparse k-NN builder (contiguous uniform spatial grid on balanced clouds, flat-array 2D KD-tree on clustered/collinear/anisotropic/outlier clouds, and $O(N \cdot k)$ exact coincident fast-path) uses **31.5 MiB RSS** at 15,000 cities (less than the 36.3 MiB dense matrix at 2,000 cities), builds in **0.22–14.79 ms** across all 6 distributions (`uniform` **11.54 ms** / `1.02×`, `clustered` **14.79 ms** / `2.54×`, `collinear` **6.96 ms** / `3.91×`, `anisotropic` **8.97 ms** / `36.8×`, `coincident` **0.22 ms** / `856×`, `single_outlier` **14.78 ms** / `17.6×` vs V6.1), and improves on multi-start Lin-Kernighan by **+1.38%** at 2,500 cities and **+0.74%** at 4,000 cities.
- **VRPTW (Solomon)**: a deterministic content-verified 4-way Split cache (95.4%–97.3% hit rate, exact fixed-work equivalence) delivers **1.80×–2.02×** full paired throughput (**14.0×** no-LS) and achieves **5/5 feasible solutions** on `solomon50` (857.6) and `solomon100` (mean **1,519.3**).
- **PFSP & Graph Coloring (GCP)**: cached-prefix/suffix Taillard DP + exact monotonic early-abort delivers **1.64×–2.06×** higher PFSP kernel throughput vs `--no-swap` (**1.86×–2.34×** vs historical default, cutting Taillard `ta081` 100×20 makespan from 6,321.4 to **6,276.4** with 2-pass cap); incremental GCP conflict tracking achieves **1.46×** higher end-to-end TabuCol throughput on 500-vertex dense graphs (`20.0 → 14.0` conflicts) and up to **9.3×** pure scan speedup at 1% conflict density.
- **Expensive black-box optimization (150 real evaluations)**: on `oscillator8`, `sa-lshade` reaches **`1.65e-4` MSE** vs. `8.85e-4` for `lshade`; on `ackley10`, `sa-lshade` reaches **1.89** vs. 4.33 for `lshade`; on `rosenbrock10`, `sa-sepcma` reaches **42.1** vs. 318 for `lshade`.
- **BM25F Ranking calibration (exact 200 real evaluations)**: `bo` (**0.9074**) and `sa-sepcma` (**0.9050**) outperform `sepcma` (0.8771), `lshade` (0.8586), and `brkga` (0.8046); on 5-fold cross-validation (`40 train / 10 held-out test`), black-box `sa-sepcma` (**0.8871**) matches a white-box heuristic coordinate-ascent baseline (`0.8828`, paired diff `+0.0044`, 95% query-level bootstrap CI `[-0.0077, +0.0163]`) on held-out queries from the corpus.
- **Asynchronous Token Ask/Tell, Busy-Point Hallucination & Persistent Worker Pool (`BatchBayesOpt`, V8.0b)**:
  - **Persistent `BatchWorkerPool`** (enabled by default via `BatchBayesOptConfig::persistent_worker_pool = true`, lazily initialized on first multi-threaded `run_parallel()`, releasable early via `shutdown_pool()`, zero worker threads created or woken by `run()`): accelerates full-lifecycle sliced `run_parallel()` calls (including construction and teardown) by **1.42×** (2 slices) to **2.03×** (`48×2` slices; **1.01×** break-even on a single large call; **1.49×** with alternating `4 <-> 2` widths) vs pinned V8.0a `4c87f96`, with **0 post-warmup heap allocations** on fixed-width slices, **100% per-commit ordered trajectory parity** (`commit_order_fp` verified directly inside `commit_sample_validated()` across sequential `run()`, ephemeral, and persistent pools), and **100% multiset/slice parity** against pinned V8.0a `4c87f96`.
  - **Monotonic `ProposalToken` Async Ask/Tell** (`ask_async()`, `ask_async_batch()`, out-of-order `tell(token, score)` / `try_tell(token, score)`, `cancel(token)`, `cancel_all_async()`): eliminates identical-coordinate ambiguity and late-reply races (`220/220` mixed cancelled + duplicate + post-1024-FIFO-wrap late replies rejected by strict `tell()` and ignored by `try_tell()`, `220/0` full raw-archive + active-state `strict_state_fingerprint` checks/mismatches, `0` hot-loop allocations, TSan-clean). `try_tell()` safely ignores retired/cancelled/completed late replies even after transitioning to sync `ask()` or internal `run()`.
  - **Exact Busy-Point Hallucination & Combined-Limit Cooperative Deadlines**: conditions new async proposals on all in-flight busy points $U$ (exact $(M+B+k)$ Kriging-Believer Schur conditioning under opt-in `posterior_schur`, verified `< 1e-11` against an independent dense oracle; `prior_kernel` default with provenance-tracked 3-regime log-space saturation recovery that never double-counts Schur-conditioned busy points or earlier Schur slots in hybrid fallbacks; `none` deduplication). Granular inner-loop checkpoints + $O(C)$ atomic variance commit + final pre-publication deadline check keep warm-screening overshoot **`<= 0.014 ms`** across all combined limits up to `M=2048, B=255, C=4096` (`0` refits, `0` allocs, `100%` full raw-archive & active-token-coordinate preservation, explicit phase gates hitting `tile_cancel`, `screening_cancel`, `factor_cancel`, and `projection_cancel`, plus deterministic `M=2048, B=64` mid-row/mid-projection cancellation in `audit_test.cpp`). Under real multi-threaded bimodal worker latencies (**1 ms fast / 20 ms slow**, 25% slow, 120 ms, 10 seeds, coordinate-bearing per-job event traces with objective recomputation, spatial profile auth, in-flight capacity sweep, and witness-in-events identity verified in pure Python), async execution delivers **3.41×–3.62×** higher strictly deadline-admissible throughput (`0` post-deadline enqueues, `[0, T]` window utilization **94.7%–99.4%** vs **26.6%–28.5%** sync, matching physical and optimizer-committed admissible scores; timed-ask coordinator overshoot **`<= 0.023 ms`**). Latency regime controls confirm gains on skewed/bimodal/long-tail/spatial profiles (**1.83×–3.02×**), marginal neutrality on `constant_5ms` (**1.11×–1.12×**), and honest overhead-bound behavior on `cheap_50us` (**0.47×** where GP acquisition dominates a 50 µs objective). Live non-regression against pinned V8.0a `4c87f96` confirms 3/3 bit-exact parity across `fixed_prior`, `fixed_schur`, `sync_ask_tell`, and `exc_recovery` (with exact physical `attempts == successes + failures` conservation matching engine counters).
- **Incremental Rank-GP & SIMD Block Screening (V8.0a)**: hybrid two-speed $O(M^2)$ incremental Cholesky row appends + 16-wide SIMD-friendly `predict_block()` TRSM (unified `factor_cholesky_row()` matching an independent dense Cholesky oracle to `< 1e-12` factorization / `< 1e-11` linear-system residual, `<= 4 ULP` enforced across compilers in `audit_v8_0a_r1()` with 0-ULP bit-exact active-incremental step-7/step-15 per-probe parity on AppleClang 21 and GCC 16 builds, zero hot-loop allocations) accelerate Rank-GP fit+screening by **2.31×** (`M=64`), **2.89×** (`M=112`), **4.32×** (`M=256`, tile-width `B=16` **3.98×** vs scalar), and **5.65×** (`M=512`, **6.53×** fit / **5.21×** screening; **7.87×** on fixed-isotropic identical statistical model) vs pinned `v7.0.0`. Across all 6 surrogate engines, decomposed `search_ms` (`total_ms`) speedups reach **1.40×–2.76×** (`BayesOpt` **2.76×**, `ConstrainedBayesOpt` **2.53×–2.63×**, `BatchBayesOpt` **2.39×**, `SurrogateMoeaD` **2.05×**, `SurrogateLShade` **1.49×**, `SurrogateSepCmaEs` **1.40×**), translating into stronger strictly deadline-admissible incumbents/fronts on 16/18 tested equal-wall-clock cells (`5–50 ms`, `0–100 µs/eval`, 3 engines × 3 benchmarks, 5 seeds/cell). Dedicated warm-screening reactivity & public-limit stress tests (`M=2048` 100 µs budget, `K=64`, `M_obj=16`, `q=256` including Schur conditioning) cut `M=2048` screening overshoot from **0.86–0.97 ms** (V7.0.0) down to **`<= 0.01 ms`** with **0** post-deadline evaluation starts and zero refits inside the timed window. Setting `ard_refit_interval = 1` restores exact V7 ARD frequency while retaining the full SIMD `predict_block()` speedup.
- **Opt-In Exact Conditioned Posterior `q`-Batch Acquisition (`BatchBayesOpt`, V8.0a)**: `BatchBayesOptConfig::diversity_mode` preserves **`BatchDiversityMode::prior_kernel`** as default (maintaining V7 batch semantics and avoiding Schur cache memory), while exposing opt-in `BatchDiversityMode::posterior_schur` (greedy Kriging Believer, NOT joint Monte-Carlo $q$-EI) verified `< 1e-10` against an independent $(M+q)\times(M+q)$ dense GP oracle connected directly to the production selection loop. Across 20 seeds × `q = 2, 4, 8, 16`, `posterior_schur` achieves statistically clear gains on `hartmann6 q=4` (`17/0/3`), `oscillator8 q=2,4` (`14/0/6`, `18/0/2`), and `ackley10 q=16` (`14/0/6`), while `prior_kernel` remains stronger on `rosenbrock10 q=8` (`6/0/14`, 45% of seeds exceeding `+0.25 IQR(prior)`) — motivating keeping `prior_kernel` as default.
- **Mixed-Plateau Constrained Acquisition (`ConstrainedBayesOpt`, V8.0a)**: when infeasible search encounters both flat saturated constraints and informative constraints, `ConstrainedBayesOpt` (`mixed_plateau_weighting = true`) weights plateau uncertainty by non-saturated feasibility log-probability (`log(max(sum_plateau_sd, 1e-12)) + sum log P(g_j <= 0)` with deterministic `argmax sum_plateau_sd` saturation fallback). Causal V8-internal ablation (identical ARD & block TRSM) isolates pure plateau (`6/10`, V7 `4/10`) → mixed-weighted (**10/10**) on `mixed_plateau_4d`, cuts `mixed_plateau_2d` median first-feasible discovery from `20.5` to **14.5** evals, and improves or matches across 3 adversarial plateau regimes (`disjoint_2pockets`, `misleading_cons`, `correlated_cons`).
- **Constrained black-box optimization (120 real evaluations, 5 seeds)**: `ConstrainedBayesOpt` (SCBO with scale-invariant `bilog_standardized` constraint GPs, underflow-safe `log_prob_leq()`, and mixed-plateau escape) achieves **5/5 feasible solutions** on all 4 standard engineering benchmarks (`spring`, `vessel`, `beam`, `g08`), while `ConstrainedLShade` excels on high-frequency sinusoidal `g08`.
- **Parallel `q`-Batch Bayesian Optimization (`BatchBayesOpt`)**: reusable preallocated worker pool delivers constant-`q` parallel speedups up to **6.95×** (`q=8`, 86.9% efficiency) on calibrated 6 ms `Hartmann6` evaluations with **bit-for-bit identical 64-point evaluated multisets (`eval_set_fp`)** and ordered commit trajectory parity across `threads = 1` vs `threads > 1` (0 TSan races).
- **Surrogate-Assisted Multi-Objective (`SurrogateMoeaD`)**: beats unassisted `MoeaD`, no-screening `sa-moead-rand`, `sa-moead-p1`, and `random` across **8/8** 2D benchmark×budget combinations (`zdt1`, `zdt2`, `zdt3`, `dtlz2` 10D at 150 & 250 real evaluations on comparable all-evaluated fronts), cuts `IGD+` by **2.1×–4.5×**, wins direct search-only equal-wall-clock break-even on strictly deadline-admissible fronts at **100 µs/eval**, and cuts 3-objective `dtlz2_3obj` `IGD+` nearly in half.
- **Multi-Objective & Quality-Diversity (large budgets)**: `MoeaD` reaches **98.1%–99.3%** of analytical continuous Pareto Hypervolume on 10D ZDT1–ZDT3 & DTLZ2 (IGD+ `0.0038–0.0055`), and `MapElites` achieves **3.25×** higher QD-score than equal-budget random search on the 6-DOF planar arm.

Detailed campaign reports: [V8.1](docs/REPORT-V8-1.md) · [V8.0b](docs/REPORT-V8-0b.md) · [V8.0a](docs/REPORT-V8-0a.md) · [V7](docs/REPORT-V7.md) · [V6.2](docs/REPORT-V6-2.md) · [V6.1](docs/REPORT-V6-1.md) · [V5+V6](docs/REPORT-V5-V6.md) · [V4](docs/REPORT-V4.md) · [V3](docs/REPORT-V3.md) · [V2](docs/REPORT-V2.md) · [V1](docs/REPORT.md). *(Historical proofs for V4 (`cd89a23`), V5/V6–V8.0a (`4c87f96`) and V8.0b–V8.1 (`71f11d5`) are cryptographically authenticated as immutable frozen snapshots against their Git commits via `tools/verify_frozen_reports.py`.)*

---

## Testing, Sanitizers, and Verification

CI runs 10 Linux jobs on every push and pull request under `-Werror`: 5 pure C++17 jobs — Linux GCC Release (including CLI validation, `cmake --install` + `find_package(libga 7.0)` multi-consumer smoke test compiling [`examples/async_coordinator.cpp`](examples/async_coordinator.cpp), `--verify-git-ref`, authentication of frozen V4 through V8.1 reports, and 257 integrity mutations + 17 positive tests), Linux Clang Release, Linux Clang Debug (assertions active), Linux Clang ASan+UBSan (fail-fast), and Linux Clang TSan (fail-fast) — plus 5 isolated Linux Python jobs (Python 3.10, 3.12 & 3.13 GCC `-Werror` sdist + wheel provenance round-trip + `pytest`, a minimum-nanobind build, and a dedicated Python 3.12 `UBSan` `-fsanitize=undefined` fail-fast job). An optional macOS AppleClang Release job is available via manual `workflow_dispatch`.

```sh
# 1. Fail-fast AddressSanitizer + UndefinedBehaviorSanitizer build
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DGA_SANITIZE=ON
cmake --build build-san -j4
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  ctest --test-dir build-san --output-on-failure

# 2. Report & witness integrity checks (autonomous frozen historical V4..V8.1)
python3 -O tools/verify_frozen_reports.py
python3 -O benchmarks/v4/report.py --frozen --verify-git-ref --check
python3 -O tests/test_report_integrity.py   # 257 tampering mutations rejected + 17 positive acceptance tests
```

---

## Repository Layout

```text
include/
  ga/           Header-only generic engines (core, real, linkage, moqd, surrogate, constrained, batch, surrogate_mo, alloc_tracker)
  problems/     Combinatorial & continuous problem adapters (tsp, cvrp, vrptw, pfsp, gcp, maxsat, qap, ranking, assignment)
python/         Opt-in nanobind C++17 Python bindings, CMakeLists.txt, libga package, and pytest suite
apps/           11 CLI executables
examples/       Self-contained compiled usage examples (e.g., async_coordinator.cpp)
tests/          C++ suites (correctness, audit oracles, multi-TU), CLI validator, and integrity mutation tests
benchmarks/     Frozen corpora, evaluation/reporting scripts, and V1–V8.1 artifacts
docs/           Detailed benchmark reports (V1–V8.1)
tools/          Single-file C++ bundle export & frozen historical report authenticator
codingame/      Historical single-file TSP exports
```

---

## Technical Contracts, Known Limits, and Migration

<details>
<summary>Numeric contracts and documented limitations</summary>

- **Continuous bounds (`real.hpp`, `surrogate.hpp`)**: SBX/LX/PCX and `LShade` support arbitrary finite bounds `lo <= hi` (including degenerate or `[-1e308, +1e308]`). `SepCmaEs`, `SurrogateSepCmaEs`, and `RankGpModel` require normal spans (`hi - lo >= DBL_MIN`), with `initial_sigma` bounded to `[1e-12, 1e6]`.
- **Chunk invariance (LPSR & MO/QD)**: `LShade` and `SurrogateLShade` are bit-for-bit chunk-invariant across split `run()` calls when `lpsr_evaluations > 0` is set explicitly (by default they adapt to the active budget). `MoeaD` and `MapElites` are chunk-invariant when `crossover()` does not depend on partial budget termination.
- **Evaluation accounting (`BRKGA-IPR` & `Engine`)**: for every positive work budget `W >= 1`, `BrkgaProblem` performs exactly `W` real decode calls (both standalone and inside `Engine`). At `W == 0`, `Engine::initialize()` intentionally produces 1 valid incumbent so `best()` is always defined.
- **VRPTW**: optimizes distance plus penalized Time-Warp under hard vehicle capacity (`load <= capacity`). The Split DP is exact over all $2^{n-1}$ capacity-feasible partitions for this penalized objective (a finite penalty does not forbid a positive-TW route if cheaper than opening another vehicle); route feasibility is independently verified with 106-bit double-double arithmetic.
- **MAX-SAT**: strict separation between exact 64-bit integer mode (`std::overflow_error` above `INT64_MAX`) and approximate floating-point Neumaier mode (`*_int()` throws `std::logic_error`).
- **V8.2 additions**: `CovCmaEs` and `PowellPolisher` are bit-for-bit chunk-invariant across split `run()` calls under work budgets; a `PowellPolisher` round ends after `max_cycles` (`converged()`), and `seed_from()` starts a new one. `ParallelIslandEngine` is **not** reproducible for `islands > 1` (islands claim work slices and read migrants asynchronously); it is deterministic for `islands == 1`. `MaxSatConfig::px_exact_block_limit`, `QapConfig::bls_escapes` and `TspConfig::sparse_alpha_candidates` are opt-in. With `sparse_alpha_candidates`, `Tsp::one_tree_bound()` is computed on the sparse candidate graph and is only an estimate (`one_tree_bound_valid() == false`), not a proven lower bound. AVX2/FMA paths (`MaxSat::evaluate_batch256`, QAP delta update) are compiled only with `-mavx2` (`-mfma`); real-valued QAP deltas may then differ from scalar builds in the last bits.
- **V8.3 additions**: `BayesOptConfig::noisy_observations` (default `false`, bit-identical to V8.2 when off) fits the GP with a larger nugget and reports the archived point of lowest GP posterior mean instead of the lowest observation; `best_score()` is then that point's observed (noisy) value, which may be worse than the best raw observation. `RankGpModel::best_posterior_mean()` / `best_posterior_point()` expose it. `sparse_alpha_candidates` adds y-sorted sweep edges and inter-cluster bridge edges to the sparse 1-tree graph (only when the option is on). The hard, quality-first benchmark suite is in [`benchmarks/v8_2_hard_quality/`](benchmarks/v8_2_hard_quality/README.md).
- **GCP**: restricted to simple graphs (self-loops `u == v` and truncated edge lists are rejected).
- **Adaptive timed budgets (`ga::Budget`) & interruptible GP refits**: non-timed `Budget(work)` calls perform zero clock reads (bit-exact trajectories); timed `Budget(start, seconds)` provides **cooperative deadlines** (not hard real-time guarantees against OS preemption or uninterruptible user evaluators) distinguishing fine combinatorial `tick()` polling (adaptive 1/1 to 1/1024) from `evaluation_tick()` (unconditional clock check immediately before `problem_.evaluate()` across all 5 continuous/surrogate engines, with zero phantom ticks on aborted surrogate steps). `RankGpModel::fit(&budget)` checks cancellation across all costly phases (sort/transform, ARD, scaling, Cholesky, triangular solves, pre-commit), preserving prior snapshots on pre-invalidation abort and clearing `ready()` / `active_nugget()` on post-invalidation abort (`M = 2048` aborts cleanly in `~1 ms` vs `~660 ms` full fit). Anti-starvation fallback operates at evaluation level on `BayesOpt` and `SurrogateLShade` (`refit_interval >= 1`), generation-start refit bypass on `SurrogateLShade` (`refit_interval == 0`), and generation level on `SurrogateSepCmaEs` (preserving `eff_chi`), assuming slices long enough for minimal preparation + 1 evaluation.
- **Sparse TSP**: above 2,000 cities, `Tsp` builds exact k-NN candidate lists via an adaptive three-path builder — $O(N \cdot k)$ exact fast-path on all-coincident inputs (intentionally changing search trajectory while preserving optimal `0.0` length and exact `nb_fp`), contiguous uniform spatial grid with exact squared-distance rejection on balanced low-aspect point clouds, and a flat-array 2D KD-tree fallback (with sorted coincident-leaf early stopping and linear `hypot` fallback on extreme `1e-200`/`1e150` scales) on clustered, collinear, anisotropic, and outlier distributions. Non-coincident fixed-work 5-slice checkpoints, final state, and counters remain bit-identical to V6.1.
- **Workspace & genome preconditions**: all problem adapters (`Tsp`, `Cvrp`, `Vrptw`, `Pfsp`, `Gcp`, `Qap`, `MaxSat`) validate `Workspace` dimensions and genome lengths at public boundaries (throwing `std::invalid_argument` on mismatch while keeping zero allocations on valid calls), and `Tsp` / `Cvrp` / `Vrptw` bind each `Workspace` via a monotonic `instance_id_` so cross-instance same-dimension reuse automatically resets persistent scratch state (including `Tsp::on_polished()`).
- **Incremental Rank-GP & SIMD Block TRSM (`surrogate.hpp`, V8.0a)**: `SurrogateConfig::ard_refit_interval` defaults to `1` on standalone `RankGpModel` (strict V7 backward compatibility) and to `4` (`ConstrainedBayesOpt`), `8` (`BayesOpt`, `SurrogateMoeaD`), `16` (`BatchBayesOpt`, `SurrogateLShade`), or `24` (`SurrogateSepCmaEs`), with `SurrogateMoeaD` and `SurrogateSepCmaEs` forcing ARD refreshes (`force_ard = true`) on ideal/incumbent improvements. While the archive grows without eviction and lengthscales stay unchanged, `fit()` performs $O(M^2)$ incremental Cholesky row appends directly into rows `>= m_fit_` and pre-commit `alpha_tmp_` using the shared `factor_cholesky_row()` helper (matching an independent dense Cholesky oracle to `< 1e-12` factorization / `< 1e-11` linear-system residual, `<= 4 ULP` enforced across compilers in `audit_v8_0a_r1()` with 0-ULP observed locally on identical-path AppleClang 21 and GCC 16 builds; cancelling at any incremental checkpoint leaves the prior snapshot 100% bit-exact intact; appends after jitter escalation continue at `active_nugget()`, while archive eviction or instability falls back to full $O(M^3)$ Cholesky restarting from `max(1e-9, cfg.nugget)`; every `FitStatus::success` increments exactly one of `full_fits()`, `incremental_fits()`, or `noop_fits()`). `predict_block*()` requires disjoint buffers (leaves stride padding `[fitted_size()..v_stride-1]` untouched; `!ready()` writes `(0, 1)` without touching `v_out_rows`), and `predict_block*_status()` + `adaptive_tile_cap()` provide cooperative timed cancellation with zero clock reads under `Budget(work)`. `posterior_cov_from_v()` requires whitened vectors from the currently active committed snapshot (invalidated on posterior-changing `fit()`/`reset()`).
- **Constrained, Parallel Batch-BO, Asynchronous Token Ask/Tell, and SA-MOEA/D (`constrained.hpp`, `batch.hpp`, `surrogate_mo.hpp`)**: inequality convention is strictly `g_k(x) <= 0` feasible; constraint and multi-objective output buffers are pre-filled with `NaN` before each user hook call to catch partial writes. `RankGpModel::log_prob_leq()` requires `TargetTransform::standardized` or `bilog_standardized` (throwing `std::logic_error` on `rank_normal`) and uses deterministic saturation on constant/degenerate snapshots (`is_constant_snapshot()`), paired with mixed-plateau exploration (`mixed_plateau_weighting = true`, falling back deterministically to `argmax sum_plateau_sd` / mean finite log-PoF if all candidates saturate to `-inf`) in `ConstrainedBayesOpt` (per-GP snapshot atomicity on cancellation). `BatchBayesOpt` is non-copyable/non-movable, rejects out-of-bounds observations before mutation, and enforces three strictly isolated execution modes (mixing active internal `run()`/`run_parallel()`, legacy ordered sync `ask()`, or asynchronous token `ask_async()` throws `std::logic_error`, except `try_tell()` on genuinely retired/completed/cancelled late replies; idle state permits free warm-start `tell(x, score)` / `tell_batch()` and mode switching). In **legacy sync Ask/Tell**, active slot matching is coordinate-based (`-0.0 == +0.0`); in **V8.0b Asynchronous Token Ask/Tell**, every issued proposal receives a process-local, non-persistent, non-secret monotonic `ProposalToken { batch_id, slot, generation, owner_id }` (overflow-guarded at `UINT64_MAX`) supporting out-of-order `tell(token, score)` (strict: throws `std::invalid_argument` on non-active/foreign/forged tokens with zero mutation), `try_tell(token, score)` (classifies tokens first and safely ignores cancelled/completed/retired late replies even after transitioning to sync `ask()` or internal `run()`, incrementing only `async_stale_ignored`, while still throwing on invalid/forged tokens or non-finite scores), `cancel(token)` / `cancel_all_async()` (with bounded zero-allocation out-of-order LHS retry queue enforcing the inductive invariant `active_lhs + lhs_retry <= max(q, max_in_flight)` without silent drops), busy-point hallucination across all diversity modes (`posterior_schur` exact $(M+B+k)$ Schur conditioning with granular inner checkpoints and $O(C)$ atomic variance commit, `prior_kernel` default with provenance-tracked 3-regime log-space saturation recovery that reconstructs strictly the factors tracked in `cand_pen` without double-counting Schur-conditioned busy points or earlier Schur slots, ranks strictly positive product underflows above exact zero kernel factors `1 - k^2 <= 0`, and uses a regularized `1e-300` floor plateau escape only when all remaining candidates have exact zero factors, `none` deduplication), batch-equivalent async TuRBO trust-region updates every `q` non-LHS completions (leftover partial async TR windows reset ONLY when another protocol actually produces a batch or executes/commits internal work — zero-work no-ops such as `run(Budget(0))`, `run_parallel(Budget(0))`, `ask(k=0)`, or immediately-expired timed calls preserve it, as do pure-async idle periods), final pre-publication deadline check with transactional LHS rollback (zero clock reads under fixed-work), attempt-level anti-starvation fallback (`fallback_next_step_` clears on fallback token emission), and a 1,024-entry FIFO retirement history ring indexed by retirement sequence (O(1) active lookup; exact classification & forgery detection across active + 1,024 most-recently retired tokens; beyond 1,024 retirements, structural monotonicity bounds prevent archive mutation without proving historical tuple issuance). `active_token_coords(tok)` returns a borrowed view valid ONLY while `tok` remains active and no concurrent optimizer call executes (coordinators must copy coordinates into job-owned memory before worker dispatch). `BatchBayesOpt` defaults to `BatchDiversityMode::prior_kernel` and `persistent_worker_pool = true` (lazily spawning `BatchWorkerPool` on first multi-threaded `run_parallel()`, reusing with zero allocations across matching-width slices, releasable early via `shutdown_pool()`; `run()` creates/wakes zero worker threads while leaving any previously spawned pool quiescent). `run_parallel(budget, num_threads)` requires a thread-safe, thread-identity-independent `const` `evaluate()` (bit-exact guarantees apply under identical compilation and floating-point environment, not objectives depending on per-thread history), enforces cooperative wave-level timed deadlines, preserves valid peer slots from failing waves for lossless resume (including `Budget(0)` prefix drain), and commits in strict slot order `0..k-1`. `SurrogateMoeaD` screens via standardized GP LCB anchored at `warped_target_of(ideal_[j])` and normalizes MOEA/D replacement by `(nadir_[j] - ideal_[j])` with Pareto tie-breaking and cooperative deadline checkpoints.
- **Concurrency & `alloc_tracker`**: `const Problem` prevents accidental writes to ordinary shared state, but cannot guard user `mutable` members or unsynchronized globals. In multi-TU binaries, define `#define GA_ALLOC_TRACKER_IMPLEMENTATION` before `#include "ga/alloc_tracker.hpp"` in **exactly one** translation unit (automatically disabled under ThreadSanitizer; zero-allocation proofs come from Release and ASan+UBSan builds).

</details>

<details>
<summary>Migration guide (V3 → V4+)</summary>

- **`Tsp::stats()`**: the reference member `tsp.stats` was replaced by `tsp.stats()` / `const Tsp::stats()` accessors (Rule-of-Zero value semantics).
- **`MaxSat::evaluate()`**: returns the lexicographic `MaxSatCost` struct (minimized by `Engine<MaxSat, Objective::minimize>`) instead of a `double` (use `satisfied_weight()` / `satisfied_weight_int()` for satisfied weight).
- **`ga/alloc_tracker.hpp`**: requires `#define GA_ALLOC_TRACKER_IMPLEMENTATION` in exactly one translation unit to install global `operator new`/`delete` overrides.
- **`Workspace`**: hooks on any problem defining `struct Workspace` must be `const` (legacy problems without `Workspace` remain mutable).
- **`RankGpModel::ready()` vs `fresh()` (V6.1)**: `add_sample()` now preserves the last immutable fitted snapshot for amortized refits; `ready()` returns `true` whenever a valid (possibly slightly stale) snapshot exists, while `fresh()` returns `true` strictly when zero new samples arrived since `fit()`.
- **`PfspConfig::swap_polish` (V6.1)**: default changed from `true` to `false` because adjacent swaps are already a subset of exhaustive 1-job insertion (`--swap` restores the historical adjacent-swap pass).
- **V8.0a surrogate engine defaults & `BatchBayesOpt::run()` overload preference (D03)**: surrogate engine configs now default `ard_refit_interval > 1` (changing default trajectories vs `v7.0.0`), while `RankGpModel` keeps `ard_refit_interval = 1` and `BatchBayesOptConfig::diversity_mode` remains `BatchDiversityMode::prior_kernel` (set `ard_refit_interval = 1` to restore exact V7 ARD frequency while keeping the SIMD `predict_block()` speedup). Additionally, when a `ContinuousProblem` exposes *both* `evaluate() const` and non-`const` `evaluate()`, `BatchBayesOpt::run()` now dispatches through the shared `noinline` `const` entry point `invoke_eval_const()` (preferring the `const` overload to guarantee instruction-level parity with `run_parallel()` on deterministic thread-safe objectives under the same compilation).
- **V8.0b `BatchBayesOpt` non-copyable / non-movable resource ownership (D04)**: `BatchBayesOpt` now deletes copy/move constructors and assignment operators because it owns a persistent `BatchWorkerPool` and a unique per-instance `ProposalToken` `owner_id`. Store `BatchBayesOpt` in-place, in `std::unique_ptr`, or construct via emplace instead of moving by value. Calling `run()` after `run_parallel()` leaves the persistent pool quiescent (creating/waking zero threads); call `shutdown_pool()` to release worker threads immediately.

</details>
