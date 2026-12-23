# libga

A **header-only C++17** optimization library with **no external dependencies**. It covers evolutionary, memetic, constrained, multi-objective, Quality-Diversity and surrogate-assisted (Bayesian) optimization, and ships **11 ready-to-use CLI solvers** and optional **Python bindings**.

- **No allocations in hot loops.** Scratch buffers are allocated once, at construction. This is checked automatically on all 11 CLI solvers.
- **Reproducible.** A fixed seed, work budget and run schedule give the same result. Splitting a run may interrupt local search, and parallel islands depend on thread scheduling ([details](docs/CONTRACTS.md)).
- **Thread-safe by design.** Problem data is immutable (`const Problem`); each engine or thread works in its own private `Workspace`.
- **Verified.** Every pull request and every push to `main` runs 12 Linux CI jobs under `-Werror`, including AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer.

**Contents:** [Quick start](#quick-start) · [Choosing an engine](#choosing-an-engine) · [CLI solvers](#cli-solvers) · [C++ usage](#using-libga-in-c) · [Python](#python-bindings) · [Performance](#performance) · [Testing](#testing-and-verification) · [Documentation](#documentation) · [License](#license)

---

## Quick start

Build and run the tests:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

Try a few CLI solvers:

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

Or install the Python package from source (`pip install .`, see [Python bindings](#python-bindings)).

---

## Choosing an engine

All engines live in `include/ga/`.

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
| Same, with **noisy** measurements (simulation, experiments) | `BayesOpt` with `BayesOptConfig::noisy_observations = true` (V8.3); in parallel, `BatchBayesOpt` with the same option (V9.2, [when it helps](benchmarks/v9_2/README.md)) | [`include/ga/surrogate.hpp`](include/ga/surrogate.hpp), [`include/ga/batch.hpp`](include/ga/batch.hpp) |
| **Parallel** expensive black-box optimization (multi-core / Ask-Tell clusters) | `ga::surrogate::BatchBayesOpt` (`q`-BO) | [`include/ga/batch.hpp`](include/ga/batch.hpp) |
| **Constrained** continuous black-box optimization ($g_k(x) \le 0$) | `ConstrainedBayesOpt` (SCBO) or `ConstrainedLShade` (Deb) | [`include/ga/constrained.hpp`](include/ga/constrained.hpp) |
| Multiple competing objectives (cheap budgets: thousands of evals) | `ga::MoeaD` (MOEA/D-DE) | [`include/ga/moqd.hpp`](include/ga/moqd.hpp) |
| **Expensive** multi-objective optimization (100–300 real evals) | `ga::surrogate::SurrogateMoeaD` (SA-MOEA/D) | [`include/ga/surrogate_mo.hpp`](include/ga/surrogate_mo.hpp) |
| Diverse repertoire of high-performing solutions across a behavior grid | `ga::MapElites` (Quality-Diversity) | [`include/ga/moqd.hpp`](include/ga/moqd.hpp) |

> **Practical rule of thumb for Rank-GP surrogates**: on 150-evaluation benchmarks, total surrogate overhead is roughly **1.1 ms** for `SurrogateSepCmaEs`, **2.1–2.2 ms** for `SurrogateLShade` (amortized refit every 4 evaluations), and **42–44 ms** for `BayesOpt`. Both trace-based break-even estimates and direct wall-clock timed validation (`T = 150 × eval_cost`, calibrated busy-wait objective) show surrogates outperforming non-surrogate baselines across **4/4** benchmarks starting at **100 µs/evaluation** (and on 3/3 tested benchmarks in direct timing even at **10 µs/evaluation**; see [V6.1 Report](docs/REPORT-V6-1.md)).

### When to try the optional search modes

Both modes are **off by default**. Pass a configuration explicitly in C++ or Python.

| Mode | When to try it | When to keep the default |
|---|---|---|
| [Compact SBX](benchmarks/v9_1/generalization/README.md) for surrogate MOEA/D | A small evaluation budget on a rugged problem resembling DTLZ1 or DTLZ3. Compare against mixed DE/SBX on your own objectives. | Unknown problem structure or broad front coverage. Mixed DE/SBX had lower median IGD+ in 19 of 20 tests on six other problems. |
| [Route-pair SWAP*](benchmarks/v9_1/README.md#cvrp-route-pair-swap) for CVRP | Granular search stalls and nearby routes overlap around the depot. Compare route costs at equal wall time. | Short or variable deadlines, or little overlap. Scanning route pairs consumes time that the default spends on granular search. |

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

## CLI solvers

Each executable reads an instance from `stdin` and prints the best solution to `stdout`. With `--json` it also writes diagnostics to `stderr`.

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

## Using libga in C++

libga is header-only. Add `include/` to your include path, or use the CMake target `libga::libga` (alias `libga::ga`). The target brings in C++17 and `Threads::Threads` (needed by `BatchBayesOpt::run_parallel`), and does not leak warning flags to your targets.

With `FetchContent`:

```cmake
include(FetchContent)
FetchContent_Declare(libga
  GIT_REPOSITORY https://github.com/yoch/libga.git
  GIT_TAG        v9.2.0
)
FetchContent_MakeAvailable(libga) # builds header-only target only (apps/tests off by default)
target_link_libraries(my_app PRIVATE libga::libga)
```

`v9.2.0` is the latest release. The C++ library and the Python package share the same version number.

Or install it and use `find_package`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --install build --prefix /usr/local
# Downstream CMakeLists.txt:
#   find_package(libga 9.2 CONFIG REQUIRED)
#   target_link_libraries(my_app PRIVATE libga::libga)
```

### Example 1: expensive continuous optimization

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

### Example 2: custom combinatorial problem

A combinatorial problem needs four methods: `size()`, `initialize()`, `evaluate()`, and either `recombine()` or `crossover()` + `mutate()`.

Put mutable scratch buffers in a nested `struct Workspace`, provide `Workspace make_workspace() const`, and mark the hooks `const`. The engine then gives each island its own `Workspace`, which keeps the problem thread-safe and allocation-free.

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

### Example 3: asynchronous Ask/Tell

[`examples/async_coordinator.cpp`](examples/async_coordinator.cpp) is a complete, CI-tested coordinator for external evaluators with variable latency (simulations, remote workers). It uses `ask_async()` / `try_tell()` with cancellation and a clean shutdown. See [the contracts page](docs/CONTRACTS.md#asynchronous-coordinator-example) for its rules.

---

## Python bindings

The bindings are optional (nanobind ≥ 3.1.0, built with scikit-build-core). The C++ CMake build does not depend on Python.

```sh
pip install .
```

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

# With noisy measurements, set cfg.noisy_observations = True and cfg.max_archive to at least the planned
# number of evaluations, and call opt.refresh_incumbent() after the last tell so that opt.best accounts for it.

# 3. Pure-C++ GIL-released Euclidean TSP (runs concurrently across Python threads)
coords = np.random.default_rng(1).uniform(0.0, 1000.0, size=(200, 2))
tsp = libga.TspSolver(coords, seed=1, islands=3)
tsp.run(libga.Budget.from_seconds(0.25))
print("TSP length:", tsp.best_score, "tour len:", len(tsp.best))

# 4. Global search, then local polishing from its best point
f = lambda x: float(np.sum((x - 0.3) ** 2) + 1000.0 * np.sum(x - 0.3) ** 2)
cma = libga.CovCmaEs(f, [-2.0]*6, [2.0]*6, seed=1)
cma.run(libga.Budget(600))
polisher = libga.PowellPolisher(f, [-2.0]*6, [2.0]*6)
polisher.seed_from(cma.best, cma.best_score)
polisher.run(libga.Budget(2000))
print("CMA-ES:", cma.best_score, "polished:", polisher.best_score)
```

Exposed classes:

- **Continuous and surrogate engines:** `LShade`, `SepCmaEs`, `CovCmaEs`, `PowellPolisher`, `BayesOpt`, `SurrogateLShade`, `SurrogateSepCmaEs`, `ConstrainedLShade`, `ConstrainedBayesOpt`, `BatchBayesOpt` (sync, parallel and async).
- **Multi-objective and Quality-Diversity:** `MoeaD`, `SurrogateMoeaD`, `MapElites`.
- **Combinatorial solvers (pure C++, GIL released):** `TspSolver`, `VrpTwSolver`, `CvrpSolver`, `PfspSolver`, `GcpSolver`, `QapSolver`, `MaxSatSolver` (and `MaxSatSolver.from_maxcut`).

Results are returned as freshly owned NumPy arrays. `Budget.work` is read-only: create a new budget to restart, or use `slice` and `absorb` to share a work limit. `MaxSatSolver.from_maxcut` requires distinct zero-based vertices and finite positive weights; integer inputs that would lose precision raise `ValueError`. For an edgeless `GcpSolver` graph, pass `[]` or an integer array of shape `(0, 2)`. Buffer, conversion and threading rules are in [docs/CONTRACTS.md](docs/CONTRACTS.md#python-bindings).

Combinatorial solvers take `islands=N`. By default the islands run one after the other and fixed-work runs are reproducible. Add `parallel=True` to run one thread per island (`ga::ParallelIslandEngine`): faster on several cores, but **not reproducible**, even with a fixed seed and work budget.

`BrkgaProblem`, `LinkageTree` (GOMEA) and custom problems for `Engine` are C++ only.

---

## Performance

### Against specialised solvers (realistic suite)

Standard instances of realistic size against specialised solvers. Reference run on Apple Silicon with libga at `b902c25` (V9.1). Full tables and method: [benchmarks/realistic](benchmarks/realistic/README.md).

| Track | Competitors | Result for libga |
|---|---|---|
| TSP, TSPLIB 442–13,509 cities, equal time | LKH-3 | **LKH-3 is better**: 11 wins, 14 ties, 54 losses. libga's median stays within 0.28% of the optimum up to ~1,600 cities. It beats LKH-3 on `d1291` (2 s) and on `fl1577`, where LKH-3 is unstable at 2 s. From 2,392 cities on, LKH-3 wins every run. |
| CVRP, CVRPLIB X 147–1,000 customers, equal time | PyVRP 0.14 (ILS), HGS-CVRP | **Both are better**: 20 wins, 1 tie, 39 losses against PyVRP; 17 wins, 6 ties, 37 losses against HGS-CVRP. The gap to PyVRP grows with size (`X-n1001`, 30 s: +2.59% vs +1.41% from the best known solution). |
| Expensive black-box, incl. real gradient-boosting tuning | BoTorch, Optuna GP/TPE, pycma, Nevergrad | BoTorch has the best mean rank (2.25), then libga `SurrogateSepCmaEs` and Optuna GP (3.5). libga's optimizer time is 3–4 orders of magnitude lower than BoTorch's. |
| Constrained design, 150 evaluations | SciPy COBYQA, Optuna TPE | `ConstrainedBayesOpt` is best on spring, vessel and welded beam; Optuna TPE and `ConstrainedLShade` are better on `g08`. |
| Multi-objective | pymoo NSGA-II and MOEA/D | libga leads on median IGD+ and hypervolume in 8 configurations of 4 problems, at 200 and at 10,000 evaluations. On the holdout problems it leads on WFG4 and WFG9; pymoo MOEA/D leads on DTLZ1 and DTLZ3. |

### V9.0 to V9.2 changes

- **CVRP (V9.0):** per-route timestamps, O(1) cumulative loads, an exact SWAP\* lower bound and three new moves. At equal time on `X-n1001-k43` (30 s), the gap to the best known solution drops from 3.36% to 2.57% (25 wins, 4 ties, 6 losses against V8.3 over 6 instances). Against PyVRP, the realistic suite goes from 16 to 20 wins out of 60.
- **TSP (V9.0):** a fixed Held-Karp step schedule and alpha-nearness candidates for every dense instance. Mean gap to the optimum at equal time: `rat783` at 0.5 s 0.40% → 0.22%, `fl1577` at 2 s 0.69% → 0.17%; small loss on `d1291`, mixed on `pr1002`.
- **ConstrainedBayesOpt (V9.0):** local acquisition polish and an exact LogEI.
- **Opt-in modes (V9.1):** compact SBX for surrogate MOEA/D and route-pair SWAP\* for CVRP ([when to try them](#when-to-try-the-optional-search-modes)).
- **Noisy batch optimization (V9.2):** opt-in `noisy_observations` in `BatchBayesOpt`, in C++ and Python. On three noisy functions with batches of 4, it wins 65–96% of the seeds against the default batch mode; it is worse on deterministic objectives.

Reviews and ablations: [V9.0](benchmarks/v9_0/README.md), [V9.1](benchmarks/v9_1/README.md), [V9.2](benchmarks/v9_2/README.md).

### Python bindings against SciPy, Optuna and OR-Tools (V8.1)

Reference run on Apple Silicon (macOS arm64, AppleClang 21, CPython 3.12.16), 10 seeds per cell (5 runs for routing). Full tables: [V8.1 report](docs/REPORT-V8-1.md).

| Problem family | Budget | libga | Best competitor | Result |
|---|---|---|---|---|
| Expensive black-box (Bayesian optimization) | 100 evals | `BayesOpt` | Optuna `GPSampler` | Same quality on `hartmann6` (−3.3099 vs −3.3206), better on `ackley10` (2.4812 vs 2.7765) and `rosenbrock10` (17.07 vs 41.34, **2.4×**). Optimizer overhead **~105–145× lower** (7.4–8.8 ms vs 916–1,269 ms). |
| Derivative-free continuous | 2,000 evals | `LShade`, `SepCmaEs` | SciPy DE / dual annealing, Optuna `CmaEsSampler` | 2.4–2.7 ms: **~5–7.5× faster** than SciPy, **~215–245×** faster than Optuna. `SepCmaEs` and Optuna both reach 0 on `ackley10`; SciPy `dual_annealing` wins on `rosenbrock10` and `rastrigin10`. |
| Constrained engineering | 150 evals | `ConstrainedBayesOpt` | Optuna constrained TPE, SciPy DE | 10/10 feasible on all 4 problems; best on `spring`, `vessel` and `beam` (e.g. `vessel` 6,240 vs 12,954). SciPy DE and `ConstrainedLShade` are best on `g08`. |
| Multi-objective | 150 evals | `SurrogateMoeaD` | Optuna `NSGAIISampler` | Hypervolume **8.1×** higher on `zdt1_6d` (0.3355 vs 0.0414), 5.43 vs 5.16 on `dtlz2_6d`; 6.6 ms vs 15.2 ms. |
| TSP (TSPLIB + uniform 300) | 0.15–0.5 s | `TspSolver` | OR-Tools routing (GLS) | Optimal tour on all 4 TSPLIB instances within 0.15 s; better on 10/10 cells (−0.12% to −5.78%). Deadline overshoot ≤ 0.016 ms vs 0.99 ms. |
| VRPTW (Solomon) | 0.25–0.5 s | `VrpTwSolver` | OR-Tools routing (GLS) | Better on 4/4 cells (−0.83% to −3.35%), all solutions feasible. Deadline overshoot ≤ 0.026 ms vs 40.1 ms. |

The benchmark objectives evaluate in microseconds, so the timing columns measure optimizer overhead. When one evaluation takes seconds, total run time is set by the objective, and quality at a fixed number of evaluations is what matters.

The Python bindings follow the C++ engines exactly: the same points in the same order, with +0.8 to +1.6 µs per evaluation. Four Python threads running `TspSolver` reach a **3.68×** speedup, since the GIL is released. Asynchronous `BatchBayesOpt` completes **2.28×** more evaluations than synchronous batches when worker latency varies.

### Other highlights (C++)

- **TSP:** optimal on 60/60 TSPLIB runs (150–299 cities) within 0.25 s ([V4](docs/REPORT-V4.md)); scales to 15,000 cities with 31.5 MiB of memory.
- **VRPTW:** 5/5 feasible on Solomon 50 and 100 customers (857.6 and 1,519.3).
- **Expensive black-box:** surrogate engines beat plain evolutionary search at 150 evaluations on all 4 benchmarks, and already pay off from 100 µs per evaluation ([V6.1](docs/REPORT-V6-1.md)).
- **Parallel batch BO:** up to **6.95×** speedup with 8 workers (`BatchBayesOpt`, `q = 8`), with the same evaluated points as a single thread.
- **Hard quality-first suite (V8.2/V8.3):** tight-budget, noisy, constrained and structured combinatorial problems where quality matters more than speed ([report](benchmarks/v8_2_hard_quality/REPORT-HARD-QUALITY.md)).

All campaign details, reproduction commands and earlier reports: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Historical reports are frozen and authenticated against their Git commits by `tools/verify_frozen_reports.py`.

---

## Testing and verification

CI runs 12 Linux jobs under `-Werror` on every pull request and every push to `main`:

- **C++ (5 jobs):** GCC Release, Clang Release (AVX2+FMA), Clang Debug, Clang ASan+UBSan, Clang TSan. The GCC job also validates the CLI solvers, tests `cmake --install` + `find_package` and authenticates the frozen reports V4 to V8.1.
- **Report integrity (2 jobs):** 257 tampering mutations of the frozen and live reports, under `python3` and `python3 -O`.
- **Python (5 jobs):** Python 3.10, 3.12 and 3.13 (sdist + wheel round-trip and `pytest`), a minimum-nanobind build and a UBSan build.

An optional macOS AppleClang job can be started manually.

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

## Repository layout

```text
include/
  ga/           Header-only generic engines (core, real, linkage, moqd, surrogate, constrained, batch, surrogate_mo, alloc_tracker)
  problems/     Combinatorial & continuous problem adapters (tsp, cvrp, vrptw, pfsp, gcp, maxsat, qap, ranking, assignment)
python/         Opt-in nanobind C++17 Python bindings, CMakeLists.txt, libga package, and pytest suite
apps/           11 CLI executables
examples/       Self-contained compiled usage examples (e.g., async_coordinator.cpp)
tests/          C++ suites (correctness, audit oracles, multi-TU), CLI validator, and integrity mutation tests
benchmarks/     Frozen corpora, evaluation/reporting scripts, V1–V9.2 artifacts, and the realistic comparison suite
docs/           Detailed benchmark reports (V1–V8.1)
tools/          Single-file C++ bundle export & frozen historical report authenticator
codingame/      Historical single-file TSP exports
```

---

## Documentation

- [docs/CONTRACTS.md](docs/CONTRACTS.md): exact guarantees of each engine, known limits and the migration guide.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): all benchmark results and how to reproduce them.
- [benchmarks/v8_2_hard_quality/](benchmarks/v8_2_hard_quality/README.md): the hard, quality-first benchmark suite.
- [benchmarks/realistic/](benchmarks/realistic/README.md): comparison against specialised solvers (LKH-3, PyVRP, BoTorch, pymoo, …).
- [benchmarks/v9_0/](benchmarks/v9_0/README.md) and [benchmarks/v9_1/](benchmarks/v9_1/README.md): reviews and ablations of the V9 changes.
- [benchmarks/v9_2/](benchmarks/v9_2/README.md): noisy observations in `BatchBayesOpt`, benchmark and ablation.
- `docs/REPORT-*.md`: one detailed report per version (V1 to V8.1).

---

## License

Copyright (C) 2026 Yoch Melka. libga is distributed under the [GNU General Public License v3.0](LICENSE) (`GPL-3.0-only`).

libga is header-only: a program that includes its headers and is distributed to others must be released under GPL-compatible terms, with its source code.
