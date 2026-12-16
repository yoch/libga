# libga

A **header-only C++17** library for evolutionary, memetic, multi-objective, Quality-Diversity, and surrogate-assisted optimization — with **zero external dependencies** and **10 ready-to-use CLI solvers**.

Built for problems where speed, reproducibility, and numerical reliability matter:

- **Zero dependencies, zero hot-loop allocations** — all scratch buffers are preallocated once at construction (automatically verified across all 10 CLI executables).
- **Deterministic and resumable** — identical seed + work budget produces bit-identical trajectories, even when split across multiple `run()` calls.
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
```

---

## Choosing an Engine

`libga` provides a unified family of optimizers under `include/ga/`:

| Use case | Recommended engine | Header |
|---|---|---|
| Custom combinatorial problem (permutations, routing, graphs, assignments) with local search | `ga::Engine` or `ga::IslandEngine` | [`include/ga/core.hpp`](include/ga/core.hpp) |
| Discrete variables with strong epistatic interactions (linkage blocks, MAX-SAT) | `ga::linkage::LinkageTree` (GOMEA) | [`include/ga/linkage.hpp`](include/ga/linkage.hpp) |
| Fast continuous black-box optimization (thousands of cheap evaluations) | `ga::real::LShade` or `ga::real::SepCmaEs` | [`include/ga/real.hpp`](include/ga/real.hpp) |
| Combinatorial optimization via a `[0, 1]^n` random-key decoder | `ga::real::BrkgaProblem` (+ `ga::Engine`) | [`include/ga/real.hpp`](include/ga/real.hpp) |
| **Expensive** continuous black-box functions (tight budgets: 50–500 real evaluations) | `SurrogateSepCmaEs`, `SurrogateLShade`, or `BayesOpt` | [`include/ga/surrogate.hpp`](include/ga/surrogate.hpp) |
| Multiple competing objectives (Pareto front approximation) | `ga::MoeaD` (MOEA/D-DE) | [`include/ga/moqd.hpp`](include/ga/moqd.hpp) |
| Diverse repertoire of high-performing solutions across a behavior grid | `ga::MapElites` (Quality-Diversity) | [`include/ga/moqd.hpp`](include/ga/moqd.hpp) |

> **Practical rule of thumb for Rank-GP surrogates**: on 150-evaluation benchmarks, total surrogate overhead is roughly **1 ms** for `SurrogateSepCmaEs` (breaks even around ~10 µs/eval), **5–6 ms** for `SurrogateLShade` (~50–100 µs/eval), and **42–46 ms** for `BayesOpt` (~0.5–1 ms/eval).

---

## Included CLI Solvers

Each executable reads a standard instance from `stdin`, prints the best solution to `stdout`, and (when `--json` is passed) emits structured diagnostics to `stderr`.

| Binary | Problem | Core method | Example command |
|---|---|---|---|
| `tsp` | Euclidean TSP (up to **15,000 cities**) | UCB1-guided EAX + GPX2 + Lin-Kernighan; sparse spatial grid above 2,000 cities | `./build/tsp --islands 3 --work 10000000 --seed 611 --json < benchmarks/data/final-uniform-300.txt` |
| `cvrp` | Capacitated Vehicle Routing | Exact Split + SREX/OX + Top-3 SWAP\* & 2-opt\* | `./build/cvrp --integer --work 1500000 --seed 1 --json < benchmarks/data/cvrp-50.txt` |
| `vrptw` | Vehicle Routing with Time Windows (Solomon) | Exact capacity-feasible Split + $O(1)$ Time-Warp monoid + SREX; 106-bit independent feasibility verifier | `./build/vrptw --work 50000 --seed 1 --json < benchmarks/data/vrptw-solomon50.txt` |
| `pfsp` | Permutation Flowshop Scheduling | NEH + exact Taillard $O(L \cdot m)$ acceleration + SJOX + Iterated Greedy | `./build/pfsp --work 20000 --seed 1 --json < benchmarks/data/pfsp-50x10.txt` |
| `gcp` | Simple Graph Coloring (DIMACS) | Hybrid GPX + TabuCol + permutation-invariant color canonicalization | `./build/gcp --work 10000 --seed 1 --json < benchmarks/data/gcp-120-k10.col` |
| `maxsat` | Partial Weighted MAX-SAT (classic & 2022+ WCNF) | Hard-clause priority, Partition Crossover (PX) + BMS local search | `./build/maxsat --work 150000 --seed 1 --json < benchmarks/data/maxsat-60.wcnf` |
| `qap` | Quadratic Assignment Problem (QAPLIB) | Generalized $O(1)$ Taillard delta (symmetric & asymmetric) + Robust Tabu + Path Relinking | `./build/qap --work 800000 --seed 1 --json < benchmarks/data/qap-20.txt` |
| `ranking` | Non-differentiable Ranking Calibration (NDCG@k) | Fair equal-budget comparison across 6 engines (`lshade`, `sepcma`, `brkga`, `bo`, `sa-lshade`, `sa-sepcma`) | `./build/ranking --solver bo --work 200 --seed 1 --json < benchmarks/data/ranking-bm25f-50q.txt` |
| `surrogate` | Expensive Black-Box Calibration (4 benchmarks + `--stdin` RK4) | Compares `bo`, `sa-lshade`, `sa-sepcma`, `lshade`, `sepcma` | `./build/surrogate --benchmark hartmann6 --solver bo --work 150 --seed 1 --json` |
| `assignment` | Historical Linear Assignment Problem | Permutation GA (`const`-safe with `Workspace`) | `./build/assignment 200000 291 < benchmarks/data/assignment-pb2.txt` |

<details>
<summary>Advanced CLI options for <code>tsp</code></summary>

`--seconds` (default `4.8`), `--work`, `--seed`, `--integer` (`EUC_2D` rounding), `--json`, `--mode historical|local|ga`, `--islands` (default `1`), `--migration-work`, `--crossover hybrid|eax|gpx2|ox|none` (`hybrid`), `--brood` (`2`), `--no-block2`, `--population` (`48`), `--neighbours` (`24`), `--mutation` (`0.30`), `--stagnation` (`360`), `--three-opt` (`0`), `--lk-depth` (`4`, range `0..7`), `--no-nonseq`, `--no-alpha`, `--alpha`, `--no-inc-dlb`, `--tournament`, `--crowding`, `--diversity`, `--renewal`, `--no-relocation`.

</details>

---

## Using `libga` in Your C++ Project

Add `include/` to your include path and compile with `-std=c++17`. No library linking required.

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

---

## Performance Highlights

Full reproducible benchmark campaigns and integrity reports live in `docs/`:

- **Large-scale TSP (up to 15,000 cities)**: the sparse spatial-grid mode uses **26.2 MB RSS** at 15,000 cities (less than the 35.6 MB dense matrix at 2,000 cities) while improving on multi-start Lin-Kernighan by **+1.29%** at 2,500 cities and **+0.71%** at 4,000 cities.
- **VRPTW (Solomon)**: **5/5 feasible solutions** on `solomon50` (**+9.44%** over no-LS) and `solomon100` (**+24.96%**, best 1,517.8).
- **Graph Coloring (GCP)**: **5/5 zero-conflict colorings** on `gcp-120-k10`, and **1.2** average conflicts on `gcp-dsjc140-k18` vs. 5.8 for TabuCol alone.
- **Expensive black-box optimization (150 real evaluations)**: on coupled-oscillator inverse identification (`oscillator8`), `sa-lshade` reaches **`7.02e-5` MSE** vs. `8.85e-4` for `lshade` (**12× lower error**); on `rosenbrock10`, `sa-sepcma` reaches **42.1** vs. 318 for `lshade`.
- **BM25F Ranking calibration (exact 200 real evaluations)**: `bo` (**0.9074**) and `sa-sepcma` (**0.9050**) outperform `sepcma` (0.8771), `lshade` (0.8586), and `brkga` (0.8046), with confirmed generalization on held-out queries.

Detailed campaign reports: [V5+V6](docs/REPORT-V5-V6.md) · [V4](docs/REPORT-V4.md) · [V3](docs/REPORT-V3.md) · [V2](docs/REPORT-V2.md) · [V1](docs/REPORT.md).

---

## Testing, Sanitizers, and Verification

CI runs 6 configurations on every commit under `-Werror`: Linux GCC Release, Linux Clang Release, Linux Clang Debug (assertions active), Linux Clang ASan+UBSan (fail-fast), Linux Clang TSan (fail-fast), and macOS AppleClang Release.

```sh
# 1. Fail-fast AddressSanitizer + UndefinedBehaviorSanitizer build
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DGA_SANITIZE=ON
cmake --build build-san -j4
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  ctest --test-dir build-san --output-on-failure

# 2. Report & witness integrity checks (headers, apps, tests, corpora, 130 recomputed witnesses)
python3 -O benchmarks/v6/report.py --check
python3 -O benchmarks/v4/report.py --frozen --verify-git-ref --check
python3 -O tests/test_report_integrity.py   # 43 tampering mutations rejected
```

---

## Repository Layout

```text
include/
  ga/           Header-only generic engines (core, real, linkage, moqd, surrogate, alloc_tracker)
  problems/     Combinatorial & continuous problem adapters (tsp, cvrp, vrptw, pfsp, gcp, maxsat, qap, ranking, assignment)
apps/           10 CLI executables
tests/          C++ suites (correctness, audit oracles, multi-TU), CLI validator, and integrity mutation tests
benchmarks/     Frozen corpora, evaluation/reporting scripts, and V1–V6 artifacts
docs/           Detailed benchmark reports (V1–V6)
tools/          Single-file C++ bundle export script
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
- **GCP**: restricted to simple graphs (self-loops `u == v` and truncated edge lists are rejected).
- **Sparse TSP**: the spatial grid runs in $O(N \cdot k)$ expected time on regular point distributions, but degrades to quadratic in degenerate worst cases (e.g., $N - 1$ clustered points plus one distant outlier).
- **Concurrency & `alloc_tracker`**: `const Problem` prevents accidental writes to ordinary shared state, but cannot guard user `mutable` members or unsynchronized globals. In multi-TU binaries, define `#define GA_ALLOC_TRACKER_IMPLEMENTATION` before `#include "ga/alloc_tracker.hpp"` in **exactly one** translation unit (automatically disabled under ThreadSanitizer; zero-allocation proofs come from Release and ASan+UBSan builds).

</details>

<details>
<summary>Migration guide (V3 → V4+)</summary>

- **`Tsp::stats()`**: the reference member `tsp.stats` was replaced by `tsp.stats()` / `const Tsp::stats()` accessors (Rule-of-Zero value semantics).
- **`MaxSat::evaluate()`**: returns the lexicographic `MaxSatCost` struct (minimized by `Engine<MaxSat, Objective::minimize>`) instead of a `double` (use `satisfied_weight()` / `satisfied_weight_int()` for satisfied weight).
- **`ga/alloc_tracker.hpp`**: requires `#define GA_ALLOC_TRACKER_IMPLEMENTATION` in exactly one translation unit to install global `operator new`/`delete` overrides.
- **`Workspace`**: hooks on any problem defining `struct Workspace` must be `const` (legacy problems without `Workspace` remain mutable).

</details>
