# V3 Optimization: Genetic Engine, Held-Karp Candidates, Lin-Kernighan, and Crowding

The baseline is V2 (commit `d23b902` of `libga`, derived from commit `da2e4d2` of `yoch/archives-simulations-optimisation`).

User feedback on CodinGame (27 tests, 5 s wall-clock budget): **203,006 for V2 → 201,404 for pre-review V3 (`three_opt=20, lk_depth=5`) → 201,387 then 201,382 for V3.1** (across two consecutive runs), matching the known best leaderboard score (**201,382**, **1,624 points gained** over V2; provenance: `benchmarks/v3/codingame-feedback.json`). These online scores were reported by the user; the independent measurements below are local.

On the paired final corpus (8 instances of 150–300 cities, 3 seeds, 4.8 s per trial), V3 produces tours **0.050% shorter on average** than V2 across 24 pairs: **9 wins, 15 ties, and 0 regressions** (descriptive 95% hierarchical bootstrap interval: **[0.009, 0.098]%**). V3 achieves the **exact same tour length across all 3 seeds on 8/8 instances** (vs 3/8 for V2). Maximum external wall time for V3 is **4.8095 s** (0 trials over 5 s), with **zero allocations inside the hot loop** across all 48 trials.

On **12 official TSPLIB instances** (`EUC_2D`, 150–299 cities, 5 seeds = 60 independent trials):

- At **0.25 s**: V3 reaches the published exact optimum on **60/60 trials (mean gap 0.0000%)**, versus **29/60 (mean gap 0.1106%)** for V2.
- At **1.0 s**: V3 reaches the published exact optimum on **60/60 trials (mean gap 0.0000%)**, versus **50/60 (mean gap 0.0407%)** for V2.

## Selected Changes

### Generic Engine (`include/ga/core.hpp`)

- **Division-free SplitMix64**: unbiased bounded sampling via Lemire’s method (`__uint128_t` when available, portable fallback otherwise).
- **Eliminated double `evaluate()`** in `polish()` for problems without an `improve()` hook (purely genetic problems such as `Assignment` and `RealProblem`).
- **Fast equality and optimized diversity**: optional stateless `same(a, b)` hook detected at compile time (`O(1)` average for canonicalized TSP tours), single-pass distance computation in `insert()`, O(P) diversity ranking, `infinity` bounds without capping at 2, and no `distances_` matrix allocation when `!diversity || crowding`.
- **Lower-overhead monotonic clock**: check `steady_clock::now()` every 1,024 ticks instead of 64, with strict validation of the `seconds` parameter.
- **Deterministic crowding (`config.crowding`)**: Nagata–Kobayashi shuffled pairing where an offspring replaces its parent `a` if better, preserving lineage diversity naturally.
- **Fixed partial renewal (`renewal`) and initialization resume**: the `count_/4` worst distinct slots are renewed without overwriting one another, and `initialize()` resumes cleanly if an earlier call was interrupted by the budget.

### TSP Solver (`include/problems/tsp.hpp`)

- **Held-Karp α-nearness candidates (Helsgaun)**: exact 1-tree subgradient ascent followed by exact α(i, j) computation via MST BFS (strict weak ordering after thresholding numerical noise).
- **Accelerated 2-opt and Or-opt(1..3)**: L1-friendly `{city, dist}` candidate lists, exact sorted-distance early `break`, shorter-arc reversal (`flip_arc`), single `dont_` bitmask, and incremental don’t-look bits after EAX/kick (`incremental_dlb`, with periodic full passes and reset on each run).
- **Unified sequential Lin-Kernighan (`sequential_kopt`, default depth 4) + non-sequential 4-opt**: general O(k) `try_apply_kopt` kernel verifying Hamiltonian connectivity before writing, filtering of edges already in the tour at each step, L1-resident `TourAdj`, and improving non-sequential double-bridge (`nonseq_four_opt`).
- **Enhanced EAX and O(n·k) repair**: smallest-component merging over nearest neighbors with small-to-large relabeling (~10× faster), full AB-cycle decomposition, 2-cycle delta tournament (EAX-1AB) + EAX-Rand.
- **Uniform double-bridge perturbation**: exact stars-and-bars sampling (Floyd’s algorithm, O(1)) combined with localized kicks.
- **Default V3 TSP profile**: `population = 56`, `crowding = true`, `renewal = true`, `stagnation = 450`, `neighbours = 24`, `relocation = true`, `three_opt = 0` (subsumed by the unified LK pass), `lk_depth = 4`, `nonseq_four_opt = true`, `alpha_candidates = true`, `mutation = 0.30`.

## Low-Level and Pure-Engine Performance

Compiler: `Apple clang version 21.0.0 (clang-2100.4.1.1)` on `macOS-27.2.1-arm64-arm-64bit-Mach-O`. Both versions (V2 and V3) are compiled with the same fixed `benchmarks/operations.cpp` (identical fixed random tours independent of `initialize()`).

| Operation | V2 | V3 | Speedup | Loop allocations |
|---|---:|---:|---:|---:|
| `evaluate-300` | 7,846,960 ops/s | 7,510,660 ops/s | **0.96×** | 0 |
| `two-opt-delta` | 309,927,000 ops/s | 585,128,000 ops/s | **1.89×** | 0 |
| `ox-300` | 892,354 ops/s | 1,538,270 ops/s | **1.72×** | 0 |
| `eax-300-with-repair` | 6,503 ops/s | 58,117 ops/s | **8.94×** | 0 |
| `local-search-300` | 658 ops/s | 3,053 ops/s | **4.64×** | 0 |
| `assignment` pb2 (500k work, median / 5) | 0.2424 s | 0.0630 s | **3.85×** | 0 |

Note: `local-search-300` in V3 includes 2-opt, Or-opt(1..3), sequential 3/4-opt LK, and non-sequential 4-opt (vs 2-opt, 1-city Or-opt, and width-8 3-opt in V2) on the exact same random 300-city tour.

## Paired Final Measurements: V2 vs V3 (4.8 s)

Frozen corpus `benchmarks/v2/data/final-*`, seeds 1801, 1802, and 1803 (48 independent trials).

| Instance | V2 mean | V3 mean | V3 std dev | Paired mean gain (%) |
|---|---:|---:|---:|---:|
| final-0-uniform-200 | 110342.569 | 110185.739 | 0.000 | +0.1420 |
| final-1-uniform-300 | 130342.580 | 130239.822 | 0.000 | +0.0788 |
| final-2-clustered-200 | 62942.459 | 62942.459 | 0.000 | +0.0000 |
| final-3-clustered-300 | 62195.714 | 62192.199 | 0.000 | +0.0057 |
| final-4-annulus-150 | 77218.388 | 77218.388 | 0.000 | +0.0000 |
| final-5-annulus-300 | 107483.069 | 107455.841 | 0.000 | +0.0253 |
| final-6-grid-250 | 117028.457 | 116859.205 | 0.000 | +0.1446 |
| final-7-line-300 | 20101.771 | 20101.771 | 0.000 | +0.0000 |

Individual regressions (same instance and same seed): **none** (0 out of 24 pairs).

## Ground Truth: 12 Official TSPLIB Instances (Published Exact Optima)

Rounded `EUC_2D` distances (`--integer`), 5 seeds (4101–4105) per instance. Compressed `.tsp.gz` archives and SHA-256 digests are stored under `benchmarks/data/` and `benchmarks/v3/tsplib/` (`benchmarks/v3/tsplib-manifest.json`).

| Instance | Cities | Optimum | V2 @ 0.25 s (gap / exact) | V3 @ 0.25 s (gap / exact) | V2 @ 1.0 s (gap / exact) | V3 @ 1.0 s (gap / exact) |
|---|---:|---:|---:|---:|---:|---:|
| ch150 | 150 | 6528 | 0.2574% (1/5) | **0.0000% (5/5)** | 0.0000% (5/5) | **0.0000% (5/5)** |
| rat195 | 195 | 2323 | 0.2841% (0/5) | **0.0000% (5/5)** | 0.2152% (0/5) | **0.0000% (5/5)** |
| d198 | 198 | 15780 | 0.0038% (2/5) | **0.0000% (5/5)** | 0.0013% (4/5) | **0.0000% (5/5)** |
| kroA200 | 200 | 29368 | 0.0000% (5/5) | **0.0000% (5/5)** | 0.0000% (5/5) | **0.0000% (5/5)** |
| kroB200 | 200 | 29437 | 0.0088% (1/5) | **0.0000% (5/5)** | 0.0000% (5/5) | **0.0000% (5/5)** |
| tsp225 | 225 | 3916 | 0.0766% (4/5) | **0.0000% (5/5)** | 0.0000% (5/5) | **0.0000% (5/5)** |
| ts225 | 225 | 126643 | 0.0000% (5/5) | **0.0000% (5/5)** | 0.0000% (5/5) | **0.0000% (5/5)** |
| pr226 | 226 | 80369 | 0.0306% (2/5) | **0.0000% (5/5)** | 0.0000% (5/5) | **0.0000% (5/5)** |
| gil262 | 262 | 2378 | 0.2860% (0/5) | **0.0000% (5/5)** | 0.0336% (3/5) | **0.0000% (5/5)** |
| pr264 | 264 | 49135 | 0.0000% (5/5) | **0.0000% (5/5)** | 0.0000% (5/5) | **0.0000% (5/5)** |
| a280 | 280 | 2579 | 0.3024% (3/5) | **0.0000% (5/5)** | 0.2171% (4/5) | **0.0000% (5/5)** |
| pr299 | 299 | 48191 | 0.0780% (1/5) | **0.0000% (5/5)** | 0.0212% (4/5) | **0.0000% (5/5)** |
| **Total / mean** | 150–299 | — | 0.1106% (29/60) | **0.0000% (60/60)** | 0.0407% (50/60) | **0.0000% (60/60)** |

## Validation and Files

- C++ tests (`tests/test.cpp`): EAX/OX/repair properties, 3-opt (4 reconnection types), LK 3/4/5-opt, non-sequential 4-opt, `same()`, engine with diversity and crowding (including initialization resume and distances > 2), exact optima on small sizes, degenerate/extreme cases, budget interruptions, and assignment.
- AddressSanitizer + UndefinedBehaviorSanitizer (`GA_SANITIZE=ON`): `benchmarks/v3/sanitizers.txt` (100% passed).
- Strict reproducibility across 10 fresh processes (`--seed 611 --work 10000000` on `final-uniform-300.txt`): identical tour and non-timing counters, length **13144.489** (vs 13454.354 in V2), SHA-256 `ac2a7054f381ee575d2289ebe1b6a8bf566995fd759ed845317a4ef66c6746bf`, 0 loop allocations.
- Standalone single-file export generated by `tools/export_codingame.py`: [travelling_salesman.cpp](../codingame/travelling_salesman.cpp) (frozen V3.1 snapshot: [travelling_salesman_v3.cpp](../codingame/travelling_salesman_v3.cpp), **77,316 bytes**, under the 100 KB limit), compiled with `-std=c++17 -O3 -Wall -Wextra -Wpedantic` with zero diagnostics; verified on 300 cities (`benchmarks/v3/standalone.json`, length 130239.822 in 4.8039 s).
- Previous standalone snapshots preserved: [travelling_salesman_v2.cpp](../codingame/travelling_salesman_v2.cpp) and [travelling_salesman_v1.cpp](../codingame/versions/travelling_salesman_v1.cpp).

## Reproduce

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
python3 tools/export_codingame.py
c++ -std=c++17 -O3 -Wall -Wextra -Wpedantic codingame/travelling_salesman.cpp -o travelling-salesman
python3 tests/validate.py --build build --standalone ./travelling-salesman --output build/validation.json
python3 benchmarks/v3/compare.py --baseline /path/to/v2/build/tsp --candidate build/tsp --output benchmarks/v3/results/reproduction.jsonl
python3 benchmarks/v3/tsplib_eval.py --baseline /path/to/v2/build/tsp --candidate build/tsp --seconds 0.25 --output benchmarks/v3/results/tsplib-repro.jsonl
```

This report regenerates from recorded traces via `python3 benchmarks/v3/report.py`. Earlier campaigns remain in [REPORT-V2.md](REPORT-V2.md) and [REPORT.md](REPORT.md).
