# TSP V2: 3-opt Local Search and Parent Selection

The baseline is V1 from commit `a457f692130f07ea0c69fe9352d46dfbbc62e5d2` (in `yoch/archives-simulations-optimisation`). User feedback reported on October 11, 2026: **203,182 for V1, 203,006 for V2**, a gain of **176 points (0.0866%)**. The top leaderboard score reported was **201,382**, leaving **1,624 points (0.8000% of the V2 score)** to close. That known best score is not a proven optimum. These online scores were reported by the user; the independent measurements below are local. Provenance is archived in `benchmarks/v2/codingame-feedback.json`.

V2 produces tours **0.166% shorter on average** than V1 across 24 paired trials: **13 wins, 8 ties, and 3 regressions**. Both versions run with a 4.8 s budget. Maximum external wall time for V2 is **4.8117 s**; none of the 48 trials exceeded five seconds. Every tour was verified independently and hot loops remain allocation-free.

Descriptive 95% hierarchical bootstrap interval: **[0.015, 0.358]%**, resampling the eight instances first and then their three seeds. The gain is modest and geometry-dependent. This average percentage does not directly predict online leaderboard scores on a different corpus.

## Selected Changes

- Once 2-opt and single-city relocation are exhausted, search the four genuine 3-opt reconnections for symmetric TSP. Two neighbor lists of size 8 bound candidate trials; only improving moves are applied, after which 2-opt resumes.
- Length deltas use the six endpoints of the three broken edges; the affected segment is rewritten only when a move is accepted. Existing scratch buffers are reused, with periodic budget checks inside the search.
- Parent selection compares four tournament candidates instead of two. This remains a generic configurable parameter; the reusable engine keeps tournament size 2 by default while the TSP profile requests 4.
- Population 24, 24 general neighbors, EAX, mutation 0.5, active diversity, and disabled renewal remain the TSP defaults.

`--three-opt 0` disables 3-opt; `--three-opt 8` and `--tournament 4` reproduce the new defaults. These CLI flags exist only in the development executable; the standalone export hardcodes parameters and produces silent stdout.

## Independent Final Measurements

Coordinates, datasets, and checksums live under `benchmarks/v2`. Eight unseen instances from 150 to 300 cities are evaluated with seeds 1801, 1802, and 1803. Parameters were frozen before running these 48 trials. Each paired trial runs on the same physical core; two workers occupy cores 1 and 2. Every solver runs single-threaded.

| Instance | V1 mean | V2 mean | Paired mean gain (%) |
|---|---:|---:|---:|
| final-0-uniform-200 | 110264.154 | 110350.879 | -0.0787 |
| final-1-uniform-300 | 130553.233 | 130450.687 | 0.0785 |
| final-2-clustered-200 | 62945.345 | 62942.459 | 0.0046 |
| final-3-clustered-300 | 62262.826 | 62214.373 | 0.0778 |
| final-4-annulus-150 | 77757.413 | 77218.388 | 0.6932 |
| final-5-annulus-300 | 107994.616 | 107543.117 | 0.4172 |
| final-6-grid-250 | 117467.557 | 117310.200 | 0.1339 |
| final-7-line-300 | 20101.771 | 20101.771 | 0.0000 |

Individual regressions:

| Instance | Seed | V1 | V2 | Excess (%) |
|---|---:|---:|---:|---:|
| final-0-uniform-200 | 1801 | 110185.739 | 110445.914 | 0.2361 |
| final-1-uniform-300 | 1802 | 130442.785 | 130506.556 | 0.0489 |
| final-3-clustered-300 | 1802 | 62248.126 | 62255.480 | 0.0118 |

## Tuning and Rejected Alternatives

The 96 tuning trials use six separate 300-city instances. Final validation remained strictly disjoint. Wider 3-opt searches, lower mutation rates, and MST-augmented neighbor lists were not retained. Per-trial logs are archived in `benchmarks/v2/results`; not all experimental configurations are exposed in production code.

| Phase | Reference | Variant | Pairs | Variant gain (%) |
|---|---|---|---:|---:|
| screen | v1 | three8 | 6 | 0.2363 |
| screen | v1 | three16 | 6 | -0.2242 |
| full-screen | v1 | three8 | 6 | 0.2418 |
| full-screen | v1 | three8m05 | 6 | 0.0634 |
| full-screen | v1 | three8p8 | 6 | 0.2195 |
| mst-screen | v1 | mst | 6 | -0.1318 |
| mst-screen | v1 | mst3 | 6 | 0.0436 |
| selection-screen | three8 | three8t4 | 6 | 0.0687 |
| selection-screen | three8 | three8t8 | 6 | 0.0521 |
| confirm | three8 | three8t4 | 6 | 0.0578 |

`three8/16`: 3-opt with 8/16 neighbors; `m05`: mutation 0.05; `p8`: population 8; `t4/t8`: tournament size 4/8; `mst`: MST-augmented neighbors; `mst3`: MST-augmented neighbors with 3-opt. Initial screening ran for 0.8 s, neighbor screening for 1.2 s, and all other phases for 4.8 s. Confirmation on a second seed confirmed the average gain of tournament size 4.

## Validation and Files

- C++ tests: permutations, elite tracking, scoring, exact optima on small sizes, duplicates, identical coordinates, budget interruptions, and the assignment objective. An additional 1,155 3-opt trials explicitly cover all four reconnection types and check move deltas against full tour costs.
- AddressSanitizer, UndefinedBehaviorSanitizer, and LeakSanitizer pass: `benchmarks/v2/sanitizers.txt`.
- Ten fresh processes with seed 611 and a 10,000,000 work-unit budget produce the exact same tour and non-timing counters: SHA-256 `56d2fc43436784208dee484a7d6326b4028c87ae46c48d8c7a5fedca87d8c4fa`. Wall-clock stopping does not guarantee trace identity.
- The standalone export compiles cleanly with GCC 12 and Clang; both standalone binaries were verified on 300 cities with valid output and zero diagnostics. Measurements are recorded in `benchmarks/v2/standalone.json`.
- New standalone export: [travelling_salesman_v2.cpp](../codingame/travelling_salesman_v2.cpp). Previous version: [travelling_salesman_v1.cpp](../codingame/versions/travelling_salesman_v1.cpp).

## Reproduce

Build V1 from the reference commit in a separate checkout of `yoch/archives-simulations-optimisation`, and V2 from this repository. The comparison script requires the two development executables (with `--json`), not the standalone exports.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
python3 tools/export_codingame.py
python3 benchmarks/v2/prepare.py
python3 benchmarks/v2/compare.py --baseline /path/to/v1/build/tsp --candidate build/tsp --output benchmarks/v2/results/reproduction.jsonl
```

The full comparison takes about four minutes sequentially. This report regenerates via `python3 benchmarks/v2/report.py` from the archived final traces; `summary.json` holds the aggregate metrics. Source and binary checksums are in `provenance.json`. Historical results from the first campaign remain in [REPORT.md](REPORT.md).
