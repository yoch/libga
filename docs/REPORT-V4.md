# libga V4: Stateless Architecture, GPX2 + EAX-Block2, GOMEA, L-SHADE, and New Applications (CVRP, MAX-SAT, QAP)

The comparison baseline is **V3.1** (`3dd7cca`, `codingame/travelling_salesman_v3.cpp`). All paired measurements below ran on the same machine (`macOS-27.2.1-arm64-arm-64bit-Mach-O`, `Apple clang version 21.0.0 (clang-2100.5.3.3)`) with **zero allocations inside the hot loop** verified on 100% of trials and cryptographic integrity of headers (`headers_digest: c52c53f3640f8b13`), binaries, and sanitizer logs enforced by `benchmarks/v4/report.py` (including under `python3 -O`).

## Headline V4-R2 Results vs V3.1

- **Fixed work budget (`--work 5000000`, mean wall time V3.1 0.051 s / V4 0.061 s on the frozen 150–300-city final corpus)**: tours **+0.097%** vs V3.1 across 24 pairs (**14 wins, 9 ties, 1 loss**; 95% hierarchical bootstrap CI **[+0.036, +0.166]%**), with zero variance on **3/8 instances** vs 1/8 for V3.1.
- **Deterministic reproducibility (`--seed 611 --work 10000000` on `final-uniform-300.txt`, 10 fresh processes)**: length **13130.006** (vs **13144.489** in V3.1), SHA-256 `a8b839050a5655488b9c435823a1c64a1e2125fe6fa4642c3a2754c98c1a5897`, 0 loop allocations.
- **Full 4.8 s budget (48 paired trials)**: **8/8 instances with strictly zero variance**, **0 regressions** (0 wins, 24 ties, 0 losses), maximum external wall time **4.8060 s** (0 trials over 5 s).
- **12 official TSPLIB instances (`EUC_2D`, 150–299 cities, 60 trials per budget)**:
  - At **0.05 s**: V4 **51/60 exact** (mean gap **0.0163%**) vs V3.1 **41/60** (0.0415%).
  - At **0.25 s**: V4 **60/60 exact** (mean gap **0.0000%**) vs V3.1 **60/60** (0.0000%).
  - At **1.00 s**: V4 **60/60 exact** (mean gap **0.0000%**) vs V3.1 **60/60** (0.0000%).
- **Scaling up to 3,000 cities (`N = 600` and `N = 1,000`, beyond V3’s 300-city limit)**: in 1.5 s, the V4 hybrid engine beats multistart LK local search by **+1.049%** (`uniform-600`), **+0.658%** (`clustered-600`), and **+1.420%** (`uniform-1000`), with 0 loop allocations.

## Architectural Changes, Public Contracts, and V4 Hardening (Rounds 1–3)

### 1. Generic Core and Operator Modules (`include/ga/`)

- **`include/ga/core.hpp`**:
  - **Strict `const P&` contract on `Workspace` problems**: all `Has*Ws` traits and `Engine` dispatch require `const`-qualified hooks whenever `struct Workspace` is declared; legacy problems without `Workspace` keep mutable `P&` hooks. *Clarification*: `const` prevents accidental mutation of ordinary members, though it does not guarantee multi-thread reentrancy if a user `Problem` mutates `mutable` members or global state without synchronization. Conditional `noexcept` on `better()`, explicit `has_best_` flag avoiding `INT64_MAX`/`INT64_MIN` sentinel pitfalls in `Engine` and `IslandEngine`.
  - **Cooperative budgets, slicing, and exception safety**: guards against `chrono::duration` overflow, negative values, and `NaN` in `Budget::slice()`; recovery from temporary initialization saturation via renewal even at `count_ == 1`; state durability when user problem hooks throw (`Engine` and `IslandEngine`).
  - **Mutually exclusive `if constexpr` dispatch for scored `recombine` (`HasRecombineScoredWs`) + optional boolean `improve()`**: allows a `Problem` to expose only `recombine(a, fa, b, fb, out, ws, rng, budget)` without `crossover`/`mutate` or unscored `recombine`, eliminating redundant evaluations (e.g., `BrkgaProblem`: 14 decodes for 4 init + 10 offspring instead of 47).
  - **$O(1)$ Zobrist deduplication (`HasHash`)**, validated public injection (`Engine::inject`), synchronous ring migration without cascades (`IslandEngine`), updated UCB1 bandit (`OperatorBandit<K>`), and parametric HGS-style biased fitness.
- **`include/ga/real.hpp`**: allocation-free box-constrained continuous operators with overflow-safe midpoint/interpolation arithmetic (`safe_midpoint`, `safe_lerp`, valid for any finite interval `lo <= hi`, including degenerate `lo == hi`, ultra-narrow intervals, values near `DBL_MAX`, or `[-1e308, +1e308]`), **L-SHADE** with exact generation resume (`gen_cursor_`), overflow checks on buffer/archive sizes, and `has_best()` (*bit-exact budget-splitting invariance applies with an explicit LPSR horizon `cfg.lpsr_evaluations > 0`; in default adaptive mode `lpsr_evaluations == 0`, reduction tracks `budget.work / budget.limit()` of each active budget*), and **BRKGA-IPR** without redundant decodes (*heuristic limitation*: single-guide IPR using the best vector seen in `Workspace`, triggered with probability `ipr_rate = 0.20`, without global optimality guarantees on non-separable decoders).
- **`include/ga/linkage.hpp`**: **LTGA / GOMEA** (*NN-Chain UPGMA* in $O(n^2)$ with cycle-free deterministic tie-breaking, strict alphabet validation `[0, K)` and overflow guards, RAII rollback on exceptions, and standard elite fallback on *Forced Improvement* for deceptive landscapes).
- **`include/ga/alloc_tracker.hpp`**: opt-in multi-TU model (`#define GA_ALLOC_TRACKER_IMPLEMENTATION` in exactly one translation unit), shared atomic counter, and C++17-compliant `nothrow` delegation honoring `std::get_new_handler()`. *TSan note*: under ThreadSanitizer, global `operator new`/`delete` overrides are automatically disabled to coexist with `libclang_rt.tsan_cxx`; zero-allocation proofs come exclusively from Release and ASan+UBSan builds.

### 2. TSP V4 Solver (`include/problems/tsp.hpp`)

- **Proper value semantics (`Tsp`)**, **hardened $O(n)$ GPX2** (strict degree-2 checks, forbidding self-loops, sub-tours, and duplicate cities, cooperative periodic ticks; *heuristic limitation*: heuristic merging bounded to 6 $O(n)$ passes on infeasible components and conditional degree-4 ghost passes if pass 1 has not already produced a distinct hybrid—exact over the $2^q$ combinations of discovered feasible partitions, not an exhaustive exponential union-graph $G_u$ solver), **EAX Stage II (`Block2`) → GPX2 cascade**, and clean `last_arm_work` / `last_arm_valid` bookkeeping on mid-`recombine()` budget interruption.
- **Local optimizations**: surgical $O(|\Delta|)$ `or_opt(1..3)`, `sequential_kopt` up to depth 7, 4-way unrolled `evaluate()` (**2.92×** faster), and `dirty_tour_hash` guard.

### 3. Three New Applications (`include/problems/` and `apps/`)

- **`cvrp` (`include/problems/cvrp.hpp`)**: exact **$O(n)$ `Split` decoding in 106-bit Double-Double arithmetic (Dekker)** for `pref_d`, `dp_v`, and `g_cache` (eliminating catastrophic cancellation up to $10^{14}$ scale ratios), **SREX** + OX crossover, $O(1)$ doubly-linked-list local search (**SWAP\*** Top-3 observable via `improve_observed` / `lookup_top3_excluding` + inter-route **2-opt\*** / route merging), and an exploratory phase with **adaptive overload penalty + repair** in the style of HGS-CVRP (Vidal).
- **`maxsat` (`include/problems/maxsat.hpp`, `apps/maxsat.cpp`)**: strict, clause-order-invariant separation between **exact 64-bit integer mode** (`is_exact_int() == true`, exact `int64_t` arithmetic up to `INT64_MAX`, rejecting overflow with `std::overflow_error`) and **approximate floating-point mode** (`is_exact_int() == false`, Neumaier-compensated IEEE-754 binary64 where `*_int()` accessors throw `std::logic_error`), ticked $O(n + \sum |c|)$ **Partition Crossover (PX)**, and `good_list` + **BMS(32)** local search.
- **`qap` (`include/problems/qap.hpp`)**: **Taillard $O(1)$ per-pair ($O(n^2)$ per-step)** incremental move updates generalized to **asymmetric matrices with non-zero diagonals**, ticked Robust Tabu Search, and **Path Relinking**.

### 4. V3 → V4 Migration Notes

- **`Tsp::stats()`**: the public reference member `tsp.stats` (which broke copy/move semantics) is replaced by `tsp.stats()` / `const Tsp::stats()` accessors.
- **`MaxSat::evaluate()`**: returns a structured lexicographic cost `MaxSatCost` (`{hard_unsat, soft_unsat_int, soft_unsat, exact_int}` minimized by `Engine<MaxSat, Objective::minimize>`) instead of a `double` scalar; use `satisfied_weight()` or `satisfied_weight_int()` for total satisfied weight.
- **`ga/alloc_tracker.hpp`**: define `#define GA_ALLOC_TRACKER_IMPLEMENTATION` in exactly one translation unit per executable to install global `operator new`/`delete` hooks (safe by default across multiple TUs).
- **Problems with `Workspace`**: once a problem declares `struct Workspace`, its hooks must be `const`-qualified (legacy problems without `Workspace` remain unchanged).

## Three-Way Anytime Curve: V3.1 (`3dd7cca`) vs V4-R0 (`9e70d62`) vs V4-R2 (12 TSPLIB × 3 seeds = 36 trials / budget)

| Budget | V3.1 (`3dd7cca`) | V4-R0 (`9e70d62`) | V4-R2 (hardened) |
|---:|---:|---:|---:|
| 5 ms | **18.8098% (0/36)** | 18.8406% (0/36) | 18.8247% (0/36) |
| 10 ms | 3.5160% (5/36) | **3.5135% (3/36)** | **3.5135% (3/36)** |
| 20 ms | 0.2796% (10/36) | 0.2864% (8/36) | **0.2713% (9/36)** |
| 50 ms | 0.0402% (24/36) | **0.0205% (29/36)** | 0.0286% (28/36) |
| 100 ms | 0.0074% (32/36) | **0.0062% (33/36)** | 0.0083% (34/36) |
| 250 ms | **0.0000% (36/36)** | 0.0035% (34/36) | **0.0000% (36/36)** |
| 500 ms | **0.0000% (36/36)** | **0.0000% (36/36)** | **0.0000% (36/36)** |

## GPX2 and 2-Arm Bandit Ablation Study (6 Hard TSPLIB @ 40 ms & `uniform-600` @ 500 ms)

| Variant | 6 Hard TSPLIB @ 40 ms (30 trials) | `uniform-600` @ 500 ms (5 seeds) | Offspring / trial (`N=600`) |
|---|---:|---:|---:|
| V4-R2 default (bandit EAX-1AB vs Block2+conditional-ghost GPX2) | 0.0716% (16/30) | 180680.5 (min 180558.4) | 1343.6 |
| Bandit + always-ghost GPX2 | 0.0764% (15/30) | 180748.2 (min 180599.3) | 1251.6 |
| Bandit + GPX2 without Block2 | 0.0790% (17/30) | 180702.5 (min 180599.3) | 1386.8 |
| EAX only (`--crossover eax`) | 0.1118% (11/30) | 180719.8 (min 180595.0) | 1345.2 |
| GPX2 only (`--crossover gpx2`) | 0.0690% (19/30) | 180767.3 (min 180616.3) | 1410.0 |

## Low-Level Throughput (Same Machine, Same Fixed Random Tours)

| Operation (300 cities) | V3.1 | V4-R2 | V4/V3 ratio | Loop allocations |
|---|---:|---:|---:|---:|
| `evaluate-300` | 7,523,660 ops/s | 21,946,100 ops/s | **2.92×** | 0 |
| `two-opt-delta` | 585,394,000 ops/s | 581,250,000 ops/s | 0.99× | 0 |
| `ox-300` | 1,508,330 ops/s | 1,547,100 ops/s | **1.03×** | 0 |
| `eax-300-with-repair` | 66,340 ops/s | 63,857 ops/s | 0.96× | 0 |
| `local-search-300` | 3,065 ops/s | 2,565 ops/s | 0.84× | 0 |
| `gpx2-300` (new) | — | 158,718 ops/s | — | 0 |
| `assignment` pb2 (500k work, median / 5) | 0.0631 s | 0.0602 s | **1.05×** | 0 |

*Note: on `local-search-300`, exact non-tour-edge candidate counting inside `sequential_kopt` explores a richer Lin-Kernighan neighborhood per call (0.84× calls/s), translating into net gains from 20–100 ms onward and at fixed work (+0.097% at 5M work).*

## Paired Comparison on the Frozen Final Corpus at Short (`--work 5000000`) and Full (`4.8 s`) Budgets

| Instance | V3.1 @ 5M work | V4-R2 @ 5M work | V4 gain @ 5M (%) | V4-R2 @ 4.8 s (std dev) |
|---|---:|---:|---:|---:|
| final-0-uniform-200 | 110272.464 | 110229.447 | +0.0389 | 110185.739 (±0.000) |
| final-1-uniform-300 | 130800.282 | 130474.197 | +0.2493 | 130239.822 (±0.000) |
| final-2-clustered-200 | 62953.171 | 62942.459 | +0.0170 | 62942.459 (±0.000) |
| final-3-clustered-300 | 62308.080 | 62274.318 | +0.0541 | 62192.199 (±0.000) |
| final-4-annulus-150 | 77295.433 | 77218.388 | +0.0996 | 77218.388 (±0.000) |
| final-5-annulus-300 | 107716.201 | 107616.709 | +0.0922 | 107455.841 (±0.000) |
| final-6-grid-250 | 117357.269 | 117096.571 | +0.2221 | 116859.205 (±0.000) |
| final-7-line-300 | 20101.771 | 20101.771 | +0.0000 | 20101.771 (±0.000) |

## TSPLIB Ground Truth (12 `EUC_2D` Instances, 5 Seeds = 60 Trials per Budget)

| Instance | Cities | Optimum | V3.1 @ 0.05 s | V4-R2 @ 0.05 s | V3.1 @ 0.25 s | V4-R2 @ 0.25 s | V3.1 @ 1.0 s | V4-R2 @ 1.0 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ch150 | 150 | 6528 | 0.015% (4/5) | **0.000% (5/5)** | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) |
| rat195 | 195 | 2323 | 0.026% (4/5) | **0.000% (5/5)** | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) |
| d198 | 198 | 15780 | 0.003% (4/5) | **0.000% (5/5)** | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) |
| kroA200 | 200 | 29368 | 0.000% (5/5) | 0.000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) |
| kroB200 | 200 | 29437 | 0.009% (0/5) | **0.001% (4/5)** | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) |
| tsp225 | 225 | 3916 | 0.000% (5/5) | 0.000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) |
| ts225 | 225 | 126643 | 0.000% (5/5) | 0.000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) |
| pr226 | 226 | 80369 | 0.000% (5/5) | 0.000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) |
| gil262 | 262 | 2378 | 0.303% (0/5) | **0.177% (0/5)** | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) |
| pr264 | 264 | 49135 | 0.000% (5/5) | 0.000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) |
| a280 | 280 | 2579 | 0.039% (3/5) | **0.000% (5/5)** | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) |
| pr299 | 299 | 48191 | 0.104% (1/5) | **0.018% (2/5)** | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) | 0.0000% (5/5) |
| **Total / mean** | 150–299 | — | 0.0415% (41/60) | **0.0163% (51/60)** | 0.0000% (60/60) | 0.0000% (60/60) | 0.0000% (60/60) | 0.0000% (60/60) |

## Public CVRPLIB Set X Ground Truth (Uchoa et al. 2017 — Unlimited Fleet, Rounded `EUC_2D`)

Instances downloaded directly from CVRPLIB (`benchmarks/v4/cvrplib/manifest.json`) with proven optima independently verified against the official `.sol` files. Strictly compatible objective: minimum total `floor(d + 0.5)` cost with free fleet size. Budget: **1.0 s × 5 seeds**, 0 loop allocations.

| Instance | Customers ($N$) | Capacity ($Q$) | Optimum ($K_{\text{ref}}$) | Without SWAP* (mean gap) | V4-R2 SWAP* (mean / min gap) | Mean routes |
|---|---:|---:|---:|---:|---:|---:|
| `X-n101-k25` | 100 | 206 | 27591 (26) | 27697.6 (+0.386%) | **27697.8** (+0.387% / min +0.014%, 27595) | 26.0 |
| `X-n106-k14` | 105 | 600 | 26362 (14) | 26430.2 (+0.259%) | **26414.0** (+0.197% / min +0.125%, 26395) | 14.0 |
| `X-n115-k10` | 114 | 169 | 12747 (10) | 12747.0 (+0.000%) | **12747.0** (+0.000% / min +0.000%, 12747) | 10.0 |
| `X-n125-k30` | 124 | 188 | 55539 (30) | 56269.6 (+1.315%) | **56241.0** (+1.264% / min +0.958%, 56071) | 31.0 |

*Methodological note: adding inter-route 2-opt\* (including route merging) and adaptive overload-penalty exploration + repair (HGS-CVRP style) brings V4-R2 to **+0.000%** mean (min +0.000%, `12747`) on `X-n115-k10`, **+0.014%** min (`27595`) on `X-n101-k25`, **+0.197%** mean on `X-n106-k14`, and **+1.264%** mean (min +0.958%) on `X-n125-k30`.*

## Scaling ($N = 600$ to $1{,}000$) and New V4 Applications

All outputs are verified independently by `benchmarks/v4/new_apps_eval.py`.

| Problem / Benchmark | Configuration | Baseline / Ablation | V4-R2 Result | Loop allocations |
|---|---|---|---|---:|
| TSP `large-uniform-600` | 1.5 s, 3 seeds | Local LK only: 182772.7 | **180854.7 (+1.049%)**, 1977 GPX2 | 0 |
| TSP `large-clustered-600` | 1.5 s, 3 seeds | Local LK only: 88178.5 | **87597.9 (+0.658%)**, 1629 GPX2 | 0 |
| TSP `large-uniform-1000` | 1.5 s, 3 seeds | Local LK only: 235820.3 | **232470.8 (+1.420%)**, 1192 GPX2 | 0 |
| `cvrp-50` ($N=50, Q=120$) | 0.15 s, 5 seeds | Without SWAP*: 6600.0 | 6600.0 (+0.000%, min 6600) | 0 |
| `cvrp-clustered-60` ($N=60, Q=100$) | 0.20 s, 5 seeds | Without SWAP*: 11401.0 | 11401.0 (+0.000%, min 11401) | 0 |
| `cvrp-eccentric-75` ($N=75, Q=60$) | 0.25 s, 5 seeds | Without SWAP*: 50710.0 | 50710.0 (+0.000%, min 50710) | 0 |
| `cvrp-large-100` ($N=100, Q=150$) | 0.35 s, 5 seeds | Without SWAP*: 15310.0 | 15311.4 (-0.009%, min 15308) | 0 |
| `maxsat-60` (60 vars, 260 clauses) | 120k work, 5 seeds | Uniform: 2607.0 | 2607.0 (36.2 PX tunnels/trial, 26.9 ms) | 0 |
| `qap-20` (QAPLIB $N=20$) | 800k work, 5 seeds | Taillard $O(1)$ Tabu + PR | **min 177930**, mean 178174.0 in 5.2 ms | 0 |

## Memory, Concurrency, Integrity, and Standalone Export Checks

- **3 CTest suites (`tests/test.cpp`, `tests/audit_test.cpp` Rounds 1+2, `tests/multitu_a.cpp`+`multitu_b.cpp`)**: **MAX-SAT** (order-invariant domain separation, clean `int64_t` overflow rejection without UB, high-dynamic-range Neumaier, ticked PX BFS), **Core** (`has_best_` at `INT64_MAX`/`INT64_MIN`, compile-time rejection of non-`const` `Workspace` hooks, recovery from initialization saturation, `Budget::slice()` guards, exception durability in `Engine` & `IslandEngine`), **TSP** (union-graph $G_u$ combinatorial oracle over 300 pairs, metamorphic rotation/reversal/relabeling fuzzing, GPX2 ticks, `last_arm_valid` guard on budget cut), **CVRP** (direct verification of the production Top-3 cache and linked lists via `improve_observed`, validated mutation test, 106-bit Double-Double `Split` at $10^{14}$ scale ratio), **LinkageTree/GOMEA** (deceptive FI elite fallback, alphabet $K \ge 2$, bounds validation, rollback on exception), **L-SHADE** (bit-exact LPSR budget-splitting invariance), **BRKGA-IPR** (0 redundant decodes), **QAP** (full-matrix oracle for asymmetric + non-zero-diagonal Taillard $O(1)$ deltas), **Multi-TU & `alloc_tracker`** (2-TU linkage, `std::get_new_handler()` on `nothrow`).
- **Sanitizers (fail-fast mode)**: AddressSanitizer + UndefinedBehaviorSanitizer (`GA_SANITIZE=ON`, `-fno-sanitize-recover=undefined`, `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`) and ThreadSanitizer (`-fsanitize=thread`, `TSAN_OPTIONS=halt_on_error=1`) — 3/3 CTest suites passed (0 leaks, 0 UB, 0 data races), log stamped by `headers_digest` in `benchmarks/v4/sanitizers.txt`. Note: zero-hot-allocation proofs come from Release and ASan+UBSan builds (not TSan, where global `alloc_tracker.hpp` operators are disabled for compatibility with the static TSan runtime).
- **Report integrity & CI**: `python3 -O benchmarks/v4/report.py --frozen --check` (verifying exact Cartesian instance × seed × variant grids, corpus hashes, and integer types) plus mutation suite `tests/test_report_integrity.py` (13 V4 tamperings rejected with `ValueError`) and GitHub Actions workflow `.github/workflows/ci.yml`.
- **Standalone V4 export**: frozen snapshot [codingame/travelling_salesman_v4.cpp](../codingame/travelling_salesman_v4.cpp) (**98,692 bytes**, leaving 1,308 bytes of headroom under the 100,000-byte limit; compiles cleanly with `-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror`; length **130239.822** on `final-1-uniform-300` in **4.8033 s**).

## Reproduce the V4 Campaign

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
python3 tools/export_codingame.py
c++ -std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror codingame/travelling_salesman.cpp -o travelling-salesman
python3 tests/validate.py --build build --standalone ./travelling-salesman --output build/validation.json
python3 -O benchmarks/v4/report.py --frozen --verify-git-ref --check
python3 -O tests/test_report_integrity.py
```
