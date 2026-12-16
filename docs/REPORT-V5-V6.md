# libga V5 + V6: Sparse TSP Scaling ($N \le 15{,}000$), sep-CMA-ES, MO/QD, Rank-GP Surrogates, and 5 New Applications (PFSP, VRPTW, GCP, Ranking, Surrogate)

Built on top of **hardened V4** (Rounds 1 + 2 + Final), this generation extends `libga` to **10 CLI applications** and **3 surrogate-assisted engines** on the same machine (`macOS-27.2.1-arm64-arm-64bit-Mach-O`, `Apple clang version 21.0.0 (clang-2100.5.3.3)`, `-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Werror`), with **zero allocations inside the hot loop** verified on 100% of trials and end-to-end consistency verified across all sources (`headers`, `apps`, `tests`, scripts: `sources_digest: 5c146a67ed5048de`), all 6 declared binaries, all 8 corpora, canonical campaign manifests, and witness solutions independently recomputed in Python.

## V5 + V6 Features and Audit Hardening (Rounds 1 + 2)

- **Generic engines (`include/ga/`)**:
  - **`SepCmaEs` (`include/ga/real.hpp`)**: $O(n)$ separable CMA-ES built on a shared normalized `[0, 1]^n` core (`SepCmaCore`), admissible `initial_sigma` in `[1e-12, 1e6]` (safe restarts), exact affine invariance across boxes `[0, DBL_MIN]`..`[0, 1e308]`, exact generation resume (`gen_cursor_`), and a 1-generation mathematical transition oracle.
  - **`BrkgaProblem` (`include/ga/real.hpp` + `include/ga/core.hpp`)**: `improve_returns_exact_score` contract eliminating redundant re-decodes in `Engine::polish()` and spurious ticks on direct calls (exact `1 tick == 1 decode` for every budget $W \ge 1$, with 1 documented incumbent decode at $W = 0$).
  - **`MapElites` & `MoeaD` (`include/ga/moqd.hpp`)**: `NaN` pre-fill before each user hook (deterministic rejection of partially written outputs), bounds-checked read-only archive accessors (`std::out_of_range`), strictly intra-neighborhood mating without replacement, and overflow-safe Tchebycheff scalarization across `±1e308` and subnormal `DBL_TRUE_MIN`.
  - **Rank-GP Surrogates (`include/ga/surrogate.hpp`)**: `RankGpModel` Matérn-5/2 Copula Kriging (exact symmetric Blom rank `r + 0.625`, robust standardization across $10^{-310}$..$\pm 10^{308}$, strict dimension/`QueryScratch`/`NaN`-coordinate validation, independent Cholesky oracle), **`BayesOpt`** (TuRBO-1), **`SurrogateLShade`** (V4 overflow/Lehmer guards, exact `population_size()` during partial initialization), and **`SurrogateSepCmaEs`** (shared `SepCmaCore`).
- **Scaling & 5 new applications (`include/problems/`, `apps/`)**:
  - **Sparse & Dense TSP (`include/problems/tsp.hpp`)**: unified `euclid_distance()` primitive (`std::hypot` at scales $\le 10^{-150}$ and $\ge 10^{150}$ across dense, sparse, and standalone paths); spatial-grid k-NN without an $O(N^2)$ distance matrix for $2{,}000 < N \le 15{,}000$; identical dense tour SHA-256 `a8b83905...` as V4.
  - **`pfsp` (`include/problems/pfsp.hpp`)**: Permutation Flowshop Scheduling (NEH $O(n^2 m)$, exact Taillard $O(L \cdot m)$ insertion verified against a full 2D completion-time matrix, SJOX crossover, Iterated Greedy).
  - **`vrptw` (`include/problems/vrptw.hpp`)**: explicit **hard capacity + penalized Time-Warp** contract, **exact** `Split` DP over all $2^{n-1}$ capacity-feasible partitions, selective time-origin normalization + cancellation-free monoid concatenation (invariant to time translations $0..10^{16}$), production move oracle (`improve_observed`), and independent 106-bit Double-Double feasibility verifier in `apps/vrptw.cpp`.
  - **`gcp` (`include/problems/gcp.hpp`)**: DIMACS simple graphs (explicit rejection of self-loops, strict edge-count/header/index validation), GPX + TabuCol verified move-by-move (`improve_observed`), and canonicalization invariant to all $K!$ color permutations.
  - **`ranking` (`include/problems/ranking.hpp`)**: NDCG@k linear calibration (strict dimension/`Scratch` checks, deterministic tie-breaking, exact `evaluate_ndcg` call counting == 200 across all 6 engines, 17-digit witness weight vectors independently verified).

## 1. Sparse TSP ($N = 2{,}500$ and $N = 4{,}000$ Cities, Beyond the $N = 2{,}000$ Dense Limit)

| Instance | Cities | Budget | Multistart LK local | V5+V6 GA (gain %) | GPX2 successes | Allocs |
|---|---:|---:|---:|---:|---:|---:|
| `sparse-uniform-2500` | 2500 | 1.5 s × 3 | 373122.1 | **368418.9 (+1.260%)** | 430 | 0 |
| `sparse-uniform-4000` | 4000 | 2.0 s × 3 | 469456.5 | **466133.8 (+0.708%)** | 300 | 0 |

## 2. New Combinatorial Solvers (PFSP, VRPTW, GCP — Independently Verified)

| Problem / Instance | Configuration | Ablation / Baseline | V5+V6 Result | Allocs |
|---|---|---|---|---:|
| PFSP `pfsp-50x10` (50×10) | 0.25 s × 5 | No LS: 2902.8 | **2888.2 (+0.502%, min 2875)** | 0 |
| PFSP `pfsp-100x10` (100×10) | 0.40 s × 5 | No LS: 5780.4 | **5781.2 (-0.014%, min 5779)** | 0 |
| VRPTW `vrptw-solomon50` ($N=50, Q=140$) | 0.30 s × 5 | No LS: 896.5 (5/5 feasible) | **857.6 (+4.319%, min 857.6)**, 7.0 routes, **5/5 feasible** | 0 |
| VRPTW `vrptw-solomon100` ($N=100, Q=160$) | 0.60 s × 5 | No LS: 1751.1 (5/5 feasible) | **1519.3 (+13.193%, min 1517.8)**, 12.0 routes, **5/5 feasible** | 0 |
| GCP `gcp-120-k10` ($V=120, E=2725, K=10$) | 0.30 s × 5 | Uniform: 0.0 (5/5 at 0); Tabu only: 0.0 | **HEA GPX+TabuCol: 0.0 conflicts (5/5 at 0)** | 0 |
| GCP `gcp-dsjc140-k18` ($V=140, E=4887, K=18$) | 0.60 s × 5 | Uniform: 1.4 (0/5 at 0); Tabu only: 6.0 | **HEA GPX+TabuCol: 1.0 conflicts (0/5 at 0)** | 0 |

## 3. Surrogate-Assisted Expensive Optimization (150 Real Evaluations × 5 Seeds, Witnesses Recomputed in Python)

| Benchmark | `lshade` | `sepcma` | `bo` (TuRBO Rank-GP) | `sa-lshade` | `sa-sepcma` |
|---|---:|---:|---:|---:|---:|
| `hartmann6` | -2.82 | -3.187 | **-3.289** | -3.263 | -3.268 |
| `oscillator8` | 0.0008849 | 0.002749 | 0.0002506 | **0.0001651** | 0.0008594 |
| `ackley10` | 4.328 | 3.423 | 2.516 | **1.886** | 2.286 |
| `rosenbrock10` | 318 | 217.2 | 48.09 | 83.17 | **42.08** |

## 4. Ranking BM25F Calibration (`ranking-bm25f-50q.txt`, Exactly 200 Real Evaluations × 5 Seeds, Witnesses Recomputed in Python)

| Solver | Mean NDCG@10 | Max NDCG@10 | Surrogate queries / trial | Allocs |
|---|---:|---:|---:|---:|
| `lshade` | 0.85859 | 0.86605 | 0 | 0 |
| `sepcma` | 0.87708 | 0.89514 | 0 | 0 |
| `brkga` | 0.80457 | 0.83320 | 0 | 0 |
| `bo` | **0.90737** | 0.91115 | 44544 | 0 |
| `sa-lshade` | 0.89969 | 0.90661 | 778 | 0 |
| `sa-sepcma` | 0.90501 | 0.91118 | 768 | 0 |

## Quality, Concurrency, Integrity, and Standalone Export Checks

- **3 CTest suites (`correctness`, `audit` V4 R1+R2+Final + V5/V6 R1+R2+R3, `multitu` covering all V4+V5+V6 headers)**: 100% passing under Release (`-Werror`), **Debug** (active assertions), **ASan+UBSan** (`GA_SANITIZE=ON`, `-fno-sanitize-recover=undefined`, `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`), and **TSan** (`-fsanitize=thread`, `TSAN_OPTIONS=halt_on_error=1`).
- **Independent V5+V6 oracles**: TSP dense/sparse `std::hypot` parity ($N \in \{2, 2000, 2001\}$ at $10^{-200}$), exhaustive $2^{n-1}$ VRPTW `Split` + $0..10^{16}$ translation invariance + 106-bit Double-Double simulator + production move oracle (`improve_observed` with mutation proof), move-by-move differential TabuCol oracle (with mutation proof), exact 1-to-1 `BRKGA-IPR` across budgets `1..200` and direct calls, per-generation internal state & affine-invariance verification for `SepCmaEs`/`SurrogateSepCmaEs`, independent Matérn-5/2 Cholesky oracle + API/`NaN` contracts for `RankGpModel`, partial-output rejection in `MapElites`/`MoeaD`, and 2D-matrix PFSP oracle.
- **Standalone single-file TSP export**: `codingame/travelling_salesman.cpp` and `codingame/travelling_salesman_v5.cpp` (**99,503 bytes**, `< 100,000`, compiles cleanly with `-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror`).
- **Integrity verified under `python3 -O`**: `python3 -O benchmarks/v6/report.py --check` (headers, `apps/*.cpp`, `tests/*.cpp`, scripts, 6 binaries, 8 corpora, campaign manifest, Ranking & Surrogate witnesses independently recomputed in Python, raw aggregates, validation, sanitizers, export; note: declared binary hashes verify consistency and detect source drift rather than serving as an external cryptographic execution attestation) + `python3 -O benchmarks/v4/report.py --frozen --check` (with `--verify-git-ref` against historical V4 commit `cd89a23`) + `python3 -O tests/test_report_integrity.py` (**43 V6+V4 mutations rejected with `ValueError`**).
