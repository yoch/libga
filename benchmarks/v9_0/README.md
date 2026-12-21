# V9.0 — Review and Ablation of the External Patch Set

The [Linux rerun](linux/README.md) compares the reviewed code against main and external solvers. The tables below document the earlier Apple M5 Pro ablations (macOS 27.2.1, Apple clang 21, `-O3`, 2026-12-20). The historical `noL` experiment included unconstrained polish. The final code keeps only constrained polish.

The hard reference (`../v8_2_hard_quality`) was regenerated on the Apple M5 Pro for the final code (`include/` at `2e6bc096`). In the fixed-budget tracks only the `ConstrainedBayesOpt` rows differ from main: 11 wins, 108 ties and 7 losses over 126 paired trials (WeldedBeam-4D median 1.7674 → 1.7581, NarrowCorridor-8D 3.2319 → 3.2325). Track 3 runs at equal wall time; the Held-Karp fix raises the proven lower bound of Hard-TSP-Clustered1000 from 63,039.6 to 64,152.3.

## Outcome

| Patch | Decision | Why |
|---|---|---|
| CVRP: per-route timestamps, O(1) cumulative loads, exact SWAP* lower bound, Relocate(2,0), Swap(2,1), Or-opt(2) | **Kept as is** | Correct (the SWAP* bound is exact, also with rounded distances), standard HGS techniques, and a clear gain at equal time: 25 wins, 4 ties, 6 losses against main over 7 budget cells on 6 instances and 5 seeds. |
| TSP: Held-Karp step schedule fix (dense mode) | **Kept** | The old schedule never halved the step for N > 600. Gains on rat783, pcb1173 and fl1577. |
| TSP: sparse 1-tree alpha candidates for dense instances above 1500 cities | **Kept, documented as a rule** | Dense mode now always has alpha-nearness LK candidates (exact alpha up to 1500 cities, sparse 1-tree alpha above). fl1577 at 2 s: 0.69% → 0.17% mean gap. Extending it to sparse mode (N > 2000) made pr2392 worse, so it stays limited to dense mode. |
| TSP: default `lk_depth` 4 → 5 | **Dropped** | No measurable effect (35 wins, 32 losses against `lk_depth=4` over the same runs). The default stays 4 in both builds. |
| Profile-LML hyperparameter grid | **Removed** | 39 wins and 87 losses for LML alone. A full factorization could run between cancellation checks. |
| BayesOpt: automatic noise mode when the learned nugget is ≥ 0.04 | **Removed** | It switched deterministic runs into noisy-mode reporting: `best_score()` was worse than the best evaluated point in 8 of 20 deterministic runs. Noisy mode again follows only `noisy_observations`. A unit test now checks `best_score()` against the best observed value. |
| Local acquisition polish | **ConstrainedBayesOpt only** | Realistic paired wins/ties/losses were 27/1/12 for constrained optimization and 17/0/18 for ordinary BO. |
| LogEI | **Constrained search** | Compute positive standard deviations in log space, including below 1e-12. A deterministic prediction uses the positive part of the improvement. |
| Tests | **Kept, extended** | The default `lk_depth == 5` check was removed. Added checks: the dense alpha list is built and flagged as an estimate, and the deterministic `best_score()` contract holds. |

## Method

- **TSP / CVRP:** libga builds are compared at equal wall time on TSPLIB and CVRPLIB instances. Problem construction counts against the budget. Jobs for all variants are interleaved over four worker processes, so each variant runs under the same machine load. The score is the gap to the proven optimum (TSP) or to the best known solution (CVRP). The tour or routes are rechecked independently.
- **Continuous:** fixed evaluation budgets, so results are deterministic for a given build.
  - Hard suite: `benchmarks/v8_2_hard_quality`, 9 seeds.
  - Realistic suite: the BBO and constrained tracks of `benchmarks/realistic`, 5–10 seeds, scored on the best observed point.

### Variants

| Name | Content |
|---|---|
| `main` | `2c5d37c` |
| `v9` | The four patches as delivered |
| `lk4` | `v9` with `lk_depth = 4`; this is the TSP code kept |
| `tspG` | `lk4` with sparse alpha extended to sparse mode |
| `fixA` / `fixB` | `v9` with the auto-noise switch removed from the incumbent (`fixA`), or entirely (`fixB`) |
| `noL` | `fixB` without LML; historical polish and LogEI on both optimizers |
| `onlyL`, `onlyP`, `onlyE` | One of LML, polish or LogEI on its own |
| `noP`, `noE` | `fixA` without polish, or without LogEI |
| `lsOnly`, `lsP` | LML on the lengthscale only (fixed nugget), without and with polish |

## Results

### CVRP — equal time, 5 seeds, median gap to the best known solution

| Instance | Budget | main | V9 | V9 W/T/L vs main |
|---|---:|---:|---:|---:|
| X-n148-k46 | 5 s | 0.000% | 0.000% | 1/4/0 |
| X-n242-k48 | 5 s | 0.688% | 0.549% | 3/0/2 |
| X-n336-k84 | 5 s | 1.788% | 1.634% | 4/0/1 |
| X-n524-k153 | 5 s | 1.710% | 1.586% | 3/0/2 |
| X-n819-k171 | 5 s | 2.350% | 2.054% | 5/0/0 |
| X-n1001-k43 | 5 s | 4.589% | 3.796% | 4/0/1 |
| X-n1001-k43 | 30 s | 3.362% | 2.567% | 5/0/0 |

### TSP — equal time, mean gap to the optimum

| Instance | Budget | Seeds | main | V9 as delivered | kept (`lk4`) | `tspG` | kept W/T/L vs main |
|---|---:|---:|---:|---:|---:|---:|---:|
| rat783 | 0.5 s | 8 | 0.396% | 0.226% | 0.217% | 0.183% | 7/0/1 |
| rat783 | 2 s | 8 | 0.275% | 0.057% | 0.082% | 0.091% | 6/1/1 |
| pr1002 | 2 s | 8 | 0.215% | 0.254% | 0.150% | 0.264% | 5/0/3 |
| pcb1173 | 2 s | 8 | 0.450% | 0.234% | 0.238% | 0.166% | 5/0/3 |
| d1291 | 2 s | 8 | 0.011% | 0.032% | 0.045% | 0.032% | 1/2/5 |
| fl1577 | 2 s | 8 | 0.687% | 0.237% | 0.171% | 0.262% | 6/0/2 |
| fl1577 | 10 s | 8 | 0.190% | 0.102% | 0.036% | 0.265% | 4/1/3 |
| pr2392 | 5 s | 8 | 0.666% | 0.613% | 0.535% | 0.738% | 5/0/3 |
| pr2392 | 20 s | 8 | 0.326% | 0.310% | 0.378% | 0.449% | 2/0/6 |
| rl5915 | 30 s | 4 | 0.438% | 0.495% | 0.451% | 0.460% | 1/0/3 |

pr2392 and rl5915 run in sparse mode, where the kept code is identical to main. Their kept-vs-main rows therefore measure only timing noise (up to 2/0/6 over 8 seeds). Read the other rows with that noise in mind. d1291 is a small, consistent loss: main often finds the optimum there at 2 s.

### BayesOpt — hard suite (9 seeds, fixed evaluations), median

| Problem / solver | main | V9 | trial (`noL`) | `onlyL` | `lsOnly` |
|---|---:|---:|---:|---:|---:|
| ODE-DuffingVdP-8D / BayesOpt | 0.0331 | 0.0613 | 0.0290 | 0.0868 | 0.0476 |
| CEC-RotHybrid-12D / BayesOpt | 460.4 | 1826.2 | 496.7 | 633.0 | 425.4 |
| RotRosenbrock-20D / BayesOpt | 325.1 | 1895.5 | 347.4 | 2404 | 305.0 |
| NoisyHartmann6 / BayesOpt(noisy) | −3.2016 | −3.1293 | −3.1971 | −3.1293 | −3.0325 |
| NarrowCorridor-8D / ConstrainedBayesOpt | 3.2319 | 8.9572 | 3.2325 | 7.4405 | 3.2332 |
| WeldedBeam-4D / ConstrainedBayesOpt | 1.7674 | 1.7670 | 1.7581 | 1.7816 | 1.7911 |
| **Total wins–losses vs main** (14 rows × 9 seeds) | — | 33–93¹ | 65–58 | 39–87 | 63–63 |

¹ `v9` reports the posterior incumbent on deterministic runs, so its scores are not always the best evaluated point.

### BayesOpt — realistic suite (fixed evaluations), median

| Problem | main | V9 | trial (`noL`) | trial W/T/L vs main |
|---|---:|---:|---:|---:|
| ODE-DuffingVdP-8D | 0.0458 | 0.0268 | 0.0370 | 5/0/5 |
| NoisyHartmann6 (σ = 0.1) | −3.0612 | −2.9977 | −3.0326 | 5/0/5 |
| RotRosenbrock-10D | 97.6 | 580.3 | 59.6 | 7/0/3 |
| HGB-Tuning-6D | 0.45812 | 0.45893 | 0.45841 | 0/0/5 |
| spring | 0.013223 | 0.013051 | 0.012881 | 6/0/4 |
| vessel | 6220.1 | 6075.5 | 6039.3 | 8/0/2 |
| beam | 1.7512 | 1.7597 | 1.7338 | 9/0/1 |
| g08 | −0.0284 | −0.0953 | −0.0331 | 4/1/5 |

## Files

- `results/ab-cvrp-tsp-main-vs-v9.jsonl`: CVRP and TSP, main vs V9 as delivered.
- `results/ab-tsp-ablation.jsonl`: TSP ablation, 4 variants.
- `results/hard-bo-<variant>.jsonl`: BayesOpt rows of the hard suite per variant. The main rows are in `../v8_2_hard_quality/hard_results.jsonl` as of `2c5d37c` (git history).
- `results/realistic-<variant>.jsonl`: BBO and constrained tracks of the realistic suite per variant. The historical main rows are in PR #13. They include under-budget trials. Use the new Linux files for strict paired analysis.
- `ab_one.py`, `ab_pool.py`, `ab_report.py`: equal-time A/B runner and report. They need `benchmarks/realistic/run.py` and the instances it fetches.
- `hard_cmp.py`, `real_cmp.py`: per-variant comparison tables.
