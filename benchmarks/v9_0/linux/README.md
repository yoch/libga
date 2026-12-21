# Reviewed V9.0 vs main and specialised solvers

Linux x86-64, GCC 14.2, CPython 3.12.16, 2026-12-20. This is a new comparison. The Apple Silicon ablations are archived separately in the [parent directory](../README.md). The two header sets are main `2c5d37c` and reviewed code `2e6bc09`. Each Python campaign records the build fingerprint, runner SHA-256 and package versions. Measurements below are descriptive. The sample sizes, selected instances and concurrent load limit generalization.

## Paired outcomes

Wins, ties and losses are from libga's perspective. The A/B runs use the same seed for each build. Routing budgets include construction. Competitor duels target the measured solver wall time. Several independent single-threaded campaigns ran concurrently. Avoid comparing elapsed times across files.

| Comparison | Wins | Ties | Losses | Scope |
|---|---:|---:|---:|---|
| CVRP vs main | 10 | 0 | 5 | Three X instances, 5 s, seeds 11–15 |
| TSP vs main, two workers | 7 | 0 | 13 | Four instances, 2 s, seeds 11–15 |
| TSP vs main, serial A/B | 25 | 2 | 13 | Same instances, 2 s, seeds 21–30, reversed order |
| TSP vs LKH-3 | 10 | 2 | 18 | Five instances, two budgets each, three seeds |
| CVRP vs PyVRP 0.14.1 ILS | 10 | 0 | 8 | Three X instances, 5 and 30 s, three seeds |
| CVRP vs HGS-CVRP | 6 | 0 | 12 | Same cells, separately matched times |
| ConstrainedBayesOpt vs main, realistic | 27 | 1 | 12 | Four problems, 150 distinct evaluations, ten seeds |
| ConstrainedBayesOpt vs main, hard | 11 | 0 | 7 | Two problems, nine seeds |
| Ordinary, noisy and Powell-assisted BO vs main, hard | 0 | 108 | 0 | All fixed-budget scores identical |

- Three LKH-3 timeouts produced no tour. Excluding those pairs gives 7/2/18. An earlier run using one process for multiple instances stopped on an invalid permutation. The complete TSP campaign was repeated with a fresh process for each LKH call. Only the isolated run is included.
- Serial TSP mean gaps improved on rat783 (0.342% to 0.240%) and fl1577 (1.112% to 0.826%). They worsened on pcb1173 (0.535% to 0.583%) and d1291 (0.076% to 0.084%). Order, seeds and concurrency all changed between A/B series. Their difference cannot be attributed to load alone.
- On X-n1001-k43 at 30 seconds the median gaps were 3.19% vs 2.64% for PyVRP and 3.07% vs 3.62% for HGS. Separate measured budgets give two different libga samples.
- Of 443 fixed-budget rows in each hard campaign, only the 18 constrained BO rows changed quality metrics. The other 126 rows per file are wall-clock trials. All 400 realistic constrained runs used 150 distinct points. The final constrained BO leads on spring, vessel and beam. Optuna TPE leads on g08.

## Black-box rerun

Nine solvers, three seeds each on the first three problems. The HGB subset uses three solvers and two seeds. No cross-problem rank is computed for this unequal coverage. The 87 rows below and the other files in this directory total 2,347 trials, excluding provenance records.

| Objective, lower is better | Best libga median | Best external median |
|---|---:|---:|
| ODE | SurrogateLShade 0.019800 | BoTorch 0.020341 |
| Noisy Hartmann | BayesOpt −3.227782 | Optuna GP −3.276907 |
| Rotated Rosenbrock | BayesOpt 78.936829 | Nevergrad 1.105122 |
| HGB tuning | BayesOpt 0.457980 | BoTorch 0.457504 |

## Multi-objective validation

Libga leads on median IGD+ in the eight original configurations. On the four additional problems below, all optimizers received 200 evaluations per seed over ten seeds. Smaller IGD+ is better. Compare only within a problem because objective scales differ.

| Problem | Best libga | Best pymoo | Winner |
|---|---:|---:|---|
| WFG4 | 0.1211 | 0.3817 | SurrogateMoeaD |
| WFG9 | 0.1889 | 0.2721 | SurrogateMoeaD |
| DTLZ1 | 41.8317 | 22.1775 | pymoo MOEA/D |
| DTLZ3 | 123.2971 | 57.6220 | pymoo MOEA/D |

Median hypervolume is zero for every solver on DTLZ1 and DTLZ3 at this budget. These cases expose poor convergence even when a relative ranking is available. No solver changes were selected using this additional suite.

## Reproduction

Build the two wheels separately. Use the corresponding Python environment for each run. The realistic runner is in PR #13. Set R to its directory and DATA to the verified instance directory. Use runner commit `c892a68` for the original continuous, CVRP and HGS tracks and `199557e` for isolated LKH and the extra multi-objective suite. The subsequent change only makes the SciPy import conditional. Each runner revision has separate provenance. Keep original and reviewed builds in separate reports.

~~~sh
python "$R/fetch_instances.py" "$DATA"
python "$R/run.py" --data "$DATA" --track cons --out new-cons.jsonl
python "$R/run.py" --data "$DATA" --track mo --out new-mo.jsonl
python "$R/run.py" --data "$DATA" --track holdout --out new-holdout.jsonl
python "$R/run.py" --data "$DATA" --track tsp --instances fl1577 rat783 pcb1173 d1291 pr2392 --seeds 3 --out new-isolated.jsonl
for track in cvrp hgs; do
  python "$R/run.py" --data "$DATA" --track "$track" --instances X-n1001-k43 X-n819-k171 X-n195-k51 --seeds 3 --out "new-$track.jsonl"
done
python "$R/run.py" --data "$DATA" --track bbo --instances ODE-DuffingVdP-8D NoisyHartmann6 RotRosenbrock-10D --seeds 3 --out new-bbo.jsonl
python "$R/run.py" --data "$DATA" --track bbo --instances HGB-Tuning-6D --solvers libga_bo botorch_logei optuna_tpe --seeds 2 --out new-hgb.jsonl
python "$R/analyze.py" original-tracks.md new-{bbo,hgb,cons,mo,cvrp,hgs}.jsonl
python "$R/analyze.py" additional-tracks.md new-{holdout,isolated}.jsonl
python ../ab_report.py recheck.jsonl serial.jsonl
python ../hard_cmp.py main,final hardold.jsonl hardnew.jsonl
python ../real_cmp.py main,final base-cons.jsonl new-cons.jsonl
~~~

Repeat the constrained command with the main wheel for base-cons.jsonl. For each header set compile the same v8_2_hard_quality/hard_bench.cpp with `g++ -O3 -DNDEBUG -std=c++17 -pthread -Iinclude` and pass the output JSONL path to the executable. For routing A/B set LIBGA_DATA_DIR and LIBGA_REALISTIC_DIR. Use ab_pool.py with main and final wheel directories, the instances and seconds in the two JSONL files, and the seed ranges and worker counts above.

The usual California Housing download returned HTTP 403. This run used the [Keras archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/california_housing.npz) (SHA-256 `1a2e3a52e0398de6463aebe6f4a8da34fb21fbb6b934cf88c3425e766f2a1a6f`). The 20,640 unshuffled rows were converted to float64, restoring the original decimal precision of coordinates (2 places) and income (4 places) before applying scikit-learn's column ordering and transformations. Treat these two seeds as a within-run comparison. Byte equivalence to the original Figshare input was not verified.
