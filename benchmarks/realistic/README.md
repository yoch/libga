# Realistic comparison against specialised solvers

The earlier campaigns compared libga with general-purpose libraries (SciPy, Optuna, OR-Tools) on small problems whose objectives evaluate in microseconds. This suite compares libga with specialised solvers, on **standard instances of realistic size** and, for black-box optimization, on **objectives with a real cost**.

| Track | Problems | Competitors | Budget |
|---|---|---|---|
| 1. TSP | 9 TSPLIB instances, 442–13,509 cities (proven optima) | LKH-3 (3.0.8, via `elkai`) | Equal wall-clock time, 0.5–120 s |
| 2. CVRP | 10 CVRPLIB set X instances, 147–1,000 customers (best known solutions) | PyVRP 0.14 (iterated local search, ILS), optional HGS-CVRP via hygese | Equal wall-clock time, 5 and 30 s |
| 3. Expensive black-box | ODE parameter identification (8D), noisy Hartmann6, rotated Rosenbrock 10D, **gradient-boosting hyperparameter tuning on California Housing** (6D, 0.1–0.4 s per evaluation) | BoTorch (GP + LogEI), Optuna GP and TPE, pycma, Nevergrad NGOpt, random search | 100–150 evaluations |
| 4. Constrained design | Spring, pressure vessel, welded beam, g08 | SciPy COBYQA (restarted until the budget is spent), Optuna TPE with constraints, random search | 150 evaluations |
| 5. Multi-objective | ZDT1–3, DTLZ2 (3 objectives); holdout WFG4, WFG9, DTLZ1, DTLZ3 | pymoo NSGA-II and MOEA/D | 200 evaluations (8 variables) and 10,000 evaluations (standard sizes) |

## Results (reference run, Apple M5 Pro)

Full tables: [REPORT.md](REPORT.md). libga and the harness built from `main` at `b902c25` (V9.1 headers, Python bindings 8.1.0).

| Track | Result for libga |
|---|---|
| TSP vs LKH-3 | LKH-3 is better: 11 wins, 14 ties, 54 losses over 79 paired runs. Up to ~1,600 cities libga's median stays within 0.28% of the optimum and beats LKH-3 on `d1291` (2 s) and `fl1577` (2 and 10 s; at 2 s LKH-3 is bimodal, +0.09% or about +2.4% depending on the seed). From 2,392 cities on, LKH-3 wins every run (libga +0.24% to +0.77%, LKH-3 ≤ +0.03%). |
| CVRP vs PyVRP | PyVRP is better: 20 wins, 1 tie, 39 losses over 60 paired runs. libga wins most seeds on `X-n148` and `X-n655`, and at 5 s on `X-n195`, `X-n289`, `X-n524` and `X-n819`. The gap grows with size and time (`X-n1001`, 30 s: +2.59% vs +1.41%). |
| CVRP vs HGS-CVRP | HGS-CVRP is better: 17 wins, 6 ties, 37 losses over 60 paired runs. libga wins on `X-n289` (5 s), `X-n655` and `X-n1001` (both budgets). |
| Expensive black-box | BoTorch has the best mean rank (2.25), then libga `SurrogateSepCmaEs` and Optuna GP (3.5). On the real tuning problem the medians are within 0.2% (0.4580 vs 0.4571), but BoTorch adds 14 s of optimizer time per 100 evaluations against 0.002–0.010 s for libga. Nevergrad wins rotated Rosenbrock (1.1); libga `BayesOpt` is second (98), far ahead of BoTorch (1,855). |
| Constrained design | `ConstrainedBayesOpt` is best on spring, vessel and welded beam (median gap +1.7%, +2.6%, +0.5%), 10/10 feasible. On `g08`, Optuna TPE and `ConstrainedLShade` are better. |
| Multi-objective vs pymoo | libga leads on median IGD+ and HV in eight configurations of four problems: `SurrogateMoeaD` at 200 evaluations (IGD+ 1.2–4.3× lower than the best pymoo algorithm), `MoeaD` at 10,000 evaluations (IGD+ 1.2–9× lower, 1.5–14× faster). On the holdout problems `SurrogateMoeaD` leads on WFG4 and WFG9; pymoo MOEA/D leads on DTLZ1 and DTLZ3. |

The previous reference run, libga at `2c5d37c` (V8.3), is kept in [results.jsonl](results.jsonl) and [REPORT-v8.3.md](REPORT-v8.3.md). Between the two runs, libga's wins against PyVRP went from 16 to 20, with lower median gaps on most instances (V9.0 CVRP local search). In TSP, medians improved on `rat783`, `pcb1173` and `fl1577` and worsened on `pcb442` (0.5 s) and `pr1002`; equal-time TSP runs are noisy (the code for 2,392 cities and more did not change). The continuous results are unchanged except for `ConstrainedBayesOpt`, which improved on spring, vessel and beam.

## Rules

- **Settings.** The runner fixes pymoo populations and neighbourhoods, enables multivariate TPE, restarts COBYQA, and uses a Sobol initial design for BoTorch.
- **Independent verification.** Every TSP tour, CVRP solution and objective value is recomputed by the harness. A mismatch stops the run.
- **Equal time on one thread for the routing tracks.** The competitor runs first. libga then targets the wall time the competitor actually used, including its preprocessing. Both run on one thread.
- **Equal evaluations for the continuous tracks.** The harness counts evaluations and stops any solver that tries to exceed the budget. The recommended point is the best observed point for every solver. On the noisy problem it is scored on the noise-free function.
- **Seeds.** 5 seeds per TSP cell (3 on rl5915 and usa13509), 3 per CVRP cell, 10 for the continuous problems (5 for the tuning problem).
- **Single-threaded numerics.** `OMP_NUM_THREADS=1` and `torch.set_num_threads(1)` for all libraries.

### Interpreting new runs

- Keep the Mac JSONL immutable. The analyzer maps its legacy `pyvrp_hgs` label to `pyvrp_ils` for PyVRP 0.14.1. The separate `hgs` track uses HGS-CVRP (`pip install hygese==0.1.0`). Each routing comparison has its own measured wall budget. LKH runs in a fresh process per seed. Process startup is excluded. A missing tour counts as a loss and is excluded from gap medians. Invalid permutations stop the campaign.
- In 21 historical constrained trials the cache saw only 146–149 distinct points. New runs continue libga until 150 unique joint evaluations are recorded. `calls` includes cache hits and separate objective and constraint queries. The analyzer rejects budget shortfalls, duplicate records, unpaired seeds and mixed builds. Compare different builds in separate reports.
- Use `--track holdout` for WFG4, WFG9, DTLZ1 and DTLZ3 at 200 evaluations. Freeze solver choices before inspecting these results. Use IGD+ when no points dominate the HV reference. On historical ZDT2-8D the median HV of 0.11 can be achieved with just the extreme point (0, 1). It gives little evidence of front coverage.
- Seeds on the same instance are repeated observations. Report per-instance medians and paired outcomes. Avoid generalizing from pooled seed wins or selecting a parameter on its validation data.

## Limits

- LKH-3 is called through `elkai` (LKH-3.0.8 with its I/O adapted for a library call); the search code is the original. It uses `RUNS = 1`, unlimited trials and `TOTAL_TIME_LIMIT`, its standard time-limited mode.
- The routing budgets are short (0.5–120 s). Published CVRP results use much longer runs (often `n × 2.4 s`).
- libga's V8.2/V8.3 engines (`ParallelIslandEngine`, `CovCmaEs`, `PowellPolisher`, noisy `BayesOpt`) are not in this suite: their Python bindings came after the reference run.
- Nevergrad `NGOpt` starts at the centre of the domain and, at these budgets, repeats its deterministic trajectories: its results on deterministic objectives did not change across seeds.
- LKH-3 needs a preprocessing phase before its first tour (2.3 s on pr2392, 15 s on rl5915, 90 s on usa13509 on the reference machine). The TSP budgets of these instances leave it that time; with less, LKH returns no tour while libga already has one.
- "Best observed point" penalises model-based methods on the noisy problem; BoTorch and libga `BayesOpt` would normally recommend the point of best posterior mean.
- Up to three campaign processes (TSP, CVRP, continuous tracks) ran concurrently, each on one core, on a 15-core machine (Apple M5 Pro).

## Reproduce

```sh
python3.12 -m venv venv && . venv/bin/activate
pip install -r benchmarks/realistic/requirements-macos.txt
pip install .                                      # libga Python bindings
python benchmarks/realistic/fetch_instances.py     # TSPLIB + CVRPLIB, SHA-256 checked
python benchmarks/realistic/run.py --track tsp --track cvrp --out comb.jsonl
python benchmarks/realistic/run.py --track bbo --track cons --track mo --out cont.jsonl
python benchmarks/realistic/analyze.py local-report.md comb.jsonl cont.jsonl
python benchmarks/realistic/run.py --track holdout --out holdout.jsonl
python -O benchmarks/realistic/test_realistic.py
```

`run.py` appends one JSON line per run and skips runs already in the file, so an interrupted campaign resumes where it stopped. [REPORT.md](REPORT.md) and [results-v9.1.jsonl](results-v9.1.jsonl) are the reference run on Apple Silicon (TSP, CVRP + HGS and continuous + holdout tracks run as three concurrent processes, then concatenated). [REPORT-v8.3.md](REPORT-v8.3.md) and [results.jsonl](results.jsonl) are the earlier V8.3 run; during that run only the TSP budgets of pr2392, rl5915 and usa13509 changed (commits `33f40cb` → `bf0488b`).
