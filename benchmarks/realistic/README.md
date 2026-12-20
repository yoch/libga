# Realistic comparison against specialised solvers

The earlier campaigns compared libga with general-purpose libraries (SciPy, Optuna, OR-Tools) on small problems whose objectives evaluate in microseconds. This suite compares libga with **the reference solver of each field**, on **standard instances of realistic size** and, for black-box optimization, on **objectives with a real cost**.

| Track | Problems | Competitors | Budget |
|---|---|---|---|
| 1. TSP | 9 TSPLIB instances, 442–13,509 cities (proven optima) | LKH-3 (3.0.8, via `elkai`) | Equal wall-clock time, 0.5–60 s |
| 2. CVRP | 10 CVRPLIB set X instances, 147–1,000 customers (best known solutions) | PyVRP (hybrid genetic search, HGS) | Equal wall-clock time, 5 and 30 s |
| 3. Expensive black-box | ODE parameter identification (8D), noisy Hartmann6, rotated Rosenbrock 10D, **gradient-boosting hyperparameter tuning on California Housing** (6D, 0.1–0.4 s per evaluation) | BoTorch (GP + LogEI), Optuna GP and TPE, pycma, Nevergrad NGOpt, random search | 100–150 evaluations |
| 4. Constrained design | Spring, pressure vessel, welded beam, g08 | SciPy COBYQA (restarted until the budget is spent), Optuna TPE with constraints, random search | 150 evaluations |
| 5. Multi-objective | ZDT1–3, DTLZ2 (3 objectives) | pymoo NSGA-II and MOEA/D | 200 evaluations (8 variables) and 10,000 evaluations (standard sizes) |

## Rules

- **Default settings everywhere.** No library is tuned, libga included. The only choices are those any user must make (population size for pymoo, a starting point for COBYQA and pycma, the initial design of BoTorch: 2·d Sobol points).
- **Independent verification.** Every TSP tour, CVRP solution and objective value is recomputed by the harness. A mismatch stops the run.
- **Equal time on one thread for the routing tracks.** The competitor runs first. libga then gets exactly the wall time the competitor actually used, including its preprocessing. Both run on one thread.
- **Equal evaluations for the continuous tracks.** The harness counts evaluations and stops any solver that tries to exceed the budget. The recommended point is the best observed point for every solver. On the noisy problem it is scored on the noise-free function.
- **Seeds.** 5 seeds per TSP cell, 3 per CVRP cell, 10 for the continuous problems (5 for the tuning problem).
- **Single-threaded numerics.** `OMP_NUM_THREADS=1` and `torch.set_num_threads(1)` for all libraries.

## Limits

- LKH-3 is called through `elkai` (LKH-3.0.8 with its I/O adapted for a library call); the search code is the original. It uses `RUNS = 1`, unlimited trials and `TOTAL_TIME_LIMIT`, its standard time-limited mode.
- The routing budgets are short (0.5–60 s). Published CVRP results use much longer runs (often `n × 2.4 s`).
- libga's V8.2/V8.3 engines (`ParallelIslandEngine`, `CovCmaEs`, `PowellPolisher`, noisy `BayesOpt`) are not exposed in Python yet, so they are not in this suite.
- Nevergrad `NGOpt` starts at the centre of the domain and, at these budgets, is deterministic: its results do not change with the seed.
- LKH-3 needs a preprocessing phase before its first tour (2.3 s on pr2392, 15 s on rl5915, 90 s on usa13509 on the reference machine). The TSP budgets of these instances leave it that time; with less, LKH returns no tour while libga already has one.
- "Best observed point" penalises model-based methods on the noisy problem; BoTorch and libga `BayesOpt` would normally recommend the point of best posterior mean.
- The two campaign processes (routing, continuous) ran concurrently, each on one core, on a 15-core machine.

## Reproduce

```sh
python3.12 -m venv venv && . venv/bin/activate
pip install -r benchmarks/realistic/requirements-macos.txt
pip install .                                      # libga Python bindings
python benchmarks/realistic/fetch_instances.py     # TSPLIB + CVRPLIB, SHA-256 checked
python benchmarks/realistic/run.py --track tsp --track cvrp --out comb.jsonl
python benchmarks/realistic/run.py --track bbo --track cons --track mo --out cont.jsonl
python benchmarks/realistic/analyze.py REPORT.md comb.jsonl cont.jsonl
```

`run.py` appends one JSON line per run and skips runs already in the file, so an interrupted campaign resumes where it stopped. [REPORT.md](REPORT.md) is the reference run on Apple Silicon.
