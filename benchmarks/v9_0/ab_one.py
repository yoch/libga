"""One libga run: ab_one.py BENCHDIR DATADIR kind instance seed seconds -> JSON line on stdout."""
import json, sys, time
from pathlib import Path
bench, data, kind, inst, seed, sec = sys.argv[1:7]
sys.path.insert(0, bench)
import numpy as np, libga, run as R
data, seed, sec = Path(data), int(seed), float(sec)
t0 = time.perf_counter()
if kind == "tsp":
    pts = R.read_tsplib(data / "tsplib" / f"{inst}.tsp.gz")
    s = libga.TspSolver(pts, integer_distances=True, seed=seed)
    build = time.perf_counter() - t0
    s.run(libga.Budget.from_seconds(max(0.0, sec - build)))
    score = R.tour_length_euc2d(pts, [int(v) for v in s.best])
    ref = R.TSP_OPT[inst]
else:
    coords, dem, cap = R.read_cvrplib(data / "cvrplib" / f"{inst}.vrp")
    custs = np.column_stack([coords[1:], dem[1:].astype(np.float64)])
    s = libga.CvrpSolver(float(coords[0, 0]), float(coords[0, 1]), custs, cap, integer_distances=True, seed=seed)
    build = time.perf_counter() - t0
    s.run(libga.Budget.from_seconds(max(0.0, sec - build)))
    sol = s.decoded_solution()
    score = R.cvrp_cost(coords, dem, cap, [[int(v) for v in r] for r in sol["routes"]])
    ref = R.CVRP_BKS[inst]
print(json.dumps(dict(headers_digest=libga.__headers_digest__, kind=kind, inst=inst, seed=seed, sec=sec, score=score,
                      gap_pct=100.0 * (score - ref) / ref, build_s=build, wall_s=time.perf_counter() - t0)))
