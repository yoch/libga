"""Interleave equal-time routing runs with a separate interpreter for the previous wheel."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve()
BENCH = HERE.parents[2] / "realistic"
DATA = Path(os.environ["LIBGA_DATA_DIR"])
NAMES = ["X-n195-k51", "rat783", "X-n336-k84", "pcb1173",
         "X-n819-k171", "fl1577", "X-n1001-k43", "pr2392"]


def measure(name, seed, seconds, variant):
    sys.path.insert(0, str(BENCH))
    import libga
    import numpy as np
    import run

    if name.startswith("X-"):
        path = DATA / "cvrplib" / (name + ".vrp")
        xy, dem, cap = run.read_cvrplib(path)
        customers = np.column_stack([xy[1:], dem[1:]])
        cfg = libga.CvrpConfig()
        cfg.route_pair_swap_star = variant != "main"
        ref = run.CVRP_BKS[name]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        start = time.perf_counter()
        solver = libga.CvrpSolver(*xy[0], customers, cap, True, seed, cfg)
    else:
        path = DATA / "tsplib" / (name + ".tsp.gz")
        xy = run.read_tsplib(path)
        cfg = libga.TspConfig()
        cfg.geometric_kick = variant == "walk"
        ref = run.TSP_OPT[name]
        digest = hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()
        start = time.perf_counter()
        solver = libga.TspSolver(xy, True, seed, cfg)
    solver.run(libga.Budget.from_seconds(max(0., seconds - (time.perf_counter() - start))))
    wall = time.perf_counter() - start
    if name.startswith("X-"):
        sol = solver.decoded_solution()
        score = run.cvrp_cost(xy, dem, cap, sol["routes"])
    else:
        score = run.tour_length_euc2d(xy, list(map(int, solver.best)))
    if score != solver.best_score:
        raise ValueError((name, score, solver.best_score))
    print(json.dumps(dict(inst=name, seed=seed, sec=seconds, variant=variant, score=score,
                          gap_pct=100*(score-ref)/ref, wall_s=wall, input_sha256=digest,
                          headers_digest=libga.__headers_digest__)))


def group(args):
    name, seed, sec = args
    variants = ["main", "prior", "pair"] if name.startswith("X-") else ["main", "walk"]
    i = seed % len(variants)
    rows = []
    for v in variants[i:] + variants[:i]:
        env = os.environ.copy()
        if v == "prior":
            env["PYTHONPATH"] = env["PREVIOUS_WHEEL"]
        rows.append(subprocess.check_output([sys.executable, str(HERE), name, str(seed),
                                             str(sec), v], env=env, text=True))
    return "".join(rows)


if __name__ == "__main__":
    if len(sys.argv) == 5:
        measure(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        jobs = [(n, s, t) for t in (2, 5) for s in range(51, 63) for n in NAMES]
        with ThreadPoolExecutor(6) as pool, open(sys.argv[1], "x") as out:
            for result in pool.map(group, jobs):
                out.write(result)
                out.flush()
