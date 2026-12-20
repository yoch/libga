"""Time both SWAP* modes on one CVRPLIB instance. Stream paired JSONL to stdout."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import libga
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "realistic"))
import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("instance", choices=["X-n195-k51", "X-n336-k84", "X-n819-k171", "X-n1001-k43"])
    args = parser.parse_args()
    manifest = json.loads((run.HERE / "instances.json").read_text())
    spec = next(s for s in manifest["cvrplib"] if s["name"] == args.instance)
    path = args.data / spec["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError(f"Unexpected instance digest for {path}")
    coords, dem, cap = run.read_cvrplib(path)
    cust = np.column_stack([coords[1:], dem[1:]])
    for sec in (2, 5):
        for seed in range(31, 41):
            for pair in (bool(seed % 2), not seed % 2):
                cfg = libga.CvrpConfig()
                cfg.route_pair_swap_star = pair
                start = time.perf_counter()
                solver = libga.CvrpSolver(*coords[0], cust, cap, integer_distances=True, seed=seed, config=cfg)
                solver.run(libga.Budget.from_seconds(max(0.0, sec - (time.perf_counter() - start))))
                wall = time.perf_counter() - start
                sol = solver.decoded_solution()
                score = run.cvrp_cost(coords, dem, cap, sol["routes"])
                if score != sol["cost"]:
                    raise ValueError("Decoded CVRP score mismatch")
                print(json.dumps(dict(kind="cvrp", inst=args.instance, seed=seed, sec=sec,
                                      variant="pair" if pair else "main", score=score, wall_s=wall,
                                      gap_pct=100 * (score - spec["bks"]) / spec["bks"],
                                      headers_digest=libga.__headers_digest__)), flush=True)
                del solver


if __name__ == "__main__":
    main()
