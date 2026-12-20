"""Compare strictly paired runs: hard_cmp.py main,variant main.jsonl variant.jsonl."""
import json
import math
import statistics as st
import sys
from collections import defaultdict


def load(path, realistic):
    data = defaultdict(dict)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if realistic:
                if r["solver"] not in ("libga_bo", "libga_cbo"):
                    continue
                budget = r["budget"]
                if r.get("evaluations", budget) != budget:
                    raise ValueError(f"short evaluation budget in {path}")
            else:
                if "Bayes" not in r["solver"] or not r["track"].startswith(("track1", "track2_constrained")):
                    continue
                budget = r["budget_evals"]
                if r["evals"] != budget:
                    raise ValueError(f"short evaluation budget in {path}")
            key = r["problem"], r["solver"], budget
            if r["seed"] in data[key]:
                raise ValueError(f"duplicate {key} in {path}")
            score = r["score"] if r.get("feasible", True) else None
            if score is not None and not math.isfinite(score):
                raise ValueError(f"nonfinite score in {path}")
            data[key][r["seed"]] = score
    if not data:
        raise ValueError(f"no matching rows in {path}")
    return data


def compare(args, realistic=False):
    names, paths = args[0].split(","), args[1:]
    if len(names) != len(paths) or len(set(names)) != len(names) or len(paths) < 2:
        raise ValueError("pass one distinct name per file and at least two files")
    runs = [load(path, realistic) for path in paths]
    base = runs[0]
    if any(run.keys() != base.keys() for run in runs):
        raise ValueError("problems, solvers or budgets differ")
    print("problem/solver | " + " | ".join(names) + " || W/T/L vs " + names[0])
    totals = [[0, 0, 0] for _ in runs[1:]]
    for key, ref in sorted(base.items()):
        scores = [run[key] for run in runs]
        if any(row.keys() != ref.keys() for row in scores):
            raise ValueError(f"unpaired seeds {key}")
        medians = []
        for row in scores:
            feasible = [v for v in row.values() if v is not None]
            medians.append(f"{st.median(feasible):.6g}" if feasible else "—")
        pairs = []
        for row, total in zip(scores[1:], totals):
            counts = [0, 0, 0]
            for seed, old in ref.items():
                new = row[seed]
                if old is None or new is None:
                    idx = 1 if old is new else (0 if old is None else 2)
                else:
                    idx = 0 if new < old - 1e-12 else 2 if new > old + 1e-12 else 1
                counts[idx] += 1
                total[idx] += 1
            pairs.append("/".join(map(str, counts)))
        print(f"{key[0]}/{key[1]} | " + " | ".join(medians) + " || " + " ".join(pairs))
    print("Total W/T/L", dict(zip(names[1:], totals)))


if __name__ == "__main__":
    compare(sys.argv[1:])
