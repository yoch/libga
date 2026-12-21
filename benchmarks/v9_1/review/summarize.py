"""Report median IGD+, paired signs and equal-time routing gaps from the review runs."""
from collections import defaultdict
import gzip
import json
from math import comb
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).parent
methods = ["mixed", "lattice", "lcb", "mean", "combined", "compact", "p21"]
cells = defaultdict(lambda: defaultdict(dict))
with gzip.open(HERE / "ablation.jsonl.gz") as f:
    next(f)  # build metadata
    for r in map(json.loads, f):
        key = (r["seed"] < 1000, r["problem"], r["dim"], r["budget"])
        cells[key][r["solver"]][r["seed"]] = r["igd"]

tests = []
wins = defaultdict(lambda: [0, 0, 0])
for (initial, problem, dim, budget), group in sorted(cells.items()):
    seeds = range(131, 231) if initial else range(1001, 1041)
    assert all(group[m].keys() == set(seeds) for m in methods)
    med = {m: median(group[m].values()) for m in methods}
    if initial:
        print(problem, *(f"{med[m]:.5g}" for m in methods))
        continue
    block = 0 if problem in ("dtlz1", "dtlz3") else (
        1 if problem in ("dtlz2", "dtlz4", "wfg4", "wfg9") else 2
    )
    for m in methods[1:-1]:
        wins[m][block] += med[m] < med["mixed"]
        delta = [group[m][s] - group["mixed"][s] for s in seeds]
        w, l = sum(x < 0 for x in delta), sum(x > 0 for x in delta)
        p = min(1, 2 * sum(comb(w+l, i) for i in range(min(w,l)+1)) / 2**(w+l))
        tests.append((p, m, w > l))

assert len(tests) == 310
significant = defaultdict(lambda: [0, 0])
for i, (p, m, better) in enumerate(sorted(tests)):
    if p > 0.05 / (len(tests) - i):
        break
    significant[m][int(not better)] += 1
for m in wins:
    print(m, "lower medians", wins[m], "Holm wins/losses", significant[m])

routing = defaultdict(lambda: defaultdict(dict))
with gzip.open(HERE / "routing.jsonl.gz") as f:
    for r in map(json.loads, f):
        routing[r["inst"], r["sec"]][r["variant"]][r["seed"]] = r["gap_pct"]
for key, group in sorted(routing.items()):
    value, names = (median, ["main", "prior", "pair"]) if "pair" in group else (mean, ["main", "walk"])
    assert all(group[m].keys() == set(range(51, 63)) for m in names)
    print(*key, *(f"{value(group[m].values()):.3f}" for m in names),
          "wins", *(sum(v < group[m][s] for s, v in group[names[-1]].items()) for m in names[:-1]))
