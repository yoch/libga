"""Check complete paired blocks and write descriptive and multiplicity-adjusted results."""

import csv, gzip, json, sys
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest

data = defaultdict(dict)
with gzip.open(sys.argv[1], "rt") as f:
    build = json.loads(next(f))
    if "libga" not in build:
        raise ValueError("Missing build metadata")
    for row in map(json.loads, f):
        key = row["problem"], row["dim"], row["budget"], row["solver"]
        g = data[key]
        if row["seed"] in g or not np.isfinite(row["igd"]) or row["igd"] <= 0:
            raise ValueError(row)
        g[row["seed"]] = row
seeds = list(range(1001, 1041))
keys = sorted({(p, d, b) for p, d, b, s in data})
if (
    len(keys) != 70
    or len(data) != 388
    or any(sorted(g) != seeds for g in data.values())
):
    raise ValueError("Incomplete validation grid")


def arr(k, s, metric="igd"):
    return np.array([data[(*k, s)][i][metric] for i in seeds])


def write(name, rows):
    with open(name, "w", newline="") as f:
        csvout = csv.DictWriter(f, fieldnames=list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)


def adjust(rows):
    order = sorted(rows, key=lambda r: r["p_sign"])
    peak = 0
    for j, row in enumerate(order):
        peak = max(peak, min(1.0, row["p_sign"] * (len(rows) - j)))
        row["p_holm"] = peak


def test(x, y):
    wins = int((x < y).sum())
    losses = int((x > y).sum())
    return dict(
        wins=wins,
        ties=len(x) - wins - losses,
        losses=losses,
        p_sign=binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
    )


rows = []
stats = []
ix = np.random.default_rng(16).integers(0, len(seeds), (10000, len(seeds)))
for k in keys:
    p, d, b = k
    x = arr(k, "compact")
    for s in sorted(s for a, n, t, s in data if (a, n, t) == k):
        y = arr(k, s)
        stats.append(
            dict(
                problem=p,
                dim=d,
                budget=b,
                solver=s,
                median_igd=np.median(y),
                mean_igd=np.mean(y),
                median_hv=np.median(arr(k, s, "hv")),
                median_front=np.median(arr(k, s, "front")),
                median_unique=np.median(arr(k, s, "unique")),
            )
        )
        if s == "compact":
            continue
        diff = np.median(x[ix], axis=1) - np.median(y[ix], axis=1)
        lo, hi = np.quantile(diff, [0.025, 0.975])
        rows.append(
            dict(
                problem=p,
                dim=d,
                budget=b,
                vs=s,
                compact=np.median(x),
                reference=np.median(y),
                gain_pct=100 * (1 - np.median(x) / np.median(y)),
                delta_low=lo,
                delta_high=hi,
                **test(x, y),
                p_holm=""
            )
        )
main = ["dtlz1", "dtlz3"]
for s in ["p21", "p6", "p91", "mixed", "sbx"]:
    adjust([r for r in rows if r["problem"] in main and r["vs"] == s])
write("paired.csv", rows)
write("medians.csv", stats)
# The seed is the resampling unit. Do not count nested budgets as separate replicates.
agg = []
for s in ["p21", "p6", "p91", "mixed", "sbx"]:
    for p in main:
        block = [k for k in keys if k[0] == p and k[1] != 8 and k[2] != 200]
        if len(block) != 9:
            raise ValueError("Incomplete generalization block")
        ratios = np.mean([np.log(arr(k, "compact") / arr(k, s)) for k in block], axis=0)
        gains = 100 * (1 - np.exp(np.mean(ratios[ix], axis=1)))
        lo, hi = np.quantile(gains, [0.025, 0.975])
        agg.append(
            dict(
                problem=p,
                vs=s,
                geometric_gain=100 * (1 - np.exp(ratios.mean())),
                lower=lo,
                upper=hi,
                **test(ratios, 0)
            )
        )
adjust(agg)
write("aggregate.csv", agg)
