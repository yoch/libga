"""Paired routing report. Each input file is one complete comparison."""
import json
import statistics as st
import sys
from pathlib import Path
from collections import defaultdict


def report(path):
    groups = defaultdict(dict)
    digests = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if digests.setdefault(r["variant"], r.get("headers_digest")) != r.get("headers_digest"):
            raise ValueError(f"mixed builds in {path}")
        key = r["kind"], r["inst"], r["sec"]
        scores = groups[key].setdefault(r["variant"], {})
        if "error" in r or r["seed"] in scores:
            raise ValueError(f"failed or duplicate run: {r}")
        scores[r["seed"]] = r["gap_pct"]
    if not groups:
        raise ValueError("empty comparison")
    variants = sorted({v for group in groups.values() for v in group})
    if "main" not in variants or len(variants) < 2:
        raise ValueError("expected main and a candidate")
    challengers = [v for v in variants if v != "main"]
    print("| inst | sec | " + " | ".join(f"{v} gap %" for v in variants)
          + " | " + " | ".join(f"{v} W/T/L vs main" for v in challengers) + " |")
    for (kind, inst, sec), group in sorted(groups.items()):
        if set(group) != set(variants) or any(g.keys() != group["main"].keys() for g in group.values()):
            raise ValueError(f"unpaired {inst} at {sec}s")
        aggregate = st.mean if kind == "tsp" else st.median
        cells = [f"{aggregate(group[v].values()):.3f}" for v in variants]
        for v in challengers:
            delta = [group[v][s] - old for s, old in group["main"].items()]
            wins = sum(d < -1e-9 for d in delta)
            losses = sum(d > 1e-9 for d in delta)
            cells.append(f"{wins}/{len(delta)-wins-losses}/{losses}")
        print(f"| {inst} | {sec:g} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        report(filename)
