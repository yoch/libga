#!/usr/bin/env python3
"""Builds REPORT.md from the JSONL results of run.py (standard library only).

usage: analyze.py OUT.md RESULTS.jsonl [RESULTS.jsonl ...] [--commit SHA]
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

LIBGA = "libga"


def load(paths):
    rows, prov = {}, []
    for p in paths:
        header = None
        for line in Path(p).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["track"] == "provenance":
                header = {k: v for k, v in r.items() if k != "time"}
                if not header.get("libga_build") or (prov and header != prov[0]):
                    raise ValueError(f"incompatible provenance in {p}")
                prov.append(header)
                continue
            if not header:
                raise ValueError(f"missing provenance in {p}")
            # The original Mac campaign used this incorrect label for PyVRP 0.14.1.
            if r["solver"] == "pyvrp_hgs" and header["packages"]["pyvrp"] == "0.14.1":
                r["solver"] = "pyvrp_ils"
            key = (r["track"], r["problem"], r["budget"], r["solver"], r["seed"])
            if key in rows:
                raise ValueError(f"duplicate run {key}")
            if r["track"] in ("tsp", "cvrp", "hgs") and (
                    not math.isfinite(r["wall_s"]) or r["wall_s"] <= 0):
                raise ValueError(f"invalid elapsed time {key}")
            if r.get("no_tour"):
                if r["solver"] != "lkh3" or r["score"] is not None:
                    raise ValueError(f"invalid no-tour record {key}")
            elif r["track"] == "mo":
                if not all(math.isfinite(r[k]) for k in ("hv", "igd_plus")):
                    raise ValueError(f"invalid metrics {key}")
            elif r.get("feasible", True) and (r["score"] is None or not math.isfinite(r["score"])):
                raise ValueError(f"invalid score {key}")
            if r["track"] in ("cons", "mo"):
                if r["evaluations"] != r["budget"] and (header.get("runner_sha256") or
                        r["track"] != "cons" or not 0 < r["evaluations"] < r["budget"]):
                    raise ValueError(f"evaluation budget mismatch {key}")
            rows[key] = r
    if not rows:
        raise ValueError("empty campaign")
    cells = by(rows.values(), "track", "problem", "budget")
    for cell, runs in cells.items():
        seeds = [{r["seed"] for r in group} for group in by(runs, "solver").values()]
        if any(group != seeds[0] for group in seeds):
            raise ValueError(f"unpaired seeds {cell}")
    return list(rows.values()), prov


def med(v):
    return st.median(v) if v else float("nan")


def q(v, p):
    v = sorted(v)
    if not v:
        return float("nan")
    k = (len(v) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def fmt(x, digits=4):
    if x is None or x != x:
        return "–"
    a = abs(x)
    if a != 0 and (a >= 1e5 or a < 1e-3):
        return f"{x:.3e}"
    if a >= 100:
        return f"{x:,.1f}"
    return f"{x:.{digits}f}"


def by(rows, *keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys) if len(keys) > 1 else r[keys[0]]].append(r)
    return out


def paired(rows_a, rows_b, key="score"):
    """wins/ties/losses of a over b, minimisation, paired by seed."""
    b = {r["seed"]: r for r in rows_b}
    if set(b) != {r["seed"] for r in rows_a}:
        raise ValueError("unpaired seeds")
    w = t = l = 0
    for r in rows_a:
        other = b[r["seed"]]
        if other.get("no_tour"):
            w += 1
        elif r[key] < other[key] - 1e-12:
            w += 1
        elif r[key] > other[key] + 1e-12:
            l += 1
        else:
            t += 1
    return f"{w}/{t}/{l}"


def section_routing(rows, track, ours, theirs, ref_name, out):
    tr = [r for r in rows if r["track"] == track]
    if not tr:
        return
    g = by(tr, "problem", "budget", "solver")
    probs = sorted({(r["n"], r["problem"]) for r in tr})
    out.append(f"| Instance | n | Time (s) | {theirs} median gap | {ours} median gap | {ours} best gap | "
               f"{ours} W/T/L vs {theirs} | Seeds | No tour |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    tot = [0, 0, 0]
    for n, p in probs:
        for b in sorted({r["budget"] for r in tr if r["problem"] == p}):
            a, c = g.get((p, b, ours), []), g.get((p, b, theirs), [])
            if not a or not c:
                raise ValueError(f"missing solver for {p} at {b}")
            gaps = [r["gap_pct"] for r in c if not r.get("no_tour")]
            gap = f"{med(gaps):+.2f}%" if gaps else "—"
            targets = {r["seed"]: r["wall_s"] for r in c}
            for r in a:
                if r.get("target_wall_s") != targets.get(r["seed"]):
                    raise ValueError(f"unmatched wall budget for {p} at {b}")
            wtl = paired(a, c)
            for i, v in enumerate(wtl.split("/")):
                tot[i] += int(v)
            out.append(f"| `{p}` | {n:,} | {b:g} | {gap} | "
                       f"{med([r['gap_pct'] for r in a]):+.2f}% | {min(r['gap_pct'] for r in a):+.2f}% | "
                       f"{wtl} | {len(a)} | {len(c) - len(gaps)} |")
    out.append("")
    out.append(f"Gap to the {ref_name}. W/T/L: paired seeds where {ours} is better / equal / worse. "
               f"Overall: **{tot[0]} wins, {tot[1]} ties, {tot[2]} losses**.")
    out.append("")


def section_bbo(rows, out):
    tr = [r for r in rows if r["track"] == "bbo"]
    if not tr:
        return
    ranks = defaultdict(list)
    for p in sorted({r["problem"] for r in tr}, key=lambda s: [r["problem"] for r in tr].index(s)):
        pr = [r for r in tr if r["problem"] == p]
        B = pr[0]["budget"]
        g = by(pr, "solver")
        out.append(f"#### {p} ({B} evaluations, {len({r['seed'] for r in pr})} seeds)")
        out.append("")
        out.append("| Solver | Median (↓) | IQR | Best | Median @50% | Optimizer overhead (s) | "
                   "Objective time (s) | Total @1 s/eval (s) |")
        out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        meds = {s: med([r["score"] for r in v]) for s, v in g.items()}
        order = sorted(g, key=lambda s: meds[s])
        for s in order:
            tied = [i + 1 for i, other in enumerate(order) if meds[other] == meds[s]]
            ranks[s].append(st.mean(tied))
        for s in order:
            v = g[s]
            sc = [r["score"] for r in v]
            ov = med([r["overhead_s"] for r in v])
            name = f"**{s}**" if s.startswith(LIBGA) else s
            out.append(f"| {name} | {fmt(meds[s])} | [{fmt(q(sc, .25))} ; {fmt(q(sc, .75))}] | {fmt(min(sc))} | "
                       f"{fmt(med([r['anytime']['50'] for r in v]))} | {ov:.3f} | "
                       f"{med([r['objective_s'] for r in v]):.2f} | {ov + B:,.0f} |")
        out.append("")
    if any(len(v) != len({r["problem"] for r in tr}) for v in ranks.values()):
        out.append("Mean ranks omitted because solver coverage differs across problems.\n")
        return
    out.append("#### Mean rank of the median score across the problems (1 = best)")
    out.append("")
    out.append("| Solver | Mean rank | Ranks |")
    out.append("|---|---:|---|")
    for s in sorted(ranks, key=lambda s: st.mean(ranks[s])):
        name = f"**{s}**" if s.startswith(LIBGA) else s
        out.append(f"| {name} | {st.mean(ranks[s]):.2f} | {', '.join(f'{v:g}' for v in ranks[s])} |")
    out.append("")


def section_cons(rows, out):
    tr = [r for r in rows if r["track"] == "cons"]
    if not tr:
        return
    out.append("| Problem | Solver | Feasible | Median best feasible (↓) | Median gap to best known | "
               "Best | Wall (s) |")
    out.append("|---|---|---:|---:|---:|---:|---:|")
    for p in sorted({r["problem"] for r in tr}, key=lambda s: [r["problem"] for r in tr].index(s)):
        g = by([r for r in tr if r["problem"] == p], "solver")

        def keyf(s):
            f = [r["score"] for r in g[s] if r["feasible"]]
            return (-len(f), med(f) if f else float("inf"))
        for s in sorted(g, key=keyf):
            v = g[s]
            f = [r["score"] for r in v if r["feasible"]]
            gaps = [r["gap_pct"] for r in v if r["feasible"]]
            name = f"**{s}**" if s.startswith(LIBGA) else s
            out.append(f"| `{p}` | {name} | {len(f)}/{len(v)} | {fmt(med(f)) if f else '–'} | "
                       f"{(f'{med(gaps):+.2f}%') if gaps else '–'} | {fmt(min(f)) if f else '–'} | "
                       f"{med([r['wall_s'] for r in v]):.3f} |")
    out.append("")


def section_mo(rows, out):
    tr = [r for r in rows if r["track"] == "mo"]
    if not tr:
        return
    out.append("| Problem | Evaluations | Solver | Median IGD+ (↓) | IQR | Median HV (↑) | Wall (s) |")
    out.append("|---|---:|---|---:|---:|---:|---:|")
    for (p, b) in sorted({(r["problem"], r["budget"]) for r in tr}, key=lambda t: (t[1], t[0])):
        g = by([r for r in tr if r["problem"] == p and r["budget"] == b], "solver")
        for s in sorted(g, key=lambda s: med([r["igd_plus"] for r in g[s]])):
            v = g[s]
            ig = [r["igd_plus"] for r in v]
            name = f"**{s}**" if s.startswith(LIBGA) else s
            out.append(f"| `{p}` | {b:,} | {name} | {fmt(med(ig))} | [{fmt(q(ig, .25))} ; {fmt(q(ig, .75))}] | "
                       f"{fmt(med([r['hv'] for r in v]))} | {med([r['wall_s'] for r in v]):.3f} |")
    out.append("")


def main():
    args = sys.argv[1:]
    commit = None
    if "--commit" in args:
        i = args.index("--commit")
        commit = args[i + 1]
        del args[i:i + 2]
    out_path, paths = Path(args[0]), args[1:]
    rows, prov = load(paths)
    p = prov[-1] if prov else {}
    out = ["# libga — Realistic comparison against specialised solvers", ""]
    if p:
        pk = ", ".join(f"{k} {v}" for k, v in sorted(p["packages"].items()) if v)
        out += [f"> Reference run: {p['platform']}, Python {p['python']}"
                + (f", harness at `{commit}`" if commit else "") + f". Packages: {pk}.", ""]
    out += [
        "Settings and exceptions are documented in the runner. Routing solutions are checked by "
        "the harness. Routing tracks run at **equal wall-clock time on one thread**: the competitor runs first, and "
        "libga targets the time the competitor actually used. Continuous tracks use a **fixed budget of "
        "evaluations**; the recommended point is the best observed point for every solver, scored on the true "
        "(noise-free) objective. See [README.md](README.md) for the method and its limits.",
        "",
        "## Track 1 — TSP vs LKH-3 (TSPLIB, 442–13,509 cities)",
        "",
    ]
    short = [r for r in rows if r["track"] == "cons" and r["evaluations"] < r["budget"]]
    if short:
        out[4:4] = [f"Historical exception — {len(short)} constrained runs used "
                    f"{min(r['evaluations'] for r in short)}–{max(r['evaluations'] for r in short)} distinct evaluations.", ""]
    section_routing(rows, "tsp", "libga_tsp", "lkh3", "proven optimum", out)
    out += ["## Track 2 — CVRP vs PyVRP / ILS (CVRPLIB set X, 147–1,000 customers)", ""]
    section_routing(rows, "cvrp", "libga_cvrp", "pyvrp_ils", "best known solution (BKS)", out)
    if any(r["track"] == "hgs" for r in rows):
        out += ["### CVRP vs HGS-CVRP (hygese)", ""]
        section_routing(rows, "hgs", "libga_cvrp", "hgs_cvrp", "best known solution (BKS)", out)
    out += ["## Track 3 — Expensive black-box optimization (fixed evaluations)", "",
            "*Optimizer overhead* is the wall time minus the time spent in the objective. *Total @1 s/eval* is "
            "the projected run time if one evaluation took one second.", ""]
    section_bbo(rows, out)
    out += ["## Track 4 — Constrained engineering design (150 evaluations)", ""]
    section_cons(rows, out)
    out += ["## Track 5 — Multi-objective optimization", "",
            "200 evaluations on 8-variable problems (expensive regime) and 10,000 evaluations on the standard "
            "sizes (cheap regime). IGD+ is measured against the analytical Pareto front, on all evaluated points.", ""]
    section_mo(rows, out)
    out_path.write_text("\n".join(out).rstrip() + "\n")


if __name__ == "__main__":
    main()
