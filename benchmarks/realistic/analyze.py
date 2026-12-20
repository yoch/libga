#!/usr/bin/env python3
"""Builds REPORT.md from the JSONL results of run.py (standard library only).

usage: analyze.py OUT.md RESULTS.jsonl [RESULTS.jsonl ...] [--commit SHA]
"""
from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

LIBGA = "libga"


def load(paths):
    rows, prov = {}, []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["track"] == "provenance":
                prov.append(r)
                continue
            rows[(r["track"], r["problem"], r.get("budget"), r["solver"], r["seed"])] = r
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
    b = {r["seed"]: r[key] for r in rows_b}
    w = t = l = 0
    for r in rows_a:
        if r["seed"] not in b:
            continue
        if r[key] < b[r["seed"]] - 1e-12:
            w += 1
        elif r[key] > b[r["seed"]] + 1e-12:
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
               f"{ours} W/T/L vs {theirs} | Seeds |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    tot = [0, 0, 0]
    for n, p in probs:
        for b in sorted({r["budget"] for r in tr if r["problem"] == p}):
            a, c = g.get((p, b, ours), []), g.get((p, b, theirs), [])
            if not a or not c:
                continue
            wtl = paired(a, c)
            for i, v in enumerate(wtl.split("/")):
                tot[i] += int(v)
            out.append(f"| `{p}` | {n:,} | {b:g} | {med([r['gap_pct'] for r in c]):+.2f}% | "
                       f"{med([r['gap_pct'] for r in a]):+.2f}% | {min(r['gap_pct'] for r in a):+.2f}% | "
                       f"{wtl} | {len(a)} |")
    out.append("")
    out.append(f"Gap to the {ref_name}. W/T/L: paired seeds where {ours} is better / equal / worse. "
               f"Overall: **{tot[0]} wins, {tot[1]} ties, {tot[2]} losses**.")
    out.append("")


def section_bbo(rows, out):
    tr = [r for r in rows if r["track"] == "bbo"]
    if not tr:
        return
    solvers_all = sorted({r["solver"] for r in tr})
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
        for i, s in enumerate(order):
            ranks[s].append(i + 1)
        for s in order:
            v = g[s]
            sc = [r["score"] for r in v]
            ov = med([r["overhead_s"] for r in v])
            name = f"**{s}**" if s.startswith(LIBGA) else s
            out.append(f"| {name} | {fmt(meds[s])} | [{fmt(q(sc, .25))} ; {fmt(q(sc, .75))}] | {fmt(min(sc))} | "
                       f"{fmt(med([r['anytime']['50'] for r in v]))} | {ov:.3f} | "
                       f"{med([r['objective_s'] for r in v]):.2f} | {ov + B:,.0f} |")
        out.append("")
    out.append("#### Mean rank of the median score across the problems (1 = best)")
    out.append("")
    out.append("| Solver | Mean rank | Ranks |")
    out.append("|---|---:|---|")
    for s in sorted(ranks, key=lambda s: st.mean(ranks[s])):
        name = f"**{s}**" if s.startswith(LIBGA) else s
        out.append(f"| {name} | {st.mean(ranks[s]):.2f} | {', '.join(map(str, ranks[s]))} |")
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
        "Each library runs with its default settings. Every returned solution is re-evaluated independently by "
        "the harness. Routing tracks run at **equal wall-clock time on one thread**: the competitor runs first, and "
        "libga gets exactly the time the competitor actually used. Continuous tracks use a **fixed number of "
        "evaluations**; the recommended point is the best observed point for every solver, scored on the true "
        "(noise-free) objective. See [README.md](README.md) for the method and its limits.",
        "",
        "## Track 1 — TSP vs LKH-3 (TSPLIB, 442–13,509 cities)",
        "",
    ]
    section_routing(rows, "tsp", "libga_tsp", "lkh3", "proven optimum", out)
    out += ["## Track 2 — CVRP vs PyVRP / HGS (CVRPLIB set X, 147–1,000 customers)", ""]
    section_routing(rows, "cvrp", "libga_cvrp", "pyvrp_hgs", "best known solution (BKS)", out)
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
