#!/usr/bin/env python3
"""Analyze Libga hard, quality-first benchmark suite results (hard_bench.cpp) and generate a Markdown report."""
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def quantile(vals, q):
    s = sorted(vals)
    if not s:
        return float('nan')
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def fmt_num(x):
    if math.isnan(x):
        return "N/A"
    ax = abs(x)
    if ax == 0:
        return "0"
    if ax < 1e-3 or ax >= 1e5:
        return f"{x:.3e}"
    if ax < 10:
        return f"{x:.4f}"
    if ax < 1000:
        return f"{x:.2f}"
    return f"{x:,.1f}"


def main():
    in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("hard_results.jsonl")
    out_md = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("REPORT-HARD-QUALITY.md")
    rows = [json.loads(line) for line in in_path.read_text().splitlines() if line.strip()]

    by_track = defaultdict(list)
    for r in rows:
        by_track[r["track"]].append(r)

    md = []
    md.append("# Libga — Hard, Quality-First and Expensive-Evaluation Benchmark Report\n")
    if len(sys.argv) > 3:
        md.append(sys.argv[3].strip() + "\n")
    md.append(
        "This suite complements the historical benchmarks (mostly raw speed on cheap functions) by putting "
        "**sample efficiency** and **solution quality** first:\n"
        "- **Track 1A**: hard continuous black-box problems under very tight budgets (100–250 evaluations, 9 seeds), including a real RK4 physics simulation (`ODE-DuffingVdP-8D`), a rotated CEC-style hybrid (12D), a rotated Rosenbrock (20D), and noisy Hartmann-6 ($\\sigma=0.05$ and $0.10$, scored on the true noiseless function).\n"
        "- **Track 1B**: non-separable 30D problems at a medium budget (5,000 evaluations, 7 seeds): `LShade` vs `SepCmaEs` vs `CovCmaEs` vs `CovCmaEs+Powell`.\n"
        "- **Track 2**: tightly constrained (`WeldedBeam-4D`, `NarrowCorridor-8D`) and disconnected non-convex multi-objective (`RotZDT3-10D`) problems under tight budgets (120–160 evaluations, 9 seeds).\n"
        "- **Track 3**: hard structured combinatorial problems at equal wall-clock time (0.40 s, 7 seeds): frustrated modular partial weighted MAX-SAT (500 vars), grid-structured QAP (60) and asymmetric real-valued QAP (50), strongly clustered TSP (1,000 cities with a proven Held-Karp lower bound, and 2,200 cities).\n"
    )

    # ------------------------------------------------------------------
    # TRACK 1A
    # ------------------------------------------------------------------
    md.append("## Track 1A — Expensive Continuous Black-Box (Fixed Budget 100–250 Evals, 9 Seeds)\n")
    t1a = by_track["track1a_expensive"]
    probs_1a = list(dict.fromkeys(r["problem"] for r in t1a))
    solvers_1a = list(dict.fromkeys(r["solver"] for r in t1a))

    for prob in probs_1a:
        pr = [r for r in t1a if r["problem"] == prob]
        budget = pr[0]["budget_evals"]
        md.append(f"### {prob} (budget = {budget} evals, 9 seeds)\n")
        md.append("| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Anytime @50% | Wall time (ms) | Solver share @ $t_{eval}=10\\text{ ms}$ | Solver share @ $t_{eval}=100\\text{ ms}$ |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")

        # Rank by median score
        stats = []
        for sol in solvers_1a:
            sr = [r for r in pr if r["solver"] == sol]
            if not sr:
                continue
            scores = [r["score"] for r in sr]
            ck50 = [r["anytime"][1] for r in sr]
            ms = [r["elapsed_ms"] for r in sr]
            med = statistics.median(scores)
            q25, q75 = quantile(scores, 0.25), quantile(scores, 0.75)
            med_ms = statistics.median(ms)
            # Note: for ODE-DuffingVdP-8D, elapsed_ms includes the real RK4 eval time (~0.5ms total), still tiny vs 10ms/eval
            tot_10 = med_ms + budget * 10.0
            tot_100 = med_ms + budget * 100.0
            stats.append((med, sol, q25, q75, min(scores), statistics.median(ck50), med_ms,
                          100.0 * med_ms / tot_10, 100.0 * med_ms / tot_100))
        stats.sort(key=lambda x: x[0])
        best_sol = stats[0][1]
        for med, sol, q25, q75, mn, m50, med_ms, p10, p100 in stats:
            tag = f"**{sol}**" if sol == best_sol else sol
            md.append(
                f"| {tag} | {fmt_num(med)} | [{fmt_num(q25)} ; {fmt_num(q75)}] | {fmt_num(mn)} | {fmt_num(m50)} | "
                f"{med_ms:.2f} | {p10:.2f}% | {p100:.3f}% |"
            )
        md.append("")

    # ------------------------------------------------------------------
    # TRACK 1B
    # ------------------------------------------------------------------
    md.append("## Track 1B — Non-Separable 30D, Medium Budget (5,000 Evals, 7 Seeds)\n")
    t1b = by_track["track1b_nonsep30d"]
    for prob in list(dict.fromkeys(r["problem"] for r in t1b)):
        pr = [r for r in t1b if r["problem"] == prob]
        md.append(f"### {prob} (5,000 evals, 7 seeds)\n")
        md.append("| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Anytime @50% | Time (ms) |")
        md.append("|---|---:|---:|---:|---:|---:|")
        sols = list(dict.fromkeys(r["solver"] for r in pr))
        rows_s = []
        for sol in sols:
            sr = [r for r in pr if r["solver"] == sol]
            sc = [r["score"] for r in sr]
            c50 = [r["anytime"][1] for r in sr]
            ms = [r["elapsed_ms"] for r in sr]
            rows_s.append((statistics.median(sc), sol, quantile(sc, 0.25), quantile(sc, 0.75), min(sc),
                           statistics.median(c50), statistics.median(ms)))
        rows_s.sort(key=lambda x: x[0])
        for i, (med, sol, q25, q75, mn, m50, mms) in enumerate(rows_s):
            tag = f"**{sol}**" if i == 0 else sol
            md.append(f"| {tag} | {fmt_num(med)} | [{fmt_num(q25)} ; {fmt_num(q75)}] | {fmt_num(mn)} | {fmt_num(m50)} | {mms:.2f} |")
        md.append("")

    # ------------------------------------------------------------------
    # TRACK 2: CONSTRAINED & MULTI-OBJECTIVE
    # ------------------------------------------------------------------
    md.append("## Track 2 — Expensive Constrained & Multi-Objective Optimization (120–160 Evals, 9 Seeds)\n")
    t2c = by_track["track2_constrained"]
    md.append("### Constrained Problems (Feasibility Rate & Feasible Quality)\n")
    md.append("| Problem | Budget | Solver | Feasible | Feasible median (↓) | Feasible IQR | Best feasible | Wall time (ms) |")
    md.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for prob in list(dict.fromkeys(r["problem"] for r in t2c)):
        pr = [r for r in t2c if r["problem"] == prob]
        for sol in list(dict.fromkeys(r["solver"] for r in pr)):
            sr = [r for r in pr if r["solver"] == sol]
            feas = [r["score"] for r in sr if r["feasible"]]
            rate = f"{len(feas)}/{len(sr)} ({100*len(feas)/len(sr):.0f}%)"
            med_ms = statistics.median(r["elapsed_ms"] for r in sr)
            if feas:
                md.append(
                    f"| {prob} | {sr[0]['budget_evals']} | {sol} | {rate} | {fmt_num(statistics.median(feas))} | "
                    f"[{fmt_num(quantile(feas, 0.25))} ; {fmt_num(quantile(feas, 0.75))}] | {fmt_num(min(feas))} | {med_ms:.2f} |"
                )
            else:
                md.append(f"| {prob} | {sr[0]['budget_evals']} | {sol} | {rate} | — | — | — | {med_ms:.2f} |")
    md.append("")

    t2m = by_track["track2_mo"]
    md.append("### Disconnected Non-Convex Multi-Objective Problem: RotZDT3-10D (160 Evals, 9 Seeds)\n")
    md.append("| Solver | Median hypervolume (↑) | IQR [Q25 ; Q75] | Best HV | Wall time (ms) | Solver share @ $t_{eval}=100\\text{ ms}$ |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for sol in list(dict.fromkeys(r["solver"] for r in t2m)):
        sr = [r for r in t2m if r["solver"] == sol]
        hvs = [r["hypervolume"] for r in sr]
        med_ms = statistics.median(r["elapsed_ms"] for r in sr)
        part100 = 100.0 * med_ms / (med_ms + 160 * 100.0)
        md.append(
            f"| {sol} | {statistics.median(hvs):.4f} | [{quantile(hvs, 0.25):.4f} ; {quantile(hvs, 0.75):.4f}] | "
            f"{max(hvs):.4f} | {med_ms:.2f} | {part100:.2f}% |"
        )
    md.append("")

    # ------------------------------------------------------------------
    # TRACK 3: HARD COMBINATORIAL
    # ------------------------------------------------------------------
    md.append("## Track 3 — Hard Structured Combinatorial (Quality at Equal Time 0.40 s, 7 Seeds)\n")
    t3 = by_track["track3_combinatorial"]
    for prob in list(dict.fromkeys(r["problem"] for r in t3)):
        pr = [r for r in t3 if r["problem"] == prob]
        best_known = min((r["score"] for r in pr if r.get("feasible", True)), default=None)
        hk_lb = pr[0].get("hk_lb", 0.0)
        has_feas = "feasible" in pr[0]
        extra_hdr = " | Gap vs HK LB" if hk_lb > 0 else " | Gap vs Best"
        feas_hdr = " | Feasible" if has_feas else ""
        md.append(f"### {prob} (0.40 s/run, 7 seeds{f', proven HK LB = {hk_lb:.1f}' if hk_lb > 0 else ''})\n")
        md.append(f"| Solver{feas_hdr} | Median (↓) | IQR [Q25 ; Q75] | Best{extra_hdr} | Median work |")
        md.append(f"|---{'|---:' if has_feas else ''}|---:|---:|---:|---:|---:|")

        rows_s = []
        unavailable = []
        for sol in dict.fromkeys(r["solver"] for r in pr):
            sr = [r for r in pr if r["solver"] == sol]
            sc = [r["score"] for r in sr if r.get("feasible", True)]
            wk = statistics.median(r["work"] for r in sr)
            frate = f"{len(sc)}/{len(sr)}"
            if not sc:
                unavailable.append(f"| {sol} | {frate} | — | — | — | — | {wk:,.0f} |")
                continue
            med = statistics.median(sc)
            q25, q75 = quantile(sc, 0.25), quantile(sc, 0.75)
            ref = hk_lb if hk_lb > 0 else best_known
            gap = 100.0 * (med - ref) / max(1e-9, abs(ref))
            rows_s.append((med, sol, frate, q25, q75, min(sc), gap, wk))
        rows_s.sort(key=lambda x: x[0])
        for i, (med, sol, frate, q25, q75, mn, gap, wk) in enumerate(rows_s):
            tag = f"**{sol}**" if i == 0 else sol
            fcol = f" | {frate}" if has_feas else ""
            md.append(
                f"| {tag}{fcol} | {fmt_num(med)} | [{fmt_num(q25)} ; {fmt_num(q75)}] | {fmt_num(mn)} | +{gap:.2f}% | {wk:,.0f} |"
            )
        md.extend(unavailable)
        md.append("")

    report_text = "\n".join(md) + "\n"
    out_md.write_text(report_text)
    print(report_text)


if __name__ == "__main__":
    main()
