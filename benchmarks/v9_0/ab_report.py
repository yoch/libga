import json, sys, statistics as st, collections as c
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
errs = [r for r in rows if "error" in r]
for r in errs: print("ERROR", r["variant"], r["inst"], r["error"][-300:])
g = c.defaultdict(dict)
for r in rows:
    if "error" not in r: g[(r["kind"], r["inst"], r["sec"])].setdefault(r["variant"], {})[r["seed"]] = r["gap_pct"]
vs = sorted({r["variant"] for r in rows})
base = "main" if "main" in vs else vs[0]
print("| inst | sec | " + " | ".join(f"{v} med gap%" for v in vs) + " | " + " | ".join(f"{v} W/T/L vs {base}" for v in vs if v != base) + " |")
for k in sorted(g):
    d = g[k]; cells = []
    for v in vs: cells.append("%.3f" % st.median(d[v].values()) if v in d else "-")
    wtl = []
    for v in vs:
        if v == base: continue
        if v not in d or base not in d: wtl.append("-"); continue
        ss = set(d[v]) & set(d[base])
        w = sum(d[v][s] < d[base][s] - 1e-9 for s in ss); l = sum(d[v][s] > d[base][s] + 1e-9 for s in ss)
        wtl.append(f"{w}/{len(ss)-w-l}/{l}")
    print(f"| {k[1]} | {k[2]:g} | " + " | ".join(cells) + " | " + " | ".join(wtl) + " |")
