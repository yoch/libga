import json, sys, statistics as st
names = sys.argv[1].split(","); files = sys.argv[2:]
data = {}
for nm, f in zip(names, files):
    for l in open(f):
        r = json.loads(l)
        if not r.get("track","").startswith(("track1", "track2_constrained")) or "Bayes" not in r["solver"]: continue
        data.setdefault((r["problem"], r["solver"]), {}).setdefault(nm, {})[r["seed"]] = r["score"]
print("problem/solver | " + " | ".join(names) + " || W/T/L vs " + names[0])
tot = {nm: [0, 0] for nm in names[1:]}
for k, d in sorted(data.items()):
    row = ["%.4g" % st.median(d[nm].values()) if nm in d else "-" for nm in names]
    wtl = []
    for nm in names[1:]:
        a, b = d.get(nm, {}), d[names[0]]; ss = set(a) & set(b)
        w = sum(a[s] < b[s] - 1e-12 for s in ss); l = sum(a[s] > b[s] + 1e-12 for s in ss)
        tot[nm][0] += w; tot[nm][1] += l; wtl.append(f"{w}/{len(ss)-w-l}/{l}")
    print(f"{k[0]}/{k[1]} | " + " | ".join(row) + " || " + " ".join(wtl))
print("TOTAL W-L:", {k: f"{v[0]}-{v[1]}" for k, v in tot.items()})
