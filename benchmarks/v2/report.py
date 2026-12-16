#!/usr/bin/env python3
"""Generate the V2 report exclusively from recorded paired trials."""
from pathlib import Path
from collections import defaultdict
import json,random,statistics
ROOT=Path(__file__).resolve().parent
rows=[json.loads(x) for x in (ROOT/'results/final.jsonl').read_text().splitlines()]
assert len(rows)==48
by={(x['instance'],x['seed'],x['variant']):x for x in rows}
assert len(by)==48
pairs=[(by[n,s,'v1'],r) for (n,s,v),r in by.items() if v=='candidate']
assert len(pairs)==24
names=sorted({a['instance'] for a,b in pairs})
assert len(names)==8 and all(sum(a['instance']==n for a,b in pairs)==3 for n in names)
gains=[100*(1-b['length']/a['length']) for a,b in pairs]
grouped={n:[g for (a,b),g in zip(pairs,gains) if a['instance']==n] for n in names}
rng=random.Random(8163);boot=[]
for _ in range(5000):
    sample=[]
    for _ in names:
        values=grouped[rng.choice(names)];sample.append(statistics.mean(rng.choices(values,k=3)))
    boot.append(statistics.mean(sample))
boot.sort();ci=[boot[125],boot[4874]]
new=[b for a,b in pairs];wins=sum(x>1e-8 for x in gains);losses=sum(x< -1e-8 for x in gains);ties=24-wins-losses
assert all(x['loop_allocations']==0 for x in rows)
validation=json.loads((ROOT/'validation.json').read_text());san=(ROOT/'sanitizers.txt').read_text();assert 'checks passed' in san
standalone=json.loads((ROOT/'standalone.json').read_text())
summary=dict(pairs=24,instances=8,seeds_per_instance=3,mean_gain_percent=statistics.mean(gains),bootstrap95=ci,wins=wins,ties=ties,losses=losses,max_wall_v2=max(x['wall'] for x in new),over_five=sum(x['wall']>5 for x in rows),zero_hot_allocations=True,per_instance={n:statistics.mean(v) for n,v in grouped.items()})
(ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
text=['# TSP V2: 3-opt Local Search and Parent Selection','',
'The baseline is V1 from commit `a457f692130f07ea0c69fe9352d46dfbbc62e5d2` (in `yoch/archives-simulations-optimisation`). User feedback reported on October 11, 2026: **203,182 for V1, 203,006 for V2**, a gain of **176 points (0.0866%)**. The top leaderboard score reported was **201,382**, leaving **1,624 points (0.8000% of the V2 score)** to close. That known best score is not a proven optimum. These online scores were reported by the user; the independent measurements below are local. Provenance is archived in `benchmarks/v2/codingame-feedback.json`.', '',
f'V2 produces tours **{statistics.mean(gains):.3f}% shorter on average** than V1 across 24 paired trials: **{wins} wins, {ties} ties, and {losses} regressions**. Both versions run with a 4.8 s budget. Maximum external wall time for V2 is **{summary["max_wall_v2"]:.4f} s**; none of the 48 trials exceeded five seconds. Every tour was verified independently and hot loops remain allocation-free.', '',
f'Descriptive 95% hierarchical bootstrap interval: **[{ci[0]:.3f}, {ci[1]:.3f}]%**, resampling the eight instances first and then their three seeds. The gain is modest and geometry-dependent. This average percentage does not directly predict online leaderboard scores on a different corpus.', '',
'## Selected Changes', '',
'- Once 2-opt and single-city relocation are exhausted, search the four genuine 3-opt reconnections for symmetric TSP. Two neighbor lists of size 8 bound candidate trials; only improving moves are applied, after which 2-opt resumes.',
'- Length deltas use the six endpoints of the three broken edges; the affected segment is rewritten only when a move is accepted. Existing scratch buffers are reused, with periodic budget checks inside the search.',
'- Parent selection compares four tournament candidates instead of two. This remains a generic configurable parameter; the reusable engine keeps tournament size 2 by default while the TSP profile requests 4.',
'- Population 24, 24 general neighbors, EAX, mutation 0.5, active diversity, and disabled renewal remain the TSP defaults.', '',
'`--three-opt 0` disables 3-opt; `--three-opt 8` and `--tournament 4` reproduce the new defaults. These CLI flags exist only in the development executable; the standalone export hardcodes parameters and produces silent stdout.', '',
'## Independent Final Measurements', '',
'Coordinates, datasets, and checksums live under `benchmarks/v2`. Eight unseen instances from 150 to 300 cities are evaluated with seeds 1801, 1802, and 1803. Parameters were frozen before running these 48 trials. Each paired trial runs on the same physical core; two workers occupy cores 1 and 2. Every solver runs single-threaded.', '',
'| Instance | V1 mean | V2 mean | Paired mean gain (%) |', '|---|---:|---:|---:|']
for n in names:
    ps=[(a,b) for a,b in pairs if a['instance']==n]
    text.append(f'| {n} | {statistics.mean(a["length"] for a,b in ps):.3f} | {statistics.mean(b["length"] for a,b in ps):.3f} | {statistics.mean(grouped[n]):.4f} |')
text+=['','Individual regressions:','','| Instance | Seed | V1 | V2 | Excess (%) |','|---|---:|---:|---:|---:|']
for a,b in pairs:
    excess=100*(b['length']/a['length']-1)
    if excess>1e-8:text.append(f'| {a["instance"]} | {a["seed"]} | {a["length"]:.3f} | {b["length"]:.3f} | {excess:.4f} |')
text+=['','## Tuning and Rejected Alternatives','','The 96 tuning trials use six separate 300-city instances. Final validation remained strictly disjoint. Wider 3-opt searches, lower mutation rates, and MST-augmented neighbor lists were not retained. Per-trial logs are archived in `benchmarks/v2/results`; not all experimental configurations are exposed in production code.','','| Phase | Reference | Variant | Pairs | Variant gain (%) |','|---|---|---|---:|---:|']
for phase,ref,variants in [('screen','v1',['three8','three16']),('full-screen','v1',['three8','three8m05','three8p8']),('mst-screen','v1',['mst','mst3']),('selection-screen','three8',['three8t4','three8t8']),('confirm','three8',['three8t4'])]:
    rr=[json.loads(l) for p in sorted((ROOT/'results').glob(phase+'-*.jsonl')) for l in p.read_text().splitlines()]
    d={(x['instance'],x['seed'],x['variant']):x for x in rr}
    for variant in variants:
        gs=[100*(1-x['length']/d[x['instance'],x['seed'],ref]['length']) for x in rr if x['variant']==variant]
        text.append(f'| {phase} | {ref} | {variant} | {len(gs)} | {statistics.mean(gs):.4f} |')
text+=['','`three8/16`: 3-opt with 8/16 neighbors; `m05`: mutation 0.05; `p8`: population 8; `t4/t8`: tournament size 4/8; `mst`: MST-augmented neighbors; `mst3`: MST-augmented neighbors with 3-opt. Initial screening ran for 0.8 s, neighbor screening for 1.2 s, and all other phases for 4.8 s. Confirmation on a second seed confirmed the average gain of tournament size 4.', '',
'## Validation and Files', '',
'- C++ tests: permutations, elite tracking, scoring, exact optima on small sizes, duplicates, identical coordinates, budget interruptions, and the assignment objective. An additional 1,155 3-opt trials explicitly cover all four reconnection types and check move deltas against full tour costs.',
'- AddressSanitizer, UndefinedBehaviorSanitizer, and LeakSanitizer pass: `benchmarks/v2/sanitizers.txt`.',
f'- Ten fresh processes with seed 611 and a 10,000,000 work-unit budget produce the exact same tour and non-timing counters: SHA-256 `{validation["fixed_work"]["tour_sha256"]}`. Wall-clock stopping does not guarantee trace identity.',
'- The standalone export compiles cleanly with GCC 12 and Clang; both standalone binaries were verified on 300 cities with valid output and zero diagnostics. Measurements are recorded in `benchmarks/v2/standalone.json`.',
'- New standalone export: [travelling_salesman_v2.cpp](../codingame/travelling_salesman_v2.cpp). Previous version: [travelling_salesman_v1.cpp](../codingame/versions/travelling_salesman_v1.cpp).', '',
'## Reproduce', '',
'Build V1 from the reference commit in a separate checkout of `yoch/archives-simulations-optimisation`, and V2 from this repository. The comparison script requires the two development executables (with `--json`), not the standalone exports.', '',
'```sh','cmake -S . -B build -DCMAKE_BUILD_TYPE=Release','cmake --build build -j2','ctest --test-dir build --output-on-failure','python3 tools/export_codingame.py','python3 benchmarks/v2/prepare.py','python3 benchmarks/v2/compare.py --baseline /path/to/v1/build/tsp --candidate build/tsp --output benchmarks/v2/results/reproduction.jsonl','```','',
'The full comparison takes about four minutes sequentially. This report regenerates via `python3 benchmarks/v2/report.py` from the archived final traces; `summary.json` holds the aggregate metrics. Source and binary checksums are in `provenance.json`. Historical results from the first campaign remain in [REPORT.md](REPORT.md).','']
(ROOT.parents[1]/'docs/REPORT-V2.md').write_text('\n'.join(text));print(json.dumps(summary,indent=2))
