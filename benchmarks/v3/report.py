#!/usr/bin/env python3
"""Generate the V3 report exclusively from recorded paired V2/V3 trials and TSPLIB exact benchmarks."""
from pathlib import Path
import json, random, statistics

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]

rows = [json.loads(x) for x in (ROOT / 'results/final.jsonl').read_text().splitlines()]
assert len(rows) == 48
by = {(x['instance'], x['seed'], x['variant']): x for x in rows}
assert len(by) == 48
pairs = [(by[n, s, 'v2'], r) for (n, s, v), r in by.items() if v == 'v3']
assert len(pairs) == 24
names = sorted({a['instance'] for a, b in pairs})
assert len(names) == 8 and all(sum(a['instance'] == n for a, b in pairs) == 3 for n in names)

gains = [100 * (1 - b['length'] / a['length']) for a, b in pairs]
grouped = {n: [g for (a, b), g in zip(pairs, gains) if a['instance'] == n] for n in names}
rng = random.Random(9421)
boot = []
for _ in range(5000):
    sample = []
    for _ in names:
        values = grouped[rng.choice(names)]
        sample.append(statistics.mean(rng.choices(values, k=3)))
    boot.append(statistics.mean(sample))
boot.sort()
ci = [boot[125], boot[4874]]

v3_rows = [b for a, b in pairs]
wins = sum(x > 1e-8 for x in gains)
losses = sum(x < -1e-8 for x in gains)
ties = 24 - wins - losses
assert all(x['loop_allocations'] == 0 for x in rows)
zero_var_v3 = sum((max(b['length'] for a, b in pairs if a['instance'] == n) - min(b['length'] for a, b in pairs if a['instance'] == n)) < 1e-6 for n in names)
zero_var_v2 = sum((max(a['length'] for a, b in pairs if a['instance'] == n) - min(a['length'] for a, b in pairs if a['instance'] == n)) < 1e-6 for n in names)

ops = json.loads((ROOT / 'operations.json').read_text())
val = json.loads((ROOT / 'validation.json').read_text())
standalone = json.loads((ROOT / 'standalone.json').read_text())
san = (ROOT / 'sanitizers.txt').read_text()
assert '100% tests passed' in san

def summarize_tsplib(path, expected_seconds):
    trows = [json.loads(x) for x in path.read_text().splitlines()]
    assert len(trows) == 120
    insts = []
    seen = set()
    for r in json.loads((ROOT / 'tsplib-manifest.json').read_text()):
        if r['name'] not in seen:
            insts.append((r['name'], r['n'], r['optimum']))
            seen.add(r['name'])
    per = []
    for name, n, opt in insts:
        r2 = [r for r in trows if r['instance'] == name and r['variant'] == 'v2']
        r3 = [r for r in trows if r['instance'] == name and r['variant'] == 'v3']
        assert len(r2) == 5 and len(r3) == 5
        assert len({r['seed'] for r in r2}) == 5 and len({r['seed'] for r in r3}) == 5
        assert all(abs(r['seconds'] - expected_seconds) < 1e-9 and r['loop_allocations'] == 0 and r['length'] >= opt for r in r2 + r3)
        per.append(dict(
            instance=name, n=n, optimum=opt,
            v2_mean=statistics.mean(r['length'] for r in r2),
            v2_gap=statistics.mean(r['gap_percent'] for r in r2),
            v2_exact=sum(r['exact'] for r in r2),
            v3_mean=statistics.mean(r['length'] for r in r3),
            v3_gap=statistics.mean(r['gap_percent'] for r in r3),
            v3_exact=sum(r['exact'] for r in r3),
            runs=len(r3),
        ))
    return dict(
        per_instance=per,
        v2_mean_gap=statistics.mean(x['v2_gap'] for x in per),
        v3_mean_gap=statistics.mean(x['v3_gap'] for x in per),
        v2_exact_total=sum(x['v2_exact'] for x in per),
        v3_exact_total=sum(x['v3_exact'] for x in per),
        total_runs=sum(x['runs'] for x in per),
    )

tsp_025 = summarize_tsplib(ROOT / 'results/tsplib-0.25s.jsonl', 0.25)
tsp_100 = summarize_tsplib(ROOT / 'results/tsplib-1.0s.jsonl', 1.0)

summary = dict(
    pairs=24, instances=8, seeds_per_instance=3,
    mean_gain_percent=statistics.mean(gains),
    bootstrap95=ci,
    wins=wins, ties=ties, losses=losses,
    zero_variance_instances_v2=zero_var_v2,
    zero_variance_instances_v3=zero_var_v3,
    max_wall_v3=max(x['wall'] for x in v3_rows),
    over_five=sum(x['wall'] > 5 for x in rows),
    zero_hot_allocations=True,
    per_instance={n: statistics.mean(v) for n, v in grouped.items()},
    tsplib_025s=dict(v2_exact=tsp_025['v2_exact_total'], v3_exact=tsp_025['v3_exact_total'], total=tsp_025['total_runs'],
                     v2_mean_gap=tsp_025['v2_mean_gap'], v3_mean_gap=tsp_025['v3_mean_gap']),
    tsplib_100s=dict(v2_exact=tsp_100['v2_exact_total'], v3_exact=tsp_100['v3_exact_total'], total=tsp_100['total_runs'],
                     v2_mean_gap=tsp_100['v2_mean_gap'], v3_mean_gap=tsp_100['v3_mean_gap']),
)
(ROOT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

ops_v2 = {x['operation']: x for x in ops['v2']}
ops_v3 = {x['operation']: x for x in ops['v3']}
a2 = ops['assignment_v2']
a3 = ops['assignment_v3']

text = [
    '# V3 Optimization: Genetic Engine, Held-Karp Candidates, Lin-Kernighan, and Crowding', '',
    'The baseline is V2 (commit `d23b902` of `libga`, derived from commit `da2e4d2` of `yoch/archives-simulations-optimisation`).', '',
    'User feedback on CodinGame (27 tests, 5 s wall-clock budget): **203,006 for V2 → 201,404 for pre-review V3 (`three_opt=20, lk_depth=5`) → 201,387 then 201,382 for V3.1** (across two consecutive runs), matching the known best leaderboard score (**201,382**, **1,624 points gained** over V2; provenance: `benchmarks/v3/codingame-feedback.json`). These online scores were reported by the user; the independent measurements below are local.', '',
    f'On the paired final corpus (8 instances of 150–300 cities, 3 seeds, 4.8 s per trial), V3 produces tours **{statistics.mean(gains):.3f}% shorter on average** than V2 across 24 pairs: **{wins} wins, {ties} ties, and {losses} regressions** (descriptive 95% hierarchical bootstrap interval: **[{ci[0]:.3f}, {ci[1]:.3f}]%**). V3 achieves the **exact same tour length across all 3 seeds on {zero_var_v3}/8 instances** (vs {zero_var_v2}/8 for V2). Maximum external wall time for V3 is **{summary["max_wall_v3"]:.4f} s** (0 trials over 5 s), with **zero allocations inside the hot loop** across all 48 trials.', '',
    f'On **12 official TSPLIB instances** (`EUC_2D`, 150–299 cities, 5 seeds = 60 independent trials):', '',
    f'- At **0.25 s**: V3 reaches the published exact optimum on **{tsp_025["v3_exact_total"]}/{tsp_025["total_runs"]} trials (mean gap {tsp_025["v3_mean_gap"]:.4f}%)**, versus **{tsp_025["v2_exact_total"]}/{tsp_025["total_runs"]} (mean gap {tsp_025["v2_mean_gap"]:.4f}%)** for V2.',
    f'- At **1.0 s**: V3 reaches the published exact optimum on **{tsp_100["v3_exact_total"]}/{tsp_100["total_runs"]} trials (mean gap {tsp_100["v3_mean_gap"]:.4f}%)**, versus **{tsp_100["v2_exact_total"]}/{tsp_100["total_runs"]} (mean gap {tsp_100["v2_mean_gap"]:.4f}%)** for V2.', '',
    '## Selected Changes', '',
    '### Generic Engine (`include/ga/core.hpp`)', '',
    '- **Division-free SplitMix64**: unbiased bounded sampling via Lemire’s method (`__uint128_t` when available, portable fallback otherwise).',
    '- **Eliminated double `evaluate()`** in `polish()` for problems without an `improve()` hook (purely genetic problems such as `Assignment` and `RealProblem`).',
    '- **Fast equality and optimized diversity**: optional stateless `same(a, b)` hook detected at compile time (`O(1)` average for canonicalized TSP tours), single-pass distance computation in `insert()`, O(P) diversity ranking, `infinity` bounds without capping at 2, and no `distances_` matrix allocation when `!diversity || crowding`.',
    '- **Lower-overhead monotonic clock**: check `steady_clock::now()` every 1,024 ticks instead of 64, with strict validation of the `seconds` parameter.',
    '- **Deterministic crowding (`config.crowding`)**: Nagata–Kobayashi shuffled pairing where an offspring replaces its parent `a` if better, preserving lineage diversity naturally.',
    '- **Fixed partial renewal (`renewal`) and initialization resume**: the `count_/4` worst distinct slots are renewed without overwriting one another, and `initialize()` resumes cleanly if an earlier call was interrupted by the budget.', '',
    '### TSP Solver (`include/problems/tsp.hpp`)', '',
    '- **Held-Karp α-nearness candidates (Helsgaun)**: exact 1-tree subgradient ascent followed by exact α(i, j) computation via MST BFS (strict weak ordering after thresholding numerical noise).',
    '- **Accelerated 2-opt and Or-opt(1..3)**: L1-friendly `{city, dist}` candidate lists, exact sorted-distance early `break`, shorter-arc reversal (`flip_arc`), single `dont_` bitmask, and incremental don’t-look bits after EAX/kick (`incremental_dlb`, with periodic full passes and reset on each run).',
    '- **Unified sequential Lin-Kernighan (`sequential_kopt`, default depth 4) + non-sequential 4-opt**: general O(k) `try_apply_kopt` kernel verifying Hamiltonian connectivity before writing, filtering of edges already in the tour at each step, L1-resident `TourAdj`, and improving non-sequential double-bridge (`nonseq_four_opt`).',
    '- **Enhanced EAX and O(n·k) repair**: smallest-component merging over nearest neighbors with small-to-large relabeling (~10× faster), full AB-cycle decomposition, 2-cycle delta tournament (EAX-1AB) + EAX-Rand.',
    '- **Uniform double-bridge perturbation**: exact stars-and-bars sampling (Floyd’s algorithm, O(1)) combined with localized kicks.',
    '- **Default V3 TSP profile**: `population = 56`, `crowding = true`, `renewal = true`, `stagnation = 450`, `neighbours = 24`, `relocation = true`, `three_opt = 0` (subsumed by the unified LK pass), `lk_depth = 4`, `nonseq_four_opt = true`, `alpha_candidates = true`, `mutation = 0.30`.', '',
    '## Low-Level and Pure-Engine Performance', '',
    f'Compiler: `{ops["compiler"]}` on `{ops["platform"]}`. Both versions (V2 and V3) are compiled with the same fixed `benchmarks/operations.cpp` (identical fixed random tours independent of `initialize()`).', '',
    '| Operation | V2 | V3 | Speedup | Loop allocations |',
    '|---|---:|---:|---:|---:|',
]
for op_name in ['evaluate-300', 'two-opt-delta', 'ox-300', 'eax-300-with-repair', 'local-search-300']:
    r2 = ops_v2[op_name]
    r3 = ops_v3[op_name]
    ratio = r3['per_second'] / r2['per_second']
    text.append(f'| `{op_name}` | {r2["per_second"]:,.0f} ops/s | {r3["per_second"]:,.0f} ops/s | **{ratio:.2f}×** | {r3["allocations"]} |')
assign_ratio = a2['median_seconds'] / a3['median_seconds']
text.append(f'| `assignment` pb2 (500k work, median / 5) | {a2["median_seconds"]:.4f} s | {a3["median_seconds"]:.4f} s | **{assign_ratio:.2f}×** | 0 |')

text += [
    '',
    'Note: `local-search-300` in V3 includes 2-opt, Or-opt(1..3), sequential 3/4-opt LK, and non-sequential 4-opt (vs 2-opt, 1-city Or-opt, and width-8 3-opt in V2) on the exact same random 300-city tour.', '',
    '## Paired Final Measurements: V2 vs V3 (4.8 s)', '',
    'Frozen corpus `benchmarks/v2/data/final-*`, seeds 1801, 1802, and 1803 (48 independent trials).', '',
    '| Instance | V2 mean | V3 mean | V3 std dev | Paired mean gain (%) |',
    '|---|---:|---:|---:|---:|',
]
for n in names:
    ps = [(a, b) for a, b in pairs if a['instance'] == n]
    v2m = statistics.mean(a['length'] for a, b in ps)
    v3m = statistics.mean(b['length'] for a, b in ps)
    v3sd = statistics.stdev(b['length'] for a, b in ps)
    text.append(f'| {n} | {v2m:.3f} | {v3m:.3f} | {v3sd:.3f} | {statistics.mean(grouped[n]):+.4f} |')

regs = [(a, b, 100 * (b['length'] / a['length'] - 1)) for a, b in pairs if 100 * (b['length'] / a['length'] - 1) > 1e-8]
text += ['', 'Individual regressions (same instance and same seed): ' + ('**none** (0 out of 24 pairs).' if not regs else f'{len(regs)}.'), '']

text += [
    '## Ground Truth: 12 Official TSPLIB Instances (Published Exact Optima)', '',
    'Rounded `EUC_2D` distances (`--integer`), 5 seeds (4101–4105) per instance. Compressed `.tsp.gz` archives and SHA-256 digests are stored under `benchmarks/data/` and `benchmarks/v3/tsplib/` (`benchmarks/v3/tsplib-manifest.json`).', '',
    '| Instance | Cities | Optimum | V2 @ 0.25 s (gap / exact) | V3 @ 0.25 s (gap / exact) | V2 @ 1.0 s (gap / exact) | V3 @ 1.0 s (gap / exact) |',
    '|---|---:|---:|---:|---:|---:|---:|',
]
for p025, p100 in zip(tsp_025['per_instance'], tsp_100['per_instance']):
    text.append(
        f'| {p025["instance"]} | {p025["n"]} | {p025["optimum"]} | '
        f'{p025["v2_gap"]:.4f}% ({p025["v2_exact"]}/5) | **{p025["v3_gap"]:.4f}% ({p025["v3_exact"]}/5)** | '
        f'{p100["v2_gap"]:.4f}% ({p100["v2_exact"]}/5) | **{p100["v3_gap"]:.4f}% ({p100["v3_exact"]}/5)** |'
    )
text.append(
    f'| **Total / mean** | 150–299 | — | '
    f'{tsp_025["v2_mean_gap"]:.4f}% ({tsp_025["v2_exact_total"]}/60) | **{tsp_025["v3_mean_gap"]:.4f}% ({tsp_025["v3_exact_total"]}/60)** | '
    f'{tsp_100["v2_mean_gap"]:.4f}% ({tsp_100["v2_exact_total"]}/60) | **{tsp_100["v3_mean_gap"]:.4f}% ({tsp_100["v3_exact_total"]}/60)** |'
)

text += [
    '', '## Validation and Files', '',
    '- C++ tests (`tests/test.cpp`): EAX/OX/repair properties, 3-opt (4 reconnection types), LK 3/4/5-opt, non-sequential 4-opt, `same()`, engine with diversity and crowding (including initialization resume and distances > 2), exact optima on small sizes, degenerate/extreme cases, budget interruptions, and assignment.',
    '- AddressSanitizer + UndefinedBehaviorSanitizer (`GA_SANITIZE=ON`): `benchmarks/v3/sanitizers.txt` (100% passed).',
    f'- Strict reproducibility across 10 fresh processes (`--seed 611 --work 10000000` on `final-uniform-300.txt`): identical tour and non-timing counters, length **{val["fixed_work"]["stats"]["length"]:.3f}** (vs 13454.354 in V2), SHA-256 `{val["fixed_work"]["tour_sha256"]}`, 0 loop allocations.',
    f'- Standalone single-file export generated by `tools/export_codingame.py`: [travelling_salesman.cpp](../codingame/travelling_salesman.cpp) (frozen V3.1 snapshot: [travelling_salesman_v3.cpp](../codingame/travelling_salesman_v3.cpp), **{standalone["source_bytes"]:,} bytes**, under the 100 KB limit), compiled with `-std=c++17 -O3 -Wall -Wextra -Wpedantic` with zero diagnostics; verified on 300 cities (`benchmarks/v3/standalone.json`, length {standalone["length"]:.3f} in {standalone["wall"]:.4f} s).',
    '- Previous standalone snapshots preserved: [travelling_salesman_v2.cpp](../codingame/travelling_salesman_v2.cpp) and [travelling_salesman_v1.cpp](../codingame/versions/travelling_salesman_v1.cpp).', '',
    '## Reproduce', '',
    '```sh',
    'cmake -S . -B build -DCMAKE_BUILD_TYPE=Release',
    'cmake --build build -j4',
    'ctest --test-dir build --output-on-failure',
    'python3 tools/export_codingame.py',
    'c++ -std=c++17 -O3 -Wall -Wextra -Wpedantic codingame/travelling_salesman.cpp -o travelling-salesman',
    'python3 tests/validate.py --build build --standalone ./travelling-salesman --output build/validation.json',
    'python3 benchmarks/v3/compare.py --baseline /path/to/v2/build/tsp --candidate build/tsp --output benchmarks/v3/results/reproduction.jsonl',
    'python3 benchmarks/v3/tsplib_eval.py --baseline /path/to/v2/build/tsp --candidate build/tsp --seconds 0.25 --output benchmarks/v3/results/tsplib-repro.jsonl',
    '```', '',
    'This report regenerates from recorded traces via `python3 benchmarks/v3/report.py`. Earlier campaigns remain in [REPORT-V2.md](REPORT-V2.md) and [REPORT.md](REPORT.md).', ''
]

(REPO / 'docs/REPORT-V3.md').write_text('\n'.join(text))
print(json.dumps(summary, indent=2))
