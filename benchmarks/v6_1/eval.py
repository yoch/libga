#!/usr/bin/env python3
"""Run the reproducible V6.1 optimization A/B and scientific qualification suite, writing benchmarks/v6_1/results.json."""
from pathlib import Path
import argparse, json, platform, random, statistics, subprocess, tempfile

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parent


def run_json(cmd, stdin_text=None):
    r = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, check=True)
    return json.loads(r.stderr.strip() if r.stderr.strip().startswith('{') else r.stdout.strip())


def gen_taillard(n: int, m: int, seed: int) -> str:
    """Official Taillard (1993) LCG flowshop generator."""
    M, A, B, C = 2147483647, 16807, 127773, 2836
    def unif():
        nonlocal seed
        k = seed // B
        seed = A * (seed % B) - k * C
        if seed < 0:
            seed += M
        return 1 + int(99 * (seed / float(M)))
    mat = [[0] * m for _ in range(n)]
    for j in range(m):
        for i in range(n):
            mat[i][j] = unif()
    return f'{n} {m}\n' + '\n'.join(' '.join(str(x) for x in row) for row in mat) + '\n'


def gen_random_dimacs(V: int, p: float, K: int, seed: int) -> str:
    rng = random.Random(seed)
    edges = [(u + 1, v + 1) for u in range(V) for v in range(u + 1, V) if rng.random() < p]
    return f'p edge {V} {len(edges)} {K}\n' + '\n'.join(f'e {u} {v}' for u, v in edges) + '\n'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--opt-build', type=Path, required=True, help='Build directory for V6.1 optimized binaries')
    ap.add_argument('--base-build', type=Path, required=True, help='Build directory for pre-V6.1 baseline binaries')
    args = ap.parse_args()

    compiler = subprocess.run(['c++', '--version'], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    with tempfile.TemporaryDirectory() as td_raw:
        td = Path(td_raw)
        qual_bin = td / 'qual'
        subprocess.run([
            'c++', '-std=c++17', '-O3', '-Wall', '-Wextra', '-Wpedantic', '-Werror',
            f'-I{REPO / "include"}', str(ROOT / 'qual.cpp'), '-o', str(qual_bin)
        ], check=True)

        # 1. VRPTW A/B (Split cache + selective pair monoid rebuild)
        vrptw_ab = []
        for inst_rel, secs, extra, label in [
            ('benchmarks/data/vrptw-solomon50.txt', 0.30, [], 'solomon50-full'),
            ('benchmarks/data/vrptw-solomon100.txt', 0.60, [], 'solomon100-full'),
            ('benchmarks/data/vrptw-solomon100.txt', 0.60, ['--no-ls'], 'solomon100-no-ls'),
        ]:
            data = (REPO / inst_rel).read_text()
            b_rows = [run_json([str(args.base_build / 'vrptw'), '--seconds', str(secs), '--seed', str(s), '--json'] + extra, data) for s in [301, 302, 303, 304, 305]]
            o_rows = [run_json([str(args.opt_build / 'vrptw'), '--seconds', str(secs), '--seed', str(s), '--json'] + extra, data) for s in [301, 302, 303, 304, 305]]
            # Fixed-work bit-exactness verification
            w_check = 2000 if extra else 500000
            rb = subprocess.run([str(args.base_build / 'vrptw'), '--work', str(w_check), '--seed', '301', '--json'] + extra, input=data, capture_output=True, text=True, check=True)
            ro = subprocess.run([str(args.opt_build / 'vrptw'), '--work', str(w_check), '--seed', '301', '--json'] + extra, input=data, capture_output=True, text=True, check=True)
            sb, so = json.loads(rb.stderr.strip()), json.loads(ro.stderr.strip())
            bit_exact = (
                rb.stdout == ro.stdout
                and sb['children'] == so['children']
                and sb['local_moves'] == so['local_moves']
                and abs(sb['cost'] - so['cost']) <= 1e-12 * max(1.0, abs(sb['cost']))
                and abs(sb['verified_cost'] - so['verified_cost']) <= 1e-12 * max(1.0, abs(sb['verified_cost']))
                and abs(sb['distance'] - so['distance']) <= 1e-12 * max(1.0, abs(sb['distance']))
                and abs(sb['time_warp'] - so['time_warp']) <= 1e-12
                and abs(so['engine_cost'] - so['cost']) <= 1e-12 * max(1.0, abs(so['cost']))
            )
            if not bit_exact:
                raise RuntimeError(f'VRPTW bit-exactness check failed on {label}')
            hit_rate = 100.0 * sum(x['split_cache_hits'] for x in o_rows) / max(1, sum(x['split_calls'] + x['split_cache_hits'] for x in o_rows))
            vrptw_ab.append({
                'case': label, 'seconds': secs, 'seeds': 5, 'bit_exact_fixed_work': bit_exact,
                'base_mean_dist': statistics.mean(x['distance'] for x in b_rows),
                'opt_mean_dist': statistics.mean(x['distance'] for x in o_rows),
                'base_feasible': sum(1 for x in b_rows if x['feasible']),
                'opt_feasible': sum(1 for x in o_rows if x['feasible']),
                'base_children': statistics.mean(x['children'] for x in b_rows),
                'opt_children': statistics.mean(x['children'] for x in o_rows),
                'base_splits_per_child': statistics.mean(x['split_calls'] / max(1, x['children']) for x in b_rows),
                'opt_splits_per_child': statistics.mean(x['split_calls'] / max(1, x['children']) for x in o_rows),
                'cache_hit_rate_pct': hit_rate,
                'throughput_ratio': statistics.mean(x['children'] for x in o_rows) / max(1e-9, statistics.mean(x['children'] for x in b_rows)),
                'zero_hot_allocations': all(x['loop_allocations'] == 0 for x in o_rows),
            })

        # 2. GCP A/B (Incremental conflict list + lazy tabu read)
        gcp_cases = [
            ('gcp-120-k10', (REPO / 'benchmarks/data/gcp-120-k10.col').read_text(), 0.30, [401, 402, 403, 404, 405], []),
            ('gcp-dsjc140-k18', (REPO / 'benchmarks/data/gcp-dsjc140-k18.col').read_text(), 0.60, [401, 402, 403, 404, 405], []),
            ('dsjc250-k28', gen_random_dimacs(250, 0.5, 28, 2505), 0.60, [401, 402, 403], []),
            ('dsjc500-k48', gen_random_dimacs(500, 0.5, 48, 5005), 0.80, [401, 402, 403], []),
            ('sparse1000-k10', gen_random_dimacs(1000, 0.03, 10, 10003), 0.60, [401, 402, 403], ['--tabu-steps', '1500']),
        ]
        gcp_ab = []
        for name, data, secs, seeds, extra in gcp_cases:
            b_rows = [run_json([str(args.base_build / 'gcp'), '--seconds', str(secs), '--seed', str(s), '--json'] + extra, data) for s in seeds]
            o_rows = [run_json([str(args.opt_build / 'gcp'), '--seconds', str(secs), '--seed', str(s), '--json'] + extra, data) for s in seeds]
            bm = statistics.mean(x['tabu_moves'] / x['elapsed'] for x in b_rows)
            om = statistics.mean(x['tabu_moves'] / x['elapsed'] for x in o_rows)
            gcp_ab.append({
                'case': name, 'seconds': secs, 'seeds': len(seeds),
                'base_mean_conflicts': statistics.mean(x['conflicts'] for x in b_rows),
                'opt_mean_conflicts': statistics.mean(x['conflicts'] for x in o_rows),
                'base_moves_per_sec': bm, 'opt_moves_per_sec': om,
                'speedup': om / max(1e-9, bm),
                'zero_hot_allocations': all(x['loop_allocations'] == 0 for x in o_rows),
            })

        # 3. PFSP A/B (Half-cost cached DP + early abort + pass-cap ablation + Taillard ta051/ta081)
        pfsp_cases = [
            ('pfsp-50x10', (REPO / 'benchmarks/data/pfsp-50x10.txt').read_text(), 0.25),
            ('pfsp-100x10', (REPO / 'benchmarks/data/pfsp-100x10.txt').read_text(), 0.40),
            ('ta051-50x20', gen_taillard(50, 20, 1539989115), 0.50),
            ('ta081-100x20', gen_taillard(100, 20, 450926852), 0.80),
        ]
        pfsp_ab = []
        for name, data, secs in pfsp_cases:
            rb = subprocess.run([str(args.base_build / 'pfsp'), '--no-swap', '--work', '150000', '--seed', '201', '--json'], input=data, capture_output=True, text=True, check=True)
            ro = subprocess.run([str(args.opt_build / 'pfsp'), '--work', '150000', '--seed', '201', '--json'], input=data, capture_output=True, text=True, check=True)
            sb, so = json.loads(rb.stderr.strip()), json.loads(ro.stderr.strip())
            bit_exact = (
                rb.stdout == ro.stdout
                and sb['makespan'] == so['makespan']
                and sb['children'] == so['children']
                and sb['local_moves'] == so['local_moves']
                and sb['insert_evals'] == so['insert_evals']
            )
            if not bit_exact:
                raise RuntimeError(f'PFSP bit-exactness check failed on {name}')
            b_full = [run_json([str(args.base_build / 'pfsp'), '--seconds', str(secs), '--seed', str(s), '--json'], data) for s in [201, 202, 203, 204, 205]]
            b_nols = [run_json([str(args.base_build / 'pfsp'), '--no-ls', '--seconds', str(secs), '--seed', str(s), '--json'], data) for s in [201, 202, 203, 204, 205]]
            o_full = [run_json([str(args.opt_build / 'pfsp'), '--seconds', str(secs), '--seed', str(s), '--json'], data) for s in [201, 202, 203, 204, 205]]
            o_cap1 = [run_json([str(args.opt_build / 'pfsp'), '--max-ls-passes', '1', '--seconds', str(secs), '--seed', str(s), '--json'], data) for s in [201, 202, 203, 204, 205]]
            o_cap2 = [run_json([str(args.opt_build / 'pfsp'), '--max-ls-passes', '2', '--seconds', str(secs), '--seed', str(s), '--json'], data) for s in [201, 202, 203, 204, 205]]
            pfsp_ab.append({
                'case': name, 'seconds': secs, 'seeds': 5, 'bit_exact_fixed_work': bit_exact,
                'fixed_work_speedup': sb['elapsed'] / max(1e-9, so['elapsed']),
                'base_mean': statistics.mean(x['makespan'] for x in b_full),
                'no_ls_mean': statistics.mean(x['makespan'] for x in b_nols),
                'opt_full_mean': statistics.mean(x['makespan'] for x in o_full),
                'opt_full_min': min(x['makespan'] for x in o_full),
                'opt_cap1_mean': statistics.mean(x['makespan'] for x in o_cap1),
                'opt_cap2_mean': statistics.mean(x['makespan'] for x in o_cap2),
                'opt_cap2_min': min(x['makespan'] for x in o_cap2),
                'base_children': statistics.mean(x['children'] for x in b_full),
                'opt_children': statistics.mean(x['children'] for x in o_full),
                'throughput_ratio': statistics.mean(x['children'] for x in o_full) / max(1e-9, statistics.mean(x['children'] for x in b_full)),
                'zero_hot_allocations': all(x['loop_allocations'] == 0 for x in o_full + o_cap1 + o_cap2),
            })

        # 4. Surrogate refit ablation & 10us-100ms rentability curves
        surrogate_qual = run_json([str(qual_bin), 'surrogate'])

        # 5. TSP 2k-15k scaling & adversarial distributions (separate process per run for exact peak RSS)
        tsp_runs = []
        for n in (2000, 2001, 4000, 8000, 15000):
            tsp_runs.append(run_json([str(qual_bin), 'tsp', 'uniform', str(n), '0.5']))
        for n in (4000, 15000):
            for dist in ('clustered', 'collinear', 'anisotropic', 'coincident', 'single_outlier'):
                tsp_runs.append(run_json([str(qual_bin), 'tsp', dist, str(n), '0.5']))

        # 6. MOEA/D & MAP-Elites algorithmic quality qualification
        moqd_qual = run_json([str(qual_bin), 'moqd'])

        # 7. Ranking 5-fold CV & white-box hyperplane Coordinate Ascent baseline
        ranking_qual = run_json([str(qual_bin), 'ranking', str(REPO / 'benchmarks/data/ranking-bm25f-50q.txt')])

    out = {
        'platform': platform.platform(),
        'machine': platform.machine(),
        'compiler': compiler,
        'vrptw_ab': vrptw_ab,
        'gcp_ab': gcp_ab,
        'pfsp_ab': pfsp_ab,
        'surrogate_qual': surrogate_qual,
        'tsp_scaling': tsp_runs,
        'moqd_qual': moqd_qual,
        'ranking_qual': ranking_qual,
    }
    (ROOT / 'results.json').write_text(json.dumps(out, indent=2) + '\n')
    print(f'Wrote {ROOT / "results.json"} successfully.')


if __name__ == '__main__':
    main()
