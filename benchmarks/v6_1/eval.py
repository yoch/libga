#!/usr/bin/env python3
"""Run the reproducible V6.1 optimization A/B and scientific qualification suite with full V6-grade provenance,
alternating AB/BA paired execution, raw per-seed observations, and direct wall-clock surrogate validation.
Writes benchmarks/v6_1/results.json.
"""
from pathlib import Path
import argparse, hashlib, json, platform, random, statistics, subprocess, tempfile

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parent

V6_1_SCRIPTS = (
    'CMakeLists.txt',
    'benchmarks/v6_1/qual.cpp',
    'benchmarks/v6_1/eval.py',
    'benchmarks/v6_1/report.py',
)
V6_1_CORPORA = (
    'benchmarks/data/vrptw-solomon50.txt',
    'benchmarks/data/vrptw-solomon100.txt',
    'benchmarks/data/gcp-120-k10.col',
    'benchmarks/data/gcp-dsjc140-k18.col',
    'benchmarks/data/pfsp-50x10.txt',
    'benchmarks/data/pfsp-100x10.txt',
    'benchmarks/data/ranking-bm25f-50q.txt',
)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    if not p.is_file():
        raise FileNotFoundError(f'missing required file: {p}')
    return sha256_bytes(p.read_bytes())


def run_json(cmd, stdin_text=None):
    r = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, check=True)
    return json.loads(r.stderr.strip() if r.stderr.strip().startswith('{') or r.stderr.strip().startswith('[') else r.stdout.strip())


def gen_taillard(n: int, m: int, seed: int) -> tuple[str, list[int]]:
    """Official Taillard (1993) Schrage/Park-Miller LCG flowshop generator (machine-major order)."""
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
    m0_first10 = [mat[i][0] for i in range(min(10, n))]
    txt = f'{n} {m}\n' + '\n'.join(' '.join(str(x) for x in row) for row in mat) + '\n'
    return txt, m0_first10


def gen_random_dimacs(V: int, p: float, K: int, seed: int) -> str:
    rng = random.Random(seed)
    edges = [(u + 1, v + 1) for u in range(V) for v in range(u + 1, V) if rng.random() < p]
    return f'p edge {V} {len(edges)} {K}\n' + '\n'.join(f'e {u} {v}' for u, v in edges) + '\n'


def compute_v6_1_source_maps(repo: Path) -> dict:
    headers = sorted((repo / 'include').rglob('*.hpp'))
    headers_sha = {str(h.relative_to(repo)): sha256_file(h) for h in headers}
    headers_digest = sha256_bytes(json.dumps(headers_sha, sort_keys=True).encode())

    apps = sorted((repo / 'apps').glob('*.cpp'))
    apps_sha = {str(a.relative_to(repo)): sha256_file(a) for a in apps}
    apps_digest = sha256_bytes(json.dumps(apps_sha, sort_keys=True).encode())

    scripts_sha = {rel: sha256_file(repo / rel) for rel in V6_1_SCRIPTS}
    scripts_digest = sha256_bytes(json.dumps(scripts_sha, sort_keys=True).encode())

    payload = {
        'headers_sha256': headers_sha,
        'apps_sha256': apps_sha,
        'v6_1_scripts_sha256': scripts_sha,
    }
    sources_digest = sha256_bytes(json.dumps(payload, sort_keys=True).encode())
    return {
        'headers_sha256': headers_sha,
        'headers_digest': headers_digest,
        'apps_sha256': apps_sha,
        'apps_digest': apps_digest,
        'v6_1_scripts_sha256': scripts_sha,
        'v6_1_scripts_digest': scripts_digest,
        'sources_digest': sources_digest,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--opt-build', type=Path, required=True, help='Build directory for V6.1 optimized binaries')
    ap.add_argument('--base-build', type=Path, required=True, help='Build directory for pre-V6.1 baseline binaries')
    ap.add_argument('--base-sha', type=str, required=True, help='Explicit 40-hex Git SHA of the baseline snapshot matching --base-build')
    args = ap.parse_args()

    base_sha = args.base_sha.strip().lower()
    if len(base_sha) != 40 or any(c not in '0123456789abcdef' for c in base_sha):
        raise ValueError(f'--base-sha must be a 40-hex commit SHA, got: {args.base_sha}')

    compiler = subprocess.run(['c++', '--version'], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    compile_flags = '-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Werror'

    base_bins = {b: sha256_file(args.base_build / b) for b in ('vrptw', 'gcp', 'pfsp')}
    opt_bins = {b: sha256_file(args.opt_build / b) for b in ('vrptw', 'gcp', 'pfsp')}
    for b in ('vrptw', 'gcp', 'pfsp'):
        if base_bins[b] == opt_bins[b]:
            raise RuntimeError(f'Baseline and optimized {b} binary have identical SHA-256 ({base_bins[b]})!')

    src_maps = compute_v6_1_source_maps(REPO)
    corpora_sha = {rel: sha256_file(REPO / rel) for rel in V6_1_CORPORA}
    generated_corpora = {}

    with tempfile.TemporaryDirectory() as td_raw:
        td = Path(td_raw)
        qual_bin = td / 'qual'
        subprocess.run([
            'c++', '-std=c++17', '-O3', '-DNDEBUG', '-Wall', '-Wextra', '-Wpedantic', '-Werror',
            f'-I{REPO / "include"}', str(ROOT / 'qual.cpp'), '-o', str(qual_bin)
        ], check=True)
        opt_bins['qual'] = sha256_file(qual_bin)

        # 1. VRPTW A/B — Alternating AB/BA paired runs (C04, I01, I02, I03)
        vrptw_ab = []
        for inst_rel, secs, extra, label in [
            ('benchmarks/data/vrptw-solomon50.txt', 0.30, [], 'solomon50-full'),
            ('benchmarks/data/vrptw-solomon100.txt', 0.60, [], 'solomon100-full'),
            ('benchmarks/data/vrptw-solomon100.txt', 0.60, ['--no-ls'], 'solomon100-no-ls'),
        ]:
            data = (REPO / inst_rel).read_text()
            seeds = [301, 302, 303, 304, 305]
            runs = []
            for idx, s in enumerate(seeds):
                order = 'AB' if (idx % 2 == 0) else 'BA'
                cmd_b = [str(args.base_build / 'vrptw'), '--seconds', str(secs), '--seed', str(s), '--json'] + extra
                cmd_o = [str(args.opt_build / 'vrptw'), '--seconds', str(secs), '--seed', str(s), '--json'] + extra
                if order == 'AB':
                    xb = run_json(cmd_b, data)
                    xo = run_json(cmd_o, data)
                else:
                    xo = run_json(cmd_o, data)
                    xb = run_json(cmd_b, data)
                bcps = xb['children'] / max(1e-9, xb['elapsed'])
                ocps = xo['children'] / max(1e-9, xo['elapsed'])
                runs.append({
                    'seed': s, 'order': order,
                    'base_dist': xb['distance'], 'opt_dist': xo['distance'],
                    'base_feasible': bool(xb['feasible']), 'opt_feasible': bool(xo['feasible']),
                    'base_children': xb['children'], 'opt_children': xo['children'],
                    'base_elapsed': xb['elapsed'], 'opt_elapsed': xo['elapsed'],
                    'base_children_per_sec': bcps, 'opt_children_per_sec': ocps,
                    'paired_throughput_ratio': ocps / max(1e-9, bcps),
                    'base_split_calls': xb['split_calls'],
                    'opt_split_calls': xo['split_calls'],
                    'opt_split_cache_hits': xo['split_cache_hits'],
                    'opt_loop_allocations': xo['loop_allocations'],
                })

            w_check = 2000 if extra else 500000
            rb = subprocess.run([str(args.base_build / 'vrptw'), '--work', str(w_check), '--seed', '301', '--json'] + extra,
                                input=data, capture_output=True, text=True, check=True)
            ro = subprocess.run([str(args.opt_build / 'vrptw'), '--work', str(w_check), '--seed', '301', '--json'] + extra,
                                input=data, capture_output=True, text=True, check=True)
            sb, so = json.loads(rb.stderr.strip()), json.loads(ro.stderr.strip())
            exact_floats = (
                rb.stdout == ro.stdout
                and sb['children'] == so['children']
                and sb['local_moves'] == so['local_moves']
                and sb['cost'] == so['cost']
                and sb['verified_cost'] == so['verified_cost']
                and sb['distance'] == so['distance']
                and sb['time_warp'] == so['time_warp']
                and so['engine_cost'] == so['cost']
            )
            num_equiv = (
                rb.stdout == ro.stdout
                and sb['children'] == so['children']
                and sb['local_moves'] == so['local_moves']
                and abs(sb['cost'] - so['cost']) <= 1e-12 * max(1.0, abs(sb['cost']))
                and abs(sb['verified_cost'] - so['verified_cost']) <= 1e-12 * max(1.0, abs(sb['verified_cost']))
                and abs(sb['distance'] - so['distance']) <= 1e-12 * max(1.0, abs(sb['distance']))
                and abs(sb['time_warp'] - so['time_warp']) <= 1e-12
                and abs(so['engine_cost'] - so['cost']) <= 1e-12 * max(1.0, abs(so['cost']))
            )
            if not num_equiv:
                raise RuntimeError(f'VRPTW fixed-work equivalence check failed on {label}')
            fixed_work_check = {
                'work': w_check, 'seed': 301,
                'stdout_identical': rb.stdout == ro.stdout,
                'exact_float_match': exact_floats,
                'numerically_equivalent_1e12': num_equiv,
                'base_cost': sb['cost'], 'opt_cost': so['cost'], 'opt_engine_cost': so['engine_cost'],
                'base_verified_cost': sb['verified_cost'], 'opt_verified_cost': so['verified_cost'],
                'base_distance': sb['distance'], 'opt_distance': so['distance'],
                'base_time_warp': sb['time_warp'], 'opt_time_warp': so['time_warp'],
                'base_children': sb['children'], 'opt_children': so['children'],
                'base_local_moves': sb['local_moves'], 'opt_local_moves': so['local_moves'],
            }
            hit_rate = 100.0 * sum(r['opt_split_cache_hits'] for r in runs) / max(1, sum(r['opt_split_calls'] + r['opt_split_cache_hits'] for r in runs))
            paired_ratios = [r['paired_throughput_ratio'] for r in runs]
            vrptw_ab.append({
                'case': label, 'corpus': inst_rel, 'seconds': secs, 'seeds': len(seeds),
                'category': 'trajectory_identical' if exact_floats else 'numerically_equivalent',
                'fixed_work_check': fixed_work_check,
                'base_mean_dist': statistics.mean(r['base_dist'] for r in runs),
                'opt_mean_dist': statistics.mean(r['opt_dist'] for r in runs),
                'base_feasible': sum(1 for r in runs if r['base_feasible']),
                'opt_feasible': sum(1 for r in runs if r['opt_feasible']),
                'base_children': statistics.mean(r['base_children'] for r in runs),
                'opt_children': statistics.mean(r['opt_children'] for r in runs),
                'base_children_per_sec': statistics.mean(r['base_children_per_sec'] for r in runs),
                'opt_children_per_sec': statistics.mean(r['opt_children_per_sec'] for r in runs),
                'base_splits_per_child': statistics.mean(r['base_split_calls'] / max(1, r['base_children']) for r in runs),
                'opt_splits_per_child': statistics.mean(r['opt_split_calls'] / max(1, r['opt_children']) for r in runs),
                'cache_hit_rate_pct': hit_rate,
                'paired_ratio_mean': statistics.mean(paired_ratios),
                'paired_ratio_median': statistics.median(paired_ratios),
                'paired_ratio_stdev': statistics.stdev(paired_ratios) if len(paired_ratios) > 1 else 0.0,
                'zero_hot_allocations': all(r['opt_loop_allocations'] == 0 for r in runs),
                'runs': runs,
            })

        # 2. GCP A/B — Alternating AB/BA + Fixed-State Pure Kernel Microbenchmark (D02, I01-I03)
        dsjc250_txt = gen_random_dimacs(250, 0.5, 28, 2505)
        dsjc500_txt = gen_random_dimacs(500, 0.5, 48, 5005)
        sparse1000_txt = gen_random_dimacs(1000, 0.03, 10, 10003)
        generated_corpora['dsjc250-k28'] = {'generator': 'random_dimacs(V=250,p=0.5,K=28,seed=2505)', 'sha256': sha256_bytes(dsjc250_txt.encode())}
        generated_corpora['dsjc500-k48'] = {'generator': 'random_dimacs(V=500,p=0.5,K=48,seed=5005)', 'sha256': sha256_bytes(dsjc500_txt.encode())}
        generated_corpora['sparse1000-k10'] = {'generator': 'random_dimacs(V=1000,p=0.03,K=10,seed=10003)', 'sha256': sha256_bytes(sparse1000_txt.encode())}

        gcp_cases = [
            ('gcp-120-k10', (REPO / 'benchmarks/data/gcp-120-k10.col').read_text(), 0.30, [401, 402, 403, 404, 405], []),
            ('gcp-dsjc140-k18', (REPO / 'benchmarks/data/gcp-dsjc140-k18.col').read_text(), 0.60, [401, 402, 403, 404, 405], []),
            ('dsjc250-k28', dsjc250_txt, 0.60, [401, 402, 403], []),
            ('dsjc500-k48', dsjc500_txt, 0.80, [401, 402, 403], []),
            ('sparse1000-k10', sparse1000_txt, 0.60, [401, 402, 403], ['--tabu-steps', '1500']),
        ]
        gcp_ab = []
        for name, data, secs, seeds, extra in gcp_cases:
            runs = []
            for idx, s in enumerate(seeds):
                order = 'AB' if (idx % 2 == 0) else 'BA'
                cmd_b = [str(args.base_build / 'gcp'), '--seconds', str(secs), '--seed', str(s), '--json'] + extra
                cmd_o = [str(args.opt_build / 'gcp'), '--seconds', str(secs), '--seed', str(s), '--json'] + extra
                if order == 'AB':
                    xb = run_json(cmd_b, data)
                    xo = run_json(cmd_o, data)
                else:
                    xo = run_json(cmd_o, data)
                    xb = run_json(cmd_b, data)
                bmps = xb['tabu_moves'] / max(1e-9, xb['elapsed'])
                omps = xo['tabu_moves'] / max(1e-9, xo['elapsed'])
                runs.append({
                    'seed': s, 'order': order,
                    'base_conflicts': xb['conflicts'], 'opt_conflicts': xo['conflicts'],
                    'base_moves': xb['tabu_moves'], 'opt_moves': xo['tabu_moves'],
                    'base_elapsed': xb['elapsed'], 'opt_elapsed': xo['elapsed'],
                    'base_moves_per_sec': bmps, 'opt_moves_per_sec': omps,
                    'paired_speedup': omps / max(1e-9, bmps),
                    'opt_loop_allocations': xo['loop_allocations'],
                })
            ps = [r['paired_speedup'] for r in runs]
            gcp_ab.append({
                'case': name, 'seconds': secs, 'seeds': len(seeds),
                'category': 'stochastic_order_changed',
                'base_mean_conflicts': statistics.mean(r['base_conflicts'] for r in runs),
                'opt_mean_conflicts': statistics.mean(r['opt_conflicts'] for r in runs),
                'base_moves_per_sec': statistics.mean(r['base_moves_per_sec'] for r in runs),
                'opt_moves_per_sec': statistics.mean(r['opt_moves_per_sec'] for r in runs),
                'paired_speedup_mean': statistics.mean(ps),
                'paired_speedup_median': statistics.median(ps),
                'paired_speedup_stdev': statistics.stdev(ps) if len(ps) > 1 else 0.0,
                'zero_hot_allocations': all(r['opt_loop_allocations'] == 0 for r in runs),
                'runs': runs,
            })
        gcp_micro = run_json([str(qual_bin), 'gcp_micro'])

        # 3. PFSP A/B — Alternating AB/BA + Kernel Bit-Exact Check + Probe Decomposition + Taillard Verification (E02, E03, E04)
        ta051_txt, ta051_m0 = gen_taillard(50, 20, 1539989115)
        ta081_txt, ta081_m0 = gen_taillard(100, 20, 450926852)
        if ta051_m0 != [52, 95, 42, 75, 44, 57, 89, 53, 84, 62]:
            raise RuntimeError(f'Taillard ta051 machine-0 prefix mismatch: {ta051_m0}')
        if ta081_m0 != [12, 72, 29, 16, 22, 61, 69, 71, 86, 16]:
            raise RuntimeError(f'Taillard ta081 machine-0 prefix mismatch: {ta081_m0}')
        generated_corpora['ta051-50x20'] = {
            'generator': 'taillard1993_lcg(n=50,m=20,seed=1539989115,machine_major)',
            'm0_first10': ta051_m0,
            'sha256': sha256_bytes(ta051_txt.encode()),
        }
        generated_corpora['ta081-100x20'] = {
            'generator': 'taillard1993_lcg(n=100,m=20,seed=450926852,machine_major)',
            'm0_first10': ta081_m0,
            'sha256': sha256_bytes(ta081_txt.encode()),
        }

        pfsp_cases = [
            ('pfsp-50x10', (REPO / 'benchmarks/data/pfsp-50x10.txt').read_text(), 0.25),
            ('pfsp-100x10', (REPO / 'benchmarks/data/pfsp-100x10.txt').read_text(), 0.40),
            ('ta051-50x20', ta051_txt, 0.50),
            ('ta081-100x20', ta081_txt, 0.80),
        ]
        pfsp_ab = []
        for name, data, secs in pfsp_cases:
            # Kernel equivalence: old --no-swap vs new default (both have swap_polish=false)
            rb = subprocess.run([str(args.base_build / 'pfsp'), '--no-swap', '--work', '150000', '--seed', '201', '--json'],
                                input=data, capture_output=True, text=True, check=True)
            ro = subprocess.run([str(args.opt_build / 'pfsp'), '--work', '150000', '--seed', '201', '--json'],
                                input=data, capture_output=True, text=True, check=True)
            sb, so = json.loads(rb.stderr.strip()), json.loads(ro.stderr.strip())
            bit_exact = (
                rb.stdout == ro.stdout
                and sb['makespan'] == so['makespan']
                and sb['children'] == so['children']
                and sb['local_moves'] == so['local_moves']
                and sb['insert_evals'] == so['insert_evals']
            )
            if not bit_exact:
                raise RuntimeError(f'PFSP fixed-work kernel equivalence check failed on {name}')
            fixed_work_check = {
                'work': 150000, 'seed': 201,
                'compared_configs': 'base(--no-swap) vs opt(default swap_polish=false)',
                'stdout_identical': rb.stdout == ro.stdout,
                'bit_exact': bit_exact,
                'base_makespan': sb['makespan'], 'opt_makespan': so['makespan'],
                'base_children': sb['children'], 'opt_children': so['children'],
                'base_local_moves': sb['local_moves'], 'opt_local_moves': so['local_moves'],
                'base_insert_evals': sb['insert_evals'], 'opt_insert_evals': so['insert_evals'],
                'base_elapsed': sb['elapsed'], 'opt_elapsed': so['elapsed'],
                'kernel_fixed_work_speedup': sb['elapsed'] / max(1e-9, so['elapsed']),
            }

            seeds = [201, 202, 203, 204, 205]
            runs = []
            for idx, s in enumerate(seeds):
                order = 'AB' if (idx % 2 == 0) else 'BA'
                cb_def = [str(args.base_build / 'pfsp'), '--seconds', str(secs), '--seed', str(s), '--json']
                cb_nos = [str(args.base_build / 'pfsp'), '--no-swap', '--seconds', str(secs), '--seed', str(s), '--json']
                cb_nls = [str(args.base_build / 'pfsp'), '--no-ls', '--seconds', str(secs), '--seed', str(s), '--json']
                co_def = [str(args.opt_build / 'pfsp'), '--seconds', str(secs), '--seed', str(s), '--json']
                co_c1 = [str(args.opt_build / 'pfsp'), '--max-ls-passes', '1', '--seconds', str(secs), '--seed', str(s), '--json']
                co_c2 = [str(args.opt_build / 'pfsp'), '--max-ls-passes', '2', '--seconds', str(secs), '--seed', str(s), '--json']
                if order == 'AB':
                    xb = run_json(cb_def, data)
                    xbn = run_json(cb_nos, data)
                    xnl = run_json(cb_nls, data)
                    xo = run_json(co_def, data)
                    xc1 = run_json(co_c1, data)
                    xc2 = run_json(co_c2, data)
                else:
                    xo = run_json(co_def, data)
                    xc1 = run_json(co_c1, data)
                    xc2 = run_json(co_c2, data)
                    xb = run_json(cb_def, data)
                    xbn = run_json(cb_nos, data)
                    xnl = run_json(cb_nls, data)
                bcps = xb['children'] / max(1e-9, xb['elapsed'])
                bncps = xbn['children'] / max(1e-9, xbn['elapsed'])
                ocps = xo['children'] / max(1e-9, xo['elapsed'])
                runs.append({
                    'seed': s, 'order': order,
                    'base_default_makespan': xb['makespan'], 'base_noswap_makespan': xbn['makespan'],
                    'no_ls_makespan': xnl['makespan'],
                    'opt_full_makespan': xo['makespan'], 'opt_cap1_makespan': xc1['makespan'], 'opt_cap2_makespan': xc2['makespan'],
                    'base_default_children_per_sec': bcps,
                    'base_noswap_children_per_sec': bncps,
                    'opt_full_children_per_sec': ocps,
                    'paired_ratio_vs_default': ocps / max(1e-9, bcps),
                    'paired_ratio_vs_noswap': ocps / max(1e-9, bncps),
                    'base_elapsed': xb['elapsed'], 'opt_elapsed': xo['elapsed'],
                    'opt_loop_allocations': xo['loop_allocations'] + xc1['loop_allocations'] + xc2['loop_allocations'],
                })
            pr_def = [r['paired_ratio_vs_default'] for r in runs]
            pr_nos = [r['paired_ratio_vs_noswap'] for r in runs]
            pfsp_ab.append({
                'case': name, 'seconds': secs, 'seeds': len(seeds),
                'category': 'kernel_bit_exact_default_changed',
                'fixed_work_check': fixed_work_check,
                'base_default_mean': statistics.mean(r['base_default_makespan'] for r in runs),
                'base_noswap_mean': statistics.mean(r['base_noswap_makespan'] for r in runs),
                'no_ls_mean': statistics.mean(r['no_ls_makespan'] for r in runs),
                'opt_full_mean': statistics.mean(r['opt_full_makespan'] for r in runs),
                'opt_full_min': min(r['opt_full_makespan'] for r in runs),
                'opt_cap1_mean': statistics.mean(r['opt_cap1_makespan'] for r in runs),
                'opt_cap2_mean': statistics.mean(r['opt_cap2_makespan'] for r in runs),
                'opt_cap2_min': min(r['opt_cap2_makespan'] for r in runs),
                'paired_ratio_vs_default_mean': statistics.mean(pr_def),
                'paired_ratio_vs_default_median': statistics.median(pr_def),
                'paired_ratio_vs_noswap_mean': statistics.mean(pr_nos),
                'paired_ratio_vs_noswap_median': statistics.median(pr_nos),
                'zero_hot_allocations': all(r['opt_loop_allocations'] == 0 for r in runs),
                'runs': runs,
            })

        pfsp_decomp = {
            'pfsp-100x10': run_json([str(qual_bin), 'pfsp_decomp'], (REPO / 'benchmarks/data/pfsp-100x10.txt').read_text()),
            'ta081-100x20': run_json([str(qual_bin), 'pfsp_decomp'], ta081_txt),
        }

        # 4. Surrogate refit ablation, trace-estimated & direct wall-clock rentability (A04, B04)
        surrogate_qual = run_json([str(qual_bin), 'surrogate'])

        # 5. TSP 2k-15k scaling & adversarial distributions (separate process per run for exact peak RSS in MiB)
        tsp_runs = []
        for n in (2000, 2001, 4000, 8000, 15000):
            tsp_runs.append(run_json([str(qual_bin), 'tsp', 'uniform', str(n), '0.5']))
        for n in (4000, 15000):
            for dist in ('clustered', 'collinear', 'anisotropic', 'coincident', 'single_outlier'):
                tsp_runs.append(run_json([str(qual_bin), 'tsp', dist, str(n), '0.5']))

        # 6. MOEA/D & MAP-Elites algorithmic quality qualification (F01, F02, F04)
        moqd_qual = run_json([str(qual_bin), 'moqd'])

        # 7. Ranking 5-fold CV & white-box heuristic Coordinate Ascent baseline (G01, G02, G03)
        ranking_qual = run_json([str(qual_bin), 'ranking', str(REPO / 'benchmarks/data/ranking-bm25f-50q.txt')])

    out = {
        'provenance': {
            'baseline_git_sha': base_sha,
            'platform': platform.platform(),
            'machine': platform.machine(),
            'compiler': compiler,
            'compile_flags': compile_flags,
            'headers_sha256': src_maps['headers_sha256'],
            'headers_digest': src_maps['headers_digest'],
            'apps_sha256': src_maps['apps_sha256'],
            'apps_digest': src_maps['apps_digest'],
            'v6_1_scripts_sha256': src_maps['v6_1_scripts_sha256'],
            'v6_1_scripts_digest': src_maps['v6_1_scripts_digest'],
            'sources_digest': src_maps['sources_digest'],
            'base_binaries_sha256': base_bins,
            'opt_binaries_sha256': opt_bins,
            'corpora_sha256': corpora_sha,
            'generated_corpora': generated_corpora,
        },
        'vrptw_ab': vrptw_ab,
        'gcp_ab': gcp_ab,
        'gcp_micro': gcp_micro,
        'pfsp_ab': pfsp_ab,
        'pfsp_decomp': pfsp_decomp,
        'surrogate_qual': surrogate_qual,
        'tsp_scaling': tsp_runs,
        'moqd_qual': moqd_qual,
        'ranking_qual': ranking_qual,
    }
    (ROOT / 'results.json').write_text(json.dumps(out, indent=2) + '\n')
    print(f'Wrote {ROOT / "results.json"} successfully.')


if __name__ == '__main__':
    main()
