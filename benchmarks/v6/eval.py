#!/usr/bin/env python3
"""Reproducible V5+V6 benchmark campaign with independent verification, raw per-run provenance, and zero-allocation checks."""
import argparse, hashlib, json, math, os, platform, random, statistics, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
DATA = REPO / 'benchmarks/data'

CORPUS_FILES = (
    'benchmarks/data/pfsp-50x10.txt',
    'benchmarks/data/pfsp-100x10.txt',
    'benchmarks/data/vrptw-solomon50.txt',
    'benchmarks/data/vrptw-solomon100.txt',
    'benchmarks/data/gcp-120-k10.col',
    'benchmarks/data/gcp-dsjc140-k18.col',
    'benchmarks/data/ranking-bm25f-50q.txt',
    'benchmarks/v2/data/final-1-uniform-300.txt',
)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_tsp(stdout: str, pts, rep_len: float) -> float:
    route = list(map(int, stdout.split()))
    if not (len(route) == len(pts) + 1 and route[0] == route[-1] == 0 and sorted(route[:-1]) == list(range(len(pts)))):
        raise ValueError('invalid TSP tour')
    length = sum(math.dist(pts[i], pts[j]) for i, j in zip(route, route[1:]))
    if abs(length - rep_len) > 1e-6 * max(1.0, length):
        raise ValueError(f'TSP length mismatch: {length} vs {rep_len}')
    return length


def verify_pfsp(stdout: str, n: int, m: int, proc, rep_cmax: int) -> int:
    lines = [l.strip() for l in stdout.splitlines() if l.strip()]
    out_c = int(lines[0])
    perm = list(map(int, lines[1].split()))
    if sorted(perm) != list(range(n)):
        raise ValueError('invalid PFSP permutation')
    comp = [0] * m
    for u in perm:
        comp[0] += proc[u][0]
        for j in range(1, m):
            comp[j] = max(comp[j], comp[j - 1]) + proc[u][j]
    if comp[-1] != out_c or out_c != rep_cmax:
        raise ValueError(f'PFSP makespan mismatch: {comp[-1]} vs {out_c} vs {rep_cmax}')
    return comp[-1]


def verify_vrptw(stdout: str, nodes, cap: int, rep_dist: float, rep_tw: float):
    lines = [l.split() for l in stdout.splitlines() if l.strip()]
    out_d, out_r, out_tw = float(lines[0][0]), int(lines[0][1]), float(lines[0][2])
    if len(lines) - 1 != out_r:
        raise ValueError('VRPTW route count mismatch')
    seen = set()
    tot_d = 0.0
    tot_tw = 0.0
    dep = nodes[0]
    for rline in lines[1:]:
        seq = list(map(int, rline))
        if seq[0] != 0 or seq[-1] != 0:
            raise ValueError('VRPTW route missing depot endpoints')
        load = 0
        t = dep[3] + dep[5]
        prev = 0
        for u in seq[1:-1]:
            if u < 1 or u >= len(nodes) or u in seen:
                raise ValueError(f'VRPTW invalid/duplicate customer {u}')
            seen.add(u)
            nd = nodes[u]
            load += nd[2]
            d = math.hypot(nodes[prev][0] - nd[0], nodes[prev][1] - nd[1])
            tot_d += d
            arr = max(t + d, nd[3])
            if arr > nd[4]:
                tot_tw += arr - nd[4]
                arr = nd[4]
            t = arr + nd[5]
            prev = u
        if load > cap:
            raise ValueError(f'VRPTW capacity violated: {load} > {cap}')
        db = math.hypot(nodes[prev][0] - dep[0], nodes[prev][1] - dep[1])
        tot_d += db
        if t + db > dep[4]:
            tot_tw += (t + db) - dep[4]
    if len(seen) != len(nodes) - 1:
        raise ValueError('VRPTW missed customers')
    if abs(tot_d - out_d) > 1e-5 * max(1.0, tot_d) or abs(tot_d - rep_dist) > 1e-5 * max(1.0, tot_d):
        raise ValueError(f'VRPTW dist mismatch: {tot_d} vs {out_d} vs {rep_dist}')
    if abs(tot_tw - out_tw) > 1e-5 or abs(tot_tw - rep_tw) > 1e-5:
        raise ValueError(f'VRPTW tw mismatch: {tot_tw} vs {out_tw} vs {rep_tw}')
    return tot_d, tot_tw


def verify_gcp(stdout: str, v_cnt: int, k_col: int, edges, rep_conf: int) -> int:
    lines = [l.strip() for l in stdout.splitlines() if l.strip()]
    out_c = int(lines[0].split()[0])
    cols = list(map(int, lines[1].split()))
    if len(cols) != v_cnt or any(c < 0 or c >= k_col for c in cols):
        raise ValueError('invalid GCP coloring')
    conf = sum(1 for u, v in edges if cols[u] == cols[v])
    if conf != out_c or conf != rep_conf:
        raise ValueError(f'GCP conflict mismatch: {conf} vs {out_c} vs {rep_conf}')
    return conf


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--build-san', type=Path, required=True)
    p.add_argument('--build-tsan', type=Path, required=True)
    p.add_argument('--standalone', type=Path, required=True)
    args = p.parse_args()

    b = args.build.resolve()
    cg_bin = args.standalone.resolve()
    comp = subprocess.run(['c++', '--version'], capture_output=True, text=True, check=True).stdout.splitlines()[0]

    binaries_map = {
        name: sha256_file(b / name)
        for name in ('tsp', 'pfsp', 'vrptw', 'gcp', 'ranking', 'surrogate')
    }
    corpus_map = {rel: sha256_file(REPO / rel) for rel in CORPUS_FILES}

    results = {
        'platform': platform.platform(),
        'machine': platform.machine(),
        'compiler': comp,
        'binaries': binaries_map,
        'corpus_sha256': corpus_map,
    }

    # 1. Sparse TSP (N=2500 & N=4000, strictly above DENSE_LIMIT=2000): GA vs Multi-start Local Search
    sparse_tsp = []
    for n, gseed, sec in [(2500, 952500, 1.5), (4000, 954000, 2.0)]:
        rng = random.Random(gseed)
        pts = [(round(rng.uniform(0, 10000)), round(rng.uniform(0, 10000))) for _ in range(n)]
        raw = f'{n}\n' + ''.join(f'{x} {y}\n' for x, y in pts)
        ga_l, loc_l, gpx_s, runs = [], [], [], []
        for seed in [701, 702, 703]:
            res_s = {}
            for mode in (['ga', 'local'] if (seed & 1) else ['local', 'ga']):
                cmd = [str(b / 'tsp'), '--seed', str(seed), '--seconds', str(sec), '--json']
                if mode == 'local':
                    cmd += ['--mode', 'local']
                r = subprocess.run(cmd, input=raw, capture_output=True, text=True, check=True)
                st = json.loads(r.stderr)
                if st['loop_allocations'] != 0 or not st.get('sparse', False):
                    raise ValueError(f'Sparse TSP check failed on N={n}: {st}')
                verify_tsp(r.stdout, pts, st['length'])
                res_s[mode] = st
            gl = res_s['ga']['length']
            ll = res_s['local']['length']
            gs = res_s['ga'].get('gpx_success', 0)
            gain = 100.0 * (1.0 - gl / ll)
            ga_l.append(gl); loc_l.append(ll); gpx_s.append(gs)
            runs.append({
                'seed': seed, 'ga_length': gl, 'local_length': ll,
                'gain_percent': gain, 'gpx_success': gs, 'sparse': True, 'loop_allocations': 0,
            })
        sparse_tsp.append({
            'name': f'sparse-uniform-{n}', 'n': n, 'seconds': sec, 'seeds': 3,
            'local_mean': statistics.mean(loc_l), 'ga_mean': statistics.mean(ga_l),
            'mean_gain_percent': statistics.mean(r['gain_percent'] for r in runs),
            'mean_gpx_success': statistics.mean(gpx_s),
            'sparse': True, 'zero_hot_allocations': True,
            'runs': runs,
        })
    results['sparse_tsp'] = sparse_tsp

    # 2. PFSP (pfsp-50x10, pfsp-100x10): full Taillard memetic vs --no-ls
    pfsp_res = []
    for fname, sec in [('pfsp-50x10.txt', 0.25), ('pfsp-100x10.txt', 0.40)]:
        raw = (DATA / fname).read_text()
        toks = list(map(int, raw.split()))
        n_j, m_m = toks[0], toks[1]
        proc = [toks[2 + i * m_m:2 + (i + 1) * m_m] for i in range(n_j)]
        c_full, c_nols, runs = [], [], []
        for seed in range(201, 206):
            r1 = subprocess.run([str(b / 'pfsp'), '--seed', str(seed), '--seconds', str(sec), '--json'],
                                input=raw, capture_output=True, text=True, check=True)
            r2 = subprocess.run([str(b / 'pfsp'), '--seed', str(seed), '--seconds', str(sec), '--no-ls', '--json'],
                                input=raw, capture_output=True, text=True, check=True)
            s1, s2 = json.loads(r1.stderr), json.loads(r2.stderr)
            if s1['loop_allocations'] != 0 or s2['loop_allocations'] != 0:
                raise ValueError('PFSP non-zero allocs')
            cf = verify_pfsp(r1.stdout, n_j, m_m, proc, s1['makespan'])
            cn = verify_pfsp(r2.stdout, n_j, m_m, proc, s2['makespan'])
            c_full.append(cf); c_nols.append(cn)
            runs.append({
                'seed': seed, 'full_makespan': cf, 'no_ls_makespan': cn,
                'gain_percent': 100.0 * (1.0 - cf / cn), 'loop_allocations': 0,
            })
        pfsp_res.append({
            'name': fname.replace('.txt', ''), 'jobs': n_j, 'machines': m_m, 'seconds': sec, 'seeds': 5,
            'full_mean': statistics.mean(c_full), 'full_min': min(c_full),
            'no_ls_mean': statistics.mean(c_nols),
            'mean_gain_percent': statistics.mean(r['gain_percent'] for r in runs),
            'zero_hot_allocations': True,
            'runs': runs,
        })
    results['pfsp'] = pfsp_res

    # 3. VRPTW (vrptw-solomon50, vrptw-solomon100): full HGS-VRPTW vs --no-ls
    vrptw_res = []
    for fname, sec in [('vrptw-solomon50.txt', 0.30), ('vrptw-solomon100.txt', 0.60)]:
        raw = (DATA / fname).read_text()
        lines = [l.split() for l in raw.splitlines() if l.strip()]
        n_c, cap = int(lines[0][0]), int(lines[0][1])
        dep = (float(lines[1][0]), float(lines[1][1]), 0, float(lines[1][2]), float(lines[1][3]), float(lines[1][4]))
        nodes = [dep] + [(float(l[0]), float(l[1]), int(l[2]), float(l[3]), float(l[4]), float(l[5])) for l in lines[2:]]
        d_full, d_nols, r_full, runs, feas_cnt = [], [], [], [], 0
        for seed in range(301, 306):
            r1 = subprocess.run([str(b / 'vrptw'), '--seed', str(seed), '--seconds', str(sec), '--json'],
                                input=raw, capture_output=True, text=True, check=True)
            r2 = subprocess.run([str(b / 'vrptw'), '--seed', str(seed), '--seconds', str(sec), '--no-ls', '--json'],
                                input=raw, capture_output=True, text=True, check=True)
            s1, s2 = json.loads(r1.stderr), json.loads(r2.stderr)
            if s1['loop_allocations'] != 0 or s2['loop_allocations'] != 0:
                raise ValueError('VRPTW non-zero allocs')
            dist1, tw1 = verify_vrptw(r1.stdout, nodes, cap, s1['distance'], s1['time_warp'])
            dist2, tw2 = verify_vrptw(r2.stdout, nodes, cap, s2['distance'], s2['time_warp'])
            feas = (tw1 <= 1e-9 and s1.get('capacity_excess', 0) == 0 and s1.get('feasible') is True)
            if feas:
                feas_cnt += 1
            d_full.append(dist1); d_nols.append(dist2); r_full.append(s1['routes'])
            runs.append({
                'seed': seed, 'full_dist': dist1, 'full_routes': s1['routes'], 'full_tw': tw1,
                'feasible': feas, 'no_ls_dist': dist2, 'no_ls_tw': tw2,
                'gain_percent': 100.0 * (1.0 - dist1 / dist2), 'loop_allocations': 0,
            })
        vrptw_res.append({
            'name': fname.replace('.txt', ''), 'customers': n_c, 'capacity': cap, 'seconds': sec, 'seeds': 5,
            'full_mean_dist': statistics.mean(d_full), 'full_min_dist': min(d_full),
            'full_mean_routes': statistics.mean(r_full), 'feasible_runs': feas_cnt,
            'no_ls_mean_dist': statistics.mean(d_nols),
            'mean_gain_percent': statistics.mean(r['gain_percent'] for r in runs),
            'zero_hot_allocations': True,
            'runs': runs,
        })
    results['vrptw'] = vrptw_res

    # 4. GCP (gcp-120-k10.col, gcp-dsjc140-k18.col): HEA (GPX+TabuCol) vs uniform crossover vs Tabu-only
    gcp_res = []
    for fname, sec in [('gcp-120-k10.col', 0.30), ('gcp-dsjc140-k18.col', 0.60)]:
        raw = (DATA / fname).read_text()
        V, K, edges = 0, 0, []
        for l in raw.splitlines():
            s = l.strip()
            if not s or s.startswith('c'):
                continue
            toks = s.split()
            if toks[0] == 'p':
                V = int(toks[2]); K = int(toks[4])
            elif toks[0] == 'e':
                u, v = int(toks[1]) - 1, int(toks[2]) - 1
                if u == v:
                    raise ValueError('self-loop in GCP corpus')
                edges.append((min(u, v), max(u, v)))
        edges = sorted(set(edges))
        c_hea, c_uni, c_tabu, runs = [], [], [], []
        for seed in range(401, 406):
            row = {'seed': seed, 'loop_allocations': 0}
            for extra, bucket, key in [([], c_hea, 'hea_conflicts'), (['--uniform-crossover'], c_uni, 'uniform_conflicts'), (['--mode', 'tabu'], c_tabu, 'tabu_conflicts')]:
                r = subprocess.run([str(b / 'gcp'), '--seed', str(seed), '--seconds', str(sec), '--json'] + extra,
                                   input=raw, capture_output=True, text=True, check=True)
                st = json.loads(r.stderr)
                if st['loop_allocations'] != 0:
                    raise ValueError('GCP non-zero allocs')
                c_val = verify_gcp(r.stdout, V, K, edges, st['conflicts'])
                bucket.append(c_val)
                row[key] = c_val
            runs.append(row)
        gcp_res.append({
            'name': fname.replace('.col', ''), 'vertices': V, 'edges': len(edges), 'colors': K,
            'seconds': sec, 'seeds': 5,
            'hea_mean_conflicts': statistics.mean(c_hea), 'hea_zero_runs': sum(x == 0 for x in c_hea),
            'uniform_mean_conflicts': statistics.mean(c_uni), 'uniform_zero_runs': sum(x == 0 for x in c_uni),
            'tabu_mean_conflicts': statistics.mean(c_tabu), 'tabu_zero_runs': sum(x == 0 for x in c_tabu),
            'zero_hot_allocations': True,
            'runs': runs,
        })
    results['gcp'] = gcp_res

    # 5. Ranking Calibration (ranking-bm25f-50q.txt, exact 200 real evals x 5 seeds across all 6 solvers)
    rk_raw = (DATA / 'ranking-bm25f-50q.txt').read_text()
    rk_solvers = {}
    for sol in ('lshade', 'sepcma', 'brkga', 'bo', 'sa-lshade', 'sa-sepcma'):
        vals, sqs, runs = [], [], []
        for seed in range(501, 506):
            r = subprocess.run([str(b / 'ranking'), '--solver', sol, '--work', '200', '--seed', str(seed), '--json'],
                               input=rk_raw, capture_output=True, text=True, check=True)
            st = json.loads(r.stderr)
            if st['loop_allocations'] != 0 or st['evaluations'] != 200:
                raise ValueError(f'Ranking {sol} failed strict 200-eval/zero-alloc check: {st}')
            vals.append(st['ndcg']); sqs.append(st.get('surrogate_queries', 0))
            runs.append({
                'seed': seed, 'ndcg': st['ndcg'], 'evaluations': st['evaluations'],
                'surrogate_queries': st.get('surrogate_queries', 0), 'loop_allocations': 0,
            })
        rk_solvers[sol] = {
            'mean_ndcg': statistics.mean(vals), 'max_ndcg': max(vals),
            'mean_surrogate_queries': statistics.mean(sqs), 'zero_hot_allocations': True,
            'runs': runs,
        }
    results['ranking_200evals'] = {'work': 200, 'seeds': 5, 'solvers': rk_solvers}

    # 6. Surrogate Expensive Black-Box Suite (150 real evals x 5 seeds: BO / SA-L-SHADE / SA-sep-CMA vs L-SHADE / sep-CMA)
    surr_bench = {}
    for bench in ('hartmann6', 'oscillator8', 'ackley10', 'rosenbrock10'):
        surr_bench[bench] = {}
        for sol in ('bo', 'sa-lshade', 'sa-sepcma', 'lshade', 'sepcma'):
            vals, sqs, runs = [], [], []
            for seed in range(601, 606):
                r = subprocess.run([str(b / 'surrogate'), '--benchmark', bench, '--solver', sol,
                                    '--work', '150', '--seed', str(seed), '--json'],
                                   capture_output=True, text=True, check=True)
                st = json.loads(r.stderr)
                if st['loop_allocations'] != 0 or st['evaluations'] != 150:
                    raise ValueError(f'Surrogate {bench}/{sol} failed check: {st}')
                vals.append(st['best_score']); sqs.append(st.get('surrogate_queries', 0))
                runs.append({
                    'seed': seed, 'best_score': st['best_score'], 'evaluations': st['evaluations'],
                    'surrogate_queries': st.get('surrogate_queries', 0), 'loop_allocations': 0,
                })
            surr_bench[bench][sol] = {
                'mean': statistics.mean(vals), 'median': statistics.median(vals), 'min': min(vals),
                'mean_surrogate_queries': statistics.mean(sqs), 'zero_hot_allocations': True,
                'runs': runs,
            }
    results['surrogate_150evals'] = {'work': 150, 'seeds': 5, 'benchmarks': surr_bench}

    (ROOT / 'results.json').write_text(json.dumps(results, indent=2) + '\n')

    # Standalone JSON
    cg_src = REPO / 'codingame/travelling_salesman.cpp'
    raw_f1 = (REPO / 'benchmarks/v2/data/final-1-uniform-300.txt').read_bytes()
    f1_lines = [l for l in raw_f1.decode().splitlines() if l.strip()]
    f1_pts = [tuple(map(float, l.split())) for l in f1_lines[1:]]
    t0 = time.perf_counter()
    res_cg = subprocess.run([str(cg_bin)], input=raw_f1, capture_output=True, check=True)
    wall_cg = time.perf_counter() - t0
    cg_route = list(map(int, res_cg.stdout.split()))
    cg_len = verify_tsp(res_cg.stdout.decode(), f1_pts, sum(
        math.dist(f1_pts[i], f1_pts[j]) for i, j in zip(cg_route, cg_route[1:])))
    src_bytes = cg_src.read_bytes()
    standalone = {
        'source_file': 'codingame/travelling_salesman_v5.cpp',
        'source_bytes': len(src_bytes),
        'under_100kb_limit': len(src_bytes) < 100000,
        'source_sha256': hashlib.sha256(src_bytes).hexdigest(),
        'binary_sha256': sha256_file(cg_bin),
        'instance': 'final-1-uniform-300',
        'wall': wall_cg,
        'length': cg_len,
        'stderr_empty': len(res_cg.stderr) == 0,
    }
    (ROOT / 'standalone.json').write_text(json.dumps(standalone, indent=2) + '\n')

    # Provenance & structured fail-fast sanitizers.txt
    headers = sorted((REPO / 'include').rglob('*.hpp'))
    headers_sha = {str(h.relative_to(REPO)): sha256_file(h) for h in headers}
    headers_digest = hashlib.sha256(json.dumps(headers_sha, sort_keys=True).encode()).hexdigest()
    prov = {
        'platform': platform.platform(),
        'machine': platform.machine(),
        'compiler': comp,
        'tsp_sha256': binaries_map['tsp'],
        'binaries_sha256': dict(binaries_map),
        'corpus_sha256': dict(corpus_map),
        'standalone_sha256': sha256_file(cg_bin),
        'headers_digest': headers_digest,
        'headers_sha256': headers_sha,
    }
    (ROOT / 'provenance.json').write_text(json.dumps(prov, indent=2) + '\n')

    san_env = dict(os.environ, ASAN_OPTIONS='halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
    tsan_env = dict(os.environ, TSAN_OPTIONS='halt_on_error=1')
    san_out = subprocess.run(['ctest', '--test-dir', str(args.build_san), '--output-on-failure', '--verbose'],
                             capture_output=True, text=True, env=san_env, check=True).stdout
    tsan_out = subprocess.run(['ctest', '--test-dir', str(args.build_tsan), '--output-on-failure', '--verbose'],
                              capture_output=True, text=True, env=tsan_env, check=True).stdout
    san_out = san_out.replace(str(args.build_san.resolve()), 'build-san')
    tsan_out = tsan_out.replace(str(args.build_tsan.resolve()), 'build-tsan')
    san_txt = (
        f'headers_digest: {headers_digest}\n'
        f'tsp_sha256: {prov["tsp_sha256"]}\n'
        f'=== ASAN+UBSAN (GA_SANITIZE=ON) ===\n{san_out}\n'
        f'=== TSAN (-fsanitize=thread) ===\n{tsan_out}\n'
    )
    (ROOT / 'sanitizers.txt').write_text(san_txt)
    print(f'V5+V6 evaluation complete! headers_digest={headers_digest[:12]} standalone_bytes={len(src_bytes)}')


if __name__ == '__main__':
    main()
