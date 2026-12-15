#!/usr/bin/env python3
"""Evaluate V4 new problem solvers (CVRP, Weighted MAX-3SAT, QAP) and large-scale TSP (N=600, N=1000),
with independent verification of every stdout solution, wall-clock timing, and zero-allocation checks."""
import argparse, hashlib, json, math, platform, random, statistics, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'data'

def gen_large_tsp(n, kind, seed):
    rng = random.Random(seed)
    centres = [(rng.uniform(500, 9500), rng.uniform(500, 9500)) for _ in range(16)]
    pts = []
    for _ in range(n):
        if kind == 'uniform':
            x, y = rng.uniform(0, 10000), rng.uniform(0, 10000)
        else:
            cx, cy = centres[rng.randrange(len(centres))]
            x, y = cx + rng.gauss(0, 260), cy + rng.gauss(0, 260)
        pts.append((round(x), round(y)))
    raw = f"{n}\n" + "".join(f"{x} {y}\n" for x, y in pts)
    return pts, raw

def verify_tsp(stdout, pts, rep_len):
    route = list(map(int, stdout.split()))
    assert len(route) == len(pts) + 1 and route[0] == route[-1] == 0 and sorted(route[:-1]) == list(range(len(pts)))
    length = sum(math.dist(pts[i], pts[j]) for i, j in zip(route, route[1:]))
    assert abs(length - rep_len) <= 1e-6 * max(1.0, length)
    return length

def verify_cvrp(stdout, pts, cap, rep_cost):
    lines = [l.split() for l in stdout.splitlines() if l.strip()]
    out_cost = float(lines[0][0]); num_r = int(lines[0][1])
    assert len(lines) - 1 == num_r and abs(out_cost - rep_cost) < 1e-6
    seen = set(); total = 0
    for rline in lines[1:]:
        nodes = list(map(int, rline))
        assert nodes[0] == 0 and nodes[-1] == 0
        assert sum(pts[u][2] for u in nodes[1:-1]) <= cap
        for u in nodes[1:-1]:
            assert 1 <= u <= len(pts) - 1 and u not in seen
            seen.add(u)
        for u, v in zip(nodes, nodes[1:]):
            total += math.floor(math.dist((pts[u][0], pts[u][1]), (pts[v][0], pts[v][1])) + 0.5)
    assert len(seen) == len(pts) - 1 and abs(total - rep_cost) < 1e-6
    return total

def verify_maxsat(stdout, n_v, clauses, rep_sat):
    lines = stdout.splitlines()
    sat_out = float(lines[0].split()[0])
    assign = {abs(int(x)): (int(x) > 0) for x in lines[1].split()}
    assert len(assign) == n_v
    ver = sum(w for w, lits in clauses if any((assign[abs(l)] if l > 0 else not assign[abs(l)]) for l in lits))
    assert abs(ver - sat_out) < 1e-6 and abs(ver - rep_sat) < 1e-6
    return ver

def verify_qap(stdout, nq, F, D, rep_cost):
    lines = stdout.splitlines()
    perm = list(map(int, lines[1].split()))
    assert sorted(perm) == list(range(nq))
    ver = sum(F[i][j] * D[perm[i]][perm[j]] for i in range(nq) for j in range(nq))
    assert abs(ver - float(lines[0])) < 1e-6 and abs(ver - rep_cost) < 1e-6
    return ver

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    b = args.build.resolve()

    summary = {
        'platform': platform.platform(),
        'machine': platform.machine(),
        'binaries': {
            name: hashlib.sha256((b / name).read_bytes()).hexdigest()
            for name in ('tsp', 'cvrp', 'maxsat', 'qap')
        },
    }

    # 1. Large-scale TSP scaling (N = 600 and N = 1000, beyond V3's 300-city cap): GA V4 vs Multi-start Local Search
    large_tsp = []
    for n, kind, gseed in [(600, 'uniform', 910600), (600, 'clustered', 920600), (1000, 'uniform', 911000)]:
        pts, raw = gen_large_tsp(n, kind, gseed)
        ga_lens, loc_lens, ga_gpx, ga_b2 = [], [], [], []
        for seed in [701, 702, 703]:
            order = ['ga', 'local'] if (seed & 1) else ['local', 'ga']
            res_seed = {}
            for mode in order:
                cmd = [str(b / 'tsp'), '--seed', str(seed), '--seconds', '1.5', '--json']
                if mode == 'local': cmd += ['--mode', 'local']
                r = subprocess.run(cmd, input=raw, capture_output=True, text=True, check=True)
                st = json.loads(r.stderr)
                assert st['loop_allocations'] == 0
                verify_tsp(r.stdout, pts, st['length'])
                res_seed[mode] = st
            ga_lens.append(res_seed['ga']['length'])
            loc_lens.append(res_seed['local']['length'])
            ga_gpx.append(res_seed['ga']['gpx_success'])
            ga_b2.append(res_seed['ga']['block2_uses'])
        gains = [100.0 * (1.0 - g / l) for g, l in zip(ga_lens, loc_lens)]
        large_tsp.append({
            'name': f'large-{kind}-{n}', 'n': n, 'seconds': 1.5,
            'local_mean': statistics.mean(loc_lens), 'ga_mean': statistics.mean(ga_lens),
            'mean_gain_percent': statistics.mean(gains),
            'mean_gpx_success': statistics.mean(ga_gpx), 'mean_block2': statistics.mean(ga_b2),
            'zero_hot_allocations': True,
        })
    summary['large_tsp'] = large_tsp

    # 2. Diverse CVRP corpus ablation at matched wall-clock time (5 seeds each): HGS with SWAP* vs without SWAP*
    cvrp_corpus = []
    for cname, cfile, csec in [
        ('cvrp-50', 'cvrp-50.txt', 0.15),
        ('cvrp-clustered-60', 'cvrp-clustered-60.txt', 0.20),
        ('cvrp-eccentric-75', 'cvrp-eccentric-75.txt', 0.25),
        ('cvrp-large-100', 'cvrp-large-100.txt', 0.35),
    ]:
        cvrp_raw = (DATA / cfile).read_text()
        clines = [l.split() for l in cvrp_raw.splitlines() if l.strip()]
        n_cust, cap = map(int, clines[0])
        dx, dy = map(float, clines[1])
        cpts = [(dx, dy, 0)] + [(float(x), float(y), int(q)) for x, y, q in clines[2:]]
        c_with, c_no, ss_moves, w_with, w_no = [], [], [], [], []
        for seed in range(501, 506):
            res_c = {}
            for mode in (['with', 'without'] if (seed & 1) else ['without', 'with']):
                cmd = [str(b / 'cvrp'), '--seed', str(seed), '--seconds', str(csec), '--integer', '--json']
                if mode == 'without': cmd.append('--no-swap-star')
                t0 = time.perf_counter()
                r = subprocess.run(cmd, input=cvrp_raw, capture_output=True, text=True, check=True)
                wall = time.perf_counter() - t0
                st = json.loads(r.stderr); assert st['loop_allocations'] == 0
                verify_cvrp(r.stdout, cpts, cap, st['cost'])
                st['wall'] = wall
                res_c[mode] = st
            c_with.append(res_c['with']['cost']); c_no.append(res_c['without']['cost'])
            ss_moves.append(res_c['with']['swap_star_moves'])
            w_with.append(res_c['with']['wall']); w_no.append(res_c['without']['wall'])
        entry = {
            'name': cname, 'n': n_cust, 'capacity': cap, 'seconds': csec, 'seeds': 5,
            'with_swap_star_mean': statistics.mean(c_with),
            'with_swap_star_min': min(c_with),
            'without_swap_star_mean': statistics.mean(c_no),
            'mean_gain_percent': statistics.mean(100.0 * (1.0 - w / n) for w, n in zip(c_with, c_no)),
            'mean_swap_star_moves': statistics.mean(ss_moves),
            'mean_wall_with': statistics.mean(w_with),
            'mean_wall_without': statistics.mean(w_no),
            'zero_hot_allocations': True,
        }
        cvrp_corpus.append(entry)
    summary['cvrp_50'] = cvrp_corpus[0]
    summary['cvrp_corpus'] = cvrp_corpus

    # 2b. Official public CVRPLIB Set X instances (Uchoa et al. 2017: EUC_2D integer, unconstrained fleet size)
    cvrplib_dir = ROOT / 'cvrplib'
    cvrplib_manifest = json.loads((cvrplib_dir / 'manifest.json').read_text())
    cvrplib_results = []
    for item in cvrplib_manifest:
        vrp_bytes = (cvrplib_dir / f'{item["name"]}.vrp').read_bytes()
        if hashlib.sha256(vrp_bytes).hexdigest() != item['vrp_sha256']:
            raise ValueError(f'CVRPLIB SHA-256 mismatch for {item["name"]}')
        vtxt = vrp_bytes.decode()
        coords = {}; dem = {}; sec = None
        for raw in vtxt.splitlines():
            s = raw.strip()
            if s == 'NODE_COORD_SECTION': sec = 'c'; continue
            if s == 'DEMAND_SECTION': sec = 'd'; continue
            if s == 'DEPOT_SECTION': sec = 'p'; continue
            if s == 'EOF': break
            if sec == 'c' and s:
                toks = s.split(); coords[int(toks[0])] = (float(toks[1]), float(toks[2]))
            elif sec == 'd' and s:
                toks = s.split(); dem[int(toks[0])] = int(toks[1])
        n_cust = item['customers']
        cap = item['capacity']
        dx, dy = coords[1]
        cpts = [(dx, dy, 0)] + [(coords[i][0], coords[i][1], dem[i]) for i in range(2, n_cust + 2)]
        cvrp_inp = f'{n_cust} {cap}\n{dx:.17g} {dy:.17g}\n' + ''.join(
            f'{x:.17g} {y:.17g} {q}\n' for x, y, q in cpts[1:]
        )
        c_with, c_no, ss_moves, r_with = [], [], [], []
        csec = 1.0
        for seed in range(901, 906):
            res_c = {}
            for mode in (['with', 'without'] if (seed & 1) else ['without', 'with']):
                cmd = [str(b / 'cvrp'), '--seed', str(seed), '--seconds', str(csec), '--integer', '--json']
                if mode == 'without': cmd.append('--no-swap-star')
                r = subprocess.run(cmd, input=cvrp_inp, capture_output=True, text=True, check=True)
                st = json.loads(r.stderr)
                if st['loop_allocations'] != 0:
                    raise ValueError(f'Non-zero loop allocations on {item["name"]}')
                ver_cost = verify_cvrp(r.stdout, cpts, cap, st['cost'])
                if ver_cost < item['optimum']:
                    raise ValueError(f'Verified cost {ver_cost} < known optimum {item["optimum"]} on {item["name"]}')
                res_c[mode] = st
            c_with.append(res_c['with']['cost'])
            c_no.append(res_c['without']['cost'])
            ss_moves.append(res_c['with']['swap_star_moves'])
            r_with.append(res_c['with']['routes'])
        opt = item['optimum']
        cvrplib_results.append({
            'name': item['name'], 'n': n_cust, 'capacity': cap,
            'optimum': opt, 'ref_routes': item['ref_routes'],
            'vrp_sha256': item['vrp_sha256'],
            'seconds': csec, 'seeds': 5,
            'with_swap_star_mean': statistics.mean(c_with),
            'with_swap_star_min': min(c_with),
            'without_swap_star_mean': statistics.mean(c_no),
            'mean_gap_percent': statistics.mean(100.0 * (c / opt - 1.0) for c in c_with),
            'min_gap_percent': 100.0 * (min(c_with) / opt - 1.0),
            'without_swap_star_gap_percent': statistics.mean(100.0 * (c / opt - 1.0) for c in c_no),
            'swap_star_gain_percent': statistics.mean(100.0 * (1.0 - w / n) for w, n in zip(c_with, c_no)),
            'mean_routes': statistics.mean(r_with),
            'mean_swap_star_moves': statistics.mean(ss_moves),
            'zero_hot_allocations': True,
        })
    summary['cvrplib'] = cvrplib_results

    # 3. Weighted MAX-3SAT (60 vars, 260 clauses): Gray-Box PX vs Uniform (--no-px) at matched wall time
    wcnf = (DATA / 'maxsat-60.wcnf').read_text()
    clauses, n_v = [], 0
    for line in wcnf.splitlines():
        s = line.strip()
        if not s or s.startswith('c'): continue
        if s.startswith('p'): n_v = int(s.split()[2]); continue
        toks = s.split()
        clauses.append((float(toks[0]), [int(x) for x in toks[1:] if int(x) != 0]))
    m_px, m_uni, px_hits, m_wall = [], [], [], []
    for seed in range(601, 606):
        res_m = {}
        for mode in (['px', 'uni'] if (seed & 1) else ['uni', 'px']):
            cmd = [str(b / 'maxsat'), '--seed', str(seed), '--work', '120000', '--json']
            if mode == 'uni': cmd.append('--no-px')
            t0 = time.perf_counter()
            r = subprocess.run(cmd, input=wcnf, capture_output=True, text=True, check=True)
            wall = time.perf_counter() - t0
            st = json.loads(r.stderr); assert st['loop_allocations'] == 0
            verify_maxsat(r.stdout, n_v, clauses, st['satisfied_weight'])
            st['wall'] = wall
            res_m[mode] = st
        m_px.append(res_m['px']['satisfied_weight']); m_uni.append(res_m['uni']['satisfied_weight'])
        px_hits.append(res_m['px']['px_success']); m_wall.append(res_m['px']['wall'])
    summary['maxsat_60'] = {
        'work': 120000, 'seeds': 5,
        'px_mean_satisfied': statistics.mean(m_px),
        'px_max_satisfied': max(m_px),
        'uniform_mean_satisfied': statistics.mean(m_uni),
        'mean_px_success': statistics.mean(px_hits),
        'mean_wall': statistics.mean(m_wall),
        'zero_hot_allocations': True,
    }

    # 4. QAP-20 (QAPLIB format): Taillard O(1) Tabu + Path Relinking across 5 seeds (fixed 800k work)
    qraw = (DATA / 'qap-20.txt').read_text()
    toks = qraw.split(); nq = int(toks[0]); vals = list(map(float, toks[1:]))
    F = [vals[i * nq:(i + 1) * nq] for i in range(nq)]
    D = [vals[nq * nq + i * nq:nq * nq + (i + 1) * nq] for i in range(nq)]
    q_costs, q_times = [], []
    for seed in range(801, 806):
        rq = subprocess.run([str(b / 'qap'), '--seed', str(seed), '--work', '800000', '--json'],
                            input=qraw, capture_output=True, text=True, check=True)
        sq = json.loads(rq.stderr); assert sq['loop_allocations'] == 0
        verify_qap(rq.stdout, nq, F, D, sq['cost'])
        q_costs.append(sq['cost']); q_times.append(sq['elapsed'])
    summary['qap_20'] = {
        'work': 800000, 'seeds': 5,
        'min_cost': min(q_costs), 'mean_cost': statistics.mean(q_costs),
        'stdev_cost': statistics.stdev(q_costs), 'mean_seconds': statistics.mean(q_times),
        'zero_hot_allocations': True,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
