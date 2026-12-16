#!/usr/bin/env python3
"""CLI, standalone export, assignment/CVRP/MAX-SAT/QAP objectives and fixed-work reproducibility."""
import argparse, hashlib, itertools, json, math, os, subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]

def read_matrix(path):
    lines = [line.split() for line in path.read_text().splitlines() if line.strip()]
    n, m = map(int, lines[0])
    matrix = [list(map(int, row)) for row in lines[1:]]
    assert len(matrix) == n and all(len(row) == m for row in matrix)
    return matrix

def max_assignment_optimum(matrix):
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment(np.array(matrix), maximize=True)
        return int(sum(matrix[i][j] for i, j in zip(rows, cols)))
    except ImportError:
        n = len(matrix); m = len(matrix[0]); assert n == m
        top = max(max(row) for row in matrix)
        cost = [[top - val for val in row] for row in matrix]
        u = [0] * (n + 1); v = [0] * (m + 1); p = [0] * (m + 1); way = [0] * (m + 1)
        for i in range(1, n + 1):
            p[0] = i; j0 = 0; minv = [math.inf] * (m + 1); used = [False] * (m + 1)
            while True:
                used[j0] = True; i0 = p[j0]; delta = math.inf; j1 = 0
                for j in range(1, m + 1):
                    if not used[j]:
                        cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                        if cur < minv[j]: minv[j] = cur; way[j] = j0
                        if minv[j] < delta: delta = minv[j]; j1 = j
                for j in range(m + 1):
                    if used[j]: u[p[j]] += delta; v[j] -= delta
                    else: minv[j] -= delta
                j0 = j1
                if p[j0] == 0: break
            while True:
                j1 = way[j0]; p[j0] = p[j1]; j0 = j1
                if j0 == 0: break
        return int(sum(matrix[p[j] - 1][j - 1] for j in range(1, m + 1)))

p = argparse.ArgumentParser()
p.add_argument('--build', type=Path, required=True)
p.add_argument('--standalone', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()

build = args.build.resolve()
standalone = args.standalone.resolve()
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')

result = {
    'binary_sha256': hashlib.sha256((build / 'tsp').read_bytes()).hexdigest(),
    'standalone_sha256': hashlib.sha256(standalone.read_bytes()).hexdigest(),
}
check = subprocess.run(['ctest', '--test-dir', str(build), '--output-on-failure'],
                       capture_output=True, text=True, env=env, check=True)
result['cpp_tests'] = check.stdout.replace(str(build), 'build')

raw = (root / 'benchmarks/data/final-uniform-300.txt').read_text()
runs = []
for _ in range(10):
    r = subprocess.run([str(build / 'tsp'), '--seed', '611', '--work', '10000000', '--json'],
                       input=raw, capture_output=True, text=True, env=env, check=True)
    data = json.loads(r.stderr)
    assert data['work'] == 10000000 and data['loop_allocations'] == 0 and data['sparse'] is False
    data.pop('elapsed')
    runs.append((r.stdout, data))
assert all(r == runs[0] for r in runs)
result['fixed_work'] = {
    'repeats': 10, 'seed': 611, 'work': 10000000,
    'same_tour_and_non_timing_stats': True,
    'tour_sha256': hashlib.sha256(runs[0][0].encode()).hexdigest(),
    'stats': runs[0][1],
}

a = subprocess.run([str(build / 'tsp'), '--seed', '1', '--seconds', '4.8'],
                   input='1\n0 0\n', capture_output=True, text=True, check=True)
b = subprocess.run([str(standalone)], input='1\n0 0\n', capture_output=True, text=True, check=True)
assert a.stdout == b.stdout == '0 0\n' and not b.stderr
# Verify CodinGame standalone rejects > 300 cities while CLI accepts up to 15000 (sparse > 2000) and rejects 15001
cg_rej = subprocess.run([str(standalone)], input='301\n' + '0 0\n' * 301, capture_output=True, text=True)
assert cg_rej.returncode != 0
result['standalone'] = {'compiles': True, 'valid_single_city': True, 'no_diagnostics': True, 'rejects_over_300': True}

for text in ['0\n', '15001\n', '2\n0 0\n', '2\nnan 0\n0 1\n']:
    r = subprocess.run([str(build / 'tsp'), '--work', '0'], input=text, capture_output=True, text=True)
    assert r.returncode != 0
r301 = subprocess.run([str(build / 'tsp'), '--work', '0'],
                      input='301\n' + ''.join(f'{i} 0\n' for i in range(301)),
                      capture_output=True, text=True, check=True)
assert len(r301.stdout.split()) == 302
r2005 = subprocess.run([str(build / 'tsp'), '--work', '100', '--json'],
                       input='2005\n' + ''.join(f'{(i * 37) % 1000} {(i * 91) % 1000}\n' for i in range(2005)),
                       capture_output=True, text=True, check=True)
assert len(r2005.stdout.split()) == 2006 and json.loads(r2005.stderr)['sparse'] is True and json.loads(r2005.stderr)['loop_allocations'] == 0
result['invalid_inputs_rejected'] = 4
result['n301_accepted'] = True
result['sparse_2005_accepted'] = True

def historical_score(matrix, genes):
    columns = {}
    for i, j in enumerate(genes):
        columns[j] = max(columns.get(j, -math.inf), matrix[i][j])
    return max(sum(columns.values()), 0)

assignment = []
for name in ['pb1', 'pb2']:
    matrix = read_matrix(root / 'benchmarks/data' / f'assignment-{name}.txt')
    n = len(matrix); m = len(matrix[0])
    raw_m = f'{n} {m}\n' + ''.join(' '.join(map(str, row)) + '\n' for row in matrix)
    r = subprocess.run([str(build / 'assignment'), '200000', '291'],
                       input=raw_m, capture_output=True, text=True, check=True)
    score = float(r.stdout.splitlines()[0])
    genes = list(map(int, r.stdout.splitlines()[1].split()))
    assert len(genes) == n and all(0 <= v < m for v in genes)
    assert score == historical_score(matrix, genes)
    optimum = max_assignment_optimum(matrix)
    if name == 'pb1':
        assert optimum == max(historical_score(matrix, g) for g in itertools.product(range(m), repeat=n))
    assert score == optimum
    assignment.append({'dataset': name, 'score': score, 'optimum': int(optimum),
                       'genes': genes, 'same_as_historical_decode': True})
result['assignment'] = assignment

# Validate V4 additional CLI solvers (CVRP, Weighted MAX-SAT, QAP) with independent verification & 0 loop allocations
assert (build / 'cvrp').exists() and (root / 'benchmarks/data/cvrp-50.txt').exists()
if True:
    # Negative CLI check: demand > capacity must fail
    bad_cvrp = subprocess.run([str(build / 'cvrp'), '--work', '100'], input='1 5\n0 0\n1 1 6\n', capture_output=True, text=True)
    assert bad_cvrp.returncode != 0
    cvrp_raw = (root / 'benchmarks/data/cvrp-50.txt').read_text()
    lines = [l.split() for l in cvrp_raw.splitlines() if l.strip()]
    n_c, cap = map(int, lines[0])
    dx, dy = map(float, lines[1])
    pts = [(dx, dy, 0)] + [(float(x), float(y), int(q)) for x, y, q in lines[2:]]
    r1 = subprocess.run([str(build / 'cvrp'), '--seed', '77', '--work', '2000000', '--integer', '--json'],
                        input=cvrp_raw, capture_output=True, text=True, check=True)
    r2 = subprocess.run([str(build / 'cvrp'), '--seed', '77', '--work', '2000000', '--integer', '--json'],
                        input=cvrp_raw, capture_output=True, text=True, check=True)
    assert r1.stdout == r2.stdout
    cstats = json.loads(r1.stderr)
    assert cstats['loop_allocations'] == 0 and cstats['children'] > 0
    out_lines = [l.split() for l in r1.stdout.splitlines() if l.strip()]
    rep_cost = float(out_lines[0][0]); num_r = int(out_lines[0][1])
    assert len(out_lines) - 1 == num_r
    seen = set(); total_d = 0
    for rline in out_lines[1:]:
        nodes = list(map(int, rline))
        assert nodes[0] == 0 and nodes[-1] == 0
        load = sum(pts[u][2] for u in nodes[1:-1])
        assert load <= cap
        for u in nodes[1:-1]:
            assert 1 <= u <= n_c and u not in seen
            seen.add(u)
        for u, v in zip(nodes, nodes[1:]):
            total_d += math.floor(math.dist((pts[u][0], pts[u][1]), (pts[v][0], pts[v][1])) + 0.5)
    assert len(seen) == n_c and abs(total_d - rep_cost) < 1e-6
    result['cvrp_check'] = {'customers': n_c, 'cost': total_d, 'routes': num_r, 'deterministic': True, 'loop_allocations': 0}

assert (build / 'maxsat').exists() and (root / 'benchmarks/data/maxsat-60.wcnf').exists()
if True:
    # Negative & MS-01 WCNF CLI checks: strict parser rejections, classic top, 2022+ hard/1e16, hard contradiction.
    for bad_wcnf in [
        'p cnf 2 1\n1 2 0\n',
        'p wcnf 2 1 10\n5 1 2\n',
        'p wcnf 2 1 10 extra\n5 1 2 0\n',
        'p wcnf 2 1 10\n5 1 2 0 extra\n',
        'p wcnf 1 1 10\n5 2 0\n',
        'p wcnf 2 1 10\nh 1 2 0\n',
        'p wcnf 2 1 10\n-5 1 2 0\n',
    ]:
        assert subprocess.run([str(build / 'maxsat'), '--work', '100'], input=bad_wcnf, capture_output=True, text=True).returncode != 0
    # MS-01 exact regression: h -1 0 + 10^16 (1) with --work 0 must satisfy hard clause (FEASIBLE, x1=-1)
    ms_reg = subprocess.run([str(build / 'maxsat'), '--work', '0', '--json'],
                            input='h -1 0\n10000000000000000 1 0\n', capture_output=True, text=True, check=True)
    ms_l0 = ms_reg.stdout.splitlines()[0].split()
    assert ms_l0 == ['0', '10000000000000000', '0', 'FEASIBLE'] and ms_reg.stdout.splitlines()[1].strip() == '-1'
    # Classic WCNF top respected strictly (weight >= top is hard)
    ms_top = subprocess.run([str(build / 'maxsat'), '--work', '1000'],
                            input='p wcnf 1 3 100\n100 -1 0\n60 1 0\n60 1 0\n', capture_output=True, text=True, check=True)
    assert ms_top.stdout.splitlines()[0].split() == ['0', '120', '0', 'FEASIBLE']
    # 2022+ headerless hard + soft: h (1 v 2), 5 (-1), 3 (-2) -> optimal feasible is x1=-1, x2=+2 -> soft_sat=5, soft_unsat=3, hard=0
    m22 = subprocess.run([str(build / 'maxsat'), '--work', '5000'],
                         input='c 2022+ format\nh 1 2 0\n5 -1 0\n3 -2 0\n', capture_output=True, text=True, check=True)
    assert m22.stdout.splitlines()[0].split() == ['5', '3', '0', 'FEASIBLE']
    # Hard contradiction reports INFEASIBLE_INCUMBENT (never UNSAT without proof) while still optimizing soft clauses
    m_inc = subprocess.run([str(build / 'maxsat'), '--work', '2000'],
                           input='h 1 0\nh -1 0\n10 2 0\n', capture_output=True, text=True, check=True)
    assert m_inc.stdout.splitlines()[0].split() == ['10', '0', '1', 'INFEASIBLE_INCUMBENT']
    wcnf = (root / 'benchmarks/data/maxsat-60.wcnf').read_text()
    clauses = []
    n_v = 0
    for line in wcnf.splitlines():
        s = line.strip()
        if not s or s.startswith('c'): continue
        if s.startswith('p'):
            parts = s.split(); n_v = int(parts[2]); continue
        toks = s.split()
        w = float(toks[0]); lits = [int(x) for x in toks[1:] if int(x) != 0]
        clauses.append((w, lits))
    m1 = subprocess.run([str(build / 'maxsat'), '--seed', '77', '--work', '150000', '--json'],
                        input=wcnf, capture_output=True, text=True, check=True)
    m2 = subprocess.run([str(build / 'maxsat'), '--seed', '77', '--work', '150000', '--json'],
                        input=wcnf, capture_output=True, text=True, check=True)
    assert m1.stdout == m2.stdout
    mstats = json.loads(m1.stderr)
    assert mstats['loop_allocations'] == 0
    lines_m = m1.stdout.splitlines()
    sat_rep = float(lines_m[0].split()[0])
    assign = {abs(int(x)): (int(x) > 0) for x in lines_m[1].split()}
    assert len(assign) == n_v
    ver_sat = sum(w for w, lits in clauses if any((assign[abs(l)] if l > 0 else not assign[abs(l)]) for l in lits))
    assert abs(ver_sat - sat_rep) < 1e-6
    result['maxsat_check'] = {'vars': n_v, 'clauses': len(clauses), 'satisfied_weight': ver_sat, 'deterministic': True, 'loop_allocations': 0}

assert (build / 'qap').exists() and (root / 'benchmarks/data/qap-20.txt').exists()
if True:
    assert subprocess.run([str(build / 'qap'), '--work', '-1'], input='2\n0 1 1 0\n0 1 1 0\n', capture_output=True, text=True).returncode != 0
    qraw = (root / 'benchmarks/data/qap-20.txt').read_text()
    toks = qraw.split()
    nq = int(toks[0])
    vals = list(map(float, toks[1:]))
    F = [vals[i * nq:(i + 1) * nq] for i in range(nq)]
    D = [vals[nq * nq + i * nq:nq * nq + (i + 1) * nq] for i in range(nq)]
    q1 = subprocess.run([str(build / 'qap'), '--seed', '77', '--work', '300000', '--json'],
                        input=qraw, capture_output=True, text=True, check=True)
    q2 = subprocess.run([str(build / 'qap'), '--seed', '77', '--work', '300000', '--json'],
                        input=qraw, capture_output=True, text=True, check=True)
    assert q1.stdout == q2.stdout
    qstats = json.loads(q1.stderr)
    assert qstats['loop_allocations'] == 0
    qlines = q1.stdout.splitlines()
    qcost = float(qlines[0])
    qperm = list(map(int, qlines[1].split()))
    assert sorted(qperm) == list(range(nq))
    ver_q = sum(F[i][j] * D[qperm[i]][qperm[j]] for i in range(nq) for j in range(nq))
    assert abs(ver_q - qcost) < 1e-6
    result['qap_check'] = {'n': nq, 'cost': ver_q, 'deterministic': True, 'loop_allocations': 0}

# Validate V5 + V6 CLI solvers (PFSP, VRPTW, GCP, Ranking, Surrogate) with independent Python verifiers & 0 loop allocations
assert (build / 'pfsp').exists()
if True:
    assert subprocess.run([str(build / 'pfsp'), '--work', '10abc'], input='2 2\n1 2\n3 4\n', capture_output=True, text=True).returncode != 0
    pfsp_in = "10 4\n" + "\n".join(f"{(i*17+3)%40+5} {(i*31+7)%40+5} {(i*13+11)%40+5} {(i*23+19)%40+5}" for i in range(10)) + "\n"
    p_rows = [[int(x) for x in l.split()] for l in pfsp_in.splitlines()[1:]]
    p1 = subprocess.run([str(build / 'pfsp'), '--seed', '77', '--work', '20000', '--json'],
                        input=pfsp_in, capture_output=True, text=True, check=True)
    p2 = subprocess.run([str(build / 'pfsp'), '--seed', '77', '--work', '20000', '--json'],
                        input=pfsp_in, capture_output=True, text=True, check=True)
    assert p1.stdout == p2.stdout
    pstats = json.loads(p1.stderr)
    assert pstats['loop_allocations'] == 0
    rep_cmax = int(p1.stdout.splitlines()[0])
    pperm = list(map(int, p1.stdout.splitlines()[1].split()))
    assert sorted(pperm) == list(range(10))
    comp = [0] * 4
    for j_id in pperm:
        comp[0] += p_rows[j_id][0]
        for mc in range(1, 4):
            comp[mc] = max(comp[mc], comp[mc - 1]) + p_rows[j_id][mc]
    assert comp[-1] == rep_cmax
    result['pfsp_check'] = {'jobs': 10, 'machines': 4, 'makespan': rep_cmax, 'deterministic': True, 'loop_allocations': 0}

assert (build / 'vrptw').exists()
if True:
    assert subprocess.run([str(build / 'vrptw'), '--work', '-1'], input='1 10\n0 0 0 100 0\n1 1 5 0 50 0\n', capture_output=True, text=True).returncode != 0
    vrptw_in = (
        "8 20\n"
        "50 50 0 300 0\n"
        "20 80 6 15 90 10\n"
        "24 82 5 45 120 10\n"
        "80 20 7 20 100 10\n"
        "82 24 4 65 140 10\n"
        "15 20 6 30 110 10\n"
        "18 25 5 80 160 10\n"
        "80 80 8 25 105 10\n"
        "76 78 6 70 155 10\n"
    )
    vrows = [[float(x) for x in l.split()] for l in vrptw_in.splitlines()[1:]]
    v1 = subprocess.run([str(build / 'vrptw'), '--seed', '77', '--work', '50000', '--integer', '--json'],
                        input=vrptw_in, capture_output=True, text=True, check=True)
    v2 = subprocess.run([str(build / 'vrptw'), '--seed', '77', '--work', '50000', '--integer', '--json'],
                        input=vrptw_in, capture_output=True, text=True, check=True)
    assert v1.stdout == v2.stdout
    vstats = json.loads(v1.stderr)
    assert vstats['loop_allocations'] == 0 and vstats['time_warp'] == 0.0 and vstats['feasible'] is True and vstats['capacity_excess'] == 0
    vout = [l.split() for l in v1.stdout.splitlines() if l.strip()]
    vdist_rep = float(vout[0][0]); vnr = int(vout[0][1]); vtw_rep = float(vout[0][2])
    assert vtw_rep == 0.0 and len(vout) - 1 == vnr
    vseen = set(); vdist_ver = 0.0
    for rl in vout[1:]:
        nds = list(map(int, rl))
        assert nds[0] == 0 and nds[-1] == 0
        t = vrows[0][2] + vrows[0][4]; qload = 0
        for u, w in zip(nds, nds[1:]):
            d = math.floor(math.dist((vrows[u][0], vrows[u][1]), (vrows[w][0], vrows[w][1])) + 0.5)
            vdist_ver += d
            arr = t + d
            if w != 0:
                assert 1 <= w <= 8 and w not in vseen
                vseen.add(w)
                qload += int(vrows[w][2])
                arr = max(arr, vrows[w][3])
                assert arr <= vrows[w][4] + 1e-9
                t = arr + vrows[w][5]
            else:
                assert arr <= vrows[0][3] + 1e-9
        assert qload <= 20
    assert len(vseen) == 8 and abs(vdist_ver - vdist_rep) < 1e-6
    # R2-VRPTW-01 CLI check: [1e16, 1e16] with 0.25 travel must report infeasible with exact time_warp == 0.5
    v_shift = subprocess.run([str(build / 'vrptw'), '--seed', '1', '--work', '50', '--json'],
                             input="1 1\n0 0 1e16 1e16 0\n0.25 0 1 1e16 1e16 0\n",
                             capture_output=True, text=True, check=True)
    vs_st = json.loads(v_shift.stderr)
    assert vs_st['feasible'] is False and abs(vs_st['time_warp'] - 0.5) < 1e-9 and vs_st['capacity_excess'] == 0
    result['vrptw_check'] = {'customers': 8, 'distance': vdist_ver, 'routes': vnr, 'time_warp': 0.0, 'deterministic': True, 'loop_allocations': 0}

assert (build / 'gcp').exists()
if True:
    assert subprocess.run([str(build / 'gcp'), '--colors', '1'], input='p edge 3 1\ne 1 2\n', capture_output=True, text=True).returncode != 0
    # A06 / Codex #3 negative CLI checks: self-loop, truncated edges, duplicate header, INT_MIN overflow
    for bad_gcp in [
        'p edge 1 1\ne 1 1\n',
        'p edge 3 2\ne 1 2\n',
        'p edge 3 1\np edge 3 1\ne 1 2\n',
        'p edge 3 1\ne -2147483648 1\n',
    ]:
        assert subprocess.run([str(build / 'gcp'), '--colors', '2', '--work', '0'], input=bad_gcp, capture_output=True, text=True).returncode != 0
    edges_g = [(u, v) for u in range(1, 16) for v in range(u + 1, 16) if (u % 3) != (v % 3)]
    gcp_in = f"p edge 15 {len(edges_g)} 3\n" + "\n".join(f"e {u} {v}" for u, v in edges_g) + "\n"
    g1 = subprocess.run([str(build / 'gcp'), '--seed', '77', '--work', '10000', '--json'],
                        input=gcp_in, capture_output=True, text=True, check=True)
    g2 = subprocess.run([str(build / 'gcp'), '--seed', '77', '--work', '10000', '--json'],
                        input=gcp_in, capture_output=True, text=True, check=True)
    assert g1.stdout == g2.stdout
    gstats = json.loads(g1.stderr)
    assert gstats['loop_allocations'] == 0 and gstats['conflicts'] == 0
    gcols = list(map(int, g1.stdout.splitlines()[1].split()))
    assert len(gcols) == 15 and all(0 <= c < 3 for c in gcols)
    assert all(gcols[u - 1] != gcols[v - 1] for u, v in edges_g)
    result['gcp_check'] = {'vertices': 15, 'colors': 3, 'conflicts': 0, 'deterministic': True, 'loop_allocations': 0}

assert (build / 'ranking').exists()
if True:
    rk_lines = ["4 4 3"]
    for qi in range(4):
        rk_lines.append("6")
        for d in range(6):
            rel = 3 if d == 0 else (2 if d == 1 else (1 if d == 2 else 0))
            f0 = 3.0 - 0.5 * d + 0.05 * qi
            f1 = 2.0 - 0.3 * d
            f2 = 0.2 * d
            f3 = ((qi + d) % 3) * 0.4
            rk_lines.append(f"{rel} {f0:.3f} {f1:.3f} {f2:.3f} {f3:.3f}")
    rk_in = "\n".join(rk_lines) + "\n"
    for solver in ['lshade', 'sepcma', 'brkga', 'bo', 'sa-lshade', 'sa-sepcma']:
        w_b = '200' if solver in ('bo', 'sa-lshade', 'sa-sepcma') else '600'
        k1 = subprocess.run([str(build / 'ranking'), '--solver', solver, '--seed', '77', '--work', w_b, '--json'],
                            input=rk_in, capture_output=True, text=True, check=True)
        k2 = subprocess.run([str(build / 'ranking'), '--solver', solver, '--seed', '77', '--work', w_b, '--json'],
                            input=rk_in, capture_output=True, text=True, check=True)
        assert k1.stdout == k2.stdout
        kstats = json.loads(k1.stderr)
        assert kstats['loop_allocations'] == 0 and kstats['evaluations'] == int(w_b) and kstats['ndcg'] >= 0.99
    result['ranking_check'] = {'solvers': ['lshade', 'sepcma', 'brkga', 'bo', 'sa-lshade', 'sa-sepcma'], 'deterministic': True, 'loop_allocations': 0}

assert (build / 'surrogate').exists()
if True:
    assert subprocess.run([str(build / 'surrogate'), '--benchmark', 'unknown'], capture_output=True, text=True).returncode != 0
    for solver in ['bo', 'sa-lshade', 'sa-sepcma']:
        s1 = subprocess.run([str(build / 'surrogate'), '--benchmark', 'oscillator8', '--solver', solver, '--seed', '42', '--work', '140', '--json'],
                            capture_output=True, text=True, check=True)
        s2 = subprocess.run([str(build / 'surrogate'), '--benchmark', 'oscillator8', '--solver', solver, '--seed', '42', '--work', '140', '--json'],
                            capture_output=True, text=True, check=True)
        assert s1.stdout == s2.stdout
        sstats = json.loads(s1.stderr)
        assert sstats['loop_allocations'] == 0 and sstats['evaluations'] == 140 and sstats['surrogate_queries'] > 0
    result['surrogate_check'] = {'solvers': ['bo', 'sa-lshade', 'sa-sepcma'], 'deterministic': True, 'loop_allocations': 0}

assert (build / 'constrained').exists()
if True:
    assert subprocess.run([str(build / 'constrained'), '--benchmark', 'unknown'], capture_output=True, text=True).returncode != 0
    assert subprocess.run([str(build / 'constrained'), '--solver', 'unknown'], capture_output=True, text=True).returncode != 0
    for solver, budget_w in [('cbo', '120'), ('clshade', '400')]:
        c1 = subprocess.run([str(build / 'constrained'), '--benchmark', 'g08', '--solver', solver, '--seed', '42', '--work', budget_w, '--json'],
                            capture_output=True, text=True, check=True)
        c2 = subprocess.run([str(build / 'constrained'), '--benchmark', 'g08', '--solver', solver, '--seed', '42', '--work', budget_w, '--json'],
                            capture_output=True, text=True, check=True)
        assert c1.stdout == c2.stdout
        cst = json.loads(c1.stderr)
        assert cst['loop_allocations'] == 0 and cst['evaluations'] == int(budget_w) and cst['feasible'] is True
        # Independently verify g08 objective and constraints from printed solution vector
        clines = c1.stdout.splitlines()
        rep_sc, rep_feas, rep_viol = float(clines[0].split()[0]), int(clines[0].split()[1]), float(clines[0].split()[2])
        cx = list(map(float, clines[1].split()))
        assert len(cx) == 2 and all(0.001 <= v <= 10.0 for v in cx)
        g0 = cx[0] * cx[0] - cx[1] + 1.0
        g1 = 1.0 - cx[0] + (cx[1] - 4.0) ** 2
        ver_f = -(math.sin(2.0 * math.pi * cx[0]) ** 3 * math.sin(2.0 * math.pi * cx[1])) / (cx[0] ** 3 * (cx[0] + cx[1]))
        assert rep_feas == 1 and rep_viol == 0.0 and g0 <= 1e-12 and g1 <= 1e-12 and abs(ver_f - rep_sc) < 1e-9
    result['constrained_check'] = {'solvers': ['cbo', 'clshade'], 'benchmark': 'g08', 'deterministic': True, 'loop_allocations': 0}

args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
