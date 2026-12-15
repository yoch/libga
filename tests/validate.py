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
    assert data['work'] == 10000000 and data['loop_allocations'] == 0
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
result['standalone'] = {'compiles': True, 'valid_single_city': True, 'no_diagnostics': True}

for text in ['0\n', '3001\n', '2\n0 0\n', '2\nnan 0\n0 1\n']:
    r = subprocess.run([str(build / 'tsp'), '--work', '0'], input=text, capture_output=True, text=True)
    assert r.returncode != 0
# Positive check that n = 301 is accepted in V4 (limit raised from 300 to 3000)
r301 = subprocess.run([str(build / 'tsp'), '--work', '0'],
                      input='301\n' + ''.join(f'{i} 0\n' for i in range(301)),
                      capture_output=True, text=True, check=True)
assert len(r301.stdout.split()) == 302
result['invalid_inputs_rejected'] = 4
result['n301_accepted'] = True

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

args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
