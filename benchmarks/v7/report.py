#!/usr/bin/env python3
"""V7 qualification verifier & English Markdown report generator (Round 1 hardened)."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO = Path(__file__).resolve().parents[2]
V7_DIR = REPO / 'benchmarks/v7'

V7_MANIFEST = {
    'compile_flags': '-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror -pthread',
    'constrained_benchmarks': ['spring', 'vessel', 'beam', 'g08'],
    'constrained_solvers': ['cbo', 'cbo-nobilog', 'clshade', 'lshade-pen-1e2', 'lshade-pen-1e4', 'lshade-pen-1e6', 'random-feas'],
    'constrained_work': 120,
    'constrained_seeds': [701, 702, 703, 704, 705],
    'batch_speedup_configs': [(1, 1), (2, 1), (2, 2), (4, 1), (4, 2), (4, 4), (8, 1), (8, 2), (8, 4), (8, 8)],
    'batch_speedup_evals': 64,
    'batch_speedup_cost_ms': 6.0,
    'batch_speedup_seeds': [701, 702, 703],
    'batch_eff_benchmarks': ['hartmann6', 'oscillator8', 'ackley10', 'rosenbrock10'],
    'batch_eff_variants': [
        ('q=1', 1, True),
        ('q=2', 2, True),
        ('q=4', 4, True),
        ('q=4-nodiv', 4, False),
        ('q=8', 8, True),
    ],
    'batch_eff_evals': 120,
    'batch_eff_seeds': [701, 702, 703, 704, 705],
    'samo_benchmarks': ['zdt1', 'zdt2', 'zdt3', 'dtlz2'],
    'samo_schedule': [
        (150, ['sa-moead', 'sa-moead-rand', 'sa-moead-p1', 'moead', 'random']),
        (250, ['sa-moead', 'moead', 'random']),
    ],
    'samo_subproblems': 24,
    'samo_seeds': [701, 702, 703, 704, 705],
    'samo_ref_points': {
        'zdt1': [1.1, 6.0],
        'zdt2': [1.1, 6.0],
        'zdt3': [1.1, 6.0],
        'dtlz2': [2.5, 2.5],
    },
    'samo_timed_benchmarks': ['zdt1', 'dtlz2'],
    'samo_timed_costs_us': [100, 1000, 5000],
    'samo_timed_solvers': ['sa-moead', 'moead'],
    'samo_timed_seeds': [701, 702, 703],
    'samo_3obj_solvers': ['sa-moead', 'sa-moead-rand', 'moead', 'random'],
    'samo_3obj_evals': 150,
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def is_hex64(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 64 and all(c in '0123456789abcdef' for c in s)


def nonneg_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def finite_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def near(a: float, b: float, rtol: float = 1e-6, atol: float = 1e-9) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= max(atol, rtol * max(abs(a), abs(b)))


def iqr(vals: List[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n < 2:
        return 0.0
    mid = n // 2
    lo = s[:mid]
    hi = s[mid + (n % 2):]
    return float(statistics.median(hi) - statistics.median(lo))


def compute_v7_provenance_maps(repo: Path) -> Dict[str, Any]:
    hdrs = {}
    for p in sorted((repo / 'include').rglob('*.hpp')):
        hdrs[p.relative_to(repo).as_posix()] = sha256_file(p)
    scripts = {}
    for rel in ('apps/constrained.cpp', 'benchmarks/v7/qual.cpp', 'benchmarks/v7/eval.py', 'benchmarks/v7/report.py'):
        p = repo / rel
        if not p.exists():
            raise ValueError(f'missing V7 tracked file: {rel}')
        scripts[rel] = sha256_file(p)
    h_dig = hashlib.sha256('\n'.join(f'{k}:{v}' for k, v in sorted(hdrs.items())).encode()).hexdigest()
    s_dig = hashlib.sha256('\n'.join(f'{k}:{v}' for k, v in sorted(scripts.items())).encode()).hexdigest()
    src_dig = hashlib.sha256(f'headers:{h_dig}\nv7_scripts:{s_dig}\n'.encode()).hexdigest()
    return {
        'headers_sha256': hdrs,
        'headers_digest': h_dig,
        'v7_scripts_sha256': scripts,
        'v7_scripts_digest': s_dig,
        'sources_digest': src_dig,
    }


# ============================================================================
# Independent Pure-Python Mathematical Oracles for All V7 Benchmarks
# ============================================================================
def eval_constrained_problem(bm: str, x: List[float]) -> Tuple[float, List[float]]:
    if bm == 'spring':
        lo = [0.05, 0.25, 2.0]
        hi = [2.0, 1.3, 15.0]
        if len(x) != 3 or any(not (lo[i] - 1e-12 <= x[i] <= hi[i] + 1e-12) for i in range(3)):
            raise ValueError('spring witness out of bounds')
        d, D, N = x
        g0 = 1.0 - (D ** 3 * N) / (71785.0 * d ** 4)
        g1 = (1e6 + (d - D)) if (D <= d + 1e-9) else ((4.0 * D * D - d * D) / (12566.0 * (D * d ** 3 - d ** 4)) + 1.0 / (5108.0 * d * d) - 1.0)
        g2 = 1.0 - (140.45 * d) / (D * D * N)
        g3 = (d + D) / 1.5 - 1.0
        return (N + 2.0) * D * d * d, [g0, g1, g2, g3]
    if bm == 'vessel':
        lo = [0.0625, 0.0625, 10.0, 10.0]
        hi = [6.1875, 6.1875, 200.0, 200.0]
        if len(x) != 4 or any(not (lo[i] - 1e-12 <= x[i] <= hi[i] + 1e-12) for i in range(4)):
            raise ValueError('vessel witness out of bounds')
        ts, th, R, L = x
        g0 = -ts + 0.0193 * R
        g1 = -th + 0.00954 * R
        g2 = -math.pi * R * R * L - (4.0 / 3.0) * math.pi * R ** 3 + 1296000.0
        g3 = L - 240.0
        f = 0.6224 * ts * R * L + 1.7781 * th * R * R + 3.1661 * ts * ts * L + 19.84 * ts * ts * R
        return f, [g0, g1, g2, g3]
    if bm == 'beam':
        lo = [0.1, 0.1, 0.1, 0.1]
        hi = [2.0, 10.0, 10.0, 2.0]
        if len(x) != 4 or any(not (lo[i] - 1e-12 <= x[i] <= hi[i] + 1e-12) for i in range(4)):
            raise ValueError('beam witness out of bounds')
        h, l, t, b = x
        P, L, E, G = 6000.0, 14.0, 30e6, 12e6
        sq2 = math.sqrt(2.0)
        tau1 = P / (sq2 * h * l)
        M = P * (L + 0.5 * l)
        ht = 0.5 * (h + t)
        R = math.sqrt(0.25 * l * l + ht * ht)
        J = 2.0 * (sq2 * h * l * ((l * l) / 12.0 + ht * ht))
        tau2 = (M * R) / J
        tau = math.sqrt(tau1 * tau1 + 2.0 * tau1 * tau2 * (l / (2.0 * R)) + tau2 * tau2)
        sigma = (6.0 * P * L) / (b * t * t)
        delta = (4.0 * P * L ** 3) / (E * t ** 3 * b)
        Pc = (4.013 * E * math.sqrt((t * t * b ** 6) / 36.0) / (L * L)) * (1.0 - (t / (2.0 * L)) * math.sqrt(E / (4.0 * G)))
        gs = [
            tau - 13600.0,
            sigma - 30000.0,
            h - b,
            0.10471 * h * h + 0.04811 * t * b * (14.0 + l) - 5.0,
            0.125 - h,
            delta - 0.25,
            P - Pc,
        ]
        f = 1.10471 * h * h * l + 0.04811 * t * b * (14.0 + l)
        return f, gs
    if bm == 'g08':
        if len(x) != 2 or any(not (0.001 - 1e-12 <= v <= 10.0 + 1e-12) for v in x):
            raise ValueError('g08 witness out of bounds')
        x0, x1 = x
        g0 = x0 * x0 - x1 + 1.0
        g1 = 1.0 - x0 + (x1 - 4.0) ** 2
        s0 = math.sin(2.0 * math.pi * x0)
        f = -(s0 ** 3 * math.sin(2.0 * math.pi * x1)) / (x0 ** 3 * (x0 + x1))
        return f, [g0, g1]
    raise ValueError(f'unknown constrained benchmark: {bm}')


_OSC_TRUTH = None


def _sim_osc(p: List[float]) -> Tuple[List[float], List[float]]:
    im1, im2 = 1.0 / p[0], 1.0 / p[1]
    k1, k2, k12, c1, c2, f0 = p[2], p[3], p[4], p[5], p[6], p[7]
    h = 0.02 / 20.0
    x1, v1, x2, v2, t = 1.0, 0.0, -0.5, 0.0, 0.0
    o1, o2 = [], []
    for _ in range(80):
        o1.append(x1)
        o2.append(x2)
        for _ in range(20):
            def acc(tt, q1, dq1, q2, dq2):
                drv = f0 * math.cos(2.3 * tt)
                return (
                    im1 * (drv - (k1 + k12) * q1 + k12 * q2 - c1 * dq1),
                    im2 * (k12 * q1 - (k2 + k12) * q2 - c2 * dq2),
                )
            a11, a21 = acc(t, x1, v1, x2, v2)
            a12, a22 = acc(t + 0.5 * h, x1 + 0.5 * h * v1, v1 + 0.5 * h * a11, x2 + 0.5 * h * v2, v2 + 0.5 * h * a21)
            a13, a23 = acc(t + 0.5 * h, x1 + 0.5 * h * (v1 + 0.5 * h * a11), v1 + 0.5 * h * a12,
                           x2 + 0.5 * h * (v2 + 0.5 * h * a21), v2 + 0.5 * h * a22)
            a14, a24 = acc(t + h, x1 + h * (v1 + 0.5 * h * a12), v1 + h * a13, x2 + h * (v2 + 0.5 * h * a22), v2 + h * a23)
            x1 += (h / 6.0) * (v1 + 2.0 * (v1 + 0.5 * h * a11) + 2.0 * (v1 + 0.5 * h * a12) + (v1 + h * a13))
            v1 += (h / 6.0) * (a11 + 2.0 * a12 + 2.0 * a13 + a14)
            x2 += (h / 6.0) * (v2 + 2.0 * (v2 + 0.5 * h * a21) + 2.0 * (v2 + 0.5 * h * a22) + (v2 + h * a23))
            v2 += (h / 6.0) * (a21 + 2.0 * a22 + 2.0 * a23 + a24)
            t += h
    return o1, o2


def eval_continuous_problem(bm: str, x: List[float]) -> float:
    global _OSC_TRUTH
    if bm == 'hartmann6':
        if len(x) != 6 or any(not (-1e-12 <= v <= 1.0 + 1e-12) for v in x):
            raise ValueError('hartmann6 witness out of bounds')
        alpha = [1.0, 1.2, 3.0, 3.2]
        A = [
            [10.0, 3.0, 17.0, 3.5, 1.7, 8.0],
            [0.05, 10.0, 17.0, 0.1, 8.0, 14.0],
            [3.0, 3.5, 1.7, 10.0, 17.0, 8.0],
            [17.0, 8.0, 0.05, 10.0, 0.1, 14.0],
        ]
        P = [
            [0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886],
            [0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991],
            [0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650],
            [0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381],
        ]
        return sum(-alpha[i] * math.exp(-sum(A[i][j] * (x[j] - P[i][j]) ** 2 for j in range(6))) for i in range(4))
    if bm == 'oscillator8':
        lo = [0.5, 0.5, 2.0, 2.0, 0.5, 0.05, 0.05, 0.2]
        hi = [3.0, 3.0, 25.0, 25.0, 12.0, 2.0, 2.0, 5.0]
        if len(x) != 8 or any(not (lo[i] - 1e-12 <= x[i] <= hi[i] + 1e-12) for i in range(8)):
            raise ValueError('oscillator8 witness out of bounds')
        if _OSC_TRUTH is None:
            _OSC_TRUTH = _sim_osc([1.35, 0.85, 14.5, 9.2, 4.8, 0.42, 0.28, 2.10])
        s1, s2 = _sim_osc(x)
        return sum((a - b) ** 2 + (c - d) ** 2 for a, b, c, d in zip(s1, _OSC_TRUTH[0], s2, _OSC_TRUTH[1])) / 160.0
    if bm == 'ackley10':
        if len(x) != 10 or any(not (-5.0 - 1e-12 <= v <= 5.0 + 1e-12) for v in x):
            raise ValueError('ackley10 witness out of bounds')
        s2 = sum(v * v for v in x) / 10.0
        sc = sum(math.cos(2.0 * math.pi * v) for v in x) / 10.0
        return -20.0 * math.exp(-0.2 * math.sqrt(s2)) - math.exp(sc) + 20.0 + math.e
    if bm == 'rosenbrock10':
        if len(x) != 10 or any(not (-3.0 - 1e-12 <= v <= 3.0 + 1e-12) for v in x):
            raise ValueError('rosenbrock10 witness out of bounds')
        return sum(100.0 * (x[i + 1] - x[i] * x[i]) ** 2 + (1.0 - x[i]) ** 2 for i in range(9))
    raise ValueError(f'unknown continuous benchmark: {bm}')


def eval_mo_problem(bm: str, x: List[float]) -> Tuple[float, ...]:
    if len(x) != 10 or any(not (-1e-12 <= v <= 1.0 + 1e-12) for v in x):
        raise ValueError(f'{bm} witness out of bounds')
    if bm == 'zdt1':
        g = 1.0 + 9.0 * sum(x[1:]) / 9.0
        return (x[0], g * (1.0 - math.sqrt(max(0.0, x[0] / g))))
    if bm == 'zdt2':
        g = 1.0 + 9.0 * sum(x[1:]) / 9.0
        r = x[0] / g
        return (x[0], g * (1.0 - r * r))
    if bm == 'zdt3':
        g = 1.0 + 9.0 * sum(x[1:]) / 9.0
        r = x[0] / g
        return (x[0], g * (1.0 - math.sqrt(max(0.0, r)) - r * math.sin(10.0 * math.pi * x[0])))
    if bm == 'dtlz2':
        g = sum((v - 0.5) ** 2 for v in x[1:])
        th = 0.5 * math.pi * x[0]
        return ((1.0 + g) * math.cos(th), (1.0 + g) * math.sin(th))
    if bm == 'dtlz2_3obj':
        g = sum((v - 0.5) ** 2 for v in x[2:])
        th0 = 0.5 * math.pi * x[0]
        th1 = 0.5 * math.pi * x[1]
        return (
            (1.0 + g) * math.cos(th0) * math.cos(th1),
            (1.0 + g) * math.cos(th0) * math.sin(th1),
            (1.0 + g) * math.sin(th0),
        )
    raise ValueError(f'unknown MO benchmark: {bm}')


def hv2d(pts: List[Tuple[float, ...]], r0: float, r1: float) -> float:
    filt = [(a, b) for a, b in pts if a < r0 and b < r1]
    filt.sort()
    hv = 0.0
    cur_y = r1
    for a, b in filt:
        if b < cur_y:
            hv += (r0 - a) * (cur_y - b)
            cur_y = b
    return hv


def true_pareto_front(bm: str, n: int = 200) -> List[Tuple[float, ...]]:
    if bm == 'zdt1':
        return [(i / (n - 1), 1.0 - math.sqrt(i / (n - 1))) for i in range(n)]
    if bm == 'zdt2':
        return [(i / (n - 1), 1.0 - (i / (n - 1)) ** 2) for i in range(n)]
    if bm == 'zdt3':
        raw = [
            (i / (n * 4 - 1), 1.0 - math.sqrt(i / (n * 4 - 1)) - (i / (n * 4 - 1)) * math.sin(10.0 * math.pi * (i / (n * 4 - 1))))
            for i in range(n * 4)
        ]
        nd = []
        best_y = math.inf
        for a, b in sorted(raw):
            if b < best_y:
                nd.append((a, b))
                best_y = b
        return nd
    if bm == 'dtlz2':
        return [(math.cos(0.5 * math.pi * i / (n - 1)), math.sin(0.5 * math.pi * i / (n - 1))) for i in range(n)]
    if bm == 'dtlz2_3obj':
        # Deterministic 210-point simplex lattice projected onto the unit sphere octant f0^2 + f1^2 + f2^2 = 1
        pts = []
        H = 19  # (H+1)(H+2)/2 = 210 points
        for i in range(H + 1):
            for j in range(H + 1 - i):
                k = H - i - j
                w0, w1, w2 = i / H, j / H, k / H
                norm = math.sqrt(w0 * w0 + w1 * w1 + w2 * w2)
                pts.append((w0 / norm, w1 / norm, w2 / norm))
        return pts


def _verify_front_dominated_by(sub_pts: List[Tuple[float, ...]], all_pts: List[Tuple[float, ...]], m_obj: int, label: str) -> None:
    for a in sub_pts:
        if not any(all(b[k] <= a[k] + 1e-9 for k in range(m_obj)) for b in all_pts):
            raise ValueError(f'V7 {label} contains point not weakly dominated by all_pareto')
    raise ValueError(f'unknown MO benchmark: {bm}')


def igd_plus(approx: List[Tuple[float, ...]], ref: List[Tuple[float, ...]]) -> float:
    if not approx:
        return math.inf
    m = len(ref[0])
    total = 0.0
    for r in ref:
        best_d = math.inf
        for a in approx:
            sq = 0.0
            for j in range(m):
                dj = a[j] - r[j]
                if dj > 0.0:
                    sq += dj * dj
            d = math.sqrt(sq)
            if d < best_d:
                best_d = d
        total += best_d
    return total / len(ref)


# ============================================================================
# Strict Verification (ValueError everywhere — never assert!)
# ============================================================================
def _check_provenance(repo: Path, res: Dict[str, Any]) -> Dict[str, Any]:
    prov = res.get('provenance')
    if not isinstance(prov, dict):
        raise ValueError('missing V7 provenance')
    cur = compute_v7_provenance_maps(repo)
    if prov.get('headers_sha256') != cur['headers_sha256']:
        raise ValueError('V7 provenance headers_sha256 stale vs repo include/')
    if prov.get('v7_scripts_sha256') != cur['v7_scripts_sha256']:
        raise ValueError('V7 provenance v7_scripts_sha256 stale vs repo V7 sources')
    if (prov.get('headers_digest') != cur['headers_digest']
            or prov.get('v7_scripts_digest') != cur['v7_scripts_digest']
            or prov.get('sources_digest') != cur['sources_digest']):
        raise ValueError('V7 provenance digests mismatch')
    bsha = prov.get('binary_sha256')
    if not is_hex64(bsha) or len(set(bsha)) < 8:
        raise ValueError('invalid/degenerate V7 binary_sha256')
    if prov.get('compile_flags') != V7_MANIFEST['compile_flags']:
        raise ValueError(f'V7 compile_flags mismatch: {prov.get("compile_flags")}')
    if prov.get('compiler') not in ('clang++', 'g++', 'g++-16'):
        raise ValueError(f'unexpected V7 compiler: {prov.get("compiler")}')
    if not isinstance(prov.get('compiler_version'), str) or len(prov['compiler_version'].strip()) < 5:
        raise ValueError('missing/invalid V7 compiler_version')
    return prov


def _check_constrained(res: Dict[str, Any]) -> None:
    rows = res.get('constrained')
    if not isinstance(rows, list):
        raise ValueError('missing V7 constrained section')
    exp_keys = [(b, s) for b in V7_MANIFEST['constrained_benchmarks'] for s in V7_MANIFEST['constrained_solvers']]
    if [(r.get('benchmark'), r.get('solver')) for r in rows] != exp_keys:
        raise ValueError('V7 constrained manifest mismatch')
    w_exp = V7_MANIFEST['constrained_work']
    deb_solvers = ('cbo', 'cbo-nobilog', 'clshade', 'random-feas')
    for r in rows:
        if r.get('work') != w_exp:
            raise ValueError('V7 constrained work budget mismatch')
        runs = r.get('runs')
        if not isinstance(runs, list) or [x.get('seed') for x in runs] != V7_MANIFEST['constrained_seeds']:
            raise ValueError(f'V7 constrained seeds mismatch on {r["benchmark"]}/{r["solver"]}')
        feas_scores, first_fs, infeas_viols = [], [], []
        for x in runs:
            if (x.get('mode') != 'constrained' or x.get('benchmark') != r['benchmark']
                    or x.get('solver') != r['solver'] or x.get('work') != w_exp
                    or x.get('evaluations') != w_exp or x.get('real_eval_calls') != w_exp):
                raise ValueError('V7 constrained nested run identity/evals/real_eval_calls mismatch')
            if x.get('loop_allocations') != 0:
                raise ValueError('V7 constrained non-zero loop allocations')
            if not (nonneg_int(x.get('feasible_evaluations')) and x['feasible_evaluations'] <= w_exp):
                raise ValueError('V7 constrained invalid feasible_evaluations')
            bx = x.get('best_x')
            bg = x.get('best_g')
            if not (isinstance(bx, list) and isinstance(bg, list) and all(finite_num(v) for v in bx + bg)):
                raise ValueError('V7 constrained non-finite witness')
            ver_f, ver_g = eval_constrained_problem(r['benchmark'], [float(v) for v in bx])
            if len(ver_g) != len(bg):
                raise ValueError('V7 constrained constraint count mismatch')
            if not near(float(x['best_score']), ver_f, rtol=1e-7, atol=1e-9):
                raise ValueError(f'V7 constrained witness score mismatch on {r["benchmark"]}/{r["solver"]}')
            for gi, vgi in zip(bg, ver_g):
                if not near(float(gi), vgi, rtol=1e-6, atol=1e-8):
                    raise ValueError(f'V7 constrained witness constraint mismatch on {r["benchmark"]}/{r["solver"]}')
            ver_sum = sum(max(0.0, v) for v in ver_g)
            ver_max = max([0.0] + ver_g)
            ver_feas = (ver_max <= 0.0)
            if x.get('feasible') is not ver_feas:
                raise ValueError(f'V7 constrained dishonest feasible flag on {r["benchmark"]}/{r["solver"]}')
            ffe = x.get('first_feasible_eval')
            if x['feasible_evaluations'] > 0:
                max_ffe = w_exp - x['feasible_evaluations'] + 1
                if not (nonneg_int(ffe) and 1 <= ffe <= max_ffe):
                    raise ValueError('V7 constrained invalid first_feasible_eval when feasible_evaluations > 0')
                first_fs.append(ffe)
            else:
                if ffe is not None:
                    raise ValueError('V7 constrained first_feasible_eval must be null when feasible_evaluations == 0')
            if ver_feas and x['feasible_evaluations'] < 1:
                raise ValueError('V7 constrained feasible incumbent requires feasible_evaluations >= 1')
            if r['solver'] in deb_solvers and (x['feasible_evaluations'] > 0) != ver_feas:
                raise ValueError('V7 Deb-rule solver feasible flag inconsistent with feasible_evaluations > 0')
            if not near(float(x['sum_violation']), ver_sum, rtol=1e-6, atol=1e-8):
                raise ValueError('V7 constrained sum_violation mismatch')
            if not near(float(x['max_violation']), ver_max, rtol=1e-6, atol=1e-8):
                raise ValueError('V7 constrained max_violation mismatch')
            mvs = x.get('min_violation_seen')
            if not (finite_num(mvs) and float(mvs) >= 0.0):
                raise ValueError('V7 constrained invalid min_violation_seen')
            if x['feasible_evaluations'] > 0:
                if float(mvs) > 1e-12:
                    raise ValueError('V7 constrained min_violation_seen must be 0 when feasible_evaluations > 0')
            else:
                if float(mvs) <= 0.0 or float(mvs) > ver_sum * (1.0 + 1e-6) + 1e-9:
                    raise ValueError('V7 constrained min_violation_seen inconsistent with infeasible run')
                if r['solver'] in deb_solvers and not near(float(mvs), ver_sum, rtol=1e-6, atol=1e-8):
                    raise ValueError('V7 Deb-rule min_violation_seen inconsistent with best sum_violation')
            sq = x.get('surrogate_queries')
            if not nonneg_int(sq):
                raise ValueError('V7 constrained invalid surrogate_queries')
            if r['solver'] in ('cbo', 'cbo-nobilog'):
                if sq <= 0:
                    raise ValueError('V7 constrained CBO solver must report surrogate_queries > 0')
            else:
                if sq != 0:
                    raise ValueError('V7 constrained non-surrogate solver must report surrogate_queries == 0')
            if not (finite_num(x.get('wall_ms')) and float(x['wall_ms']) > 0.0):
                raise ValueError('V7 constrained invalid wall_ms')
            if ver_feas:
                feas_scores.append(float(x['best_score']))
            else:
                infeas_viols.append(ver_sum)
        if r.get('feasible_runs') != len(feas_scores):
            raise ValueError('V7 constrained feasible_runs aggregate mismatch')
        if feas_scores:
            if (not near(float(r['feasible_mean_score']), statistics.mean(feas_scores))
                    or not near(float(r['feasible_median_score']), statistics.median(feas_scores))
                    or not near(float(r['feasible_best_score']), min(feas_scores))):
                raise ValueError('V7 constrained feasible score aggregates mismatch')
        else:
            if r.get('feasible_mean_score') is not None or r.get('feasible_median_score') is not None or r.get('feasible_best_score') is not None:
                raise ValueError('V7 constrained expected null aggregates when feasible_runs == 0')
        if first_fs:
            if not near(float(r['mean_first_feasible_eval']), statistics.mean(first_fs)):
                raise ValueError('V7 constrained mean_first_feasible_eval mismatch')
        else:
            if r.get('mean_first_feasible_eval') is not None:
                raise ValueError('V7 constrained expected null mean_first_feasible_eval')
        if infeas_viols:
            if not near(float(r['infeasible_min_violation']), min(infeas_viols), rtol=1e-6, atol=1e-8):
                raise ValueError('V7 constrained infeasible_min_violation mismatch')
        else:
            if r.get('infeasible_min_violation') is not None:
                raise ValueError('V7 constrained expected null infeasible_min_violation when all feasible')
        if not near(float(r['mean_feasible_evals']), statistics.mean(float(x['feasible_evaluations']) for x in runs)):
            raise ValueError('V7 constrained mean_feasible_evals mismatch')
        if not near(float(r['mean_wall_ms']), statistics.mean(float(x['wall_ms']) for x in runs)):
            raise ValueError('V7 constrained mean_wall_ms mismatch')


def _check_batch(res: Dict[str, Any]) -> None:
    srows = res.get('batch_speedup')
    if not isinstance(srows, list):
        raise ValueError('missing V7 batch_speedup')
    if [(r.get('q'), r.get('threads')) for r in srows] != V7_MANIFEST['batch_speedup_configs']:
        raise ValueError('V7 batch_speedup configs mismatch')
    by_cfg = {}
    for r in srows:
        if r.get('evals') != V7_MANIFEST['batch_speedup_evals'] or not near(float(r.get('cost_ms', -1)), V7_MANIFEST['batch_speedup_cost_ms']):
            raise ValueError('V7 batch_speedup params mismatch')
        runs = r.get('runs')
        if not isinstance(runs, list) or [x.get('seed') for x in runs] != V7_MANIFEST['batch_speedup_seeds']:
            raise ValueError('V7 batch_speedup seeds mismatch')
        walls, scores = [], []
        min_phys_ms = math.ceil(r['evals'] / min(r['q'], r['threads'])) * float(r['cost_ms']) * 0.90
        for x in runs:
            if (x.get('mode') != 'batch-speedup' or x.get('q') != r['q'] or x.get('threads') != r['threads']
                    or x.get('evals') != r['evals'] or not near(float(x.get('cost_ms', -1)), float(r['cost_ms']))
                    or x.get('evaluations') != r['evals'] or x.get('real_eval_calls') != r['evals']
                    or x.get('eval_attempts') != r['evals']):
                raise ValueError('V7 batch_speedup nested run identity/counter mismatch')
            if not (nonneg_int(x.get('eval_set_fp')) and x['eval_set_fp'] < (1 << 64)):
                raise ValueError('V7 batch_speedup invalid eval_set_fp')
            if r['threads'] == 1 and x.get('loop_allocations') != 0:
                raise ValueError('V7 batch_speedup single-thread non-zero loop allocations')
            bx = x.get('best_x')
            if not (isinstance(bx, list) and all(finite_num(v) for v in bx)):
                raise ValueError('V7 batch_speedup invalid best_x')
            ver = eval_continuous_problem('hartmann6', [float(v) for v in bx])
            if not near(float(x['best_score']), ver, rtol=1e-7, atol=1e-9):
                raise ValueError('V7 batch_speedup witness Hartmann6 mismatch')
            if not (finite_num(x.get('wall_ms')) and float(x['wall_ms']) >= min_phys_ms):
                raise ValueError(f'V7 batch_speedup wall_ms ({x.get("wall_ms")}) violates physical lower bound ({min_phys_ms:.2f} ms)')
            walls.append(float(x['wall_ms']))
            scores.append(float(x['best_score']))
        med_w = float(statistics.median(walls))
        if not near(float(r['median_wall_ms']), med_w) or not near(float(r['iqr_wall_ms']), iqr(walls)):
            raise ValueError('V7 batch_speedup wall aggregates mismatch')
        if not near(float(r['mean_best_score']), statistics.mean(scores)):
            raise ValueError('V7 batch_speedup mean_best_score mismatch')
        by_cfg[(r['q'], r['threads'])] = r

    q1_med = float(by_cfg[(1, 1)]['median_wall_ms'])
    for r in srows:
        q_base = float(by_cfg[(r['q'], 1)]['median_wall_ms'])
        sp_same = q_base / float(r['median_wall_ms'])
        if not near(float(r['speedup_same_q']), sp_same):
            raise ValueError('V7 batch_speedup speedup_same_q mismatch')
        if not near(float(r['parallel_efficiency']), sp_same / float(r['threads'])):
            raise ValueError('V7 batch_speedup parallel_efficiency mismatch')
        if not near(float(r['speedup_vs_q1']), q1_med / float(r['median_wall_ms'])):
            raise ValueError('V7 batch_speedup speedup_vs_q1 mismatch')

    # Strict bit-exact thread parity + evaluated-point multiset eval_set_fp for EVERY constant q > 1 & threads > 1
    exp_parity = [(q, t, s) for (q, t) in V7_MANIFEST['batch_speedup_configs'] if t > 1 for s in V7_MANIFEST['batch_speedup_seeds']]
    parity = res.get('batch_thread_parity')
    if not isinstance(parity, list) or [(p.get('q'), p.get('threads'), p.get('seed')) for p in parity] != exp_parity:
        raise ValueError('missing/invalid V7 batch_thread_parity manifest')
    idx = 0
    for q, t in V7_MANIFEST['batch_speedup_configs']:
        if t == 1:
            continue
        for r1, rt in zip(by_cfg[(q, 1)]['runs'], by_cfg[(q, t)]['runs']):
            p_row = parity[idx]
            idx += 1
            exact = (
                r1['seed'] == rt['seed'] == p_row.get('seed')
                and r1['best_score'] == rt['best_score']
                and r1['best_x'] == rt['best_x']
                and r1['evaluations'] == rt['evaluations']
                and r1['real_eval_calls'] == rt['real_eval_calls']
                and r1['batches_completed'] == rt['batches_completed']
                and r1['surrogate_queries'] == rt['surrogate_queries']
                and r1['eval_set_fp'] == rt['eval_set_fp']
            )
            if not exact or p_row.get('bit_exact_vs_t1') is not True:
                raise ValueError(f'V7 batch thread parity violated for q={q} t={t} seed={r1["seed"]}')

    # Section 2b: Batch sample efficiency + A05 diversity ablation
    erows = res.get('batch_efficiency')
    if not isinstance(erows, list):
        raise ValueError('missing V7 batch_efficiency')
    exp_ek = [(b, v[0], v[1], v[2]) for b in V7_MANIFEST['batch_eff_benchmarks'] for v in V7_MANIFEST['batch_eff_variants']]
    if [(r.get('benchmark'), r.get('variant'), r.get('q'), r.get('diversity_penalization')) for r in erows] != exp_ek:
        raise ValueError('V7 batch_efficiency manifest mismatch')
    for r in erows:
        if r.get('evals') != V7_MANIFEST['batch_eff_evals']:
            raise ValueError('V7 batch_efficiency evals mismatch')
        runs = r.get('runs')
        if not isinstance(runs, list) or [x.get('seed') for x in runs] != V7_MANIFEST['batch_eff_seeds']:
            raise ValueError('V7 batch_efficiency seeds mismatch')
        scores, walls = [], []
        for x in runs:
            if (x.get('mode') != 'batch-eff' or x.get('benchmark') != r['benchmark']
                    or x.get('q') != r['q'] or x.get('diversity_penalization') is not r['diversity_penalization']
                    or x.get('evals') != r['evals'] or x.get('evaluations') != r['evals']
                    or x.get('real_eval_calls') != r['evals'] or x.get('eval_attempts') != r['evals']):
                raise ValueError('V7 batch_efficiency nested run mismatch')
            if x.get('loop_allocations') != 0:
                raise ValueError('V7 batch_efficiency non-zero loop allocations')
            if not (finite_num(x.get('wall_ms')) and float(x['wall_ms']) > 0.0):
                raise ValueError('V7 batch_efficiency invalid wall_ms')
            bx = x.get('best_x')
            if not (isinstance(bx, list) and all(finite_num(v) for v in bx)):
                raise ValueError('V7 batch_efficiency invalid best_x')
            ver = eval_continuous_problem(r['benchmark'], [float(v) for v in bx])
            if not near(float(x['best_score']), ver, rtol=1e-6, atol=1e-8):
                raise ValueError(f'V7 batch_efficiency witness mismatch on {r["benchmark"]} {r["variant"]}')
            scores.append(float(x['best_score']))
            walls.append(float(x['wall_ms']))
        if (not near(float(r['mean_score']), statistics.mean(scores))
                or not near(float(r['median_score']), statistics.median(scores))
                or not near(float(r['best_score']), min(scores))
                or not near(float(r['mean_wall_ms']), statistics.mean(walls))):
            raise ValueError('V7 batch_efficiency aggregates mismatch')


def _verify_front(bm: str, m_obj: int, px: Any, pf: Any, max_sz: int) -> List[Tuple[float, ...]]:
    if not (isinstance(px, list) and isinstance(pf, list) and len(px) == len(pf) and 1 <= len(pf) <= max_sz):
        raise ValueError(f'V7 samo invalid front size ({len(pf) if isinstance(pf, list) else -1} vs max {max_sz})')
    pts = []
    for vx, vf in zip(px, pf):
        if not (isinstance(vx, list) and isinstance(vf, list) and len(vf) == m_obj and all(finite_num(v) for v in vx + vf)):
            raise ValueError('V7 samo non-finite front entry')
        ver = eval_mo_problem(bm, [float(v) for v in vx])
        for j in range(m_obj):
            if not near(float(vf[j]), ver[j], rtol=1e-7, atol=1e-9):
                raise ValueError(f'V7 samo witness objective mismatch on {bm}')
        pts.append(ver)
    # Mutual non-dominance check
    for i, a in enumerate(pts):
        for j, b in enumerate(pts):
            if i == j:
                continue
            if all(b[k] <= a[k] for k in range(m_obj)) and any(b[k] < a[k] for k in range(m_obj)):
                raise ValueError(f'V7 samo dominated point in front on {bm}')
    return pts


def _verify_front_dominated_by(sub_pts: List[Tuple[float, ...]], all_pts: List[Tuple[float, ...]], m_obj: int, label: str) -> None:
    for a in sub_pts:
        if not any(all(b[k] <= a[k] + 1e-9 for k in range(m_obj)) for b in all_pts):
            raise ValueError(f'V7 {label} contains point not weakly dominated by all_pareto')


def _check_samo(res: Dict[str, Any]) -> None:
    rows = res.get('samo')
    if not isinstance(rows, list):
        raise ValueError('missing V7 samo section')
    exp_keys = [(b, ev, s) for b in V7_MANIFEST['samo_benchmarks'] for ev, sols in V7_MANIFEST['samo_schedule'] for s in sols]
    if [(r.get('benchmark'), r.get('evals'), r.get('solver')) for r in rows] != exp_keys:
        raise ValueError('V7 samo manifest mismatch')
    tf200_c = {bm: true_pareto_front(bm, 200) for bm in V7_MANIFEST['samo_benchmarks']}
    tf2000_c = {bm: true_pareto_front(bm, 2000) for bm in V7_MANIFEST['samo_benchmarks']}
    mo_solvers = ('sa-moead', 'sa-moead-rand', 'sa-moead-p1', 'moead')
    for r in rows:
        bm = r['benchmark']
        ref_pt = V7_MANIFEST['samo_ref_points'][bm]
        if r.get('ref_point') != ref_pt:
            raise ValueError(f'V7 samo ref_point mismatch on {bm}')
        runs = r.get('runs')
        if not isinstance(runs, list) or [x.get('seed') for x in runs] != V7_MANIFEST['samo_seeds']:
            raise ValueError('V7 samo seeds mismatch')
        max_pop_pf = min(r['evals'], V7_MANIFEST['samo_subproblems']) if r['solver'] in mo_solvers else r['evals']
        hvs, igds, all_hvs, all_igds, all_igds2k = [], [], [], [], []
        for x in runs:
            if (x.get('mode') != 'samo' or x.get('benchmark') != bm or x.get('solver') != r['solver']
                    or x.get('evals') != r['evals'] or x.get('evaluations') != r['evals']
                    or x.get('real_eval_calls') != r['evals']):
                raise ValueError('V7 samo nested run mismatch')
            if (not nonneg_int(x.get('recorded_evaluations')) or not nonneg_int(x.get('recording_capacity'))
                    or not isinstance(x.get('recording_truncated'), bool) or x['recording_truncated'] is not False
                    or x['recorded_evaluations'] != x['real_eval_calls']
                    or x['recorded_evaluations'] > x['recording_capacity']):
                raise ValueError('V7 samo recording truncation/count mismatch')
            if x.get('loop_allocations') != 0:
                raise ValueError('V7 samo non-zero loop allocations')
            sq = x.get('surrogate_queries')
            if not nonneg_int(sq):
                raise ValueError('V7 samo invalid surrogate_queries')
            if r['solver'] == 'sa-moead':
                if sq <= 0:
                    raise ValueError('V7 samo sa-moead must report surrogate_queries > 0')
            else:
                if sq != 0:
                    raise ValueError('V7 samo non-surrogate solver must report surrogate_queries == 0')
            for tk in ('build_ms', 'search_ms', 'eval_ms', 'front_extract_ms', 'wall_ms'):
                if not (finite_num(x.get(tk)) and float(x[tk]) >= 0.0):
                    raise ValueError(f'V7 samo invalid timing {tk}')
            if float(x['wall_ms']) <= 0.0:
                raise ValueError('V7 samo wall_ms must be > 0')
            if float(x['eval_ms']) > float(x['search_ms']) * 1.05 + 0.5:
                raise ValueError('V7 samo eval_ms exceeds search_ms')
            sum_parts = float(x['build_ms']) + float(x['search_ms']) + float(x['front_extract_ms'])
            if sum_parts > float(x['wall_ms']) * 1.05 + 0.5 or sum_parts < float(x['wall_ms']) * 0.90 - 0.5:
                raise ValueError('V7 samo timing decomposition inconsistent with wall_ms')
            pts_pop = _verify_front(bm, 2, x.get('pareto_x'), x.get('pareto_f'), max_pop_pf)
            if x.get('pareto_size') != len(pts_pop):
                raise ValueError('V7 samo pareto_size mismatch')
            ap = x.get('all_pareto')
            if not isinstance(ap, dict):
                raise ValueError('V7 samo missing all_pareto')
            pts_all = _verify_front(bm, 2, ap.get('x'), ap.get('f'), r['evals'])
            if x.get('all_pareto_size') != len(pts_all):
                raise ValueError('V7 samo all_pareto_size mismatch')
            _verify_front_dominated_by(pts_pop, pts_all, 2, 'samo pareto_f')
            vhv = hv2d(pts_pop, ref_pt[0], ref_pt[1])
            vigd = igd_plus(pts_pop, tf200_c[bm])
            vahv = hv2d(pts_all, ref_pt[0], ref_pt[1])
            vaigd = igd_plus(pts_all, tf200_c[bm])
            vaigd2k = igd_plus(pts_all, tf2000_c[bm])
            if (not near(float(x['hv']), vhv, rtol=1e-6, atol=1e-8)
                    or not near(float(x['igd_plus']), vigd, rtol=1e-6, atol=1e-8)
                    or not near(float(x['all_eval_hv']), vahv, rtol=1e-6, atol=1e-8)
                    or not near(float(x['all_eval_igd_plus']), vaigd, rtol=1e-6, atol=1e-8)
                    or not near(float(x['all_eval_igd_plus_2000']), vaigd2k, rtol=1e-6, atol=1e-8)):
                raise ValueError(f'V7 samo metric mismatch on {bm}/{r["solver"]}')
            hvs.append(vhv); igds.append(vigd)
            all_hvs.append(vahv); all_igds.append(vaigd); all_igds2k.append(vaigd2k)
        if (not near(float(r['mean_hv']), statistics.mean(hvs))
                or not near(float(r['median_hv']), statistics.median(hvs))
                or not near(float(r['mean_igd_plus']), statistics.mean(igds))
                or not near(float(r['median_igd_plus']), statistics.median(igds))
                or not near(float(r['mean_all_eval_hv']), statistics.mean(all_hvs))
                or not near(float(r['mean_all_eval_igd_plus']), statistics.mean(all_igds))
                or not near(float(r['mean_all_eval_igd_plus_2000']), statistics.mean(all_igds2k))
                or not near(float(r['mean_build_ms']), statistics.mean(float(x['build_ms']) for x in runs))
                or not near(float(r['mean_search_ms']), statistics.mean(float(x['search_ms']) for x in runs))
                or not near(float(r['mean_eval_ms']), statistics.mean(float(x['eval_ms']) for x in runs))
                or not near(float(r['mean_front_extract_ms']), statistics.mean(float(x['front_extract_ms']) for x in runs))
                or not near(float(r['mean_wall_ms']), statistics.mean(float(x['wall_ms']) for x in runs))):
            raise ValueError('V7 samo aggregates mismatch')

    # Section 3b: Timed SA-MOEA/D break-even (F05)
    trows = res.get('samo_timed')
    if not isinstance(trows, list):
        raise ValueError('missing V7 samo_timed section')
    exp_tk = [
        (b, c, s)
        for b in V7_MANIFEST['samo_timed_benchmarks']
        for c in V7_MANIFEST['samo_timed_costs_us']
        for s in V7_MANIFEST['samo_timed_solvers']
    ]
    if [(r.get('benchmark'), r.get('cost_us'), r.get('solver')) for r in trows] != exp_tk:
        raise ValueError('V7 samo_timed manifest mismatch')
    for r in trows:
        bm = r['benchmark']
        ref_pt = V7_MANIFEST['samo_ref_points'][bm]
        if r.get('ref_point') != ref_pt:
            raise ValueError('V7 samo_timed ref_point mismatch')
        exp_sec = 150.0 * float(r['cost_us']) / 1e6
        if not near(float(r.get('seconds', -1)), exp_sec):
            raise ValueError('V7 samo_timed seconds mismatch')
        runs = r.get('runs')
        if not isinstance(runs, list) or [x.get('seed') for x in runs] != V7_MANIFEST['samo_timed_seeds']:
            raise ValueError('V7 samo_timed seeds mismatch')
        adm_hvs, adm_igds, ahvs, aigds, ovs, evs, cbs, sas = [], [], [], [], [], [], [], []
        for x in runs:
            if (x.get('mode') != 'samo-timed' or x.get('benchmark') != bm or x.get('solver') != r['solver']
                    or not near(float(x.get('cost_us', -1)), float(r['cost_us']))
                    or not near(float(x.get('seconds', -1)), exp_sec)
                    or not nonneg_int(x.get('evaluations')) or not nonneg_int(x.get('real_eval_calls'))
                    or x['evaluations'] != x['real_eval_calls'] or x['evaluations'] < 1):
                raise ValueError('V7 samo_timed nested run mismatch')
            if (not nonneg_int(x.get('recorded_evaluations')) or not nonneg_int(x.get('recording_capacity'))
                    or not isinstance(x.get('recording_truncated'), bool) or x['recording_truncated'] is not False
                    or x['recorded_evaluations'] != x['real_eval_calls']
                    or x['recorded_evaluations'] > x['recording_capacity']):
                raise ValueError('V7 samo_timed recording truncation/count mismatch')
            sb, sa = x.get('started_before_deadline'), x.get('started_after_deadline')
            cb, ca = x.get('completed_before_deadline'), x.get('completed_after_deadline')
            ev_n = x['evaluations']
            if (not (nonneg_int(sb) and nonneg_int(sa) and nonneg_int(cb) and nonneg_int(ca))
                    or sb + sa != ev_n or cb + ca != ev_n or cb > ev_n or sa > ev_n):
                raise ValueError('V7 samo_timed deadline counter invariant violated')
            if not (0 <= ev_n - cb - sa <= 1):
                raise ValueError(f'V7 samo_timed sequential causal/straddling invariant violated ({ev_n}-{cb}-{sa})')
            if x.get('loop_allocations') != 0:
                raise ValueError('V7 samo_timed non-zero loop allocations')
            sq = x.get('surrogate_queries')
            if not nonneg_int(sq):
                raise ValueError('V7 samo_timed invalid surrogate_queries')
            if r['solver'] == 'sa-moead':
                if ev_n > V7_MANIFEST['samo_subproblems'] and sq <= 0:
                    raise ValueError('V7 samo_timed sa-moead must report surrogate_queries > 0 after init')
            else:
                if sq != 0:
                    raise ValueError('V7 samo_timed non-surrogate solver must report surrogate_queries == 0')
            for tk in ('build_ms', 'search_ms', 'eval_ms', 'front_extract_ms', 'wall_ms', 'overshoot_ms'):
                if not (finite_num(x.get(tk)) and float(x[tk]) >= 0.0):
                    raise ValueError(f'V7 samo_timed invalid timing {tk}')
            if float(x['wall_ms']) <= 0.0:
                raise ValueError('V7 samo_timed wall_ms must be > 0')
            if float(x['eval_ms']) > float(x['search_ms']) * 1.05 + 0.5:
                raise ValueError('V7 samo_timed eval_ms exceeds search_ms')
            sum_t = float(x['build_ms']) + float(x['search_ms']) + float(x['front_extract_ms'])
            if sum_t > float(x['wall_ms']) * 1.05 + 0.5 or sum_t < float(x['wall_ms']) * 0.90 - 0.5:
                raise ValueError('V7 samo_timed timing decomposition inconsistent with wall_ms')
            c_ms = float(r['cost_us']) / 1000.0
            budget_ms = exp_sec * 1000.0
            phys_ms = float(ev_n) * c_ms
            if float(x['search_ms']) < phys_ms * 0.90 or float(x['eval_ms']) < phys_ms * 0.90:
                raise ValueError('V7 samo_timed physically impossible search_ms/eval_ms below spin-wait lower bound')
            if float(cb) * c_ms > budget_ms * 1.02 + 0.1:
                raise ValueError('V7 samo_timed completed_before_deadline exceeds physical deadline window')
            if ca > 0 and float(x['search_ms']) < budget_ms - 1e-6:
                raise ValueError('V7 samo_timed completed_after_deadline > 0 but search_ms < budget_ms')
            exp_ov = max(0.0, float(x['search_ms']) - budget_ms)
            if not near(float(x['overshoot_ms']), exp_ov, rtol=1e-5, atol=1e-6):
                raise ValueError('V7 samo_timed overshoot_ms inconsistent with search_ms')
            if sa > 0 and float(x['overshoot_ms']) < float(sa) * c_ms * 0.90:
                raise ValueError('V7 samo_timed overshoot_ms below physical lower bound for started_after_deadline')
            ap = x.get('all_pareto')
            if not isinstance(ap, dict):
                raise ValueError('V7 samo_timed missing all_pareto')
            pts_all = _verify_front(bm, 2, ap.get('x'), ap.get('f'), int(ev_n))
            if x.get('all_pareto_size') != len(pts_all):
                raise ValueError('V7 samo_timed all_pareto_size mismatch')
            vahv = hv2d(pts_all, ref_pt[0], ref_pt[1])
            vaigd = igd_plus(pts_all, tf200_c[bm])
            if not near(float(x['all_eval_hv']), vahv, rtol=1e-6, atol=1e-8) or not near(float(x['all_eval_igd_plus']), vaigd, rtol=1e-6, atol=1e-8):
                raise ValueError('V7 samo_timed HV/IGD+ mismatch')
            admp = x.get('admissible_pareto')
            if not isinstance(admp, dict):
                raise ValueError('V7 samo_timed missing admissible_pareto')
            if cb == 0:
                if (admp.get('x') != [] or admp.get('f') != [] or x.get('admissible_pareto_size') != 0
                        or x.get('admissible_hv') is not None or x.get('admissible_igd_plus') is not None):
                    raise ValueError('V7 samo_timed expected empty front & null metrics when completed_before_deadline == 0')
            else:
                pts_adm = _verify_front(bm, 2, admp.get('x'), admp.get('f'), cb)
                if x.get('admissible_pareto_size') != len(pts_adm):
                    raise ValueError('V7 samo_timed admissible_pareto_size mismatch')
                _verify_front_dominated_by(pts_adm, pts_all, 2, 'samo_timed admissible_pareto')
                adm_pairs = {(tuple(vx), tuple(vf)) for vx, vf in zip(admp['x'], admp['f'])}
                all_pairs = {(tuple(vx), tuple(vf)) for vx, vf in zip(ap['x'], ap['f'])}
                if ca == 0 and adm_pairs != all_pairs:
                    raise ValueError('V7 samo_timed admissible_pareto must equal all_pareto when completed_after_deadline == 0')
                if len(all_pairs - adm_pairs) > ca:
                    raise ValueError('V7 samo_timed all_pareto has more non-admissible points than completed_after_deadline')
                v_ahv = hv2d(pts_adm, ref_pt[0], ref_pt[1])
                v_aigd = igd_plus(pts_adm, tf200_c[bm])
                if v_ahv > vahv + 1e-8 or v_aigd < vaigd - 1e-8:
                    raise ValueError('V7 samo_timed admissible front dominates post-return all_pareto')
                if (not finite_num(x.get('admissible_hv')) or not finite_num(x.get('admissible_igd_plus'))
                        or not near(float(x['admissible_hv']), v_ahv, rtol=1e-6, atol=1e-8)
                        or not near(float(x['admissible_igd_plus']), v_aigd, rtol=1e-6, atol=1e-8)):
                    raise ValueError('V7 samo_timed admissible HV/IGD+ mismatch')
                adm_hvs.append(v_ahv); adm_igds.append(v_aigd)
            ahvs.append(vahv); aigds.append(vaigd); ovs.append(float(x['overshoot_ms'])); evs.append(float(ev_n))
            cbs.append(float(cb)); sas.append(int(sa))
        if (r.get('admissible_runs') != len(adm_hvs)
                or r.get('total_started_after_deadline') != sum(sas)
                or not near(float(r['mean_completed_before_deadline']), statistics.mean(cbs))
                or not near(float(r['mean_evaluations']), statistics.mean(evs))
                or not near(float(r['mean_all_eval_hv']), statistics.mean(ahvs))
                or not near(float(r['mean_all_eval_igd_plus']), statistics.mean(aigds))
                or not near(float(r['mean_overshoot_ms']), statistics.mean(ovs))
                or not near(float(r['max_overshoot_ms']), max(ovs))):
            raise ValueError('V7 samo_timed aggregates mismatch')
        if adm_hvs:
            if (not finite_num(r.get('mean_admissible_hv')) or not finite_num(r.get('mean_admissible_igd_plus'))
                    or not near(float(r['mean_admissible_hv']), statistics.mean(adm_hvs))
                    or not near(float(r['mean_admissible_igd_plus']), statistics.mean(adm_igds))):
                raise ValueError('V7 samo_timed admissible aggregates mismatch')
        else:
            if r.get('mean_admissible_hv') is not None or r.get('mean_admissible_igd_plus') is not None:
                raise ValueError('V7 samo_timed expected null admissible aggregates when admissible_runs == 0')

    # Section 3c: 3-objective DTLZ2 (E04)
    r3s = res.get('samo_3obj')
    if not isinstance(r3s, list) or [r.get('solver') for r in r3s] != V7_MANIFEST['samo_3obj_solvers']:
        raise ValueError('V7 samo_3obj manifest mismatch')
    tf3 = true_pareto_front('dtlz2_3obj', 210)
    ev3 = V7_MANIFEST['samo_3obj_evals']
    for r in r3s:
        if r.get('benchmark') != 'dtlz2_3obj' or r.get('m_obj') != 3 or r.get('evals') != ev3:
            raise ValueError('V7 samo_3obj header mismatch')
        runs = r.get('runs')
        if not isinstance(runs, list) or [x.get('seed') for x in runs] != V7_MANIFEST['samo_seeds']:
            raise ValueError('V7 samo_3obj seeds mismatch')
        max_pop3 = min(ev3, V7_MANIFEST['samo_subproblems']) if r['solver'] in mo_solvers else ev3
        igds, aigds, walls3 = [], [], []
        for x in runs:
            if (x.get('mode') != 'samo' or x.get('benchmark') != 'dtlz2_3obj' or x.get('m_obj') != 3
                    or x.get('solver') != r['solver'] or x.get('evals') != ev3
                    or x.get('evaluations') != ev3 or x.get('real_eval_calls') != ev3 or x.get('loop_allocations') != 0):
                raise ValueError('V7 samo_3obj nested run mismatch')
            if (not nonneg_int(x.get('recorded_evaluations')) or not nonneg_int(x.get('recording_capacity'))
                    or not isinstance(x.get('recording_truncated'), bool) or x['recording_truncated'] is not False
                    or x['recorded_evaluations'] != x['real_eval_calls']
                    or x['recorded_evaluations'] > x['recording_capacity']):
                raise ValueError('V7 samo_3obj recording truncation/count mismatch')
            sq = x.get('surrogate_queries')
            if not nonneg_int(sq):
                raise ValueError('V7 samo_3obj invalid surrogate_queries')
            if r['solver'] == 'sa-moead':
                if sq <= 0:
                    raise ValueError('V7 samo_3obj sa-moead must report surrogate_queries > 0')
            else:
                if sq != 0:
                    raise ValueError('V7 samo_3obj non-surrogate solver must report surrogate_queries == 0')
            for tk in ('build_ms', 'search_ms', 'eval_ms', 'front_extract_ms', 'wall_ms'):
                if not (finite_num(x.get(tk)) and float(x[tk]) >= 0.0):
                    raise ValueError(f'V7 samo_3obj invalid timing {tk}')
            if float(x['wall_ms']) <= 0.0:
                raise ValueError('V7 samo_3obj invalid wall_ms')
            if float(x['eval_ms']) > float(x['search_ms']) * 1.05 + 0.5:
                raise ValueError('V7 samo_3obj eval_ms exceeds search_ms')
            sum3 = float(x['build_ms']) + float(x['search_ms']) + float(x['front_extract_ms'])
            if sum3 > float(x['wall_ms']) * 1.05 + 0.5 or sum3 < float(x['wall_ms']) * 0.90 - 0.5:
                raise ValueError('V7 samo_3obj timing decomposition inconsistent with wall_ms')
            pts_pop = _verify_front('dtlz2_3obj', 3, x.get('pareto_x'), x.get('pareto_f'), max_pop3)
            if x.get('pareto_size') != len(pts_pop):
                raise ValueError('V7 samo_3obj pareto_size mismatch')
            ap = x.get('all_pareto')
            if not isinstance(ap, dict):
                raise ValueError('V7 samo_3obj missing all_pareto')
            pts_all = _verify_front('dtlz2_3obj', 3, ap.get('x'), ap.get('f'), ev3)
            if x.get('all_pareto_size') != len(pts_all):
                raise ValueError('V7 samo_3obj all_pareto_size mismatch')
            _verify_front_dominated_by(pts_pop, pts_all, 3, 'samo_3obj pareto_f')
            vi = igd_plus(pts_pop, tf3)
            vai = igd_plus(pts_all, tf3)
            if not near(float(x['igd_plus']), vi, rtol=1e-6, atol=1e-8) or not near(float(x['all_eval_igd_plus']), vai, rtol=1e-6, atol=1e-8):
                raise ValueError('V7 samo_3obj IGD+ mismatch')
            igds.append(vi); aigds.append(vai); walls3.append(float(x['wall_ms']))
        if (not near(float(r['mean_igd_plus']), statistics.mean(igds))
                or not near(float(r['mean_all_eval_igd_plus']), statistics.mean(aigds))
                or not near(float(r['mean_wall_ms']), statistics.mean(walls3))):
            raise ValueError('V7 samo_3obj aggregates mismatch')


def verify_v7(repo: Path) -> Dict[str, Any]:
    rp = repo / 'benchmarks/v7/results.json'
    if not rp.exists():
        raise ValueError(f'missing {rp}')
    res = json.loads(rp.read_text())
    prov = _check_provenance(repo, res)
    _check_constrained(res)
    _check_batch(res)
    _check_samo(res)
    return {
        'status': 'ok',
        'sources_digest': prov['sources_digest'],
        'headers_digest': prov['headers_digest'],
        'binary_sha256': prov['binary_sha256'],
        'constrained_rows': len(res['constrained']),
        'batch_speedup_rows': len(res['batch_speedup']),
        'batch_eff_rows': len(res['batch_efficiency']),
        'samo_rows': len(res['samo']),
        'samo_timed_rows': len(res['samo_timed']),
        'samo_3obj_rows': len(res['samo_3obj']),
    }


def fmt_opt(v: Any, spec: str = '.4f') -> str:
    if v is None:
        return 'N/A'
    return format(float(v), spec)


def render_report(repo: Path) -> str:
    res = json.loads((repo / 'benchmarks/v7/results.json').read_text())
    prov = res['provenance']
    L = [
        '# Libga V7 — Constrained, Parallel Batch-BO & Surrogate-Assisted Multi-Objective Qualification Report',
        '',
        'This report verifies the three major algorithmic extensions introduced in Libga V7:',
        '1. **Constrained black-box optimization (`g_k(x) <= 0`)**: `ConstrainedBayesOpt` (SCBO / constrained TuRBO-1 with rank-warped objective GP + scale-invariant `bilog_standardized` constraint GPs + underflow-safe `log_prob_leq()` + constant-plateau escape) and `ConstrainedLShade` (Deb feasibility rule with overflow-free canonical violation ordering), benchmarked against `cbo-nobilog` (ablation), static-penalty `LShade` (`1e2`, `1e4`, `1e6`), and feasible-selecting random search.',
        '2. **Parallel `q`-Batch Bayesian Optimization (`BatchBayesOpt`)**: Ask/Tell lifecycle protocol with explicit mode isolation & cancellation, approximate kernel-correlation variance deflation (with direct `q=4` no-diversity ablation), zero hot-loop allocations in `run()`, wave-level timed cooperative deadlines, lossless parallel exception recovery, and **bit-for-bit trajectory parity** across thread counts (`eval_set_fp` verified across all 64 evaluated points).',
        '3. **Surrogate-Assisted Multi-Objective Optimization (`SurrogateMoeaD` / SA-MOEA/D)**: scale-invariant ideal/nadir-normalized MOEA/D Tchebycheff decomposition paired with $M$ standardized `RankGpModel` surrogates, full screening ablation (`sa-moead` vs `sa-moead-rand` vs `sa-moead-p1` vs `moead` vs `random`), comparable all-evaluated & population-final fronts, direct equal-wall-clock break-even validation, and 3-objective `DTLZ2`.',
        '',
        '> Every objective, constraint, feasibility flag, independent call count, evaluated-point multiset fingerprint, 2D Hypervolume (`HV`), and discretized `IGD+` figure is independently verified in pure Python from [`benchmarks/v7/results.json`](../benchmarks/v7/results.json) under `python3 -O`. Note that `IGD+` is computed against finite reference fronts (200 points + 2,000-point stability check on 2D; 210-point simplex lattice on 3D `DTLZ2`).',
        '',
        '## Provenance',
        '',
        f'- **Sources digest**: `{prov["sources_digest"]}`',
        f'- **Headers digest**: `{prov["headers_digest"]}`',
        f'- **Qualification binary SHA-256 (`v7_qual`)**: `{prov["binary_sha256"]}`',
        f'- **Compiler**: `{prov["compiler"]}` (`{prov["compiler_version"]}`)',
        f'- **Compile flags**: `{prov["compile_flags"]}`',
        f'- **Host platform**: `{prov["platform"]}` ({prov["cpu_count"]} logical CPUs)',
        '',
        '---',
        '',
        '## 1. Constrained Black-Box Optimization (120 Real Evaluations × 5 Seeds)',
        '',
        'Formulations (`g_k(x) <= 0` feasible, 0 hot-loop allocations, independent `real_eval_calls == 120` verified):',
        '- **Spring (3D / 4c)**: Belegundu/Coello continuous design (`d in [0.05, 2.0]`, `D in [0.25, 1.3]`, `N in [2, 15]`, physical pole guard `D <= d + 1e-9`; opt `~0.012665`).',
        '- **Pressure Vessel (4D / 4c, continuous relaxation)**: Sandgren/Coello continuous variables (`Ts, Th in [0.0625, 6.1875]`, `R, L in [10, 200]`; continuous opt `~5885.33`, distinct from the discrete `0.0625`-step thickness variant).',
        '- **Welded Beam (4D / 7c)**: Coello 2000 7-constraint structural design (opt `~1.7249`).',
        '- **CEC G08 (2D / 2c)**: multimodal nonlinear benchmark on `[0.001, 10]^2` (~0.86% feasible island; opt `~-0.0958`).',
        '',
        '> `Feasible` counts seeds whose final incumbent satisfies `g_k(x) <= 0`; `First Feas Eval` is the mean first evaluation index where any feasible point was visited (across seeds that visited one — hence an under-penalized static solver like `lshade-pen-1e2/1e4` on `vessel` can visit a feasible point early yet finish at an infeasible incumbent).',
        '',
        '| Benchmark | Solver | Feasible | First Feas Eval | Feasible Mean | Feasible Median | Feasible Best | Min Infeas Viol | Wall (ms) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in res['constrained']:
        spec = '.5f' if r['benchmark'] in ('spring', 'g08') else '.2f' if r['benchmark'] == 'vessel' else '.4f'
        L.append(
            f'| `{r["benchmark"]}` | `{r["solver"]}` | {r["feasible_runs"]}/5 | '
            f'{fmt_opt(r["mean_first_feasible_eval"], ".1f")} | '
            f'{fmt_opt(r["feasible_mean_score"], spec)} | {fmt_opt(r["feasible_median_score"], spec)} | '
            f'{fmt_opt(r["feasible_best_score"], spec)} | {fmt_opt(r["infeasible_min_violation"], ".3g")} | '
            f'{r["mean_wall_ms"]:.2f} |'
        )

    L += [
        '',
        '---',
        '',
        '## 2. Parallel `q`-Batch Bayesian Optimization (`BatchBayesOpt`)',
        '',
        '### 2a. Constant-`q` Parallel Speedup & Evaluated-Multiset Parity (64 Evals × 6 ms Calibrated `Hartmann6`, 3 Seeds)',
        '',
        f'All **{len(res["batch_thread_parity"])}/{len(res["batch_thread_parity"])}** parallel `(q, threads > 1)` vs `(q, threads=1)` seed pairs match **bit-for-bit** on `best_score`, `best_x`, `real_eval_calls`, `batches_completed`, `surrogate_queries`, AND the exact 64-point evaluated multiset fingerprint `eval_set_fp` (exact ordered commit trajectory parity is verified independently in `audit_v7_r1()`, R2-E01).',
        '',
        '| `q` | Threads | Median Wall (ms) | IQR (ms) | Speedup (same `q`) | Parallel Eff. | Speedup vs `q=1` | Mean `Hartmann6` |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in res['batch_speedup']:
        L.append(
            f'| {r["q"]} | {r["threads"]} | {r["median_wall_ms"]:.1f} | {r["iqr_wall_ms"]:.1f} | '
            f'**{r["speedup_same_q"]:.2f}×** | {r["parallel_efficiency"] * 100.0:.1f}% | '
            f'{r["speedup_vs_q1"]:.2f}× | {r["mean_best_score"]:.4f} |'
        )

    L += [
        '',
        '### 2b. Batch Sample Efficiency & Kernel-Correlation Diversity Ablation (120 Real Evals × 5 Seeds, 0 Allocs)',
        '',
        '| Benchmark | `q=1` Mean (Med) | `q=2` Mean (Med) | `q=4` Mean (Med) | `q=4-nodiv` (ablation) | `q=8` Mean (Med) |',
        '|---|---|---|---|---|---|',
    ]
    eff_map = {(r['benchmark'], r['variant']): r for r in res['batch_efficiency']}
    for bm in V7_MANIFEST['batch_eff_benchmarks']:
        spec = '.4f' if bm in ('hartmann6', 'oscillator8') else '.2f'
        cells = []
        for label, _, _ in V7_MANIFEST['batch_eff_variants']:
            rr = eff_map[(bm, label)]
            cells.append(f'{format(rr["mean_score"], spec)} ({format(rr["median_score"], spec)})')
        L.append(f'| `{bm}` | ' + ' | '.join(cells) + ' |')

    L += [
        '',
        '---',
        '',
        '## 3. Surrogate-Assisted Multi-Objective Optimization (`SurrogateMoeaD`)',
        '',
        '### 3a. Screening Ablation & Comparable All-Evaluated vs Population-Final Fronts (10D, 5 Seeds, 0 Allocs)',
        '',
        'Every solver is compared on BOTH its **all-evaluated nondominated front** (apples-to-apples against `random`, E02) and its **population-final front**, with `IGD+` stability checked at both 200 and 2,000 reference points (F04) and decomposed search vs front-extraction timings (F06).',
        '',
        '| Benchmark | Evals | Solver | All-Eval HV | Pop-Final HV | All-Eval IGD+ (200 / 2000) | Search / Total (ms) |',
        '|---|---:|---|---:|---:|---:|---:|',
    ]
    for r in res['samo']:
        L.append(
            f'| `{r["benchmark"]}` | {r["evals"]} | `{r["solver"]}` | '
            f'{r["mean_all_eval_hv"]:.4f} | {r["mean_hv"]:.4f} | '
            f'{r["mean_all_eval_igd_plus"]:.4f} / {r["mean_all_eval_igd_plus_2000"]:.4f} | '
            f'{r["mean_search_ms"]:.2f} / {r["mean_wall_ms"]:.2f} |'
        )

    L += [
        '',
        '### 3b. Direct Search-Only Equal-Wall-Clock Break-Even (`T = 150 × eval_cost`, Strictly Deadline-Admissible Primary Front, 3 Seeds, 0 Allocs, R2-A03 / R2-E04)',
        '',
        'The timer starts after solver construction (`build_ms` reported separately; search-only break-even). Primary HV and IGD+ are computed strictly on evaluations **completed before `T`** (`admissible_pareto`, excluding any straddling evaluation); post-return HV (`all_pareto`) is reported separately.',
        '',
        '| Benchmark | Eval Cost | Budget | Solver | Compl / Total | Late Starts | Adm HV (at `T`) | Adm IGD+ (at `T`) | Post-Return HV | Mean / Max Overshoot (ms) |',
        '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in res['samo_timed']:
        L.append(
            f'| `{r["benchmark"]}` | {r["cost_us"]} µs | {r["seconds"] * 1000.0:.0f} ms | `{r["solver"]}` | '
            f'{r["mean_completed_before_deadline"]:.1f} / {r["mean_evaluations"]:.1f} | {r["total_started_after_deadline"]} | '
            f'{fmt_opt(r["mean_admissible_hv"], ".4f")} | {fmt_opt(r["mean_admissible_igd_plus"], ".4f")} | '
            f'{r["mean_all_eval_hv"]:.4f} | {r["mean_overshoot_ms"]:.2f} / {r["max_overshoot_ms"]:.2f} |'
        )

    L += [
        '',
        '### 3c. Many-Objective `M = 3` Qualification (`dtlz2_3obj`, 10D, 150 Real Evals × 5 Seeds, E04)',
        '',
        '| Solver | All-Eval IGD+ (3D, 210-pt simplex ref) | Pop-Final IGD+ | Mean Wall (ms) |',
        '|---|---:|---:|---:|',
    ]
    for r in res['samo_3obj']:
        L.append(
            f'| `{r["solver"]}` | {r["mean_all_eval_igd_plus"]:.4f} | {r["mean_igd_plus"]:.4f} | {r["mean_wall_ms"]:.2f} |'
        )

    L += [
        '',
        '## Contractual Guarantees & Limitations Documented',
        '',
        '- **Zero hot-loop allocations** verified across `ConstrainedBayesOpt`, `ConstrainedLShade`, `BatchBayesOpt::run()`, and `SurrogateMoeaD` (`M = 2..16`).',
        r'- **Approximate local diversity penalization (A05, R2-B05)**: `BatchBayesOpt` uses prior-kernel variance deflation `sqrt(max(0, 1 - k(x_c, x_r)^2))` ($O(q \cdot C \cdot d)$ multiplicative updates plus $O(q^2 \cdot C \cdot d)$ intra-batch duplicate checks), distinct from exact conditioned posterior Schur-complement recomputation (verified against a dense Cholesky oracle in `audit_v7_r1()`).',
        '- **Ask/Tell & Parallel Contracts (A01–A04, R2-A01–A04, R2-B02)**: out-of-bounds observations are rejected before mutation; internal `run()`/`run_parallel()` and external `ask()` modes cannot be mixed while a batch is active; active `ask()` batches enforce strict ordered slot identity (`0..k-1`), accurate post-deduplication LHS cursor rollback on `cancel_ask()`/partial `tell_batch()`, and consistent pure-archive idle warm-start (`tell()` == `tell_batch()`). Timed `run_parallel()` enforces cooperative wave-level deadlines (`<= min(remaining, threads)` slots reserved per check; active-wave preemption bounded by `effective_threads`); failed waves preserve valid peer results for lossless resume (including `Budget(0)` prefix drain).',
        '- **Scale-invariant multi-objective normalization (A07, E03, R2-D01–D02)**: `SurrogateMoeaD` screens via standardized GP LCB anchored at `warped_target_of(ideal_[j])` (a positive-scale-invariant GP-dispersion heuristic) and normalizes MOEA/D replacement by `(nadir_[j] - ideal_[j])` (nadir over `population U {candidate}`) with Pareto tie-breaking (verified across 200 orders of magnitude `1e-100` vs `1e100`).',
        '- **Constant-constraint plateaus (A06)**: `RankGpModel::log_prob_leq()` applies deterministic saturation (`0.0` / `-1e6`) when all transformed samples are identical; `ConstrainedBayesOpt` detects flat infeasible plateaus and switches to global space-filling latent-uncertainty exploration until feasibility or gradient variation is discovered.',
        '',
    ]
    return '\n'.join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, default=REPO)
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    repo = args.repo.resolve()
    summary = verify_v7(repo)
    if not args.check:
        md = render_report(repo)
        (repo / 'docs/REPORT-V7.md').write_text(md)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
