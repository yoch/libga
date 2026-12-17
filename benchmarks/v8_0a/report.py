#!/usr/bin/env python3
"""V8.0a causal & paired A/B qualification verifier & English Markdown report generator (V7.0.0 e8c2788 vs V8.0a)."""
import argparse
import hashlib
import json
import math
import random
import statistics
import struct
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[2]
V80A_DIR = REPO / 'benchmarks/v8_0a'

V8_0A_MANIFEST = {
    'baseline_git_sha': 'e8c2788f4c65d04e8bfe206c9b172117d28f5929',
    'baseline_headers_digest': 'd038d79b33e408b899c4587a270fa0a8a539f404c7a9dc21e5ed68407e20afee',
    'gp_ablation_cases': [
        (64, 6, 5),
        (112, 6, 5),
        (256, 6, 5),
        (512, 6, 5),
    ],
    'gp_ablation_variants': [
        'v7_hist', 'v8_compat', 'v8_simd_only', 'v8_ard_full_ctrl', 'v8_inc_scalar', 'v8_full',
        'v7_iso', 'v8_iso_inc',
    ],
    'tile_sweep_m': 256,
    'tile_sweep_d': 6,
    'tile_sweep_widths': [1, 2, 3, 4, 7, 8, 15, 16],
    'tile_sweep_reps': 5,
    'engine_cases': [
        ('bo', 'hartmann6', 160, 'min'),
        ('batch_bo', 'hartmann6', 160, 'min'),
        ('sa_lshade', 'ackley10', 200, 'min'),
        ('sa_sepcma', 'rosenbrock10', 200, 'min'),
        ('cbo', 'spring', 120, 'min'),
        ('cbo', 'beam', 140, 'min'),
        ('sa_moead', 'zdt1_6d', 160, 'max'),
    ],
    'engine_seeds': [8101, 8102, 8103, 8104, 8105],
    'ard_sweep_cases': [
        ('bo', 'aniso10', 160, [1, 4, 8, 16], [8401, 8402, 8403, 8404, 8405]),
        ('sa_sepcma', 'aniso32', 200, [1, 8, 24, 48], [8401, 8402, 8403, 8404, 8405]),
        ('sa_sepcma', 'rosenbrock10', 200, [1, 8, 24, 48], [8401, 8402, 8403, 8404, 8405]),
        ('sa_lshade', 'ackley10', 200, [1, 4, 16, 32], [8401, 8402, 8403, 8404, 8405]),
        ('cbo', 'spring', 120, [1, 2, 4, 8], [8401, 8402, 8403, 8404, 8405, 8406, 8407, 8408]),
        ('bo', 'evict_hartmann6', 120, [1, 8, 16], [8401, 8402, 8403, 8404, 8405]),
        ('batch_bo', 'hartmann6', 160, [1, 8, 16, 32], [8401, 8402, 8403, 8404, 8405]),
        ('sa_moead', 'zdt1_6d', 160, [1, 4, 8, 16], [8401, 8402, 8403, 8404, 8405]),
    ],
    'batch_div_benchmarks': [
        ('hartmann6', 120),
        ('oscillator8', 140),
        ('ackley10', 140),
        ('rosenbrock10', 140),
    ],
    'batch_div_qs': [2, 4, 8, 16],
    'batch_div_modes': ['prior_kernel', 'posterior_schur', 'none'],
    'batch_div_seeds': list(range(8201, 8221)),
    'batch_tiebreak_benchmarks': [('hartmann6', 120), ('rosenbrock10', 140)],
    'batch_tiebreak_qs': [4, 8],
    'batch_tiebreak_seeds': list(range(8251, 8261)),
    'plateau_cases': [
        ('mixed_plateau_2d', 60),
        ('mixed_plateau_4d', 60),
    ],
    'plateau_adversarial_cases': [
        ('disjoint_2pockets', 60),
        ('misleading_cons', 60),
        ('correlated_cons', 60),
        ('impossible_cons', 40),
    ],
    'plateau_seeds': list(range(8301, 8311)),
    'timed_react_cases': [
        ('bo_m', [64, 256, 512, 1024], [1.0, 5.0]),
        ('cbo_k', [1, 8, 32], [1.0, 5.0]),
        ('samo_m', [2, 4, 8, 12], [1.0, 5.0]),
        ('batch_q', [4, 32, 128], [1.0, 5.0]),
    ],
    'timed_react_schur_qs': [4, 32, 128],
    'timed_react_seeds': [8501, 8502, 8503],
    'warm_screen_cases': [
        ('bo_m', 256, 1.0),
        ('bo_m', 512, 1.0),
        ('bo_m', 1024, 1.0),
        ('bo_m', 2048, 0.1),
        ('bo_m', 2048, 1.0),
        ('cbo_k', 8, 1.0),
        ('cbo_k', 32, 1.0),
        ('cbo_k', 64, 0.1),
        ('cbo_k', 64, 1.0),
        ('samo_m', 4, 1.0),
        ('samo_m', 12, 1.0),
        ('samo_m', 16, 0.1),
        ('samo_m', 16, 1.0),
        ('batch_q', 32, 1.0),
        ('batch_q', 128, 1.0),
        ('batch_q', 256, 0.1),
        ('batch_q', 256, 1.0),
    ],
    'warm_screen_schur_cases': [
        (32, 1.0),
        (128, 1.0),
        (256, 0.1),
        (256, 1.0),
        (256, 5.0),
    ],
    'warm_screen_seeds': [8551, 8552, 8553],
    'wallclock_cases': [
        ('bo', 'hartmann6', 'min'),
        ('cbo', 'spring', 'min'),
        ('sa_moead', 'zdt1_6d', 'max'),
    ],
    'wallclock_budgets_ms': [5.0, 15.0, 50.0],
    'wallclock_delays_us': [0, 100],
    'wallclock_seeds': [8601, 8602, 8603, 8604, 8605],
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def is_hex64(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 64 and all(c in '0123456789abcdef' for c in s)


def is_hex40(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 40 and all(c in '0123456789abcdef' for c in s)


def nonneg_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def finite_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def near(a: float, b: float, rtol: float = 1e-6, atol: float = 1e-9) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= max(atol, rtol * max(abs(a), abs(b)))


def is_hex16(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 16 and all(c in '0123456789abcdef' for c in s)


def double_ulp_dist(a: float, b: float) -> int:
    fa, fb = float(a), float(b)
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return (1 << 63) - 1
    if fa == 0.0:
        fa = 0.0
    if fb == 0.0:
        fb = 0.0
    ia = struct.unpack('<Q', struct.pack('<d', fa))[0]
    ib = struct.unpack('<Q', struct.pack('<d', fb))[0]
    oa = ((1 << 64) - ia) if (ia & (1 << 63)) else (ia | (1 << 63))
    ob = ((1 << 64) - ib) if (ib & (1 << 63)) else (ib | (1 << 63))
    return abs(oa - ob)


def fnv1a_double_bits_py(vecs: List[List[float]]) -> str:
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for vec in vecs:
        for x in vec:
            fx = float(x)
            if fx == 0.0:
                fx = 0.0  # canonicalize -0.0 to +0.0 for exact JSON round-trip parity (R2-B02)
            raw = struct.pack('<d', fx)
            for b in raw:
                h ^= b
                h = (h * 1099511628211) & mask
    return f'{h:016x}'


def compare_probe_series(mu_a: List[float], var_a: List[float],
                         mu_b: List[float], var_b: List[float]) -> Dict[str, Any]:
    if not (len(mu_a) == len(mu_b) == len(var_a) == len(var_b) and len(mu_a) > 0):
        raise ValueError('probe series length mismatch')
    max_abs_mu = 0.0
    max_abs_var = 0.0
    max_rel = 0.0
    max_ulp = 0
    for a, b in zip(mu_a, mu_b):
        d = abs(a - b)
        max_abs_mu = max(max_abs_mu, d)
        max_rel = max(max_rel, d / max(1e-12, abs(a), abs(b)))
        max_ulp = max(max_ulp, double_ulp_dist(a, b))
    for a, b in zip(var_a, var_b):
        d = abs(a - b)
        max_abs_var = max(max_abs_var, d)
        max_rel = max(max_rel, d / max(1e-12, abs(a), abs(b)))
        max_ulp = max(max_ulp, double_ulp_dist(a, b))
    return {
        'max_abs_mu_diff': max_abs_mu,
        'max_abs_var_diff': max_abs_var,
        'max_rel_diff': max_rel,
        'max_ulp_diff': max_ulp,
    }


# =========================================================================
# Independent Pure-Python Mathematical Oracles (F02)
# =========================================================================

def _check_box(x: Any, lo: List[float], hi: List[float], ctx: str) -> List[float]:
    if not isinstance(x, list) or len(x) != len(lo):
        raise ValueError(f'{ctx}: witness dimension mismatch')
    out = []
    for i, v in enumerate(x):
        if not finite_num(v):
            raise ValueError(f'{ctx}: nonfinite coordinate at {i}')
        fv = float(v)
        if fv < lo[i] - 1e-12 or fv > hi[i] + 1e-12:
            raise ValueError(f'{ctx}: coordinate {i}={fv} outside [{lo[i]}, {hi[i]}]')
        out.append(fv)
    return out


def oracle_single(bench: str, x_raw: Any, ctx: str) -> float:
    if bench in ('hartmann6', 'evict_hartmann6'):
        x = _check_box(x_raw, [0.0] * 6, [1.0] * 6, ctx)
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
        outer = 0.0
        for i in range(4):
            inner = sum(-A[i][j] * (x[j] - P[i][j]) ** 2 for j in range(6))
            outer -= alpha[i] * math.exp(inner)
        return outer
    if bench == 'oscillator8':
        x = _check_box(x_raw, [-3.0] * 8, [3.0] * 8, ctx)
        tgt = [0.7, -1.1, 0.4, 1.5, -0.8, 0.2, -1.3, 0.9]
        s = sum((x[i] - tgt[i]) ** 2 + 0.35 * (1.0 - math.cos(3.0 * (x[i] - tgt[i]))) for i in range(8))
        for i in range(7):
            c = (x[i] - tgt[i]) * (x[i + 1] - tgt[i + 1])
            s += 0.2 * c * c
        return s
    if bench == 'ackley10':
        x = _check_box(x_raw, [-5.0] * 10, [5.0] * 10, ctx)
        two_pi = 6.28318530717958647692
        s1 = sum((v - 0.37) ** 2 for v in x)
        s2 = sum(math.cos(two_pi * (v - 0.37)) for v in x)
        return -20.0 * math.exp(-0.2 * math.sqrt(s1 / 10.0)) - math.exp(s2 / 10.0) + 20.0 + math.exp(1.0)
    if bench == 'rosenbrock10':
        x = _check_box(x_raw, [-2.5] * 10, [2.5] * 10, ctx)
        return sum(100.0 * (x[i + 1] - x[i] * x[i]) ** 2 + (1.0 - x[i]) ** 2 for i in range(9))
    if bench in ('aniso10', 'aniso32'):
        dim = 10 if bench == 'aniso10' else 32
        x = _check_box(x_raw, [-2.0] * dim, [2.0] * dim, ctx)
        denom = float(dim - 1)
        return sum((10.0 ** (4.0 * i / denom)) * (x[i] - 0.37) ** 2 for i in range(dim))
    raise ValueError(f'{ctx}: unknown single-objective benchmark {bench}')


def oracle_constrained(bench: str, x_raw: Any, ctx: str) -> Tuple[float, List[float], float, bool]:
    if bench == 'spring':
        x = _check_box(x_raw, [0.05, 0.25, 2.0], [2.0, 1.3, 15.0], ctx)
        d, D, N = x
        d2, d3, d4, D2, D3 = d * d, d ** 3, d ** 4, D * D, D ** 3
        g = [
            1.0 - (D3 * N) / (71785.0 * d4),
            (1e6 + (d - D)) if D <= d + 1e-9 else ((4.0 * D2 - d * D) / (12566.0 * (D * d3 - d4)) + 1.0 / (5108.0 * d2) - 1.0),
            1.0 - (140.45 * d) / (D2 * N),
            (d + D) / 1.5 - 1.0,
        ]
        obj = (N + 2.0) * D * d2
    elif bench == 'beam':
        x = _check_box(x_raw, [0.1, 0.1, 0.1, 0.1], [2.0, 10.0, 10.0, 2.0], ctx)
        h, l, t, b = x
        P, L, E, G = 6000.0, 14.0, 30e6, 12e6
        tau1 = P / (math.sqrt(2.0) * h * l)
        M = P * (L + 0.5 * l)
        R = math.sqrt(0.25 * l * l + 0.25 * (h + t) * (h + t))
        J = 2.0 * (math.sqrt(2.0) * h * l * (l * l / 12.0 + 0.25 * (h + t) * (h + t)))
        tau2 = M * R / J
        tau = math.sqrt(tau1 * tau1 + 2.0 * tau1 * tau2 * (l / (2.0 * R)) + tau2 * tau2)
        sigma = 6.0 * P * L / (b * t * t)
        delta = 4.0 * P * (L ** 3) / (E * (t ** 3) * b)
        Pc = (4.013 * E * math.sqrt((t * t * (b ** 6)) / 36.0) / (L * L)) * (1.0 - (t / (2.0 * L)) * math.sqrt(E / (4.0 * G)))
        g = [tau - 13600.0, sigma - 30000.0, h - b, delta - 0.25, P - Pc]
        obj = 1.10471 * h * h * l + 0.04811 * t * b * (14.0 + l)
    elif bench == 'mixed_plateau_2d':
        x = _check_box(x_raw, [0.0, 0.0], [1.0, 1.0], ctx)
        in_p = (0.04 <= x[0] <= 0.22 and 0.04 <= x[1] <= 0.22)
        g = [-1.0 if in_p else 1.0, x[0] - 0.28]
        obj = (x[0] - 0.13) ** 2 + (x[1] - 0.13) ** 2
    elif bench == 'mixed_plateau_4d':
        x = _check_box(x_raw, [0.0] * 4, [1.0] * 4, ctx)
        in_p = (0.02 <= x[0] <= 0.34 and 0.02 <= x[1] <= 0.34 and 0.10 <= x[2] <= 0.65 and 0.10 <= x[3] <= 0.65)
        g = [-1.0 if in_p else 1.0, x[0] - 0.36, x[1] - 0.36]
        obj = sum((x[i] - 0.2) ** 2 for i in range(4))
    elif bench == 'disjoint_2pockets':
        x = _check_box(x_raw, [0.0, 0.0], [1.0, 1.0], ctx)
        p1 = (0.04 <= x[0] <= 0.20 and 0.04 <= x[1] <= 0.20)
        p2 = (0.80 <= x[0] <= 0.96 and 0.80 <= x[1] <= 0.96)
        g = [-1.0 if (p1 or p2) else 1.0, -math.cos(6.28318530717958647692 * x[0]) + 0.15]
        obj = (x[0] - 0.88) ** 2 + (x[1] - 0.88) ** 2
    elif bench == 'misleading_cons':
        x = _check_box(x_raw, [0.0, 0.0], [1.0, 1.0], ctx)
        in_p = (0.02 <= x[0] <= 0.14 and 0.35 <= x[1] <= 0.65)
        g = [-1.0 if in_p else 1.0, (x[0] - 0.15) * (0.55 - x[0])]
        obj = (x[0] - 0.08) ** 2 + (x[1] - 0.50) ** 2
    elif bench == 'correlated_cons':
        x = _check_box(x_raw, [0.0] * 3, [1.0] * 3, ctx)
        in_p = (0.05 <= x[0] <= 0.30 and 0.05 <= x[1] <= 0.30 and 0.20 <= x[2] <= 0.60)
        g = [-1.0 if in_p else 1.0, x[0] + 0.9 * x[1] - 0.60, 0.9 * x[0] + x[1] - 0.60]
        obj = (x[0] - 0.15) ** 2 + (x[1] - 0.15) ** 2 + (x[2] - 0.4) ** 2
    elif bench == 'impossible_cons':
        x = _check_box(x_raw, [0.0, 0.0], [1.0, 1.0], ctx)
        g = [1.0, x[0] - 0.5]
        obj = x[0] * x[0] + x[1] * x[1]
    else:
        raise ValueError(f'{ctx}: unknown constrained benchmark {bench}')
    viol = sum(v for v in g if v > 0.0)
    return obj, g, viol, (viol == 0.0)


def oracle_zdt1_6d(x_raw: Any, ctx: str) -> Tuple[float, float]:
    x = _check_box(x_raw, [0.0] * 6, [1.0] * 6, ctx)
    g = 1.0 + 9.0 * sum(x[1:]) / 5.0
    return x[0], g * (1.0 - math.sqrt(x[0] / g))


def hypervolume_2d(pts: List[Tuple[float, float]], ref0: float = 1.1, ref1: float = 1.1) -> float:
    filt = sorted((p for p in pts if p[0] < ref0 and p[1] < ref1), key=lambda t: (t[0], t[1]))
    hv = 0.0
    best_y = ref1
    for fx, fy in filt:
        if fy < best_y:
            hv += (ref0 - fx) * (best_y - fy)
            best_y = fy
    return hv


def verify_zdt1_pareto_front(px: Any, pf: Any, exp_hv: Optional[float], ctx: str) -> float:
    if not isinstance(px, list) or not isinstance(pf, list) or len(px) != len(pf):
        raise ValueError(f'{ctx}: pareto_x/pareto_f shape mismatch')
    if len(px) == 0:
        if exp_hv is not None:
            raise ValueError(f'{ctx}: empty Pareto front has non-null HV')
        return 0.0
    pts: List[Tuple[float, float]] = []
    for i, (xv, fv) in enumerate(zip(px, pf)):
        if not isinstance(fv, list) or len(fv) != 2 or not all(finite_num(v) for v in fv):
            raise ValueError(f'{ctx}: invalid pareto_f[{i}]')
        f0, f1 = oracle_zdt1_6d(xv, f'{ctx}[{i}]')
        if not (near(f0, float(fv[0]), rtol=1e-7, atol=1e-9) and near(f1, float(fv[1]), rtol=1e-7, atol=1e-9)):
            raise ValueError(f'{ctx}: pareto_f[{i}] disagrees with ZDT1 oracle')
        pts.append((f0, f1))
    # Verify mutual non-dominance
    for i in range(len(pts)):
        for j in range(len(pts)):
            if i == j:
                continue
            if pts[j][0] <= pts[i][0] and pts[j][1] <= pts[i][1] and (pts[j][0] < pts[i][0] or pts[j][1] < pts[i][1]):
                raise ValueError(f'{ctx}: dominated point {i} by {j} in Pareto front')
    hv = hypervolume_2d(pts, 1.1, 1.1)
    if exp_hv is None or not near(hv, float(exp_hv), rtol=1e-7, atol=1e-9):
        raise ValueError(f'{ctx}: HV mismatch (reported {exp_hv}, oracle {hv})')
    return hv


def compute_paired_bootstrap_stats(schur_scores: List[float], prior_scores: List[float], key_str: str) -> Dict[str, Any]:
    n = len(schur_scores)
    if n == 0 or n != len(prior_scores):
        raise ValueError(f'paired bootstrap length mismatch on {key_str}')
    qs = statistics.quantiles(prior_scores, n=4) if n >= 4 else [min(prior_scores), statistics.median(prior_scores), max(prior_scores)]
    iqr = max(float(qs[2] - qs[0]), 1e-12)
    diffs = [(s - p) / iqr for s, p in zip(schur_scores, prior_scores)]
    seed_val = int(hashlib.sha256(f'v8_0a_boot:{key_str}'.encode()).hexdigest()[:12], 16)
    rng = random.Random(seed_val)
    means = []
    for _ in range(2000):
        tot = 0.0
        for _ in range(n):
            tot += diffs[rng.randrange(n)]
        means.append(tot / n)
    means.sort()
    return {
        'prior_iqr_scale': iqr,
        'norm_paired_diff_mean': float(statistics.mean(diffs)),
        'norm_paired_diff_median': float(statistics.median(diffs)),
        'norm_paired_diff_ci95': [float(means[50]), float(means[1949])],
        'severe_regression_rate': float(sum(1 for d in diffs if d > 0.25) / n),
    }


def compute_v8_0a_provenance_maps(repo: Path) -> Dict[str, Any]:
    hdrs = {}
    for p in sorted((repo / 'include').rglob('*.hpp')):
        hdrs[p.relative_to(repo).as_posix()] = sha256_file(p)
    scripts = {}
    for name in ('qual.cpp', 'eval.py', 'report.py'):
        p = repo / 'benchmarks/v8_0a' / name
        if not p.exists():
            raise ValueError(f'missing V8.0a script: {p}')
        scripts[p.relative_to(repo).as_posix()] = sha256_file(p)
    h_dig = hashlib.sha256('\n'.join(f'{k}:{v}' for k, v in sorted(hdrs.items())).encode()).hexdigest()
    s_dig = hashlib.sha256('\n'.join(f'{k}:{v}' for k, v in sorted(scripts.items())).encode()).hexdigest()
    src_dig = hashlib.sha256(f'headers:{h_dig}\nv8_0a_scripts:{s_dig}\n'.encode()).hexdigest()
    return {
        'headers_sha256': hdrs,
        'headers_digest': h_dig,
        'v8_0a_scripts_sha256': scripts,
        'v8_0a_scripts_digest': s_dig,
        'sources_digest': src_dig,
    }


def _verify_baseline_git_ref(repo: Path, prov: Dict[str, Any]) -> None:
    sha = V8_0A_MANIFEST['baseline_git_sha']
    lst = subprocess.run(
        ['git', '-C', str(repo), 'ls-tree', '-r', '--name-only', sha, 'include'],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    hdr_paths = sorted(p for p in lst if p.endswith('.hpp'))
    if not hdr_paths:
        raise ValueError(f'git ref {sha} contains no include/*.hpp files')
    git_hdrs = {}
    for rel in hdr_paths:
        blob = subprocess.run(['git', '-C', str(repo), 'show', f'{sha}:{rel}'], capture_output=True, check=True).stdout
        git_hdrs[rel] = hashlib.sha256(blob).hexdigest()
    git_dig = hashlib.sha256('\n'.join(f'{k}:{v}' for k, v in sorted(git_hdrs.items())).encode()).hexdigest()
    if git_dig != V8_0A_MANIFEST['baseline_headers_digest'] or git_hdrs != prov['baseline_headers_sha256']:
        raise ValueError(f'V8.0a baseline_headers_digest mismatch vs git commit {sha} ({git_dig})')


def _check_provenance(repo: Path, res: Dict[str, Any], verify_git_ref: bool = False) -> Dict[str, Any]:
    prov = res.get('provenance')
    if not isinstance(prov, dict):
        raise ValueError('missing V8.0a provenance')
    if prov.get('baseline_git_sha') != V8_0A_MANIFEST['baseline_git_sha'] or not is_hex40(prov.get('baseline_git_sha')):
        raise ValueError(f'V8.0a baseline_git_sha mismatch: {prov.get("baseline_git_sha")}')
    base_hdrs = prov.get('baseline_headers_sha256')
    if not isinstance(base_hdrs, dict) or not base_hdrs:
        raise ValueError('V8.0a missing baseline_headers_sha256')
    recomp_base_dig = hashlib.sha256('\n'.join(f'{k}:{v}' for k, v in sorted(base_hdrs.items())).encode()).hexdigest()
    if (prov.get('baseline_headers_digest') != V8_0A_MANIFEST['baseline_headers_digest']
            or recomp_base_dig != V8_0A_MANIFEST['baseline_headers_digest']):
        raise ValueError('V8.0a baseline_headers_digest mismatch vs pinned V7.0.0 e8c2788 headers')
    if verify_git_ref:
        _verify_baseline_git_ref(repo, prov)
    cur = compute_v8_0a_provenance_maps(repo)
    if prov['baseline_headers_digest'] == cur['headers_digest']:
        raise ValueError('V8.0a baseline_headers_digest identical to optimized headers_digest')
    if prov.get('headers_sha256') != cur['headers_sha256']:
        raise ValueError('V8.0a provenance headers_sha256 stale vs repo include/')
    if prov.get('v8_0a_scripts_sha256') != cur['v8_0a_scripts_sha256']:
        raise ValueError('V8.0a provenance v8_0a_scripts_sha256 stale vs repo benchmarks/v8_0a/')
    if prov.get('headers_digest') != cur['headers_digest'] or prov.get('sources_digest') != cur['sources_digest']:
        raise ValueError('V8.0a provenance digests mismatch')
    bins = prov.get('binaries_sha256')
    if not isinstance(bins, dict):
        raise ValueError('missing binaries_sha256 in V8.0a provenance')
    for k in ('base_qual', 'opt_qual'):
        if not is_hex64(bins.get(k)):
            raise ValueError(f'invalid V8.0a binary sha256 for {k}')
    if bins['base_qual'] == bins['opt_qual']:
        raise ValueError('V8.0a base_qual and opt_qual SHA-256 identical: baseline swap detected!')
    if not isinstance(prov.get('compile_flags'), str) or '-O3' not in prov['compile_flags']:
        raise ValueError('missing/invalid V8.0a compile_flags')
    for req_k in ('cpu_brand', 'machine', 'compiler'):
        if not isinstance(prov.get(req_k), str) or not prov[req_k].strip():
            raise ValueError(f'missing V8.0a provenance field: {req_k}')
    if not isinstance(prov.get('simd_macros'), list):
        raise ValueError('missing V8.0a provenance simd_macros')
    return prov


def _check_gp_ablation(res: Dict[str, Any]) -> None:
    rows = res.get('gp_ablation')
    if not isinstance(rows, list):
        raise ValueError('missing gp_ablation')
    got = [(r.get('m'), r.get('d'), r.get('reps')) for r in rows]
    if got != V8_0A_MANIFEST['gp_ablation_cases']:
        raise ValueError(f'gp_ablation manifest mismatch: {got}')
    exp_vars = V8_0A_MANIFEST['gp_ablation_variants']
    for r in rows:
        reps = r['reps']
        variants = r.get('variants')
        if not isinstance(variants, dict) or sorted(variants.keys()) != sorted(exp_vars):
            raise ValueError(f'gp_ablation variants mismatch on M={r["m"]}')
        per_rep_ck = {v: [] for v in exp_vars}
        per_rep_probes = {v: [] for v in exp_vars}
        for v in exp_vars:
            vd = variants[v]
            recs = vd.get('reps')
            if not isinstance(recs, list) or len(recs) != reps:
                raise ValueError(f'gp_ablation missing full per-rep records for {v} M={r["m"]}')
            fits, preds, tots = [], [], []
            for idx, rec in enumerate(recs):
                exp_seed = 8000 + r['m'] + idx
                if rec.get('variant') != v or rec.get('m') != r['m'] or rec.get('d') != r['d'] or rec.get('seed') != exp_seed:
                    raise ValueError(f'gp_ablation rep identity mismatch on {v} M={r["m"]} rep={idx}')
                if rec.get('loop_allocations') != 0:
                    raise ValueError(f'gp_ablation non-zero allocs on {v} M={r["m"]} rep={idx}')
                for k in ('fit_16_ms', 'pred_16x256_ms', 'total_ms'):
                    if not (finite_num(rec.get(k)) and float(rec[k]) > 0.0):
                        raise ValueError(f'gp_ablation invalid {k} on {v} M={r["m"]} rep={idx}')
                if not near(float(rec['fit_16_ms']) + float(rec['pred_16x256_ms']), float(rec['total_ms'])):
                    raise ValueError(f'gp_ablation fit+pred != total on {v} M={r["m"]} rep={idx}')
                if not finite_num(rec.get('checksum')):
                    raise ValueError(f'gp_ablation nonfinite checksum on {v} M={r["m"]} rep={idx}')
                # R2-B02: verify multi-stage per-probe outputs & exact bit digest
                p_vecs = []
                for pk in ('probe_mid_mu', 'probe_mid_var', 'probe_fin_mu', 'probe_fin_var'):
                    pv = rec.get(pk)
                    if not isinstance(pv, list) or len(pv) != 16 or not all(finite_num(x) for x in pv):
                        raise ValueError(f'gp_ablation invalid {pk} on {v} M={r["m"]} rep={idx}')
                    pf = [float(x) for x in pv]
                    if pk.endswith('_var') and any(x < 0.0 for x in pf):
                        raise ValueError(f'gp_ablation negative variance in {pk} on {v} M={r["m"]} rep={idx}')
                    p_vecs.append(pf)
                pdig = rec.get('probe_bit_digest')
                if not is_hex16(pdig) or pdig != fnv1a_double_bits_py(p_vecs):
                    raise ValueError(f'gp_ablation probe_bit_digest mismatch on {v} M={r["m"]} rep={idx}')
                ff, incf, noop = rec.get('full_fits'), rec.get('incremental_fits'), rec.get('noop_fits')
                if not (nonneg_int(ff) and nonneg_int(incf) and nonneg_int(noop) and ff + incf + noop == 17):
                    raise ValueError(f'gp_ablation fit counter conservation failed on {v} M={r["m"]} rep={idx}')
                if v in ('v7_hist', 'v7_iso', 'v8_ard_full_ctrl') and incf != 0:
                    raise ValueError(f'gp_ablation {v} unexpectedly used incremental fits on M={r["m"]}')
                if v in ('v8_inc_scalar', 'v8_full', 'v8_iso_inc') and incf < 12:
                    raise ValueError(f'gp_ablation {v} expected >= 12 incremental fits on M={r["m"]}')
                fits.append(float(rec['fit_16_ms']))
                preds.append(float(rec['pred_16x256_ms']))
                tots.append(float(rec['total_ms']))
                per_rep_ck[v].append(float(rec['checksum']))
                per_rep_probes[v].append((p_vecs[0] + p_vecs[2], p_vecs[1] + p_vecs[3], pdig))
            if not (near(vd['fit_16_median_ms'], statistics.median(fits))
                    and near(vd['pred_16x256_median_ms'], statistics.median(preds))
                    and near(vd['total_median_ms'], statistics.median(tots))):
                raise ValueError(f'gp_ablation median mismatch on {v} M={r["m"]}')
        # Verify per-probe numerical parity across BOTH mid-append and final stages for mathematically equivalent models (R2-B02)!
        equiv_pairs = (
            ('v7_hist', 'v8_compat'), ('v7_hist', 'v8_simd_only'),
            ('v8_ard_full_ctrl', 'v8_inc_scalar'), ('v8_ard_full_ctrl', 'v8_full'),
            ('v7_iso', 'v8_iso_inc'),
        )
        parity_map = r.get('probe_parity')
        if not isinstance(parity_map, dict):
            raise ValueError(f'gp_ablation missing probe_parity on M={r["m"]}')
        for va, vb in equiv_pairs:
            pk = f'{va}__vs__{vb}'
            max_mu = 0.0
            max_var = 0.0
            max_rel = 0.0
            max_ulp = 0
            all_bit_eq = True
            for idx in range(reps):
                if not near(per_rep_ck[va][idx], per_rep_ck[vb][idx], rtol=1e-9, atol=1e-8):
                    raise ValueError(f'gp_ablation equivalent-model checksum divergence {va} vs {vb} M={r["m"]} rep={idx}')
                ma, vara, diga = per_rep_probes[va][idx]
                mb, varb, digb = per_rep_probes[vb][idx]
                cmp = compare_probe_series(ma, vara, mb, varb)
                if cmp['max_abs_mu_diff'] > 1e-11 or cmp['max_abs_var_diff'] > 1e-11 or cmp['max_rel_diff'] > 1e-9:
                    raise ValueError(f'gp_ablation per-probe divergence {va} vs {vb} M={r["m"]} rep={idx}: {cmp}')
                max_mu = max(max_mu, cmp['max_abs_mu_diff'])
                max_var = max(max_var, cmp['max_abs_var_diff'])
                max_rel = max(max_rel, cmp['max_rel_diff'])
                max_ulp = max(max_ulp, cmp['max_ulp_diff'])
                if diga != digb:
                    all_bit_eq = False
            got_p = parity_map.get(pk)
            if not isinstance(got_p, dict):
                raise ValueError(f'gp_ablation missing probe_parity[{pk}] on M={r["m"]}')
            if not (finite_num(got_p.get('max_abs_mu_diff')) and near(float(got_p['max_abs_mu_diff']), max_mu, rtol=1e-9, atol=1e-15)
                    and finite_num(got_p.get('max_abs_var_diff')) and near(float(got_p['max_abs_var_diff']), max_var, rtol=1e-9, atol=1e-15)
                    and finite_num(got_p.get('max_rel_diff')) and near(float(got_p['max_rel_diff']), max_rel, rtol=1e-9, atol=1e-15)
                    and nonneg_int(got_p.get('max_ulp_diff')) and got_p['max_ulp_diff'] == max_ulp
                    and got_p.get('bit_exact') is all_bit_eq):
                raise ValueError(f'gp_ablation probe_parity summary mismatch for {pk} on M={r["m"]}')


def _check_tile_sweep_and_mem(res: Dict[str, Any]) -> None:
    ts = res.get('tile_sweep')
    if not isinstance(ts, list):
        raise ValueError('missing tile_sweep')
    if [r.get('tile_w') for r in ts] != V8_0A_MANIFEST['tile_sweep_widths']:
        raise ValueError('tile_sweep widths mismatch')
    ref_cks: Optional[List[float]] = None
    ref_probes: Optional[List[Tuple[List[float], List[float]]]] = None
    ref_med = None
    for r in ts:
        recs = r.get('reps')
        if not isinstance(recs, list) or len(recs) != V8_0A_MANIFEST['tile_sweep_reps']:
            raise ValueError(f'tile_sweep rep count mismatch on B={r.get("tile_w")}')
        ms_vals, cks, probes = [], [], []
        for idx, rec in enumerate(recs):
            if (rec.get('tile_w') != r['tile_w'] or rec.get('m') != V8_0A_MANIFEST['tile_sweep_m']
                    or rec.get('d') != V8_0A_MANIFEST['tile_sweep_d'] or rec.get('seed') != 8050 + idx
                    or rec.get('loop_allocations') != 0):
                raise ValueError(f'tile_sweep invalid rep on B={r["tile_w"]}')
            if not (finite_num(rec.get('pred_16x256_ms')) and float(rec['pred_16x256_ms']) > 0.0 and finite_num(rec.get('checksum'))):
                raise ValueError(f'tile_sweep invalid numeric on B={r["tile_w"]}')
            pmu, pvar = rec.get('probe_mu'), rec.get('probe_var')
            if not (isinstance(pmu, list) and len(pmu) == 16 and all(finite_num(x) for x in pmu)
                    and isinstance(pvar, list) and len(pvar) == 16 and all(finite_num(x) and float(x) >= 0.0 for x in pvar)):
                raise ValueError(f'tile_sweep invalid probe_mu/probe_var on B={r["tile_w"]}')
            pmu_f, pvar_f = [float(x) for x in pmu], [float(x) for x in pvar]
            if not is_hex16(rec.get('probe_bit_digest')) or rec['probe_bit_digest'] != fnv1a_double_bits_py([pmu_f, pvar_f]):
                raise ValueError(f'tile_sweep probe_bit_digest mismatch on B={r["tile_w"]}')
            ms_vals.append(float(rec['pred_16x256_ms']))
            cks.append(float(rec['checksum']))
            probes.append((pmu_f, pvar_f))
        med = float(statistics.median(ms_vals))
        if not near(r['median_ms'], med):
            raise ValueError(f'tile_sweep median_ms mismatch on B={r["tile_w"]}')
        if ref_cks is None:
            ref_cks = cks
            ref_probes = probes
            ref_med = med
        else:
            for idx in range(len(cks)):
                if not near(cks[idx], ref_cks[idx], rtol=1e-10, atol=1e-9):
                    raise ValueError(f'tile_sweep checksum drift on B={r["tile_w"]} rep={idx}')
                cmp = compare_probe_series(probes[idx][0], probes[idx][1], ref_probes[idx][0], ref_probes[idx][1])
                if cmp['max_abs_mu_diff'] > 1e-12 or cmp['max_abs_var_diff'] > 1e-12:
                    raise ValueError(f'tile_sweep per-probe drift on B={r["tile_w"]} rep={idx}: {cmp}')
        if not near(r['speedup_vs_scalar'], ref_med / med):
            raise ValueError(f'tile_sweep speedup mismatch on B={r["tile_w"]}')

    mf = res.get('mem_footprint')
    if not isinstance(mf, list) or len(mf) != 3:
        raise ValueError('missing/invalid mem_footprint')
    for row in mf:
        if row['prior_kernel_total_bytes'] != row['gp_bytes'] + row['prior_kernel_batch_bytes']:
            raise ValueError('mem_footprint prior_kernel total mismatch')
        if row['schur_total_bytes'] != row['prior_kernel_total_bytes'] + row['schur_extra_bytes']:
            raise ValueError('mem_footprint schur total mismatch')


def _check_engines_ab(res: Dict[str, Any]) -> None:
    rows = res.get('engines_ab')
    if not isinstance(rows, list):
        raise ValueError('missing engines_ab')
    got = [(r.get('engine'), r.get('benchmark'), r.get('evals'), r.get('direction')) for r in rows]
    if got != V8_0A_MANIFEST['engine_cases']:
        raise ValueError(f'engines_ab manifest mismatch: {got}')
    for r in rows:
        runs = r.get('runs')
        if not isinstance(runs, list) or [x.get('seed') for x in runs] != V8_0A_MANIFEST['engine_seeds']:
            raise ValueError(f'engines_ab seed mismatch on {r["engine"]}/{r["benchmark"]}')
        for side, exp_var in (('base', 'v7_0_0'), ('opt', 'v8_0a')):
            sms, tms, sc_vals = [], [], []
            inc_sum = 0
            feas_cnt = 0
            for x in runs:
                s = x.get(side)
                if not isinstance(s, dict):
                    raise ValueError(f'engines_ab missing {side} on {r["engine"]}')
                if s.get('seed') != x['seed'] or s.get('variant') != exp_var or s.get('engine') != r['engine'] or s.get('benchmark') != r['benchmark']:
                    raise ValueError(f'engines_ab identity/seed mismatch on {r["engine"]}/{side}')
                if s.get('evaluations') != r['evals'] or s.get('real_eval_calls') != r['evals']:
                    raise ValueError(f'engines_ab eval/real_eval_calls mismatch on {r["engine"]}/{side}')
                if s.get('finite_evals') != r['evals'] or s.get('failed_evals') != 0:
                    raise ValueError(f'engines_ab finite/failed eval mismatch on {r["engine"]}/{side}')
                if s.get('loop_allocations') != 0:
                    raise ValueError(f'engines_ab non-zero loop allocations on {r["engine"]}/{side}')
                if not isinstance(s.get('feasible'), bool):
                    raise ValueError(f'engines_ab non-bool feasible on {r["engine"]}/{side}')
                for tk in ('build_ms', 'search_ms', 'eval_ms', 'extract_ms', 'total_ms'):
                    if not (finite_num(s.get(tk)) and float(s[tk]) >= 0.0):
                        raise ValueError(f'engines_ab invalid {tk} on {r["engine"]}/{side}')
                if float(s['search_ms']) <= 0.0 or not near(float(s['build_ms']) + float(s['search_ms']) + float(s['extract_ms']), float(s['total_ms'])):
                    raise ValueError(f'engines_ab decomposed timing mismatch on {r["engine"]}/{side}')
                if float(s['eval_ms']) > float(s['search_ms']) + max(0.25, 0.05 * float(s['search_ms'])):
                    raise ValueError(f'engines_ab eval_ms exceeds search_ms on {r["engine"]}/{side}')
                ff, incf, noop, gpf = s.get('gp_full_fits'), s.get('gp_incremental_fits'), s.get('gp_noop_fits'), s.get('gp_fits')
                if not (nonneg_int(ff) and nonneg_int(incf) and nonneg_int(noop) and nonneg_int(gpf) and ff + incf + noop == gpf):
                    raise ValueError(f'engines_ab gp fit conservation failed on {r["engine"]}/{side}')
                # F02 + R2-D05 Pure-Python witness oracle & recording non-truncation verification
                ctx = f'engines_ab:{r["engine"]}/{r["benchmark"]}/{side}/s{x["seed"]}'
                if r['engine'] == 'sa_moead':
                    verify_zdt1_pareto_front(s.get('pareto_x'), s.get('pareto_f'), float(s['score']), ctx)
                    if (s.get('recording_truncated') is not False
                            or not nonneg_int(s.get('recording_capacity')) or s['recording_capacity'] < 4096
                            or s.get('recorded_evaluations') != r['evals']
                            or s['recorded_evaluations'] > s['recording_capacity']):
                        raise ValueError(f'{ctx}: recording buffer invariant violation')
                elif r['engine'] == 'cbo':
                    obj, g_or, viol, feas_or = oracle_constrained(r['benchmark'], s.get('best_x'), ctx)
                    if not near(obj, float(s['score']), rtol=1e-7, atol=1e-9):
                        raise ValueError(f'{ctx}: score mismatch vs oracle')
                    if not near(viol, float(s['best_violation']), rtol=1e-7, atol=1e-9):
                        raise ValueError(f'{ctx}: violation mismatch vs oracle')
                    if s['feasible'] != feas_or or (s['feasible'] != (float(s['best_violation']) == 0.0)):
                        raise ValueError(f'{ctx}: feasible flag contradicts violation/oracle')
                    bg = s.get('best_g')
                    if not isinstance(bg, list) or len(bg) != len(g_or) or not all(near(float(a), b, rtol=1e-7, atol=1e-9) for a, b in zip(bg, g_or)):
                        raise ValueError(f'{ctx}: best_g mismatch vs oracle')
                else:
                    sc_or = oracle_single(r['benchmark'], s.get('best_x'), ctx)
                    if not near(sc_or, float(s['score']), rtol=1e-7, atol=1e-9):
                        raise ValueError(f'{ctx}: score mismatch vs oracle')
                sms.append(float(s['search_ms']))
                tms.append(float(s['total_ms']))
                if s['feasible']:
                    feas_cnt += 1
                    sc_vals.append(float(s['score']))
                inc_sum += int(incf)
            if r.get(f'{side}_feasible_count') != feas_cnt:
                raise ValueError(f'engines_ab {side}_feasible_count mismatch on {r["engine"]}')
            if side == 'base' and inc_sum != 0:
                raise ValueError(f'engines_ab base reports incremental fits on {r["engine"]}')
            if side == 'opt' and inc_sum == 0:
                raise ValueError(f'engines_ab opt reports zero incremental fits on {r["engine"]}')
            if not (near(r[f'{side}_median_search_ms'], statistics.median(sms))
                    and near(r[f'{side}_median_total_ms'], statistics.median(tms))):
                raise ValueError(f'engines_ab median timing mismatch on {r["engine"]}/{side}')
            exp_med_sc = float(statistics.median(sc_vals)) if sc_vals else None
            if (exp_med_sc is None) != (r.get(f'{side}_median_score') is None):
                raise ValueError(f'engines_ab {side}_median_score null mismatch on {r["engine"]}')
            if exp_med_sc is not None and not near(r[f'{side}_median_score'], exp_med_sc):
                raise ValueError(f'engines_ab {side}_median_score mismatch on {r["engine"]}')
        if not (near(r['search_speedup_median'], r['base_median_search_ms'] / r['opt_median_search_ms'])
                and near(r['total_speedup_median'], r['base_median_total_ms'] / r['opt_median_total_ms'])):
            raise ValueError(f'engines_ab speedup mismatch on {r["engine"]}')


def _check_ard_sweep(res: Dict[str, Any]) -> None:
    rows = res.get('ard_sweep')
    if not isinstance(rows, list) or len(rows) != len(V8_0A_MANIFEST['ard_sweep_cases']):
        raise ValueError('missing/invalid ard_sweep')
    for row, (eng, bench, evals, ks, seeds) in zip(rows, V8_0A_MANIFEST['ard_sweep_cases']):
        if row.get('engine') != eng or row.get('benchmark') != bench or row.get('evals') != evals:
            raise ValueError(f'ard_sweep manifest mismatch on {eng}/{bench}')
        cadences = row.get('cadences')
        if not isinstance(cadences, list) or [c.get('ard_refit_interval') for c in cadences] != ks:
            raise ValueError(f'ard_sweep cadences mismatch on {eng}/{bench}')
        for c in cadences:
            runs = c.get('runs')
            if not isinstance(runs, list) or [x.get('seed') for x in runs] != seeds:
                raise ValueError(f'ard_sweep seed mismatch on {eng}/{bench} K={c["ard_refit_interval"]}')
            scs, sms = [], []
            for x in runs:
                ctx = f'ard_sweep:{eng}/{bench}/K{c["ard_refit_interval"]}/s{x["seed"]}'
                if (x.get('engine') != eng or x.get('benchmark') != bench
                        or x.get('ard_refit_interval') != c['ard_refit_interval']):
                    raise ValueError(f'{ctx}: identity mismatch')
                if x.get('evaluations') != evals or x.get('real_eval_calls') != evals or x.get('loop_allocations') != 0:
                    raise ValueError(f'{ctx}: eval/alloc mismatch')
                if not (finite_num(x.get('search_ms')) and float(x['search_ms']) > 0.0):
                    raise ValueError(f'{ctx}: invalid search_ms')
                if not (nonneg_int(x.get('gp_ard_refits')) and nonneg_int(x.get('gp_full_fits'))
                        and nonneg_int(x.get('gp_incremental_fits')) and nonneg_int(x.get('gp_noop_fits'))
                        and nonneg_int(x.get('gp_fits'))
                        and x['gp_full_fits'] + x['gp_incremental_fits'] + x['gp_noop_fits'] == x['gp_fits']):
                    raise ValueError(f'{ctx}: gp fit conservation failed')
                if eng == 'sa_moead':
                    if x.get('feasible') is not True:
                        raise ValueError(f'{ctx}: sa_moead feasible must be true')
                    verify_zdt1_pareto_front(x.get('pareto_x'), x.get('pareto_f'), float(x['score']), ctx)
                    if len(x['pareto_f']) > evals:
                        raise ValueError(f'{ctx}: sa_moead pareto front size exceeds evals')
                    scs.append(float(x['score']))
                elif eng == 'cbo':
                    obj, g_or, viol, feas_or = oracle_constrained(bench, x.get('best_x'), ctx)
                    bg = x.get('best_g')
                    if not (near(obj, float(x['score']), rtol=1e-7, atol=1e-9)
                            and near(viol, float(x['best_violation']), rtol=1e-7, atol=1e-9)
                            and x['feasible'] == feas_or
                            and isinstance(bg, list) and len(bg) == len(g_or)
                            and all(near(float(a), b, rtol=1e-7, atol=1e-9) for a, b in zip(bg, g_or))):
                        raise ValueError(f'{ctx}: constrained witness mismatch')
                    if x['feasible']:
                        scs.append(float(x['score']))
                else:
                    sc_or = oracle_single(bench, x.get('best_x'), ctx)
                    if not near(sc_or, float(x['score']), rtol=1e-7, atol=1e-9):
                        raise ValueError(f'{ctx}: witness mismatch')
                    scs.append(float(x['score']))
                sms.append(float(x['search_ms']))
            exp_med = float(statistics.median(scs)) if scs else None
            if (exp_med is None) != (c.get('median_score') is None) or (exp_med is not None and not near(c['median_score'], exp_med)):
                raise ValueError(f'ard_sweep median_score mismatch on {eng}/{bench} K={c["ard_refit_interval"]}')
            if not near(c['median_search_ms'], float(statistics.median(sms))):
                raise ValueError(f'ard_sweep median_search_ms mismatch on {eng}/{bench} K={c["ard_refit_interval"]}')


def _check_batch_diversity(res: Dict[str, Any]) -> None:
    rows = res.get('batch_diversity_ab')
    if not isinstance(rows, list):
        raise ValueError('missing batch_diversity_ab')
    exp_keys = [(b, e, q) for (b, e) in V8_0A_MANIFEST['batch_div_benchmarks'] for q in V8_0A_MANIFEST['batch_div_qs']]
    got_keys = [(r.get('benchmark'), r.get('evals'), r.get('q')) for r in rows]
    if got_keys != exp_keys:
        raise ValueError(f'batch_diversity_ab manifest mismatch: {got_keys}')
    for r in rows:
        modes = r.get('modes')
        if not isinstance(modes, dict) or sorted(modes.keys()) != sorted(V8_0A_MANIFEST['batch_div_modes']):
            raise ValueError(f'batch_diversity_ab modes mismatch on {r["benchmark"]} q={r["q"]}')
        for m in V8_0A_MANIFEST['batch_div_modes']:
            md = modes[m]
            runs = md.get('runs')
            if not isinstance(runs, list) or [x.get('seed') for x in runs] != V8_0A_MANIFEST['batch_div_seeds']:
                raise ValueError(f'batch_diversity_ab seed mismatch on {r["benchmark"]} q={r["q"]} {m}')
            scs, sms, sel_ms, dists = [], [], [], []
            for x in runs:
                ctx = f'batch_div:{r["benchmark"]}/q{r["q"]}/{m}/s{x["seed"]}'
                if x.get('mode') != m or x.get('q') != r['q'] or x.get('benchmark') != r['benchmark']:
                    raise ValueError(f'{ctx}: identity mismatch')
                if x.get('evaluations') != r['evals'] or x.get('real_eval_calls') != r['evals'] or x.get('loop_allocations') != 0:
                    raise ValueError(f'{ctx}: eval/alloc mismatch')
                sc_or = oracle_single(r['benchmark'], x.get('best_x'), ctx)
                if not near(sc_or, float(x['score']), rtol=1e-7, atol=1e-9):
                    raise ValueError(f'{ctx}: witness score mismatch')
                if not (finite_num(x.get('search_ms')) and float(x['search_ms']) > 0.0 and finite_num(x.get('selection_ms')) and float(x['selection_ms']) >= 0.0):
                    raise ValueError(f'{ctx}: invalid timings')
                plb = x.get('post_lhs_batches')
                mnd = x.get('mean_min_norm_dist')
                if not (nonneg_int(plb) and finite_num(mnd)):
                    raise ValueError(f'{ctx}: invalid post_lhs_batches/mean_min_norm_dist')
                # F03 item 6: require mean_min_norm_dist > 0 strictly when post_lhs_batches > 0, and == 0 when == 0!
                if plb > 0 and float(mnd) <= 0.0:
                    raise ValueError(f'{ctx}: zero diversity distance despite post_lhs_batches={plb}')
                if plb == 0 and float(mnd) != 0.0:
                    raise ValueError(f'{ctx}: non-zero diversity distance despite post_lhs_batches=0')
                scs.append(float(x['score']))
                sms.append(float(x['search_ms']))
                sel_ms.append(float(x['selection_ms']))
                dists.append(float(mnd))
            if not (near(md['median_score'], statistics.median(scs))
                    and near(md['mean_score'], statistics.mean(scs))
                    and near(md['median_search_ms'], statistics.median(sms))
                    and near(md['median_selection_ms'], statistics.median(sel_ms))
                    and near(md['mean_min_norm_dist'], statistics.mean(dists))):
                raise ValueError(f'batch_diversity_ab aggregate mismatch on {r["benchmark"]} q={r["q"]} {m}')
        schur_runs = modes['posterior_schur']['runs']
        prior_runs = modes['prior_kernel']['runs']
        for cmp_m in ('prior_kernel', 'none'):
            cmp_runs = modes[cmp_m]['runs']
            wtl = [
                sum(1 for a, b in zip(schur_runs, cmp_runs) if a['score'] < b['score']),
                sum(1 for a, b in zip(schur_runs, cmp_runs) if a['score'] == b['score']),
                sum(1 for a, b in zip(schur_runs, cmp_runs) if a['score'] > b['score']),
            ]
            if r.get(f'schur_vs_{cmp_m}_wtl') != wtl:
                raise ValueError(f'batch_diversity_ab W/T/L mismatch vs {cmp_m} on {r["benchmark"]} q={r["q"]}')
        exp_boot = compute_paired_bootstrap_stats(
            [float(x['score']) for x in schur_runs],
            [float(x['score']) for x in prior_runs],
            f'{r["benchmark"]}:q{r["q"]}',
        )
        got_boot = r.get('schur_vs_prior_stats')
        if not isinstance(got_boot, dict):
            raise ValueError(f'batch_diversity_ab missing schur_vs_prior_stats on {r["benchmark"]} q={r["q"]}')
        for k in ('prior_iqr_scale', 'norm_paired_diff_mean', 'norm_paired_diff_median', 'severe_regression_rate'):
            if not near(float(got_boot[k]), float(exp_boot[k])):
                raise ValueError(f'batch_diversity_ab bootstrap {k} mismatch on {r["benchmark"]} q={r["q"]}')
        if not (isinstance(got_boot.get('norm_paired_diff_ci95'), list) and len(got_boot['norm_paired_diff_ci95']) == 2
                and near(got_boot['norm_paired_diff_ci95'][0], exp_boot['norm_paired_diff_ci95'][0])
                and near(got_boot['norm_paired_diff_ci95'][1], exp_boot['norm_paired_diff_ci95'][1])):
            raise ValueError(f'batch_diversity_ab bootstrap CI95 mismatch on {r["benchmark"]} q={r["q"]}')

    # D02: 2x3 tie-break ablation
    tb = res.get('batch_tiebreak_ablation')
    if not isinstance(tb, list):
        raise ValueError('missing batch_tiebreak_ablation')
    exp_tb = [(b, e, q) for (b, e) in V8_0A_MANIFEST['batch_tiebreak_benchmarks'] for q in V8_0A_MANIFEST['batch_tiebreak_qs']]
    if [(r.get('benchmark'), r.get('evals'), r.get('q')) for r in tb] != exp_tb:
        raise ValueError('batch_tiebreak_ablation manifest mismatch')
    for r in tb:
        cells = r.get('cells')
        exp_cells = [f'{m}_tb{t}' for m in V8_0A_MANIFEST['batch_div_modes'] for t in (0, 1)]
        if not isinstance(cells, dict) or sorted(cells.keys()) != sorted(exp_cells):
            raise ValueError(f'batch_tiebreak_ablation cells mismatch on {r["benchmark"]} q={r["q"]}')
        for m in V8_0A_MANIFEST['batch_div_modes']:
            for tb_flag in (0, 1):
                ck = f'{m}_tb{tb_flag}'
                cd = cells[ck]
                runs = cd.get('runs')
                if not isinstance(runs, list) or [x.get('seed') for x in runs] != V8_0A_MANIFEST['batch_tiebreak_seeds']:
                    raise ValueError(f'batch_tiebreak_ablation seeds mismatch on {ck}')
                scs = []
                for x in runs:
                    if (x.get('mode') != m or x.get('tiebreak_override') != tb_flag
                            or x.get('q') != r['q'] or x.get('benchmark') != r['benchmark']
                            or x.get('evaluations') != r['evals']):
                        raise ValueError(f'batch_tiebreak_ablation cell identity mismatch on {ck}')
                    sc_or = oracle_single(r['benchmark'], x.get('best_x'), f'tiebreak:{ck}:s{x["seed"]}')
                    if not near(sc_or, float(x['score']), rtol=1e-7, atol=1e-9) or x.get('real_eval_calls') != r['evals'] or x.get('loop_allocations') != 0:
                        raise ValueError(f'batch_tiebreak_ablation witness/eval mismatch on {ck}')
                    scs.append(float(x['score']))
                if not near(cd['median_score'], statistics.median(scs)):
                    raise ValueError(f'batch_tiebreak_ablation median mismatch on {ck}')


def _check_plateau_section(rows: Any, manifest_cases: List[Tuple[str, int]], sides: List[Tuple[str, str]], section_name: str) -> None:
    if not isinstance(rows, list):
        raise ValueError(f'missing {section_name}')
    if [(r.get('benchmark'), r.get('evals')) for r in rows] != manifest_cases:
        raise ValueError(f'{section_name} manifest mismatch')
    for r in rows:
        runs = r.get('runs')
        if not isinstance(runs, list) or [x.get('seed') for x in runs] != V8_0A_MANIFEST['plateau_seeds']:
            raise ValueError(f'{section_name} seed mismatch on {r["benchmark"]}')
        for side, exp_var in sides:
            feas_cnt = 0
            first_evals = []
            for x in runs:
                s = x.get(side)
                ctx = f'{section_name}:{r["benchmark"]}/{side}/s{x["seed"]}'
                if not isinstance(s, dict):
                    raise ValueError(f'{ctx}: missing side')
                if s.get('seed') != x['seed'] or s.get('variant') != exp_var or s.get('benchmark') != r['benchmark']:
                    raise ValueError(f'{ctx}: identity/seed mismatch')
                if s.get('evaluations') != r['evals'] or s.get('real_eval_calls') != r['evals'] or s.get('loop_allocations') != 0:
                    raise ValueError(f'{ctx}: eval/alloc violation')
                if not (finite_num(s.get('search_ms')) and float(s['search_ms']) > 0.0 and finite_num(s.get('best_score')) and finite_num(s.get('best_violation'))):
                    raise ValueError(f'{ctx}: invalid numeric fields')
                obj, g_or, viol, feas_or = oracle_constrained(r['benchmark'], s.get('best_x'), ctx)
                if not (near(obj, float(s['best_score']), rtol=1e-7, atol=1e-9) and near(viol, float(s['best_violation']), rtol=1e-7, atol=1e-9)):
                    raise ValueError(f'{ctx}: witness obj/violation mismatch vs oracle')
                if not isinstance(s.get('feasible'), bool) or s['feasible'] != feas_or or s['feasible'] != (float(s['best_violation']) == 0.0):
                    raise ValueError(f'{ctx}: feasible contradicts violation/oracle')
                bg = s.get('best_g')
                if not isinstance(bg, list) or len(bg) != len(g_or) or not all(near(float(a), b, rtol=1e-7, atol=1e-9) for a, b in zip(bg, g_or)):
                    raise ValueError(f'{ctx}: best_g mismatch vs oracle')
                if s['feasible']:
                    feas_cnt += 1
                    ffe = s.get('first_feasible_eval')
                    if not (nonneg_int(ffe) and 1 <= ffe <= r['evals']):
                        raise ValueError(f'{ctx}: invalid first_feasible_eval')
                    first_evals.append(ffe)
                else:
                    if s.get('first_feasible_eval') is not None:
                        raise ValueError(f'{ctx}: infeasible run has non-null first_feasible_eval')
            if r.get(f'{side}_feasible_count') != feas_cnt:
                raise ValueError(f'{section_name} {side}_feasible_count mismatch on {r["benchmark"]}')
            exp_med = float(statistics.median(first_evals)) if first_evals else None
            if (exp_med is None) != (r.get(f'{side}_median_first_feasible_eval') is None):
                raise ValueError(f'{section_name} {side}_median_first_feasible_eval null mismatch')
            if exp_med is not None and not near(r[f'{side}_median_first_feasible_eval'], exp_med):
                raise ValueError(f'{section_name} {side}_median_first_feasible_eval mismatch')


def _verify_timed_react_rec(s: Any, exp_var: str, exp_mode: str, exp_kind: str,
                            exp_param: int, exp_budget_ms: float, exp_seed: int, ctx: str) -> None:
    if not isinstance(s, dict):
        raise ValueError(f'{ctx}: missing record')
    if (s.get('seed') != exp_seed or s.get('variant') != exp_var or s.get('mode') != exp_mode
            or s.get('kind') != exp_kind or s.get('param') != exp_param
            or not (finite_num(s.get('budget_ms')) and near(float(s['budget_ms']), float(exp_budget_ms)))):
        raise ValueError(f'{ctx}: nested identity mismatch')
    if s.get('loop_allocations') != 0:
        raise ValueError(f'{ctx}: non-zero loop allocations')
    for tk in ('search_ms', 'eval_ms', 'overshoot_ms'):
        if not (finite_num(s.get(tk)) and float(s[tk]) >= 0.0):
            raise ValueError(f'{ctx}: invalid {tk}')
    sm = float(s['search_ms'])
    em = float(s['eval_ms'])
    if sm <= 0.0 or sm + 0.05 < float(exp_budget_ms):
        raise ValueError(f'{ctx}: search_ms {sm:.4f} below pure timed budget {exp_budget_ms}')
    if em > sm + max(0.25, 0.05 * sm):
        raise ValueError(f'{ctx}: eval_ms exceeds search_ms')
    exp_ov = max(0.0, sm - float(exp_budget_ms))
    if not near(float(s['overshoot_ms']), exp_ov, rtol=1e-6, atol=1e-6):
        raise ValueError(f'{ctx}: overshoot mismatch')
    sb, sa, cb, ca = s.get('started_before_deadline'), s.get('started_after_deadline'), s.get('completed_before_deadline'), s.get('completed_after_deadline')
    dre, dee = s.get('delta_real_eval_calls'), s.get('delta_engine_evaluations')
    if not all(nonneg_int(v) for v in (sb, sa, cb, ca, dre, dee)):
        raise ValueError(f'{ctx}: non-integer eval counters')
    if not (dre == dee == sb + sa == cb + ca) or cb > sb or (sb - cb) > 1:
        raise ValueError(f'{ctx}: causal/delta/straddling counter violation')
    dfa, df, dfab = s.get('delta_gp_fit_attempts'), s.get('delta_gp_fits'), s.get('delta_gp_fit_aborts')
    dff, dif, dnf = s.get('delta_gp_full_fits'), s.get('delta_gp_incremental_fits'), s.get('delta_gp_noop_fits')
    dsq, dab, dfb = s.get('delta_surrogate_queries'), s.get('delta_abandoned_steps'), s.get('delta_fallback_evals')
    if not all(nonneg_int(v) for v in (dfa, df, dfab, dff, dif, dnf, dsq, dab, dfb)):
        raise ValueError(f'{ctx}: invalid delta GP/screening counters')
    if dff + dif + dnf != df or df + dfab > dfa:
        raise ValueError(f'{ctx}: delta GP fit conservation violated')
    ts, tc, tx = s.get('delta_tiles_started'), s.get('delta_tiles_completed'), s.get('delta_tiles_cancelled')
    if not all(nonneg_int(v) for v in (ts, tc, tx)):
        raise ValueError(f'{ctx}: invalid tile counters')
    if exp_var == 'v8_0a' and ts != tc + tx:
        raise ValueError(f'{ctx}: tile conservation violated ({ts} != {tc} + {tx})')
    sbef, saft = s.get('snapshot_size_before'), s.get('snapshot_size_after')
    if not (isinstance(s.get('gp_ready_before'), bool) and nonneg_int(sbef) and nonneg_int(saft)):
        raise ValueError(f'{ctx}: invalid snapshot metadata')
    if exp_kind in ('batch_q', 'batch_schur_q'):
        sss, ssc = s.get('delta_schur_screenings_started'), s.get('delta_schur_screenings_completed')
        sse, ssl = s.get('delta_schur_selection_entries'), s.get('delta_schur_slots_selected')
        sus, suc, scc = s.get('delta_schur_updates_started'), s.get('delta_schur_updates_completed'), s.get('delta_schur_conditioning_cancellations')
        if not all(nonneg_int(v) for v in (sss, ssc, sse, ssl, sus, suc, scc)):
            raise ValueError(f'{ctx}: missing Schur instrumentation counters')
        if exp_kind == 'batch_q':
            if any(v != 0 for v in (sss, ssc, sse, ssl, sus, suc, scc)):
                raise ValueError(f'{ctx}: non-Schur batch_q reports non-zero Schur counters')
        else:
            if not (ssc <= sss and sse == ssc and sus <= ssl and suc <= sus and scc <= sse):
                raise ValueError(f'{ctx}: inconsistent Schur counter invariants')
            if sse == 0 and any(v != 0 for v in (ssl, sus, suc, scc)):
                raise ValueError(f'{ctx}: non-zero Schur selection/update counters despite zero selection entries')
    if exp_mode == 'warm_screen':
        exp_snap = exp_param if exp_kind == 'bo_m' else 64
        if not s['gp_ready_before'] or sbef != exp_snap or saft != sbef:
            raise ValueError(f'{ctx}: warm_screen expected ready unchanged snapshot size {exp_snap}, got ready={s["gp_ready_before"]} before={sbef} after={saft}')
        if dfa != 0 or df != 0 or dfab != 0 or dff != 0 or dif != 0:
            raise ValueError(f'{ctx}: warm_screen must execute zero GP refits inside timed window')
        if exp_var == 'v8_0a' and ts <= 0:
            raise ValueError(f'{ctx}: warm_screen vacuous — delta_tiles_started == 0')
        if exp_kind == 'batch_schur_q' and s.get('delta_schur_screenings_started', 0) <= 0:
            raise ValueError(f'{ctx}: warm_screen Schur vacuous — delta_schur_screenings_started == 0')


def _check_timed_and_wallclock(res: Dict[str, Any]) -> None:
    tr = res.get('timed_reactivity_ab')
    if not isinstance(tr, list) or not tr:
        raise ValueError('missing timed_reactivity_ab')
    exp_tr = []
    for kind, params, budgets in V8_0A_MANIFEST['timed_react_cases']:
        for p in params:
            for b in budgets:
                exp_tr.append((kind, p, b))
    got_tr = [(r.get('kind'), r.get('param'), r.get('budget_ms')) for r in tr]
    if got_tr != exp_tr:
        raise ValueError('timed_reactivity_ab manifest mismatch')
    for r in tr:
        runs = r.get('runs')
        if not isinstance(runs, list) or [x.get('seed') for x in runs] != V8_0A_MANIFEST['timed_react_seeds']:
            raise ValueError(f'timed_reactivity_ab seed mismatch on {r["kind"]}')
        for side, exp_var in (('base', 'v7_0_0'), ('opt', 'v8_0a')):
            ovs = []
            sa_tot = 0
            for x in runs:
                s = x.get(side)
                ctx = f'timed_reactivity_ab:{r["kind"]}/{r["param"]}/{r["budget_ms"]}ms/{side}/s{x["seed"]}'
                _verify_timed_react_rec(s, exp_var, 'cold_refit', r['kind'], r['param'], float(r['budget_ms']), x['seed'], ctx)
                ovs.append(float(s['overshoot_ms']))
                sa_tot += int(s['started_after_deadline'])
            if not (near(r[f'{side}_median_overshoot_ms'], statistics.median(ovs))
                    and near(r[f'{side}_max_overshoot_ms'], max(ovs))
                    and r[f'{side}_total_started_after_deadline'] == sa_tot):
                raise ValueError(f'timed_reactivity_ab aggregate mismatch on {r["kind"]}/{side}')

    trs = res.get('timed_reactivity_schur')
    if not isinstance(trs, list) or [(r.get('param'), r.get('budget_ms')) for r in trs] != [(q, b) for q in V8_0A_MANIFEST['timed_react_schur_qs'] for b in (1.0, 5.0)]:
        raise ValueError('missing/invalid timed_reactivity_schur')
    for r in trs:
        if r.get('kind') != 'batch_schur_q':
            raise ValueError('timed_reactivity_schur kind mismatch')
        runs = r.get('runs')
        if not isinstance(runs, list) or [x.get('seed') for x in runs] != V8_0A_MANIFEST['timed_react_seeds']:
            raise ValueError(f'timed_reactivity_schur seed mismatch on q={r["param"]}')
        ovs = []
        sa_tot = 0
        for x in runs:
            ctx = f'timed_reactivity_schur:q{r["param"]}/{r["budget_ms"]}ms/s{x.get("seed")}'
            _verify_timed_react_rec(x, 'v8_0a', 'cold_refit', 'batch_schur_q', r['param'], float(r['budget_ms']), x['seed'], ctx)
            ovs.append(float(x['overshoot_ms']))
            sa_tot += int(x['started_after_deadline'])
        if not (near(r['median_overshoot_ms'], statistics.median(ovs))
                and near(r['max_overshoot_ms'], max(ovs))
                and r.get('total_started_after_deadline') == sa_tot):
            raise ValueError('timed_reactivity_schur aggregate mismatch')

    # R2-A01 + R2-A03: Warm-screening non-vacuous timed reactivity & public-limit stress cases
    ws = res.get('warm_screening_ab')
    if not isinstance(ws, list) or [(r.get('kind'), r.get('param'), r.get('budget_ms')) for r in ws] != V8_0A_MANIFEST['warm_screen_cases']:
        raise ValueError('missing/invalid warm_screening_ab manifest')
    for r in ws:
        runs = r.get('runs')
        if not isinstance(runs, list) or [x.get('seed') for x in runs] != V8_0A_MANIFEST['warm_screen_seeds']:
            raise ValueError(f'warm_screening_ab seed mismatch on {r["kind"]}')
        for side, exp_var in (('base', 'v7_0_0'), ('opt', 'v8_0a')):
            ovs = []
            sa_tot = 0
            for x in runs:
                s = x.get(side)
                ctx = f'warm_screening_ab:{r["kind"]}/{r["param"]}/{r["budget_ms"]}ms/{side}/s{x["seed"]}'
                _verify_timed_react_rec(s, exp_var, 'warm_screen', r['kind'], r['param'], float(r['budget_ms']), x['seed'], ctx)
                ovs.append(float(s['overshoot_ms']))
                sa_tot += int(s['started_after_deadline'])
            if not (near(r[f'{side}_median_overshoot_ms'], statistics.median(ovs))
                    and near(r[f'{side}_max_overshoot_ms'], max(ovs))
                    and r[f'{side}_total_started_after_deadline'] == sa_tot):
                raise ValueError(f'warm_screening_ab aggregate mismatch on {r["kind"]}/{side}')

    wss = res.get('warm_screening_schur')
    if not isinstance(wss, list) or [(r.get('param'), r.get('budget_ms')) for r in wss] != V8_0A_MANIFEST['warm_screen_schur_cases']:
        raise ValueError('missing/invalid warm_screening_schur manifest')
    for r in wss:
        if r.get('kind') != 'batch_schur_q':
            raise ValueError('warm_screening_schur kind mismatch')
        runs = r.get('runs')
        if not isinstance(runs, list) or [x.get('seed') for x in runs] != V8_0A_MANIFEST['warm_screen_seeds']:
            raise ValueError(f'warm_screening_schur seed mismatch on q={r["param"]}')
        ovs = []
        sa_tot = 0
        for x in runs:
            ctx = f'warm_screening_schur:q{r["param"]}/{r["budget_ms"]}ms/s{x.get("seed")}'
            _verify_timed_react_rec(x, 'v8_0a', 'warm_screen', 'batch_schur_q', r['param'], float(r['budget_ms']), x['seed'], ctx)
            ovs.append(float(x['overshoot_ms']))
            sa_tot += int(x['started_after_deadline'])
        if not (near(r['median_overshoot_ms'], statistics.median(ovs))
                and near(r['max_overshoot_ms'], max(ovs))
                and r.get('total_started_after_deadline') == sa_tot):
            raise ValueError('warm_screening_schur aggregate mismatch')

    wc = res.get('equal_wallclock_ab')
    if not isinstance(wc, list):
        raise ValueError('missing equal_wallclock_ab')
    exp_wc = [
        (eng, bench, direction, b_ms, d_us)
        for (eng, bench, direction) in V8_0A_MANIFEST['wallclock_cases']
        for b_ms in V8_0A_MANIFEST['wallclock_budgets_ms']
        for d_us in V8_0A_MANIFEST['wallclock_delays_us']
    ]
    if [(r.get('engine'), r.get('benchmark'), r.get('direction'), r.get('budget_ms'), r.get('delay_us')) for r in wc] != exp_wc:
        raise ValueError('equal_wallclock_ab manifest/direction mismatch')
    for r in wc:
        runs = r.get('runs')
        if not isinstance(runs, list) or [x.get('seed') for x in runs] != V8_0A_MANIFEST['wallclock_seeds']:
            raise ValueError(f'equal_wallclock_ab seed mismatch on {r["engine"]}')
        for side, exp_var in (('base', 'v7_0_0'), ('opt', 'v8_0a')):
            adm_scs, fin_scs, ovs, cbs = [], [], [], []
            sa_tot = 0
            adm_feas_cnt = 0
            for x in runs:
                s = x.get(side)
                ctx = f'wallclock:{r["engine"]}/{r["benchmark"]}/{r["budget_ms"]}ms/{r["delay_us"]}us/{side}/s{x["seed"]}'
                # R2-D01: enforce ALL nested identity fields
                if (s.get('seed') != x['seed'] or s.get('variant') != exp_var or s.get('engine') != r['engine']
                        or s.get('benchmark') != r['benchmark']
                        or not (finite_num(s.get('budget_ms')) and near(float(s['budget_ms']), float(r['budget_ms'])))
                        or s.get('delay_us') != r['delay_us']):
                    raise ValueError(f'{ctx}: nested identity mismatch')
                if s.get('loop_allocations') != 0 or s.get('recording_truncated'):
                    raise ValueError(f'{ctx}: alloc or recording truncation violation')
                # R2-D03: physical timing invariants
                for tk in ('build_ms', 'search_ms', 'eval_ms', 'extract_ms', 'total_ms', 'overshoot_ms'):
                    if not (finite_num(s.get(tk)) and float(s[tk]) >= 0.0):
                        raise ValueError(f'{ctx}: invalid {tk}')
                sm = float(s['search_ms'])
                em = float(s['eval_ms'])
                if sm <= 0.0 or sm + 0.05 < float(r['budget_ms']):
                    raise ValueError(f'{ctx}: search_ms {sm:.4f} below pure timed budget {r["budget_ms"]}')
                if not near(float(s['build_ms']) + sm + float(s['extract_ms']), float(s['total_ms'])):
                    raise ValueError(f'{ctx}: total_ms != build+search+extract')
                if em > sm + max(0.25, 0.05 * sm):
                    raise ValueError(f'{ctx}: eval_ms exceeds search_ms')
                ev = s['evaluations']
                if not (nonneg_int(ev) and s.get('real_eval_calls') == ev):
                    raise ValueError(f'{ctx}: real_eval_calls != evaluations')
                sb, sa, cb, ca = s['started_before_deadline'], s['started_after_deadline'], s['completed_before_deadline'], s['completed_after_deadline']
                if not all(nonneg_int(v) for v in (sb, sa, cb, ca)) or (sb + sa != ev) or (cb + ca != ev) or cb > sb:
                    raise ValueError(f'{ctx}: causal temporal eval counter violation')
                if (sb - cb) > 1 or (ev - cb - sa) > 1:
                    raise ValueError(f'{ctx}: > 1 serial straddling evaluation ({sb - cb})')
                if int(r['delay_us']) > 0 and ev > 0:
                    min_eval_ms = ev * (int(r['delay_us']) / 1000.0) * 0.70
                    if em + 0.05 < min_eval_ms:
                        raise ValueError(f'{ctx}: eval_ms {em:.3f} below physical delay lower bound {min_eval_ms:.3f}')
                    max_cb = int((float(r['budget_ms']) + 0.5) / (int(r['delay_us']) / 1000.0)) + 2
                    if cb > max_cb:
                        raise ValueError(f'{ctx}: completed_before_deadline {cb} exceeds physical deadline capacity {max_cb}')
                if (cb > 0) != bool(s['has_admissible']):
                    raise ValueError(f'{ctx}: has_admissible contradicts completed_before_deadline')
                if (ev > 0) != (s.get('final_score') is not None):
                    raise ValueError(f'{ctx}: final_score null status contradicts evaluations={ev}')
                if not isinstance(s.get('final_feasible'), bool):
                    raise ValueError(f'{ctx}: non-bool final_feasible')
                if r['engine'] in ('bo', 'sa_moead') and s['final_feasible'] is not (ev > 0):
                    raise ValueError(f'{ctx}: final_feasible must equal (evaluations > 0) on {r["engine"]}')
                if r['engine'] == 'cbo' and ev == 0 and s['final_feasible'] is not False:
                    raise ValueError(f'{ctx}: cbo final_feasible must be false when evaluations == 0')
                if s['has_admissible']:
                    if r['engine'] == 'sa_moead':
                        verify_zdt1_pareto_front(s.get('admissible_pareto_x'), s.get('admissible_pareto_f'), float(s['admissible_score']), ctx)
                        if len(s['admissible_pareto_f']) > cb:
                            raise ValueError(f'{ctx}: admissible front size exceeds completed_before_deadline')
                        adm_feas_cnt += 1
                        adm_scs.append(float(s['admissible_score']))
                    elif r['engine'] == 'cbo':
                        obj, g_or, viol, feas_or = oracle_constrained(r['benchmark'], s.get('admissible_x'), ctx)
                        ag = s.get('admissible_g')
                        if not (near(obj, float(s['admissible_score']), rtol=1e-7, atol=1e-9)
                                and near(viol, float(s['admissible_violation']), rtol=1e-7, atol=1e-9)
                                and s['admissible_feasible'] == feas_or
                                and isinstance(ag, list) and len(ag) == len(g_or)
                                and all(near(float(a), b, rtol=1e-7, atol=1e-9) for a, b in zip(ag, g_or))):
                            raise ValueError(f'{ctx}: constrained admissible witness mismatch')
                        if s['admissible_feasible']:
                            adm_feas_cnt += 1
                            adm_scs.append(float(s['admissible_score']))
                    else:
                        sc_or = oracle_single(r['benchmark'], s.get('admissible_x'), ctx)
                        if not near(sc_or, float(s['admissible_score']), rtol=1e-7, atol=1e-9):
                            raise ValueError(f'{ctx}: single admissible witness mismatch')
                        adm_feas_cnt += 1
                        adm_scs.append(float(s['admissible_score']))
                else:
                    if s.get('admissible_score') is not None or s.get('admissible_feasible'):
                        raise ValueError(f'{ctx}: missing admissible run has non-null score/feasible')
                    if r['engine'] == 'sa_moead' and (s.get('admissible_pareto_x') != [] or s.get('admissible_pareto_f') != []):
                        raise ValueError(f'{ctx}: missing admissible sa_moead run has non-empty admissible_pareto')

                # R2-D02 + R2-D05: Post-return witnesses, monotonicity & recording-buffer verification
                if r['engine'] == 'sa_moead':
                    rcap = s.get('recording_capacity')
                    revs = s.get('recorded_evaluations')
                    radm = s.get('recorded_admissible_evaluations')
                    if not (nonneg_int(rcap) and rcap >= 4096 and nonneg_int(revs) and nonneg_int(radm)
                            and revs == ev and revs <= rcap and radm == cb):
                        raise ValueError(f'{ctx}: recording buffer counter violation')
                    fin_exp = float(s['final_score']) if s.get('final_score') is not None else None
                    verify_zdt1_pareto_front(s.get('all_pareto_x'), s.get('all_pareto_f'), fin_exp, f'{ctx}:final')
                    if ev > 0 and len(s['all_pareto_f']) == 0:
                        raise ValueError(f'{ctx}: non-zero evaluations yet empty all_pareto front')
                    if len(s['all_pareto_f']) > ev:
                        raise ValueError(f'{ctx}: all_pareto front size exceeds evaluations')
                    if s['has_admissible']:
                        if fin_exp is None or fin_exp < float(s['admissible_score']) - 1e-9:
                            raise ValueError(f'{ctx}: post-return HV below admissible HV')
                        all_f = [(float(f[0]), float(f[1])) for f in s['all_pareto_f']]
                        for af in s['admissible_pareto_f']:
                            a0, a1 = float(af[0]), float(af[1])
                            if not any(f0 <= a0 + 1e-9 and f1 <= a1 + 1e-9 for f0, f1 in all_f):
                                raise ValueError(f'{ctx}: admissible Pareto point not dominated by or equal to all_pareto')
                        if ca == 0 and (s['admissible_pareto_x'] != s['all_pareto_x']
                                        or s['admissible_pareto_f'] != s['all_pareto_f']):
                            raise ValueError(f'{ctx}: zero post-deadline evals yet admissible_pareto != all_pareto')
                elif r['engine'] == 'cbo':
                    if s.get('final_score') is not None:
                        fobj, fg_or, fviol, ffeas = oracle_constrained(r['benchmark'], s.get('final_x'), f'{ctx}:final')
                        fg = s.get('final_g')
                        if not (near(fobj, float(s['final_score']), rtol=1e-7, atol=1e-9)
                                and near(fviol, float(s['final_violation']), rtol=1e-7, atol=1e-9)
                                and s['final_feasible'] == ffeas
                                and isinstance(fg, list) and len(fg) == len(fg_or)
                                and all(near(float(a), b, rtol=1e-7, atol=1e-9) for a, b in zip(fg, fg_or))):
                            raise ValueError(f'{ctx}: constrained post-return witness mismatch')
                        if s['has_admissible']:
                            if s['admissible_feasible']:
                                if not s['final_feasible'] or float(s['final_score']) > float(s['admissible_score']) + 1e-9:
                                    raise ValueError(f'{ctx}: CBO post-return violates Deb monotonicity vs feasible admissible')
                            elif not s['final_feasible'] and float(s['final_violation']) > float(s['admissible_violation']) + 1e-9:
                                raise ValueError(f'{ctx}: CBO post-return violation worse than admissible')
                            if ca == 0 and (s['final_feasible'] != s['admissible_feasible']
                                            or not near(float(s['final_score']), float(s['admissible_score']), rtol=1e-7, atol=1e-9)
                                            or not near(float(s['final_violation']), float(s['admissible_violation']), rtol=1e-7, atol=1e-9)):
                                raise ValueError(f'{ctx}: CBO zero post-deadline evals yet final != admissible')
                else:
                    if s.get('final_score') is not None:
                        fsc_or = oracle_single(r['benchmark'], s.get('final_x'), f'{ctx}:final')
                        if not near(fsc_or, float(s['final_score']), rtol=1e-7, atol=1e-9):
                            raise ValueError(f'{ctx}: single post-return witness mismatch')
                        if s['has_admissible']:
                            if float(s['final_score']) > float(s['admissible_score']) + 1e-9:
                                raise ValueError(f'{ctx}: BO post-return score worse than admissible')
                            if ca == 0 and not near(float(s['final_score']), float(s['admissible_score']), rtol=1e-7, atol=1e-9):
                                raise ValueError(f'{ctx}: BO zero post-deadline evals yet final != admissible')

                if s.get('final_feasible') and s.get('final_score') is not None:
                    fin_scs.append(float(s['final_score']))
                exp_ov = max(0.0, sm - float(r['budget_ms']))
                if not near(float(s['overshoot_ms']), exp_ov, rtol=1e-6, atol=1e-6):
                    raise ValueError(f'{ctx}: overshoot mismatch')
                ovs.append(float(s['overshoot_ms']))
                cbs.append(float(cb))
                sa_tot += int(sa)
            if r.get(f'{side}_admissible_feasible_count') != adm_feas_cnt or r.get(f'{side}_total_started_after_deadline') != sa_tot:
                raise ValueError(f'equal_wallclock_ab count mismatch on {r["engine"]}/{side}')
            exp_am = float(statistics.median(adm_scs)) if adm_scs else None
            if (exp_am is None) != (r.get(f'{side}_median_admissible_score') is None) or (exp_am is not None and not near(r[f'{side}_median_admissible_score'], exp_am)):
                raise ValueError(f'equal_wallclock_ab median_admissible_score mismatch on {r["engine"]}/{side}')
            exp_fm = float(statistics.median(fin_scs)) if fin_scs else None
            if (exp_fm is None) != (r.get(f'{side}_median_final_score') is None) or (exp_fm is not None and not near(r[f'{side}_median_final_score'], exp_fm)):
                raise ValueError(f'equal_wallclock_ab median_final_score mismatch on {r["engine"]}/{side}')
            if not (near(r[f'{side}_median_completed_before'], statistics.median(cbs))
                    and near(r[f'{side}_max_overshoot_ms'], max(ovs))):
                raise ValueError(f'equal_wallclock_ab timing aggregate mismatch on {r["engine"]}/{side}')


def verify_and_render(repo: Path, res: Dict[str, Any], verify_git_ref: bool = False) -> str:
    prov = _check_provenance(repo, res, verify_git_ref=verify_git_ref)
    _check_gp_ablation(res)
    _check_tile_sweep_and_mem(res)
    _check_engines_ab(res)
    _check_ard_sweep(res)
    _check_batch_diversity(res)
    _check_plateau_section(res.get('constrained_plateau_ab'), V8_0A_MANIFEST['plateau_cases'],
                           [('base', 'v7_0_0'), ('opt_pure', 'v8_0a_pure'), ('opt_mixed', 'v8_0a_mixed')],
                           'constrained_plateau_ab')
    _check_plateau_section(res.get('constrained_plateau_adversarial'), V8_0A_MANIFEST['plateau_adversarial_cases'],
                           [('opt_pure', 'v8_0a_pure'), ('opt_mixed', 'v8_0a_mixed')],
                           'constrained_plateau_adversarial')
    _check_timed_and_wallclock(res)

    lines: List[str] = []
    lines.append('# Libga V8.0a Causal & Paired A/B Qualification Report')
    lines.append('')
    lines.append('## 1. Provenance, Hardware & Pinned Baseline')
    lines.append('')
    lines.append(f'- **Pinned V7.0.0 baseline**: signed tag `v7.0.0` (`{prov["baseline_git_sha"]}`, headers digest `{prov["baseline_headers_digest"][:16]}...`, immutable reference in Git history).')
    lines.append(f'- **V8.0a headers digest**: `{prov["headers_digest"][:16]}...` (sources digest `{prov["sources_digest"][:16]}...`).')
    lines.append(f'- **CPU / Arch / SIMD**: `{prov["cpu_brand"]}` (`{prov["machine"]}`, compiler SIMD macros: `{", ".join(prov["simd_macros"]) or "none"}`).')
    lines.append(f'- **Compiler / Flags**: `{prov["compiler"]}` (`{prov["compile_flags"]}`).')
    lines.append(f'- **Qual binaries SHA-256**: base `{prov["binaries_sha256"]["base_qual"][:16]}...`, opt `{prov["binaries_sha256"]["opt_qual"][:16]}...` (identifiers for the two binaries compiled from pinned `v7.0.0` and V8.0a headers).')
    lines.append('- **Independent verification**: every engine, ARD sweep, batch diversity, plateau, and wall-clock run emits raw decision/constraint/Pareto witnesses (`best_x`, `best_g`, `pareto_x`, `pareto_f`) independently re-evaluated in pure Python, plus independent `CountingProblem` call counters (`real_eval_calls == evaluations`) and zero hot-loop heap allocations.')
    lines.append('- **Historical reports note (F07)**: reports `REPORT-V5-V6.md`, `REPORT-V6-1.md`, `REPORT-V6-2.md`, and `REPORT-V7.md` on this branch are live non-regression runs executed against current V8.0a headers (with explicit current `headers_digest`); the frozen historical V7.0.0 proofs remain preserved immutably at signed tag `v7.0.0` (`e8c2788f4c65`).')
    lines.append('')

    lines.append('## 2. Six-Way GP Causal Ablation + Isotropic Control & SIMD Tile Sweep (A04, C05, R2-B02)')
    lines.append('')
    lines.append('Separates mathematical workload reduction (amortized ARD), identical-model algorithmic speedup (incremental Cholesky at identical ARD), and identical-model SIMD block TRSM (`d = 6`, 5 interleaved reps per size). Per-probe numerical parity (16 common probes evaluated at BOTH mid-append [Step 7, `M-9`] and late-append [Step 15, `M-1`] active-incremental stages, with exact IEEE-754 ULP distance and FNV-1a bit-digest verification) is verified across every mathematically equivalent pair.')
    lines.append('')
    lines.append('| Archive M | V7 Hist (fit/pred ms) | V8 Compat (ms) | V8 SIMD-Only (ms) | V8 ARD-Full Ctrl (ms) | V8 Inc-Scalar (ms) | V8 Full (ms) | V7 Iso -> V8 Iso-Inc (ms) | Total Speedup (V7->V8 Full) |')
    lines.append('|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in res['gp_ablation']:
        v = r['variants']
        spd = v['v7_hist']['total_median_ms'] / v['v8_full']['total_median_ms']
        lines.append(
            f'| {r["m"]} | {v["v7_hist"]["fit_16_median_ms"]:.2f} / {v["v7_hist"]["pred_16x256_median_ms"]:.2f} | '
            f'{v["v8_compat"]["total_median_ms"]:.2f} | {v["v8_simd_only"]["total_median_ms"]:.2f} | '
            f'{v["v8_ard_full_ctrl"]["fit_16_median_ms"]:.2f} / {v["v8_ard_full_ctrl"]["pred_16x256_median_ms"]:.2f} | '
            f'{v["v8_inc_scalar"]["fit_16_median_ms"]:.2f} / {v["v8_inc_scalar"]["pred_16x256_median_ms"]:.2f} | '
            f'{v["v8_full"]["fit_16_median_ms"]:.2f} / {v["v8_full"]["pred_16x256_median_ms"]:.2f} | '
            f'{v["v7_iso"]["total_median_ms"]:.2f} -> {v["v8_iso_inc"]["total_median_ms"]:.2f} | '
            f'**{spd:.2f}x** |'
        )
    lines.append('')
    lines.append('### Multi-Stage Per-Probe Numerical Parity (`M = 512`, 16 Mid-Append [Step 7] + 16 Late-Append [Step 15] Active-Incremental Probes x 5 Reps, R2-B02)')
    lines.append('')
    lines.append('| Equivalent Pair | Max `|dmu|` | Max `|dvar|` | Max Rel Diff | Max ULP | Bit-Exact Digest |')
    lines.append('|---|---:|---:|---:|---:|---|')
    p512 = res['gp_ablation'][-1]['probe_parity']
    for pk in ('v7_hist__vs__v8_compat', 'v7_hist__vs__v8_simd_only', 'v8_ard_full_ctrl__vs__v8_inc_scalar',
               'v8_ard_full_ctrl__vs__v8_full', 'v7_iso__vs__v8_iso_inc'):
        pm = p512[pk]
        lbl = pk.replace('__vs__', ' vs ')
        lines.append(
            f'| `{lbl}` | {pm["max_abs_mu_diff"]:.3e} | {pm["max_abs_var_diff"]:.3e} | '
            f'{pm["max_rel_diff"]:.3e} | {pm["max_ulp_diff"]} | {"yes" if pm["bit_exact"] else "no"} |'
        )
    lines.append('')
    lines.append('### SIMD Block TRSM Tile-Width Sweep (`M = 256`, `d = 6`, Identical Posterior, Per-Probe Parity Verified)')
    lines.append('')
    lines.append('| Tile Width B | 1 | 2 | 3 | 4 | 7 | 8 | 15 | 16 |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    lines.append('| Median 16x256 Pred (ms) | ' + ' | '.join(f'{r["median_ms"]:.2f}' for r in res['tile_sweep']) + ' |')
    lines.append('| Speedup vs Scalar (B=1) | ' + ' | '.join(f'**{r["speedup_vs_scalar"]:.2f}x**' for r in res['tile_sweep']) + ' |')
    lines.append('')
    lines.append('### Preallocated Buffer Memory Footprint (`BatchBayesOpt`, C05)')
    lines.append('')
    lines.append('| Config `(C, M, q, d)` | GP Core (KiB) | Default `prior_kernel` Total (KiB) | `posterior_schur` Extra Buffers (KiB) | `posterior_schur` Total (KiB) |')
    lines.append('|---|---:|---:|---:|---:|')
    for mf in res['mem_footprint']:
        lines.append(
            f'| `({mf["C"]}, {mf["M"]}, {mf["q"]}, {mf["d"]})` | {mf["gp_bytes"] / 1024:.1f} | '
            f'{mf["prior_kernel_total_bytes"] / 1024:.1f} | {mf["schur_extra_bytes"] / 1024:.1f} | '
            f'{mf["schur_total_bytes"] / 1024:.1f} |'
        )
    lines.append('')

    lines.append('## 3. All 6 Surrogate Engines Paired A/B with Decomposed Timings (5 Seeds, AB/BA, F05, R2-E03)')
    lines.append('')
    lines.append('`batch_bo` compares default `prior_kernel` (V7.0.0) vs default `prior_kernel` (V8.0a). Timings are decomposed into measured solver phases (`build_ms`, `search_ms`, `extract_ms`) and their sum `total_ms` (excluding external benchmark-wrapper setup, not full OS process wall time).')
    lines.append('')
    lines.append('| Engine | Benchmark | Evals | V7 Search / Total (ms) | V8.0a Search / Total (ms) | Search Speedup | Total Speedup | V7 Feas Med Score | V8.0a Feas Med Score | V8.0a Inc/Full/Noop Fits |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in res['engines_ab']:
        tot_inc = sum(x['opt']['gp_incremental_fits'] for x in r['runs'])
        tot_full = sum(x['opt']['gp_full_fits'] for x in r['runs'])
        tot_noop = sum(x['opt']['gp_noop_fits'] for x in r['runs'])
        sfx = ' (HV)' if r['direction'] == 'max' else ''
        bsc = f'{r["base_median_score"]:.5g}{sfx}' if r['base_median_score'] is not None else 'n/a'
        osc = f'{r["opt_median_score"]:.5g}{sfx}' if r['opt_median_score'] is not None else 'n/a'
        lines.append(
            f'| `{r["engine"]}` | `{r["benchmark"]}` | {r["evals"]} | '
            f'{r["base_median_search_ms"]:.2f} / {r["base_median_total_ms"]:.2f} | '
            f'{r["opt_median_search_ms"]:.2f} / {r["opt_median_total_ms"]:.2f} | '
            f'**{r["search_speedup_median"]:.2f}x** | **{r["total_speedup_median"]:.2f}x** | '
            f'{bsc} | {osc} | {tot_inc}/{tot_full}/{tot_noop} |'
        )
    lines.append('')

    lines.append('## 4. ARD Amortization Cadence Sensitivity Sweep (A05, R2-E01)')
    lines.append('')
    lines.append('Covers all 6 surrogate engines (`bo`, `batch_bo`, `sa_lshade`, `sa_sepcma`, `cbo`, `sa_moead`) across `ard_refit_interval = 1` (V7 ARD frequency) vs V8.0a defaults vs aggressive cadences on strongly anisotropic (`aniso10`, `aniso32`), curved-valley (`rosenbrock10`), multimodal (`ackley10`, `hartmann6`), constrained (`spring`), multi-objective (`zdt1_6d`, HV), and frequent-eviction (`evict_hartmann6`, `max_archive = 48`) problems. Note: enabling `ard_refit_interval > 1` changes the statistical model and does not preserve V7 trajectories.')
    lines.append('')
    lines.append('| Engine / Benchmark | Evals | Cadence K | Med Score | Med Search (ms) | Mean Inc/Full Fits | Mean ARD Refits |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|')
    for row in res['ard_sweep']:
        for c in row['cadences']:
            ms_s = f'{c["median_score"]:.5g}' if c['median_score'] is not None else 'n/a'
            m_inc = statistics.mean(x['gp_incremental_fits'] for x in c['runs'])
            m_full = statistics.mean(x['gp_full_fits'] for x in c['runs'])
            m_ard = statistics.mean(x['gp_ard_refits'] for x in c['runs'])
            lines.append(
                f'| `{row["engine"]}` / `{row["benchmark"]}` | {row["evals"]} | {c["ard_refit_interval"]} | '
                f'{ms_s} | {c["median_search_ms"]:.2f} | {m_inc:.1f} / {m_full:.1f} | {m_ard:.1f} |'
            )
    lines.append('')

    lines.append('## 5. BatchBayesOpt Acquisition Qualification: 20-Seed Diversity Study (A01) & 2x3 Tie-Break Ablation (D02)')
    lines.append('')
    lines.append('Default `BatchBayesOptConfig::diversity_mode` remains `BatchDiversityMode::prior_kernel` (A01); `posterior_schur` is opt-in (greedy Kriging Believer, NOT joint Monte-Carlo $q$-EI). Normalized paired differences `(schur - prior) / IQR(prior)` are negative when `posterior_schur` improves on `prior_kernel`. Severe regression `> 0.25 IQR` denotes `(schur - prior) / IQR(prior) > 0.25` (NOT a 25% relative score degradation, R2-E02); 95% CIs are per-cell conditional paired bootstrap intervals (2,000 deterministic resamples, no multiple-comparison adjustment).')
    lines.append('')
    lines.append('| Benchmark | q | Prior-K Med (Default) | Schur Med (Opt-In) | None Med | Schur vs Prior-K W/T/L | Norm Diff Mean [95% CI] | Severe Reg (>0.25 IQR) | Prior-K / Schur `ask()` (ms) |')
    lines.append('|---|---:|---:|---:|---:|---|---|---:|---:|')
    for r in res['batch_diversity_ab']:
        mp = r['modes']['prior_kernel']
        ms = r['modes']['posterior_schur']
        mn = r['modes']['none']
        wp = r['schur_vs_prior_kernel_wtl']
        st = r['schur_vs_prior_stats']
        ci = st['norm_paired_diff_ci95']
        lines.append(
            f'| `{r["benchmark"]}` | {r["q"]} | {mp["median_score"]:.5g} | {ms["median_score"]:.5g} | {mn["median_score"]:.5g} | '
            f'{wp[0]}/{wp[1]}/{wp[2]} | {st["norm_paired_diff_mean"]:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | '
            f'{st["severe_regression_rate"] * 100:.0f}% | {mp["median_selection_ms"]:.2f} / {ms["median_selection_ms"]:.2f} |'
        )
    lines.append('')
    lines.append('### 2x3 Lexicographic LCB Tie-Break Causal Ablation (D02, R2-C03, 10 Seeds)')
    lines.append('')
    lines.append('When `tb = 1`, exact EI ties (both zero-EI and strictly positive-EI ties) are broken lexicographically by larger `-LCB` (`tb0 == tb1` below reflects the absence of exact EI ties on these continuous benchmarks; positive-EI tie divergence is verified deterministically in `audit_v8_0a_r2()`).')
    lines.append('')
    lines.append('| Benchmark | q | Prior-K (tb=0 / tb=1) | Schur (tb=0 / tb=1) | None (tb=0 / tb=1) |')
    lines.append('|---|---:|---:|---:|---:|')
    for r in res['batch_tiebreak_ablation']:
        c = r['cells']
        lines.append(
            f'| `{r["benchmark"]}` | {r["q"]} | '
            f'{c["prior_kernel_tb0"]["median_score"]:.5g} / {c["prior_kernel_tb1"]["median_score"]:.5g} | '
            f'{c["posterior_schur_tb0"]["median_score"]:.5g} / {c["posterior_schur_tb1"]["median_score"]:.5g} | '
            f'{c["none_tb0"]["median_score"]:.5g} / {c["none_tb1"]["median_score"]:.5g} |'
        )
    lines.append('')

    lines.append('## 6. ConstrainedBayesOpt Mixed-Plateau Causal Ablation (E01) & Unfavorable Cases (E02)')
    lines.append('')
    lines.append('Isolates `mixed_plateau_weighting = false` (V8 pure plateau exploration, identical ARD & block TRSM) vs `mixed_plateau_weighting = true` (V8 weighted) alongside pinned V7.0.0 (10 seeds each).')
    lines.append('')
    lines.append('| Benchmark | Evals | V7.0.0 Feas (/10, Med 1st) | V8 Pure Plateau (/10, Med 1st) | V8 Mixed-Weighted (/10, Med 1st) |')
    lines.append('|---|---:|---|---|---|')
    for r in res['constrained_plateau_ab']:
        def _fmt_p(cnt: int, med: Optional[float]) -> str:
            return f'{cnt}/10 ({med:.1f})' if med is not None else f'{cnt}/10 (n/a)'
        lines.append(
            f'| `{r["benchmark"]}` | {r["evals"]} | '
            f'{_fmt_p(r["base_feasible_count"], r["base_median_first_feasible_eval"])} | '
            f'{_fmt_p(r["opt_pure_feasible_count"], r["opt_pure_median_first_feasible_eval"])} | '
            f'**{_fmt_p(r["opt_mixed_feasible_count"], r["opt_mixed_median_first_feasible_eval"])}** |'
        )
    lines.append('')
    lines.append('### Unfavorable & Adversarial Plateau Cases (E02, V8 Pure vs V8 Mixed-Weighted, 10 Seeds)')
    lines.append('')
    lines.append('| Adversarial Case | Evals | V8 Pure Plateau (/10, Med 1st) | V8 Mixed-Weighted (/10, Med 1st) |')
    lines.append('|---|---:|---|---|')
    for r in res['constrained_plateau_adversarial']:
        def _fmt_a(cnt: int, med: Optional[float]) -> str:
            return f'{cnt}/10 ({med:.1f})' if med is not None else f'{cnt}/10 (n/a)'
        lines.append(
            f'| `{r["benchmark"]}` | {r["evals"]} | '
            f'{_fmt_a(r["opt_pure_feasible_count"], r["opt_pure_median_first_feasible_eval"])} | '
            f'{_fmt_a(r["opt_mixed_feasible_count"], r["opt_mixed_median_first_feasible_eval"])} |'
        )
    lines.append('')

    lines.append('## 7. Timed Deadline Reactivity: Cold-Refit (A03), Warm-Screening & Public Limits (R2-A01/A03), and Equal-Wall-Clock (F06)')
    lines.append('')
    lines.append('### 7a. Cold-Refit Timed Reactivity (`timed_reactivity_ab` & `timed_reactivity_schur`, 3 Seeds)')
    lines.append('')
    lines.append('Starts timed window immediately after LHS initialization (first step triggers cold GP refit). Every run verifies `delta_real_eval_calls == delta_engine_evaluations == started_before + started_after == completed_before + completed_after`, `0 <= started_before - completed_before <= 1`, and zero clock reads under `Budget(work)`.')
    lines.append('')
    lines.append('| Workload | Param | Budget (ms) | V7 Med / Max Overshoot (ms) | V8.0a Med / Max Overshoot (ms) | V7 / V8 Started After DL |')
    lines.append('|---|---:|---:|---:|---:|---:|')
    for r in res['timed_reactivity_ab']:
        lines.append(
            f'| `{r["kind"]}` | {r["param"]} | {r["budget_ms"]:.1f} | '
            f'{r["base_median_overshoot_ms"]:.2f} / {r["base_max_overshoot_ms"]:.2f} | '
            f'{r["opt_median_overshoot_ms"]:.2f} / {r["opt_max_overshoot_ms"]:.2f} | '
            f'{r["base_total_started_after_deadline"]} / {r["opt_total_started_after_deadline"]} |'
        )
    for r in res['timed_reactivity_schur']:
        lines.append(
            f'| `batch_schur_q` | {r["param"]} | {r["budget_ms"]:.1f} | n/a | '
            f'{r["median_overshoot_ms"]:.2f} / {r["max_overshoot_ms"]:.2f} | n/a / {r["total_started_after_deadline"]} |'
        )
    lines.append('')
    lines.append('### 7b. Warm-Screening Non-Vacuous Reactivity & Public-Limit Stress Cases (R2-A01, R2-A03, 3 Seeds)')
    lines.append('')
    lines.append('GP snapshot is pre-fitted and ready BEFORE the timed window (`snapshot_size_before == M`, `delta_gp_fit_attempts == 0`), proving execution directly exercises Block TRSM screening, multi-GP acquisition (`K=64`, `M_obj=16`), `M=2048` 100 us budgets, and `q=256` Schur conditioning (`tiles_started = tiles_completed + tiles_cancelled > 0`).')
    lines.append('')
    lines.append('| Workload | Param | Budget (ms) | Snap M | V7 Med / Max Ov (ms) | V8.0a Med / Max Ov (ms) | V8 Tiles (St/Co/Ca) | V8 SurrQ / AbSteps | V7 / V8 SA |')
    lines.append('|---|---:|---:|---:|---:|---:|---|---|---:|')
    for r in res['warm_screening_ab']:
        st_s = sum(x['opt']['delta_tiles_started'] for x in r['runs'])
        co_s = sum(x['opt']['delta_tiles_completed'] for x in r['runs'])
        ca_s = sum(x['opt']['delta_tiles_cancelled'] for x in r['runs'])
        sq_s = sum(x['opt']['delta_surrogate_queries'] for x in r['runs'])
        ab_s = sum(x['opt']['delta_abandoned_steps'] for x in r['runs'])
        snap_m = r['runs'][0]['opt']['snapshot_size_before']
        lines.append(
            f'| `{r["kind"]}` | {r["param"]} | {r["budget_ms"]:.1f} | {snap_m} | '
            f'{r["base_median_overshoot_ms"]:.2f} / {r["base_max_overshoot_ms"]:.2f} | '
            f'{r["opt_median_overshoot_ms"]:.2f} / {r["opt_max_overshoot_ms"]:.2f} | '
            f'{st_s}/{co_s}/{ca_s} | {sq_s} / {ab_s} | '
            f'{r["base_total_started_after_deadline"]} / {r["opt_total_started_after_deadline"]} |'
        )
    lines.append('')
    lines.append('| Schur Warm-Screen | q | Budget (ms) | Snap M | Med / Max Ov (ms) | Tiles (St/Co/Ca) | SelEntries / Slots / Upd(St/Co) / CondCa | SA |')
    lines.append('|---|---:|---:|---:|---:|---|---|---:|')
    for r in res['warm_screening_schur']:
        st_s = sum(x['delta_tiles_started'] for x in r['runs'])
        co_s = sum(x['delta_tiles_completed'] for x in r['runs'])
        ca_s = sum(x['delta_tiles_cancelled'] for x in r['runs'])
        se_s = sum(x['delta_schur_selection_entries'] for x in r['runs'])
        sl_s = sum(x['delta_schur_slots_selected'] for x in r['runs'])
        us_s = sum(x['delta_schur_updates_started'] for x in r['runs'])
        uc_s = sum(x['delta_schur_updates_completed'] for x in r['runs'])
        cc_s = sum(x['delta_schur_conditioning_cancellations'] for x in r['runs'])
        snap_m = r['runs'][0]['snapshot_size_before']
        lines.append(
            f'| `batch_schur_q` | {r["param"]} | {r["budget_ms"]:.1f} | {snap_m} | '
            f'{r["median_overshoot_ms"]:.2f} / {r["max_overshoot_ms"]:.2f} | '
            f'{st_s}/{co_s}/{ca_s} | {se_s} / {sl_s} / {us_s}/{uc_s} / {cc_s} | '
            f'{r["total_started_after_deadline"]} |'
        )
    lines.append('')
    lines.append('### 7c. Equal-Wall-Clock V7.0.0 vs V8.0a (Strictly Deadline-Admissible & Post-Return Witnesses, 3 Engines x 3 Budgets x 2 Delays, 5 Seeds/Cell, F06/R2-D02/R2-E04)')
    lines.append('')
    lines.append('Reports feasible admissible run counts (`feas/5`) before conditional medians; both admissible and post-return witnesses are independently re-evaluated in pure Python with monotonicity and Pareto dominance checks (these 18 cells are conditioned on 3 specific engine/benchmark pairs, not a universal dominance claim).')
    lines.append('')
    lines.append('| Engine / Bench | Budget | Delay | V7 Adm Feas & Med (Comp Before DL) | V8.0a Adm Feas & Med (Comp Before DL) | V7 / V8 Max Overshoot (ms) | V7 / V8 Post-Return Final Score |')
    lines.append('|---|---:|---:|---|---|---:|---|')
    for r in res['equal_wallclock_ab']:
        def _fs(v: Optional[float]) -> str:
            return f'{v:.5g}' if v is not None else 'n/a'
        bv, ov = r['base_median_admissible_score'], r['opt_median_admissible_score']
        bs_s, os_s = _fs(bv), _fs(ov)
        if bv is not None and ov is not None and bv != ov:
            opt_better = (ov < bv) if r['direction'] == 'min' else (ov > bv)
            if opt_better:
                os_s = f'**{os_s}**'
            else:
                bs_s = f'**{bs_s}**'
        lines.append(
            f'| `{r["engine"]}` / `{r["benchmark"]}` | {r["budget_ms"]:.0f} ms | {r["delay_us"]} us | '
            f'{r["base_admissible_feasible_count"]}/5, {bs_s} ({r["base_median_completed_before"]:.0f} ev) | '
            f'{r["opt_admissible_feasible_count"]}/5, {os_s} ({r["opt_median_completed_before"]:.0f} ev) | '
            f'{r["base_max_overshoot_ms"]:.2f} / {r["opt_max_overshoot_ms"]:.2f} | '
            f'{_fs(r["base_median_final_score"])} / {_fs(r["opt_median_final_score"])} |'
        )
    lines.append('')

    lines.append('## 8. Contracts, Numerical Accuracy & Scope Boundaries')
    lines.append('')
    lines.append('- **Numerical accuracy (B02, R2-B02/B04)**: `RankGpModel` shares a single `factor_cholesky_row()` helper between incremental and full paths; factorization residual $\\|L L^\\top - (K + \\sigma_n^2 I)\\|_\\infty < 10^{-12}$ and linear-system residual $\\|(K + \\sigma_n^2 I)\\alpha - y_{\\text{warped}}\\|_\\infty < 10^{-11}$ are verified against an independent dense Cholesky oracle, with `<= 4 ULP` enforced across all compilers in `audit_v8_0a_r1()` (0-ULP observed locally on identical-path AppleClang 21 and GCC 16 builds). Canonical ordered `kernel_corr()` guarantees bit-exact symmetry `k(a,b) == k(b,a)` and exact `k(a,a) == 1.0`, while factorization uses materialized pre-scaled archive coordinates (cross-path differences bounded by covariance residual tests).')
    lines.append('- **Escalated-nugget & cancellation contract (B03/B04/B05, R2-B03)**: incremental appends continue at `active_nugget()` (Cauchy interlacing) and fall back cleanly to full Cholesky restarting from `max(1e-9, cfg.nugget)` on instability; cancelling prior to full-Cholesky invalidation preserves every committed snapshot field and prediction bit-exactly; `fit_with_cancel()` returning `FitStatus::success` satisfies exact conservation `full_fits() + incremental_fits() + noop_fits() == gp_fits`. TRSM cancellation is swept across entry, kernel, TRSM, and finalization phases for all tile widths `1..16` with `BlockScratch` reuse and padding-sentinel verification in `audit_v8_0a_r2()`.')
    lines.append('- **Batch Schur hybrid fallback & tie-break contracts (C04, R2-C02/C03, R2-A02)**: on Schur numerical anomaly at slot `s`, `select_batch_from_pool()` executes a deterministic hybrid fallback retaining Schur conditioning from already-committed slots `< s` and switching to `prior_kernel` penalization from failing slot `s` onward (Pass 2 is an indivisible atomic commit, verified against a hybrid reference oracle + premature-Pass-1 mutation detector in `audit_v8_0a_r2()`). Under timed budgets, `BatchBayesOpt` routes active candidates in history-filtered sparse tiles through interruptible `count = 1` block TRSM (`R2-A02`). Lexicographic LCB tie-breaking resolves all exact EI ties (both zero-EI and strictly positive-EI).')
    lines.append('- **API & migration contracts (C01/C02/D03/E03)**: `predict_block*` requires disjoint buffers, leaves stride padding `[fitted_size()..v_stride-1]` untouched, and performs zero clock reads under `Budget(work)`. `posterior_cov_from_v()` requires whitened vectors from the active committed snapshot. `BatchBayesOpt::run()` dispatches through `invoke_eval_const()` whenever `evaluate() const` is available (matching `run_parallel()`). `ConstrainedBayesOpt` falls back deterministically to `argmax sum_plateau_sd` (or `0.5 / K` scaled mean finite log-PoF) if all candidates saturate to `-inf`.')
    lines.append('')
    return '\n'.join(lines) + '\n'


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, default=REPO)
    p.add_argument('--check', action='store_true')
    p.add_argument('--check-md', action='store_true')
    p.add_argument('--verify-git-ref', action='store_true')
    args = p.parse_args()

    repo = args.repo.resolve()
    res_path = repo / 'benchmarks/v8_0a/results.json'
    out_path = repo / 'docs/REPORT-V8-0a.md'
    res = json.loads(res_path.read_text(encoding='utf-8'))
    rendered = verify_and_render(repo, res, verify_git_ref=args.verify_git_ref)
    if args.check:
        if args.check_md:
            if not out_path.exists():
                raise ValueError(f'missing report {out_path}')
            if out_path.read_text(encoding='utf-8') != rendered:
                raise ValueError(f'{out_path} out of sync with {res_path}')
        print(json.dumps({
            'status': 'ok',
            'sections': 8,
            'sources_digest': res['provenance']['sources_digest'],
            'baseline_git_sha': res['provenance']['baseline_git_sha'],
        }, indent=2))
    else:
        out_path.write_text(rendered, encoding='utf-8')
        print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()
