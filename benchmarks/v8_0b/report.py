#!/usr/bin/env python3
"""V8.0b Round-2 Consolidated paired A/B qualification runner, pure-Python verifier,
and English Markdown report generator (schema v8_0b_v3).

Separates internal authenticity/integrity verification (`verify_results`, accepting authentic
unfavorable runs while rejecting all tampering, physical violations, and trace inconsistencies)
from qualification gates (`evaluate_qualification_gates`, enforced via `--strict-qual` / `--run`, G05/R2-D01).
"""
import argparse
import hashlib
import heapq
import json
import math
import os
import platform
import statistics
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[2]
V80B_DIR = REPO / 'benchmarks/v8_0b'
REPORT_MD = REPO / 'docs/REPORT-V8-0b.md'

V8_0B_MANIFEST: Dict[str, Any] = {
    'schema_version': 'v8_0b_v3',
    'baseline_git_sha': '4c87f960ab144474514b8cbcf6631ab2d254bc85',
    'baseline_headers_digest': '25477d957b294ce087d071a8871b354e9c2846d81004147be41ad03285423308',
    'pool_cases': [
        # (bench, q, threads, threads_b, slice_work, total_evals, delay_us, label)
        ('hartmann6', 4, 4, 0, 4, 4, 0, 'single_call_4'),
        ('hartmann6', 4, 4, 0, 4, 8, 0, 'two_calls_8'),
        ('hartmann6', 4, 4, 0, 120, 120, 0, 'single_large_120'),
        ('hartmann6', 4, 4, 0, 4, 120, 0, 'sliced_30x4_0us'),
        ('hartmann6', 4, 4, 0, 4, 120, 100, 'sliced_30x4_100us'),
        ('hartmann6', 8, 8, 0, 8, 128, 0, 'sliced_16x8_0us'),
        ('hartmann6', 8, 8, 0, 8, 128, 100, 'sliced_16x8_100us'),
        ('ackley10', 4, 4, 0, 2, 96, 0, 'sliced_48x2_10d'),
        ('hartmann6', 4, 4, 2, 4, 64, 0, 'variable_width_4_2'),
    ],
    'pool_seeds': [8701, 8702, 8703, 8704, 8705],
    'bimodal_cases': [
        ('hartmann6', 4),
        ('hartmann6', 8),
        ('ackley10', 4),
        ('ackley10', 8),
    ],
    'bimodal_modes': ['sync_prior', 'sync_schur', 'async_prior', 'async_schur', 'async_none'],
    'bimodal_profile': 'bimodal_det_25_1_20',
    'bimodal_budget_ms': 120.0,
    'bimodal_seeds': list(range(8711, 8721)),
    'timed_ask_cases': [
        ('hartmann6', 4),
        ('ackley10', 8),
    ],
    'timed_ask_modes': ['sync_prior', 'sync_schur', 'async_prior', 'async_schur'],
    'timed_ask_seeds': [8711, 8712, 8713, 8714, 8715],
    'latency_regime_cases': [
        # (profile, budget_ms)
        ('constant_5ms', 120.0),
        ('bimodal_prng_5_1_20', 120.0),
        ('bimodal_prng_25_1_5', 120.0),
        ('bimodal_prng_50_1_20', 120.0),
        ('longtail_1_40', 120.0),
        ('spatial_x0_1_20', 120.0),
        ('cheap_50us', 60.0),
    ],
    'latency_regime_modes': ['sync_prior', 'async_prior', 'async_schur'],
    'latency_regime_seeds': [8721, 8722, 8723, 8724, 8725],
    'discrete_cases': [
        ('hartmann6', 4),
        ('hartmann6', 8),
        ('ackley10', 4),
        ('ackley10', 8),
        ('rosenbrock10', 4),
        ('rosenbrock10', 8),
    ],
    'discrete_modes': ['sync_prior', 'sync_schur', 'async_prior', 'async_schur', 'async_none'],
    'discrete_total_evals': 120,
    'discrete_fast_ms': 1.0,
    'discrete_slow_ms': 20.0,
    'discrete_seeds': list(range(8731, 8751)),
    'discrete_q1_cases': [
        # (bench, init_samples)
        ('hartmann6', 8),
        ('hartmann6', 10),
        ('ackley10', 8),
        ('ackley10', 10),
    ],
    'discrete_q1_evals': 60,
    'discrete_q1_seeds': [8751, 8752, 8753, 8754, 8755],
    'timed_busy_cases': [
        # (M, B, C, mode, budget_ms, target_phase)
        # R2-D01: explicit target_phase per cell (None, 'tile_cancel', 'screening_cancel', 'factor_cancel', 'projection_cancel', 'slot_select_cancel')
        (64, 4, 256, 'posterior_schur', 0.1, 'tile_cancel'),
        (64, 16, 256, 'posterior_schur', 0.1, 'tile_cancel'),
        (64, 128, 256, 'posterior_schur', 0.5, 'factor_cancel'),
        (64, 255, 256, 'posterior_schur', 1.0, 'factor_cancel'),
        (64, 255, 256, 'prior_kernel', 1.0, None),
        (256, 64, 256, 'posterior_schur', 1.0, 'tile_cancel'),
        (256, 255, 256, 'posterior_schur', 1.3, 'screening_cancel'),
        (256, 64, 256, 'posterior_schur', 2.0, 'projection_cancel'),
        (512, 16, 256, 'posterior_schur', 1.0, 'tile_cancel'),
        (512, 16, 256, 'prior_kernel', 1.0, 'tile_cancel'),
        (1024, 64, 256, 'posterior_schur', 1.0, 'tile_cancel'),
        (2048, 128, 256, 'posterior_schur', 1.0, 'tile_cancel'),
        (2048, 255, 256, 'posterior_schur', 5.0, 'tile_cancel'),
        (64, 32, 4096, 'posterior_schur', 1.0, 'tile_cancel'),
        (64, 32, 4096, 'prior_kernel', 1.0, 'tile_cancel'),
    ],
    'timed_busy_seeds': [8761, 8762, 8763],
    'high_concurrency_bs': [1, 4, 16, 64, 128, 255],
    'high_concurrency_modes': ['prior_kernel', 'posterior_schur', 'none'],
    'high_concurrency_M': 64,
    'high_concurrency_C': 256,
    'high_concurrency_reps': 15,
    'high_concurrency_seed': 8768,
    'late_reply_qs': [4, 8],
    'late_reply_total_evals': 60,
    'late_reply_target_cancels': 12,
    'late_reply_seeds': [8771, 8772, 8773, 8774, 8775],
    'nonregression_subtests': ['fixed_prior', 'fixed_schur', 'sync_ask_tell', 'exc_recovery', 'timed_15ms'],
    'nonregression_seeds': [8781, 8782, 8783],
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compute_headers_digest(include_dir: Path) -> str:
    h = hashlib.sha256()
    files = sorted(p.relative_to(include_dir.parent).as_posix() for p in include_dir.rglob('*') if p.is_file())
    for rel in files:
        h.update(rel.encode('utf-8'))
        h.update(b'\0')
        h.update((include_dir.parent / rel).read_bytes())
    return h.hexdigest()


def compute_git_headers_digest(repo: Path, sha: str) -> str:
    files = subprocess.check_output(
        ['git', '-C', str(repo), 'ls-tree', '-r', '--name-only', sha, 'include'],
        text=True,
    ).splitlines()
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.encode('utf-8'))
        h.update(b'\0')
        h.update(subprocess.check_output(['git', '-C', str(repo), 'show', f'{sha}:{f}']))
    return h.hexdigest()


def is_hex16(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 16 and all(c in '0123456789abcdef' for c in s)


def is_hex40(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 40 and all(c in '0123456789abcdef' for c in s)


def is_hex64(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 64 and all(c in '0123456789abcdef' for c in s)


def nonneg_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def finite_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# ============================================================================
# Pure-Python Independent Objective Evaluators & Statistical Helpers
# ============================================================================

def py_eval_hartmann6(x: List[float]) -> float:
    require(isinstance(x, list) and len(x) == 6, 'hartmann6 dim mismatch')
    for v in x:
        require(finite_num(v) and 0.0 <= float(v) <= 1.0, 'hartmann6 out of bounds')
    alpha = [1.0, 1.2, 3.0, 3.2]
    A = [
        [10.0, 3.0, 17.0, 3.5, 1.7, 8.0],
        [0.05, 10.0, 17.0, 0.1, 8.0, 14.0],
        [3.0, 3.5, 17.0, 10.0, 17.0, 8.0],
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
        inner = 0.0
        for j in range(6):
            d = float(x[j]) - P[i][j]
            inner -= A[i][j] * d * d
        outer -= alpha[i] * math.exp(inner)
    return outer


def py_eval_ackley10(x: List[float]) -> float:
    require(isinstance(x, list) and len(x) == 10, 'ackley10 dim mismatch')
    for v in x:
        require(finite_num(v) and -5.0 <= float(v) <= 5.0, 'ackley10 out of bounds')
    two_pi = 2.0 * math.pi
    s1 = 0.0
    s2 = 0.0
    for v in x:
        z = float(v) - 0.7
        s1 += z * z
        s2 += math.cos(two_pi * z)
    return -20.0 * math.exp(-0.2 * math.sqrt(s1 / 10.0)) - math.exp(s2 / 10.0) + 20.0 + math.e


def py_eval_rosenbrock10(x: List[float]) -> float:
    require(isinstance(x, list) and len(x) == 10, 'rosenbrock10 dim mismatch')
    for v in x:
        require(finite_num(v) and -2.0 <= float(v) <= 2.0, 'rosenbrock10 out of bounds')
    s = 0.0
    for i in range(9):
        t1 = float(x[i + 1]) - float(x[i]) * float(x[i])
        t2 = 1.0 - float(x[i])
        s += 100.0 * t1 * t1 + t2 * t2
    return s


def bench_bounds0(bench: str) -> Tuple[float, float]:
    if bench == 'hartmann6':
        return (0.0, 1.0)
    if bench == 'ackley10':
        return (-5.0, 5.0)
    if bench == 'rosenbrock10':
        return (-2.0, 2.0)
    raise ValueError(f'unknown benchmark: {bench}')


def py_eval_bench(bench: str, x: List[float]) -> float:
    if bench == 'hartmann6':
        return py_eval_hartmann6(x)
    if bench == 'ackley10':
        return py_eval_ackley10(x)
    if bench == 'rosenbrock10':
        return py_eval_rosenbrock10(x)
    raise ValueError(f'unknown benchmark: {bench}')


def check_witness(bench: str, score: Any, x: Any, ctx: str) -> None:
    require(finite_num(score), f'{ctx}: non-finite score')
    ref = py_eval_bench(bench, x)
    tol = 1e-10 * max(1.0, abs(ref))
    require(abs(float(score) - ref) <= tol, f'{ctx}: witness mismatch reported={score} vs py={ref}')


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def med(vals: List[float]) -> float:
    return float(statistics.median(vals))


def bit_equal_float(a: Any, b: Any) -> bool:
    return finite_num(a) and finite_num(b) and struct.pack('<d', float(a)) == struct.pack('<d', float(b))


def bit_equal_vec(a: Any, b: Any) -> bool:
    return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(bit_equal_float(x, y) for x, y in zip(a, b))


def trajectory_parity(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return (
        a.get('evaluations') == b.get('evaluations') and
        a.get('real_eval_calls') == b.get('real_eval_calls') and
        a.get('real_eval_attempts') == b.get('real_eval_attempts') and
        a.get('real_eval_successes') == b.get('real_eval_successes') and
        a.get('real_eval_failures') == b.get('real_eval_failures') and
        a.get('surrogate_queries') == b.get('surrogate_queries') and
        a.get('x_multiset_xor') == b.get('x_multiset_xor') and
        a.get('x_multiset_sum') == b.get('x_multiset_sum') and
        a.get('y_multiset_xor') == b.get('y_multiset_xor') and
        a.get('y_multiset_sum') == b.get('y_multiset_sum') and
        a.get('slice_commit_count_fp') == b.get('slice_commit_count_fp') and
        a.get('incumbent_trace_fp') == b.get('incumbent_trace_fp') and
        bit_equal_float(a.get('best_score'), b.get('best_score')) and
        bit_equal_vec(a.get('best_x'), b.get('best_x'))
    )


def ordered_commit_parity(a: Dict[str, Any], b: Dict[str, Any], expected_evals: int) -> bool:
    return (
        is_hex16(a.get('commit_order_fp')) and
        is_hex16(b.get('commit_order_fp')) and
        a.get('commit_order_fp') == b.get('commit_order_fp') and
        a.get('commit_order_count') == expected_evals and
        b.get('commit_order_count') == expected_evals
    )


def paired_stats_min(a: List[float], b: List[float], eps: float = 1e-12) -> Dict[str, Any]:
    """Deterministic paired statistics for minimization (negative diff favors `a` over `b`)."""
    n = len(a)
    require(n == len(b) and n > 0, 'paired_stats_min length mismatch')
    w = t = l = 0
    diffs = []
    for x, y in zip(a, b):
        if x < y - eps:
            w += 1
        elif y < x - eps:
            l += 1
        else:
            t += 1
        diffs.append(float(x) - float(y))
    sb = sorted(float(y) for y in b)
    q25 = sb[n // 4]
    q75 = sb[(3 * n) // 4]
    scale = q75 - q25
    if scale <= 1e-9:
        scale = max(1e-9, med([abs(v) for v in sb]))
    ndiffs = [d / scale for d in diffs]
    sev_rate = sum(1 for nd in ndiffs if nd > 0.5) / float(n)

    # Deterministic 2,000-resample LCG bootstrap 95% CI on median normalized paired diff
    state = 0x5EED80B123456789
    boots: List[float] = []
    for _ in range(2000):
        samp = []
        for _ in range(n):
            state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
            idx = (state >> 32) % n
            samp.append(ndiffs[idx])
        boots.append(med(samp))
    boots.sort()
    return {
        'wtl': [w, t, l],
        'median_diff': med(diffs),
        'scale': scale,
        'norm_diff_median': med(ndiffs),
        'norm_diff_ci95': [boots[50], boots[1949]],
        'severe_regression_rate': sev_rate,
    }


def replay_discrete_schedule(q: int, is_async: bool, total_evals: int, fast_ms: float, slow_ms: float) -> Tuple[float, float]:
    """Independently replays the exact deterministic 25%-slow zero-overhead schedule in pure Python."""
    seq = 0
    busy_sum = 0.0
    if not is_async:
        t = 0.0
        done = 0
        while done < total_evals:
            rem = min(q, total_evals - done)
            bmax = 0.0
            for _ in range(rem):
                lat = slow_ms if ((seq & 3) == 0) else fast_ms
                seq += 1
                busy_sum += lat
                if lat > bmax:
                    bmax = lat
            t += bmax
            done += rem
        return t, busy_sum
    pq: List[Tuple[float, int]] = []
    gen = 0
    t = 0.0
    completed = 0
    while len(pq) < q and completed + len(pq) < total_evals:
        lat = slow_ms if ((seq & 3) == 0) else fast_ms
        seq += 1
        busy_sum += lat
        gen += 1
        heapq.heappush(pq, (t + lat, gen))
    while pq:
        fin, _ = heapq.heappop(pq)
        t = fin
        completed += 1
        while len(pq) < q and completed + len(pq) < total_evals:
            lat = slow_ms if ((seq & 3) == 0) else fast_ms
            seq += 1
            busy_sum += lat
            gen += 1
            heapq.heappush(pq, (t + lat, gen))
    return t, busy_sum


def expected_pool_spawns(persist: int, q: int, threads: int, threads_b: int, slices: int) -> Tuple[int, int]:
    if persist < 0 or q <= 1:
        return 0, 0
    if persist == 0:
        sp = sum(1 for sl in range(slices) if ((threads_b if (threads_b > 0 and ((sl // 4) & 1) == 1) else threads) > 1))
        return sp, 0
    sp = 0
    ru = 0
    cur_w = 0
    for sl in range(slices):
        th = threads_b if (threads_b > 0 and ((sl // 4) & 1) == 1) else threads
        if th <= 1:
            continue
        nw = min(th, q) - 1
        if cur_w != nw:
            sp += 1
            cur_w = nw
        else:
            ru += 1
    return sp, ru


# ============================================================================
# Campaign Runner
# ============================================================================

def run_json(exe: Path, args: List[str]) -> Dict[str, Any]:
    out = subprocess.check_output([str(exe)] + args, text=True).strip()
    return json.loads(out)


def summarize_wallclock_runs(mruns: List[Dict[str, Any]]) -> Dict[str, Any]:
    phys_scores = [r['phys_admissible_score'] for r in mruns if r['has_phys_admissible']]
    comm_scores = [r['committed_admissible_score'] for r in mruns if r['has_committed_admissible']]
    return {
        'runs': mruns,
        'median_completed_before': med([r['completed_before_deadline'] for r in mruns]),
        'median_committed_before': med([r['committed_before_deadline'] for r in mruns]),
        'median_window_utilization': med([r['window_utilization'] for r in mruns]),
        'median_full_drain_utilization': med([r['full_drain_utilization'] for r in mruns]),
        'median_acq_ms_sum': med([r['acq_ms_sum'] for r in mruns]),
        'median_abandoned_acq_ms': med([r['abandoned_acq_ms_sum'] for r in mruns]),
        'max_coord_overshoot_ms': max(r['coord_overshoot_ms'] for r in mruns),
        'phys_admissible_count': len(phys_scores),
        'median_phys_admissible_score': med(phys_scores) if phys_scores else None,
        'committed_admissible_count': len(comm_scores),
        'median_committed_admissible_score': med(comm_scores) if comm_scores else None,
        'mean_min_busy_norm_dist': statistics.mean([r['mean_min_busy_norm_dist'] for r in mruns]),
        'total_dispatched_after_deadline': sum(r['dispatched_after_deadline'] for r in mruns),
        'total_started_after_deadline': sum(r['started_after_deadline'] for r in mruns),
        'total_proposals_abandoned_pre_dispatch': sum(r['proposals_abandoned_pre_dispatch'] for r in mruns),
    }


def run_campaign(cxx: str) -> Dict[str, Any]:
    base_sha = V8_0B_MANIFEST['baseline_git_sha']
    base_digest = compute_git_headers_digest(REPO, base_sha)
    require(base_digest == V8_0B_MANIFEST['baseline_headers_digest'],
            f'baseline headers digest mismatch: {base_digest}')
    opt_digest = compute_headers_digest(REPO / 'include')
    qual_cpp = V80B_DIR / 'qual.cpp'
    qual_sha = sha256_file(qual_cpp)
    compiler_ver = subprocess.check_output([cxx, '--version'], text=True).splitlines()[0].strip()

    with tempfile.TemporaryDirectory(prefix='libga-v80b-qual-') as td_raw:
        td = Path(td_raw)
        base_inc = td / 'base_inc'
        base_inc.mkdir()
        files = subprocess.check_output(
            ['git', '-C', str(REPO), 'ls-tree', '-r', '--name-only', base_sha, 'include'],
            text=True,
        ).splitlines()
        for f in files:
            dst = base_inc / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(subprocess.check_output(['git', '-C', str(REPO), 'show', f'{base_sha}:{f}']))
        require(compute_headers_digest(base_inc / 'include') == base_digest, 'extracted baseline include mismatch')

        base_bin = td / 'qual_base'
        opt_bin = td / 'qual_opt'
        common_flags = ['-std=c++17', '-O3', '-Wall', '-Wextra', '-Wpedantic', '-Werror', '-pthread']
        subprocess.check_call([cxx] + common_flags + ['-DV80B_BASELINE', f'-I{base_inc / "include"}', str(qual_cpp), '-o', str(base_bin)])
        subprocess.check_call([cxx] + common_flags + ['-DV80B_OPT', f'-I{REPO / "include"}', str(qual_cpp), '-o', str(opt_bin)])

        base_bin_sha = sha256_file(base_bin)
        opt_bin_sha = sha256_file(opt_bin)
        require(base_bin_sha != opt_bin_sha, 'baseline and opt binaries unexpectedly identical')

        # 1. Persistent vs Ephemeral vs Sequential Pool AB/BA (D02 + D03)
        print('Running Exp 1: Persistent vs Ephemeral vs Sequential Pool (D02/D03)...', flush=True)
        pool_ab: List[Dict[str, Any]] = []
        for bench, q, threads, threads_b, slice_work, total_evals, delay_us, label in V8_0B_MANIFEST['pool_cases']:
            runs = []
            for idx, seed in enumerate(V8_0B_MANIFEST['pool_seeds']):
                order = ['seq', 'base', 'ephem', 'pers'] if (idx % 2 == 0) else ['pers', 'ephem', 'base', 'seq']
                rec: Dict[str, Any] = {'seed': seed, 'order': order}
                for tag in order:
                    if tag == 'seq':
                        rec['seq'] = run_json(opt_bin, ['pool_slice', bench, str(q), str(threads), str(threads_b), str(slice_work), str(total_evals), str(delay_us), str(seed), '-1'])
                    elif tag == 'base':
                        rec['base'] = run_json(base_bin, ['pool_slice', bench, str(q), str(threads), str(threads_b), str(slice_work), str(total_evals), str(delay_us), str(seed), '0'])
                    elif tag == 'ephem':
                        rec['ephem'] = run_json(opt_bin, ['pool_slice', bench, str(q), str(threads), str(threads_b), str(slice_work), str(total_evals), str(delay_us), str(seed), '0'])
                    else:
                        rec['pers'] = run_json(opt_bin, ['pool_slice', bench, str(q), str(threads), str(threads_b), str(slice_work), str(total_evals), str(delay_us), str(seed), '1'])
                rec['full_parity_pers_vs_base'] = trajectory_parity(rec['pers'], rec['base'])
                rec['full_parity_ephem_vs_base'] = trajectory_parity(rec['ephem'], rec['base'])
                rec['full_parity_seq_vs_base'] = trajectory_parity(rec['seq'], rec['base'])
                rec['ordered_commit_parity_pers_vs_seq'] = ordered_commit_parity(rec['pers'], rec['seq'], total_evals)
                rec['ordered_commit_parity_ephem_vs_seq'] = ordered_commit_parity(rec['ephem'], rec['seq'], total_evals)
                runs.append(rec)
            b_search = med([r['base']['search_ms'] for r in runs])
            e_search = med([r['ephem']['search_ms'] for r in runs])
            p_search = med([r['pers']['search_ms'] for r in runs])
            b_life = med([r['base']['lifecycle_total_ms'] for r in runs])
            e_life = med([r['ephem']['lifecycle_total_ms'] for r in runs])
            p_life = med([r['pers']['lifecycle_total_ms'] for r in runs])
            pool_ab.append({
                'label': label, 'bench': bench, 'q': q, 'threads': threads, 'threads_b': threads_b,
                'slice_work': slice_work, 'total_evals': total_evals, 'delay_us': delay_us,
                'runs': runs,
                'base_median_search_ms': b_search,
                'ephem_median_search_ms': e_search,
                'pers_median_search_ms': p_search,
                'base_median_lifecycle_ms': b_life,
                'ephem_median_lifecycle_ms': e_life,
                'pers_median_lifecycle_ms': p_life,
                'pers_median_first_call_ms': med([r['pers']['first_call_ms'] for r in runs]),
                'pers_median_post_warmup_ms': med([r['pers']['post_warmup_slices_ms'] for r in runs]),
                'pers_median_shutdown_ms': med([r['pers']['shutdown_ms'] for r in runs]),
                'search_speedup_vs_base': b_search / p_search,
                'lifecycle_speedup_vs_base': b_life / p_life,
                'lifecycle_speedup_vs_ephem': e_life / p_life,
                'max_post_warmup_allocs_pers': max(r['pers']['post_warmup_allocs'] for r in runs),
                'all_full_parity': all(r['full_parity_pers_vs_base'] and r['full_parity_ephem_vs_base'] and r['full_parity_seq_vs_base'] for r in runs),
                'all_ordered_commit_parity': all(r['ordered_commit_parity_pers_vs_seq'] and r['ordered_commit_parity_ephem_vs_seq'] for r in runs),
            })

        # 2a. Real Multi-Threaded Bimodal Wall-Clock + Event Traces (E01/E03/G01/G02/G03)
        print('Running Exp 2a: Real Multi-Threaded Bimodal Wall-Clock + Event Traces...', flush=True)
        bimodal_ab: List[Dict[str, Any]] = []
        b_ms = V8_0B_MANIFEST['bimodal_budget_ms']
        prof = V8_0B_MANIFEST['bimodal_profile']
        for bench, q in V8_0B_MANIFEST['bimodal_cases']:
            modes_data: Dict[str, Any] = {}
            for mode in V8_0B_MANIFEST['bimodal_modes']:
                mruns = [
                    run_json(opt_bin, ['bimodal_wallclock', bench, str(q), mode, str(b_ms), prof, '0', '0.0', str(seed)])
                    for seed in V8_0B_MANIFEST['bimodal_seeds']
                ]
                modes_data[mode] = summarize_wallclock_runs(mruns)
            sp_med = modes_data['sync_prior']['median_completed_before']
            ss_med = modes_data['sync_schur']['median_completed_before']
            bimodal_ab.append({
                'bench': bench, 'q': q, 'budget_ms': b_ms, 'profile': prof, 'timed_ask': 0,
                'modes': modes_data,
                'throughput_ratio_async_prior_vs_sync_prior': (modes_data['async_prior']['median_completed_before'] / sp_med) if sp_med > 0.0 else None,
                'throughput_ratio_async_schur_vs_sync_schur': (modes_data['async_schur']['median_completed_before'] / ss_med) if ss_med > 0.0 else None,
            })

        # 2b. Timed-Ask Cooperative Acquisition Comparison (E02)
        print('Running Exp 2b: Timed-Ask vs Untimed-Ask Cooperative Acquisition (E02)...', flush=True)
        timed_ask_ab: List[Dict[str, Any]] = []
        for bench, q in V8_0B_MANIFEST['timed_ask_cases']:
            modes_data = {}
            for mode in V8_0B_MANIFEST['timed_ask_modes']:
                mruns = [
                    run_json(opt_bin, ['bimodal_wallclock', bench, str(q), mode, str(b_ms), prof, '1', '0.0', str(seed)])
                    for seed in V8_0B_MANIFEST['timed_ask_seeds']
                ]
                modes_data[mode] = summarize_wallclock_runs(mruns)
            sp_med = modes_data['sync_prior']['median_completed_before']
            ss_med = modes_data['sync_schur']['median_completed_before']
            timed_ask_ab.append({
                'bench': bench, 'q': q, 'budget_ms': b_ms, 'profile': prof, 'timed_ask': 1,
                'modes': modes_data,
                'throughput_ratio_async_prior_vs_sync_prior': (modes_data['async_prior']['median_completed_before'] / sp_med) if sp_med > 0.0 else None,
                'throughput_ratio_async_schur_vs_sync_schur': (modes_data['async_schur']['median_completed_before'] / ss_med) if ss_med > 0.0 else None,
            })

        # 2c. Non-Tautological Dispatch Delay Probe (E01): 15ms delay before mutex lock MUST detect dispatched_after_deadline >= 1!
        print('Running Exp 2c: Non-Tautological Dispatch Delay Probe (E01)...', flush=True)
        dispatch_delay_probe = run_json(opt_bin, [
            'bimodal_wallclock', 'hartmann6', '4', 'async_prior', '25.0', 'constant_5ms', '0', '15.0', '8799'
        ])

        # 3. Latency Regime Controls (E04)
        print('Running Exp 3: Latency Regime Controls (E04)...', flush=True)
        latency_regimes: List[Dict[str, Any]] = []
        for rprof, rbud in V8_0B_MANIFEST['latency_regime_cases']:
            modes_data = {}
            for mode in V8_0B_MANIFEST['latency_regime_modes']:
                mruns = [
                    run_json(opt_bin, ['bimodal_wallclock', 'hartmann6', '4', mode, str(rbud), rprof, '1', '0.0', str(seed)])
                    for seed in V8_0B_MANIFEST['latency_regime_seeds']
                ]
                modes_data[mode] = summarize_wallclock_runs(mruns)
            sp_med = modes_data['sync_prior']['median_completed_before']
            latency_regimes.append({
                'bench': 'hartmann6', 'q': 4, 'profile': rprof, 'budget_ms': rbud, 'timed_ask': 1,
                'modes': modes_data,
                'throughput_ratio_async_prior_vs_sync_prior': (modes_data['async_prior']['median_completed_before'] / sp_med) if sp_med > 0.0 else None,
                'throughput_ratio_async_schur_vs_sync_prior': (modes_data['async_schur']['median_completed_before'] / sp_med) if sp_med > 0.0 else None,
            })

        # 4a. Zero-Overhead Scheduling Model (20 seeds, F01 + E05)
        print('Running Exp 4a: Zero-Overhead Scheduling Model (20 seeds, E05/F01)...', flush=True)
        discrete_ab: List[Dict[str, Any]] = []
        d_ev = V8_0B_MANIFEST['discrete_total_evals']
        df_ms = V8_0B_MANIFEST['discrete_fast_ms']
        ds_ms = V8_0B_MANIFEST['discrete_slow_ms']
        for bench, q in V8_0B_MANIFEST['discrete_cases']:
            modes_data = {}
            for mode in V8_0B_MANIFEST['discrete_modes']:
                mruns = [
                    run_json(opt_bin, ['discrete_async', bench, str(q), mode, str(d_ev), '0', str(df_ms), str(ds_ms), str(seed)])
                    for seed in V8_0B_MANIFEST['discrete_seeds']
                ]
                modes_data[mode] = {
                    'runs': mruns,
                    'median_best_score': med([r['best_score'] for r in mruns]),
                    'median_makespan_ms': med([r['sim_makespan_ms'] for r in mruns]),
                    'median_utilization': med([r['sim_worker_utilization'] for r in mruns]),
                    'mean_min_busy_norm_dist': statistics.mean([r['mean_min_busy_norm_dist'] for r in mruns]),
                }
            ap_s = [r['best_score'] for r in modes_data['async_prior']['runs']]
            as_s = [r['best_score'] for r in modes_data['async_schur']['runs']]
            an_s = [r['best_score'] for r in modes_data['async_none']['runs']]
            discrete_ab.append({
                'bench': bench, 'q': q, 'total_evals': d_ev, 'fast_ms': df_ms, 'slow_ms': ds_ms,
                'modes': modes_data,
                'makespan_speedup_async_prior_vs_sync_prior': modes_data['sync_prior']['median_makespan_ms'] / modes_data['async_prior']['median_makespan_ms'],
                'makespan_speedup_async_schur_vs_sync_schur': modes_data['sync_schur']['median_makespan_ms'] / modes_data['async_schur']['median_makespan_ms'],
                'stats_async_schur_vs_async_prior': paired_stats_min(as_s, ap_s),
                'stats_async_schur_vs_async_none': paired_stats_min(as_s, an_s),
                'stats_async_prior_vs_async_none': paired_stats_min(ap_s, an_s),
            })

        # 4b. q=1 Sync vs Async Control (F02)
        print('Running Exp 4b: q=1 Sync vs Async Control (F02)...', flush=True)
        discrete_q1: List[Dict[str, Any]] = []
        q1_ev = V8_0B_MANIFEST['discrete_q1_evals']
        for bench, init_n in V8_0B_MANIFEST['discrete_q1_cases']:
            pairs = []
            for seed in V8_0B_MANIFEST['discrete_q1_seeds']:
                rs = run_json(opt_bin, ['discrete_async', bench, '1', 'sync_prior', str(q1_ev), str(init_n), '1.0', '1.0', str(seed)])
                ra = run_json(opt_bin, ['discrete_async', bench, '1', 'async_prior', str(q1_ev), str(init_n), '1.0', '1.0', str(seed)])
                bit_id = (
                    rs['x_multiset_xor'] == ra['x_multiset_xor'] and
                    rs['y_multiset_xor'] == ra['y_multiset_xor'] and
                    bit_equal_float(rs['best_score'], ra['best_score']) and
                    bit_equal_vec(rs['best_x'], ra['best_x'])
                )
                pairs.append({'seed': seed, 'sync': rs, 'async': ra, 'bit_identical_trajectory': bit_id})
            discrete_q1.append({
                'bench': bench, 'init_samples': init_n, 'aligned_mod4': (init_n % 4 == 0),
                'total_evals': q1_ev, 'pairs': pairs,
                'identical_count': sum(1 for p in pairs if p['bit_identical_trajectory']),
                'sync_batches_completed': pairs[0]['sync']['batches_completed'],
                'async_batches_completed': pairs[0]['async']['batches_completed'],
            })

        # 5a. Warm-Screening Timed Busy-Point Cancellation at Combined Large Limits (B03/B04/R2-D01)
        print('Running Exp 5a: Warm-Screening Timed Busy Cancellation (B03/B04/R2-D01)...', flush=True)
        timed_busy: List[Dict[str, Any]] = []
        for M, B, C, mode, bud_ms, target_phase in V8_0B_MANIFEST['timed_busy_cases']:
            truns = [
                run_json(opt_bin, ['timed_busy_cancel', str(M), str(B), str(C), mode, str(bud_ms), str(seed)])
                for seed in V8_0B_MANIFEST['timed_busy_seeds']
            ]
            timed_busy.append({
                'M': M, 'B': B, 'C': C, 'mode': mode, 'budget_ms': bud_ms,
                'target_phase': target_phase,
                'runs': truns,
                'median_overshoot_ms': med([r['overshoot_ms'] for r in truns]),
                'max_overshoot_ms': max(r['overshoot_ms'] for r in truns),
                'total_gp_fit_attempts': sum(r['delta_gp_fit_attempts'] for r in truns),
                'total_tiles_cancelled': sum(r['delta_tiles_cancelled'] for r in truns),
                'total_busy_screening_cancelled': sum(r['delta_busy_screening_cancelled'] for r in truns),
                'total_busy_factor_cancelled': sum(r['delta_busy_factor_cancelled'] for r in truns),
                'total_busy_proj_cancelled': sum(r['delta_busy_proj_cancelled'] for r in truns),
                'total_slot_select_cancelled': sum(r['delta_slot_select_cancelled'] for r in truns),
                'total_schur_cancellations': sum(r['delta_schur_cancellations'] for r in truns),
                'total_busy_schur_started': sum(r['delta_busy_schur_started'] for r in truns),
                'total_timed_allocs': sum(r['timed_allocs'] for r in truns),
                'all_state_preserved': all(r['all_busy_preserved'] and r['state_fp_unchanged'] for r in truns),
            })

        # 5b. High-Concurrency Coordination Cost & Prior-Kernel Saturation (F03/C04)
        print('Running Exp 5b: High-Concurrency Coordination Cost (B=1..255, F03/C04)...', flush=True)
        high_conc: List[Dict[str, Any]] = []
        hc_M = V8_0B_MANIFEST['high_concurrency_M']
        hc_C = V8_0B_MANIFEST['high_concurrency_C']
        hc_reps = V8_0B_MANIFEST['high_concurrency_reps']
        hc_seed = V8_0B_MANIFEST['high_concurrency_seed']
        for B in V8_0B_MANIFEST['high_concurrency_bs']:
            for mode in V8_0B_MANIFEST['high_concurrency_modes']:
                high_conc.append(run_json(opt_bin, [
                    'high_concurrency_cost', str(hc_M), str(B), str(hc_C), mode, str(hc_reps), str(hc_seed)
                ]))

        # 6. Multi-Threaded Mixed Late-Reply Isolation Stress + Fingerprint Invariance (G04)
        print('Running Exp 6: Multi-Threaded Mixed Late-Reply Stress (G04)...', flush=True)
        late_reply: List[Dict[str, Any]] = []
        for q in V8_0B_MANIFEST['late_reply_qs']:
            lruns = [
                run_json(opt_bin, [
                    'late_reply_stress', str(q),
                    str(V8_0B_MANIFEST['late_reply_total_evals']),
                    str(V8_0B_MANIFEST['late_reply_target_cancels']),
                    str(seed),
                ])
                for seed in V8_0B_MANIFEST['late_reply_seeds']
            ]
            late_reply.append({
                'q': q,
                'total_evals': V8_0B_MANIFEST['late_reply_total_evals'],
                'target_cancels': V8_0B_MANIFEST['late_reply_target_cancels'],
                'runs': lruns,
                'total_cancellations': sum(r['async_cancellations'] for r in lruns),
                'total_cancelled_stale': sum(r['cancelled_stale'] for r in lruns),
                'total_duplicate_stale': sum(r['duplicate_stale'] for r in lruns),
                'total_retired_wrap_stale': sum(r['retired_wrap_stale'] for r in lruns),
                'total_stale_injected': sum(r['stale_replies_injected'] for r in lruns),
                'total_strict_rejects': sum(r['strict_tell_rejects'] for r in lruns),
                'total_stale_ignored': sum(r['async_stale_ignored'] for r in lruns),
                'total_fp_checks': sum(r['fp_checks'] for r in lruns),
                'total_fp_mismatches': sum(r['fp_mismatches'] for r in lruns),
                'median_best_score': med([r['best_score'] for r in lruns]),
            })

        # 7. Live Targeted Non-Regression on Affected BatchBayesOpt Paths vs V8.0a (H03)
        print('Running Exp 7: Live Targeted Non-Regression vs V8.0a (H03)...', flush=True)
        nonreg: List[Dict[str, Any]] = []
        for sub in V8_0B_MANIFEST['nonregression_subtests']:
            nruns = []
            for seed in V8_0B_MANIFEST['nonregression_seeds']:
                rb = run_json(base_bin, ['v8_0b_nonregression', sub, str(seed)])
                ro = run_json(opt_bin, ['v8_0b_nonregression', sub, str(seed)])
                if sub != 'timed_15ms':
                    par = (
                        rb['evaluations'] == ro['evaluations'] and
                        rb['real_eval_calls'] == ro['real_eval_calls'] and
                        rb['surrogate_queries'] == ro['surrogate_queries'] and
                        rb['x_multiset_xor'] == ro['x_multiset_xor'] and
                        rb['y_multiset_xor'] == ro['y_multiset_xor'] and
                        bit_equal_float(rb['best_score'], ro['best_score']) and
                        bit_equal_vec(rb['best_x'], ro['best_x'])
                    )
                    if sub == 'exc_recovery':
                        par = par and all(
                            rb[k] == ro[k] for k in (
                                'eval_attempts', 'eval_succeeded', 'eval_failed',
                                'real_eval_attempts', 'real_eval_successes', 'real_eval_failures',
                            )
                        )
                    nruns.append({'seed': seed, 'base': rb, 'opt': ro, 'bit_exact': par})
                else:
                    nruns.append({'seed': seed, 'base': rb, 'opt': ro})
            row_nr: Dict[str, Any] = {'subtest': sub, 'runs': nruns}
            if sub != 'timed_15ms':
                row_nr['all_bit_exact'] = all(r['bit_exact'] for r in nruns)
            else:
                row_nr['base_median_overshoot_ms'] = med([r['base']['overshoot_ms'] for r in nruns])
                row_nr['opt_median_overshoot_ms'] = med([r['opt']['overshoot_ms'] for r in nruns])
                row_nr['opt_total_started_after'] = sum(r['opt']['started_after_deadline'] for r in nruns)
            nonreg.append(row_nr)

    return {
        'schema_version': V8_0B_MANIFEST['schema_version'],
        'provenance': {
            'baseline_git_sha': base_sha,
            'baseline_headers_digest': base_digest,
            'opt_headers_digest': opt_digest,
            'qual_cpp_sha256': qual_sha,
            'baseline_binary_sha256': base_bin_sha,
            'opt_binary_sha256': opt_bin_sha,
            'compiler': compiler_ver,
            'platform': f'{platform.system()} {platform.machine()}',
        },
        'pool_ab': pool_ab,
        'bimodal_wallclock_ab': bimodal_ab,
        'timed_ask_ab': timed_ask_ab,
        'dispatch_delay_probe': dispatch_delay_probe,
        'latency_regimes_ab': latency_regimes,
        'discrete_async_ab': discrete_ab,
        'discrete_q1_control': discrete_q1,
        'timed_busy_cancel': timed_busy,
        'high_concurrency_cost': high_conc,
        'late_reply_stress': late_reply,
        'v8_0b_nonregression': nonreg,
    }


# ============================================================================
# Pure-Python Event-Trace & Physical Invariant Verifier (G01/G02/G03/G05)
# ============================================================================

def splitmix64(z: int) -> int:
    z = (z + 0x9e3779b97f4a7c15) & ((1 << 64) - 1)
    z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & ((1 << 64) - 1)
    z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & ((1 << 64) - 1)
    return (z ^ (z >> 31)) & ((1 << 64) - 1)


def expected_profile_latency(profile: str, seq: int, seed: int, bench: str, x: List[float]) -> Tuple[float, int]:
    """Reconstructs exact (assigned_ms, is_slow) for ALL latency profiles including spatial_x0_1_20 (R2-C01/Codex #4)."""
    if profile == 'bimodal_det_25_1_20':
        slow = ((seq & 3) == 0)
        return (20.0 if slow else 1.0, 1 if slow else 0)
    if profile == 'constant_5ms':
        return (5.0, 0)
    if profile == 'cheap_50us':
        return (0.05, 0)
    if profile == 'spatial_x0_1_20':
        lo0, hi0 = bench_bounds0(bench)
        u0 = (float(x[0]) - lo0) / (hi0 - lo0)
        slow = (u0 >= 0.75)
        return (20.0 if slow else 1.0, 1 if slow else 0)
    h = splitmix64(seq ^ ((seed * 0x9e3779b97f4a7c15) & ((1 << 64) - 1)))
    u = float(h >> 11) * (1.0 / float(1 << 53))
    if profile == 'bimodal_prng_5_1_20':
        slow = (u < 0.05)
        return (20.0 if slow else 1.0, 1 if slow else 0)
    if profile == 'bimodal_prng_25_1_5':
        slow = (u < 0.25)
        return (5.0 if slow else 1.0, 1 if slow else 0)
    if profile == 'bimodal_prng_50_1_20':
        slow = (u < 0.50)
        return (20.0 if slow else 1.0, 1 if slow else 0)
    if profile == 'longtail_1_40':
        if u < 0.70:
            return (1.0, 0)
        if u < 0.90:
            return (4.0, 0)
        if u < 0.98:
            return (12.0, 1)
        return (40.0, 1)
    raise ValueError(f'unknown profile: {profile}')


def verify_wallclock_run(r: Dict[str, Any], bench: str, q: int, mode: str,
                         budget_ms: float, profile: str, timed_ask: int,
                         seed: int, ctx: str, expect_inject_delay: Optional[float] = None) -> None:
    require(r.get('cmd') == 'bimodal_wallclock' and r.get('bench') == bench and
            r.get('q') == q and r.get('mode') == mode and r.get('profile') == profile and
            r.get('timed_ask') == timed_ask and r.get('seed') == seed and
            close(float(r.get('budget_ms', -1)), budget_ms),
            f'{ctx}: nested identity mismatch')
    if expect_inject_delay is not None:
        require(close(float(r.get('inject_delay_ms', -1)), expect_inject_delay), f'{ctx}: inject_delay_ms mismatch')
    for k_int in ('dispatched_after_deadline', 'started_before_deadline', 'started_after_deadline',
                  'completed_before_deadline', 'completed_after_deadline', 'committed_before_deadline',
                  'total_completed', 'evaluations', 'fast_jobs', 'slow_jobs', 'max_observed_concurrency',
                  'proposals_abandoned_pre_dispatch', 'async_proposals_issued', 'async_completions',
                  'async_cancellations', 'async_in_flight_end', 'async_busy_conditionings',
                  'busy_schur_updates_completed', 'abandoned_steps'):
        require(nonneg_int(r.get(k_int)), f'{ctx}: invalid {k_int}')
    for k_flt in ('wall_ms', 'acq_ms_sum', 'abandoned_acq_ms_sum', 'coord_overshoot_ms',
                  'worker_busy_ms_sum', 'window_busy_ms_sum', 'window_utilization',
                  'full_drain_utilization', 'mean_min_busy_norm_dist'):
        require(finite_num(r.get(k_flt)) and float(r[k_flt]) >= 0.0, f'{ctx}: invalid {k_flt}')
    require(float(r['wall_ms']) > 0.0, f'{ctx}: non-positive wall_ms')
    require(float(r['abandoned_acq_ms_sum']) <= float(r['acq_ms_sum']) + 1e-6,
            f'{ctx}: abandoned_acq_ms_sum > acq_ms_sum')

    # Reconstruct ALL counters, concurrency, utilization, and scores independently from raw per-job events (G01/G02)!
    events = r.get('events')
    require(isinstance(events, list) and len(events) == r['total_completed'], f'{ctx}: events length mismatch')
    require(len(events) == r['evaluations'], f'{ctx}: events length != evaluations')
    require(r['fast_jobs'] + r['slow_jobs'] == len(events), f'{ctx}: fast+slow != total_completed')

    eps_t = 0.0003  # 0.3 us rounding slack for 4-decimal event timestamps
    disp_after_lo = disp_after_hi = 0
    sb_lo = sb_hi = 0
    cb_lo = cb_hi = 0
    cmb_lo = cmb_hi = 0
    ev_busy_sum = 0.0
    ev_win_busy_sum = 0.0
    assigned_sum = 0.0
    fast_c = slow_c = 0
    sweep: List[Tuple[float, int]] = []
    inflight_sweep: List[Tuple[float, int]] = []
    prev_enq_ms = -eps_t
    phys_sure_scores: List[float] = []
    phys_maybe_scores: List[float] = []
    comm_sure_scores: List[float] = []
    comm_maybe_scores: List[float] = []
    all_scores: List[float] = []
    all_ev_pts: List[Tuple[List[float], float]] = []
    phys_maybe_pts: List[Tuple[List[float], float]] = []
    comm_maybe_pts: List[Tuple[List[float], float]] = []

    for idx, ev in enumerate(events):
        require(isinstance(ev, list) and len(ev) == 11, f'{ctx}: malformed event {idx}')
        seq, is_slow, assigned_ms, enq_ms, st_ms, fin_ms, rcv_ms, cmt_ms, score, cancelled, ev_x = ev
        require(seq == idx, f'{ctx}: non-sequential event id {seq} != {idx}')
        require(is_slow in (0, 1) and cancelled == 0, f'{ctx}: invalid flags/cancelled in event {idx}')
        for v in (assigned_ms, enq_ms, st_ms, fin_ms, rcv_ms, cmt_ms, score):
            require(finite_num(v), f'{ctx}: non-finite value in event {idx}')
        assigned_ms = float(assigned_ms)
        require(assigned_ms > 0.0, f'{ctx}: non-positive assigned_ms in event {idx}')
        # R2-C01: Authenticate coordinates (dimension, bounds), recomputed objective score, and exact latency profile
        recomp_sc = py_eval_bench(bench, ev_x)
        score = float(score)
        require(abs(score - recomp_sc) <= 1e-9 * max(1.0, abs(recomp_sc)),
                f'{ctx}: event {idx} score {score} != recomputed {recomp_sc} from coordinates')
        exp_lp = expected_profile_latency(profile, seq, seed, bench, ev_x)
        require(close(assigned_ms, exp_lp[0], 1e-6) and is_slow == exp_lp[1],
                f'{ctx}: event {idx} latency/slow ({assigned_ms},{is_slow}) != profile {exp_lp}')
        enq_ms, st_ms, fin_ms, rcv_ms, cmt_ms = float(enq_ms), float(st_ms), float(fin_ms), float(rcv_ms), float(cmt_ms)
        # Strict causal timestamp monotonicity & non-decreasing dispatch order (G02/Codex #3)
        require(-eps_t <= enq_ms and enq_ms + eps_t >= prev_enq_ms and
                enq_ms <= st_ms + eps_t and st_ms <= fin_ms + eps_t and
                fin_ms <= rcv_ms + eps_t and rcv_ms <= cmt_ms + eps_t,
                f'{ctx}: timestamp monotonicity or dispatch order violated in event {idx}: {ev}')
        prev_enq_ms = enq_ms
        require(cmt_ms <= float(r['wall_ms']) + 0.05, f'{ctx}: event commit_ms exceeds wall_ms')
        # Physical per-job latency lower bound (proportional slack so cheap_50us cannot have 0 duration, Codex #4)
        dur = max(0.0, fin_ms - st_ms)
        lat_slack = min(0.05, 0.25 * assigned_ms)
        require(dur + lat_slack >= assigned_ms,
                f'{ctx}: event {idx} duration {dur:.4f}ms violates assigned latency {assigned_ms:.4f}ms')
        ev_busy_sum += dur
        assigned_sum += assigned_ms
        ws = min(st_ms, budget_ms)
        we = min(fin_ms, budget_ms)
        if we > ws:
            ev_win_busy_sum += (we - ws)
        if is_slow:
            slow_c += 1
        else:
            fast_c += 1
        if enq_ms > budget_ms + eps_t:
            disp_after_lo += 1
        if enq_ms >= budget_ms - eps_t:
            disp_after_hi += 1
        if st_ms <= budget_ms - eps_t:
            sb_lo += 1
        if st_ms <= budget_ms + eps_t:
            sb_hi += 1
        if fin_ms <= budget_ms - eps_t:
            cb_lo += 1
            phys_sure_scores.append(score)
        if fin_ms <= budget_ms + eps_t:
            cb_hi += 1
            phys_maybe_scores.append(score)
            phys_maybe_pts.append((ev_x, score))
        if cmt_ms <= budget_ms - eps_t:
            cmb_lo += 1
            comm_sure_scores.append(score)
        if cmt_ms <= budget_ms + eps_t:
            cmb_hi += 1
            comm_maybe_scores.append(score)
            comm_maybe_pts.append((ev_x, score))
        all_scores.append(score)
        all_ev_pts.append((ev_x, score))
        sweep.append((st_ms, +1))
        sweep.append((fin_ms, -1))
        # Codex #3: strict outstanding in-flight interval (shrunk by eps_t to absorb 4-decimal rounding without false positives)
        if cmt_ms - eps_t > enq_ms + eps_t:
            inflight_sweep.append((enq_ms + eps_t, +1))
            inflight_sweep.append((cmt_ms - eps_t, -1))

    # Synchronous barrier ordering check (Codex #5): batches of size q share enqueue/commit and never overlap!
    if mode.startswith('sync_') and len(events) > 0:
        for b0 in range(0, len(events), q):
            batch = events[b0:b0 + q]
            enq0, cmt0 = float(batch[0][3]), float(batch[0][7])
            for ev in batch:
                require(abs(float(ev[3]) - enq0) <= eps_t and abs(float(ev[7]) - cmt0) <= eps_t,
                        f'{ctx}: sync batch starting at {b0} broke atomic enqueue/commit barrier')
            if b0 + q < len(events):
                next_enq = float(events[b0 + q][3])
                require(next_enq + eps_t >= cmt0,
                        f'{ctx}: sync batch {b0 + q} enqueued ({next_enq}) before previous commit ({cmt0})')

    require(fast_c == r['fast_jobs'] and slow_c == r['slow_jobs'], f'{ctx}: event fast/slow count mismatch')
    require(disp_after_lo <= r['dispatched_after_deadline'] <= disp_after_hi,
            f'{ctx}: dispatched_after_deadline inconsistent with event trace')
    require(sb_lo <= r['started_before_deadline'] <= sb_hi, f'{ctx}: started_before inconsistent with events')
    require(r['started_before_deadline'] + r['started_after_deadline'] == len(events), f'{ctx}: start sum mismatch')
    require(cb_lo <= r['completed_before_deadline'] <= cb_hi, f'{ctx}: completed_before inconsistent with events')
    require(r['completed_before_deadline'] + r['completed_after_deadline'] == len(events), f'{ctx}: completion sum mismatch')
    require(cmb_lo <= r['committed_before_deadline'] <= cmb_hi, f'{ctx}: committed_before inconsistent with events')
    require(r['committed_before_deadline'] <= r['completed_before_deadline'] <= r['started_before_deadline'],
            f'{ctx}: causal count chain committed <= completed <= started violated')

    # Sweep-line maximum observed concurrency: exact agreement AND <= W = q (Codex #5)
    sweep.sort(key=lambda pair: (pair[0], pair[1]))
    cur_c = max_c = 0
    for _, delta in sweep:
        cur_c += delta
        if cur_c > max_c:
            max_c = cur_c
    require(max_c <= q and r['max_observed_concurrency'] <= q,
            f'{ctx}: observed concurrency {max_c} / {r["max_observed_concurrency"]} exceeds W={q}')
    # Account for <=0.0001ms 4-decimal boundary tie shifts: reported concurrency must be within +/-1 of rounded sweep
    # and strictly > 0 whenever len(events) > 0 (rejects forged 0 concurrency on non-empty trace, Codex #5)!
    if len(events) > 0:
        require(r['max_observed_concurrency'] >= 1, f'{ctx}: forged 0 concurrency on non-empty trace')
    require(abs(r['max_observed_concurrency'] - max_c) <= 1,
            f'{ctx}: reported max_observed_concurrency {r["max_observed_concurrency"]} disagrees with reconstructed {max_c}')
    # Codex #3: Coordinator max_in_flight = q capacity invariant over outstanding [enqueue, commit] intervals!
    inflight_sweep.sort(key=lambda pair: (pair[0], pair[1]))
    cur_if = max_if = 0
    for _, delta in inflight_sweep:
        cur_if += delta
        if cur_if > max_if:
            max_if = cur_if
    require(max_if <= q,
            f'{ctx}: coordinator in-flight concurrency {max_if} exceeds max_in_flight={q} (impossible refill schedule)')

    # Tight physical utilization bounds & tight 4-decimal busy-time sum check (Codex #5)
    sum_tol = 0.001 * max(1, len(events))
    require(abs(float(r['worker_busy_ms_sum']) - ev_busy_sum) <= sum_tol,
            f'{ctx}: worker_busy_ms_sum inconsistent with events ({r["worker_busy_ms_sum"]} vs {ev_busy_sum})')
    require(float(r['worker_busy_ms_sum']) + 0.05 * len(events) >= assigned_sum,
            f'{ctx}: cumulative busy time below sum of assigned latencies')
    require(abs(float(r['window_busy_ms_sum']) - ev_win_busy_sum) <= sum_tol,
            f'{ctx}: window_busy_ms_sum inconsistent with events ({r["window_busy_ms_sum"]} vs {ev_win_busy_sum})')
    exp_full_u = float(r['worker_busy_ms_sum']) / (float(q) * float(r['wall_ms']))
    exp_win_u = float(r['window_busy_ms_sum']) / (float(q) * float(budget_ms))
    require(close(float(r['full_drain_utilization']), exp_full_u, 1e-7), f'{ctx}: full_drain_utilization formula mismatch')
    require(close(float(r['window_utilization']), exp_win_u, 1e-7), f'{ctx}: window_utilization formula mismatch')
    require(0.0 <= float(r['full_drain_utilization']) <= 1.0 + 1e-4, f'{ctx}: impossible full_drain_utilization > 1.0')
    require(0.0 <= float(r['window_utilization']) <= 1.0 + 1e-4, f'{ctx}: impossible window_utilization > 1.0')

    # Token conservation (G03)
    if mode.startswith('async_'):
        require(r['async_in_flight_end'] == 0, f'{ctx}: leaked async_in_flight_end')
        require(r['async_completions'] == r['evaluations'], f'{ctx}: async_completions != evaluations')
        require(r['async_cancellations'] == r['proposals_abandoned_pre_dispatch'],
                f'{ctx}: async_cancellations != proposals_abandoned_pre_dispatch')
        require(r['async_proposals_issued'] == r['async_completions'] + r['async_cancellations'],
                f'{ctx}: token conservation issued != completed + cancelled')
    else:
        require(r['async_proposals_issued'] == 0 and r['async_busy_conditionings'] == 0 and r['busy_schur_updates_completed'] == 0,
                f'{ctx}: sync mode has unexpected async counters')
    if mode != 'async_schur':
        require(r['busy_schur_updates_completed'] == 0, f'{ctx}: unexpected busy_schur in {mode}')

    # Witnesses, exact double-sided admissible incumbent sandwich, AND witness-in-events identity (R2-C01/Codex #1)
    def witness_present_in(pts: List[Tuple[List[float], float]], wx: Any, wsc: Any) -> bool:
        return any(bit_equal_vec(ex, wx) and bit_equal_float(esc, wsc) for ex, esc in pts)

    if len(all_scores) > 0:
        check_witness(bench, r.get('final_score'), r.get('final_x'), f'{ctx}:final')
        # Codex #4: exact serialized score equality against min(all_scores) (no tolerance gap allowing inferior incumbent!)
        require(bit_equal_float(r['final_score'], min(all_scores)),
                f'{ctx}: final_score ({r["final_score"]}) != exact min(events) ({min(all_scores)})')
        require(witness_present_in(all_ev_pts, r.get('final_x'), r.get('final_score')),
                f'{ctx}: final witness (final_x, final_score) not present in recorded events')
    has_pa = r.get('has_phys_admissible')
    has_ca = r.get('has_committed_admissible')
    require(isinstance(has_pa, bool) and isinstance(has_ca, bool), f'{ctx}: invalid admissibility flags')
    if has_pa:
        require(r['completed_before_deadline'] > 0 and len(phys_maybe_scores) > 0, f'{ctx}: has_phys_admissible with 0 completed_before')
        check_witness(bench, r.get('phys_admissible_score'), r.get('phys_admissible_x'), f'{ctx}:phys_adm')
        require(witness_present_in(phys_maybe_pts, r.get('phys_admissible_x'), r.get('phys_admissible_score')),
                f'{ctx}: phys_admissible witness not present in physically admissible events')
        pa_sc = float(r['phys_admissible_score'])
        require(float(r['final_score']) <= pa_sc,
                f'{ctx}: final_score worse than phys_admissible_score')
        lo_pa = min(phys_maybe_scores)
        require(pa_sc >= lo_pa,
                f'{ctx}: forged phys_admissible_score better than any admissible event')
        if phys_sure_scores:
            hi_pa = min(phys_sure_scores)
            require(pa_sc <= hi_pa,
                    f'{ctx}: phys_admissible_score ({pa_sc}) worse than unambiguously admissible event ({hi_pa})')
    else:
        require(r['completed_before_deadline'] == 0 and len(phys_sure_scores) == 0 and r.get('phys_admissible_score') is None,
                f'{ctx}: missing phys_admissible invariant')
    if has_ca:
        require(has_pa and r['committed_before_deadline'] > 0 and len(comm_maybe_scores) > 0, f'{ctx}: committed_admissible without phys_admissible')
        check_witness(bench, r.get('committed_admissible_score'), r.get('committed_admissible_x'), f'{ctx}:comm_adm')
        require(witness_present_in(comm_maybe_pts, r.get('committed_admissible_x'), r.get('committed_admissible_score')),
                f'{ctx}: committed_admissible witness not present in committed admissible events')
        ca_sc = float(r['committed_admissible_score'])
        require(float(r['phys_admissible_score']) <= ca_sc,
                f'{ctx}: phys_admissible_score worse than committed_admissible_score')
        lo_ca = min(comm_maybe_scores)
        require(ca_sc >= lo_ca,
                f'{ctx}: forged committed_admissible_score better than any committed event')
        if comm_sure_scores:
            hi_ca = min(comm_sure_scores)
            require(ca_sc <= hi_ca,
                    f'{ctx}: committed_admissible_score ({ca_sc}) worse than unambiguously committed event ({hi_ca})')
    else:
        require(r['committed_before_deadline'] == 0 and len(comm_sure_scores) == 0 and r.get('committed_admissible_score') is None,
                f'{ctx}: missing committed_admissible invariant')


def verify_wallclock_group(row: Dict[str, Any], bench: str, q: int, modes_list: List[str],
                           budget_ms: float, profile: str, timed_ask: int,
                           seeds: List[int], label: str) -> None:
    require(row.get('bench') == bench and row.get('q') == q and row.get('profile') == profile and
            row.get('timed_ask') == timed_ask and close(float(row.get('budget_ms', -1)), budget_ms),
            f'{label}: cell identity mismatch')
    modes = row.get('modes')
    require(isinstance(modes, dict) and set(modes.keys()) == set(modes_list), f'{label}: modes mismatch')
    for mode in modes_list:
        md = modes[mode]
        mruns = md.get('runs')
        require(isinstance(mruns, list) and len(mruns) == len(seeds), f'{label}/{mode}: seed count mismatch')
        for r, seed in zip(mruns, seeds):
            verify_wallclock_run(r, bench, q, mode, budget_ms, profile, timed_ask, seed, f'{label}/{mode}/s{seed}', 0.0)
        exp = summarize_wallclock_runs(mruns)
        for k in ('median_completed_before', 'median_committed_before', 'median_window_utilization',
                  'median_full_drain_utilization', 'median_acq_ms_sum', 'median_abandoned_acq_ms',
                  'max_coord_overshoot_ms', 'mean_min_busy_norm_dist'):
            require(close(float(md[k]), float(exp[k])), f'{label}/{mode}: {k} aggregate mismatch')
        for k in ('phys_admissible_count', 'committed_admissible_count', 'total_dispatched_after_deadline',
                  'total_started_after_deadline', 'total_proposals_abandoned_pre_dispatch'):
            require(md.get(k) == exp[k], f'{label}/{mode}: {k} aggregate mismatch')
        for k in ('median_phys_admissible_score', 'median_committed_admissible_score'):
            if exp[k] is None:
                require(md.get(k) is None, f'{label}/{mode}: expected null {k}')
            else:
                require(finite_num(md.get(k)) and close(float(md[k]), float(exp[k])), f'{label}/{mode}: {k} mismatch')


# ============================================================================
# Part A: Pure-Python Internal Authenticity Verifier (G05 — accepts authentic unfavorable runs)
# ============================================================================

def verify_results(data: Dict[str, Any], repo: Path, verify_git_ref: bool = False) -> None:
    require(isinstance(data, dict), 'results root must be a dict')
    require(data.get('schema_version') == V8_0B_MANIFEST['schema_version'], 'schema_version mismatch')

    prov = data.get('provenance')
    require(isinstance(prov, dict), 'missing provenance')
    require(is_hex40(prov.get('baseline_git_sha')) and prov['baseline_git_sha'] == V8_0B_MANIFEST['baseline_git_sha'],
            'baseline_git_sha mismatch')
    require(is_hex64(prov.get('baseline_headers_digest')) and
            prov['baseline_headers_digest'] == V8_0B_MANIFEST['baseline_headers_digest'],
            'baseline_headers_digest mismatch')
    if verify_git_ref:
        require(compute_git_headers_digest(repo, prov['baseline_git_sha']) == prov['baseline_headers_digest'],
                'baseline git ref headers_digest mismatch')
    require(is_hex64(prov.get('opt_headers_digest')), 'invalid opt_headers_digest')
    live_opt = compute_headers_digest(repo / 'include')
    require(prov['opt_headers_digest'] == live_opt, f'opt_headers_digest stale ({prov["opt_headers_digest"]} != {live_opt})')
    require(is_hex64(prov.get('qual_cpp_sha256')) and prov['qual_cpp_sha256'] == sha256_file(repo / 'benchmarks/v8_0b/qual.cpp'),
            'qual_cpp_sha256 stale')
    require(is_hex64(prov.get('baseline_binary_sha256')) and is_hex64(prov.get('opt_binary_sha256')),
            'invalid binary hashes')
    require(prov['baseline_binary_sha256'] != prov['opt_binary_sha256'], 'baseline and opt binary hashes identical')
    require(isinstance(prov.get('compiler'), str) and len(prov['compiler']) > 0, 'missing compiler')
    require(isinstance(prov.get('platform'), str) and len(prov['platform']) > 0, 'missing platform')

    # 1. pool_ab (D02 + D03)
    pool_ab = data.get('pool_ab')
    require(isinstance(pool_ab, list) and len(pool_ab) == len(V8_0B_MANIFEST['pool_cases']), 'pool_ab count mismatch')
    for row, (bench, q, threads, threads_b, slice_work, total_evals, delay_us, label) in zip(pool_ab, V8_0B_MANIFEST['pool_cases']):
        require(row.get('label') == label and row.get('bench') == bench and row.get('q') == q and
                row.get('threads') == threads and row.get('threads_b') == threads_b and
                row.get('slice_work') == slice_work and row.get('total_evals') == total_evals and
                row.get('delay_us') == delay_us, f'pool_ab cell identity mismatch on {label}')
        runs = row.get('runs')
        require(isinstance(runs, list) and len(runs) == len(V8_0B_MANIFEST['pool_seeds']), f'pool_ab:{label} seed count mismatch')
        exp_slices = (total_evals + slice_work - 1) // slice_work
        for idx, (r, seed) in enumerate(zip(runs, V8_0B_MANIFEST['pool_seeds'])):
            require(r.get('seed') == seed, f'pool_ab:{label} seed mismatch')
            exp_order = ['seq', 'base', 'ephem', 'pers'] if (idx % 2 == 0) else ['pers', 'ephem', 'base', 'seq']
            require(r.get('order') == exp_order, f'pool_ab:{label} AB/BA order mismatch')
            for tag, exp_p in [('seq', -1), ('base', 0), ('ephem', 0), ('pers', 1)]:
                sub = r.get(tag)
                ctx = f'pool_ab:{label}/{tag}/s{seed}'
                require(isinstance(sub, dict), f'{ctx}: missing')
                require(sub.get('cmd') == 'pool_slice' and sub.get('bench') == bench and sub.get('q') == q and
                        sub.get('threads') == threads and sub.get('threads_b') == threads_b and
                        sub.get('slice_work') == slice_work and sub.get('total_evals') == total_evals and
                        sub.get('delay_us') == delay_us and sub.get('seed') == seed and
                        sub.get('persist') == exp_p and sub.get('slices') == exp_slices,
                        f'{ctx}: nested identity mismatch')
                require(sub.get('evaluations') == total_evals and sub.get('eval_attempts') == total_evals and
                        sub.get('eval_succeeded') == total_evals and sub.get('eval_failed') == 0 and
                        sub.get('real_eval_attempts') == total_evals and sub.get('real_eval_successes') == total_evals and
                        sub.get('real_eval_failures') == 0 and sub.get('real_eval_calls') == total_evals,
                        f'{ctx}: eval conservation violation')
                require(nonneg_int(sub.get('surrogate_queries')) and nonneg_int(sub.get('post_warmup_allocs')),
                        f'{ctx}: invalid integer counters')
                for hk in ('x_multiset_xor', 'x_multiset_sum', 'y_multiset_xor', 'y_multiset_sum',
                           'slice_commit_count_fp', 'incumbent_trace_fp'):
                    require(is_hex16(sub.get(hk)), f'{ctx}: invalid hex64 {hk}')
                if tag == 'base':
                    require(sub.get('commit_order_fp') is None and sub.get('commit_order_count') is None,
                            f'{ctx}: baseline unexpectedly reported commit_order_fp')
                else:
                    require(is_hex16(sub.get('commit_order_fp')) and sub.get('commit_order_count') == total_evals,
                            f'{ctx}: missing/invalid commit_order_fp or commit_order_count')
                for tk in ('build_ms', 'first_call_ms', 'post_warmup_slices_ms', 'search_ms', 'shutdown_ms', 'lifecycle_total_ms'):
                    require(finite_num(sub.get(tk)) and float(sub[tk]) >= 0.0, f'{ctx}: invalid {tk}')
                require(float(sub['search_ms']) > 0.0 and float(sub['lifecycle_total_ms']) >= float(sub['search_ms']) - 1e-6,
                        f'{ctx}: impossible lifecycle_total_ms < search_ms')
                exp_sp, exp_ru = expected_pool_spawns(exp_p, q, threads, threads_b, exp_slices)
                require(sub.get('pool_spawns') == exp_sp and sub.get('pool_reuses') == exp_ru,
                        f'{ctx}: pool spawn/reuse mismatch ({sub.get("pool_spawns")}/{sub.get("pool_reuses")} != {exp_sp}/{exp_ru})')
                check_witness(bench, sub.get('best_score'), sub.get('best_x'), ctx)
            require(r.get('full_parity_pers_vs_base') is trajectory_parity(r['pers'], r['base']), f'pool_ab:{label}/s{seed} pers parity flag mismatch')
            require(r.get('full_parity_ephem_vs_base') is trajectory_parity(r['ephem'], r['base']), f'pool_ab:{label}/s{seed} ephem parity flag mismatch')
            require(r.get('full_parity_seq_vs_base') is trajectory_parity(r['seq'], r['base']), f'pool_ab:{label}/s{seed} seq parity flag mismatch')
            require(r.get('ordered_commit_parity_pers_vs_seq') is ordered_commit_parity(r['pers'], r['seq'], total_evals),
                    f'pool_ab:{label}/s{seed} pers ordered_commit_parity flag mismatch')
            require(r.get('ordered_commit_parity_ephem_vs_seq') is ordered_commit_parity(r['ephem'], r['seq'], total_evals),
                    f'pool_ab:{label}/s{seed} ephem ordered_commit_parity flag mismatch')
        bs = med([float(r['base']['search_ms']) for r in runs])
        es = med([float(r['ephem']['search_ms']) for r in runs])
        ps = med([float(r['pers']['search_ms']) for r in runs])
        bl = med([float(r['base']['lifecycle_total_ms']) for r in runs])
        el = med([float(r['ephem']['lifecycle_total_ms']) for r in runs])
        pl = med([float(r['pers']['lifecycle_total_ms']) for r in runs])
        require(close(float(row['base_median_search_ms']), bs) and close(float(row['ephem_median_search_ms']), es) and
                close(float(row['pers_median_search_ms']), ps) and close(float(row['base_median_lifecycle_ms']), bl) and
                close(float(row['ephem_median_lifecycle_ms']), el) and close(float(row['pers_median_lifecycle_ms']), pl),
                f'pool_ab:{label} timing median mismatch')
        require(close(float(row['search_speedup_vs_base']), bs / ps) and
                close(float(row['lifecycle_speedup_vs_base']), bl / pl) and
                close(float(row['lifecycle_speedup_vs_ephem']), el / pl),
                f'pool_ab:{label} speedup mismatch')
        require(row.get('max_post_warmup_allocs_pers') == max(r['pers']['post_warmup_allocs'] for r in runs),
                f'pool_ab:{label} alloc aggregate mismatch')
        exp_all_par = all(r['full_parity_pers_vs_base'] and r['full_parity_ephem_vs_base'] and r['full_parity_seq_vs_base'] for r in runs)
        require(row.get('all_full_parity') is exp_all_par, f'pool_ab:{label} all_full_parity flag mismatch')
        exp_ord_par = all(r['ordered_commit_parity_pers_vs_seq'] and r['ordered_commit_parity_ephem_vs_seq'] for r in runs)
        require(row.get('all_ordered_commit_parity') is exp_ord_par, f'pool_ab:{label} all_ordered_commit_parity flag mismatch')

    # 2a. bimodal_wallclock_ab
    bimodal_ab = data.get('bimodal_wallclock_ab')
    require(isinstance(bimodal_ab, list) and len(bimodal_ab) == len(V8_0B_MANIFEST['bimodal_cases']), 'bimodal_wallclock_ab count mismatch')
    for row, (bench, q) in zip(bimodal_ab, V8_0B_MANIFEST['bimodal_cases']):
        verify_wallclock_group(row, bench, q, V8_0B_MANIFEST['bimodal_modes'],
                               V8_0B_MANIFEST['bimodal_budget_ms'], V8_0B_MANIFEST['bimodal_profile'], 0,
                               V8_0B_MANIFEST['bimodal_seeds'], f'bimodal:{bench}/q{q}')
        modes = row['modes']
        sp_m = float(modes['sync_prior']['median_completed_before'])
        ss_m = float(modes['sync_schur']['median_completed_before'])
        if sp_m > 0.0:
            require(close(float(row['throughput_ratio_async_prior_vs_sync_prior']), float(modes['async_prior']['median_completed_before']) / sp_m),
                    'bimodal throughput prior mismatch')
        else:
            require(row.get('throughput_ratio_async_prior_vs_sync_prior') is None, 'bimodal throughput prior must be null')
        if ss_m > 0.0:
            require(close(float(row['throughput_ratio_async_schur_vs_sync_schur']), float(modes['async_schur']['median_completed_before']) / ss_m),
                    'bimodal throughput schur mismatch')
        else:
            require(row.get('throughput_ratio_async_schur_vs_sync_schur') is None, 'bimodal throughput schur must be null')

    # 2b. timed_ask_ab (E02)
    timed_ask_ab = data.get('timed_ask_ab')
    require(isinstance(timed_ask_ab, list) and len(timed_ask_ab) == len(V8_0B_MANIFEST['timed_ask_cases']), 'timed_ask_ab count mismatch')
    for row, (bench, q) in zip(timed_ask_ab, V8_0B_MANIFEST['timed_ask_cases']):
        verify_wallclock_group(row, bench, q, V8_0B_MANIFEST['timed_ask_modes'],
                               V8_0B_MANIFEST['bimodal_budget_ms'], V8_0B_MANIFEST['bimodal_profile'], 1,
                               V8_0B_MANIFEST['timed_ask_seeds'], f'timed_ask:{bench}/q{q}')

    # 2c. dispatch_delay_probe (E01)
    probe = data.get('dispatch_delay_probe')
    require(isinstance(probe, dict), 'missing dispatch_delay_probe')
    verify_wallclock_run(probe, 'hartmann6', 4, 'async_prior', 25.0, 'constant_5ms', 0, 8799,
                         'dispatch_delay_probe', expect_inject_delay=15.0)

    # 3. latency_regimes_ab (E04)
    lreg = data.get('latency_regimes_ab')
    require(isinstance(lreg, list) and len(lreg) == len(V8_0B_MANIFEST['latency_regime_cases']), 'latency_regimes_ab count mismatch')
    for row, (rprof, rbud) in zip(lreg, V8_0B_MANIFEST['latency_regime_cases']):
        verify_wallclock_group(row, 'hartmann6', 4, V8_0B_MANIFEST['latency_regime_modes'],
                               rbud, rprof, 1, V8_0B_MANIFEST['latency_regime_seeds'], f'regime:{rprof}')

    # 4a. discrete_async_ab (Zero-Overhead Scheduling Model, E05 + F01)
    discrete_ab = data.get('discrete_async_ab')
    require(isinstance(discrete_ab, list) and len(discrete_ab) == len(V8_0B_MANIFEST['discrete_cases']), 'discrete_async_ab count mismatch')
    d_ev = V8_0B_MANIFEST['discrete_total_evals']
    df_ms, ds_ms = V8_0B_MANIFEST['discrete_fast_ms'], V8_0B_MANIFEST['discrete_slow_ms']
    exp_busy_sum = (d_ev // 4) * ds_ms + (d_ev - d_ev // 4) * df_ms
    for row, (bench, q) in zip(discrete_ab, V8_0B_MANIFEST['discrete_cases']):
        require(row.get('bench') == bench and row.get('q') == q and row.get('total_evals') == d_ev, f'discrete identity mismatch')
        modes = row.get('modes')
        require(isinstance(modes, dict) and set(modes.keys()) == set(V8_0B_MANIFEST['discrete_modes']), 'discrete modes mismatch')
        for mode in V8_0B_MANIFEST['discrete_modes']:
            md = modes[mode]
            mruns = md.get('runs')
            require(isinstance(mruns, list) and len(mruns) == len(V8_0B_MANIFEST['discrete_seeds']), 'discrete seed count mismatch')
            exp_mk, exp_rb = replay_discrete_schedule(q, mode.startswith('async_'), d_ev, df_ms, ds_ms)
            require(close(exp_rb, exp_busy_sum), 'internal discrete replay mismatch')
            for r, seed in zip(mruns, V8_0B_MANIFEST['discrete_seeds']):
                ctx = f'discrete:{bench}/q{q}/{mode}/s{seed}'
                require(r.get('cmd') == 'discrete_async' and r.get('bench') == bench and r.get('q') == q and
                        r.get('mode') == mode and r.get('seed') == seed and r.get('evaluations') == d_ev and
                        r.get('real_eval_calls') == d_ev, f'{ctx}: identity/eval mismatch')
                require(close(float(r['sim_makespan_ms']), exp_mk) and close(float(r['sim_worker_busy_ms_sum']), exp_busy_sum),
                        f'{ctx}: exact replayed makespan/busy mismatch')
                exp_u = exp_busy_sum / (float(q) * exp_mk)
                require(close(float(r['sim_worker_utilization']), exp_u, 1e-8) and float(r['sim_worker_utilization']) <= 1.0 + 1e-9,
                        f'{ctx}: sim_worker_utilization mismatch')
                if mode.startswith('async_'):
                    require(r.get('async_proposals_issued') == d_ev and r.get('async_completions') == d_ev and
                            r.get('async_cancellations') == 0 and r.get('async_in_flight_end') == 0,
                            f'{ctx}: discrete token conservation violation')
                check_witness(bench, r.get('best_score'), r.get('best_x'), ctx)
            require(close(float(md['median_best_score']), med([float(r['best_score']) for r in mruns])), f'discrete:{bench}/{mode} med score mismatch')
            require(close(float(md['median_makespan_ms']), med([float(r['sim_makespan_ms']) for r in mruns])), f'discrete:{bench}/{mode} med makespan mismatch')
        ap_s = [float(r['best_score']) for r in modes['async_prior']['runs']]
        as_s = [float(r['best_score']) for r in modes['async_schur']['runs']]
        an_s = [float(r['best_score']) for r in modes['async_none']['runs']]
        for key, a_v, b_v in [('stats_async_schur_vs_async_prior', as_s, ap_s),
                              ('stats_async_schur_vs_async_none', as_s, an_s),
                              ('stats_async_prior_vs_async_none', ap_s, an_s)]:
            exp_st = paired_stats_min(a_v, b_v)
            got_st = row.get(key)
            require(isinstance(got_st, dict) and got_st.get('wtl') == exp_st['wtl'] and
                    close(float(got_st['median_diff']), exp_st['median_diff'], 1e-8) and
                    close(float(got_st['norm_diff_median']), exp_st['norm_diff_median'], 1e-8) and
                    close(float(got_st['norm_diff_ci95'][0]), exp_st['norm_diff_ci95'][0], 1e-8) and
                    close(float(got_st['norm_diff_ci95'][1]), exp_st['norm_diff_ci95'][1], 1e-8) and
                    close(float(got_st['severe_regression_rate']), exp_st['severe_regression_rate'], 1e-8),
                    f'discrete:{bench}/q{q}: {key} mismatch')

    # 4b. discrete_q1_control (F02)
    dq1 = data.get('discrete_q1_control')
    require(isinstance(dq1, list) and len(dq1) == len(V8_0B_MANIFEST['discrete_q1_cases']), 'discrete_q1_control count mismatch')
    for row, (bench, init_n) in zip(dq1, V8_0B_MANIFEST['discrete_q1_cases']):
        require(row.get('bench') == bench and row.get('init_samples') == init_n, 'discrete_q1 identity mismatch')
        pairs = row.get('pairs')
        require(isinstance(pairs, list) and len(pairs) == len(V8_0B_MANIFEST['discrete_q1_seeds']), 'discrete_q1 seed mismatch')
        id_cnt = 0
        for p, seed in zip(pairs, V8_0B_MANIFEST['discrete_q1_seeds']):
            require(p.get('seed') == seed, 'discrete_q1 seed')
            check_witness(bench, p['sync']['best_score'], p['sync']['best_x'], f'q1:{bench}/sync/s{seed}')
            check_witness(bench, p['async']['best_score'], p['async']['best_x'], f'q1:{bench}/async/s{seed}')
            bit_id = (p['sync']['x_multiset_xor'] == p['async']['x_multiset_xor'] and
                      p['sync']['y_multiset_xor'] == p['async']['y_multiset_xor'] and
                      bit_equal_float(p['sync']['best_score'], p['async']['best_score']) and
                      bit_equal_vec(p['sync']['best_x'], p['async']['best_x']))
            require(p.get('bit_identical_trajectory') is bit_id, 'discrete_q1 parity flag mismatch')
            if bit_id:
                id_cnt += 1
        require(row.get('identical_count') == id_cnt, 'discrete_q1 identical_count mismatch')

    # 5a. timed_busy_cancel (B03/B04/R2-D01)
    timed_busy = data.get('timed_busy_cancel')
    require(isinstance(timed_busy, list) and len(timed_busy) == len(V8_0B_MANIFEST['timed_busy_cases']), 'timed_busy_cancel count mismatch')
    for row, (M, B, C, mode, bud_ms, target_phase) in zip(timed_busy, V8_0B_MANIFEST['timed_busy_cases']):
        require(row.get('M') == M and row.get('B') == B and row.get('C') == C and row.get('mode') == mode and
                close(float(row.get('budget_ms', -1)), bud_ms) and row.get('target_phase') == target_phase,
                f'timed_busy cell identity mismatch on M={M} B={B}')
        truns = row.get('runs')
        require(isinstance(truns, list) and len(truns) == len(V8_0B_MANIFEST['timed_busy_seeds']), 'timed_busy seed count mismatch')
        for r, seed in zip(truns, V8_0B_MANIFEST['timed_busy_seeds']):
            ctx = f'timed_busy:M{M}/B{B}/C{C}/{mode}/s{seed}'
            require(r.get('cmd') == 'timed_busy_cancel' and r.get('M') == M and r.get('B') == B and r.get('C') == C and
                    r.get('mode') == mode and r.get('seed') == seed and close(float(r.get('budget_ms', -1)), bud_ms),
                    f'{ctx}: nested identity mismatch')
            require(r.get('gp_ready_before') is True and r.get('gp_ready_after') is True and
                    r.get('fitted_size_before') == M and r.get('fitted_size_after') == M and
                    r.get('active_before') == B, f'{ctx}: pre/post GP or active count mismatch')
            for k_int in ('delta_gp_fit_attempts', 'delta_tiles_started', 'delta_tiles_completed', 'delta_tiles_cancelled',
                          'delta_busy_screening_started', 'delta_busy_screening_completed', 'delta_busy_screening_cancelled',
                          'delta_busy_schur_started', 'delta_busy_schur_completed',
                          'delta_busy_factor_started', 'delta_busy_factor_completed', 'delta_busy_factor_cancelled',
                          'delta_busy_proj_started', 'delta_busy_proj_completed', 'delta_busy_proj_cancelled',
                          'delta_busy_commit_completed', 'delta_slot_select_started', 'delta_slot_select_cancelled',
                          'delta_schur_cancellations', 'delta_abandoned_steps', 'delta_issued', 'timed_allocs'):
                require(nonneg_int(r.get(k_int)), f'{ctx}: invalid {k_int}')
            require(isinstance(r.get('all_busy_preserved'), bool) and isinstance(r.get('state_fp_unchanged'), bool),
                    f'{ctx}: invalid state-preservation flags')
            require(r['delta_tiles_completed'] + r['delta_tiles_cancelled'] == r['delta_tiles_started'],
                    f'{ctx}: tile conservation violation')
            require(r['delta_busy_screening_completed'] + r['delta_busy_screening_cancelled'] <= r['delta_busy_screening_started'],
                    f'{ctx}: busy_screening conservation violation')
            require(r['delta_busy_factor_completed'] + r['delta_busy_factor_cancelled'] <= r['delta_busy_factor_started'],
                    f'{ctx}: busy_factor conservation violation')
            require(r['delta_busy_proj_completed'] + r['delta_busy_proj_cancelled'] <= r['delta_busy_proj_started'],
                    f'{ctx}: busy_proj conservation violation')
            require(r['delta_slot_select_cancelled'] <= r['delta_slot_select_started'],
                    f'{ctx}: slot_select conservation violation')
            # Phase ordering, commit conservation, & cross-counter Schur cancellation implications (Codex #2 & #6)
            require(r['delta_busy_commit_completed'] == r['delta_busy_schur_completed'] and
                    r['delta_busy_commit_completed'] <= r['delta_busy_proj_completed'] <= r['delta_busy_proj_started'] <=
                    r['delta_busy_factor_completed'] <= r['delta_busy_factor_started'] <= r['delta_busy_schur_started'],
                    f'{ctx}: busy-Schur phase ordering/commit conservation violation')
            require(r['delta_busy_factor_cancelled'] + r['delta_busy_proj_cancelled'] <= r['delta_schur_cancellations'],
                    f'{ctx}: missing Schur cancellation accounting for factor/projection cancel')
            require(finite_num(r.get('elapsed_ms')) and finite_num(r.get('overshoot_ms')), f'{ctx}: invalid timing')
            require(close(float(r['overshoot_ms']), max(0.0, float(r['elapsed_ms']) - bud_ms), 1e-8),
                    f'{ctx}: overshoot formula mismatch')
            prod = r.get('produced_token')
            require(isinstance(prod, bool), f'{ctx}: invalid produced_token')
            require(r['delta_issued'] == (1 if prod else 0), f'{ctx}: delta_issued != produced_token')
            require(r['active_after'] == B + (1 if prod else 0), f'{ctx}: active_after conservation violation')
            if prod:
                require(r['delta_abandoned_steps'] == 0 and r['delta_tiles_cancelled'] == 0 and
                        r['delta_busy_screening_cancelled'] == 0 and
                        r['delta_schur_cancellations'] == 0 and r['delta_busy_factor_cancelled'] == 0 and
                        r['delta_busy_proj_cancelled'] == 0 and r['delta_slot_select_cancelled'] == 0,
                        f'{ctx}: produced_token=true contradicts cancellation counters')
            else:
                require(r['delta_abandoned_steps'] <= 1, f'{ctx}: >1 abandoned_steps on single ask_async')
                # Note: an authentic 0-distinct-candidate pool exhaustion can return produced_token=false with abandoned_steps=0 (G05)!
                require(r['delta_tiles_cancelled'] + r['delta_schur_cancellations'] <= 1,
                        f'{ctx}: >1 cancellation event in single ask_async')
        require(close(float(row['median_overshoot_ms']), med([float(r['overshoot_ms']) for r in truns])), 'timed_busy med_ov mismatch')
        require(close(float(row['max_overshoot_ms']), max(float(r['overshoot_ms']) for r in truns)), 'timed_busy max_ov mismatch')
        require(row.get('total_gp_fit_attempts') == sum(r['delta_gp_fit_attempts'] for r in truns), 'timed_busy fits mismatch')
        require(row.get('total_timed_allocs') == sum(r['timed_allocs'] for r in truns), 'timed_busy allocs mismatch')
        require(row.get('total_tiles_cancelled') == sum(r['delta_tiles_cancelled'] for r in truns), 'timed_busy tiles_cancelled mismatch')
        require(row.get('total_busy_screening_cancelled') == sum(r['delta_busy_screening_cancelled'] for r in truns), 'timed_busy bscr_cancelled mismatch')
        require(row.get('total_busy_factor_cancelled') == sum(r['delta_busy_factor_cancelled'] for r in truns), 'timed_busy bfac_cancelled mismatch')
        require(row.get('total_busy_proj_cancelled') == sum(r['delta_busy_proj_cancelled'] for r in truns), 'timed_busy bproj_cancelled mismatch')
        require(row.get('total_slot_select_cancelled') == sum(r['delta_slot_select_cancelled'] for r in truns), 'timed_busy slot_cancelled mismatch')
        require(row.get('total_schur_cancellations') == sum(r['delta_schur_cancellations'] for r in truns), 'timed_busy schur_cancelled mismatch')
        require(row.get('total_busy_schur_started') == sum(r['delta_busy_schur_started'] for r in truns), 'timed_busy bsu_started mismatch')
        exp_state_pres = all(r['all_busy_preserved'] and r['state_fp_unchanged'] for r in truns)
        require(row.get('all_state_preserved') is exp_state_pres, 'timed_busy all_state_preserved aggregate mismatch')

    # 5b. high_concurrency_cost (F03/C04)
    hconc = data.get('high_concurrency_cost')
    exp_hc_n = len(V8_0B_MANIFEST['high_concurrency_bs']) * len(V8_0B_MANIFEST['high_concurrency_modes'])
    require(isinstance(hconc, list) and len(hconc) == exp_hc_n, 'high_concurrency_cost count mismatch')
    for r in hconc:
        require(r.get('cmd') == 'high_concurrency_cost' and r.get('fitted_size') == V8_0B_MANIFEST['high_concurrency_M'],
                'high_concurrency identity mismatch')
        require(finite_num(r.get('median_ask_ms')) and float(r['median_ask_ms']) > 0.0, 'high_concurrency invalid median_ask_ms')
        require(close(float(r['proposals_per_sec']), 1000.0 / float(r['median_ask_ms']), 1e-6), 'high_concurrency throughput formula')
        require(nonneg_int(r.get('loop_allocs')) and nonneg_int(r.get('est_buffer_bytes')) and
                nonneg_int(r.get('delta_prior_pen_saturations')), 'high_concurrency invalid counters')

    # 6. late_reply_stress (G04)
    late_reply = data.get('late_reply_stress')
    require(isinstance(late_reply, list) and len(late_reply) == len(V8_0B_MANIFEST['late_reply_qs']), 'late_reply count mismatch')
    for row, q in zip(late_reply, V8_0B_MANIFEST['late_reply_qs']):
        require(row.get('q') == q, 'late_reply q mismatch')
        lruns = row.get('runs')
        require(isinstance(lruns, list) and len(lruns) == len(V8_0B_MANIFEST['late_reply_seeds']), 'late_reply seed mismatch')
        for r, seed in zip(lruns, V8_0B_MANIFEST['late_reply_seeds']):
            ctx = f'late_reply:q{q}/s{seed}'
            require(r.get('cmd') == 'late_reply_stress' and r.get('q') == q and r.get('seed') == seed and
                    r.get('evaluations') == V8_0B_MANIFEST['late_reply_total_evals'] and
                    r.get('async_completions') == r['evaluations'] and r.get('async_in_flight_end') == 0,
                    f'{ctx}: identity/completion violation')
            require(r['async_proposals_issued'] == r['async_completions'] + r['async_cancellations'],
                    f'{ctx}: token conservation violation')
            require(r['async_cancellations'] == r['prewrap_cancels'] + r['midrun_cancels'] + r['tail_cancels'],
                    f'{ctx}: cancellation breakdown violation')
            require(r['stale_replies_injected'] == r['cancelled_stale'] + r['duplicate_stale'] + r['retired_wrap_stale'],
                    f'{ctx}: stale sum mismatch')
            require(r['strict_tell_rejects'] == r['stale_replies_injected'] and
                    r['async_stale_ignored'] == r['stale_replies_injected'] and
                    r['fp_checks'] == r['stale_replies_injected'],
                    f'{ctx}: stale rejection/fp_checks mismatch')
            require(nonneg_int(r.get('fp_mismatches')), f'{ctx}: invalid fp_mismatches')
            check_witness('hartmann6', r.get('best_score'), r.get('best_x'), ctx)
        require(row.get('total_fp_checks') == sum(r['fp_checks'] for r in lruns) and
                row.get('total_fp_mismatches') == sum(r['fp_mismatches'] for r in lruns),
                'late_reply fp aggregate mismatch')

    # 7. v8_0b_nonregression (H03)
    nonreg = data.get('v8_0b_nonregression')
    require(isinstance(nonreg, list) and len(nonreg) == len(V8_0B_MANIFEST['nonregression_subtests']), 'nonregression count mismatch')
    for row, sub in zip(nonreg, V8_0B_MANIFEST['nonregression_subtests']):
        require(row.get('subtest') == sub, 'nonregression subtest mismatch')
        nruns = row.get('runs')
        require(isinstance(nruns, list) and len(nruns) == len(V8_0B_MANIFEST['nonregression_seeds']), 'nonregression seed mismatch')
        for r, seed in zip(nruns, V8_0B_MANIFEST['nonregression_seeds']):
            require(r.get('seed') == seed, 'nonregression seed')
            for side in ('base', 'opt'):
                s = r[side]
                if sub != 'timed_15ms':
                    check_witness('hartmann6', s['best_score'], s['best_x'], f'nonreg:{sub}/{side}/s{seed}')
                    if sub == 'exc_recovery':
                        # R2-B02 + Codex #2: verify physical attempt/success/failure conservation and engine agreement
                        for fk in ('eval_attempts', 'eval_succeeded', 'eval_failed',
                                   'real_eval_attempts', 'real_eval_successes', 'real_eval_failures', 'real_eval_calls'):
                            require(nonneg_int(s.get(fk)), f'nonreg:exc_recovery/{side}/s{seed}: invalid {fk}')
                        require(s['real_eval_attempts'] == s['real_eval_successes'] + s['real_eval_failures'],
                                f'nonreg:exc_recovery/{side}/s{seed}: physical attempt conservation mismatch')
                        require(s['real_eval_attempts'] == s['eval_attempts'] and
                                s['real_eval_calls'] == s['real_eval_successes'] == s['eval_succeeded'] == s['evaluations'] == 32 and
                                s['real_eval_failures'] == s['eval_failed'],
                                f'nonreg:exc_recovery/{side}/s{seed}: physical vs engine failure counters mismatch')
                        require(s['caught_exc'] is True and s['caught_nan'] is True and s['real_eval_failures'] >= 2,
                                f'nonreg:exc_recovery/{side}/s{seed}: missing injected exception/NaN failures')
                else:
                    check_witness('hartmann6', s['final_score'], s['final_x'], f'nonreg:{sub}/{side}/s{seed}:final')
                    if s['has_admissible']:
                        check_witness('hartmann6', s['admissible_score'], s['admissible_x'], f'nonreg:{sub}/{side}/s{seed}:adm')
                        require(float(s['final_score']) <= float(s['admissible_score']), f'nonreg: final > adm')
            if sub != 'timed_15ms':
                rb, ro = r['base'], r['opt']
                par = (rb['evaluations'] == ro['evaluations'] and rb['real_eval_calls'] == ro['real_eval_calls'] and
                       rb['surrogate_queries'] == ro['surrogate_queries'] and
                       rb['x_multiset_xor'] == ro['x_multiset_xor'] and rb['y_multiset_xor'] == ro['y_multiset_xor'] and
                       bit_equal_float(rb['best_score'], ro['best_score']) and bit_equal_vec(rb['best_x'], ro['best_x']))
                if sub == 'exc_recovery':
                    par = par and all(
                        rb[k] == ro[k] for k in (
                            'eval_attempts', 'eval_succeeded', 'eval_failed',
                            'real_eval_attempts', 'real_eval_successes', 'real_eval_failures',
                        )
                    )
                require(r.get('bit_exact') is par, f'nonreg:{sub}/s{seed} bit_exact flag mismatch')
        # Codex #2: independently authenticate row-level nonregression aggregates!
        if sub != 'timed_15ms':
            require(row.get('all_bit_exact') is all(r['bit_exact'] for r in nruns),
                    f'nonreg:{sub} all_bit_exact aggregate mismatch')
        else:
            require(close(float(row['base_median_overshoot_ms']), med([float(r['base']['overshoot_ms']) for r in nruns])) and
                    close(float(row['opt_median_overshoot_ms']), med([float(r['opt']['overshoot_ms']) for r in nruns])) and
                    row.get('opt_total_started_after') == sum(r['opt']['started_after_deadline'] for r in nruns),
                    f'nonreg:timed_15ms aggregate mismatch')


# ============================================================================
# Part B: Experiment Qualification Gates (G05 — explicitly separated from authenticity!)
# ============================================================================

def evaluate_qualification_gates(data: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    for row in data['pool_ab']:
        if not row['all_full_parity']:
            failures.append(f"pool_ab:{row['label']} failed multiset/slice parity vs V8.0a")
        if not row['all_ordered_commit_parity']:
            failures.append(f"pool_ab:{row['label']} failed per-commit ordered trajectory parity (pers/ephem vs seq)")
        if row['threads_b'] == 0 and row['max_post_warmup_allocs_pers'] != 0:
            failures.append(f"pool_ab:{row['label']} had non-zero persistent post-warmup allocs")
    for grp_name in ('bimodal_wallclock_ab', 'timed_ask_ab', 'latency_regimes_ab'):
        for row in data[grp_name]:
            for mode, md in row['modes'].items():
                if md['total_dispatched_after_deadline'] != 0:
                    failures.append(f"{grp_name}:{row['bench']}/{row['profile']}/{mode} had late dispatches ({md['total_dispatched_after_deadline']})")
                if mode == 'async_schur':
                    if any(r['busy_schur_updates_completed'] == 0 for r in md['runs']):
                        failures.append(f"{grp_name}:{row['bench']}/{row['profile']}/async_schur had 0 busy_schur updates")
    if data['dispatch_delay_probe']['dispatched_after_deadline'] < 1:
        failures.append('dispatch_delay_probe failed to detect injected late enqueue (tautological check!)')
    for row in data['discrete_q1_control']:
        if row['aligned_mod4'] and row['identical_count'] != len(row['pairs']):
            failures.append(f"discrete_q1:{row['bench']} aligned init_samples={row['init_samples']} not 100% bit-identical")
    phase_field_map = {
        'tile_cancel': 'total_tiles_cancelled',
        'screening_cancel': 'total_busy_screening_cancelled',
        'factor_cancel': 'total_busy_factor_cancelled',
        'projection_cancel': 'total_busy_proj_cancelled',
        'slot_select_cancel': 'total_slot_select_cancelled',
    }
    for row in data['timed_busy_cancel']:
        if row['total_gp_fit_attempts'] != 0:
            failures.append(f"timed_busy:M{row['M']}/B{row['B']} performed GP refits inside warm-screening")
        if row['total_timed_allocs'] != 0:
            failures.append(f"timed_busy:M{row['M']}/B{row['B']} allocated inside timed ask_async")
        if not row['all_state_preserved']:
            failures.append(f"timed_busy:M{row['M']}/B{row['B']} mutated active tokens or state on abort")
        tp = row.get('target_phase')
        if tp is not None:
            if tp not in phase_field_map:
                failures.append(f"timed_busy:M{row['M']}/B{row['B']} unknown target_phase {tp}")
            elif row[phase_field_map[tp]] == 0:
                failures.append(f"timed_busy:M{row['M']}/B{row['B']} missed targeted phase cancellation '{tp}' ({phase_field_map[tp]}==0)")
    for r in data['high_concurrency_cost']:
        if r['loop_allocs'] != 0:
            failures.append(f"high_concurrency:B{r['B']}/{r['mode']} allocated in hot loop")
    for row in data['late_reply_stress']:
        if row['total_fp_mismatches'] != 0:
            failures.append(f"late_reply:q{row['q']} had {row['total_fp_mismatches']} fingerprint mismatches")
        if row['total_duplicate_stale'] == 0 or row['total_retired_wrap_stale'] == 0:
            failures.append(f"late_reply:q{row['q']} missed mixed duplicate/retired-wrap replies")
        if any(r['midrun_cancels'] != row['target_cancels'] for r in row['runs']):
            failures.append(f"late_reply:q{row['q']} missed target_cancels")
    for row in data['v8_0b_nonregression']:
        if row['subtest'] != 'timed_15ms' and not row['all_bit_exact']:
            failures.append(f"nonregression:{row['subtest']} failed bit-exact parity vs V8.0a")
        if row['subtest'] == 'timed_15ms' and row['opt_total_started_after'] != 0:
            failures.append(f"nonregression:timed_15ms had started_after_deadline={row['opt_total_started_after']}")
    return failures


# ============================================================================
# Deterministic English Markdown Report Generator
# ============================================================================

def render_markdown(data: Dict[str, Any]) -> str:
    p = data['provenance']
    gate_fails = evaluate_qualification_gates(data)
    lines: List[str] = [
        '# Libga V8.0b Qualification Report — Asynchronous Token Ask/Tell, Busy-Point Hallucination & Persistent Worker Pool',
        '',
        '## 1. Provenance, Authenticity & Qualification Gates',
        '',
        f"- **Baseline (pinned Git commit)**: `{p['baseline_git_sha']}` (V8.0a `main`, headers SHA-256 `{p['baseline_headers_digest'][:16]}...`)",
        f"- **Candidate (V8.0b)**: headers SHA-256 `{p['opt_headers_digest'][:16]}...`",
        f"- **Harness**: `benchmarks/v8_0b/qual.cpp` (SHA-256 `{p['qual_cpp_sha256'][:16]}...`)",
        f"- **Distinct Executables**: baseline `{p['baseline_binary_sha256'][:16]}...` vs V8.0b `{p['opt_binary_sha256'][:16]}...`",
        f"- **Toolchain / Platform**: `{p['compiler']}` on `{p['platform']}`",
        f"- **Qualification Gates**: `{'ALL PASS (0 failures)' if not gate_fails else f'FAIL ({len(gate_fails)})'}` — separated explicitly from internal authenticity verification (`verify_results` accepts authentic unfavorable outcomes while rejecting tampering, physical violations, and trace inconsistencies).",
        '- **Event-Trace Verification**: every real multi-threaded run records a per-job event trace `[seq, is_slow, assigned_ms, enqueue_ms, start_ms, finish_ms, recv_ms, commit_ms, score, cancelled, x]` reconstructed independently in pure Python (coordinate bounds, objective score recomputation, exact latency profile including `spatial_x0_1_20` from `x[0]`, `enqueue <= start <= finish <= recv <= commit`, per-job latency lower bounds, sweep-line `max_concurrency <= W`, windowed `[0, T]` and full-drain utilization `<= 1.0 + 1e-4`, 3-level admissibility with witness-in-events identity, and token conservation).',
        '',
        '---',
        '',
        '## 2. Persistent vs Ephemeral vs Sequential `BatchWorkerPool` (Ordered Commit Parity & Lifecycle Timings)',
        '',
        'Compares sequential `run()` (`seq`), pinned V8.0a (`base`), V8.0b ephemeral (`ephem`), and V8.0b persistent (`pers`, default) in balanced AB/BA order across 5 seeds. Across V8.0b (`seq`, `ephem`, `pers`), exact per-commit logical order parity is verified directly inside `commit_sample_validated()` via `commit_order_fp` (hashing commit index, coordinates, score, and post-commit incumbent for every observation); pinned V8.0a (`base`) is compared via order-independent coordinate/score multisets (`x_xor/sum`, `y_xor/sum`), per-slice commit counts (`slice_commit_count_fp`), slice-boundary incumbents, `surrogate_queries`, `best_score`, and `best_x`. Lifecycle totals explicitly include construction (`build_ms`), first slice (`first_call_ms`), reused slices (`post_warmup_ms`), and teardown (`shutdown_ms`).',
        '',
        '| Case | `q` | Threads | Slice / Total | Delay (µs) | Base Life (ms) | Ephem Life (ms) | Pers Life (ms) | Pers 1st / Reuse / Shutdown (ms) | Search Speedup | Life Speedup vs Base | Post-Warmup Allocs | Ordered / Base Parity |',
        '|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|:---:|',
    ]
    for r in data['pool_ab']:
        th_s = f"{r['threads']}" if r['threads_b'] == 0 else f"{r['threads']}<->{r['threads_b']}"
        par_s = f"{'YES' if r['all_ordered_commit_parity'] else 'NO'} / {'YES' if r['all_full_parity'] else 'NO'}"
        lines.append(
            f"| `{r['label']}` | {r['q']} | {th_s} | {r['slice_work']}/{r['total_evals']} | {r['delay_us']} "
            f"| {r['base_median_lifecycle_ms']:.3f} | {r['ephem_median_lifecycle_ms']:.3f} | {r['pers_median_lifecycle_ms']:.3f} "
            f"| {r['pers_median_first_call_ms']:.2f} / {r['pers_median_post_warmup_ms']:.2f} / {r['pers_median_shutdown_ms']:.2f} "
            f"| {r['search_speedup_vs_base']:.2f}x | **{r['lifecycle_speedup_vs_base']:.2f}x** "
            f"| {r['max_post_warmup_allocs_pers']} | {par_s} |"
        )

    lines += [
        '',
        '> Break-even summary: a single `run_parallel()` call (`single_call_4` / `single_large_120`) pays the full pool creation + teardown cost with zero reuse (`~1.0x` lifecycle), whereas >= 2 sliced calls already amortize spawns and high-slice workloads (`sliced_30x4_0us`, `sliced_48x2_10d`) achieve substantial full-lifecycle speedups with `0` post-warmup heap allocations.',
        '',
        '---',
        '',
        '## 3. Real Multi-Threaded Bimodal Latency (1 ms / 20 ms, 25% Slow, 120 ms, 10 Seeds)',
        '',
        f"Uses non-tautological mutex-guarded enqueue timestamps (`dispatch_delay_probe` with 15 ms injected delay detected `{data['dispatch_delay_probe']['dispatched_after_deadline']}` late enqueues, proving the check is live). Reports BOTH **physically deadline-admissible** (`finish <= T`) and **optimizer-committed admissible** (`commit <= T`) incumbents, plus windowed `[0, T]` vs full-drain worker utilization.",
        '',
        '| Benchmark | `q` | Mode | Med Done <= T | Med Commit <= T | Win [0,T] Util | Full-Drain Util | Med Phys Adm Score | Med Commit Adm Score | Mean Busy Dist | Throughput vs Sync |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in data['bimodal_wallclock_ab']:
        for m in V8_0B_MANIFEST['bimodal_modes']:
            md = r['modes'][m]
            ps_s = f"{md['median_phys_admissible_score']:.4f}" if md['median_phys_admissible_score'] is not None else 'N/A'
            cs_s = f"{md['median_committed_admissible_score']:.4f}" if md['median_committed_admissible_score'] is not None else 'N/A'
            if m == 'async_prior':
                rv = r['throughput_ratio_async_prior_vs_sync_prior']
                ratio_s = f"**{rv:.2f}x**" if rv is not None else 'N/A'
            elif m == 'async_schur':
                rv = r['throughput_ratio_async_schur_vs_sync_schur']
                ratio_s = f"**{rv:.2f}x**" if rv is not None else 'N/A'
            else:
                ratio_s = '-'
            lines.append(
                f"| `{r['bench']}` | {r['q']} | `{m}` | {md['median_completed_before']:.1f} | {md['median_committed_before']:.1f} "
                f"| {100.0 * md['median_window_utilization']:.1f}% | {100.0 * md['median_full_drain_utilization']:.1f}% "
                f"| {ps_s} | {cs_s} | {md['mean_min_busy_norm_dist']:.4f} | {ratio_s} |"
            )

    lines += [
        '',
        '### 3b. Timed-Ask Cooperative Acquisition (`Budget` Passed to `ask()` / `ask_async()`, 5 Seeds)',
        '',
        '| Benchmark | `q` | Mode | Med Done <= T | Med Commit <= T | Med Acq Time (ms) | Med Abandoned Acq (ms) | Max Coord Overshoot (ms) | Pre-Dispatch Abandoned | Med Commit Adm Score |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in data['timed_ask_ab']:
        for m in V8_0B_MANIFEST['timed_ask_modes']:
            md = r['modes'][m]
            cs_s = f"{md['median_committed_admissible_score']:.4f}" if md['median_committed_admissible_score'] is not None else 'N/A'
            lines.append(
                f"| `{r['bench']}` | {r['q']} | `{m}` | {md['median_completed_before']:.1f} | {md['median_committed_before']:.1f} "
                f"| {md['median_acq_ms_sum']:.2f} | {md['median_abandoned_acq_ms']:.3f} | {md['max_coord_overshoot_ms']:.3f} "
                f"| {md['total_proposals_abandoned_pre_dispatch']} | {cs_s} |"
            )

    lines += [
        '',
        '### 3c. Latency Regime Controls (`hartmann6`, `q=4`, Timed-Ask, 5 Seeds)',
        '',
        'Shows where async helps (skewed/bimodal/long-tail/spatial latencies), where it is neutral (`constant_5ms`), and where acquisition overhead dominates (`cheap_50us`).',
        '',
        '| Latency Profile | Budget (ms) | `sync_prior` Done<=T | `async_prior` Done<=T | `async_schur` Done<=T | `async_prior` vs Sync | `async_schur` vs Sync | `async_prior` Win Util |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in data['latency_regimes_ab']:
        ms = r['modes']
        rp = f"{r['throughput_ratio_async_prior_vs_sync_prior']:.2f}x" if r['throughput_ratio_async_prior_vs_sync_prior'] is not None else 'N/A'
        rs = f"{r['throughput_ratio_async_schur_vs_sync_prior']:.2f}x" if r['throughput_ratio_async_schur_vs_sync_prior'] is not None else 'N/A'
        lines.append(
            f"| `{r['profile']}` | {r['budget_ms']:.0f} | {ms['sync_prior']['median_completed_before']:.1f} "
            f"| {ms['async_prior']['median_completed_before']:.1f} | {ms['async_schur']['median_completed_before']:.1f} "
            f"| {rp} | {rs} | {100.0 * ms['async_prior']['median_window_utilization']:.1f}% |"
        )

    lines += [
        '',
        '---',
        '',
        '## 4. Zero-Overhead Scheduling Model (120 Fixed Evals, 1 ms / 20 ms, 20 Seeds)',
        '',
        'Deterministic zero-overhead scheduling model isolating equal-evaluation quality and theoretical barrier-free makespan (`690.0 ms` exact total worker compute, zero acquisition/coordination cost — NOT a wall-clock measurement). Per-cell statistics report paired W/T/L, normalized median paired difference (negative favors first mode), 2,000-resample bootstrap 95% CI, and severe regression rate (`> 0.5 * scale`); 6 cells × 20 seeds are NOT treated as 120 independent experiments.',
        '',
        '| Benchmark | `q` | Mode | Med Best Score | Med Makespan (ms) | Sim Util | Mean Min Busy Dist | Makespan Speedup |',
        '|---|---:|---|---:|---:|---:|---:|---:|',
    ]
    for r in data['discrete_async_ab']:
        for m in V8_0B_MANIFEST['discrete_modes']:
            md = r['modes'][m]
            sp_s = f"**{r['makespan_speedup_async_prior_vs_sync_prior']:.2f}x**" if m == 'async_prior' else (
                   f"**{r['makespan_speedup_async_schur_vs_sync_schur']:.2f}x**" if m == 'async_schur' else '-')
            lines.append(
                f"| `{r['bench']}` | {r['q']} | `{m}` | {md['median_best_score']:.4f} "
                f"| {md['median_makespan_ms']:.1f} | {100.0 * md['median_utilization']:.1f}% "
                f"| {md['mean_min_busy_norm_dist']:.4f} | {sp_s} |"
            )

    lines += [
        '',
        '### 4b. Per-Cell Paired Diversity Statistics (20 Seeds, Normalized Diff & Bootstrap 95% CI)',
        '',
        '| Benchmark | `q` | `async_schur` vs `async_prior` (W/T/L, Norm Med [95% CI], SevReg) | `async_schur` vs `async_none` (W/T/L, Norm Med [95% CI], SevReg) | `async_prior` vs `async_none` (W/T/L, Norm Med [95% CI], SevReg) |',
        '|---|---:|---|---|---|',
    ]
    def fmt_st(st: Dict[str, Any]) -> str:
        w, t, l = st['wtl']
        lo, hi = st['norm_diff_ci95']
        return f"{w}W/{t}T/{l}L, {st['norm_diff_median']:+.3f} [{lo:+.3f}, {hi:+.3f}], {100.0 * st['severe_regression_rate']:.0f}%"

    for r in data['discrete_async_ab']:
        lines.append(
            f"| `{r['bench']}` | {r['q']} | {fmt_st(r['stats_async_schur_vs_async_prior'])} "
            f"| {fmt_st(r['stats_async_schur_vs_async_none'])} | {fmt_st(r['stats_async_prior_vs_async_none'])} |"
        )

    lines += [
        '',
        '### 4c. `q = 1` Sync vs Async Control (EI/LCB `batches_completed` Alignment Factor, 5 Seeds)',
        '',
        'Sync `ask()/tell_batch()` increments `batches_completed` during LHS batches while async only counts non-LHS windows. Because EI/LCB alternates on `(batches_completed & 3) != 3`, `init_samples % 4 == 0` yields **bit-identical** trajectories at `q = 1`, whereas `init_samples % 4 != 0` shifts the post-LHS EI/LCB phase independently of scheduling.',
        '',
        '| Benchmark | `init_samples` | `init % 4 == 0` | Sync `batches_completed` | Async `batches_completed` | Bit-Identical Seeds |',
        '|---|---:|:---:|---:|---:|:---:|',
    ]
    for r in data['discrete_q1_control']:
        lines.append(
            f"| `{r['bench']}` | {r['init_samples']} | {'YES' if r['aligned_mod4'] else 'NO'} "
            f"| {r['sync_batches_completed']} | {r['async_batches_completed']} | {r['identical_count']}/{len(r['pairs'])} |"
        )

    lines += [
        '',
        '---',
        '',
        '## 5. Warm-Screening Timed Busy Cancellation (Combined Large Limits & Targeted Phase Gates)',
        '',
        'Verifies zero GP refits, zero timed heap allocations, full raw-archive + active-token-coordinate preservation on abort (`preserved_data_fingerprint`), and explicit per-cell phase cancellation gates (`target_phase`: `tile_cancel`, `screening_cancel`, `factor_cancel`, `projection_cancel`) up to `M=2048, B=255, C=4096`. Deterministic `M=2048, B=64` mid-row `busy_factor` and mid-projection `busy_proj` internal loop cancellations are additionally verified via `BasicBudget<StepClock>` in `tests/audit_test.cpp`.',
        '',
        '| `M` | `B` | `C` | Mode | Budget (ms) | Target Phase | Busy-Schur Started | Tiles / BScr / BFac / BProj / Slot Cancels | Med Overshoot (ms) | Max Overshoot (ms) | Data Preserved |',
        '|---:|---:|---:|---|---:|---|---:|:---:|---:|---:|:---:|',
    ]
    for r in data['timed_busy_cancel']:
        c_str = (f"{r['total_tiles_cancelled']}/{r['total_busy_screening_cancelled']}/"
                 f"{r['total_busy_factor_cancelled']}/{r['total_busy_proj_cancelled']}/{r['total_slot_select_cancelled']}")
        tp_s = f"`{r['target_phase']}`" if r['target_phase'] else '-'
        lines.append(
            f"| {r['M']} | {r['B']} | {r['C']} | `{r['mode']}` | {r['budget_ms']:.2f} | {tp_s} | {r['total_busy_schur_started']} "
            f"| {c_str} | {r['median_overshoot_ms']:.3f} | {r['max_overshoot_ms']:.3f} "
            f"| {'YES' if r['all_state_preserved'] else 'NO'} |"
        )

    lines += [
        '',
        '### 5b. High-Concurrency Coordination Cost & `prior_kernel` Saturation (`M=64, C=256, d=6`)',
        '',
        '| `B` (Busy) | Mode | Med `ask_async` (ms) | Proposals / sec | Est Buffer (KiB) | Mean Busy Dist | Prior Saturations | Hot-Loop Allocs |',
        '|---:|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in data['high_concurrency_cost']:
        lines.append(
            f"| {r['B']} | `{r['mode']}` | {r['median_ask_ms']:.4f} | {r['proposals_per_sec']:.1f} "
            f"| {r['est_buffer_bytes'] / 1024.0:.1f} | {r['mean_min_busy_norm_dist']:.4f} "
            f"| {r['delta_prior_pen_saturations']} | {r['loop_allocs']} |"
        )

    lines += [
        '',
        '---',
        '',
        '## 6. Mixed Late-Reply Isolation Stress & Fingerprint Invariance (5 Seeds × 60 Evals)',
        '',
        'Mixes mid-run cancelled replies, replayed duplicate completed replies, and post-1024-FIFO-wrap retired replies; checks full raw-archive + active-token + LHS-retry + pending-batch + retired-ring `strict_state_fingerprint` (excluding only `async_stale_ignored`) before and after EVERY stale reply.',
        '',
        '| `q` | Target Cancels | Stale (Canc / Dup / Wrap) | Strict `tell()` Rejects | `try_tell()` Ignored | State FP Checks / Mismatches | Med Best Score |',
        '|---:|---:|:---:|---:|---:|:---:|---:|',
    ]
    for r in data['late_reply_stress']:
        lines.append(
            f"| {r['q']} | {r['target_cancels']} | {r['total_cancelled_stale']} / {r['total_duplicate_stale']} / {r['total_retired_wrap_stale']} "
            f"| {r['total_strict_rejects']} | {r['total_stale_ignored']} "
            f"| {r['total_fp_checks']} / {r['total_fp_mismatches']} | {r['median_best_score']:.4f} |"
        )

    lines += [
        '',
        '---',
        '',
        '## 7. Live Targeted Non-Regression vs Pinned V8.0a (`4c87f96`, 3 Seeds)',
        '',
        '| Subtest | Bit-Exact vs V8.0a | Notes |',
        '|---|:---:|---|',
    ]
    for r in data['v8_0b_nonregression']:
        if r['subtest'] == 'exc_recovery':
            att = sum(x['opt']['real_eval_attempts'] for x in r['runs'])
            suc = sum(x['opt']['real_eval_successes'] for x in r['runs'])
            fail = sum(x['opt']['real_eval_failures'] for x in r['runs'])
            lines.append(f"| `exc_recovery` | {'YES (3/3)' if r['all_bit_exact'] else 'NO'} | Exact parity; physical `attempts={att}` == `successes={suc}` + `failures={fail}` == engine counters |")
        elif r['subtest'] != 'timed_15ms':
            lines.append(f"| `{r['subtest']}` | {'YES (3/3)' if r['all_bit_exact'] else 'NO'} | Exact multiset x/y, `best_score`, `best_x`, `surrogate_queries` |")
        else:
            lines.append(
                f"| `timed_15ms` | N/A (wall-clock) | V8.0a med overshoot {r['base_median_overshoot_ms']:.3f} ms vs V8.0b {r['opt_median_overshoot_ms']:.3f} ms (`started_after={r['opt_total_started_after']}`) |"
            )

    lines += [
        '',
        '---',
        '',
        '## 8. Documented Contracts & Scope Boundaries',
        '',
        '- **Process-local tokens**: `ProposalToken` is a process-local, non-persistent, non-secret correlation handle (not valid across restarts; beyond 1,024 FIFO retirements, structural monotonicity bounds guarantee zero archive mutation without proving exact historical tuple issuance).',
        '- **Borrowed view lifetime**: `active_token_coords(tok)` is valid ONLY while `tok` remains active and no concurrent optimizer call runs; coordinators must copy coordinates into job-owned memory before dispatching to workers.',
        '- **Mode transitions & zero-work no-ops**: `try_tell()` classifies tokens before mode-conflict checks so genuine late replies (`cancelled`, `already_completed`, `retired`) are safely ignored even after switching to sync `ask()` or internal `run()`; a leftover partial async TuRBO TR window is reset ONLY when another protocol actually produces a batch or executes/commits internal work (zero-work no-ops such as `run(Budget(0))`, `run_parallel(Budget(0))`, or `ask(k=0)` preserve it).',
        '- **Prior-kernel saturation recovery**: log-space recovery runs ONLY when all active candidates underflow to zero, reconstructs strictly the factors tracked in `cand_pen` (excluding busy points and earlier slots already Schur-conditioned in hybrid fallbacks), preserves exact log-order for strictly positive product underflows (`zero_factors == 0`), ranks strictly positive products above exact zero kernel factors (`1 - k^2 <= 0`), and uses a regularized `1e-300` floor plateau escape only when all remaining candidates have exact zero factors.',
        '- **Cooperative deadlines & anti-starvation**: timed `ask_async()` performs a final pre-publication deadline check with exact LHS retry/cursor rollback; async anti-starvation guarantees one fallback proposal attempt (not completion). Cooperative deadlines remain non-real-time under OS preemption.',
        '- **Pool vs external async & defaults**: the internal persistent `BatchWorkerPool` (`run_parallel`) and external asynchronous token protocol (`ask_async` / `try_tell`) are independent features; libga does not bundle a distributed scheduler. Defaults remain `BatchDiversityMode::prior_kernel` (`posterior_schur` opt-in) and `persistent_worker_pool = true` (opt-out available).',
        '',
    ]
    return '\n'.join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description='V8.0b qualification runner, verifier, and report generator')
    ap.add_argument('--run', action='store_true', help='Build pinned baseline & V8.0b binaries and run full campaign')
    ap.add_argument('--check', action='store_true', help='Verify benchmarks/v8_0b/results.json internal authenticity')
    ap.add_argument('--strict-qual', action='store_true', help='Also enforce V8.0b qualification pass gates (G05)')
    ap.add_argument('--check-md', action='store_true', help='Verify docs/REPORT-V8-0b.md is byte-identical to results.json')
    ap.add_argument('--verify-git-ref', action='store_true', help='Verify baseline_headers_digest directly against git commit')
    ap.add_argument('--write-md', action='store_true', help='Write docs/REPORT-V8-0b.md from results.json')
    ap.add_argument('--cxx', default=os.environ.get('CXX', 'c++'), help='C++17 compiler for --run')
    ap.add_argument('--repo', type=Path, default=REPO, help='Repository root path')
    ap.add_argument('--results', default=None, help='Path to results.json')
    ap.add_argument('--md', default=None, help='Path to REPORT-V8-0b.md')
    args = ap.parse_args()

    repo = args.repo.resolve()
    res_path = Path(args.results) if args.results else (repo / 'benchmarks/v8_0b/results.json')
    md_path = Path(args.md) if args.md else (repo / 'docs/REPORT-V8-0b.md')

    if args.run:
        data = run_campaign(args.cxx)
        verify_results(data, repo, verify_git_ref=True)
        gfail = evaluate_qualification_gates(data)
        require(len(gfail) == 0, 'V8.0b qualification gates failed:\n  - ' + '\n  - '.join(gfail))
        res_path.parent.mkdir(parents=True, exist_ok=True)
        res_path.write_text(json.dumps(data, separators=(',', ':')) + '\n', encoding='utf-8')
        md_text = render_markdown(data)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md_text, encoding='utf-8')
        print(f'Wrote {res_path} and {md_path} (authenticity + all qualification gates PASS).')
        return

    data = json.loads(res_path.read_text(encoding='utf-8'))
    if args.check:
        verify_results(data, repo, verify_git_ref=args.verify_git_ref)
    if args.strict_qual:
        gfail = evaluate_qualification_gates(data)
        require(len(gfail) == 0, 'V8.0b qualification gates failed:\n  - ' + '\n  - '.join(gfail))
    md_text = render_markdown(data)
    if args.write_md:
        md_path.write_text(md_text, encoding='utf-8')
    if args.check_md:
        require(md_path.exists() and md_path.read_text(encoding='utf-8') == md_text,
                f'{md_path} out of sync with {res_path}')
    if args.check or args.check_md or args.strict_qual:
        print(f'OK: {res_path.name} and {md_path.name} verified.')


if __name__ == '__main__':
    main()
