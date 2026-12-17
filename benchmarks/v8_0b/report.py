#!/usr/bin/env python3
"""V8.0b paired A/B qualification runner, pure-Python verifier, and English Markdown report generator.

Compares V8.0b (monotonic ProposalToken async Ask/Tell, exact Kriging-Believer Schur busy-point
hallucination, and persistent BatchWorkerPool) against pinned V8.0a baseline `4c87f960ab144474514b8cbcf6631ab2d254bc85`.
"""
import argparse
import hashlib
import heapq
import json
import math
import os
import platform
import shutil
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
    'schema_version': 'v8_0b_v1',
    'baseline_git_sha': '4c87f960ab144474514b8cbcf6631ab2d254bc85',
    'baseline_headers_digest': '25477d957b294ce087d071a8871b354e9c2846d81004147be41ad03285423308',
    'pool_cases': [
        # (bench, q, threads, slice_work, total_evals, delay_us)
        ('hartmann6', 4, 4, 4, 120, 0),
        ('hartmann6', 4, 4, 4, 120, 100),
        ('hartmann6', 8, 8, 8, 128, 0),
        ('hartmann6', 8, 8, 8, 128, 100),
        ('ackley10', 4, 4, 2, 96, 0),
    ],
    'pool_seeds': [8701, 8702, 8703, 8704, 8705],
    'bimodal_cases': [
        ('hartmann6', 4),
        ('hartmann6', 8),
        ('ackley10', 4),
        ('ackley10', 8),
    ],
    'bimodal_modes': ['sync_prior', 'sync_schur', 'async_prior', 'async_schur', 'async_none'],
    'bimodal_budget_ms': 120.0,
    'bimodal_fast_ms': 1.0,
    'bimodal_slow_ms': 20.0,
    'bimodal_seeds': list(range(8711, 8721)),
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
    'timed_busy_cases': [
        # (M, B, mode, budget_ms)
        (64, 4, 'posterior_schur', 0.1),
        (64, 16, 'posterior_schur', 0.1),
        (64, 128, 'posterior_schur', 0.35),
        (64, 128, 'posterior_schur', 0.5),
        (256, 16, 'posterior_schur', 0.1),
        (256, 16, 'posterior_schur', 1.0),
        (256, 64, 'posterior_schur', 1.0),
        (512, 16, 'posterior_schur', 1.0),
        (512, 16, 'prior_kernel', 1.0),
    ],
    'timed_busy_seeds': [8761, 8762, 8763],
    'late_reply_qs': [4, 8],
    'late_reply_total_evals': 60,
    'late_reply_target_cancels': 12,
    'late_reply_seeds': [8771, 8772, 8773, 8774, 8775],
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


def is_hex64(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 64 and all(c in '0123456789abcdef' for c in s)


def is_hex40(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 40 and all(c in '0123456789abcdef' for c in s)


def nonneg_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def finite_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# ============================================================================
# Pure-Python Independent Objective Evaluators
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


def replay_discrete_schedule(q: int, is_async: bool, total_evals: int, fast_ms: float, slow_ms: float) -> Tuple[float, float]:
    """Independently replays the exact deterministic 25%-slow bimodal latency schedule in pure Python."""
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


def wtl_min(a: List[float], b: List[float], eps: float = 1e-12) -> Tuple[int, int, int]:
    w = t = l = 0
    for x, y in zip(a, b):
        if x < y - eps:
            w += 1
        elif y < x - eps:
            l += 1
        else:
            t += 1
    return w, t, l


# ============================================================================
# Campaign Runner
# ============================================================================

def run_json(exe: Path, args: List[str]) -> Dict[str, Any]:
    out = subprocess.check_output([str(exe)] + args, text=True).strip()
    return json.loads(out)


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
        # Extract exact include/ tree from pinned baseline Git commit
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

        # 1. Persistent vs Ephemeral Pool Paired AB/BA
        print('Running Exp 1: Persistent vs Ephemeral BatchWorkerPool AB/BA...', flush=True)
        pool_ab: List[Dict[str, Any]] = []
        for bench, q, threads, slice_work, total_evals, delay_us in V8_0B_MANIFEST['pool_cases']:
            runs = []
            for idx, seed in enumerate(V8_0B_MANIFEST['pool_seeds']):
                order = ['base', 'ephem', 'pers'] if (idx % 2 == 0) else ['pers', 'ephem', 'base']
                rec: Dict[str, Any] = {'seed': seed, 'order': order}
                for tag in order:
                    if tag == 'base':
                        rec['base'] = run_json(base_bin, ['pool_slice', bench, str(q), str(threads), str(slice_work), str(total_evals), str(delay_us), str(seed), '0'])
                    elif tag == 'ephem':
                        rec['ephem'] = run_json(opt_bin, ['pool_slice', bench, str(q), str(threads), str(slice_work), str(total_evals), str(delay_us), str(seed), '0'])
                    else:
                        rec['pers'] = run_json(opt_bin, ['pool_slice', bench, str(q), str(threads), str(slice_work), str(total_evals), str(delay_us), str(seed), '1'])
                rec['bit_exact_pers_vs_base'] = (
                    bit_equal_float(rec['pers']['best_score'], rec['base']['best_score']) and
                    bit_equal_vec(rec['pers']['best_x'], rec['base']['best_x']) and
                    rec['pers']['surrogate_queries'] == rec['base']['surrogate_queries']
                )
                rec['bit_exact_ephem_vs_base'] = (
                    bit_equal_float(rec['ephem']['best_score'], rec['base']['best_score']) and
                    bit_equal_vec(rec['ephem']['best_x'], rec['base']['best_x']) and
                    rec['ephem']['surrogate_queries'] == rec['base']['surrogate_queries']
                )
                runs.append(rec)
            b_med = med([r['base']['search_ms'] for r in runs])
            e_med = med([r['ephem']['search_ms'] for r in runs])
            p_med = med([r['pers']['search_ms'] for r in runs])
            pool_ab.append({
                'bench': bench, 'q': q, 'threads': threads,
                'slice_work': slice_work, 'total_evals': total_evals, 'delay_us': delay_us,
                'runs': runs,
                'base_median_search_ms': b_med,
                'ephem_median_search_ms': e_med,
                'pers_median_search_ms': p_med,
                'speedup_vs_base': b_med / p_med,
                'speedup_vs_ephem': e_med / p_med,
                'max_post_warmup_allocs_pers': max(r['pers']['post_warmup_allocs'] for r in runs),
                'all_bit_exact': all(r['bit_exact_pers_vs_base'] and r['bit_exact_ephem_vs_base'] for r in runs),
            })

        # 2. Real Multi-Threaded Bimodal Wall-Clock Throughput, Utilization & Admissible Quality
        print('Running Exp 2: Bimodal Multi-Threaded Wall-Clock (1ms vs 20ms)...', flush=True)
        bimodal_ab: List[Dict[str, Any]] = []
        b_ms = V8_0B_MANIFEST['bimodal_budget_ms']
        f_ms = V8_0B_MANIFEST['bimodal_fast_ms']
        s_ms = V8_0B_MANIFEST['bimodal_slow_ms']
        for bench, q in V8_0B_MANIFEST['bimodal_cases']:
            modes_data: Dict[str, Any] = {}
            for mode in V8_0B_MANIFEST['bimodal_modes']:
                mruns = []
                for seed in V8_0B_MANIFEST['bimodal_seeds']:
                    mruns.append(run_json(opt_bin, [
                        'bimodal_wallclock', bench, str(q), mode,
                        str(b_ms), str(f_ms), str(s_ms), str(seed)
                    ]))
                adm_scores = [r['admissible_score'] for r in mruns if r['has_admissible']]
                modes_data[mode] = {
                    'runs': mruns,
                    'median_completed_before': med([r['completed_before_deadline'] for r in mruns]),
                    'median_utilization': med([r['worker_utilization'] for r in mruns]),
                    'admissible_count': len(adm_scores),
                    'median_admissible_score': med(adm_scores) if adm_scores else None,
                    'mean_min_busy_norm_dist': statistics.mean([r['mean_min_busy_norm_dist'] for r in mruns]),
                    'total_dispatched_after_deadline': sum(r['dispatched_after_deadline'] for r in mruns),
                    'total_started_after_deadline': sum(r['started_after_deadline'] for r in mruns),
                }
            sp_med = modes_data['sync_prior']['median_completed_before']
            ss_med = modes_data['sync_schur']['median_completed_before']
            bimodal_ab.append({
                'bench': bench, 'q': q,
                'budget_ms': b_ms, 'fast_ms': f_ms, 'slow_ms': s_ms,
                'modes': modes_data,
                'throughput_ratio_async_prior_vs_sync_prior': (
                    (modes_data['async_prior']['median_completed_before'] / sp_med) if sp_med > 0.0 else None
                ),
                'throughput_ratio_async_schur_vs_sync_schur': (
                    (modes_data['async_schur']['median_completed_before'] / ss_med) if ss_med > 0.0 else None
                ),
            })

        # 3. Deterministic Zero-Jitter Discrete-Event Bimodal Simulation (20 seeds)
        print('Running Exp 3: Deterministic Discrete-Event Bimodal Ablation (20 seeds)...', flush=True)
        discrete_ab: List[Dict[str, Any]] = []
        d_ev = V8_0B_MANIFEST['discrete_total_evals']
        df_ms = V8_0B_MANIFEST['discrete_fast_ms']
        ds_ms = V8_0B_MANIFEST['discrete_slow_ms']
        for bench, q in V8_0B_MANIFEST['discrete_cases']:
            modes_data = {}
            for mode in V8_0B_MANIFEST['discrete_modes']:
                mruns = []
                for seed in V8_0B_MANIFEST['discrete_seeds']:
                    mruns.append(run_json(opt_bin, [
                        'discrete_async', bench, str(q), mode,
                        str(d_ev), str(df_ms), str(ds_ms), str(seed)
                    ]))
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
                'makespan_speedup_async_prior_vs_sync_prior': (
                    modes_data['sync_prior']['median_makespan_ms'] / modes_data['async_prior']['median_makespan_ms']
                ),
                'makespan_speedup_async_schur_vs_sync_schur': (
                    modes_data['sync_schur']['median_makespan_ms'] / modes_data['async_schur']['median_makespan_ms']
                ),
                'wtl_async_schur_vs_async_prior': list(wtl_min(as_s, ap_s)),
                'wtl_async_schur_vs_async_none': list(wtl_min(as_s, an_s)),
                'wtl_async_prior_vs_async_none': list(wtl_min(ap_s, an_s)),
            })

        # 4a. Warm-Screening Timed Busy-Point Cancellation Reactivity
        print('Running Exp 4a: Warm-Screening Timed Busy-Point Cancellation...', flush=True)
        timed_busy: List[Dict[str, Any]] = []
        for M, B, mode, bud_ms in V8_0B_MANIFEST['timed_busy_cases']:
            truns = []
            for seed in V8_0B_MANIFEST['timed_busy_seeds']:
                truns.append(run_json(opt_bin, ['timed_busy_cancel', str(M), str(B), mode, str(bud_ms), str(seed)]))
            timed_busy.append({
                'M': M, 'B': B, 'mode': mode, 'budget_ms': bud_ms,
                'runs': truns,
                'median_overshoot_ms': med([r['overshoot_ms'] for r in truns]),
                'max_overshoot_ms': max(r['overshoot_ms'] for r in truns),
                'total_gp_fit_attempts': sum(r['delta_gp_fit_attempts'] for r in truns),
                'total_tiles_cancelled': sum(r['delta_tiles_cancelled'] for r in truns),
                'total_schur_cancellations': sum(r['delta_schur_cancellations'] for r in truns),
                'total_timed_allocs': sum(r['timed_allocs'] for r in truns),
            })

        # 4b. Multi-Threaded Cancellation & Late-Reply Isolation Stress
        print('Running Exp 4b: Multi-Threaded Cancellation & Late-Reply Stress...', flush=True)
        late_reply: List[Dict[str, Any]] = []
        for q in V8_0B_MANIFEST['late_reply_qs']:
            lruns = []
            for seed in V8_0B_MANIFEST['late_reply_seeds']:
                lruns.append(run_json(opt_bin, [
                    'late_reply_stress', str(q),
                    str(V8_0B_MANIFEST['late_reply_total_evals']),
                    str(V8_0B_MANIFEST['late_reply_target_cancels']),
                    str(seed),
                ]))
            late_reply.append({
                'q': q,
                'total_evals': V8_0B_MANIFEST['late_reply_total_evals'],
                'target_cancels': V8_0B_MANIFEST['late_reply_target_cancels'],
                'runs': lruns,
                'total_cancellations': sum(r['async_cancellations'] for r in lruns),
                'total_stale_injected': sum(r['stale_replies_injected'] for r in lruns),
                'total_strict_rejects': sum(r['strict_tell_rejects'] for r in lruns),
                'total_stale_ignored': sum(r['async_stale_ignored'] for r in lruns),
                'median_best_score': med([r['best_score'] for r in lruns]),
            })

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
        'discrete_async_ab': discrete_ab,
        'timed_busy_cancel': timed_busy,
        'late_reply_stress': late_reply,
    }


# ============================================================================
# Pure-Python Integrity Verifier (works identically under python3 and python3 -O)
# ============================================================================

def verify_results(data: Dict[str, Any], repo: Path, verify_git_ref: bool = False) -> None:
    require(isinstance(data, dict), 'results root must be a dict')
    require(data.get('schema_version') == V8_0B_MANIFEST['schema_version'], 'schema_version mismatch')

    prov = data.get('provenance')
    require(isinstance(prov, dict), 'missing provenance')
    require(is_hex40(prov.get('baseline_git_sha')), 'invalid baseline_git_sha')
    require(prov['baseline_git_sha'] == V8_0B_MANIFEST['baseline_git_sha'], 'baseline_git_sha mismatch')
    require(is_hex64(prov.get('baseline_headers_digest')), 'invalid baseline_headers_digest')
    require(prov['baseline_headers_digest'] == V8_0B_MANIFEST['baseline_headers_digest'], 'baseline_headers_digest mismatch')
    if verify_git_ref:
        live_base_digest = compute_git_headers_digest(repo, prov['baseline_git_sha'])
        require(live_base_digest == prov['baseline_headers_digest'], 'baseline git ref headers_digest mismatch')
    require(is_hex64(prov.get('opt_headers_digest')), 'invalid opt_headers_digest')
    live_opt_digest = compute_headers_digest(repo / 'include')
    require(prov['opt_headers_digest'] == live_opt_digest,
            f'opt_headers_digest stale ({prov["opt_headers_digest"]} != live {live_opt_digest})')
    require(is_hex64(prov.get('qual_cpp_sha256')), 'invalid qual_cpp_sha256')
    live_qual_sha = sha256_file(repo / 'benchmarks/v8_0b/qual.cpp')
    require(prov['qual_cpp_sha256'] == live_qual_sha, 'qual_cpp_sha256 stale')
    require(is_hex64(prov.get('baseline_binary_sha256')), 'invalid baseline_binary_sha256')
    require(is_hex64(prov.get('opt_binary_sha256')), 'invalid opt_binary_sha256')
    require(prov['baseline_binary_sha256'] != prov['opt_binary_sha256'], 'baseline and opt binary hashes must differ')
    require(isinstance(prov.get('compiler'), str) and len(prov['compiler']) > 0, 'missing compiler')
    require(isinstance(prov.get('platform'), str) and len(prov['platform']) > 0, 'missing platform')

    # 1. Verify pool_ab
    pool_ab = data.get('pool_ab')
    require(isinstance(pool_ab, list) and len(pool_ab) == len(V8_0B_MANIFEST['pool_cases']), 'pool_ab case count mismatch')
    for row, (bench, q, threads, slice_work, total_evals, delay_us) in zip(pool_ab, V8_0B_MANIFEST['pool_cases']):
        require(row.get('bench') == bench and row.get('q') == q and row.get('threads') == threads and
                row.get('slice_work') == slice_work and row.get('total_evals') == total_evals and
                row.get('delay_us') == delay_us, f'pool_ab cell identity mismatch on {bench}')
        runs = row.get('runs')
        require(isinstance(runs, list) and len(runs) == len(V8_0B_MANIFEST['pool_seeds']), 'pool_ab seed count mismatch')
        exp_slices = (total_evals + slice_work - 1) // slice_work
        for idx, (r, seed) in enumerate(zip(runs, V8_0B_MANIFEST['pool_seeds'])):
            require(r.get('seed') == seed, 'pool_ab seed mismatch')
            exp_order = ['base', 'ephem', 'pers'] if (idx % 2 == 0) else ['pers', 'ephem', 'base']
            require(r.get('order') == exp_order, 'pool_ab AB/BA order mismatch')
            for tag, exp_persist in [('base', 0), ('ephem', 0), ('pers', 1)]:
                sub = r.get(tag)
                require(isinstance(sub, dict), f'pool_ab missing {tag}')
                require(sub.get('cmd') == 'pool_slice' and sub.get('bench') == bench and
                        sub.get('q') == q and sub.get('threads') == threads and
                        sub.get('slice_work') == slice_work and sub.get('total_evals') == total_evals and
                        sub.get('delay_us') == delay_us and sub.get('seed') == seed and
                        sub.get('persist') == exp_persist and sub.get('slices') == exp_slices,
                        f'pool_ab:{bench}/{tag}/s{seed}: nested identity mismatch')
                require(sub.get('evaluations') == total_evals and sub.get('eval_attempts') == total_evals,
                        f'pool_ab:{bench}/{tag}/s{seed}: eval counter mismatch')
                require(nonneg_int(sub.get('surrogate_queries')),
                        f'pool_ab:{bench}/{tag}/s{seed}: invalid surrogate_queries')
                require(finite_num(sub.get('search_ms')) and float(sub['search_ms']) > 0.0,
                        f'pool_ab:{bench}/{tag}/s{seed}: invalid search_ms')
                require(nonneg_int(sub.get('post_warmup_allocs')), f'pool_ab:{bench}/{tag}/s{seed}: invalid allocs')
                check_witness(bench, sub.get('best_score'), sub.get('best_x'), f'pool_ab:{bench}/{tag}/s{seed}')
                if tag == 'pers':
                    require(sub.get('pool_spawns') == 1 and sub.get('pool_reuses') == exp_slices - 1,
                            f'pool_ab:{bench}/pers/s{seed}: persistent pool spawn/reuse violation')
                    require(sub.get('post_warmup_allocs') == 0,
                            f'pool_ab:{bench}/pers/s{seed}: non-zero post-warmup allocs in persistent pool')
                else:
                    require(sub.get('pool_spawns') == exp_slices and sub.get('pool_reuses') == 0,
                            f'pool_ab:{bench}/{tag}/s{seed}: ephemeral pool spawn/reuse violation')
            be_p = (bit_equal_float(r['pers']['best_score'], r['base']['best_score']) and
                    bit_equal_vec(r['pers']['best_x'], r['base']['best_x']) and
                    r['pers']['surrogate_queries'] == r['base']['surrogate_queries'])
            be_e = (bit_equal_float(r['ephem']['best_score'], r['base']['best_score']) and
                    bit_equal_vec(r['ephem']['best_x'], r['base']['best_x']) and
                    r['ephem']['surrogate_queries'] == r['base']['surrogate_queries'])
            require(r.get('bit_exact_pers_vs_base') is be_p and be_p, f'pool_ab:{bench}/s{seed}: pers bit-exact parity violated')
            require(r.get('bit_exact_ephem_vs_base') is be_e and be_e, f'pool_ab:{bench}/s{seed}: ephem bit-exact parity violated')
        b_med = med([float(r['base']['search_ms']) for r in runs])
        e_med = med([float(r['ephem']['search_ms']) for r in runs])
        p_med = med([float(r['pers']['search_ms']) for r in runs])
        require(close(float(row['base_median_search_ms']), b_med), 'pool_ab base_median_search_ms mismatch')
        require(close(float(row['ephem_median_search_ms']), e_med), 'pool_ab ephem_median_search_ms mismatch')
        require(close(float(row['pers_median_search_ms']), p_med), 'pool_ab pers_median_search_ms mismatch')
        require(close(float(row['speedup_vs_base']), b_med / p_med), 'pool_ab speedup_vs_base mismatch')
        require(close(float(row['speedup_vs_ephem']), e_med / p_med), 'pool_ab speedup_vs_ephem mismatch')
        require(row.get('max_post_warmup_allocs_pers') == 0 and row.get('all_bit_exact') is True, 'pool_ab aggregate flag mismatch')

    # 2. Verify bimodal_wallclock_ab
    bimodal_ab = data.get('bimodal_wallclock_ab')
    require(isinstance(bimodal_ab, list) and len(bimodal_ab) == len(V8_0B_MANIFEST['bimodal_cases']),
            'bimodal_wallclock_ab case count mismatch')
    for row, (bench, q) in zip(bimodal_ab, V8_0B_MANIFEST['bimodal_cases']):
        require(row.get('bench') == bench and row.get('q') == q and
                close(float(row.get('budget_ms', -1)), V8_0B_MANIFEST['bimodal_budget_ms']) and
                close(float(row.get('fast_ms', -1)), V8_0B_MANIFEST['bimodal_fast_ms']) and
                close(float(row.get('slow_ms', -1)), V8_0B_MANIFEST['bimodal_slow_ms']),
                f'bimodal_wallclock_ab cell identity mismatch on {bench} q={q}')
        modes = row.get('modes')
        require(isinstance(modes, dict) and set(modes.keys()) == set(V8_0B_MANIFEST['bimodal_modes']),
                'bimodal_wallclock_ab modes mismatch')
        for mode in V8_0B_MANIFEST['bimodal_modes']:
            md = modes[mode]
            mruns = md.get('runs')
            require(isinstance(mruns, list) and len(mruns) == len(V8_0B_MANIFEST['bimodal_seeds']),
                    f'bimodal:{bench}/q{q}/{mode}: seed count mismatch')
            adm_scores = []
            for r, seed in zip(mruns, V8_0B_MANIFEST['bimodal_seeds']):
                ctx = f'bimodal:{bench}/q{q}/{mode}/s{seed}'
                require(r.get('cmd') == 'bimodal_wallclock' and r.get('bench') == bench and
                        r.get('q') == q and r.get('mode') == mode and r.get('seed') == seed and
                        close(float(r.get('budget_ms', -1)), V8_0B_MANIFEST['bimodal_budget_ms']) and
                        close(float(r.get('fast_ms', -1)), V8_0B_MANIFEST['bimodal_fast_ms']) and
                        close(float(r.get('slow_ms', -1)), V8_0B_MANIFEST['bimodal_slow_ms']),
                        f'{ctx}: nested identity mismatch')
                for k_int in ('dispatched_after_deadline', 'started_before_deadline', 'started_after_deadline',
                              'completed_before_deadline', 'completed_after_deadline', 'total_completed',
                              'evaluations', 'async_busy_conditionings', 'busy_schur_updates_completed'):
                    require(nonneg_int(r.get(k_int)), f'{ctx}: invalid {k_int}')
                require(r['dispatched_after_deadline'] == 0, f'{ctx}: dispatched_after_deadline != 0')
                require(r['total_completed'] == r['completed_before_deadline'] + r['completed_after_deadline'],
                        f'{ctx}: completion sum mismatch')
                require(r['total_completed'] == r['started_before_deadline'] + r['started_after_deadline'],
                        f'{ctx}: worker start sum mismatch')
                require(r['completed_before_deadline'] <= r['started_before_deadline'],
                        f'{ctx}: completed_before_deadline exceeds started_before_deadline')
                require(r['total_completed'] == r['evaluations'],
                        f'{ctx}: total_completed != evaluations')
                require(r['completed_after_deadline'] <= q,
                        f'{ctx}: completed_after_deadline ({r["completed_after_deadline"]}) exceeds W=q ({q})')
                if mode.startswith('sync_') and r['completed_before_deadline'] == 0:
                    require(r['total_completed'] <= q,
                            f'{ctx}: sync barrier cannot dispatch >1 batch when first batch finishes entirely late')
                require(finite_num(r.get('wall_ms')) and float(r['wall_ms']) > 0.0, f'{ctx}: invalid wall_ms')
                require(finite_num(r.get('worker_busy_ms_sum')) and float(r['worker_busy_ms_sum']) > 0.0,
                        f'{ctx}: invalid worker_busy_ms_sum')
                exp_util = float(r['worker_busy_ms_sum']) / (float(q) * float(r['wall_ms']))
                require(finite_num(r.get('worker_utilization')) and close(float(r['worker_utilization']), exp_util, 1e-8),
                        f'{ctx}: worker_utilization mismatch')
                require(0.0 < float(r['worker_utilization']) <= 1.05, f'{ctx}: impossible worker_utilization')
                require(finite_num(r.get('mean_min_busy_norm_dist')) and float(r['mean_min_busy_norm_dist']) >= 0.0,
                        f'{ctx}: invalid mean_min_busy_norm_dist')
                if mode == 'async_schur':
                    require(r['busy_schur_updates_completed'] > 0 and r['async_busy_conditionings'] > 0,
                            f'{ctx}: async_schur missing busy Schur updates')
                else:
                    require(r['busy_schur_updates_completed'] == 0,
                            f'{ctx}: unexpected busy_schur_updates_completed in {mode}')
                if mode.startswith('sync_'):
                    require(r['async_busy_conditionings'] == 0, f'{ctx}: sync mode has async_busy_conditionings')
                check_witness(bench, r.get('final_score'), r.get('final_x'), f'{ctx}:final')
                has_adm = r.get('has_admissible')
                require(isinstance(has_adm, bool), f'{ctx}: invalid has_admissible')
                if has_adm:
                    require(r['completed_before_deadline'] > 0, f'{ctx}: has_admissible with 0 completed_before')
                    check_witness(bench, r.get('admissible_score'), r.get('admissible_x'), f'{ctx}:admissible')
                    require(float(r['final_score']) <= float(r['admissible_score']) + 1e-11,
                            f'{ctx}: post-return final_score worse than admissible_score')
                    adm_scores.append(float(r['admissible_score']))
                else:
                    require(r['completed_before_deadline'] == 0 and r.get('admissible_score') is None,
                            f'{ctx}: missing-admissible invariant violation')
            require(close(float(md['median_completed_before']), med([r['completed_before_deadline'] for r in mruns])),
                    f'bimodal:{bench}/q{q}/{mode}: median_completed_before mismatch')
            require(close(float(md['median_utilization']), med([float(r['worker_utilization']) for r in mruns])),
                    f'bimodal:{bench}/q{q}/{mode}: median_utilization mismatch')
            require(md.get('admissible_count') == len(adm_scores), f'bimodal:{bench}/q{q}/{mode}: admissible_count mismatch')
            if adm_scores:
                require(close(float(md['median_admissible_score']), med(adm_scores)),
                        f'bimodal:{bench}/q{q}/{mode}: median_admissible_score mismatch')
            else:
                require(md.get('median_admissible_score') is None, f'bimodal:{bench}/q{q}/{mode}: expected null median_admissible_score')
            require(close(float(md['mean_min_busy_norm_dist']), statistics.mean([float(r['mean_min_busy_norm_dist']) for r in mruns])),
                    f'bimodal:{bench}/q{q}/{mode}: mean_min_busy_norm_dist mismatch')
            require(md.get('total_dispatched_after_deadline') == sum(r['dispatched_after_deadline'] for r in mruns),
                    f'bimodal:{bench}/q{q}/{mode}: total_dispatched_after_deadline mismatch')
            require(md.get('total_started_after_deadline') == sum(r['started_after_deadline'] for r in mruns),
                    f'bimodal:{bench}/q{q}/{mode}: total_started_after_deadline mismatch')
        sp_m = float(modes['sync_prior']['median_completed_before'])
        ss_m = float(modes['sync_schur']['median_completed_before'])
        if sp_m > 0.0:
            exp_rp = float(modes['async_prior']['median_completed_before']) / sp_m
            require(finite_num(row.get('throughput_ratio_async_prior_vs_sync_prior')) and
                    close(float(row['throughput_ratio_async_prior_vs_sync_prior']), exp_rp),
                    'bimodal throughput ratio prior mismatch')
        else:
            require(row.get('throughput_ratio_async_prior_vs_sync_prior') is None,
                    'bimodal throughput ratio prior must be null when sync median is 0')
        if ss_m > 0.0:
            exp_rs = float(modes['async_schur']['median_completed_before']) / ss_m
            require(finite_num(row.get('throughput_ratio_async_schur_vs_sync_schur')) and
                    close(float(row['throughput_ratio_async_schur_vs_sync_schur']), exp_rs),
                    'bimodal throughput ratio schur mismatch')
        else:
            require(row.get('throughput_ratio_async_schur_vs_sync_schur') is None,
                    'bimodal throughput ratio schur must be null when sync median is 0')

    # 3. Verify discrete_async_ab
    discrete_ab = data.get('discrete_async_ab')
    require(isinstance(discrete_ab, list) and len(discrete_ab) == len(V8_0B_MANIFEST['discrete_cases']),
            'discrete_async_ab case count mismatch')
    d_ev = V8_0B_MANIFEST['discrete_total_evals']
    df_ms = V8_0B_MANIFEST['discrete_fast_ms']
    ds_ms = V8_0B_MANIFEST['discrete_slow_ms']
    exp_busy_sum = (d_ev // 4) * ds_ms + (d_ev - d_ev // 4) * df_ms  # 30*20 + 90*1 = 690.0
    for row, (bench, q) in zip(discrete_ab, V8_0B_MANIFEST['discrete_cases']):
        require(row.get('bench') == bench and row.get('q') == q and row.get('total_evals') == d_ev and
                close(float(row.get('fast_ms', -1)), df_ms) and close(float(row.get('slow_ms', -1)), ds_ms),
                f'discrete_async_ab cell identity mismatch on {bench} q={q}')
        modes = row.get('modes')
        require(isinstance(modes, dict) and set(modes.keys()) == set(V8_0B_MANIFEST['discrete_modes']),
                'discrete_async_ab modes mismatch')
        for mode in V8_0B_MANIFEST['discrete_modes']:
            md = modes[mode]
            mruns = md.get('runs')
            require(isinstance(mruns, list) and len(mruns) == len(V8_0B_MANIFEST['discrete_seeds']),
                    f'discrete:{bench}/q{q}/{mode}: seed count mismatch')
            exp_makespan, exp_replay_busy = replay_discrete_schedule(q, mode.startswith('async_'), d_ev, df_ms, ds_ms)
            require(close(exp_replay_busy, exp_busy_sum), 'internal discrete replay busy mismatch')
            for r, seed in zip(mruns, V8_0B_MANIFEST['discrete_seeds']):
                ctx = f'discrete:{bench}/q{q}/{mode}/s{seed}'
                require(r.get('cmd') == 'discrete_async' and r.get('bench') == bench and
                        r.get('q') == q and r.get('mode') == mode and r.get('seed') == seed and
                        r.get('total_evals') == d_ev and r.get('evaluations') == d_ev and
                        close(float(r.get('fast_ms', -1)), df_ms) and close(float(r.get('slow_ms', -1)), ds_ms),
                        f'{ctx}: nested identity/eval/delay mismatch')
                require(finite_num(r.get('sim_makespan_ms')) and close(float(r['sim_makespan_ms']), exp_makespan),
                        f'{ctx}: exact replayed makespan mismatch ({r.get("sim_makespan_ms")} != {exp_makespan})')
                require(finite_num(r.get('sim_worker_busy_ms_sum')) and close(float(r['sim_worker_busy_ms_sum']), exp_busy_sum),
                        f'{ctx}: exact busy sum mismatch ({r.get("sim_worker_busy_ms_sum")} != {exp_busy_sum})')
                exp_u = exp_busy_sum / (float(q) * exp_makespan)
                require(finite_num(r.get('sim_worker_utilization')) and close(float(r['sim_worker_utilization']), exp_u, 1e-8),
                        f'{ctx}: sim_worker_utilization mismatch')
                require(0.0 < float(r['sim_worker_utilization']) <= 1.0 + 1e-9,
                        f'{ctx}: impossible sim_worker_utilization > 1.0')
                require(nonneg_int(r.get('async_busy_conditionings')) and nonneg_int(r.get('busy_schur_updates_completed')),
                        f'{ctx}: invalid busy counters')
                if mode == 'async_schur':
                    require(r['busy_schur_updates_completed'] > 0 and r['async_busy_conditionings'] > 0,
                            f'{ctx}: async_schur missing busy Schur updates')
                else:
                    require(r['busy_schur_updates_completed'] == 0, f'{ctx}: unexpected busy_schur in {mode}')
                if mode.startswith('sync_'):
                    require(r['async_busy_conditionings'] == 0, f'{ctx}: sync mode has async_busy_conditionings')
                require(finite_num(r.get('mean_min_busy_norm_dist')) and float(r['mean_min_busy_norm_dist']) >= 0.0,
                        f'{ctx}: invalid mean_min_busy_norm_dist')
                check_witness(bench, r.get('best_score'), r.get('best_x'), ctx)
            require(close(float(md['median_best_score']), med([float(r['best_score']) for r in mruns])),
                    f'discrete:{bench}/q{q}/{mode}: median_best_score mismatch')
            require(close(float(md['median_makespan_ms']), med([float(r['sim_makespan_ms']) for r in mruns])),
                    f'discrete:{bench}/q{q}/{mode}: median_makespan_ms mismatch')
            require(close(float(md['median_utilization']), med([float(r['sim_worker_utilization']) for r in mruns])),
                    f'discrete:{bench}/q{q}/{mode}: median_utilization mismatch')
            require(close(float(md['mean_min_busy_norm_dist']), statistics.mean([float(r['mean_min_busy_norm_dist']) for r in mruns])),
                    f'discrete:{bench}/q{q}/{mode}: mean_min_busy_norm_dist mismatch')
        exp_sp = float(modes['sync_prior']['median_makespan_ms']) / float(modes['async_prior']['median_makespan_ms'])
        exp_ss = float(modes['sync_schur']['median_makespan_ms']) / float(modes['async_schur']['median_makespan_ms'])
        require(close(float(row['makespan_speedup_async_prior_vs_sync_prior']), exp_sp), 'discrete makespan speedup prior mismatch')
        require(close(float(row['makespan_speedup_async_schur_vs_sync_schur']), exp_ss), 'discrete makespan speedup schur mismatch')
        ap_s = [float(r['best_score']) for r in modes['async_prior']['runs']]
        as_s = [float(r['best_score']) for r in modes['async_schur']['runs']]
        an_s = [float(r['best_score']) for r in modes['async_none']['runs']]
        require(row.get('wtl_async_schur_vs_async_prior') == list(wtl_min(as_s, ap_s)), 'discrete WTL schur vs prior mismatch')
        require(row.get('wtl_async_schur_vs_async_none') == list(wtl_min(as_s, an_s)), 'discrete WTL schur vs none mismatch')
        require(row.get('wtl_async_prior_vs_async_none') == list(wtl_min(ap_s, an_s)), 'discrete WTL prior vs none mismatch')

    # 4a. Verify timed_busy_cancel
    timed_busy = data.get('timed_busy_cancel')
    require(isinstance(timed_busy, list) and len(timed_busy) == len(V8_0B_MANIFEST['timed_busy_cases']),
            'timed_busy_cancel case count mismatch')
    for row, (M, B, mode, bud_ms) in zip(timed_busy, V8_0B_MANIFEST['timed_busy_cases']):
        require(row.get('M') == M and row.get('B') == B and row.get('mode') == mode and
                close(float(row.get('budget_ms', -1)), bud_ms),
                f'timed_busy_cancel identity mismatch on M={M} B={B}')
        truns = row.get('runs')
        require(isinstance(truns, list) and len(truns) == len(V8_0B_MANIFEST['timed_busy_seeds']),
                'timed_busy_cancel seed count mismatch')
        for r, seed in zip(truns, V8_0B_MANIFEST['timed_busy_seeds']):
            ctx = f'timed_busy:M{M}/B{B}/{mode}/{bud_ms}ms/s{seed}'
            require(r.get('cmd') == 'timed_busy_cancel' and r.get('M') == M and r.get('B') == B and
                    r.get('mode') == mode and r.get('seed') == seed and close(float(r.get('budget_ms', -1)), bud_ms),
                    f'{ctx}: nested identity mismatch')
            require(r.get('fitted_size') == M, f'{ctx}: fitted_size mismatch')
            require(r.get('delta_gp_fit_attempts') == 0, f'{ctx}: warm-screening executed GP refit!')
            for k_int in ('delta_tiles_started', 'delta_tiles_completed', 'delta_tiles_cancelled',
                          'delta_schur_cancellations', 'delta_abandoned_steps', 'delta_issued', 'timed_allocs'):
                require(nonneg_int(r.get(k_int)), f'{ctx}: invalid {k_int}')
            require(r['delta_tiles_started'] == r['delta_tiles_completed'] + r['delta_tiles_cancelled'],
                    f'{ctx}: tile conservation violation')
            require(r['timed_allocs'] == 0, f'{ctx}: non-zero timed_allocs')
            prod = r.get('produced_token')
            require(isinstance(prod, bool), f'{ctx}: invalid produced_token')
            require(r['delta_issued'] == (1 if prod else 0), f'{ctx}: delta_issued vs produced_token mismatch')
            require(finite_num(r.get('elapsed_ms')) and float(r['elapsed_ms']) > 0.0, f'{ctx}: invalid elapsed_ms')
            exp_ov = max(0.0, float(r['elapsed_ms']) - bud_ms)
            require(finite_num(r.get('overshoot_ms')) and close(float(r['overshoot_ms']), exp_ov, 1e-8),
                    f'{ctx}: overshoot_ms mismatch')
            if prod:
                require(r['delta_abandoned_steps'] == 0 and r['delta_tiles_cancelled'] == 0 and r['delta_schur_cancellations'] == 0,
                        f'{ctx}: produced_token=true contradicts abandonment/cancellation counters')
            else:
                require(r['delta_abandoned_steps'] == 1, f'{ctx}: aborted ask_async without abandoned_steps == 1')
                require(r['delta_tiles_cancelled'] <= 1 and r['delta_schur_cancellations'] <= 1 and
                        (r['delta_tiles_cancelled'] + r['delta_schur_cancellations']) <= 1,
                        f'{ctx}: single ask_async cannot record >1 cancellation event')
        require(close(float(row['median_overshoot_ms']), med([float(r['overshoot_ms']) for r in truns])), 'timed_busy median_overshoot mismatch')
        require(close(float(row['max_overshoot_ms']), max(float(r['overshoot_ms']) for r in truns)), 'timed_busy max_overshoot mismatch')
        require(row.get('total_gp_fit_attempts') == 0 and row.get('total_timed_allocs') == 0, 'timed_busy refit/alloc aggregate violation')
        require(row.get('total_tiles_cancelled') == sum(r['delta_tiles_cancelled'] for r in truns), 'timed_busy tiles_cancelled mismatch')
        require(row.get('total_schur_cancellations') == sum(r['delta_schur_cancellations'] for r in truns), 'timed_busy schur_cancellations mismatch')

    # 4b. Verify late_reply_stress
    late_reply = data.get('late_reply_stress')
    require(isinstance(late_reply, list) and len(late_reply) == len(V8_0B_MANIFEST['late_reply_qs']),
            'late_reply_stress case count mismatch')
    for row, q in zip(late_reply, V8_0B_MANIFEST['late_reply_qs']):
        require(row.get('q') == q and row.get('total_evals') == V8_0B_MANIFEST['late_reply_total_evals'] and
                row.get('target_cancels') == V8_0B_MANIFEST['late_reply_target_cancels'],
                f'late_reply_stress cell identity mismatch on q={q}')
        lruns = row.get('runs')
        require(isinstance(lruns, list) and len(lruns) == len(V8_0B_MANIFEST['late_reply_seeds']),
                'late_reply_stress seed count mismatch')
        for r, seed in zip(lruns, V8_0B_MANIFEST['late_reply_seeds']):
            ctx = f'late_reply:q{q}/s{seed}'
            require(r.get('cmd') == 'late_reply_stress' and r.get('q') == q and r.get('seed') == seed and
                    r.get('total_evals') == V8_0B_MANIFEST['late_reply_total_evals'] and
                    r.get('target_cancels') == V8_0B_MANIFEST['late_reply_target_cancels'],
                    f'{ctx}: nested identity mismatch')
            for k_int in ('evaluations', 'async_proposals_issued', 'async_completions', 'async_cancellations',
                          'midrun_cancels', 'tail_cancels', 'stale_replies_injected', 'strict_tell_rejects',
                          'async_stale_ignored', 'async_in_flight_end'):
                require(nonneg_int(r.get(k_int)), f'{ctx}: invalid {k_int}')
            require(r['evaluations'] == V8_0B_MANIFEST['late_reply_total_evals'] and
                    r['async_completions'] == r['evaluations'] and r['async_in_flight_end'] == 0,
                    f'{ctx}: evaluation/completion conservation violation')
            require(r['async_proposals_issued'] == r['async_completions'] + r['async_cancellations'],
                    f'{ctx}: proposals != completions + cancellations')
            require(r['async_cancellations'] == r['midrun_cancels'] + r['tail_cancels'] and
                    r['midrun_cancels'] == V8_0B_MANIFEST['late_reply_target_cancels'],
                    f'{ctx}: cancellation target/breakdown violation')
            require(r['stale_replies_injected'] == r['async_cancellations'] and
                    r['strict_tell_rejects'] == r['stale_replies_injected'] and
                    r['async_stale_ignored'] == r['stale_replies_injected'],
                    f'{ctx}: late-reply isolation violation')
            check_witness('hartmann6', r.get('best_score'), r.get('best_x'), ctx)
        require(row.get('total_cancellations') == sum(r['async_cancellations'] for r in lruns), 'late_reply total_cancellations mismatch')
        require(row.get('total_stale_injected') == sum(r['stale_replies_injected'] for r in lruns), 'late_reply total_stale_injected mismatch')
        require(row.get('total_strict_rejects') == sum(r['strict_tell_rejects'] for r in lruns), 'late_reply total_strict_rejects mismatch')
        require(row.get('total_stale_ignored') == sum(r['async_stale_ignored'] for r in lruns), 'late_reply total_stale_ignored mismatch')
        require(close(float(row['median_best_score']), med([float(r['best_score']) for r in lruns])), 'late_reply median_best_score mismatch')


# ============================================================================
# Deterministic English Markdown Report Generator
# ============================================================================

def render_markdown(data: Dict[str, Any]) -> str:
    p = data['provenance']
    lines: List[str] = [
        '# Libga V8.0b Qualification Report — Asynchronous Token Ask/Tell, Busy-Point Hallucination & Persistent Worker Pool',
        '',
        '## 1. Provenance & Qualification Protocol',
        '',
        f"- **Baseline (pinned Git commit)**: `{p['baseline_git_sha']}` (V8.0a `main`, headers SHA-256 `{p['baseline_headers_digest'][:16]}...`)",
        f"- **Candidate (V8.0b)**: headers SHA-256 `{p['opt_headers_digest'][:16]}...`",
        f"- **Harness**: `benchmarks/v8_0b/qual.cpp` (SHA-256 `{p['qual_cpp_sha256'][:16]}...`)",
        f"- **Distinct Executables**: baseline `{p['baseline_binary_sha256'][:16]}...` vs V8.0b `{p['opt_binary_sha256'][:16]}...`",
        f"- **Toolchain / Platform**: `{p['compiler']}` on `{p['platform']}`",
        '- **Verification**: every reported witness coordinate vector (`best_x`, `admissible_x`, `final_x`) is independently recomputed in pure Python (`< 1e-10` relative tolerance); all counters, timing sums, and aggregates are verified by `benchmarks/v8_0b/report.py --verify-git-ref --check --check-md` under both `python3` and `python3 -O`.',
        '',
        '---',
        '',
        '## 2. Persistent vs Ephemeral `BatchWorkerPool` (Paired AB/BA, Sliced `run_parallel`)',
        '',
        'Measures wall-clock latency across sliced `run_parallel(Budget(slice_work), threads)` calls comparing the pinned V8.0a binary (`base`), V8.0b with `persistent_worker_pool = false` (`ephem`), and V8.0b with `persistent_worker_pool = true` (`pers`, default). Every single run is verified bit-for-bit identical in `best_score`, `best_x`, and `surrogate_queries` against V8.0a `4c87f96`.',
        '',
        '| Benchmark | `q` | Threads | Slice | Total Evals | Delay (µs) | V8.0a Base (ms) | V8.0b Ephem (ms) | V8.0b Pers (ms) | Speedup vs V8.0a | Speedup vs Ephem | Post-Warmup Allocs | Bit-Exact |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|',
    ]
    for r in data['pool_ab']:
        lines.append(
            f"| `{r['bench']}` | {r['q']} | {r['threads']} | {r['slice_work']} | {r['total_evals']} | {r['delay_us']} "
            f"| {r['base_median_search_ms']:.3f} | {r['ephem_median_search_ms']:.3f} | {r['pers_median_search_ms']:.3f} "
            f"| **{r['speedup_vs_base']:.2f}x** | {r['speedup_vs_ephem']:.2f}x | {r['max_post_warmup_allocs_pers']} | {'YES' if r['all_bit_exact'] else 'NO'} |"
        )

    lines += [
        '',
        '---',
        '',
        '## 3. Real Multi-Threaded Bimodal Latency (1 ms Fast / 20 ms Slow, 25% Slow, 120 ms Equal Wall-Clock, 10 Seeds)',
        '',
        'Compares synchronous barrier batching (`sync_prior`, `sync_schur`) against V8.0b asynchronous token Ask/Tell (`async_prior`, `async_schur`, and ablation `async_none`) on `W = q` real OS worker threads. All scores are strictly **deadline-admissible** (`finish_time <= deadline`; `dispatched_after_deadline == 0` across every run; actual worker start timestamps recorded separately in `results.json`).',
        '',
        '| Benchmark | `q` | Mode | Med Admissible Evals | Med Worker Util | Med Admissible Score | Mean Min Busy Dist | Late Worker Starts | Throughput vs Sync |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in data['bimodal_wallclock_ab']:
        for m in V8_0B_MANIFEST['bimodal_modes']:
            md = r['modes'][m]
            sc_s = f"{md['median_admissible_score']:.4f}" if md['median_admissible_score'] is not None else 'N/A'
            if m == 'async_prior':
                rv = r['throughput_ratio_async_prior_vs_sync_prior']
                ratio_s = f"**{rv:.2f}x**" if rv is not None else 'N/A'
            elif m == 'async_schur':
                rv = r['throughput_ratio_async_schur_vs_sync_schur']
                ratio_s = f"**{rv:.2f}x**" if rv is not None else 'N/A'
            else:
                ratio_s = '-'
            lines.append(
                f"| `{r['bench']}` | {r['q']} | `{m}` | {md['median_completed_before']:.1f} "
                f"| {100.0 * md['median_utilization']:.1f}% | {sc_s} | {md['mean_min_busy_norm_dist']:.4f} "
                f"| {md['total_started_after_deadline']} | {ratio_s} |"
            )

    lines += [
        '',
        '---',
        '',
        '## 4. Zero-Jitter Discrete-Event Bimodal Ablation (120 Fixed Evals, 1 ms / 20 ms, 20 Seeds)',
        '',
        'Isolates equal-evaluation solution quality, exact makespan reduction (`690.0 ms` exact total worker compute across all 120 evals), worker utilization, and busy-point diversity (`mean_min_busy_norm_dist`) without OS scheduling jitter.',
        '',
        '| Benchmark | `q` | Mode | Med Best Score | Med Makespan (ms) | Sim Util | Mean Min Busy Dist | Makespan Speedup |',
        '|---|---:|---|---:|---:|---:|---:|---:|',
    ]
    tot_sp = [0, 0, 0]
    tot_sn = [0, 0, 0]
    tot_pn = [0, 0, 0]
    for r in data['discrete_async_ab']:
        for i in range(3):
            tot_sp[i] += r['wtl_async_schur_vs_async_prior'][i]
            tot_sn[i] += r['wtl_async_schur_vs_async_none'][i]
            tot_pn[i] += r['wtl_async_prior_vs_async_none'][i]
        for m in V8_0B_MANIFEST['discrete_modes']:
            md = r['modes'][m]
            if m == 'async_prior':
                sp_s = f"**{r['makespan_speedup_async_prior_vs_sync_prior']:.2f}x**"
            elif m == 'async_schur':
                sp_s = f"**{r['makespan_speedup_async_schur_vs_sync_schur']:.2f}x**"
            else:
                sp_s = '-'
            lines.append(
                f"| `{r['bench']}` | {r['q']} | `{m}` | {md['median_best_score']:.4f} "
                f"| {md['median_makespan_ms']:.1f} | {100.0 * md['median_utilization']:.1f}% "
                f"| {md['mean_min_busy_norm_dist']:.4f} | {sp_s} |"
            )

    lines += [
        '',
        '### Paired 20-Seed Equal-Eval W/T/L Breakdown (Async Diversity Ablation)',
        '',
        '| Benchmark | `q` | `async_schur` vs `async_prior` | `async_schur` vs `async_none` | `async_prior` vs `async_none` |',
        '|---|---:|:---:|:---:|:---:|',
    ]
    for r in data['discrete_async_ab']:
        sp = r['wtl_async_schur_vs_async_prior']
        sn = r['wtl_async_schur_vs_async_none']
        pn = r['wtl_async_prior_vs_async_none']
        lines.append(f"| `{r['bench']}` | {r['q']} | {sp[0]}W/{sp[1]}T/{sp[2]}L | {sn[0]}W/{sn[1]}T/{sn[2]}L | {pn[0]}W/{pn[1]}T/{pn[2]}L |")
    lines.append(
        f"| **Pooled (120 paired runs)** | - | **{tot_sp[0]}W/{tot_sp[1]}T/{tot_sp[2]}L** "
        f"| **{tot_sn[0]}W/{tot_sn[1]}T/{tot_sn[2]}L** | **{tot_pn[0]}W/{tot_pn[1]}T/{tot_pn[2]}L** |"
    )

    lines += [
        '',
        '> Note: `BatchDiversityMode::prior_kernel` remains the default in `BatchBayesOptConfig`; `posterior_schur` is opt-in and provides exact Kriging-Believer Schur conditioning on both in-flight busy points and newly selected batch slots.',
        '',
        '---',
        '',
        '## 5. Warm-Screening Timed Busy-Point Cancellation Reactivity (Zero Refits, Zero Allocs)',
        '',
        '| `M` (GP Fitted) | `B` (Busy) | Mode | Budget (ms) | Refits | Tiles Cancelled | Schur Cancels | Med Overshoot (ms) | Max Overshoot (ms) | Timed Allocs |',
        '|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in data['timed_busy_cancel']:
        lines.append(
            f"| {r['M']} | {r['B']} | `{r['mode']}` | {r['budget_ms']:.2f} | {r['total_gp_fit_attempts']} "
            f"| {r['total_tiles_cancelled']} | {r['total_schur_cancellations']} "
            f"| {r['median_overshoot_ms']:.3f} | {r['max_overshoot_ms']:.3f} | {r['total_timed_allocs']} |"
        )

    lines += [
        '',
        '---',
        '',
        '## 6. Multi-Threaded Cancellation & Late-Reply Isolation Stress (5 Seeds × 60 Evals)',
        '',
        '| `q` | Target Cancels/Seed | Total Cancellations | Late Replies Injected | Strict `tell()` Rejects | `try_tell()` Ignored | Med Best Score (Hartmann6) |',
        '|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in data['late_reply_stress']:
        lines.append(
            f"| {r['q']} | {r['target_cancels']} | {r['total_cancellations']} | {r['total_stale_injected']} "
            f"| {r['total_strict_rejects']} | {r['total_stale_ignored']} | {r['median_best_score']:.4f} |"
        )

    lines += [
        '',
        '---',
        '',
        '## 7. Scope & Documented Contracts',
        '',
        '- **Async coordination threading**: `BatchBayesOpt` itself remains single-threaded on the coordinator side; worker threads execute `evaluate(x)` concurrently and hand `(ProposalToken, score)` back to the coordinator.',
        '- **Bounded FIFO retirement ring**: active tokens are checked in O(1) and remain `AsyncTokenState::active` indefinitely; retired tokens are tracked in a 1,024-entry FIFO circular ring indexed by retirement sequence (so completing a long-running slow token never evicts recent retirements), giving exact `completed`/`cancelled` classification and forgery detection across all active and 1,024 most-recently retired tokens. Older evicted tokens still undergo structural monotonicity checks (`batch_id <= generation`, `(generation - 1) / max_in_flight < batch_id`, `generation - batch_id <= next_gen - next_batch_id`) before classifying as `AsyncTokenState::retired` (rejected by `tell()`, ignored by `try_tell()`).',
        '- **Cooperative deadline contract**: timed `ask_async()` and `run_parallel()` remain cooperative (non-real-time under OS preemption).',
        '',
    ]
    return '\n'.join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description='V8.0b qualification runner, verifier, and report generator')
    ap.add_argument('--run', action='store_true', help='Build pinned baseline & V8.0b binaries and run full campaign')
    ap.add_argument('--check', action='store_true', help='Verify benchmarks/v8_0b/results.json integrity')
    ap.add_argument('--check-md', action='store_true', help='Verify docs/REPORT-V8-0b.md is byte-identical to results.json')
    ap.add_argument('--verify-git-ref', action='store_true', help='Verify baseline_headers_digest directly against git commit')
    ap.add_argument('--write-md', action='store_true', help='Write docs/REPORT-V8-0b.md from results.json')
    ap.add_argument('--cxx', default=os.environ.get('CXX', 'c++'), help='C++17 compiler for --run')
    ap.add_argument('--repo', type=Path, default=REPO, help='Repository root path')
    ap.add_argument('--results', default=None, help='Path to results.json (defaults to <repo>/benchmarks/v8_0b/results.json)')
    ap.add_argument('--md', default=None, help='Path to REPORT-V8-0b.md (defaults to <repo>/docs/REPORT-V8-0b.md)')
    args = ap.parse_args()

    repo = args.repo.resolve()
    res_path = Path(args.results) if args.results else (repo / 'benchmarks/v8_0b/results.json')
    md_path = Path(args.md) if args.md else (repo / 'docs/REPORT-V8-0b.md')

    if args.run:
        data = run_campaign(args.cxx)
        verify_results(data, repo, verify_git_ref=True)
        res_path.parent.mkdir(parents=True, exist_ok=True)
        res_path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
        md_text = render_markdown(data)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md_text, encoding='utf-8')
        print(f'Wrote {res_path} and {md_path} (verified OK).')
        return

    data = json.loads(res_path.read_text(encoding='utf-8'))
    if args.check:
        verify_results(data, repo, verify_git_ref=args.verify_git_ref)
    md_text = render_markdown(data)
    if args.write_md:
        md_path.write_text(md_text, encoding='utf-8')
    if args.check_md:
        require(md_path.exists() and md_path.read_text(encoding='utf-8') == md_text,
                f'{md_path} out of sync with {res_path}')
    if args.check or args.check_md:
        print(f'OK: {res_path.name} and {md_path.name} verified.')


if __name__ == '__main__':
    main()
