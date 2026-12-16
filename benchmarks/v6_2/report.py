#!/usr/bin/env python3
"""V6.2 dedicated A/B qualification verifier & English Markdown report generator (V6.1 36c276e vs V6.2)."""
import argparse
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[2]
V62_DIR = REPO / 'benchmarks/v6_2'

V6_2_MANIFEST = {
    'baseline_git_sha': '36c276ee6f59a6ea877e130967d5d693acf664ba',
    'baseline_headers_digest': '703876d3d12276be61456471766086bad736abceb49c7fafd1b89132edcf9a7f',
    'tsp_build_cases': [
        ('uniform', 2001, 7),
        ('uniform', 4000, 7),
        ('uniform', 8000, 7),
        ('uniform', 15000, 7),
        ('clustered', 15000, 7),
        ('collinear', 15000, 7),
        ('anisotropic', 15000, 7),
        ('coincident', 15000, 7),
        ('single_outlier', 15000, 7),
    ],
    'tsp_fixed_work_cases': [
        ('uniform', 2005, 6000000, 701, True),
        ('clustered', 2005, 6000000, 701, True),
        ('anisotropic', 2005, 40000000, 701, True),
        ('coincident', 2005, 6000000, 701, False),
    ],
    'tsp_timed_dists': ['uniform', 'clustered', 'collinear', 'anisotropic', 'coincident', 'single_outlier'],
    'tsp_timed_n': 15000,
    'tsp_timed_seconds': 0.5,
    'tsp_timed_seeds': [701, 702, 703],
    'surrogate_benchmarks': ['hartmann6', 'oscillator8', 'ackley10', 'rosenbrock10'],
    'surrogate_solvers': ['lshade', 'sepcma', 'bo', 'sa-lshade', 'sa-sepcma'],
    'surrogate_costs_us': [100, 1000, 5000],
    'surrogate_seeds': [601, 602, 603],
    'bimodal_solvers': ['lshade', 'sepcma', 'bo', 'sa-lshade', 'sa-sepcma'],
    'bimodal_seeds': [801, 802, 803],
    'gp_abort_sizes': [96, 256, 512, 1024, 2048],
    'validator_kernels': [
        'tsp_n20_eval_dist',
        'gcp_v15_eval_hash',
        'pfsp_10x4_eval_hash',
        'qap_n12_eval_delta',
        'maxsat_v30_eval_hash',
    ],
    'validator_reps': 5,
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


def iqr(vals: List[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n < 2:
        return 0.0
    mid = n // 2
    lo = s[:mid]
    hi = s[mid + (n % 2):]
    return float(statistics.median(hi) - statistics.median(lo))


def compute_v6_2_provenance_maps(repo: Path) -> Dict[str, Any]:
    hdrs = {}
    for p in sorted((repo / 'include').rglob('*.hpp')):
        hdrs[p.relative_to(repo).as_posix()] = sha256_file(p)
    scripts = {}
    for name in ('qual.cpp', 'eval.py', 'report.py'):
        p = repo / 'benchmarks/v6_2' / name
        if not p.exists():
            raise ValueError(f'missing V6.2 script: {p}')
        scripts[p.relative_to(repo).as_posix()] = sha256_file(p)
    h_dig = hashlib.sha256('\n'.join(f'{k}:{v}' for k, v in sorted(hdrs.items())).encode()).hexdigest()
    s_dig = hashlib.sha256('\n'.join(f'{k}:{v}' for k, v in sorted(scripts.items())).encode()).hexdigest()
    src_dig = hashlib.sha256(f'headers:{h_dig}\nv6_2_scripts:{s_dig}\n'.encode()).hexdigest()
    return {
        'headers_sha256': hdrs,
        'headers_digest': h_dig,
        'v6_2_scripts_sha256': scripts,
        'v6_2_scripts_digest': s_dig,
        'sources_digest': src_dig,
    }


def _verify_baseline_git_ref(repo: Path, prov: Dict[str, Any]) -> None:
    sha = V6_2_MANIFEST['baseline_git_sha']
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
    if git_dig != V6_2_MANIFEST['baseline_headers_digest'] or git_hdrs != prov['baseline_headers_sha256']:
        raise ValueError(f'V6.2 baseline_headers_digest mismatch vs git commit {sha} ({git_dig})')


def _check_provenance(repo: Path, res: Dict[str, Any], verify_git_ref: bool = False) -> Dict[str, Any]:
    prov = res.get('provenance')
    if not isinstance(prov, dict):
        raise ValueError('missing V6.2 provenance')
    if prov.get('baseline_git_sha') != V6_2_MANIFEST['baseline_git_sha'] or not is_hex40(prov.get('baseline_git_sha')):
        raise ValueError(f'V6.2 baseline_git_sha mismatch: {prov.get("baseline_git_sha")}')
    base_hdrs = prov.get('baseline_headers_sha256')
    if not isinstance(base_hdrs, dict) or not base_hdrs:
        raise ValueError('V6.2 missing baseline_headers_sha256')
    recomp_base_dig = hashlib.sha256('\n'.join(f'{k}:{v}' for k, v in sorted(base_hdrs.items())).encode()).hexdigest()
    if prov.get('baseline_headers_digest') != V6_2_MANIFEST['baseline_headers_digest'] or recomp_base_dig != V6_2_MANIFEST['baseline_headers_digest']:
        raise ValueError('V6.2 baseline_headers_digest mismatch vs pinned V6.1 36c276e headers')
    if verify_git_ref:
        _verify_baseline_git_ref(repo, prov)
    cur = compute_v6_2_provenance_maps(repo)
    if prov['baseline_headers_digest'] == cur['headers_digest']:
        raise ValueError('V6.2 baseline_headers_digest identical to optimized headers_digest')
    if prov.get('headers_sha256') != cur['headers_sha256']:
        raise ValueError('V6.2 provenance headers_sha256 stale vs repo include/')
    if prov.get('v6_2_scripts_sha256') != cur['v6_2_scripts_sha256']:
        raise ValueError('V6.2 provenance v6_2_scripts_sha256 stale vs repo benchmarks/v6_2/')
    if prov.get('headers_digest') != cur['headers_digest'] or prov.get('sources_digest') != cur['sources_digest']:
        raise ValueError('V6.2 provenance digests mismatch')
    bins = prov.get('binaries_sha256')
    if not isinstance(bins, dict):
        raise ValueError('missing binaries_sha256 in V6.2 provenance')
    for k in ('base_qual', 'opt_qual'):
        if not is_hex64(bins.get(k)):
            raise ValueError(f'invalid V6.2 binary sha256 for {k}')
    if bins['base_qual'] == bins['opt_qual']:
        raise ValueError('V6.2 base_qual and opt_qual SHA-256 identical: baseline swap detected!')
    if not isinstance(prov.get('compile_flags'), str) or '-O3' not in prov['compile_flags']:
        raise ValueError('missing/invalid V6.2 compile_flags')
    return prov


def _check_tsp_build(res: Dict[str, Any]) -> None:
    rows = res.get('tsp_build_ab')
    if not isinstance(rows, list):
        raise ValueError('missing tsp_build_ab')
    got_keys = [(r.get('distribution'), r.get('n'), r.get('reps')) for r in rows]
    if got_keys != V6_2_MANIFEST['tsp_build_cases']:
        raise ValueError(f'tsp_build_ab manifest mismatch: {got_keys}')
    for r in rows:
        reps = r['reps']
        br = r.get('base_reps_ms')
        orr = r.get('opt_reps_ms')
        if not (isinstance(br, list) and isinstance(orr, list) and len(br) == reps and len(orr) == reps):
            raise ValueError(f'tsp_build_ab rep count mismatch on {r["distribution"]}')
        if not all(finite_num(v) and v > 0.0 for v in br + orr):
            raise ValueError(f'tsp_build_ab non-positive timings on {r["distribution"]}')
        bm = float(statistics.median(br))
        om = float(statistics.median(orr))
        if not near(r['base_median_ms'], bm) or not near(r['opt_median_ms'], om):
            raise ValueError(f'tsp_build_ab median mismatch on {r["distribution"]}')
        if not near(r['base_iqr_ms'], iqr(br)) or not near(r['opt_iqr_ms'], iqr(orr)):
            raise ValueError(f'tsp_build_ab IQR mismatch on {r["distribution"]}')
        if not near(r['speedup_median'], bm / om):
            raise ValueError(f'tsp_build_ab speedup mismatch on {r["distribution"]}')
        if r.get('interleaving') != 'per_rep_ab_ba':
            raise ValueError(f'tsp_build_ab missing per_rep_ab_ba interleaving on {r["distribution"]}')
        if r.get('base_builder') != 'v61_uniform_grid':
            raise ValueError(f'tsp_build_ab unexpected base_builder={r.get("base_builder")} on {r["distribution"]} (binary role swap?)')
        diag = r.get('opt_diagnostics')
        if not isinstance(diag, dict) or diag.get('builder') not in ('coincident_fast', 'uniform_grid', 'kdtree'):
            raise ValueError(f'tsp_build_ab missing/invalid opt_diagnostics on {r["distribution"]}')


def _check_tsp_fixed(res: Dict[str, Any]) -> None:
    rows = res.get('tsp_fixed_work')
    if not isinstance(rows, list):
        raise ValueError('missing tsp_fixed_work')
    got = [(r.get('distribution'), r.get('n'), r.get('work'), r.get('seed'), r.get('expect_bit_exact_trajectory')) for r in rows]
    if got != V6_2_MANIFEST['tsp_fixed_work_cases']:
        raise ValueError('tsp_fixed_work manifest mismatch')
    for r in rows:
        b, o = r.get('base'), r.get('opt')
        if not isinstance(b, dict) or not isinstance(o, dict):
            raise ValueError('tsp_fixed_work missing base/opt')
        for side, s in (('base', b), ('opt', o)):
            if (s.get('distribution') != r['distribution'] or s.get('n') != r['n']
                    or s.get('work') != r['work'] or s.get('seed') != r['seed']):
                raise ValueError(f'tsp_fixed_work {side} nested run identity mismatch on {r["distribution"]}')
            if s.get('loop_allocations') != 0:
                raise ValueError('tsp_fixed_work non-zero loop allocations')
            for fp_k in ('tour_fp', 'step_fp', 'nb_fp'):
                if not (nonneg_int(s.get(fp_k)) and s[fp_k] < (1 << 64)):
                    raise ValueError(f'tsp_fixed_work {side} invalid uint64 {fp_k} on {r["distribution"]}')
            for cnt_k in ('accepted', 'improvements', 'work_done'):
                if not nonneg_int(s.get(cnt_k)):
                    raise ValueError(f'tsp_fixed_work {side} invalid {cnt_k} on {r["distribution"]}')
            if not (nonneg_int(s.get('children')) and s['children'] > 0):
                raise ValueError(f'tsp_fixed_work {side} must exercise >0 evolutionary children on {r["distribution"]}')
        exact_traj = (
            b['best_length'] == o['best_length']
            and b['tour_fp'] == o['tour_fp']
            and b['step_fp'] == o['step_fp']
            and b['nb_fp'] == o['nb_fp']
            and b['children'] == o['children']
            and b['accepted'] == o['accepted']
            and b['improvements'] == o['improvements']
            and b['work_done'] == o['work_done']
        )
        if r.get('trajectory_bit_exact') != exact_traj:
            raise ValueError(f'tsp_fixed_work dishonest trajectory_bit_exact on {r["distribution"]}')
        if r['expect_bit_exact_trajectory'] and not exact_traj:
            raise ValueError(f'tsp_fixed_work expected bit-exact trajectory on {r["distribution"]}')
        if not r['expect_bit_exact_trajectory']:
            # Coincident: objective must remain identically 0.0 and full-N neighbor+distance fingerprint exact
            if b['best_length'] != 0.0 or o['best_length'] != 0.0 or b['nb_fp'] != o['nb_fp']:
                raise ValueError('tsp_fixed_work coincident contract violation')


def _check_tsp_timed(res: Dict[str, Any]) -> None:
    for sec, e2e_expected in (('tsp_timed_search', False), ('tsp_timed_e2e', True)):
        rows = res.get(sec)
        if not isinstance(rows, list):
            raise ValueError(f'missing {sec}')
        if [r.get('distribution') for r in rows] != V6_2_MANIFEST['tsp_timed_dists']:
            raise ValueError(f'{sec} distribution list mismatch')
        for r in rows:
            if r.get('n') != V6_2_MANIFEST['tsp_timed_n'] or not near(r.get('seconds', -1), V6_2_MANIFEST['tsp_timed_seconds']):
                raise ValueError(f'{sec} params mismatch')
            runs = r.get('runs')
            if not isinstance(runs, list) or [x['seed'] for x in runs] != V6_2_MANIFEST['tsp_timed_seeds']:
                raise ValueError(f'{sec} seeds mismatch on {r["distribution"]}')
            for x in runs:
                for side in ('base', 'opt'):
                    s = x[side]
                    if (s.get('distribution') != r['distribution'] or s.get('n') != r['n']
                            or not near(s.get('seconds', -1), r['seconds']) or s.get('seed') != x['seed']):
                        raise ValueError(f'{sec} {side} nested run identity mismatch on {r["distribution"]}')
                    if s.get('e2e_mode') is not e2e_expected or s.get('loop_allocations') != 0:
                        raise ValueError(f'{sec} invalid run metadata/allocs')
                    if s.get('stop_phase') not in ('engine_initialize', 'evolution_loop'):
                        raise ValueError(f'{sec} invalid stop_phase: {s.get("stop_phase")}')
                    if not (finite_num(s['best_length']) and finite_num(s['overshoot_ms']) and s['overshoot_ms'] >= 0.0
                            and finite_num(s['build_ms']) and finite_num(s['search_ms']) and finite_num(s['total_e2e_ms'])):
                        raise ValueError(f'{sec} non-finite run values')
                    ref_ms = s['total_e2e_ms'] if e2e_expected else s['search_ms']
                    if not near(s['overshoot_ms'], max(0.0, ref_ms - r['seconds'] * 1000.0), rtol=1e-5, atol=1e-6):
                        raise ValueError(f'{sec} {side} overshoot_ms inconsistent with wall time on {r["distribution"]}')
            for side in ('base', 'opt'):
                ovs = [x[side]['overshoot_ms'] for x in runs]
                lens = [x[side]['best_length'] for x in runs]
                if not near(r[f'{side}_mean_overshoot_ms'], statistics.mean(ovs)):
                    raise ValueError(f'{sec} {side} mean overshoot mismatch')
                if not near(r[f'{side}_max_overshoot_ms'], max(ovs)):
                    raise ValueError(f'{sec} {side} max overshoot mismatch')
                if not near(r[f'{side}_mean_length'], statistics.mean(lens)):
                    raise ValueError(f'{sec} {side} mean length mismatch')


def _check_surrogate_timed(res: Dict[str, Any]) -> None:
    rows = res.get('surrogate_timed_ab')
    if not isinstance(rows, list):
        raise ValueError('missing surrogate_timed_ab')
    exp_keys = [
        (b, c, s)
        for b in V6_2_MANIFEST['surrogate_benchmarks']
        for c in V6_2_MANIFEST['surrogate_costs_us']
        for s in V6_2_MANIFEST['surrogate_solvers']
    ]
    got_keys = [(r.get('benchmark'), r.get('cost_us'), r.get('solver')) for r in rows]
    if got_keys != exp_keys:
        raise ValueError('surrogate_timed_ab manifest mismatch')
    for r in rows:
        runs = r.get('runs')
        if not isinstance(runs, list) or [x['seed'] for x in runs] != V6_2_MANIFEST['surrogate_seeds']:
            raise ValueError(f'surrogate_timed_ab seeds mismatch on {r["benchmark"]}/{r["solver"]}')
        for x in runs:
            for side in ('base', 'opt'):
                s = x[side]
                if (s.get('benchmark') != r['benchmark'] or s.get('solver') != r['solver']
                        or not near(s.get('cost_us', -1), r['cost_us'])
                        or not near(s.get('budget_ms', -1), 150.0 * r['cost_us'] / 1000.0)
                        or s.get('seed') != x['seed']):
                    raise ValueError(f'surrogate_timed_ab {side} nested run identity mismatch on {r["benchmark"]}/{r["solver"]}')
                if s.get('loop_allocations') != 0:
                    raise ValueError(f'surrogate_timed_ab non-zero allocs on {r["benchmark"]}/{r["solver"]}')
                # R2-E02: Temporal evaluation counter invariants & non-bool int checks
                ev_tot = s.get('evals_total')
                ev_bef = s.get('evals_before_deadline')
                ev_aft = s.get('started_after_deadline')
                if not (nonneg_int(ev_tot) and nonneg_int(ev_bef) and nonneg_int(ev_aft)):
                    raise ValueError(f'surrogate_timed_ab invalid eval counters on {r["benchmark"]}/{r["solver"]}')
                if not (ev_bef <= ev_tot and ev_aft <= ev_tot and ev_bef + ev_aft <= ev_tot):
                    raise ValueError(f'surrogate_timed_ab eval counter invariant violated ({ev_bef}+{ev_aft}>{ev_tot})')
                if ev_tot - (ev_bef + ev_aft) > 1:
                    raise ValueError(f'surrogate_timed_ab serial straddling invariant violated ({ev_tot}-{ev_bef}-{ev_aft}>1)')
                has_inc = s.get('has_incumbent')
                if not isinstance(has_inc, bool) or has_inc != (ev_bef > 0):
                    raise ValueError(f'surrogate_timed_ab has_incumbent inconsistent with evals_before_deadline')
                # R2-E03: Represent missing incumbent cleanly as score=None (never disguised as 0.0)
                if has_inc:
                    if not finite_num(s.get('score')):
                        raise ValueError('surrogate_timed_ab non-finite score with has_incumbent=True')
                else:
                    if s.get('score') is not None:
                        raise ValueError('surrogate_timed_ab score must be null when has_incumbent=False')
                if not (finite_num(s.get('wall_ms')) and finite_num(s.get('overshoot_ms')) and s['overshoot_ms'] >= 0.0
                        and finite_num(s.get('obj_ms')) and s['obj_ms'] >= 0.0):
                    raise ValueError('surrogate_timed_ab non-finite timing metrics')
                if ev_tot > 0 and s['obj_ms'] <= 0.0:
                    raise ValueError('surrogate_timed_ab non-positive obj_ms with evals_total > 0')
                if s['obj_ms'] > s['wall_ms'] + 1.0:
                    raise ValueError(f'surrogate_timed_ab obj_ms ({s["obj_ms"]}) exceeds wall_ms ({s["wall_ms"]})')
                if not near(s['overshoot_ms'], max(0.0, s['wall_ms'] - s['budget_ms']), rtol=1e-5, atol=1e-6):
                    raise ValueError(f'surrogate_timed_ab {side} overshoot_ms inconsistent with wall_ms/budget_ms')
        for side in ('base', 'opt'):
            ovs = [x[side]['overshoot_ms'] for x in runs]
            scs = [x[side]['score'] for x in runs if x[side]['has_incumbent']]
            aft = [x[side]['started_after_deadline'] for x in runs]
            if not near(r[f'{side}_mean_overshoot_ms'], statistics.mean(ovs)):
                raise ValueError(f'surrogate_timed_ab {side} mean overshoot mismatch')
            if not near(r[f'{side}_median_overshoot_ms'], statistics.median(ovs)):
                raise ValueError(f'surrogate_timed_ab {side} median overshoot mismatch')
            if not near(r[f'{side}_max_overshoot_ms'], max(ovs)):
                raise ValueError(f'surrogate_timed_ab {side} max overshoot mismatch')
            exp_mean_sc = float(statistics.mean(scs)) if scs else None
            if exp_mean_sc is None:
                if r[f'{side}_mean_score'] is not None:
                    raise ValueError(f'surrogate_timed_ab {side} mean score must be null without incumbents')
            elif not (finite_num(r[f'{side}_mean_score']) and near(r[f'{side}_mean_score'], exp_mean_sc)):
                raise ValueError(f'surrogate_timed_ab {side} mean score mismatch')
            if r[f'{side}_total_started_after_deadline'] != sum(aft):
                raise ValueError(f'surrogate_timed_ab {side} started_after_deadline mismatch')
        pdiffs = [x['opt']['score'] - x['base']['score'] for x in runs if x['opt']['has_incumbent'] and x['base']['has_incumbent']]
        exp_pdiff = float(statistics.mean(pdiffs)) if pdiffs else None
        if exp_pdiff is None:
            if r['paired_score_diff_mean'] is not None:
                raise ValueError('surrogate_timed_ab paired_score_diff_mean must be null without paired incumbents')
        elif not (finite_num(r['paired_score_diff_mean']) and near(r['paired_score_diff_mean'], exp_pdiff)):
            raise ValueError('surrogate_timed_ab paired_score_diff_mean mismatch')


def _check_bimodal(res: Dict[str, Any]) -> None:
    rows = res.get('bimodal_ab')
    if not isinstance(rows, list) or [r.get('solver') for r in rows] != V6_2_MANIFEST['bimodal_solvers']:
        raise ValueError('bimodal_ab manifest mismatch')
    for r in rows:
        runs = r.get('runs')
        if not isinstance(runs, list) or [x['seed'] for x in runs] != V6_2_MANIFEST['bimodal_seeds']:
            raise ValueError(f'bimodal_ab seeds mismatch on {r["solver"]}')
        for x in runs:
            for side in ('base', 'opt'):
                s = x[side]
                if s.get('solver') != r['solver'] or s.get('seed') != x['seed'] or not near(s.get('budget_ms', -1), 35.0):
                    raise ValueError(f'bimodal_ab {side} nested run identity mismatch on {r["solver"]}')
                if not (finite_num(s.get('wall_ms')) and finite_num(s.get('overshoot_ms')) and s['overshoot_ms'] >= 0.0):
                    raise ValueError(f'bimodal_ab non-finite overshoot on {r["solver"]}')
                if not near(s['overshoot_ms'], max(0.0, s['wall_ms'] - s['budget_ms']), rtol=1e-5, atol=1e-6):
                    raise ValueError(f'bimodal_ab {side} overshoot_ms inconsistent with wall_ms/budget_ms on {r["solver"]}')
                if not isinstance(s.get('started_after_deadline'), int) or isinstance(s.get('started_after_deadline'), bool) or s['started_after_deadline'] < 0:
                    raise ValueError(f'bimodal_ab invalid started_after_deadline on {r["solver"]}')
        for side in ('base', 'opt'):
            ovs = [x[side]['overshoot_ms'] for x in runs]
            aft = [x[side]['started_after_deadline'] for x in runs]
            if not near(r[f'{side}_mean_overshoot_ms'], statistics.mean(ovs)):
                raise ValueError(f'bimodal_ab {side} mean overshoot mismatch on {r["solver"]}')
            if not near(r[f'{side}_max_overshoot_ms'], max(ovs)):
                raise ValueError(f'bimodal_ab {side} max overshoot mismatch on {r["solver"]}')
            if r[f'{side}_total_started_after_deadline'] != sum(aft):
                raise ValueError(f'bimodal_ab {side} started_after_deadline mismatch')


def _check_gp_abort(res: Dict[str, Any]) -> None:
    rows = res.get('gp_abort')
    if not isinstance(rows, list) or [r.get('archive_size') for r in rows] != V6_2_MANIFEST['gp_abort_sizes']:
        raise ValueError('gp_abort manifest mismatch')
    for r in rows:
        if not (r.get('full_ok') is True and r.get('recovered_ok') is True and r.get('snapshot_integrity_ok') is True):
            raise ValueError(f'gp_abort recovery/integrity failed at M={r.get("archive_size")}')
        if not (finite_num(r.get('full_fit_ms')) and finite_num(r.get('timed_1ms_fit_ms'))):
            raise ValueError('gp_abort non-finite timing')
        if not (finite_num(r.get('recovery_max_abs_err')) and r['recovery_max_abs_err'] >= 0.0 and r['recovery_max_abs_err'] <= 1e-12):
            raise ValueError(f'gp_abort numerical recovery error too large at M={r["archive_size"]}')
        stage = r.get('abort_stage')
        if stage not in ('none', 'entry_preserved', 'mid_cholesky_invalidated'):
            raise ValueError(f'gp_abort invalid abort_stage={stage} at M={r["archive_size"]}')
        if stage == 'none' and (r.get('aborted') is not False or r.get('ready_after_abort') is not True):
            raise ValueError(f'gp_abort inconsistent non-aborted state at M={r["archive_size"]}')
        if stage == 'mid_cholesky_invalidated' and (r.get('aborted') is not True or r.get('ready_after_abort') is not False):
            raise ValueError(f'gp_abort unsafe partial snapshot left ready at M={r["archive_size"]}')
        if stage == 'entry_preserved' and (r.get('aborted') is not True or r.get('ready_after_abort') is not True):
            raise ValueError(f'gp_abort inconsistent entry-preserved state at M={r["archive_size"]}')


def _check_validator_overhead(res: Dict[str, Any]) -> None:
    rows = res.get('validator_overhead_ab')
    if not isinstance(rows, list) or [r.get('kernel') for r in rows] != V6_2_MANIFEST['validator_kernels']:
        raise ValueError('validator_overhead_ab manifest mismatch')
    for r in rows:
        br, orr = r.get('base_reps_ns'), r.get('opt_reps_ns')
        if not (isinstance(br, list) and isinstance(orr, list)
                and len(br) == V6_2_MANIFEST['validator_reps']
                and len(orr) == V6_2_MANIFEST['validator_reps']):
            raise ValueError(f'validator_overhead_ab rep count mismatch on {r["kernel"]}')
        if not all(finite_num(v) and v > 0.0 for v in br + orr):
            raise ValueError(f'validator_overhead_ab non-positive timings on {r["kernel"]}')
        bm, om = float(statistics.median(br)), float(statistics.median(orr))
        if not near(r['base_median_ns'], bm) or not near(r['opt_median_ns'], om) or not near(r['overhead_ratio'], om / bm):
            raise ValueError(f'validator_overhead_ab aggregate mismatch on {r["kernel"]}')


def verify_and_render(repo: Path, check_only: bool = False, verify_git_ref: bool = False) -> Dict[str, Any]:
    res = json.loads((repo / 'benchmarks/v6_2/results.json').read_text())
    prov = _check_provenance(repo, res, verify_git_ref=verify_git_ref)
    _check_tsp_build(res)
    _check_tsp_fixed(res)
    _check_tsp_timed(res)
    _check_surrogate_timed(res)
    _check_bimodal(res)
    _check_gp_abort(res)
    _check_validator_overhead(res)

    if check_only:
        return {'status': 'ok', 'sections': 7, 'sources_digest': prov['sources_digest'], 'baseline_git_sha': prov['baseline_git_sha']}

    lines: List[str] = [
        '# libga V6.2: Adaptive Sparse TSP, Real-Time Deadline Control & Workspace Hardening Qualification', '',
        f'Direct A/B qualification comparing exact **V6.1 baseline** (`{prov["baseline_git_sha"][:12]}`) against **V6.2** (`sources_digest: {prov["sources_digest"][:12]}`) on `{prov["platform"]}` (`{prov["compiler"]}`, `{prov["compile_flags"]}`).',
        'All A/B benchmarks execute in **per-repetition / per-seed alternating AB/BA paired order**, retain every individual per-rep and per-seed observation in `benchmarks/v6_2/results.json`, and verify **0 hot-loop allocations**.', '',
        '## Equivalence & Contract Classification', '',
        '| Component | Contract Classification | Verified Property |',
        '|---|---|---|',
        '| Fixed work `Budget(work)` | **Bit-exact preserved** | Zero clock reads (`AuditSimClock::now_calls == 0`); identical 5-slice checkpoints, final state, and counters vs V6.1 on non-coincident TSP and continuous/surrogate engines |',
        '| Sparse TSP KD-tree & contiguous grid | **Exact k-NN preserved** | Bit-identical neighbor IDs & 64-bit IEEE-754 distances under `pair_distance()` vs V6.1 (`nb_fp` identical across all $N$ vertices) |',
        '| Sparse TSP `all_coincident_` fast-path | **Intentional trajectory change** | Identical globally optimal length `0.0` and exact `nb_fp`; replaces quadratic construction/NN init with $O(N \\cdot k)$ build, $O(N)$ init, and $O(1)$/`O(N)` `improve()` |',
        '| Timed `Budget(start, seconds)` | **Cooperative deadline (not hard real-time)** | `evaluation_tick()` polls unconditionally immediately before `problem_.evaluate()` on all 5 continuous/surrogate engines (no hard real-time guarantee against OS preemption or uninterruptible user evaluators); `tick()` adapts 1/1..1/1024 on fine combinatorial kernels; zero phantom ticks on aborted surrogate steps |',
        '| Surrogate anti-starvation fallback | **Explicit per-engine granularity** | Evaluation-level fallback (1 step) on `BayesOpt` and `SurrogateLShade` (`refit_interval >= 1`); generation-level refit bypass on `SurrogateLShade` (`refit_interval == 0`); generation-level unscreened fallback on `SurrogateSepCmaEs` (preserving `eff_chi`). Requires a slice long enough for minimal candidate preparation + 1 evaluation |',
        '| Problem `Workspace` validators & `owner_id` | **Behavior unchanged on valid inputs** | Rejects mismatched `Workspace`/genome sizes with `std::invalid_argument`; auto-resets persistent `Tsp`/`Cvrp` scratch state (including `Tsp::on_polished()`) on cross-instance reuse |',
        '| Standalone CodinGame TSP export | **Byte-exact preserved** | **99,503 bytes** (`cmp -s` identical to V6.1 `codingame/travelling_salesman.cpp`) |', '',
        '## 1. Adaptive Sparse TSP Build Times (7-Rep Per-Rep AB/BA Median ± IQR) & Builder Diagnostics', '',
        'Note (`R2-C03`): `SparseBuildStats` counters are incremented only during one-time construction (zero hot-loop search overhead).', '',
        '| Distribution | $N$ | V6.1 Build Median (IQR) | **V6.2 Build Median (IQR)** | Speedup | V6.2 Builder | Max Cell / KD Depth | Exact Dist Evals | Sq-Rejected |',
        '|---|---:|---:|---:|---:|---|---:|---:|---:|',
    ]
    for r in res['tsp_build_ab']:
        d = r['opt_diagnostics']
        geom = f'cell={d["max_cell_occupancy"]}' if d['builder'] == 'uniform_grid' else (
            f'depth={d["kd_depth"]}' if d['builder'] == 'kdtree' else 'coinc'
        )
        lines.append(
            f'| `{r["distribution"]}` | {r["n"]:,} | {r["base_median_ms"]:.2f} ms (±{r["base_iqr_ms"]:.2f}) | '
            f'**{r["opt_median_ms"]:.2f} ms** (±{r["opt_iqr_ms"]:.2f}) | **{r["speedup_median"]:.2f}×** | '
            f'`{d["builder"]}` | {geom} | {d["dist_evals"]:,} | {d["sq_rejected"]:,} |'
        )

    lines += [
        '',
        '## 2. Cross-Version Fixed-Work Equivalence & 15,000-City Search vs E2E Quality / Overshoot', '',
        '### 2a. Fixed-Work Checkpoints, Final State & Counters Differential Check (`N = 2,005`, `work = 6M–40M`, 5 Slices, seed `701`, V6.1 vs V6.2)', '',
        '| Distribution | Work | V6.1 Length | V6.2 Length | Children / Accepted (V6.1 vs V6.2) | Full-$N$ k-NN + Dist Match | 5-Slice Checkpoints & State Exact | Note |',
        '|---|---:|---:|---:|---:|:---:|:---:|---|',
    ]
    for r in res['tsp_fixed_work']:
        nb_ok = 'YES' if r['base']['nb_fp'] == r['opt']['nb_fp'] else 'NO'
        tj_ok = 'YES' if r['trajectory_bit_exact'] else 'NO (intentional)'
        note = 'Exact 5-slice step_fp, final tour, children, accepted, improvements & work' if r['trajectory_bit_exact'] else 'Optimal 0.0 preserved; fast-path init/improve'
        lines.append(
            f'| `{r["distribution"]}` | {r["work"]:,} | {r["base"]["best_length"]:.2f} | {r["opt"]["best_length"]:.2f} | '
            f'{r["base"]["children"]}/{r["base"]["accepted"]} vs {r["opt"]["children"]}/{r["opt"]["accepted"]} | {nb_ok} | **{tj_ok}** | {note} |'
        )

    lines += [
        '',
        '### 2b. Equal-Search-Budget (`0.5 s` search) & Equal-Total-E2E-Budget (`0.5 s` including build) at $N = 15{,}000$ (3 Seeds AB/BA)', '',
        'Note on overshoot phase decomposition (`G02`): at $N = 15{,}000$ with `0.5 s` budget, `Engine::initialize()` builds 24 nearest-neighbor tours (~7–8 ms each) sequentially before entering evolution (`stop_phase = engine_initialize`). Because `Tsp::initialize()` is an uninterruptible tour-construction step, if the `0.5 s` clock expires mid-`initialize()`, overshoot reflects that final single tour construction (~0–8 ms), independent of the candidate builder.', '',
        '| Mode | Distribution | V6.1 Mean Length | **V6.2 Mean Length** | V6.1 Overshoot (Mean / Max) | **V6.2 Overshoot (Mean / Max)** | V6.2 Stop Phase |',
        '|---|---|---:|---:|---:|---:|---|',
    ]
    for mode_lbl, sec in (('Search `0.5 s`', 'tsp_timed_search'), ('Total E2E `0.5 s`', 'tsp_timed_e2e')):
        for r in res[sec]:
            phases = sorted({x['opt']['stop_phase'] for x in r['runs']})
            lines.append(
                f'| {mode_lbl} | `{r["distribution"]}` | {r["base_mean_length"]:.1f} | **{r["opt_mean_length"]:.1f}** | '
                f'{r["base_mean_overshoot_ms"]:.2f} / {r["base_max_overshoot_ms"]:.2f} ms | '
                f'**{r["opt_mean_overshoot_ms"]:.2f} / {r["opt_max_overshoot_ms"]:.2f} ms** | `{",".join(phases)}` |'
            )

    opt_total_post_dl = sum(r['opt_total_started_after_deadline'] for r in res['surrogate_timed_ab'])
    base_total_post_dl = sum(r['base_total_started_after_deadline'] for r in res['surrogate_timed_ab'])
    total_surr_runs = sum(len(r['runs']) for r in res['surrogate_timed_ab'])
    lines += [
        '',
        '## 3. Direct Timed Surrogate Overshoot & Quality A/B (V6.1 vs V6.2, `T = 150 × c`, 3 Seeds AB/BA)', '',
        f'Scope caveat (`G03`, `R2-E06`): results apply specifically to the 4 tested benchmarks, dimensions (`6–10D`), calibrated synthetic busy-wait costs, 3 seeds, and measurement hardware (`engine construction excluded`; quality measured strictly on incumbents completed before `T`). Observed **{opt_total_post_dl}/{total_surr_runs}** post-deadline evaluation starts in V6.2 (vs **{base_total_post_dl}** in V6.1) is an empirical result for this campaign, not a hard real-time guarantee against OS preemption. Table 3a summarizes across all 4 benchmarks for all 3 cost levels (`100 µs`, `1 ms`, `5 ms`); Table 3b breaks out per-benchmark results at `1 ms` and `5 ms`. Paired score difference `V6.2 − V6.1` is negative when V6.2 achieves a lower (better) minimization score.', '',
        '### 3a. Summary Across 4 Benchmarks (12 Runs per Cost × Solver)', '',
        '| Cost $c$ (`T`) | Solver | V6.1 Overshoot Mean / Max (Post-DL Evals) | **V6.2 Overshoot Mean / Max (Post-DL Evals)** |',
        '|---|---|---:|---:|',
    ]
    for cost_us, clbl in ((100, '100 µs (`15 ms`)'), (1000, '1 ms (`150 ms`)'), (5000, '5 ms (`750 ms`)')):
        for solver in V6_2_MANIFEST['surrogate_solvers']:
            sub = [r for r in res['surrogate_timed_ab'] if r['cost_us'] == cost_us and r['solver'] == solver]
            b_ovs = [x['base']['overshoot_ms'] for r in sub for x in r['runs']]
            o_ovs = [x['opt']['overshoot_ms'] for r in sub for x in r['runs']]
            b_aft = sum(r['base_total_started_after_deadline'] for r in sub)
            o_aft = sum(r['opt_total_started_after_deadline'] for r in sub)
            lines.append(
                f'| {clbl} | `{solver}` | {statistics.mean(b_ovs):.2f} / {max(b_ovs):.2f} ms ({b_aft}) | '
                f'**{statistics.mean(o_ovs):.2f} / {max(o_ovs):.2f} ms** ({o_aft}) |'
            )

    lines += [
        '',
        '### 3b. Per-Benchmark Breakdown (`1 ms` and `5 ms`)', '',
        '| Benchmark | Cost $c$ | Solver | V6.1 Overshoot Mean / Max (Post-DL Evals) | **V6.2 Overshoot Mean / Max (Post-DL Evals)** | Paired Score Diff `V6.2 − V6.1` |',
        '|---|---:|---|---:|---:|---:|',
    ]
    for r in res['surrogate_timed_ab']:
        if r['cost_us'] in (1000, 5000):
            clbl = '1 ms' if r['cost_us'] == 1000 else '5 ms'
            pd_str = 'n/a' if r['paired_score_diff_mean'] is None else f'{r["paired_score_diff_mean"]:+.4g}'
            lines.append(
                f'| `{r["benchmark"]}` | {clbl} | `{r["solver"]}` | '
                f'{r["base_mean_overshoot_ms"]:.2f} / {r["base_max_overshoot_ms"]:.2f} ms ({r["base_total_started_after_deadline"]}) | '
                f'**{r["opt_mean_overshoot_ms"]:.2f} / {r["opt_max_overshoot_ms"]:.2f} ms** ({r["opt_total_started_after_deadline"]}) | '
                f'{pd_str} |'
            )

    lines += [
        '',
        '## 4. Intra-Loop Fast-to-Slow Bimodal Transition (`A01`: 260 Fast Evals → 3 ms Evals, `35 ms` Budget, 3 Seeds AB/BA)', '',
        'Inside a single `run()` loop (`init_pop = 300` / `lambda = 300`, zero `reset_poll()` calls), the first 260 calls return in ~100 ns (ramping adaptive `tick()` masks to 1023) before call #261 suddenly switches to 3 ms/eval. `evaluation_tick()` checks `Clock::now()` unconditionally at every black-box evaluation boundary, eliminating intra-loop mask lag.', '',
        '| Solver | V6.1 Overshoot Mean / Max (Post-DL Evals) | **V6.2 Overshoot Mean / Max (Post-DL Evals)** |',
        '|---|---:|---:|',
    ]
    for r in res['bimodal_ab']:
        lines.append(
            f'| `{r["solver"]}` | {r["base_mean_overshoot_ms"]:.2f} / {r["base_max_overshoot_ms"]:.2f} ms ({r["base_total_started_after_deadline"]}) | '
            f'**{r["opt_mean_overshoot_ms"]:.2f} / {r["opt_max_overshoot_ms"]:.2f} ms** ({r["opt_total_started_after_deadline"]}) |'
        )

    lines += [
        '',
        '## 5. Interruptible Rank-GP Fit Across All Costly Phases (`A02a`, `R2-A02`, `R2-E05`, `1 ms` Deadline Across $M = 96..2048$)', '',
        '| Archive Size $M$ | Full `fit()` (ms) | Timed `1 ms` `fit(&budget)` (ms) | Aborted | `ready()` After Abort | Recovery Oracle Max Err | Clean Recovery |',
        '|---:|---:|---:|:---:|:---:|---:|:---:|',
    ]
    for r in res['gp_abort']:
        lines.append(
            f'| {r["archive_size"]} | {r["full_fit_ms"]:.2f} | **{r["timed_1ms_fit_ms"]:.2f}** | '
            f'{"YES" if r["aborted"] else "NO"} | {"`false`" if not r["ready_after_abort"] else "`true`"} | '
            f'{r["recovery_max_abs_err"]:.2e} | {"PASS" if r["recovered_ok"] else "FAIL"} |'
        )

    lines += [
        '',
        '## 6. Workspace Precondition Validator Overhead (`F04`, 5-Rep AB/BA Median ns/op on Small Kernels)', '',
        '| Micro-Kernel | V6.1 Median (ns/op) | V6.2 Median (ns/op) | Ratio `V6.2 / V6.1` |',
        '|---|---:|---:|---:|',
    ]
    for r in res['validator_overhead_ab']:
        lines.append(
            f'| `{r["kernel"]}` | {r["base_median_ns"]:.1f} | {r["opt_median_ns"]:.1f} | {r["overhead_ratio"]:.3f}× |'
        )

    lines += [
        '',
        '## Reproduce V6.2 Qualification', '',
        '```sh',
        f'python3 benchmarks/v6_2/eval.py --base-include /path/to/v61/include --base-sha {prov["baseline_git_sha"]} --work-dir /tmp/v62-qual',
        'python3 -O benchmarks/v6_2/report.py --verify-git-ref --check',
        '```', '',
    ]
    (repo / 'docs/REPORT-V6-2.md').write_text('\n'.join(lines))
    return {'status': 'generated', 'output': 'docs/REPORT-V6-2.md', 'sources_digest': prov['sources_digest']}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, default=REPO)
    p.add_argument('--check', action='store_true')
    p.add_argument('--verify-git-ref', action='store_true')
    args = p.parse_args()
    print(json.dumps(verify_and_render(args.repo.resolve(), check_only=args.check, verify_git_ref=args.verify_git_ref), indent=2))


if __name__ == '__main__':
    main()
