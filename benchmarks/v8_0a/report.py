#!/usr/bin/env python3
"""V8.0a dedicated A/B qualification verifier & English Markdown report generator (V7.0.0 e8c2788 vs V8.0a)."""
import argparse
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[2]
V80A_DIR = REPO / 'benchmarks/v8_0a'

V8_0A_MANIFEST = {
    'baseline_git_sha': 'e8c2788f4c65d04e8bfe206c9b172117d28f5929',
    'baseline_headers_digest': 'd038d79b33e408b899c4587a270fa0a8a539f404c7a9dc21e5ed68407e20afee',
    'gp_micro_cases': [
        (64, 6, 7),
        (112, 6, 7),
        (256, 6, 7),
        (512, 6, 7),
    ],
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
    'batch_div_benchmarks': [
        ('hartmann6', 120),
        ('oscillator8', 140),
        ('ackley10', 140),
        ('rosenbrock10', 140),
    ],
    'batch_div_qs': [2, 4, 8],
    'batch_div_modes': ['posterior_schur', 'prior_kernel', 'none'],
    'batch_div_seeds': [8201, 8202, 8203, 8204, 8205, 8206, 8207, 8208],
    'plateau_cases': [
        ('mixed_plateau_2d', 60),
        ('mixed_plateau_4d', 60),
    ],
    'plateau_seeds': [8301, 8302, 8303, 8304, 8305, 8306, 8307, 8308, 8309, 8310],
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
    return prov


def _check_gp_micro(res: Dict[str, Any]) -> None:
    rows = res.get('gp_micro_ab')
    if not isinstance(rows, list):
        raise ValueError('missing gp_micro_ab')
    got = [(r.get('m'), r.get('d'), r.get('reps')) for r in rows]
    if got != V8_0A_MANIFEST['gp_micro_cases']:
        raise ValueError(f'gp_micro_ab manifest mismatch: {got}')
    for r in rows:
        reps = r['reps']
        if r.get('interleaving') != 'per_rep_ab_ba':
            raise ValueError(f'gp_micro_ab missing per_rep_ab_ba on M={r["m"]}')
        if r.get('base_variant') != 'v7_0_0' or r.get('opt_variant') != 'v8_0a':
            raise ValueError(f'gp_micro_ab variant role mismatch on M={r["m"]}')
        if r.get('base_loop_allocations') != 0 or r.get('opt_loop_allocations') != 0:
            raise ValueError(f'gp_micro_ab non-zero loop allocations on M={r["m"]}')
        if not (nonneg_int(r.get('opt_full_fits')) and nonneg_int(r.get('opt_incremental_fits'))
                and r['opt_incremental_fits'] >= 12 and r['opt_full_fits'] + r['opt_incremental_fits'] == 17):
            raise ValueError(f'gp_micro_ab invalid opt fit counters on M={r["m"]}')
        if r.get('base_incremental_fits') != 0 or r.get('base_full_fits') != 17:
            raise ValueError(f'gp_micro_ab invalid base fit counters on M={r["m"]}')
        for metric in ('fit_16', 'pred_16x256', 'total'):
            br = r.get(f'base_{metric}_reps_ms')
            orr = r.get(f'opt_{metric}_reps_ms')
            if not (isinstance(br, list) and isinstance(orr, list) and len(br) == reps and len(orr) == reps):
                raise ValueError(f'gp_micro_ab rep count mismatch for {metric} on M={r["m"]}')
            if not all(finite_num(v) and v > 0.0 for v in br + orr):
                raise ValueError(f'gp_micro_ab non-positive timings for {metric} on M={r["m"]}')
            bm = float(statistics.median(br))
            om = float(statistics.median(orr))
            if not near(r[f'base_{metric}_median_ms'], bm) or not near(r[f'opt_{metric}_median_ms'], om):
                raise ValueError(f'gp_micro_ab median mismatch for {metric} on M={r["m"]}')
            if not near(r[f'{metric}_speedup_median'], bm / om):
                raise ValueError(f'gp_micro_ab speedup mismatch for {metric} on M={r["m"]}')
        for i in range(reps):
            if not near(r['base_fit_16_reps_ms'][i] + r['base_pred_16x256_reps_ms'][i], r['base_total_reps_ms'][i]):
                raise ValueError(f'gp_micro_ab base fit+pred != total on M={r["m"]} rep={i}')
            if not near(r['opt_fit_16_reps_ms'][i] + r['opt_pred_16x256_reps_ms'][i], r['opt_total_reps_ms'][i]):
                raise ValueError(f'gp_micro_ab opt fit+pred != total on M={r["m"]} rep={i}')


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
            ms_vals, sc_vals = [], []
            inc_sum = 0
            feas_cnt = 0
            for x in runs:
                s = x.get(side)
                if not isinstance(s, dict):
                    raise ValueError(f'engines_ab missing {side} on {r["engine"]}')
                if s.get('variant') != exp_var or s.get('engine') != r['engine'] or s.get('benchmark') != r['benchmark']:
                    raise ValueError(f'engines_ab identity mismatch on {r["engine"]}/{side}')
                if s.get('evaluations') != r['evals']:
                    raise ValueError(f'engines_ab eval count mismatch on {r["engine"]}/{side}')
                if s.get('loop_allocations') != 0:
                    raise ValueError(f'engines_ab non-zero loop allocations on {r["engine"]}/{side}')
                if not isinstance(s.get('feasible'), bool):
                    raise ValueError(f'engines_ab non-bool feasible on {r["engine"]}/{side}')
                if not (finite_num(s.get('elapsed_ms')) and s['elapsed_ms'] > 0.0 and finite_num(s.get('score'))):
                    raise ValueError(f'engines_ab invalid metrics on {r["engine"]}/{side}')
                if not (nonneg_int(s.get('gp_full_fits')) and nonneg_int(s.get('gp_incremental_fits'))):
                    raise ValueError(f'engines_ab invalid fit counters on {r["engine"]}/{side}')
                ms_vals.append(float(s['elapsed_ms']))
                if s['feasible']:
                    feas_cnt += 1
                    sc_vals.append(float(s['score']))
                inc_sum += int(s['gp_incremental_fits'])
            if r.get(f'{side}_feasible_count') != feas_cnt:
                raise ValueError(f'engines_ab {side}_feasible_count mismatch on {r["engine"]}')
            if side == 'base' and inc_sum != 0:
                raise ValueError(f'engines_ab base reports incremental fits on {r["engine"]}')
            if side == 'opt' and inc_sum == 0:
                raise ValueError(f'engines_ab opt reports zero incremental fits on {r["engine"]}')
            if not near(r[f'{side}_median_ms'], float(statistics.median(ms_vals))):
                raise ValueError(f'engines_ab {side}_median_ms mismatch on {r["engine"]}')
            exp_med_sc = float(statistics.median(sc_vals)) if sc_vals else None
            if (exp_med_sc is None) != (r.get(f'{side}_median_score') is None):
                raise ValueError(f'engines_ab {side}_median_score null mismatch on {r["engine"]}')
            if exp_med_sc is not None and not near(r[f'{side}_median_score'], exp_med_sc):
                raise ValueError(f'engines_ab {side}_median_score mismatch on {r["engine"]}')
        if not near(r['speedup_median'], r['base_median_ms'] / r['opt_median_ms']):
            raise ValueError(f'engines_ab speedup_median mismatch on {r["engine"]}')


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
            scs, mss, dists = [], [], []
            for x in runs:
                if x.get('mode') != m or x.get('q') != r['q'] or x.get('benchmark') != r['benchmark']:
                    raise ValueError(f'batch_diversity_ab nested identity mismatch on {r["benchmark"]} {m}')
                if x.get('evaluations') != r['evals'] or x.get('loop_allocations') != 0:
                    raise ValueError(f'batch_diversity_ab eval/alloc violation on {r["benchmark"]} {m}')
                if not (finite_num(x.get('score')) and finite_num(x.get('elapsed_ms')) and x['elapsed_ms'] > 0.0):
                    raise ValueError(f'batch_diversity_ab invalid numeric fields on {r["benchmark"]} {m}')
                if not (finite_num(x.get('mean_min_norm_dist')) and x['mean_min_norm_dist'] > 0.0):
                    raise ValueError(f'batch_diversity_ab invalid diversity distance on {r["benchmark"]} {m}')
                scs.append(float(x['score']))
                mss.append(float(x['elapsed_ms']))
                dists.append(float(x['mean_min_norm_dist']))
            if not near(md['median_score'], float(statistics.median(scs))):
                raise ValueError(f'batch_diversity_ab median_score mismatch on {r["benchmark"]} q={r["q"]} {m}')
            if not near(md['mean_score'], float(statistics.mean(scs))):
                raise ValueError(f'batch_diversity_ab mean_score mismatch on {r["benchmark"]} q={r["q"]} {m}')
            if not near(md['median_ms'], float(statistics.median(mss))):
                raise ValueError(f'batch_diversity_ab median_ms mismatch on {r["benchmark"]} q={r["q"]} {m}')
            if not near(md['mean_min_norm_dist'], float(statistics.mean(dists))):
                raise ValueError(f'batch_diversity_ab mean_min_norm_dist mismatch on {r["benchmark"]} q={r["q"]} {m}')
        # Verify paired W/T/L counts for posterior_schur vs prior_kernel and vs none
        schur_runs = modes['posterior_schur']['runs']
        for cmp_m in ('prior_kernel', 'none'):
            cmp_runs = modes[cmp_m]['runs']
            w = sum(1 for a, b in zip(schur_runs, cmp_runs) if a['score'] < b['score'])
            t = sum(1 for a, b in zip(schur_runs, cmp_runs) if a['score'] == b['score'])
            l = sum(1 for a, b in zip(schur_runs, cmp_runs) if a['score'] > b['score'])
            got_wtl = r.get(f'schur_vs_{cmp_m}_wtl')
            if got_wtl != [w, t, l]:
                raise ValueError(f'batch_diversity_ab W/T/L mismatch vs {cmp_m} on {r["benchmark"]} q={r["q"]}')


def _check_plateau_ab(res: Dict[str, Any]) -> None:
    rows = res.get('constrained_plateau_ab')
    if not isinstance(rows, list):
        raise ValueError('missing constrained_plateau_ab')
    got = [(r.get('benchmark'), r.get('evals')) for r in rows]
    if got != V8_0A_MANIFEST['plateau_cases']:
        raise ValueError(f'constrained_plateau_ab manifest mismatch: {got}')
    for r in rows:
        runs = r.get('runs')
        if not isinstance(runs, list) or [x.get('seed') for x in runs] != V8_0A_MANIFEST['plateau_seeds']:
            raise ValueError(f'constrained_plateau_ab seed mismatch on {r["benchmark"]}')
        for side, exp_var in (('base', 'v7_0_0'), ('opt', 'v8_0a')):
            feas_cnt = 0
            first_evals = []
            for x in runs:
                s = x.get(side)
                if not isinstance(s, dict):
                    raise ValueError(f'constrained_plateau_ab missing {side} on {r["benchmark"]}')
                if s.get('variant') != exp_var or s.get('benchmark') != r['benchmark']:
                    raise ValueError(f'constrained_plateau_ab identity mismatch on {r["benchmark"]}/{side}')
                if s.get('evaluations') != r['evals'] or s.get('loop_allocations') != 0:
                    raise ValueError(f'constrained_plateau_ab eval/alloc violation on {r["benchmark"]}/{side}')
                if not isinstance(s.get('feasible'), bool):
                    raise ValueError(f'constrained_plateau_ab non-bool feasible on {r["benchmark"]}/{side}')
                if s['feasible']:
                    feas_cnt += 1
                    ffe = s.get('first_feasible_eval')
                    if not (nonneg_int(ffe) and 1 <= ffe <= r['evals']):
                        raise ValueError(f'constrained_plateau_ab invalid first_feasible_eval on {r["benchmark"]}/{side}')
                    first_evals.append(ffe)
                else:
                    if s.get('first_feasible_eval') is not None:
                        raise ValueError(f'constrained_plateau_ab infeasible run has non-null first_feasible_eval')
            if r.get(f'{side}_feasible_count') != feas_cnt:
                raise ValueError(f'constrained_plateau_ab {side}_feasible_count mismatch on {r["benchmark"]}')
            exp_med = float(statistics.median(first_evals)) if first_evals else None
            if (exp_med is None) != (r.get(f'{side}_median_first_feasible_eval') is None):
                raise ValueError(f'constrained_plateau_ab {side}_median_first_feasible_eval null mismatch')
            if exp_med is not None and not near(r[f'{side}_median_first_feasible_eval'], exp_med):
                raise ValueError(f'constrained_plateau_ab {side}_median_first_feasible_eval value mismatch')


def verify_and_render(repo: Path, res: Dict[str, Any], verify_git_ref: bool = False) -> str:
    prov = _check_provenance(repo, res, verify_git_ref=verify_git_ref)
    _check_gp_micro(res)
    _check_engines_ab(res)
    _check_batch_diversity(res)
    _check_plateau_ab(res)

    lines: List[str] = []
    lines.append('# Libga V8.0a Qualification Report (Incremental GP, SIMD Block TRSM, Exact Schur Batch-BO & Mixed-Plateau CBO)')
    lines.append('')
    lines.append('## 1. Provenance & Pinned Baseline')
    lines.append('')
    lines.append(f'- **Pinned baseline**: `v7.0.0` (`{prov["baseline_git_sha"]}`, headers digest `{prov["baseline_headers_digest"][:16]}...`)')
    lines.append(f'- **V8.0a headers digest**: `{prov["headers_digest"][:16]}...` (sources digest `{prov["sources_digest"][:16]}...`)')
    lines.append(f'- **Compiler / Flags**: `{prov["compiler"]}` (`{prov["compile_flags"]}`)')
    lines.append(f'- **Platform**: `{prov["platform"]}` (`{prov["machine"]}`)')
    lines.append(f'- **Qual binaries SHA-256**: base `{prov["binaries_sha256"]["base_qual"][:16]}...`, opt `{prov["binaries_sha256"]["opt_qual"][:16]}...`')
    lines.append('- **Protocol**: per-rep / per-seed alternating AB/BA (and cyclic per-seed 3-way rotation for batch diversity modes); zero hot-loop heap allocations verified across every run.')
    lines.append('')

    lines.append('## 2. Rank-GP Core Microbenchmark (16 Incremental Appends + 16x256 Screening Queries, d = 6)')
    lines.append('')
    lines.append('Compares V7.0.0 (16 full $O(M^3)$ Cholesky refits + scalar `predict()`) against V8.0a (`ard_refit_interval = 8` $O(M^2)$ incremental Cholesky row appends + 16-wide SIMD-packed `predict_block()` TRSM).')
    lines.append('')
    lines.append('| Archive M | Fit 16x V7 (ms) | Fit 16x V8.0a (ms) | Fit Speedup | Pred 16x256 V7 (ms) | Pred 16x256 V8.0a (ms) | Pred Speedup | Total Speedup | Inc/Full Fits |')
    lines.append('|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in res['gp_micro_ab']:
        lines.append(
            f'| {r["m"]} | {r["base_fit_16_median_ms"]:.3f} | {r["opt_fit_16_median_ms"]:.3f} | '
            f'**{r["fit_16_speedup_median"]:.2f}x** | '
            f'{r["base_pred_16x256_median_ms"]:.3f} | {r["opt_pred_16x256_median_ms"]:.3f} | '
            f'**{r["pred_16x256_speedup_median"]:.2f}x** | '
            f'**{r["total_speedup_median"]:.2f}x** | '
            f'{r["opt_incremental_fits"]}/{r["opt_full_fits"]} |'
        )
    lines.append('')

    lines.append('## 3. End-to-End Transversal Impact Across All 6 Surrogate Engines (5 Seeds, AB/BA)')
    lines.append('')
    lines.append('| Engine | Benchmark | Evals | V7 Median (ms) | V8.0a Median (ms) | Speedup | V7 Feas Med Score | V8.0a Feas Med Score | Feas (V7/V8) | V8.0a Inc/Full Fits | Loop Allocs |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in res['engines_ab']:
        tot_inc = sum(x['opt']['gp_incremental_fits'] for x in r['runs'])
        tot_full = sum(x['opt']['gp_full_fits'] for x in r['runs'])
        dir_lbl = 'HV' if r['direction'] == 'max' else ''
        sfx = f' ({dir_lbl})' if dir_lbl else ''
        bsc_s = f'{r["base_median_score"]:.5g}{sfx}' if r['base_median_score'] is not None else 'n/a'
        osc_s = f'{r["opt_median_score"]:.5g}{sfx}' if r['opt_median_score'] is not None else 'n/a'
        lines.append(
            f'| `{r["engine"]}` | `{r["benchmark"]}` | {r["evals"]} | '
            f'{r["base_median_ms"]:.2f} | {r["opt_median_ms"]:.2f} | **{r["speedup_median"]:.2f}x** | '
            f'{bsc_s} | {osc_s} | '
            f'{r["base_feasible_count"]}/5 vs {r["opt_feasible_count"]}/5 | '
            f'{tot_inc}/{tot_full} | 0 |'
        )
    lines.append('')

    lines.append('## 4. BatchBayesOpt Acquisition Comparison: Exact Conditioned Posterior Schur vs V7 Prior-Kernel vs None (8 Seeds)')
    lines.append('')
    lines.append('All three modes run inside V8.0a with identical LHS design, RNG seeds, and SIMD block GP prediction (`q = 2, 4, 8`).')
    lines.append('')
    lines.append('| Benchmark | q | Schur Med | Prior-K Med | None Med | Schur vs Prior-K (W/T/L) | Schur vs None (W/T/L) | Schur MinDist | Prior-K MinDist | None MinDist | Schur (ms) |')
    lines.append('|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|')
    tot_pk = [0, 0, 0]
    tot_no = [0, 0, 0]
    for r in res['batch_diversity_ab']:
        ms_s = r['modes']['posterior_schur']
        ms_p = r['modes']['prior_kernel']
        ms_n = r['modes']['none']
        wp = r['schur_vs_prior_kernel_wtl']
        wn = r['schur_vs_none_wtl']
        for i in range(3):
            tot_pk[i] += wp[i]
            tot_no[i] += wn[i]
        lines.append(
            f'| `{r["benchmark"]}` | {r["q"]} | {ms_s["median_score"]:.5g} | {ms_p["median_score"]:.5g} | {ms_n["median_score"]:.5g} | '
            f'{wp[0]}/{wp[1]}/{wp[2]} | {wn[0]}/{wn[1]}/{wn[2]} | '
            f'{ms_s["mean_min_norm_dist"]:.3f} | {ms_p["mean_min_norm_dist"]:.3f} | {ms_n["mean_min_norm_dist"]:.3f} | '
            f'{ms_s["median_ms"]:.2f} |'
        )
    lines.append('')
    lines.append(
        f'- **Aggregate paired record (96 runs)**: `posterior_schur` vs `prior_kernel` = **{tot_pk[0]}W / {tot_pk[1]}T / {tot_pk[2]}L**; '
        f'`posterior_schur` vs `none` = **{tot_no[0]}W / {tot_no[1]}T / {tot_no[2]}L**.'
    )
    lines.append('')

    lines.append('## 5. ConstrainedBayesOpt Mixed-Plateau Acquisition (R2-C01, 10 Seeds, 60 Evals)')
    lines.append('')
    lines.append('Compares V7.0.0 (unweighted `argmax sum_k sd_k(x)` during plateau escape) against V8.0a (`log(max(sum_plateau_sd, 1e-12)) + sum_{j informative} log P(g_j(x) <= 0)`).')
    lines.append('')
    lines.append('| Benchmark | Evals | V7 Feasible (/10) | V8.0a Feasible (/10) | V7 Med 1st Feas Eval | V8.0a Med 1st Feas Eval |')
    lines.append('|---|---:|---:|---:|---:|---:|')
    for r in res['constrained_plateau_ab']:
        bf = f'{r["base_median_first_feasible_eval"]:.1f}' if r['base_median_first_feasible_eval'] is not None else 'n/a'
        of = f'{r["opt_median_first_feasible_eval"]:.1f}' if r['opt_median_first_feasible_eval'] is not None else 'n/a'
        lines.append(
            f'| `{r["benchmark"]}` | {r["evals"]} | {r["base_feasible_count"]}/10 | **{r["opt_feasible_count"]}/10** | {bf} | **{of}** |'
        )
    lines.append('')

    lines.append('## 6. Contracts & Limitations')
    lines.append('')
    lines.append('- **Mathematical exactness**: incremental Cholesky row append matches dense Cholesky to `< 1e-12` (0-ULP arithmetic order for unchanged lengthscales/nugget); `predict_block` matches scalar `predict` to `< 1e-13`; Schur-complement conditioned batch variances match an independent $(M + q) \\times (M + q)$ dense Kriging-Believer GP oracle to `< 1e-11`.')
    lines.append('- **Cancellation safety**: incremental append writes strictly to rows `>= m_fit_` and pre-commit scratch `alpha_tmp_`, leaving the prior fitted snapshot 100% bit-exact intact upon cancellation at any checkpoint.')
    lines.append('- **ARD amortization scope**: `SurrogateConfig::ard_refit_interval` defaults to `1` on standalone `RankGpModel` (preserving strict V7 backward compatibility), `4` on `ConstrainedBayesOpt`, `8` on `BayesOpt` / `SurrogateMoeaD`, `16` on `BatchBayesOpt` / `SurrogateLShade`, and `24` on `SurrogateSepCmaEs` (~2 generations). `SurrogateMoeaD` and `SurrogateSepCmaEs` also pass `force_ard = true` on ideal/incumbent improvements, reserving $O(M^2)$ incremental Cholesky for non-improving steps. Setting `ard_refit_interval = 1` restores V7 per-step ARD frequency while keeping the full 16-wide SIMD `predict_block()` speedup.')
    lines.append('- **Batch conditioning semantics**: `BatchDiversityMode::posterior_schur` implements exact Kriging-Believer variance conditioning (hallucinating pending batch points at their current GP posterior mean $\\mu_D(x_r)$ with observation noise `active_nugget()`). It is not a full Monte-Carlo $q$-EI joint integral over pending observations.')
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
            'sections': 4,
            'sources_digest': res['provenance']['sources_digest'],
            'baseline_git_sha': res['provenance']['baseline_git_sha'],
        }, indent=2))
    else:
        out_path.write_text(rendered, encoding='utf-8')
        print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()
