#!/usr/bin/env python3
"""Reproducible V8.0a A/B qualification harness (exact V7.0.0 e8c2788 vs V8.0a HEAD)."""
import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'benchmarks/v8_0a'))
from report import V8_0A_MANIFEST, compute_v8_0a_provenance_maps, verify_and_render  # noqa: E402


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_json(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--base-include', type=Path, required=True, help='Path to pinned V7.0.0 include/ directory')
    p.add_argument('--base-sha', type=str, default=V8_0A_MANIFEST['baseline_git_sha'])
    p.add_argument('--work-dir', type=Path, required=True, help='Scratch directory for compiled qual binaries')
    p.add_argument('--cxx', type=str, default='clang++')
    args = p.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    cflags = ['-std=c++17', '-O3', '-DNDEBUG', '-Wall', '-Wextra', '-Wpedantic', '-Werror']
    qual_src = REPO / 'benchmarks/v8_0a/qual.cpp'
    base_bin = args.work_dir / 'qual_v700'
    opt_bin = args.work_dir / 'qual_v80a'

    subprocess.run([args.cxx, *cflags, f'-I{args.base_include}', str(qual_src), '-o', str(base_bin), '-pthread'], check=True)
    subprocess.run([args.cxx, *cflags, f'-I{REPO / "include"}', '-DV80A_OPT', str(qual_src), '-o', str(opt_bin), '-pthread'], check=True)

    comp = subprocess.run([args.cxx, '--version'], capture_output=True, text=True, check=True).stdout.splitlines()[0].strip()
    base_hdrs = {
        f'include/{fp.relative_to(args.base_include).as_posix()}': sha256_file(fp)
        for fp in sorted(args.base_include.rglob('*.hpp'))
    }
    base_hdrs_dig = hashlib.sha256('\n'.join(f'{k}:{v}' for k, v in sorted(base_hdrs.items())).encode()).hexdigest()
    prov_maps = compute_v8_0a_provenance_maps(REPO)
    if base_hdrs_dig == prov_maps['headers_digest']:
        raise RuntimeError('base-include headers match current repo include/ headers (misconfigured baseline)!')

    prov = {
        'baseline_git_sha': args.base_sha,
        'baseline_headers_sha256': base_hdrs,
        'baseline_headers_digest': base_hdrs_dig,
        'platform': platform.platform(),
        'machine': platform.machine(),
        'compiler': comp,
        'compile_flags': ' '.join(cflags),
        'binaries_sha256': {
            'base_qual': sha256_file(base_bin),
            'opt_qual': sha256_file(opt_bin),
        },
        **prov_maps,
    }

    # 1. GP fit + SIMD block predict microbenchmark (per-rep AB/BA)
    print('Running 1/4: Rank-GP microbenchmark (M=64..512, per-rep AB/BA)...')
    gp_micro_ab = []
    for m, d, reps in V8_0A_MANIFEST['gp_micro_cases']:
        b_fit, o_fit, b_pred, o_pred, b_tot, o_tot = [], [], [], [], [], []
        last_rb, last_ro = None, None
        for rep in range(reps):
            seed = 8000 + m + rep
            if rep % 2 == 0:
                last_rb = run_json([str(base_bin), 'gp_micro', str(m), str(d), str(seed)])
                last_ro = run_json([str(opt_bin), 'gp_micro', str(m), str(d), str(seed)])
            else:
                last_ro = run_json([str(opt_bin), 'gp_micro', str(m), str(d), str(seed)])
                last_rb = run_json([str(base_bin), 'gp_micro', str(m), str(d), str(seed)])
            b_fit.append(float(last_rb['fit_16_ms']))
            o_fit.append(float(last_ro['fit_16_ms']))
            b_pred.append(float(last_rb['pred_16x256_ms']))
            o_pred.append(float(last_ro['pred_16x256_ms']))
            b_tot.append(float(last_rb['total_ms']))
            o_tot.append(float(last_ro['total_ms']))
        bm_f, om_f = float(statistics.median(b_fit)), float(statistics.median(o_fit))
        bm_p, om_p = float(statistics.median(b_pred)), float(statistics.median(o_pred))
        bm_t, om_t = float(statistics.median(b_tot)), float(statistics.median(o_tot))
        gp_micro_ab.append({
            'm': m,
            'd': d,
            'reps': reps,
            'interleaving': 'per_rep_ab_ba',
            'base_variant': last_rb['variant'],
            'opt_variant': last_ro['variant'],
            'base_full_fits': last_rb['full_fits'],
            'base_incremental_fits': last_rb['incremental_fits'],
            'opt_full_fits': last_ro['full_fits'],
            'opt_incremental_fits': last_ro['incremental_fits'],
            'base_loop_allocations': last_rb['loop_allocations'],
            'opt_loop_allocations': last_ro['loop_allocations'],
            'base_fit_16_reps_ms': b_fit,
            'opt_fit_16_reps_ms': o_fit,
            'base_fit_16_median_ms': bm_f,
            'opt_fit_16_median_ms': om_f,
            'fit_16_speedup_median': bm_f / om_f,
            'base_pred_16x256_reps_ms': b_pred,
            'opt_pred_16x256_reps_ms': o_pred,
            'base_pred_16x256_median_ms': bm_p,
            'opt_pred_16x256_median_ms': om_p,
            'pred_16x256_speedup_median': bm_p / om_p,
            'base_total_reps_ms': b_tot,
            'opt_total_reps_ms': o_tot,
            'base_total_median_ms': bm_t,
            'opt_total_median_ms': om_t,
            'total_speedup_median': bm_t / om_t,
        })

    # 2. All 6 surrogate engines end-to-end AB/BA
    print('Running 2/4: All 6 surrogate engines end-to-end A/B (5 seeds)...')
    engines_ab = []
    for engine, bench, evals, direction in V8_0A_MANIFEST['engine_cases']:
        runs = []
        for si, sd in enumerate(V8_0A_MANIFEST['engine_seeds']):
            if si % 2 == 0:
                rb = run_json([str(base_bin), 'engine', engine, bench, str(evals), str(sd)])
                ro = run_json([str(opt_bin), 'engine', engine, bench, str(evals), str(sd)])
            else:
                ro = run_json([str(opt_bin), 'engine', engine, bench, str(evals), str(sd)])
                rb = run_json([str(base_bin), 'engine', engine, bench, str(evals), str(sd)])
            runs.append({'seed': sd, 'base': rb, 'opt': ro})
        b_ms = float(statistics.median([x['base']['elapsed_ms'] for x in runs]))
        o_ms = float(statistics.median([x['opt']['elapsed_ms'] for x in runs]))
        b_fsc = [x['base']['score'] for x in runs if x['base']['feasible']]
        o_fsc = [x['opt']['score'] for x in runs if x['opt']['feasible']]
        engines_ab.append({
            'engine': engine,
            'benchmark': bench,
            'evals': evals,
            'direction': direction,
            'runs': runs,
            'base_feasible_count': len(b_fsc),
            'opt_feasible_count': len(o_fsc),
            'base_median_ms': b_ms,
            'opt_median_ms': o_ms,
            'speedup_median': b_ms / o_ms,
            'base_median_score': float(statistics.median(b_fsc)) if b_fsc else None,
            'opt_median_score': float(statistics.median(o_fsc)) if o_fsc else None,
        })

    # 3. BatchBayesOpt acquisition mode comparison (posterior_schur vs prior_kernel vs none, cyclic per-seed interleaved)
    print('Running 3/4: BatchBayesOpt posterior_schur vs prior_kernel vs none (4 benches x 3 q x 8 seeds)...')
    batch_diversity_ab = []
    mode_list = list(V8_0A_MANIFEST['batch_div_modes'])
    for bench, evals in V8_0A_MANIFEST['batch_div_benchmarks']:
        for q in V8_0A_MANIFEST['batch_div_qs']:
            by_mode = {m: [] for m in mode_list}
            for si, sd in enumerate(V8_0A_MANIFEST['batch_div_seeds']):
                rot = mode_list[si % len(mode_list):] + mode_list[:si % len(mode_list)]
                for m in rot:
                    by_mode[m].append(run_json([str(opt_bin), 'batch_div', bench, m, str(q), str(evals), str(sd)]))
            modes_out = {}
            for m in mode_list:
                m_runs = by_mode[m]
                modes_out[m] = {
                    'runs': m_runs,
                    'median_score': float(statistics.median([x['score'] for x in m_runs])),
                    'mean_score': float(statistics.mean([x['score'] for x in m_runs])),
                    'median_ms': float(statistics.median([x['elapsed_ms'] for x in m_runs])),
                    'mean_min_norm_dist': float(statistics.mean([x['mean_min_norm_dist'] for x in m_runs])),
                }
            row = {
                'benchmark': bench,
                'evals': evals,
                'q': q,
                'modes': modes_out,
            }
            sr = modes_out['posterior_schur']['runs']
            for cmp_m in ('prior_kernel', 'none'):
                cr = modes_out[cmp_m]['runs']
                row[f'schur_vs_{cmp_m}_wtl'] = [
                    sum(1 for a, b in zip(sr, cr) if a['score'] < b['score']),
                    sum(1 for a, b in zip(sr, cr) if a['score'] == b['score']),
                    sum(1 for a, b in zip(sr, cr) if a['score'] > b['score']),
                ]
            batch_diversity_ab.append(row)

    # 4. ConstrainedBayesOpt mixed-plateau R2-C01 A/B (10 seeds, AB/BA)
    print('Running 4/4: ConstrainedBayesOpt mixed-plateau A/B (10 seeds)...')
    constrained_plateau_ab = []
    for bench, evals in V8_0A_MANIFEST['plateau_cases']:
        runs = []
        for si, sd in enumerate(V8_0A_MANIFEST['plateau_seeds']):
            if si % 2 == 0:
                rb = run_json([str(base_bin), 'plateau', bench, str(evals), str(sd)])
                ro = run_json([str(opt_bin), 'plateau', bench, str(evals), str(sd)])
            else:
                ro = run_json([str(opt_bin), 'plateau', bench, str(evals), str(sd)])
                rb = run_json([str(base_bin), 'plateau', bench, str(evals), str(sd)])
            runs.append({'seed': sd, 'base': rb, 'opt': ro})
        b_ff = [x['base']['first_feasible_eval'] for x in runs if x['base']['feasible']]
        o_ff = [x['opt']['first_feasible_eval'] for x in runs if x['opt']['feasible']]
        constrained_plateau_ab.append({
            'benchmark': bench,
            'evals': evals,
            'runs': runs,
            'base_feasible_count': len(b_ff),
            'opt_feasible_count': len(o_ff),
            'base_median_first_feasible_eval': float(statistics.median(b_ff)) if b_ff else None,
            'opt_median_first_feasible_eval': float(statistics.median(o_ff)) if o_ff else None,
        })

    results = {
        'provenance': prov,
        'gp_micro_ab': gp_micro_ab,
        'engines_ab': engines_ab,
        'batch_diversity_ab': batch_diversity_ab,
        'constrained_plateau_ab': constrained_plateau_ab,
    }
    res_path = REPO / 'benchmarks/v8_0a/results.json'
    res_path.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    md = verify_and_render(REPO, results, verify_git_ref=True)
    rep_path = REPO / 'docs/REPORT-V8-0a.md'
    rep_path.write_text(md, encoding='utf-8')
    print(f'Wrote {res_path} and {rep_path} (verified OK).')


if __name__ == '__main__':
    main()
