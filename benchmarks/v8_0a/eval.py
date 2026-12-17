#!/usr/bin/env python3
"""Reproducible V8.0a causal & paired A/B qualification harness (exact V7.0.0 e8c2788 vs V8.0a HEAD)."""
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
from report import (  # noqa: E402
    V8_0A_MANIFEST,
    compare_probe_series,
    compute_paired_bootstrap_stats,
    compute_v8_0a_provenance_maps,
    verify_and_render,
)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_json(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def detect_cpu_brand() -> str:
    try:
        if sys.platform == 'darwin':
            s = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True, check=True).stdout.strip()
            if s:
                return s
        else:
            for line in Path('/proc/cpuinfo').read_text(encoding='utf-8', errors='ignore').splitlines():
                if 'model name' in line and ':' in line:
                    return line.split(':', 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or 'unknown'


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
    sysinfo = run_json([str(opt_bin), 'sysinfo'])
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
        'cpu_brand': detect_cpu_brand(),
        'compiler': comp,
        'compiler_macro_version': sysinfo['compiler_version'],
        'simd_macros': sysinfo['simd_macros'],
        'compile_flags': ' '.join(cflags),
        'binaries_sha256': {
            'base_qual': sha256_file(base_bin),
            'opt_qual': sha256_file(opt_bin),
        },
        **prov_maps,
    }

    # 1. Six-way GP causal ablation + isotropic control (A04, F04)
    print('Running 1/8: Six-way GP causal ablation + isotropic control (M=64..512)...', flush=True)
    gp_ablation = []
    var_list = list(V8_0A_MANIFEST['gp_ablation_variants'])
    for m, d, reps in V8_0A_MANIFEST['gp_ablation_cases']:
        by_var = {v: [] for v in var_list}
        for rep in range(reps):
            seed = 8000 + m + rep
            rot = var_list[rep % len(var_list):] + var_list[:rep % len(var_list)]
            for v in rot:
                b_exe = base_bin if v.startswith('v7_') else opt_bin
                by_var[v].append(run_json([str(b_exe), 'gp_ablation', v, str(m), str(d), str(seed)]))
        var_out = {}
        for v in var_list:
            recs = by_var[v]
            var_out[v] = {
                'reps': recs,
                'fit_16_median_ms': float(statistics.median(r['fit_16_ms'] for r in recs)),
                'pred_16x256_median_ms': float(statistics.median(r['pred_16x256_ms'] for r in recs)),
                'total_median_ms': float(statistics.median(r['total_ms'] for r in recs)),
            }
        # R2-B02: compute multi-stage per-probe numerical parity across mathematically equivalent pairs
        probe_parity = {}
        for va, vb in (
            ('v7_hist', 'v8_compat'), ('v7_hist', 'v8_simd_only'),
            ('v8_ard_full_ctrl', 'v8_inc_scalar'), ('v8_ard_full_ctrl', 'v8_full'),
            ('v7_iso', 'v8_iso_inc'),
        ):
            max_mu = 0.0
            max_var = 0.0
            max_rel = 0.0
            max_ulp = 0
            all_bit_eq = True
            for ra, rb in zip(by_var[va], by_var[vb]):
                ma = [float(x) for x in ra['probe_mid_mu']] + [float(x) for x in ra['probe_fin_mu']]
                va_v = [float(x) for x in ra['probe_mid_var']] + [float(x) for x in ra['probe_fin_var']]
                mb = [float(x) for x in rb['probe_mid_mu']] + [float(x) for x in rb['probe_fin_mu']]
                vb_v = [float(x) for x in rb['probe_mid_var']] + [float(x) for x in rb['probe_fin_var']]
                cmp = compare_probe_series(ma, va_v, mb, vb_v)
                max_mu = max(max_mu, cmp['max_abs_mu_diff'])
                max_var = max(max_var, cmp['max_abs_var_diff'])
                max_rel = max(max_rel, cmp['max_rel_diff'])
                max_ulp = max(max_ulp, cmp['max_ulp_diff'])
                if ra['probe_bit_digest'] != rb['probe_bit_digest']:
                    all_bit_eq = False
            probe_parity[f'{va}__vs__{vb}'] = {
                'max_abs_mu_diff': max_mu,
                'max_abs_var_diff': max_var,
                'max_rel_diff': max_rel,
                'max_ulp_diff': max_ulp,
                'bit_exact': all_bit_eq,
            }
        gp_ablation.append({'m': m, 'd': d, 'reps': reps, 'variants': var_out, 'probe_parity': probe_parity})

    # 2. Tile-width sweep & memory footprint (C05)
    print('Running 2/8: SIMD tile-width sweep (B=1..16) & buffer memory footprint...', flush=True)
    tile_sweep = []
    scalar_med = None
    for tw in V8_0A_MANIFEST['tile_sweep_widths']:
        recs = [
            run_json([str(opt_bin), 'tile_sweep', str(V8_0A_MANIFEST['tile_sweep_m']),
                      str(V8_0A_MANIFEST['tile_sweep_d']), str(tw), str(8050 + rep)])
            for rep in range(V8_0A_MANIFEST['tile_sweep_reps'])
        ]
        med = float(statistics.median(r['pred_16x256_ms'] for r in recs))
        if scalar_med is None:
            scalar_med = med
        tile_sweep.append({
            'tile_w': tw,
            'reps': recs,
            'median_ms': med,
            'speedup_vs_scalar': scalar_med / med,
        })
    mem_footprint = run_json([str(opt_bin), 'mem_footprint'])

    # 3. All 6 surrogate engines paired A/B with decomposed timings & witnesses (F01, F02, F05)
    print('Running 3/8: All 6 surrogate engines paired A/B (5 seeds, decomposed timings + witnesses)...', flush=True)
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
        b_sms = float(statistics.median(x['base']['search_ms'] for x in runs))
        o_sms = float(statistics.median(x['opt']['search_ms'] for x in runs))
        b_tms = float(statistics.median(x['base']['total_ms'] for x in runs))
        o_tms = float(statistics.median(x['opt']['total_ms'] for x in runs))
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
            'base_median_search_ms': b_sms,
            'opt_median_search_ms': o_sms,
            'base_median_total_ms': b_tms,
            'opt_median_total_ms': o_tms,
            'search_speedup_median': b_sms / o_sms,
            'total_speedup_median': b_tms / o_tms,
            'base_median_score': float(statistics.median(b_fsc)) if b_fsc else None,
            'opt_median_score': float(statistics.median(o_fsc)) if o_fsc else None,
        })

    # 4. ARD cadence sensitivity sweep (A05)
    print('Running 4/8: ARD cadence sensitivity sweep (anisotropic, curved, multimodal, constrained, eviction)...', flush=True)
    ard_sweep = []
    for eng, bench, evals, ks, seeds in V8_0A_MANIFEST['ard_sweep_cases']:
        by_k = {k: [] for k in ks}
        for si, sd in enumerate(seeds):
            rot = ks[si % len(ks):] + ks[:si % len(ks)]
            for k in rot:
                by_k[k].append(run_json([str(opt_bin), 'ard_sweep', eng, bench, str(k), str(evals), str(sd)]))
        cads = []
        for k in ks:
            k_runs = by_k[k]
            fsc = [x['score'] for x in k_runs if x['feasible']]
            cads.append({
                'ard_refit_interval': k,
                'runs': k_runs,
                'median_score': float(statistics.median(fsc)) if fsc else None,
                'median_search_ms': float(statistics.median(x['search_ms'] for x in k_runs)),
            })
        ard_sweep.append({'engine': eng, 'benchmark': bench, 'evals': evals, 'cadences': cads})

    # 5. Expanded 20-seed Batch diversity study (A01) + 2x3 tie-break ablation (D02)
    print('Running 5/8: 20-seed Batch diversity (q=2,4,8,16) + 2x3 lexicographic LCB tie-break ablation...', flush=True)
    batch_diversity_ab = []
    mode_list = list(V8_0A_MANIFEST['batch_div_modes'])
    for bench, evals in V8_0A_MANIFEST['batch_div_benchmarks']:
        for q in V8_0A_MANIFEST['batch_div_qs']:
            by_mode = {m: [] for m in mode_list}
            for si, sd in enumerate(V8_0A_MANIFEST['batch_div_seeds']):
                rot = mode_list[si % len(mode_list):] + mode_list[:si % len(mode_list)]
                for m in rot:
                    by_mode[m].append(run_json([str(opt_bin), 'batch_div', bench, m, str(q), str(evals), str(sd), '-1']))
            modes_out = {}
            for m in mode_list:
                m_runs = by_mode[m]
                modes_out[m] = {
                    'runs': m_runs,
                    'median_score': float(statistics.median(x['score'] for x in m_runs)),
                    'mean_score': float(statistics.mean(x['score'] for x in m_runs)),
                    'median_search_ms': float(statistics.median(x['search_ms'] for x in m_runs)),
                    'median_selection_ms': float(statistics.median(x['selection_ms'] for x in m_runs)),
                    'mean_min_norm_dist': float(statistics.mean(x['mean_min_norm_dist'] for x in m_runs)),
                }
            sr = modes_out['posterior_schur']['runs']
            pr = modes_out['prior_kernel']['runs']
            row = {
                'benchmark': bench,
                'evals': evals,
                'q': q,
                'modes': modes_out,
                'schur_vs_prior_stats': compute_paired_bootstrap_stats(
                    [float(x['score']) for x in sr],
                    [float(x['score']) for x in pr],
                    f'{bench}:q{q}',
                ),
            }
            for cmp_m in ('prior_kernel', 'none'):
                cr = modes_out[cmp_m]['runs']
                row[f'schur_vs_{cmp_m}_wtl'] = [
                    sum(1 for a, b in zip(sr, cr) if a['score'] < b['score']),
                    sum(1 for a, b in zip(sr, cr) if a['score'] == b['score']),
                    sum(1 for a, b in zip(sr, cr) if a['score'] > b['score']),
                ]
            batch_diversity_ab.append(row)

    batch_tiebreak_ablation = []
    for bench, evals in V8_0A_MANIFEST['batch_tiebreak_benchmarks']:
        for q in V8_0A_MANIFEST['batch_tiebreak_qs']:
            cells = {}
            for m in mode_list:
                for tb in (0, 1):
                    c_runs = [
                        run_json([str(opt_bin), 'batch_div', bench, m, str(q), str(evals), str(sd), str(tb)])
                        for sd in V8_0A_MANIFEST['batch_tiebreak_seeds']
                    ]
                    cells[f'{m}_tb{tb}'] = {
                        'runs': c_runs,
                        'median_score': float(statistics.median(x['score'] for x in c_runs)),
                    }
            batch_tiebreak_ablation.append({'benchmark': bench, 'evals': evals, 'q': q, 'cells': cells})

    # 6. Constrained mixed-plateau causal ablation (E01) + adversarial cases (E02)
    print('Running 6/8: Constrained mixed-plateau causal ablation + adversarial cases...', flush=True)
    constrained_plateau_ab = []
    for bench, evals in V8_0A_MANIFEST['plateau_cases']:
        runs = []
        for si, sd in enumerate(V8_0A_MANIFEST['plateau_seeds']):
            order = [('base', base_bin, '1'), ('opt_pure', opt_bin, '0'), ('opt_mixed', opt_bin, '1')]
            rot = order[si % 3:] + order[:si % 3]
            rec = {'seed': sd}
            for key, exe, flg in rot:
                rec[key] = run_json([str(exe), 'plateau', bench, str(evals), str(sd), flg])
            runs.append(rec)
        row = {'benchmark': bench, 'evals': evals, 'runs': runs}
        for side in ('base', 'opt_pure', 'opt_mixed'):
            ffs = [x[side]['first_feasible_eval'] for x in runs if x[side]['feasible']]
            row[f'{side}_feasible_count'] = len(ffs)
            row[f'{side}_median_first_feasible_eval'] = float(statistics.median(ffs)) if ffs else None
        constrained_plateau_ab.append(row)

    constrained_plateau_adversarial = []
    for bench, evals in V8_0A_MANIFEST['plateau_adversarial_cases']:
        runs = []
        for si, sd in enumerate(V8_0A_MANIFEST['plateau_seeds']):
            if si % 2 == 0:
                rp = run_json([str(opt_bin), 'plateau', bench, str(evals), str(sd), '0'])
                rm = run_json([str(opt_bin), 'plateau', bench, str(evals), str(sd), '1'])
            else:
                rm = run_json([str(opt_bin), 'plateau', bench, str(evals), str(sd), '1'])
                rp = run_json([str(opt_bin), 'plateau', bench, str(evals), str(sd), '0'])
            runs.append({'seed': sd, 'opt_pure': rp, 'opt_mixed': rm})
        row = {'benchmark': bench, 'evals': evals, 'runs': runs}
        for side in ('opt_pure', 'opt_mixed'):
            ffs = [x[side]['first_feasible_eval'] for x in runs if x[side]['feasible']]
            row[f'{side}_feasible_count'] = len(ffs)
            row[f'{side}_median_first_feasible_eval'] = float(statistics.median(ffs)) if ffs else None
        constrained_plateau_adversarial.append(row)

    # 7. Timed deadline reactivity: cold-refit (A03) + warm-screening & public-limit stress (R2-A01, R2-A03)
    print('Running 7/8: Cold-refit & warm-screening timed reactivity + public-limit stress (M=2048, K=64, M_obj=16, q=256)...', flush=True)
    timed_reactivity_ab = []
    for kind, params, budgets in V8_0A_MANIFEST['timed_react_cases']:
        for param in params:
            for b_ms in budgets:
                runs = []
                for si, sd in enumerate(V8_0A_MANIFEST['timed_react_seeds']):
                    if si % 2 == 0:
                        rb = run_json([str(base_bin), 'timed_react', kind, str(param), str(b_ms), str(sd), 'cold_refit'])
                        ro = run_json([str(opt_bin), 'timed_react', kind, str(param), str(b_ms), str(sd), 'cold_refit'])
                    else:
                        ro = run_json([str(opt_bin), 'timed_react', kind, str(param), str(b_ms), str(sd), 'cold_refit'])
                        rb = run_json([str(base_bin), 'timed_react', kind, str(param), str(b_ms), str(sd), 'cold_refit'])
                    runs.append({'seed': sd, 'base': rb, 'opt': ro})
                timed_reactivity_ab.append({
                    'kind': kind,
                    'param': param,
                    'budget_ms': b_ms,
                    'runs': runs,
                    'base_median_overshoot_ms': float(statistics.median(x['base']['overshoot_ms'] for x in runs)),
                    'base_max_overshoot_ms': float(max(x['base']['overshoot_ms'] for x in runs)),
                    'base_total_started_after_deadline': sum(int(x['base']['started_after_deadline']) for x in runs),
                    'opt_median_overshoot_ms': float(statistics.median(x['opt']['overshoot_ms'] for x in runs)),
                    'opt_max_overshoot_ms': float(max(x['opt']['overshoot_ms'] for x in runs)),
                    'opt_total_started_after_deadline': sum(int(x['opt']['started_after_deadline']) for x in runs),
                })

    timed_reactivity_schur = []
    for q in V8_0A_MANIFEST['timed_react_schur_qs']:
        for b_ms in (1.0, 5.0):
            runs = [
                run_json([str(opt_bin), 'timed_react', 'batch_schur_q', str(q), str(b_ms), str(sd), 'cold_refit'])
                for sd in V8_0A_MANIFEST['timed_react_seeds']
            ]
            timed_reactivity_schur.append({
                'kind': 'batch_schur_q',
                'param': q,
                'budget_ms': b_ms,
                'runs': runs,
                'median_overshoot_ms': float(statistics.median(x['overshoot_ms'] for x in runs)),
                'max_overshoot_ms': float(max(x['overshoot_ms'] for x in runs)),
                'total_started_after_deadline': sum(int(x['started_after_deadline']) for x in runs),
            })

    warm_screening_ab = []
    for kind, param, b_ms in V8_0A_MANIFEST['warm_screen_cases']:
        runs = []
        for si, sd in enumerate(V8_0A_MANIFEST['warm_screen_seeds']):
            if si % 2 == 0:
                rb = run_json([str(base_bin), 'timed_react', kind, str(param), str(b_ms), str(sd), 'warm_screen'])
                ro = run_json([str(opt_bin), 'timed_react', kind, str(param), str(b_ms), str(sd), 'warm_screen'])
            else:
                ro = run_json([str(opt_bin), 'timed_react', kind, str(param), str(b_ms), str(sd), 'warm_screen'])
                rb = run_json([str(base_bin), 'timed_react', kind, str(param), str(b_ms), str(sd), 'warm_screen'])
            runs.append({'seed': sd, 'base': rb, 'opt': ro})
        warm_screening_ab.append({
            'kind': kind,
            'param': param,
            'budget_ms': b_ms,
            'runs': runs,
            'base_median_overshoot_ms': float(statistics.median(x['base']['overshoot_ms'] for x in runs)),
            'base_max_overshoot_ms': float(max(x['base']['overshoot_ms'] for x in runs)),
            'base_total_started_after_deadline': sum(int(x['base']['started_after_deadline']) for x in runs),
            'opt_median_overshoot_ms': float(statistics.median(x['opt']['overshoot_ms'] for x in runs)),
            'opt_max_overshoot_ms': float(max(x['opt']['overshoot_ms'] for x in runs)),
            'opt_total_started_after_deadline': sum(int(x['opt']['started_after_deadline']) for x in runs),
        })

    warm_screening_schur = []
    for q, b_ms in V8_0A_MANIFEST['warm_screen_schur_cases']:
        runs = [
            run_json([str(opt_bin), 'timed_react', 'batch_schur_q', str(q), str(b_ms), str(sd), 'warm_screen'])
            for sd in V8_0A_MANIFEST['warm_screen_seeds']
        ]
        warm_screening_schur.append({
            'kind': 'batch_schur_q',
            'param': q,
            'budget_ms': b_ms,
            'runs': runs,
            'median_overshoot_ms': float(statistics.median(x['overshoot_ms'] for x in runs)),
            'max_overshoot_ms': float(max(x['overshoot_ms'] for x in runs)),
            'total_started_after_deadline': sum(int(x['started_after_deadline']) for x in runs),
        })

    # 8. Equal-wall-clock V7.0.0 vs V8.0a (F06)
    print('Running 8/8: Equal-wall-clock V7.0.0 vs V8.0a (5/15/50 ms x 0/100 us, admissible fronts)...', flush=True)
    equal_wallclock_ab = []
    for eng, bench, direction in V8_0A_MANIFEST['wallclock_cases']:
        for b_ms in V8_0A_MANIFEST['wallclock_budgets_ms']:
            for d_us in V8_0A_MANIFEST['wallclock_delays_us']:
                runs = []
                for si, sd in enumerate(V8_0A_MANIFEST['wallclock_seeds']):
                    if si % 2 == 0:
                        rb = run_json([str(base_bin), 'wallclock', eng, bench, str(b_ms), str(d_us), str(sd)])
                        ro = run_json([str(opt_bin), 'wallclock', eng, bench, str(b_ms), str(d_us), str(sd)])
                    else:
                        ro = run_json([str(opt_bin), 'wallclock', eng, bench, str(b_ms), str(d_us), str(sd)])
                        rb = run_json([str(base_bin), 'wallclock', eng, bench, str(b_ms), str(d_us), str(sd)])
                    runs.append({'seed': sd, 'base': rb, 'opt': ro})
                row = {'engine': eng, 'benchmark': bench, 'direction': direction, 'budget_ms': b_ms, 'delay_us': d_us, 'runs': runs}
                for side in ('base', 'opt'):
                    adm_scs = [float(x[side]['admissible_score']) for x in runs if x[side]['has_admissible'] and x[side]['admissible_feasible']]
                    fin_scs = [float(x[side]['final_score']) for x in runs if x[side]['final_feasible'] and x[side]['final_score'] is not None]
                    row[f'{side}_admissible_feasible_count'] = len(adm_scs)
                    row[f'{side}_median_admissible_score'] = float(statistics.median(adm_scs)) if adm_scs else None
                    row[f'{side}_median_final_score'] = float(statistics.median(fin_scs)) if fin_scs else None
                    row[f'{side}_median_completed_before'] = float(statistics.median(x[side]['completed_before_deadline'] for x in runs))
                    row[f'{side}_total_started_after_deadline'] = sum(int(x[side]['started_after_deadline']) for x in runs)
                    row[f'{side}_max_overshoot_ms'] = float(max(x[side]['overshoot_ms'] for x in runs))
                equal_wallclock_ab.append(row)

    results = {
        'provenance': prov,
        'gp_ablation': gp_ablation,
        'tile_sweep': tile_sweep,
        'mem_footprint': mem_footprint,
        'engines_ab': engines_ab,
        'ard_sweep': ard_sweep,
        'batch_diversity_ab': batch_diversity_ab,
        'batch_tiebreak_ablation': batch_tiebreak_ablation,
        'constrained_plateau_ab': constrained_plateau_ab,
        'constrained_plateau_adversarial': constrained_plateau_adversarial,
        'timed_reactivity_ab': timed_reactivity_ab,
        'timed_reactivity_schur': timed_reactivity_schur,
        'warm_screening_ab': warm_screening_ab,
        'warm_screening_schur': warm_screening_schur,
        'equal_wallclock_ab': equal_wallclock_ab,
    }
    res_path = REPO / 'benchmarks/v8_0a/results.json'
    res_path.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    md = verify_and_render(REPO, results, verify_git_ref=True)
    rep_path = REPO / 'docs/REPORT-V8-0a.md'
    rep_path.write_text(md, encoding='utf-8')
    print(f'Wrote {res_path} and {rep_path} (verified OK).')


if __name__ == '__main__':
    main()
