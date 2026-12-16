#!/usr/bin/env python3
"""Reproducible V6.2 A/B qualification harness (exact V6.1 36c276e vs V6.2 HEAD)."""
import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'benchmarks/v6_2'))
from report import V6_2_MANIFEST, compute_v6_2_provenance_maps, iqr, verify_and_render  # noqa: E402


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_json(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--base-include', type=Path, required=True, help='Path to V6.1 include/ directory')
    p.add_argument('--base-sha', type=str, required=True, help='Exact 40-hex Git SHA of V6.1 baseline')
    p.add_argument('--work-dir', type=Path, required=True, help='Scratch directory for compiled qual binaries')
    p.add_argument('--cxx', type=str, default='clang++')
    args = p.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    cflags = ['-std=c++17', '-O3', '-DNDEBUG', '-Wall', '-Wextra', '-Wpedantic', '-Werror']
    qual_src = REPO / 'benchmarks/v6_2/qual.cpp'
    base_bin = args.work_dir / 'qual_v61'
    opt_bin = args.work_dir / 'qual_v62'

    subprocess.run([args.cxx, *cflags, f'-I{args.base_include}', str(qual_src), '-o', str(base_bin), '-pthread'], check=True)
    subprocess.run([args.cxx, *cflags, f'-I{REPO / "include"}', '-DV62_OPT', str(qual_src), '-o', str(opt_bin), '-pthread'], check=True)

    comp = subprocess.run([args.cxx, '--version'], capture_output=True, text=True, check=True).stdout.splitlines()[0].strip()
    base_hdrs = {
        f'include/{p.relative_to(args.base_include).as_posix()}': sha256_file(p)
        for p in sorted(args.base_include.rglob('*.hpp'))
    }
    base_hdrs_dig = hashlib.sha256('\n'.join(f'{k}:{v}' for k, v in sorted(base_hdrs.items())).encode()).hexdigest()
    prov_maps = compute_v6_2_provenance_maps(REPO)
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

    # 1. TSP build multi-rep truly per-rep AB/BA interleaved + diagnostics (R2-E01)
    print('Running 1/7: TSP build multi-rep per-rep AB/BA...')
    tsp_build_ab = []
    for dist, n, reps in V6_2_MANIFEST['tsp_build_cases']:
        base_reps_ms, opt_reps_ms = [], []
        last_rb, last_ro = None, None
        for rep in range(reps):
            if rep % 2 == 0:
                last_rb = run_json([str(base_bin), 'tsp_build', dist, str(n), '1'])
                last_ro = run_json([str(opt_bin), 'tsp_build', dist, str(n), '1'])
            else:
                last_ro = run_json([str(opt_bin), 'tsp_build', dist, str(n), '1'])
                last_rb = run_json([str(base_bin), 'tsp_build', dist, str(n), '1'])
            base_reps_ms.extend(last_rb['reps_ms'])
            opt_reps_ms.extend(last_ro['reps_ms'])
        bm = float(statistics.median(base_reps_ms))
        om = float(statistics.median(opt_reps_ms))
        diag = {k: v for k, v in last_ro.items() if k not in ('distribution', 'n', 'reps_ms')}
        tsp_build_ab.append({
            'distribution': dist,
            'n': n,
            'reps': reps,
            'interleaving': 'per_rep_ab_ba',
            'base_builder': last_rb['builder'],
            'base_reps_ms': base_reps_ms,
            'opt_reps_ms': opt_reps_ms,
            'base_median_ms': bm,
            'opt_median_ms': om,
            'base_iqr_ms': iqr(base_reps_ms),
            'opt_iqr_ms': iqr(opt_reps_ms),
            'speedup_median': bm / om,
            'opt_diagnostics': diag,
        })

    # 2. TSP fixed-work cross-version equivalence
    print('Running 2/7: TSP fixed-work equivalence...')
    tsp_fixed_work = []
    for dist, n, work, seed, expect_exact in V6_2_MANIFEST['tsp_fixed_work_cases']:
        rb = run_json([str(base_bin), 'tsp_fixed', dist, str(n), str(work), str(seed)])
        ro = run_json([str(opt_bin), 'tsp_fixed', dist, str(n), str(work), str(seed)])
        exact = (
            rb['best_length'] == ro['best_length']
            and rb['tour_fp'] == ro['tour_fp']
            and rb['step_fp'] == ro['step_fp']
            and rb['nb_fp'] == ro['nb_fp']
            and rb['children'] == ro['children']
            and rb['accepted'] == ro['accepted']
            and rb['improvements'] == ro['improvements']
            and rb['work_done'] == ro['work_done']
        )
        tsp_fixed_work.append({
            'distribution': dist,
            'n': n,
            'work': work,
            'seed': seed,
            'expect_bit_exact_trajectory': expect_exact,
            'trajectory_bit_exact': exact,
            'base': rb,
            'opt': ro,
        })

    # 3. TSP timed search vs E2E at N=15,000
    print('Running 3/7: TSP timed search & E2E (15k)...')
    tsp_timed_search, tsp_timed_e2e = [], []
    for e2e_flag, target_list in ((0, tsp_timed_search), (1, tsp_timed_e2e)):
        for dist in V6_2_MANIFEST['tsp_timed_dists']:
            runs = []
            for si, sd in enumerate(V6_2_MANIFEST['tsp_timed_seeds']):
                args_t = ['tsp_timed', dist, str(V6_2_MANIFEST['tsp_timed_n']),
                          str(V6_2_MANIFEST['tsp_timed_seconds']), str(sd), str(e2e_flag)]
                if si % 2 == 0:
                    rb = run_json([str(base_bin), *args_t])
                    ro = run_json([str(opt_bin), *args_t])
                else:
                    ro = run_json([str(opt_bin), *args_t])
                    rb = run_json([str(base_bin), *args_t])
                runs.append({'seed': sd, 'base': rb, 'opt': ro})
            row = {
                'distribution': dist,
                'n': V6_2_MANIFEST['tsp_timed_n'],
                'seconds': V6_2_MANIFEST['tsp_timed_seconds'],
                'runs': runs,
            }
            for side in ('base', 'opt'):
                ovs = [x[side]['overshoot_ms'] for x in runs]
                lens = [x[side]['best_length'] for x in runs]
                row[f'{side}_mean_overshoot_ms'] = float(statistics.mean(ovs))
                row[f'{side}_max_overshoot_ms'] = float(max(ovs))
                row[f'{side}_mean_length'] = float(statistics.mean(lens))
            target_list.append(row)

    # 4. Surrogate direct timed A/B (alternating AB/BA per seed)
    print('Running 4/7: Surrogate direct timed A/B...')
    surrogate_timed_ab = []
    for bench in V6_2_MANIFEST['surrogate_benchmarks']:
        for cost_us in V6_2_MANIFEST['surrogate_costs_us']:
            for solver in V6_2_MANIFEST['surrogate_solvers']:
                runs = []
                for si, sd in enumerate(V6_2_MANIFEST['surrogate_seeds']):
                    args_s = ['surrogate_timed', bench, solver, str(cost_us), str(sd)]
                    if si % 2 == 0:
                        rb = run_json([str(base_bin), *args_s])
                        ro = run_json([str(opt_bin), *args_s])
                    else:
                        ro = run_json([str(opt_bin), *args_s])
                        rb = run_json([str(base_bin), *args_s])
                    runs.append({'seed': sd, 'base': rb, 'opt': ro})
                row = {'benchmark': bench, 'cost_us': cost_us, 'solver': solver, 'runs': runs}
                for side in ('base', 'opt'):
                    ovs = [x[side]['overshoot_ms'] for x in runs]
                    scs = [x[side]['score'] for x in runs if x[side]['has_incumbent']]
                    aft = [x[side]['started_after_deadline'] for x in runs]
                    row[f'{side}_mean_overshoot_ms'] = float(statistics.mean(ovs))
                    row[f'{side}_median_overshoot_ms'] = float(statistics.median(ovs))
                    row[f'{side}_max_overshoot_ms'] = float(max(ovs))
                    row[f'{side}_mean_score'] = float(statistics.mean(scs)) if scs else None
                    row[f'{side}_total_started_after_deadline'] = int(sum(aft))
                pdiffs = [x['opt']['score'] - x['base']['score'] for x in runs if x['opt']['has_incumbent'] and x['base']['has_incumbent']]
                row['paired_score_diff_mean'] = float(statistics.mean(pdiffs)) if pdiffs else None
                surrogate_timed_ab.append(row)

    # 5. Bimodal intra-loop fast-to-slow A/B (A01)
    print('Running 5/7: Bimodal fast-to-slow A/B (A01)...')
    bimodal_ab = []
    for solver in V6_2_MANIFEST['bimodal_solvers']:
        runs = []
        for si, sd in enumerate(V6_2_MANIFEST['bimodal_seeds']):
            if si % 2 == 0:
                rb = run_json([str(base_bin), 'bimodal', solver, str(sd)])
                ro = run_json([str(opt_bin), 'bimodal', solver, str(sd)])
            else:
                ro = run_json([str(opt_bin), 'bimodal', solver, str(sd)])
                rb = run_json([str(base_bin), 'bimodal', solver, str(sd)])
            runs.append({'seed': sd, 'base': rb, 'opt': ro})
        row = {'solver': solver, 'runs': runs}
        for side in ('base', 'opt'):
            ovs = [x[side]['overshoot_ms'] for x in runs]
            aft = [x[side]['started_after_deadline'] for x in runs]
            row[f'{side}_mean_overshoot_ms'] = float(statistics.mean(ovs))
            row[f'{side}_max_overshoot_ms'] = float(max(ovs))
            row[f'{side}_total_started_after_deadline'] = int(sum(aft))
        bimodal_ab.append(row)

    # 6. Interruptible GP fit(&budget) (A02a)
    print('Running 6/7: Interruptible GP fit(&budget) (A02a)...')
    gp_abort = run_json([str(opt_bin), 'gp_abort'])

    # 7. Workspace validator overhead A/B (F04) in alternating AB/BA per rep
    print('Running 7/7: Workspace validator overhead A/B (F04)...')
    vb = {k: [] for k in V6_2_MANIFEST['validator_kernels']}
    vo = {k: [] for k in V6_2_MANIFEST['validator_kernels']}
    for rep in range(V6_2_MANIFEST['validator_reps']):
        if rep % 2 == 0:
            rb = run_json([str(base_bin), 'validator_overhead', '1'])
            ro = run_json([str(opt_bin), 'validator_overhead', '1'])
        else:
            ro = run_json([str(opt_bin), 'validator_overhead', '1'])
            rb = run_json([str(base_bin), 'validator_overhead', '1'])
        for k in V6_2_MANIFEST['validator_kernels']:
            vb[k].extend(rb[k])
            vo[k].extend(ro[k])
    validator_overhead_ab = []
    for k in V6_2_MANIFEST['validator_kernels']:
        bm = float(statistics.median(vb[k]))
        om = float(statistics.median(vo[k]))
        validator_overhead_ab.append({
            'kernel': k,
            'base_reps_ns': vb[k],
            'opt_reps_ns': vo[k],
            'base_median_ns': bm,
            'opt_median_ns': om,
            'overhead_ratio': om / bm,
        })

    results = {
        'provenance': prov,
        'tsp_build_ab': tsp_build_ab,
        'tsp_fixed_work': tsp_fixed_work,
        'tsp_timed_search': tsp_timed_search,
        'tsp_timed_e2e': tsp_timed_e2e,
        'surrogate_timed_ab': surrogate_timed_ab,
        'bimodal_ab': bimodal_ab,
        'gp_abort': gp_abort,
        'validator_overhead_ab': validator_overhead_ab,
    }
    out_path = REPO / 'benchmarks/v6_2/results.json'
    out_path.write_text(json.dumps(results, indent=2) + '\n')
    print(f'Wrote {out_path} successfully.')
    verify_and_render(REPO, check_only=False)
    print('Generated docs/REPORT-V6-2.md successfully.')


if __name__ == '__main__':
    main()
