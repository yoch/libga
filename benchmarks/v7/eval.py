#!/usr/bin/env python3
"""Reproducible V7 qualification runner (Round 1 hardened): Constrained ablations, Constant-q Batch BO, SA-MOEA/D ablations & timed break-even."""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'benchmarks/v7'))
from report import (  # noqa: E402
    V7_MANIFEST,
    compute_v7_provenance_maps,
    hv2d,
    igd_plus,
    iqr,
    sha256_file,
    true_pareto_front,
)


def run_qual(binary: Path, args: List[str]) -> Dict[str, Any]:
    r = subprocess.run([str(binary)] + args, capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--build-dir', type=Path, required=True)
    ap.add_argument('--cxx', type=str, default='clang++')
    ap.add_argument('--output', type=Path, default=REPO / 'benchmarks/v7/results.json')
    args = ap.parse_args()

    build_dir = args.build_dir.resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    qual_bin = build_dir / 'v7_qual'

    flags = V7_MANIFEST['compile_flags'].split()
    pre_prov = compute_v7_provenance_maps(REPO)
    cmd = [args.cxx] + flags + ['-I', str(REPO / 'include'), str(REPO / 'benchmarks/v7/qual.cpp'), '-o', str(qual_bin)]
    print('[V7] Compiling qual.cpp:', ' '.join(cmd))
    subprocess.run(cmd, check=True)
    ver_line = subprocess.run([args.cxx, '--version'], capture_output=True, text=True, check=True).stdout.splitlines()[0].strip()

    # 1. Constrained Optimization (4 benchmarks x 7 solvers incl. bilog ablation, 3 penalty scales & random-feas x 5 seeds)
    print('[V7] Running Section 1: Constrained optimization (4 benchmarks x 7 solvers x 5 seeds)...')
    constrained_rows = []
    for bm in V7_MANIFEST['constrained_benchmarks']:
        for solver in V7_MANIFEST['constrained_solvers']:
            runs = []
            for seed in V7_MANIFEST['constrained_seeds']:
                runs.append(run_qual(qual_bin, [
                    '--mode', 'constrained', '--benchmark', bm, '--solver', solver,
                    '--work', str(V7_MANIFEST['constrained_work']), '--seed', str(seed),
                ]))
            feas_scores = [r['best_score'] for r in runs if r['feasible']]
            first_fs = [r['first_feasible_eval'] for r in runs if r['first_feasible_eval'] is not None]
            infeas_viols = [r['sum_violation'] for r in runs if not r['feasible']]
            constrained_rows.append({
                'benchmark': bm,
                'solver': solver,
                'work': V7_MANIFEST['constrained_work'],
                'runs': runs,
                'feasible_runs': len(feas_scores),
                'feasible_mean_score': float(statistics.mean(feas_scores)) if feas_scores else None,
                'feasible_median_score': float(statistics.median(feas_scores)) if feas_scores else None,
                'feasible_best_score': float(min(feas_scores)) if feas_scores else None,
                'mean_first_feasible_eval': float(statistics.mean(first_fs)) if first_fs else None,
                'infeasible_min_violation': float(min(infeas_viols)) if infeas_viols else None,
                'mean_feasible_evals': float(statistics.mean(r['feasible_evaluations'] for r in runs)),
                'mean_wall_ms': float(statistics.mean(r['wall_ms'] for r in runs)),
            })

    # 2a. Parallel q-Batch BO Constant-q Speedup + Ordered Multiset Parity (D05, G02, G03)
    print('[V7] Running Section 2a: Constant-q parallel speedup & multiset trajectory parity...')
    speedup_cfg = V7_MANIFEST['batch_speedup_configs']
    speedup_by_cfg: Dict[Tuple[int, int], List[Dict[str, Any]]] = {tuple(c): [] for c in speedup_cfg}
    for idx, seed in enumerate(V7_MANIFEST['batch_speedup_seeds']):
        order = list(speedup_cfg) if (idx % 2 == 0) else list(reversed(speedup_cfg))
        for q, threads in order:
            r = run_qual(qual_bin, [
                '--mode', 'batch-speedup', '--q', str(q), '--threads', str(threads),
                '--evals', str(V7_MANIFEST['batch_speedup_evals']),
                '--cost-ms', str(V7_MANIFEST['batch_speedup_cost_ms']),
                '--seed', str(seed),
            ])
            speedup_by_cfg[(q, threads)].append(r)

    q1_med = float(statistics.median(r['wall_ms'] for r in speedup_by_cfg[(1, 1)]))
    q_base_med = {q: float(statistics.median(r['wall_ms'] for r in speedup_by_cfg[(q, 1)])) for q in (1, 2, 4, 8)}
    batch_speedup_rows = []
    for q, threads in speedup_cfg:
        runs = speedup_by_cfg[(q, threads)]
        walls = [r['wall_ms'] for r in runs]
        med_w = float(statistics.median(walls))
        sp_same = float(q_base_med[q] / med_w)
        batch_speedup_rows.append({
            'q': q,
            'threads': threads,
            'evals': V7_MANIFEST['batch_speedup_evals'],
            'cost_ms': V7_MANIFEST['batch_speedup_cost_ms'],
            'runs': runs,
            'median_wall_ms': med_w,
            'iqr_wall_ms': float(iqr(walls)),
            'speedup_same_q': sp_same,
            'parallel_efficiency': float(sp_same / float(threads)),
            'speedup_vs_q1': float(q1_med / med_w),
            'mean_best_score': float(statistics.mean(r['best_score'] for r in runs)),
        })

    # Verify bit-exact parity (including exact evaluated-point multiset eval_set_fp!) at every constant q > 1
    parity_checks = []
    for q, threads in speedup_cfg:
        if threads == 1:
            continue
        for r1, rt in zip(speedup_by_cfg[(q, 1)], speedup_by_cfg[(q, threads)]):
            exact = (
                r1['seed'] == rt['seed']
                and r1['best_score'] == rt['best_score']
                and r1['best_x'] == rt['best_x']
                and r1['evaluations'] == rt['evaluations']
                and r1['real_eval_calls'] == rt['real_eval_calls']
                and r1['batches_completed'] == rt['batches_completed']
                and r1['surrogate_queries'] == rt['surrogate_queries']
                and r1['eval_set_fp'] == rt['eval_set_fp']
            )
            if not exact:
                raise RuntimeError(f'Bit-exact thread parity failed for q={q} t={threads} seed={r1["seed"]}!')
            parity_checks.append({'q': q, 'threads': threads, 'seed': r1['seed'], 'bit_exact_vs_t1': True})

    # 2b. Batch Sample Efficiency + A05 No-Diversity Ablation (q = 1, 2, 4, 4-nodiv, 8)
    print('[V7] Running Section 2b: Batch BO sample efficiency + A05 diversity ablation...')
    batch_eff_rows = []
    for bm in V7_MANIFEST['batch_eff_benchmarks']:
        for label, q, div_pen in V7_MANIFEST['batch_eff_variants']:
            runs = []
            for seed in V7_MANIFEST['batch_eff_seeds']:
                extra = [] if div_pen else ['--no-div']
                runs.append(run_qual(qual_bin, [
                    '--mode', 'batch-eff', '--benchmark', bm, '--q', str(q),
                    '--evals', str(V7_MANIFEST['batch_eff_evals']), '--seed', str(seed),
                ] + extra))
            scores = [r['best_score'] for r in runs]
            batch_eff_rows.append({
                'benchmark': bm,
                'variant': label,
                'q': q,
                'diversity_penalization': div_pen,
                'evals': V7_MANIFEST['batch_eff_evals'],
                'runs': runs,
                'mean_score': float(statistics.mean(scores)),
                'median_score': float(statistics.median(scores)),
                'best_score': float(min(scores)),
                'mean_wall_ms': float(statistics.mean(r['wall_ms'] for r in runs)),
            })

    # 3a. SA-MOEA/D Full Ablation (E01) + Comparable All-Evaluated & Pop-Final Fronts (E02) + Decomposed Timings (F06)
    print('[V7] Running Section 3a: SA-MOEA/D full ablation (5 solvers @ 150 evals, 3 solvers @ 250 evals)...')
    samo_rows = []
    for bm in V7_MANIFEST['samo_benchmarks']:
        ref_pt = tuple(V7_MANIFEST['samo_ref_points'][bm])
        tf200 = true_pareto_front(bm, 200)
        tf2000 = true_pareto_front(bm, 2000)
        for ev, solvers in V7_MANIFEST['samo_schedule']:
            for solver in solvers:
                runs = []
                for seed in V7_MANIFEST['samo_seeds']:
                    r = run_qual(qual_bin, [
                        '--mode', 'samo', '--benchmark', bm, '--solver', solver,
                        '--evals', str(ev), '--seed', str(seed),
                    ])
                    pop_pts = [tuple(f) for f in r['pareto_f']]
                    all_pts = [tuple(f) for f in r['all_pareto']['f']]
                    r['hv'] = float(hv2d(pop_pts, ref_pt[0], ref_pt[1]))
                    r['igd_plus'] = float(igd_plus(pop_pts, tf200))
                    r['pareto_size'] = len(pop_pts)
                    r['all_eval_hv'] = float(hv2d(all_pts, ref_pt[0], ref_pt[1]))
                    r['all_eval_igd_plus'] = float(igd_plus(all_pts, tf200))
                    r['all_eval_igd_plus_2000'] = float(igd_plus(all_pts, tf2000))
                    r['all_pareto_size'] = len(all_pts)
                    runs.append(r)
                samo_rows.append({
                    'benchmark': bm,
                    'evals': ev,
                    'solver': solver,
                    'ref_point': list(ref_pt),
                    'runs': runs,
                    'mean_hv': float(statistics.mean(r['hv'] for r in runs)),
                    'median_hv': float(statistics.median(r['hv'] for r in runs)),
                    'mean_igd_plus': float(statistics.mean(r['igd_plus'] for r in runs)),
                    'median_igd_plus': float(statistics.median(r['igd_plus'] for r in runs)),
                    'mean_all_eval_hv': float(statistics.mean(r['all_eval_hv'] for r in runs)),
                    'mean_all_eval_igd_plus': float(statistics.mean(r['all_eval_igd_plus'] for r in runs)),
                    'mean_all_eval_igd_plus_2000': float(statistics.mean(r['all_eval_igd_plus_2000'] for r in runs)),
                    'mean_build_ms': float(statistics.mean(r['build_ms'] for r in runs)),
                    'mean_search_ms': float(statistics.mean(r['search_ms'] for r in runs)),
                    'mean_eval_ms': float(statistics.mean(r['eval_ms'] for r in runs)),
                    'mean_front_extract_ms': float(statistics.mean(r['front_extract_ms'] for r in runs)),
                    'mean_wall_ms': float(statistics.mean(r['wall_ms'] for r in runs)),
                })

    # 3b. Direct Equal-Wall-Clock SA-MOEA/D Break-Even (F05: T = 150 * cost_us for 100 us, 1 ms, 5 ms)
    print('[V7] Running Section 3b: Equal-wall-clock SA-MOEA/D vs MOEA/D break-even (F05)...')
    samo_timed_rows = []
    for bm in V7_MANIFEST['samo_timed_benchmarks']:
        ref_pt = tuple(V7_MANIFEST['samo_ref_points'][bm])
        tf200 = true_pareto_front(bm, 200)
        for cost_us in V7_MANIFEST['samo_timed_costs_us']:
            seconds = 150.0 * float(cost_us) / 1e6
            for solver in V7_MANIFEST['samo_timed_solvers']:
                runs = []
                for seed in V7_MANIFEST['samo_timed_seeds']:
                    r = run_qual(qual_bin, [
                        '--mode', 'samo-timed', '--benchmark', bm, '--solver', solver,
                        '--evals', '150', '--cost-us', str(cost_us), '--seconds', f'{seconds:.6f}', '--seed', str(seed),
                    ])
                    all_pts = [tuple(f) for f in r['all_pareto']['f']]
                    r['all_eval_hv'] = float(hv2d(all_pts, ref_pt[0], ref_pt[1]))
                    r['all_eval_igd_plus'] = float(igd_plus(all_pts, tf200))
                    r['all_pareto_size'] = len(all_pts)
                    adm_pts = [tuple(f) for f in r['admissible_pareto']['f']]
                    r['admissible_pareto_size'] = len(adm_pts)
                    if r['completed_before_deadline'] > 0 and adm_pts:
                        r['admissible_hv'] = float(hv2d(adm_pts, ref_pt[0], ref_pt[1]))
                        r['admissible_igd_plus'] = float(igd_plus(adm_pts, tf200))
                    else:
                        r['admissible_hv'] = None
                        r['admissible_igd_plus'] = None
                    runs.append(r)
                adm_hvs = [r['admissible_hv'] for r in runs if r['admissible_hv'] is not None]
                adm_igds = [r['admissible_igd_plus'] for r in runs if r['admissible_igd_plus'] is not None]
                samo_timed_rows.append({
                    'benchmark': bm,
                    'cost_us': cost_us,
                    'seconds': seconds,
                    'solver': solver,
                    'ref_point': list(ref_pt),
                    'runs': runs,
                    'admissible_runs': len(adm_hvs),
                    'mean_completed_before_deadline': float(statistics.mean(r['completed_before_deadline'] for r in runs)),
                    'total_started_after_deadline': int(sum(r['started_after_deadline'] for r in runs)),
                    'mean_evaluations': float(statistics.mean(r['evaluations'] for r in runs)),
                    'mean_admissible_hv': float(statistics.mean(adm_hvs)) if adm_hvs else None,
                    'mean_admissible_igd_plus': float(statistics.mean(adm_igds)) if adm_igds else None,
                    'mean_all_eval_hv': float(statistics.mean(r['all_eval_hv'] for r in runs)),
                    'mean_all_eval_igd_plus': float(statistics.mean(r['all_eval_igd_plus'] for r in runs)),
                    'mean_overshoot_ms': float(statistics.mean(r['overshoot_ms'] for r in runs)),
                    'max_overshoot_ms': float(max(r['overshoot_ms'] for r in runs)),
                })

    # 3c. Many-Objective M = 3 (dtlz2_3obj, 10D, 3 objectives, exact 3D IGD+, E04)
    print('[V7] Running Section 3c: 3-objective DTLZ2 qualification (E04)...')
    tf3 = true_pareto_front('dtlz2_3obj', 210)
    samo_3obj_rows = []
    for solver in V7_MANIFEST['samo_3obj_solvers']:
        runs = []
        for seed in V7_MANIFEST['samo_seeds']:
            r = run_qual(qual_bin, [
                '--mode', 'samo', '--benchmark', 'dtlz2_3obj', '--solver', solver,
                '--evals', str(V7_MANIFEST['samo_3obj_evals']), '--seed', str(seed),
            ])
            pop_pts = [tuple(f) for f in r['pareto_f']]
            all_pts = [tuple(f) for f in r['all_pareto']['f']]
            r['igd_plus'] = float(igd_plus(pop_pts, tf3))
            r['all_eval_igd_plus'] = float(igd_plus(all_pts, tf3))
            r['pareto_size'] = len(pop_pts)
            r['all_pareto_size'] = len(all_pts)
            runs.append(r)
        samo_3obj_rows.append({
            'benchmark': 'dtlz2_3obj',
            'm_obj': 3,
            'evals': V7_MANIFEST['samo_3obj_evals'],
            'solver': solver,
            'runs': runs,
            'mean_igd_plus': float(statistics.mean(r['igd_plus'] for r in runs)),
            'mean_all_eval_igd_plus': float(statistics.mean(r['all_eval_igd_plus'] for r in runs)),
            'mean_wall_ms': float(statistics.mean(r['wall_ms'] for r in runs)),
        })

    prov = compute_v7_provenance_maps(REPO)
    if prov != pre_prov:
        raise RuntimeError('V7 source files mutated during benchmark execution!')
    prov['binary_sha256'] = sha256_file(qual_bin)
    prov['compile_flags'] = V7_MANIFEST['compile_flags']
    prov['compiler'] = args.cxx
    prov['compiler_version'] = ver_line
    prov['platform'] = f'{platform.system()} {platform.machine()}'
    prov['cpu_count'] = os.cpu_count() or 1

    out = {
        'provenance': prov,
        'constrained': constrained_rows,
        'batch_speedup': batch_speedup_rows,
        'batch_thread_parity': parity_checks,
        'batch_efficiency': batch_eff_rows,
        'samo': samo_rows,
        'samo_timed': samo_timed_rows,
        'samo_3obj': samo_3obj_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + '\n')
    print(f'[V7] Wrote {args.output} ({args.output.stat().st_size} bytes).')


if __name__ == '__main__':
    main()
