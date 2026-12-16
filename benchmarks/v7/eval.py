#!/usr/bin/env python3
"""Reproducible V7 qualification runner: Constrained BO/L-SHADE, Parallel q-Batch BO, and SA-MOEA/D."""
import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(REPO / 'benchmarks/v7'))
from report import (  # noqa: E402
    V7_MANIFEST,
    compute_v7_provenance_maps,
    eval_mo_problem,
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

    flags = ['-std=c++17', '-O3', '-Wall', '-Wextra', '-Wpedantic', '-Werror', '-pthread']
    pre_prov = compute_v7_provenance_maps(REPO)
    cmd = [args.cxx] + flags + ['-I', str(REPO / 'include'), str(REPO / 'benchmarks/v7/qual.cpp'), '-o', str(qual_bin)]
    print('[V7] Compiling qual.cpp:', ' '.join(cmd))
    subprocess.run(cmd, check=True)

    # 1. Constrained Optimization (120 real evals x 5 seeds)
    print('[V7] Running Section 1: Constrained optimization (4 benchmarks x 3 solvers x 5 seeds)...')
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
            constrained_rows.append({
                'benchmark': bm,
                'solver': solver,
                'work': V7_MANIFEST['constrained_work'],
                'runs': runs,
                'feasible_runs': len(feas_scores),
                'feasible_mean_score': float(statistics.mean(feas_scores)) if feas_scores else None,
                'feasible_median_score': float(statistics.median(feas_scores)) if feas_scores else None,
                'feasible_best_score': float(min(feas_scores)) if feas_scores else None,
                'mean_feasible_evals': float(statistics.mean(r['feasible_evaluations'] for r in runs)),
                'mean_wall_ms': float(statistics.mean(r['wall_ms'] for r in runs)),
            })

    # 2a. Parallel q-Batch BO Wall-Clock Speedup + Bit-Exact Thread Parity (interleaved per seed)
    print('[V7] Running Section 2a: Parallel q-Batch BO wall-clock speedup & bit-exact thread parity...')
    speedup_cfg = V7_MANIFEST['batch_speedup_configs']  # list of (q, threads)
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
    batch_speedup_rows = []
    for q, threads in speedup_cfg:
        runs = speedup_by_cfg[(q, threads)]
        walls = [r['wall_ms'] for r in runs]
        med_w = float(statistics.median(walls))
        batch_speedup_rows.append({
            'q': q,
            'threads': threads,
            'evals': V7_MANIFEST['batch_speedup_evals'],
            'cost_ms': V7_MANIFEST['batch_speedup_cost_ms'],
            'runs': runs,
            'median_wall_ms': med_w,
            'iqr_wall_ms': float(iqr(walls)),
            'speedup_vs_q1': float(q1_med / med_w),
            'mean_best_score': float(statistics.mean(r['best_score'] for r in runs)),
        })

    # Verify bit-exact parity between (q=4, t=1) and (q=4, t=4)
    parity_checks = []
    for r1, r4 in zip(speedup_by_cfg[(4, 1)], speedup_by_cfg[(4, 4)]):
        exact = (
            r1['seed'] == r4['seed']
            and r1['best_score'] == r4['best_score']
            and r1['best_x'] == r4['best_x']
            and r1['evaluations'] == r4['evaluations']
            and r1['batches_completed'] == r4['batches_completed']
            and r1['surrogate_queries'] == r4['surrogate_queries']
        )
        if not exact:
            raise RuntimeError(f'Bit-exact thread parity failed for seed {r1["seed"]}!')
        parity_checks.append({'seed': r1['seed'], 'q': 4, 'bit_exact_t1_vs_t4': True})

    # 2b. Batch Sample Efficiency across q in {1, 2, 4, 8}
    print('[V7] Running Section 2b: Batch BO sample efficiency (4 benchmarks x 4 batch sizes x 5 seeds)...')
    batch_eff_rows = []
    for bm in V7_MANIFEST['batch_eff_benchmarks']:
        for q in V7_MANIFEST['batch_eff_qs']:
            runs = []
            for seed in V7_MANIFEST['batch_eff_seeds']:
                runs.append(run_qual(qual_bin, [
                    '--mode', 'batch-eff', '--benchmark', bm, '--q', str(q),
                    '--evals', str(V7_MANIFEST['batch_eff_evals']), '--seed', str(seed),
                ]))
            scores = [r['best_score'] for r in runs]
            batch_eff_rows.append({
                'benchmark': bm,
                'q': q,
                'evals': V7_MANIFEST['batch_eff_evals'],
                'runs': runs,
                'mean_score': float(statistics.mean(scores)),
                'median_score': float(statistics.median(scores)),
                'best_score': float(min(scores)),
                'mean_wall_ms': float(statistics.mean(r['wall_ms'] for r in runs)),
            })

    # 3. Surrogate-Assisted Multi-Objective (SA-MOEA/D vs MOEA/D vs Random)
    print('[V7] Running Section 3: SA-MOEA/D vs MOEA/D vs Random (4 benchmarks x 2 budgets x 3 solvers x 5 seeds)...')
    samo_rows = []
    for bm in V7_MANIFEST['samo_benchmarks']:
        ref_pt = tuple(V7_MANIFEST['samo_ref_points'][bm])
        tf = true_pareto_front(bm, 200)
        for ev in V7_MANIFEST['samo_evals']:
            for solver in V7_MANIFEST['samo_solvers']:
                runs = []
                for seed in V7_MANIFEST['samo_seeds']:
                    r = run_qual(qual_bin, [
                        '--mode', 'samo', '--benchmark', bm, '--solver', solver,
                        '--evals', str(ev), '--seed', str(seed),
                    ])
                    pts = [tuple(f) for f in r['pareto_f']]
                    r['hv'] = float(hv2d(pts, ref_pt[0], ref_pt[1]))
                    r['igd_plus'] = float(igd_plus(pts, tf))
                    r['pareto_size'] = len(pts)
                    runs.append(r)
                hvs = [r['hv'] for r in runs]
                igds = [r['igd_plus'] for r in runs]
                samo_rows.append({
                    'benchmark': bm,
                    'evals': ev,
                    'solver': solver,
                    'ref_point': list(ref_pt),
                    'runs': runs,
                    'mean_hv': float(statistics.mean(hvs)),
                    'median_hv': float(statistics.median(hvs)),
                    'mean_igd_plus': float(statistics.mean(igds)),
                    'median_igd_plus': float(statistics.median(igds)),
                    'mean_wall_ms': float(statistics.mean(r['wall_ms'] for r in runs)),
                })

    prov = compute_v7_provenance_maps(REPO)
    if prov != pre_prov:
        raise RuntimeError('V7 source files mutated during benchmark execution!')
    prov['binary_sha256'] = sha256_file(qual_bin)
    prov['compile_flags'] = ' '.join(flags)
    prov['compiler'] = args.cxx
    prov['platform'] = f'{platform.system()} {platform.machine()}'
    prov['cpu_count'] = os.cpu_count() or 1

    out = {
        'provenance': prov,
        'constrained': constrained_rows,
        'batch_speedup': batch_speedup_rows,
        'batch_thread_parity': parity_checks,
        'batch_efficiency': batch_eff_rows,
        'samo': samo_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + '\n')
    print(f'[V7] Wrote {args.output} ({args.output.stat().st_size} bytes).')


if __name__ == '__main__':
    main()
