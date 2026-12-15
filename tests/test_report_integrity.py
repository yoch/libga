#!/usr/bin/env python3
"""Unified mutation test suite verifying both benchmarks/v6/report.py (live) and benchmarks/v4/report.py (--frozen)
catch tampering/staleness even under `python3 -O`."""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def make_sandbox(td: Path) -> Path:
    sb = td / 'repo'
    for rel in ('include', 'codingame', 'benchmarks/data', 'benchmarks/v6', 'benchmarks/v4', 'benchmarks/v3', 'benchmarks/v2', 'docs'):
        shutil.copytree(REPO / rel, sb / rel)
    return sb


def run_v6_check(sb: Path, optimize: bool = True) -> subprocess.CompletedProcess:
    cmd = [sys.executable] + (['-O'] if optimize else []) + [str(sb / 'benchmarks/v6/report.py'), '--repo', str(sb), '--check']
    return subprocess.run(cmd, capture_output=True, text=True)


def run_v4_frozen_check(sb: Path, optimize: bool = True) -> subprocess.CompletedProcess:
    cmd = [sys.executable] + (['-O'] if optimize else []) + [str(sb / 'benchmarks/v4/report.py'), '--repo', str(sb), '--frozen', '--check']
    return subprocess.run(cmd, capture_output=True, text=True)


def main() -> None:
    # Clean baselines MUST pass under both normal python3 and python3 -O
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_sandbox(Path(td_raw))
        for opt in (False, True):
            r6 = run_v6_check(sb, optimize=opt)
            if r6.returncode != 0:
                raise SystemExit(f'Clean V6 baseline failed (optimize={opt}):\n{r6.stderr}')
            r4 = run_v4_frozen_check(sb, optimize=opt)
            if r4.returncode != 0:
                raise SystemExit(f'Clean V4 frozen baseline failed (optimize={opt}):\n{r4.stderr}')

    def expect_rejected(runner, name: str, mutate_fn) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            sb = make_sandbox(Path(td_raw))
            mutate_fn(sb)
            r = runner(sb, optimize=True)
            if r.returncode == 0:
                raise SystemExit(f'MUTATION SURVIVED ({name}): report.py -O failed to reject tampering!')
            if 'ValueError' not in r.stderr:
                raise SystemExit(f'MUTATION ({name}) failed unexpectedly without ValueError:\n{r.stderr}')
            print(f'[KILLED] {name}: {r.stderr.strip().splitlines()[-1]}')

    # === PART 1: 15 V5+V6 LIVE MUTATIONS ===
    # 1. Tampered V5/V6 header on disk
    def mut_v6_header(sb: Path):
        p = sb / 'include/ga/surrogate.hpp'
        p.write_text(p.read_text() + '\n// tampered\n')
    expect_rejected(run_v6_check, 'v6_header_tamper', mut_v6_header)

    # 2. Stale TSP binary SHA in results.json
    def mut_v6_tsp_sha(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['binaries']['tsp'] = '0' * 64
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_stale_tsp_binary_sha', mut_v6_tsp_sha)

    # 3. Stale non-TSP binary SHA in results.json (catches rebase drift in ranking/surrogate/pfsp/vrptw/gcp)
    def mut_v6_non_tsp_sha(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['binaries']['ranking'] = 'f' * 64
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_stale_non_tsp_binary_sha', mut_v6_non_tsp_sha)

    # 4. Tampered corpus file on disk
    def mut_v6_corpus(sb: Path):
        p = sb / 'benchmarks/data/pfsp-50x10.txt'
        p.write_text(p.read_text() + '\n')
    expect_rejected(run_v6_check, 'v6_tampered_corpus_sha', mut_v6_corpus)

    # 5. Altered PFSP aggregate mean inconsistent with raw runs
    def mut_v6_pfsp_mean(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['pfsp'][0]['full_mean'] -= 1.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_altered_pfsp_mean', mut_v6_pfsp_mean)

    # 6. Altered TSP gain_percent inconsistent with raw runs
    def mut_v6_tsp_gain(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['sparse_tsp'][0]['mean_gain_percent'] += 0.5
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_altered_tsp_gain', mut_v6_tsp_gain)

    # 7. Altered VRPTW feasible_runs count
    def mut_v6_vrptw_feas(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['vrptw'][0]['feasible_runs'] = 4
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_altered_vrptw_feasible_count', mut_v6_vrptw_feas)

    # 8. Wrong ranking evaluation count on a single BRKGA run
    def mut_v6_ranking_evals(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['ranking_200evals']['solvers']['brkga']['runs'][0]['evaluations'] = 245
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_wrong_ranking_eval_count', mut_v6_ranking_evals)

    # 9. Dropped individual run in surrogate_150evals
    def mut_v6_dropped_run(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['surrogate_150evals']['benchmarks']['hartmann6']['bo']['runs'].pop()
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_dropped_surrogate_run', mut_v6_dropped_run)

    # 10. Renamed/swapped solver key in ranking_200evals
    def mut_v6_bad_solver_name(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['ranking_200evals']['solvers']['fake_solver'] = d['ranking_200evals']['solvers'].pop('brkga')
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_renamed_ranking_solver', mut_v6_bad_solver_name)

    # 11. NaN value inserted into surrogate results
    def mut_v6_nan(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['surrogate_150evals']['benchmarks']['ackley10']['lshade']['runs'][0]['best_score'] = float('nan')
        p.write_text(json.dumps(d, allow_nan=True))
    expect_rejected(run_v6_check, 'v6_nan_in_surrogate_results', mut_v6_nan)

    # 12. Non-zero loop allocations in validation.json
    def mut_v6_val_allocs(sb: Path):
        p = sb / 'benchmarks/v6/validation.json'
        d = json.loads(p.read_text())
        d['pfsp_check']['loop_allocations'] = 1
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_nonzero_validation_allocs', mut_v6_val_allocs)

    # 13. Stale sanitizers.txt headers_digest
    def mut_v6_san_stale(sb: Path):
        p = sb / 'benchmarks/v6/sanitizers.txt'
        p.write_text(p.read_text().replace('headers_digest: ', 'headers_digest: deadbeef'))
    expect_rejected(run_v6_check, 'v6_stale_sanitizers_digest', mut_v6_san_stale)

    # 14. Missing TSAN section in sanitizers.txt
    def mut_v6_san_tsan(sb: Path):
        p = sb / 'benchmarks/v6/sanitizers.txt'
        p.write_text(p.read_text().split('=== TSAN (-fsanitize=thread) ===')[0])
    expect_rejected(run_v6_check, 'v6_missing_tsan_section', mut_v6_san_tsan)

    # 15. Tampered CodinGame export
    def mut_v6_cg(sb: Path):
        p = sb / 'codingame/travelling_salesman.cpp'
        p.write_text(p.read_text() + '\n// extra\n')
    expect_rejected(run_v6_check, 'v6_tampered_codingame_export', mut_v6_cg)

    # === PART 2: 13 V4 HISTORICAL FROZEN MUTATIONS (H03 / Codex #11) ===
    # 16. Internal V4 provenance headers_digest tampering
    def mut_v4_prov_digest(sb: Path):
        p = sb / 'benchmarks/v4/provenance.json'
        d = json.loads(p.read_text())
        d['headers_sha256']['include/ga/core.hpp'] = '0' * 64
        p.write_text(json.dumps(d))
    expect_rejected(run_v4_frozen_check, 'v4_prov_digest_mismatch', mut_v4_prov_digest)

    # 17. Stale/mismatched binary SHA in TSPLIB meta
    def mut_v4_meta_sha(sb: Path):
        p = sb / 'benchmarks/v4/results/tsplib-0.25s.meta.json'
        d = json.loads(p.read_text())
        d['binaries']['v4'] = '0' * 64
        p.write_text(json.dumps(d))
    expect_rejected(run_v4_frozen_check, 'v4_stale_binary_meta', mut_v4_meta_sha)

    # 18. Tampered gap_percent in TSPLIB jsonl
    def mut_v4_gap(sb: Path):
        p = sb / 'benchmarks/v4/results/tsplib-0.05s.jsonl'
        lines = p.read_text().splitlines()
        row = json.loads(lines[0])
        row['gap_percent'] = row['gap_percent'] + 0.123
        lines[0] = json.dumps(row)
        p.write_text('\n'.join(lines) + '\n')
    expect_rejected(run_v4_frozen_check, 'v4_tampered_gap_percent', mut_v4_gap)

    # 19. Non-zero loop_allocations in final-work-5M.jsonl
    def mut_v4_allocs(sb: Path):
        p = sb / 'benchmarks/v4/results/final-work-5M.jsonl'
        lines = p.read_text().splitlines()
        row = json.loads(lines[0])
        row['loop_allocations'] = 1
        lines[0] = json.dumps(row)
        p.write_text('\n'.join(lines) + '\n')
    expect_rejected(run_v4_frozen_check, 'v4_nonzero_loop_allocations', mut_v4_allocs)

    # 20. Stale V4 sanitizers.txt headers_digest
    def mut_v4_san_stale(sb: Path):
        p = sb / 'benchmarks/v4/sanitizers.txt'
        p.write_text(p.read_text().replace('headers_digest: ', 'headers_digest: deadbeef'))
    expect_rejected(run_v4_frozen_check, 'v4_stale_sanitizers_digest', mut_v4_san_stale)

    # 21. Missing TSAN section in V4 sanitizers.txt
    def mut_v4_san_no_tsan(sb: Path):
        p = sb / 'benchmarks/v4/sanitizers.txt'
        p.write_text(p.read_text().split('=== TSAN (-fsanitize=thread) ===')[0])
    expect_rejected(run_v4_frozen_check, 'v4_missing_tsan_section', mut_v4_san_no_tsan)

    # 22. Tampered frozen V4 CodinGame export
    def mut_v4_cg(sb: Path):
        p = sb / 'codingame/travelling_salesman_v4.cpp'
        p.write_text(p.read_text() + '\n// extra\n')
    expect_rejected(run_v4_frozen_check, 'v4_tampered_frozen_export', mut_v4_cg)

    # 23. Truncated V4 final.jsonl
    def mut_v4_trunc_final(sb: Path):
        p = sb / 'benchmarks/v4/results/final.jsonl'
        p.write_text('\n'.join(p.read_text().splitlines()[:-1]) + '\n')
    expect_rejected(run_v4_frozen_check, 'v4_truncated_final_jsonl', mut_v4_trunc_final)

    # 24. Broken Cartesian grid in V4 TSPLIB
    def mut_v4_tsplib_seed(sb: Path):
        p = sb / 'benchmarks/v4/results/tsplib-0.25s.jsonl'
        lines = p.read_text().splitlines()
        for idx, line in enumerate(lines):
            row = json.loads(line)
            if row['variant'] == 'v4' and row['instance'] == 'ch150' and row['seed'] == 4105:
                row['seed'] = 9999
                lines[idx] = json.dumps(row)
                break
        p.write_text('\n'.join(lines) + '\n')
    expect_rejected(run_v4_frozen_check, 'v4_tsplib_seed_grid_mismatch', mut_v4_tsplib_seed)

    # 25. Missing inputs field in V4 TSPLIB meta
    def mut_v4_missing_inputs(sb: Path):
        p = sb / 'benchmarks/v4/results/tsplib-0.25s.meta.json'
        d = json.loads(p.read_text())
        del d['inputs']
        p.write_text(json.dumps(d))
    expect_rejected(run_v4_frozen_check, 'v4_tsplib_missing_inputs_meta', mut_v4_missing_inputs)

    # 26. Non-integer float length on integer TSPLIB instance
    def mut_v4_float_len(sb: Path):
        p = sb / 'benchmarks/v4/results/tsplib-0.05s.jsonl'
        lines = p.read_text().splitlines()
        row = json.loads(lines[0])
        row['length'] = float(row['length']) + 0.5
        row['gap_percent'] = 100.0 * (row['length'] / row['optimum'] - 1.0)
        row['exact'] = False
        lines[0] = json.dumps(row)
        p.write_text('\n'.join(lines) + '\n')
    expect_rejected(run_v4_frozen_check, 'v4_tsplib_non_integer_length', mut_v4_float_len)

    # 27. Broken Cartesian grid in V4 anytime-3way.jsonl
    def mut_v4_anytime(sb: Path):
        p = sb / 'benchmarks/v4/results/anytime-3way.jsonl'
        lines = p.read_text().splitlines()
        row = json.loads(lines[0])
        row['seed'] = 9999
        lines[0] = json.dumps(row)
        p.write_text('\n'.join(lines) + '\n')
    expect_rejected(run_v4_frozen_check, 'v4_anytime_3way_grid_mismatch', mut_v4_anytime)

    # 28. Corrupted corpus SHA in V4 final.meta.json vs v2/manifest.json
    def mut_v4_corpus_sha(sb: Path):
        p = sb / 'benchmarks/v4/results/final.meta.json'
        d = json.loads(p.read_text())
        d['signature']['inputs']['final-0-uniform-200'] = 'f' * 64
        p.write_text(json.dumps(d))
    expect_rejected(run_v4_frozen_check, 'v4_final_meta_corpus_sha_mismatch', mut_v4_corpus_sha)

    print('All 28 report integrity mutations (15 V5+V6 live + 13 V4 frozen) killed under python3 -O.')


if __name__ == '__main__':
    main()
