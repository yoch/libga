#!/usr/bin/env python3
"""Unified mutation test suite verifying frozen historical reports (V4, V5/V6, V6.1, V6.2, V7, V8.0a against
4c87f960ab14; V8.0b + V8.1 against 71f11d565656) catch tampering/staleness even under `python3 -O`."""
from functools import lru_cache
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FROZEN_V8_0A_COMMIT = '4c87f960ab144474514b8cbcf6631ab2d254bc85'
FROZEN_V8_1_COMMIT = '71f11d565656c2409475a9785ea405f042629c3f'

@lru_cache(maxsize=2)
def _git_tree_bytes(sha: str, paths: tuple) -> dict:
    out = subprocess.check_output(
        ['git', '-C', str(REPO), 'ls-tree', '-r', '--name-only', sha, '--', *paths],
        text=True,
    )
    return {rel: subprocess.check_output(['git', '-C', str(REPO), 'show', f'{sha}:{rel}'])
            for rel in sorted(line for line in out.splitlines() if line)}


def _write_frozen_v8_1_sources(sb: Path, prefixes: tuple) -> None:
    sources = _git_tree_bytes(FROZEN_V8_1_COMMIT, ('include', 'python', 'pyproject.toml'))
    for rel, raw in sources.items():
        if rel.startswith(prefixes):
            dst = sb / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw)


def make_sandbox(td: Path) -> Path:
    """Historical sandbox matching frozen commit 4c87f960ab14 for V4..V8.0a integrity mutations."""
    sb = td / 'repo'
    for rel in ('tools', 'codingame', 'benchmarks/data', 'benchmarks/v8_0a', 'benchmarks/v7', 'benchmarks/v6', 'benchmarks/v6_1', 'benchmarks/v6_2', 'benchmarks/v4', 'benchmarks/v3', 'benchmarks/v2', 'docs'):
        shutil.copytree(REPO / rel, sb / rel)
    sources = _git_tree_bytes(FROZEN_V8_0A_COMMIT, ('include', 'apps', 'tests', 'CMakeLists.txt'))
    for rel, raw in sources.items():
        dst = sb / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)
    return sb


def make_live_sandbox(td: Path) -> Path:
    """V8.0b integrity sandbox: frozen artifacts from the working tree (authenticated by
    tools/verify_frozen_reports.py) + `include/` pinned at FROZEN_V8_1_COMMIT."""
    sb = td / 'repo'
    for rel in ('benchmarks/v8_0b', 'docs'):
        shutil.copytree(REPO / rel, sb / rel)
    _write_frozen_v8_1_sources(sb, ('include/',))
    return sb


def make_v8_1_sandbox(td: Path) -> Path:
    """V8.1 integrity sandbox: frozen artifacts from the working tree (authenticated by
    tools/verify_frozen_reports.py) + `include/`, `python/`, `pyproject.toml` pinned at FROZEN_V8_1_COMMIT."""
    sb = td / 'repo'
    for rel in ('benchmarks/v8_1', 'benchmarks/data', 'docs'):
        shutil.copytree(REPO / rel, sb / rel)
    _write_frozen_v8_1_sources(sb, ('include/', 'python/', 'pyproject.toml'))
    return sb


def run_v8_1_check(sb: Path, optimize: bool = True, check_md: bool = False) -> subprocess.CompletedProcess:
    cmd = [sys.executable] + (['-O'] if optimize else []) + [str(sb / 'benchmarks/v8_1/report.py'), '--repo', str(sb), '--check']
    if check_md:
        cmd.append('--check-md')
    return subprocess.run(cmd, capture_output=True, text=True)


def run_v8_0b_check(sb: Path, optimize: bool = True, check_md: bool = False, strict_qual: bool = False) -> subprocess.CompletedProcess:
    cmd = [sys.executable] + (['-O'] if optimize else []) + [str(sb / 'benchmarks/v8_0b/report.py'), '--repo', str(sb), '--check']
    if strict_qual:
        cmd.append('--strict-qual')
    if check_md:
        cmd.append('--check-md')
    return subprocess.run(cmd, capture_output=True, text=True)


def run_v6_check(sb: Path, optimize: bool = True) -> subprocess.CompletedProcess:
    cmd = [sys.executable] + (['-O'] if optimize else []) + [str(sb / 'benchmarks/v6/report.py'), '--repo', str(sb), '--check']
    return subprocess.run(cmd, capture_output=True, text=True)


def run_v6_1_check(sb: Path, optimize: bool = True) -> subprocess.CompletedProcess:
    cmd = [sys.executable] + (['-O'] if optimize else []) + [str(sb / 'benchmarks/v6_1/report.py'), '--repo', str(sb), '--check']
    return subprocess.run(cmd, capture_output=True, text=True)


def run_v6_2_check(sb: Path, optimize: bool = True) -> subprocess.CompletedProcess:
    cmd = [sys.executable] + (['-O'] if optimize else []) + [str(sb / 'benchmarks/v6_2/report.py'), '--repo', str(sb), '--check']
    return subprocess.run(cmd, capture_output=True, text=True)


def run_v7_check(sb: Path, optimize: bool = True) -> subprocess.CompletedProcess:
    cmd = [sys.executable] + (['-O'] if optimize else []) + [str(sb / 'benchmarks/v7/report.py'), '--repo', str(sb), '--check']
    return subprocess.run(cmd, capture_output=True, text=True)


def run_v8_0a_check(sb: Path, optimize: bool = True, check_md: bool = False) -> subprocess.CompletedProcess:
    cmd = [sys.executable] + (['-O'] if optimize else []) + [str(sb / 'benchmarks/v8_0a/report.py'), '--repo', str(sb), '--check']
    if check_md:
        cmd.append('--check-md')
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
            r61 = run_v6_1_check(sb, optimize=opt)
            if r61.returncode != 0:
                raise SystemExit(f'Clean V6.1 baseline failed (optimize={opt}):\n{r61.stderr}')
            r62 = run_v6_2_check(sb, optimize=opt)
            if r62.returncode != 0:
                raise SystemExit(f'Clean V6.2 baseline failed (optimize={opt}):\n{r62.stderr}')
            r7 = run_v7_check(sb, optimize=opt)
            if r7.returncode != 0:
                raise SystemExit(f'Clean V7 baseline failed (optimize={opt}):\n{r7.stderr}')
            r8a = run_v8_0a_check(sb, optimize=opt, check_md=True)
            if r8a.returncode != 0:
                raise SystemExit(f'Clean V8.0a baseline failed (optimize={opt}):\n{r8a.stderr}')
            r4 = run_v4_frozen_check(sb, optimize=opt)
            if r4.returncode != 0:
                raise SystemExit(f'Clean V4 frozen baseline failed (optimize={opt}):\n{r4.stderr}')
    with tempfile.TemporaryDirectory() as td_raw:
        sb_live = make_live_sandbox(Path(td_raw))
        for opt in (False, True):
            r8b = run_v8_0b_check(sb_live, optimize=opt, check_md=True, strict_qual=True)
            if r8b.returncode != 0:
                raise SystemExit(f'Clean V8.0b frozen baseline failed (optimize={opt}):\n{r8b.stderr}')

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

    # 16. Tampered CLI app source file (R2-BENCH-03)
    def mut_v6_app_src(sb: Path):
        p = sb / 'apps/ranking.cpp'
        p.write_text(p.read_text() + '\n// app modified\n')
    expect_rejected(run_v6_check, 'v6_tampered_app_source', mut_v6_app_src)

    # 17. Tampered benchmark script source (R2-BENCH-03)
    def mut_v6_script_src(sb: Path):
        p = sb / 'benchmarks/v6/eval.py'
        p.write_text(p.read_text() + '\n# script modified\n')
    expect_rejected(run_v6_check, 'v6_tampered_script_source', mut_v6_script_src)

    # 18. Manifest tampering: wrong sparse TSP N (R2-BENCH-01)
    def mut_v6_manifest_n(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['sparse_tsp'][0]['n'] = 15000
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_wrong_manifest_sparse_n', mut_v6_manifest_n)

    # 19. Manifest tampering: wrong budget seconds (R2-BENCH-01)
    def mut_v6_manifest_sec(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['sparse_tsp'][0]['seconds'] = 0.01
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_wrong_manifest_budget_sec', mut_v6_manifest_sec)

    # 20. Manifest tampering: wrong VRPTW capacity (R2-BENCH-01)
    def mut_v6_manifest_cap(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['vrptw'][0]['capacity'] = 999
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_wrong_manifest_vrptw_cap', mut_v6_manifest_cap)

    # 21. Tampered Ranking witness vector (R2-BENCH-02)
    def mut_v6_ranking_witness(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['ranking_200evals']['solvers']['bo']['runs'][0]['weights'][0] = -0.5
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_tampered_ranking_witness', mut_v6_ranking_witness)

    # 22. Tampered Surrogate oscillator8 witness vector (R2-BENCH-02)
    def mut_v6_surrogate_witness(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['surrogate_150evals']['benchmarks']['oscillator8']['sa-lshade']['runs'][0]['best_x'][0] = 0.51
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_tampered_surrogate_witness', mut_v6_surrogate_witness)

    # 23. Tampered VRPTW no_ls_feasible_runs count (R2-VRPTW-03)
    def mut_v6_vrptw_nols_feas(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        cur = d['vrptw'][0]['no_ls_feasible_runs']
        d['vrptw'][0]['no_ls_feasible_runs'] = 0 if cur > 0 else 5
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_tampered_vrptw_nols_feasible', mut_v6_vrptw_nols_feas)

    # 24. Tampered C++ test source file (Codex #13)
    def mut_v6_test_src(sb: Path):
        p = sb / 'tests/audit_test.cpp'
        p.write_text(p.read_text() + '\n// test tampered\n')
    expect_rejected(run_v6_check, 'v6_tampered_test_source', mut_v6_test_src)

    # 25. Contradictory verified_ndcg field in Ranking run (Codex #12)
    def mut_v6_verified_ndcg(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['ranking_200evals']['solvers']['bo']['runs'][0]['verified_ndcg'] = 99.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_contradictory_verified_ndcg', mut_v6_verified_ndcg)

    # 26. Negative surrogate_queries with matching mean (Codex #12)
    def mut_v6_neg_sq(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        for r in d['ranking_200evals']['solvers']['bo']['runs']:
            r['surrogate_queries'] = -5
        d['ranking_200evals']['solvers']['bo']['mean_surrogate_queries'] = -5.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_negative_surrogate_queries', mut_v6_neg_sq)

    # 27. Spoofed sanitizer suite failure inside sanitizers.txt (Codex #12)
    def mut_v6_spoofed_san(sb: Path):
        p = sb / 'benchmarks/v6/sanitizers.txt'
        p.write_text(p.read_text().replace('Test #2: audit ............................   Passed',
                                           'Test #2: audit ............................***Failed', 1))
    expect_rejected(run_v6_check, 'v6_spoofed_sanitizer_suite', mut_v6_spoofed_san)

    # 28. Contradictory compile_flags between results.json and provenance.json (Codex #12)
    def mut_v6_compile_flags(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['compile_flags'] = 'Debug -O0'
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_mismatched_compile_flags', mut_v6_compile_flags)

    # 29. Contradictory validation.json standalone.compiles == False (Codex #12 R2)
    def mut_v6_val_compiles(sb: Path):
        p = sb / 'benchmarks/v6/validation.json'
        d = json.loads(p.read_text())
        d['standalone']['compiles'] = False
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_check, 'v6_validation_compiles_false', mut_v6_val_compiles)

    # 30. Sanitizer log with explicit ThreadSanitizer warning despite passing summary (Codex #12 R2)
    def mut_v6_san_tsan_warn(sb: Path):
        p = sb / 'benchmarks/v6/sanitizers.txt'
        p.write_text(p.read_text() + '\nWARNING: ThreadSanitizer: data race\n')
    expect_rejected(run_v6_check, 'v6_sanitizer_tsan_warning', mut_v6_san_tsan_warn)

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

    # === PART 3: 16 V6.1 LIVE MUTATIONS + 1 AUTHENTIC UNFAVORABLE-RESULT ACCEPTANCE TEST (A05) ===
    # 1. Baseline binary swapped with optimized binary (identical SHA-256!)
    def mut_v61_swap_bin(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        d['provenance']['base_binaries_sha256']['vrptw'] = d['provenance']['opt_binaries_sha256']['vrptw']
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_swapped_base_opt_binary', mut_v61_swap_bin)

    # 2. Invalid/stale opt binary SHA
    def mut_v61_bad_bin(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        d['provenance']['opt_binaries_sha256']['qual'] = 'not_a_sha'
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_invalid_opt_binary_sha', mut_v61_bad_bin)

    # 3. Dropped TSP scaling row
    def mut_v61_drop_tsp(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        d['tsp_scaling'].pop()
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_dropped_tsp_row', mut_v61_drop_tsp)

    # 4. Altered VRPTW seed count
    def mut_v61_vrptw_seeds(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        d['vrptw_ab'][0]['seeds'] = 4
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_altered_vrptw_seeds', mut_v61_vrptw_seeds)

    # 5. Altered VRPTW throughput gain inconsistent with raw runs
    def mut_v61_vrptw_gain(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        d['vrptw_ab'][0]['paired_ratio_mean'] += 0.5
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_altered_vrptw_gain', mut_v61_vrptw_gain)

    # 6. Dishonest VRPTW fixed_work exact_float_match claim
    def mut_v61_vrptw_fw(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        d['vrptw_ab'][0]['fixed_work_check']['opt_cost'] += 1e-6
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_dishonest_vrptw_fixed_work', mut_v61_vrptw_fw)

    # 7. Altered PFSP aggregate mean inconsistent with raw runs
    def mut_v61_pfsp_mean(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        d['pfsp_ab'][0]['opt_full_mean'] -= 2.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_altered_pfsp_mean', mut_v61_pfsp_mean)

    # 8. Altered MAP-Elites coverage inconsistent with raw runs
    def mut_v61_me_cov(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        d['moqd_qual']['map_elites'][0]['me_coverage_pct'] += 1.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_altered_map_elites_cov', mut_v61_me_cov)

    # 9. Altered surrogate trace rentability budget
    def mut_v61_rent_budget(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        d['surrogate_qual']['hartmann6']['rentability_trace_estimated'][0]['budget_ms'] = 999.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_altered_rentability_budget', mut_v61_rent_budget)

    # 10. Duplicated surrogate refit policy
    def mut_v61_dup_pol(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        d['surrogate_qual']['hartmann6']['refit_ablation'][1]['policy'] = 'K=1'
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_duplicated_refit_policy', mut_v61_dup_pol)

    # 11. Altered Ranking real_evals on a CV fold run
    def mut_v61_rk_evals(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        d['ranking_qual']['cv_5fold'][2]['runs'][0]['real_evals'] = 240
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_altered_ranking_cv_evals', mut_v61_rk_evals)

    # 12. Tampered disk corpus file
    def mut_v61_corpus(sb: Path):
        p = sb / 'benchmarks/data/vrptw-solomon50.txt'
        p.write_text(p.read_text() + '\n')
    expect_rejected(run_v6_1_check, 'v61_tampered_corpus_sha', mut_v61_corpus)

    # 13. Tampered qual.cpp source after generation
    def mut_v61_qual_src(sb: Path):
        p = sb / 'benchmarks/v6_1/qual.cpp'
        p.write_text(p.read_text() + '\n// modified\n')
    expect_rejected(run_v6_1_check, 'v61_tampered_qual_source', mut_v61_qual_src)

    # 14. Tampered header after generation
    def mut_v61_hdr_src(sb: Path):
        p = sb / 'include/problems/vrptw.hpp'
        p.write_text(p.read_text() + '\n// modified\n')
    expect_rejected(run_v6_1_check, 'v61_tampered_header_source', mut_v61_hdr_src)

    # 15. Corrupted Taillard machine-0 verification prefix
    def mut_v61_taillard(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        d['provenance']['generated_corpora']['ta051-50x20']['m0_first10'][0] = 99
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_tampered_taillard_prefix', mut_v61_taillard)

    # 16. Altered direct timed winner inconsistent with scores
    def mut_v61_dir_win(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        row = d['surrogate_qual']['hartmann6']['rentability_direct_timed'][0]
        row['winner'] = 'lshade' if row['winner'] != 'lshade' else 'bo'
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_altered_direct_timed_winner', mut_v61_dir_win)

    # 17. VRPTW fixed_work distance tamper with exact_float_match=False (Codex P2!)
    def mut_v61_vrptw_dist(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        fw = d['vrptw_ab'][0]['fixed_work_check']
        fw['opt_distance'] += 100.0
        fw['exact_float_match'] = False
        d['vrptw_ab'][0]['category'] = 'numerically_equivalent'
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_vrptw_fw_distance_tamper', mut_v61_vrptw_dist)

    # 18. PFSP fabricated kernel_fixed_work_speedup (Codex P2!)
    def mut_v61_pfsp_fw_sp(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        d['pfsp_ab'][0]['fixed_work_check']['kernel_fixed_work_speedup'] = 9999.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_pfsp_fabricated_fw_speedup', mut_v61_pfsp_fw_sp)

    # 19. Direct timed mean_overshoot_ms tamper (Codex P2!)
    def mut_v61_dir_ovsh(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        d['surrogate_qual']['hartmann6']['rentability_direct_timed'][0]['mean_overshoot_ms']['bo'] = 567.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_direct_timed_overshoot_tamper', mut_v61_dir_ovsh)

    # 20. Ranking CV paired mean_diff_vs_coord200 tamper (Codex P2!)
    def mut_v61_rk_diff(sb: Path):
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        d['ranking_qual']['cv_5fold'][5]['mean_diff_vs_coord200'] = -0.5
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_1_check, 'v61_ranking_paired_diff_tamper', mut_v61_rk_diff)

    # Positive integrity check (A05): authentic unfavorable performance (MOEA/D HV < Random HV when consistent with raw runs) MUST BE ACCEPTED!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_sandbox(Path(td_raw))
        p = sb / 'benchmarks/v6_1/results.json'
        d = json.loads(p.read_text())
        row = d['moqd_qual']['moead'][0]
        for r in row['runs']:
            r['moead_hv'] = 0.05
            r['rand_hv'] = 0.50
        row['moead_hv'] = 0.05
        row['rand_hv'] = 0.50
        p.write_text(json.dumps(d))
        r_ok = run_v6_1_check(sb, optimize=True)
        if r_ok.returncode != 0:
            raise SystemExit(f'Authentic unfavorable MOEA/D result was wrongly rejected:\n{r_ok.stderr}')
        print('[ACCEPTED] v61_authentic_unfavorable_moead_result: PASS (integrity != forced wins)')

    # === PART 4: 10 V6.2 LIVE MUTATIONS + 1 AUTHENTIC UNFAVORABLE-RESULT ACCEPTANCE TEST (A05) ===
    # 1. Baseline binary swapped with optimized binary (identical SHA-256!)
    def mut_v62_swap_bin(sb: Path):
        p = sb / 'benchmarks/v6_2/results.json'
        d = json.loads(p.read_text())
        d['provenance']['binaries_sha256']['base_qual'] = d['provenance']['binaries_sha256']['opt_qual']
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_2_check, 'v62_swapped_base_opt_qual', mut_v62_swap_bin)

    # 2. Wrong baseline_git_sha (not V6.1 36c276e)
    def mut_v62_bad_sha(sb: Path):
        p = sb / 'benchmarks/v6_2/results.json'
        d = json.loads(p.read_text())
        d['provenance']['baseline_git_sha'] = '64f0851e424b783a46ccd1cd480abb33616092c3'
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_2_check, 'v62_wrong_baseline_sha', mut_v62_bad_sha)

    # 3. Tampered header after V6.2 generation
    def mut_v62_hdr(sb: Path):
        p = sb / 'include/ga/core.hpp'
        p.write_text(p.read_text() + '\n// tampered\n')
    expect_rejected(run_v6_2_check, 'v62_tampered_header', mut_v62_hdr)

    # 4. Tampered V6.2 qual.cpp script after generation
    def mut_v62_script(sb: Path):
        p = sb / 'benchmarks/v6_2/qual.cpp'
        p.write_text(p.read_text() + '\n// tampered\n')
    expect_rejected(run_v6_2_check, 'v62_tampered_qual_script', mut_v62_script)

    # 5. Altered TSP build median inconsistent with raw reps
    def mut_v62_tsp_med(sb: Path):
        p = sb / 'benchmarks/v6_2/results.json'
        d = json.loads(p.read_text())
        d['tsp_build_ab'][0]['opt_median_ms'] *= 0.5
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_2_check, 'v62_altered_tsp_build_median', mut_v62_tsp_med)

    # 6. Dishonest fixed-work trajectory_bit_exact claim
    def mut_v62_fw_exact(sb: Path):
        p = sb / 'benchmarks/v6_2/results.json'
        d = json.loads(p.read_text())
        d['tsp_fixed_work'][0]['opt']['tour_fp'] ^= 1
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_2_check, 'v62_dishonest_fixed_work_exact', mut_v62_fw_exact)

    # 7. Altered surrogate timed max_overshoot_ms inconsistent with raw runs
    def mut_v62_surr_max(sb: Path):
        p = sb / 'benchmarks/v6_2/results.json'
        d = json.loads(p.read_text())
        d['surrogate_timed_ab'][0]['opt_max_overshoot_ms'] = 0.01
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_2_check, 'v62_altered_surrogate_max_overshoot', mut_v62_surr_max)

    # 8. Altered bimodal total_started_after_deadline inconsistent with raw runs
    def mut_v62_bimodal_aft(sb: Path):
        p = sb / 'benchmarks/v6_2/results.json'
        d = json.loads(p.read_text())
        d['bimodal_ab'][0]['opt_total_started_after_deadline'] += 3
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_2_check, 'v62_altered_bimodal_post_dl', mut_v62_bimodal_aft)

    # 9. Unsafe partial GP snapshot left ready after mid-Cholesky abort
    def mut_v62_gp_unsafe(sb: Path):
        p = sb / 'benchmarks/v6_2/results.json'
        d = json.loads(p.read_text())
        d['gp_abort'][-1]['aborted'] = True
        d['gp_abort'][-1]['abort_stage'] = 'mid_cholesky_invalidated'
        d['gp_abort'][-1]['ready_after_abort'] = True
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_2_check, 'v62_unsafe_gp_abort_ready', mut_v62_gp_unsafe)

    # 10. Altered validator overhead ratio inconsistent with raw reps
    def mut_v62_val_ratio(sb: Path):
        p = sb / 'benchmarks/v6_2/results.json'
        d = json.loads(p.read_text())
        d['validator_overhead_ab'][0]['overhead_ratio'] = 0.5
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_2_check, 'v62_altered_validator_ratio', mut_v62_val_ratio)

    # 11. Swapped baseline/opt binary roles (base_builder != v61_uniform_grid) or wrong baseline_headers_digest
    def mut_v62_base_role(sb: Path):
        p = sb / 'benchmarks/v6_2/results.json'
        d = json.loads(p.read_text())
        d['tsp_build_ab'][0]['base_builder'] = 'uniform_grid'
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_2_check, 'v62_swapped_base_builder_role', mut_v62_base_role)

    # 12. Fake wall time / mislabeled solver inside nested surrogate run
    def mut_v62_wall_vs_ovsh(sb: Path):
        p = sb / 'benchmarks/v6_2/results.json'
        d = json.loads(p.read_text())
        d['surrogate_timed_ab'][0]['runs'][0]['opt']['wall_ms'] = 50000.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_2_check, 'v62_inconsistent_wall_vs_overshoot', mut_v62_wall_vs_ovsh)

    # 13. Violated temporal eval counter invariant (evals_before_deadline + started_after_deadline > evals_total) (R2-E02)
    def mut_v62_eval_inv(sb: Path):
        p = sb / 'benchmarks/v6_2/results.json'
        d = json.loads(p.read_text())
        run = d['surrogate_timed_ab'][0]['runs'][0]['opt']
        run['evals_before_deadline'] = run['evals_total']
        run['started_after_deadline'] = 1
        d['surrogate_timed_ab'][0]['opt_total_started_after_deadline'] += 1
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_2_check, 'v62_bad_eval_counter_invariant', mut_v62_eval_inv)

    # 14. has_incumbent inconsistent with evals_before_deadline == 0 (R2-E02)
    def mut_v62_inc_flag(sb: Path):
        p = sb / 'benchmarks/v6_2/results.json'
        d = json.loads(p.read_text())
        run = d['surrogate_timed_ab'][0]['runs'][0]['opt']
        run['evals_total'] = 1
        run['evals_before_deadline'] = 0
        run['started_after_deadline'] = 0
        run['has_incumbent'] = True
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_2_check, 'v62_incumbent_flag_mismatch', mut_v62_inc_flag)

    # 15. obj_ms exceeds wall_ms (R2-E02)
    def mut_v62_obj_gt_wall(sb: Path):
        p = sb / 'benchmarks/v6_2/results.json'
        d = json.loads(p.read_text())
        run = d['surrogate_timed_ab'][0]['runs'][0]['opt']
        run['obj_ms'] = run['wall_ms'] + 25.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_2_check, 'v62_obj_exceeds_wall', mut_v62_obj_gt_wall)

    # 16. Erased baseline late starts leaving >1 serial straddling evaluations unaccounted (Codex P2)
    def mut_v62_erased_late(sb: Path):
        p = sb / 'benchmarks/v6_2/results.json'
        d = json.loads(p.read_text())
        for row in d['surrogate_timed_ab']:
            if row['base_total_started_after_deadline'] >= 2:
                for x in row['runs']:
                    x['base']['started_after_deadline'] = 0
                row['base_total_started_after_deadline'] = 0
                break
        p.write_text(json.dumps(d))
    expect_rejected(run_v6_2_check, 'v62_erased_late_starts_straddle', mut_v62_erased_late)

    # Positive integrity check 1 (A05): authentic unfavorable validator overhead (1.15x consistent with raw reps) MUST BE ACCEPTED!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_sandbox(Path(td_raw))
        p = sb / 'benchmarks/v6_2/results.json'
        d = json.loads(p.read_text())
        row = d['validator_overhead_ab'][0]
        row['base_reps_ns'] = [100.0] * len(row['base_reps_ns'])
        row['opt_reps_ns'] = [115.0] * len(row['opt_reps_ns'])
        row['base_median_ns'] = 100.0
        row['opt_median_ns'] = 115.0
        row['overhead_ratio'] = 1.15
        p.write_text(json.dumps(d))
        r_ok = run_v6_2_check(sb, optimize=True)
        if r_ok.returncode != 0:
            raise SystemExit(f'Authentic unfavorable V6.2 validator overhead was wrongly rejected:\n{r_ok.stderr}')
        print('[ACCEPTED] v62_authentic_unfavorable_validator_overhead: PASS (integrity != forced wins)')

    # Positive integrity check 2 (R2-E03): physically valid missing-incumbent run (1 straddling eval, 0 before deadline, score=null) MUST BE ACCEPTED!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_sandbox(Path(td_raw))
        p = sb / 'benchmarks/v6_2/results.json'
        d = json.loads(p.read_text())
        row = d['surrogate_timed_ab'][0]
        for x in row['runs']:
            x['opt']['evals_total'] = 1
            x['opt']['evals_before_deadline'] = 0
            x['opt']['started_after_deadline'] = 0
            x['opt']['has_incumbent'] = False
            x['opt']['score'] = None
        row['opt_mean_score'] = None
        row['opt_total_started_after_deadline'] = 0
        row['paired_score_diff_mean'] = None
        p.write_text(json.dumps(d))
        r_ok = run_v6_2_check(sb, optimize=True)
        if r_ok.returncode != 0:
            raise SystemExit(f'Authentic V6.2 missing-incumbent (score=null) result was wrongly rejected:\n{r_ok.stderr}')
        print('[ACCEPTED] v62_authentic_missing_incumbent_null_score: PASS (R2-E03)')

    # === PART 5: 33 V7 LIVE MUTATIONS + 2 POSITIVE ACCEPTANCE TESTS ===
    # 1. Tampered V7 header on disk
    def mut_v7_hdr(sb: Path):
        p = sb / 'include/ga/constrained.hpp'
        p.write_text(p.read_text() + '\n// v7 tampered\n')
    expect_rejected(run_v7_check, 'v7_header_tamper', mut_v7_hdr)

    # 2. Tampered V7 qualification harness source
    def mut_v7_script(sb: Path):
        p = sb / 'benchmarks/v7/qual.cpp'
        p.write_text(p.read_text() + '\n// qual tampered\n')
    expect_rejected(run_v7_check, 'v7_qual_source_tamper', mut_v7_script)

    # 3. Invalid binary SHA-256
    def mut_v7_bin(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['provenance']['binary_sha256'] = 'deadbeef'
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_invalid_binary_sha', mut_v7_bin)

    # 4. Tampered constrained witness best_x (caught by pure-Python oracle)
    def mut_v7_cons_witness(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['constrained'][0]['runs'][0]['best_x'][0] += 0.05
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_constrained_witness_tamper', mut_v7_cons_witness)

    # 5. Dishonest feasible flag on infeasible constrained run
    def mut_v7_cons_feas(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        for row in d['constrained']:
            if row['benchmark'] == 'vessel' and row['solver'] == 'lshade-pen-1e4':
                row['runs'][0]['feasible'] = True
                row['feasible_runs'] = 1
                row['feasible_mean_score'] = row['runs'][0]['best_score']
                row['feasible_median_score'] = row['runs'][0]['best_score']
                row['feasible_best_score'] = row['runs'][0]['best_score']
                break
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_constrained_dishonest_feasible', mut_v7_cons_feas)

    # 6. Non-zero hot-loop allocations on constrained run
    def mut_v7_cons_alloc(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['constrained'][0]['runs'][0]['loop_allocations'] = 1
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_constrained_nonzero_allocs', mut_v7_cons_alloc)

    # 7. Wrong evaluation budget on constrained run
    def mut_v7_cons_evals(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['constrained'][0]['runs'][0]['evaluations'] = 119
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_constrained_wrong_evals', mut_v7_cons_evals)

    # 8. Altered constrained feasible_mean_score inconsistent with raw runs
    def mut_v7_cons_mean(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['constrained'][0]['feasible_mean_score'] -= 0.002
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_constrained_altered_mean', mut_v7_cons_mean)

    # 9. Broken bit-exact thread parity between (q=4, t=1) and (q=4, t=4)
    def mut_v7_batch_parity(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        for row in d['batch_speedup']:
            if row['q'] == 4 and row['threads'] == 4:
                row['runs'][0]['surrogate_queries'] += 1
                break
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_batch_broken_thread_parity', mut_v7_batch_parity)

    # 10. Altered batch wall-clock speedup inconsistent with median_wall_ms
    def mut_v7_batch_spd(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['batch_speedup'][-1]['speedup_vs_q1'] += 0.5
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_batch_altered_speedup', mut_v7_batch_spd)

    # 11. Tampered oscillator8 RK4 witness in batch_efficiency
    def mut_v7_osc_witness(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        for row in d['batch_efficiency']:
            if row['benchmark'] == 'oscillator8' and row['q'] == 2:
                row['runs'][0]['best_x'][0] = 0.55
                break
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_batch_oscillator8_witness_tamper', mut_v7_osc_witness)

    # 12. Tampered SA-MOEA/D Pareto decision vector
    def mut_v7_samo_witness(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['samo'][0]['runs'][0]['pareto_x'][0][1] = 0.99
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_samo_pareto_witness_tamper', mut_v7_samo_witness)

    # 13. Dominated point inserted into SA-MOEA/D Pareto front (even with exact matching objective)
    def mut_v7_samo_dom(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        run = d['samo'][0]['runs'][0]
        # [0.5, 1.0, ..., 1.0] has f0=0.5, g=10, f1=10*(1-sqrt(0.05))~7.7639 (dominated by existing ZDT1 front!)
        bad_x = [0.5] + [1.0] * 9
        bad_f = [0.5, 10.0 * (1.0 - (0.05 ** 0.5))]
        run['pareto_x'].append(bad_x)
        run['pareto_f'].append(bad_f)
        run['pareto_size'] = len(run['pareto_f'])
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_samo_dominated_front_point', mut_v7_samo_dom)

    # 14. Altered SA-MOEA/D aggregate mean_hv inconsistent with recomputed 2D HV
    def mut_v7_samo_hv(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['samo'][0]['mean_hv'] += 0.25
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_samo_altered_mean_hv', mut_v7_samo_hv)

    # 15. Forged v7_scripts_digest or bad compile flags (Codex #14)
    def mut_v7_scripts_dig(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['provenance']['v7_scripts_digest'] = 'a' * 64
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_forged_scripts_digest', mut_v7_scripts_dig)

    # 16. Degenerate all-zero binary SHA-256 (Codex #14)
    def mut_v7_zero_bin(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['provenance']['binary_sha256'] = '0' * 64
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_degenerate_zero_binary_sha', mut_v7_zero_bin)

    # 17. Impossible parallel speedup violating physical spin-wait lower bound (Codex #15)
    def mut_v7_impossible_spd(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        q1_med = d['batch_speedup'][0]['median_wall_ms']
        q8_t1_med = next(r['median_wall_ms'] for r in d['batch_speedup'] if r['q'] == 8 and r['threads'] == 1)
        row = d['batch_speedup'][-1]  # q=8, threads=8
        for r in row['runs']:
            r['wall_ms'] = 1.0
        row['median_wall_ms'] = 1.0
        row['iqr_wall_ms'] = 0.0
        row['speedup_vs_q1'] = q1_med / 1.0
        row['speedup_same_q'] = q8_t1_med / 1.0
        row['parallel_efficiency'] = row['speedup_same_q'] / 8.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_batch_impossible_speedup', mut_v7_impossible_spd)

    # 18. Forged constrained mean_feasible_evals aggregate (Codex #16)
    def mut_v7_mean_feas_ev(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['constrained'][0]['mean_feasible_evals'] = 10000.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_constrained_forged_mean_feas_evals', mut_v7_mean_feas_ev)

    # 19. Impossible 25-point nondominated ZDT1 front for 24-subproblem SA-MOEA/D (Codex #17)
    def mut_v7_samo_25pts(sb: Path):
        import math as _m
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        row = d['samo'][0]  # zdt1 / 150 / sa-moead
        xs = [[i / 24.0] + [0.0] * 9 for i in range(25)]
        fs = [[x[0], 1.0 - _m.sqrt(x[0])] for x in xs]
        row['runs'][0]['pareto_x'] = xs
        row['runs'][0]['pareto_f'] = fs
        row['runs'][0]['pareto_size'] = 25
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_samo_impossible_25pt_front', mut_v7_samo_25pts)

    # 20. Independent real_eval_calls mismatch vs engine evaluations (G03)
    def mut_v7_real_evals(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['constrained'][0]['runs'][0]['real_eval_calls'] += 1
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_constrained_real_eval_mismatch', mut_v7_real_evals)

    # 21. Dishonest null first_feasible_eval when feasible_evaluations > 0 (F03)
    def mut_v7_first_feas(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['constrained'][0]['runs'][0]['first_feasible_eval'] = None
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_constrained_dishonest_first_feas', mut_v7_first_feas)

    # 22. Divergent 64-point evaluated multiset fingerprint between (q=4, t=1) and (q=4, t=4) (G02)
    def mut_v7_eval_fp(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        for row in d['batch_speedup']:
            if row['q'] == 4 and row['threads'] == 4:
                row['runs'][0]['eval_set_fp'] ^= 1
                break
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_batch_eval_set_fp_divergence', mut_v7_eval_fp)

    # 23. Tampered constant-q speedup_same_q inconsistent with (q=8, t=1) vs (q=8, t=8) (D05)
    def mut_v7_same_q_spd(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['batch_speedup'][-1]['speedup_same_q'] += 0.35
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_batch_same_q_speedup_tamper', mut_v7_same_q_spd)

    # 24. Tampered direct timed SA-MOEA/D overshoot_ms inconsistent with search_ms (F05)
    def mut_v7_timed_over(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['samo_timed'][0]['runs'][0]['overshoot_ms'] += 5.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_samo_timed_overshoot_tamper', mut_v7_timed_over)

    # 25. Tampered 3-objective DTLZ2 all-evaluated witness vector (E02, E04)
    def mut_v7_3obj_witness(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['samo_3obj'][0]['runs'][0]['all_pareto']['x'][0][2] = 0.99
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_samo_3obj_witness_tamper', mut_v7_3obj_witness)

    # 26. Physically impossible samo_timed spin-wait evaluations/search_ms (review P1)
    def mut_v7_samo_timed_phys(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        row = d['samo_timed'][0]
        r0 = row['runs'][0]
        r0['evaluations'] = 10000
        r0['real_eval_calls'] = 10000
        r0['recorded_evaluations'] = 10000
        r0['started_before_deadline'] = 10000
        r0['started_after_deadline'] = 0
        r0['completed_before_deadline'] = 10000
        r0['completed_after_deadline'] = 0
        r0['search_ms'] = 0.0
        r0['eval_ms'] = 0.0
        r0['overshoot_ms'] = 0.0
        row['mean_evaluations'] = sum(r['evaluations'] for r in row['runs']) / len(row['runs'])
        row['mean_completed_before_deadline'] = sum(r['completed_before_deadline'] for r in row['runs']) / len(row['runs'])
        row['total_started_after_deadline'] = sum(r['started_after_deadline'] for r in row['runs'])
        row['mean_overshoot_ms'] = sum(r['overshoot_ms'] for r in row['runs']) / len(row['runs'])
        row['max_overshoot_ms'] = max(r['overshoot_ms'] for r in row['runs'])
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_samo_timed_impossible_spin_wait', mut_v7_samo_timed_phys)

    # 27. Tampered published samo mean_search_ms aggregate (review P2)
    def mut_v7_samo_search_ms(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['samo'][0]['mean_search_ms'] = 0.0001
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_samo_tampered_mean_search_ms', mut_v7_samo_search_ms)

    # 28. Violated sequential straddling invariant ev - cb - sa > 1 in samo_timed (R2-A03)
    def mut_v7_samo_straddle(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        r0 = d['samo_timed'][0]['runs'][0]
        r0['completed_before_deadline'] = max(0, r0['evaluations'] - 3)
        r0['completed_after_deadline'] = r0['evaluations'] - r0['completed_before_deadline']
        r0['started_after_deadline'] = 0
        r0['started_before_deadline'] = r0['evaluations']
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_samo_timed_straddling_violation', mut_v7_samo_straddle)

    # 29. Silent recording truncation in samo all-evaluated front (R2-E02)
    def mut_v7_samo_trunc(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        d['samo'][0]['runs'][0]['recording_truncated'] = True
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_samo_recording_truncated', mut_v7_samo_trunc)

    # 30. Inconsistent eval_ms > search_ms timing decomposition (R2-E03)
    def mut_v7_samo_eval_gt_search(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        r0 = d['samo'][0]['runs'][0]
        r0['eval_ms'] = float(r0['search_ms']) * 3.0 + 5.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_samo_eval_ms_exceeds_search_ms', mut_v7_samo_eval_gt_search)

    # 31. Causal violation cb > sb (started_after == ev, completed_before == ev) in samo_timed (P1-1)
    def mut_v7_samo_causal(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        row = d['samo_timed'][0]
        r0 = row['runs'][0]
        ev = r0['evaluations']
        r0['started_before_deadline'] = 0
        r0['started_after_deadline'] = ev
        r0['completed_before_deadline'] = ev
        r0['completed_after_deadline'] = 0
        row['total_started_after_deadline'] = sum(r['started_after_deadline'] for r in row['runs'])
        row['mean_completed_before_deadline'] = sum(r['completed_before_deadline'] for r in row['runs']) / len(row['runs'])
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_samo_timed_causal_cb_gt_sb', mut_v7_samo_causal)

    # 32. Forged admissible_pareto strictly dominating post-return all_pareto (P1-2)
    def mut_v7_samo_adm_dom_all(sb: Path):
        import math as _m
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        row = d['samo_timed'][0]
        r0 = row['runs'][0]
        xs = [[i / 9.0] + [0.0] * 9 for i in range(10)]
        fs = [[x[0], 1.0 - _m.sqrt(x[0])] for x in xs]
        r0['admissible_pareto'] = {'x': xs, 'f': fs}
        r0['admissible_pareto_size'] = 10
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_samo_timed_admissible_exceeds_all', mut_v7_samo_adm_dom_all)

    # 33. Physically impossible completed_before_deadline exceeding deadline spin-wait window (P1-3)
    def mut_v7_samo_cb_window(sb: Path):
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        row = d['samo_timed'][0]  # 100 us, 15 ms budget
        r0 = row['runs'][0]
        r0['evaluations'] = 1000
        r0['real_eval_calls'] = 1000
        r0['recorded_evaluations'] = 1000
        r0['started_before_deadline'] = 1000
        r0['started_after_deadline'] = 0
        r0['completed_before_deadline'] = 1000
        r0['completed_after_deadline'] = 0
        r0['eval_ms'] = 100.0
        r0['search_ms'] = 105.0
        r0['build_ms'] = 0.2
        r0['front_extract_ms'] = 0.2
        r0['wall_ms'] = 105.5
        r0['overshoot_ms'] = 90.0
        row['mean_evaluations'] = sum(r['evaluations'] for r in row['runs']) / len(row['runs'])
        row['mean_completed_before_deadline'] = sum(r['completed_before_deadline'] for r in row['runs']) / len(row['runs'])
        row['mean_overshoot_ms'] = sum(r['overshoot_ms'] for r in row['runs']) / len(row['runs'])
        row['max_overshoot_ms'] = max(r['overshoot_ms'] for r in row['runs'])
        p.write_text(json.dumps(d))
    expect_rejected(run_v7_check, 'v7_samo_timed_cb_exceeds_deadline_window', mut_v7_samo_cb_window)

    # Positive integrity check 4 (V7): authentically 0/5 feasible constrained solver (null aggregates) MUST BE ACCEPTED!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_sandbox(Path(td_raw))
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        row = d['constrained'][0]  # spring / cbo
        # Compute exact infeasible spring witness x = [1.5, 0.3, 2.0]
        dx, Dx, Nx = 1.5, 0.3, 2.0
        g0 = 1.0 - (Dx ** 3 * Nx) / (71785.0 * dx ** 4)
        g1 = 1e6 + (dx - Dx)
        g2 = 1.0 - (140.45 * dx) / (Dx * Dx * Nx)
        g3 = (dx + Dx) / 1.5 - 1.0
        gs = [g0, g1, g2, g3]
        f_val = (Nx + 2.0) * Dx * dx * dx
        s_v = sum(max(0.0, g) for g in gs)
        m_v = max([0.0] + gs)
        for run in row['runs']:
            run['best_x'] = [dx, Dx, Nx]
            run['best_g'] = gs
            run['best_score'] = f_val
            run['sum_violation'] = s_v
            run['max_violation'] = m_v
            run['min_violation_seen'] = s_v
            run['feasible'] = False
            run['feasible_evaluations'] = 0
            run['first_feasible_eval'] = None
        row['feasible_runs'] = 0
        row['feasible_mean_score'] = None
        row['feasible_median_score'] = None
        row['feasible_best_score'] = None
        row['mean_feasible_evals'] = 0.0
        row['mean_first_feasible_eval'] = None
        row['infeasible_min_violation'] = s_v
        p.write_text(json.dumps(d))
        r_ok = run_v7_check(sb, optimize=True)
        if r_ok.returncode != 0:
            raise SystemExit(f'Authentic unfavorable V7 infeasible row was wrongly rejected:\n{r_ok.stderr}')
        print('[ACCEPTED] v7_authentic_infeasible_constrained_row: PASS (integrity != forced wins)')

    # Positive integrity check 5 (R2-A03): physically valid samo_timed run with 1 straddling eval & 0 deadline-admissible
    # points (empty admissible_pareto, null admissible HV/IGD+) MUST BE ACCEPTED!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_sandbox(Path(td_raw))
        p = sb / 'benchmarks/v7/results.json'
        d = json.loads(p.read_text())
        row = d['samo_timed'][0]  # zdt1 / 100 us / sa-moead
        x1 = [0.5] + [0.0] * 9
        f1 = [0.5, 1.0 - (0.5 ** 0.5)]
        # 2D HV for single point (0.5, 1 - sqrt(0.5)) vs ref [1.1, 6.0]:
        hv1 = (1.1 - f1[0]) * (6.0 - f1[1])
        # Compute exact IGD+ via report.py helpers
        import sys as _sys
        _sys.path.insert(0, str(REPO / 'benchmarks/v7'))
        import report as _v7rep
        igd1 = float(_v7rep.igd_plus([tuple(f1)], _v7rep.true_pareto_front('zdt1', 200)))
        for run in row['runs']:
            run['evaluations'] = 1
            run['real_eval_calls'] = 1
            run['recorded_evaluations'] = 1
            run['recording_truncated'] = False
            run['started_before_deadline'] = 1
            run['started_after_deadline'] = 0
            run['completed_before_deadline'] = 0
            run['completed_after_deadline'] = 1
            run['build_ms'] = 0.1
            run['eval_ms'] = 0.12
            run['search_ms'] = 15.05
            run['front_extract_ms'] = 0.05
            run['wall_ms'] = 15.30
            run['overshoot_ms'] = 0.05
            run['admissible_pareto'] = {'x': [], 'f': []}
            run['admissible_pareto_size'] = 0
            run['admissible_hv'] = None
            run['admissible_igd_plus'] = None
            run['all_pareto'] = {'x': [x1], 'f': [f1]}
            run['all_pareto_size'] = 1
            run['all_eval_hv'] = hv1
            run['all_eval_igd_plus'] = igd1
        row['admissible_runs'] = 0
        row['mean_completed_before_deadline'] = 0.0
        row['total_started_after_deadline'] = 0
        row['mean_evaluations'] = 1.0
        row['mean_admissible_hv'] = None
        row['mean_admissible_igd_plus'] = None
        row['mean_all_eval_hv'] = hv1
        row['mean_all_eval_igd_plus'] = igd1
        row['mean_overshoot_ms'] = 0.05
        row['max_overshoot_ms'] = 0.05
        p.write_text(json.dumps(d))
        r_ok = run_v7_check(sb, optimize=True)
        if r_ok.returncode != 0:
            raise SystemExit(f'Authentic V7 zero-admissible samo_timed row was wrongly rejected:\n{r_ok.stderr}')
        print('[ACCEPTED] v7_authentic_samo_timed_zero_admissible: PASS (R2-A03)')

    # === PART 6: 44 V8.0a LIVE MUTATIONS + 3 POSITIVE ACCEPTANCE TESTS ===
    # 1. Tampered V8.0a header on disk
    def mut_v8a_hdr(sb: Path):
        p = sb / 'include/ga/surrogate.hpp'
        p.write_text(p.read_text() + '\n// v8.0a tampered\n')
    expect_rejected(run_v8_0a_check, 'v8a_header_tamper', mut_v8a_hdr)

    # 2. Tampered V8.0a qual.cpp on disk
    def mut_v8a_qual(sb: Path):
        p = sb / 'benchmarks/v8_0a/qual.cpp'
        p.write_text(p.read_text() + '\n// qual tampered\n')
    expect_rejected(run_v8_0a_check, 'v8a_qual_source_tamper', mut_v8a_qual)

    # 3. Altered baseline_git_sha (not pinned v7.0.0 e8c2788)
    def mut_v8a_base_sha(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['provenance']['baseline_git_sha'] = '0' * 40
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_wrong_baseline_git_sha', mut_v8a_base_sha)

    # 4. Identical base_qual and opt_qual binary SHA-256 (baseline swap)
    def mut_v8a_bin_swap(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['provenance']['binaries_sha256']['base_qual'] = d['provenance']['binaries_sha256']['opt_qual']
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_binary_role_swap', mut_v8a_bin_swap)

    # 5. Tampered baseline_headers_digest
    def mut_v8a_base_hdrs(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['provenance']['baseline_headers_digest'] = 'a' * 64
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_wrong_baseline_headers_digest', mut_v8a_base_hdrs)

    # 6. Non-zero loop allocations hidden in an interior GP ablation rep (F04)
    def mut_v8a_gp_alloc(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['gp_ablation'][0]['variants']['v8_full']['reps'][2]['loop_allocations'] = 1
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_gp_ablation_nonzero_alloc', mut_v8a_gp_alloc)

    # 7. Checksum divergence between mathematically equivalent models (v8_ard_full_ctrl vs v8_inc_scalar, A04/F04)
    def mut_v8a_gp_ck(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['gp_ablation'][1]['variants']['v8_inc_scalar']['reps'][1]['checksum'] += 0.25
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_gp_ablation_checksum_drift', mut_v8a_gp_ck)

    # 8. Forged GP ablation median inconsistent with raw per-rep records
    def mut_v8a_gp_med(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['gp_ablation'][-1]['variants']['v8_full']['total_median_ms'] *= 0.5
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_gp_ablation_forged_median', mut_v8a_gp_med)

    # 9. Tile-width sweep checksum divergence on B=16 vs scalar B=1 (C05)
    def mut_v8a_tile_ck(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['tile_sweep'][-1]['reps'][0]['checksum'] += 1.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_tile_sweep_checksum_drift', mut_v8a_tile_ck)

    # 10. Engine A/B tampered witness best_x (caught by pure-Python oracle, F02)
    def mut_v8a_eng_wit(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['engines_ab'][0]['runs'][0]['opt']['best_x'][0] = 0.95
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_engine_witness_tamper', mut_v8a_eng_wit)

    # 11. Engine A/B independent real_eval_calls mismatch (F01)
    def mut_v8a_eng_reval(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['engines_ab'][0]['runs'][0]['opt']['real_eval_calls'] += 1
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_engine_real_eval_mismatch', mut_v8a_eng_reval)

    # 12. Engine A/B nested seed mismatch vs pair seed (F03)
    def mut_v8a_eng_seed(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['engines_ab'][0]['runs'][0]['opt']['seed'] += 1
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_engine_nested_seed_mismatch', mut_v8a_eng_seed)

    # 13. Engine A/B violated GP fit conservation (full + inc + noop != gp_fits, F03)
    def mut_v8a_eng_fit_cons(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['engines_ab'][0]['runs'][0]['opt']['gp_incremental_fits'] += 1
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_engine_gp_fit_conservation', mut_v8a_eng_fit_cons)

    # 14. Engine A/B dominated point inserted into SA-MOEA/D Pareto front (F02)
    def mut_v8a_eng_samo_dom(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        run = d['engines_ab'][-1]['runs'][0]['opt']
        bad_x = [0.5, 1.0, 1.0, 1.0, 1.0, 1.0]
        bad_f = [0.5, 10.0 * (1.0 - (0.05 ** 0.5))]
        run['pareto_x'].append(bad_x)
        run['pareto_f'].append(bad_f)
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_engine_samo_dominated_front', mut_v8a_eng_samo_dom)

    # 15. Engine A/B CBO feasible flag contradicting best_violation == 0 (F03)
    def mut_v8a_eng_cbo_feas(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        cbo_row = next(r for r in d['engines_ab'] if r['engine'] == 'cbo')
        cbo_row['runs'][0]['opt']['feasible'] = False
        cbo_row['opt_feasible_count'] -= 1
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_engine_cbo_feasible_contradiction', mut_v8a_eng_cbo_feas)

    # 16. ARD sweep witness tampering (A05/F02)
    def mut_v8a_ard_wit(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['ard_sweep'][0]['cadences'][0]['runs'][0]['best_x'][0] = 1.99
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_ard_sweep_witness_tamper', mut_v8a_ard_wit)

    # 17. Batch diversity W/T/L mismatch vs raw per-seed scores
    def mut_v8a_div_wtl(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        w, t, l = d['batch_diversity_ab'][0]['schur_vs_prior_kernel_wtl']
        d['batch_diversity_ab'][0]['schur_vs_prior_kernel_wtl'] = [w + 1, t, max(0, l - 1)]
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_batch_div_forged_wtl', mut_v8a_div_wtl)

    # 18. Batch diversity forged deterministic bootstrap 95% CI (A01)
    def mut_v8a_div_ci(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['batch_diversity_ab'][0]['schur_vs_prior_stats']['norm_paired_diff_ci95'][0] -= 0.15
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_batch_div_forged_bootstrap_ci', mut_v8a_div_ci)

    # 19. Batch diversity zero intra-batch distance when post_lhs_batches > 0 (F03)
    def mut_v8a_div_dist(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['batch_diversity_ab'][0]['modes']['posterior_schur']['runs'][0]['mean_min_norm_dist'] = 0.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_batch_div_zero_dist_nonzero_batches', mut_v8a_div_dist)

    # 20. Batch diversity witness tampering (F02)
    def mut_v8a_div_wit(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['batch_diversity_ab'][0]['modes']['prior_kernel']['runs'][0]['best_x'][0] = 0.01
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_batch_div_witness_tamper', mut_v8a_div_wit)

    # 21. Constrained plateau witness tampering (F02)
    def mut_v8a_plat_wit(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['constrained_plateau_ab'][0]['runs'][0]['opt_mixed']['best_x'][0] = 0.99
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_plateau_witness_tamper', mut_v8a_plat_wit)

    # 22. Constrained plateau non-null first_feasible_eval on infeasible run
    def mut_v8a_plat_ffe(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['constrained_plateau_adversarial'][-1]['runs'][0]['opt_pure']['first_feasible_eval'] = 12
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_plateau_infeasible_with_first_eval', mut_v8a_plat_ffe)

    # 23. Timed reactivity causal violation (completed_before > started_before, A03)
    def mut_v8a_tr_causal(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        run = d['timed_reactivity_ab'][0]['runs'][0]['opt']
        run['completed_before_deadline'] = run['started_before_deadline'] + 1
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_timed_react_causal_violation', mut_v8a_tr_causal)

    # 24. Wallclock >1 serial straddling evaluation violation (F06)
    def mut_v8a_wc_straddle(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        run = d['equal_wallclock_ab'][0]['runs'][0]['opt']
        run['completed_before_deadline'] = max(0, run['evaluations'] - 3)
        run['completed_after_deadline'] = run['evaluations'] - run['completed_before_deadline']
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_wallclock_straddle_violation', mut_v8a_wc_straddle)

    # 25. Wallclock tampered admissible witness (F06)
    def mut_v8a_wc_wit(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['equal_wallclock_ab'][0]['runs'][0]['opt']['admissible_x'][0] = 0.99
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_wallclock_admissible_witness_tamper', mut_v8a_wc_wit)

    # 26. Timed reactivity Schur forged total_started_after_deadline (A03)
    def mut_v8a_tr_schur_sa(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['timed_reactivity_schur'][0]['total_started_after_deadline'] = 9
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_timed_react_schur_forged_sa', mut_v8a_tr_schur_sa)

    # 27. Batch tie-break ablation mismatched cell identity (D02)
    def mut_v8a_tb_id(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['batch_tiebreak_ablation'][0]['cells']['posterior_schur_tb1']['runs'][0]['tiebreak_override'] = 0
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_tiebreak_cell_identity_mismatch', mut_v8a_tb_id)

    # 28. Tampered docs/REPORT-V8-0a.md caught by --check-md
    def mut_v8a_md(sb: Path):
        p = sb / 'docs/REPORT-V8-0a.md'
        p.write_text(p.read_text() + '\n<!-- tampered -->\n')
    expect_rejected(lambda sb, optimize=True: run_v8_0a_check(sb, optimize=optimize, check_md=True),
                    'v8a_report_md_out_of_sync', mut_v8a_md)

    # 29. R2-D01: Forged nested budget_ms in timed_reactivity_ab
    def mut_v8a_tr_nested_budget(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['timed_reactivity_ab'][0]['runs'][0]['opt']['budget_ms'] = 9.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_tr_nested_budget_mismatch', mut_v8a_tr_nested_budget)

    # 30. R2-D01: Forged nested delay_us in equal_wallclock_ab
    def mut_v8a_wc_nested_delay(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['equal_wallclock_ab'][0]['runs'][0]['opt']['delay_us'] = 250
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_wc_nested_delay_mismatch', mut_v8a_wc_nested_delay)

    # 31. R2-D01: Forged nested benchmark in equal_wallclock_ab
    def mut_v8a_wc_nested_bench(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['equal_wallclock_ab'][0]['runs'][0]['opt']['benchmark'] = 'ackley10'
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_wc_nested_bench_mismatch', mut_v8a_wc_nested_bench)

    # 32. R2-D01: Inverted optimization direction in equal_wallclock_ab
    def mut_v8a_wc_inv_dir(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['equal_wallclock_ab'][0]['direction'] = 'max'
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_wc_inverted_direction', mut_v8a_wc_inv_dir)

    # 33. R2-D02: Tampered post-return final_x witness in equal_wallclock_ab
    def mut_v8a_wc_final_wit(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['equal_wallclock_ab'][0]['runs'][0]['opt']['final_x'][0] = 0.99
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_wc_final_witness_tamper', mut_v8a_wc_final_wit)

    # 34. R2-D02: Post-return SA-MOEA/D all_pareto failing to dominate admissible_pareto
    def mut_v8a_wc_samo_dom(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        row = next(r for r in d['equal_wallclock_ab'] if r['engine'] == 'sa_moead' and r['budget_ms'] == 50.0)
        run = row['runs'][0]['opt']
        # Replace all_pareto with single weak valid point [0.9, 1, 1, 1, 1, 1] -> f=(0.9, 7.0) => HV=0 < admissible HV
        wx = [0.9, 1.0, 1.0, 1.0, 1.0, 1.0]
        wf = [0.9, 10.0 * (1.0 - (0.09 ** 0.5))]
        run['all_pareto_x'] = [wx]
        run['all_pareto_f'] = [wf]
        run['final_score'] = 0.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_wc_samo_final_hv_below_admissible', mut_v8a_wc_samo_dom)

    # 35. R2-D03: Physically impossible eval_ms > search_ms in equal_wallclock_ab
    def mut_v8a_wc_eval_gt_search(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        run = d['equal_wallclock_ab'][0]['runs'][0]['opt']
        run['eval_ms'] = float(run['search_ms']) * 3.0 + 5.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_wc_eval_gt_search', mut_v8a_wc_eval_gt_search)

    # 36. R2-D04: delta_real_eval_calls mismatch vs delta_engine_evaluations in timed_reactivity_ab
    def mut_v8a_tr_delta_eval(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['timed_reactivity_ab'][0]['runs'][0]['opt']['delta_real_eval_calls'] += 1
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_tr_delta_eval_mismatch', mut_v8a_tr_delta_eval)

    # 37. R2-D05: SA-MOEA/D recorded_admissible_evaluations mismatch vs completed_before_deadline
    def mut_v8a_wc_rec_adm(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        row = next(r for r in d['equal_wallclock_ab'] if r['engine'] == 'sa_moead')
        row['runs'][0]['opt']['recorded_admissible_evaluations'] += 1
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_wc_samo_recorded_adm_mismatch', mut_v8a_wc_rec_adm)

    # 38. R2-A01: Vacuous warm-screening run with delta_tiles_started == 0
    def mut_v8a_warm_vacuous(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        run = d['warm_screening_ab'][0]['runs'][0]['opt']
        run['delta_tiles_started'] = 0
        run['delta_tiles_completed'] = 0
        run['delta_tiles_cancelled'] = 0
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_warm_screen_vacuous_zero_tiles', mut_v8a_warm_vacuous)

    # 39. R2-A01: Warm-screening secretly performing a GP refit inside the timed window
    def mut_v8a_warm_refit(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        run = d['warm_screening_ab'][0]['runs'][0]['opt']
        run['delta_gp_fit_attempts'] = 1
        run['delta_gp_fits'] = 1
        run['delta_gp_full_fits'] = 1
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_warm_screen_hidden_refit', mut_v8a_warm_refit)

    # 40. R2-B02: Mid-append per-probe drift (cancelling error in aggregate checksum, caught by probe parity!)
    def mut_v8a_probe_drift(sb: Path):
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location('v8_0a_report', REPO / 'benchmarks/v8_0a/report.py')
        _v8rep = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_v8rep)
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        rec = d['gp_ablation'][0]['variants']['v8_inc_scalar']['reps'][0]
        rec['probe_mid_mu'][0] += 1e-6
        rec['probe_mid_mu'][1] -= 1e-6  # cancels in aggregate sum, caught strictly by per-probe parity!
        rec['probe_bit_digest'] = _v8rep.fnv1a_double_bits_py([
            rec['probe_mid_mu'], rec['probe_mid_var'], rec['probe_fin_mu'], rec['probe_fin_var'],
        ])
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_gp_ablation_per_probe_drift', mut_v8a_probe_drift)

    # 41. P1 #2: Nulling final_score / final_feasible on non-empty equal_wallclock_ab run to evade post-return check
    def mut_v8a_wc_null_final(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        run = d['equal_wallclock_ab'][0]['runs'][0]['opt']
        run['final_score'] = None
        run['final_feasible'] = False
        run.pop('final_x', None)
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_wc_null_final_evasion', mut_v8a_wc_null_final)

    # 42. P1 #3: Overshoot erasure by forging search_ms = 0.0 on warm_screening_ab
    def mut_v8a_warm_erase_ov(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        row = d['warm_screening_ab'][3]  # bo_m M=2048
        for x in row['runs']:
            x['base']['search_ms'] = 0.0
            x['base']['eval_ms'] = 0.0
            x['base']['overshoot_ms'] = 0.0
        row['base_median_overshoot_ms'] = 0.0
        row['base_max_overshoot_ms'] = 0.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_warm_screen_overshoot_erasure', mut_v8a_warm_erase_ov)

    # 43. P2 #8: Forged Schur updates on warm_screening_schur run with zero selection entries
    def mut_v8a_schur_forged_upd(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        row = next(r for r in d['warm_screening_schur'] if r['param'] == 256 and r['budget_ms'] == 0.1)
        row['runs'][0]['delta_schur_updates_started'] = 100
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_warm_schur_forged_updates', mut_v8a_schur_forged_upd)

    # 44. P2 #9: Negative search_ms in ard_sweep
    def mut_v8a_ard_neg_ms(sb: Path):
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        d['ard_sweep'][0]['cadences'][0]['runs'][0]['search_ms'] = -1.0
        p.write_text(json.dumps(d))
    expect_rejected(run_v8_0a_check, 'v8a_ard_sweep_negative_search_ms', mut_v8a_ard_neg_ms)

    # Positive integrity check 6 (V8.0a): authentic unfavorable 0/10 feasible plateau row with valid infeasible witnesses MUST BE ACCEPTED!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_sandbox(Path(td_raw))
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        row = d['constrained_plateau_ab'][1]  # mixed_plateau_4d
        inf_x = [0.8, 0.8, 0.8, 0.8]
        inf_g = [1.0, 0.8 - 0.36, 0.8 - 0.36]
        inf_viol = sum(inf_g)
        inf_obj = sum((v - 0.2) ** 2 for v in inf_x)
        for x in row['runs']:
            s = x['opt_mixed']
            s['feasible'] = False
            s['first_feasible_eval'] = None
            s['best_x'] = inf_x
            s['best_g'] = inf_g
            s['best_violation'] = inf_viol
            s['best_score'] = inf_obj
        row['opt_mixed_feasible_count'] = 0
        row['opt_mixed_median_first_feasible_eval'] = None
        p.write_text(json.dumps(d))
        r_ok = run_v8_0a_check(sb, optimize=True)
        if r_ok.returncode != 0:
            raise SystemExit(f'Authentic unfavorable V8.0a 0/10 plateau row was wrongly rejected:\n{r_ok.stderr}')
        print('[ACCEPTED] v8a_authentic_zero_feasible_plateau_row: PASS (integrity != forced wins)')

    # Positive integrity check 7 (V8.0a, F03): legitimate post_lhs_batches == 0 with mean_min_norm_dist == 0.0 MUST BE ACCEPTED!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_sandbox(Path(td_raw))
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        md = d['batch_diversity_ab'][0]['modes']['prior_kernel']
        for x in md['runs']:
            x['post_lhs_batches'] = 0
            x['mean_min_norm_dist'] = 0.0
        md['mean_min_norm_dist'] = 0.0
        p.write_text(json.dumps(d))
        r_ok = run_v8_0a_check(sb, optimize=True)
        if r_ok.returncode != 0:
            raise SystemExit(f'Authentic V8.0a post_lhs_batches==0 row was wrongly rejected:\n{r_ok.stderr}')
        print('[ACCEPTED] v8a_authentic_zero_post_lhs_batches: PASS (F03)')

    # Positive integrity check 8 (V8.0a, F06/R2-D03): authentic missing-admissible equal_wallclock_ab row (0 completed before deadline) MUST BE ACCEPTED!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_sandbox(Path(td_raw))
        p = sb / 'benchmarks/v8_0a/results.json'
        d = json.loads(p.read_text())
        row = d['equal_wallclock_ab'][0]
        for x in row['runs']:
            s = x['opt']
            s['evaluations'] = 1
            s['real_eval_calls'] = 1
            s['started_before_deadline'] = 1
            s['started_after_deadline'] = 0
            s['completed_before_deadline'] = 0
            s['completed_after_deadline'] = 1
            s['search_ms'] = float(row['budget_ms']) + 0.05
            s['eval_ms'] = 0.05
            s['overshoot_ms'] = 0.05
            s['total_ms'] = float(s['build_ms']) + float(s['search_ms']) + float(s['extract_ms'])
            s['has_admissible'] = False
            s['admissible_feasible'] = False
            s['admissible_score'] = None
            s['admissible_violation'] = None
            s.pop('admissible_x', None)
        row['opt_admissible_feasible_count'] = 0
        row['opt_median_admissible_score'] = None
        row['opt_median_completed_before'] = 0.0
        row['opt_total_started_after_deadline'] = 0
        row['opt_max_overshoot_ms'] = 0.05
        p.write_text(json.dumps(d))
        r_ok = run_v8_0a_check(sb, optimize=True)
        if r_ok.returncode != 0:
            raise SystemExit(f'Authentic V8.0a missing-admissible wallclock row was wrongly rejected:\n{r_ok.stderr}')
        print('[ACCEPTED] v8a_authentic_missing_admissible_wallclock: PASS (F06)')

    # === PART 7: 51 V8.0b LIVE MUTATIONS + 2 FROZEN-TREE GUARDS + 7 POSITIVE ACCEPTANCE TESTS ===
    def expect_live_v8b_rejected(name: str, mutate_fn, check_md: bool = False, strict_qual: bool = False) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            sb = make_live_sandbox(Path(td_raw))
            mutate_fn(sb)
            r = run_v8_0b_check(sb, optimize=True, check_md=check_md, strict_qual=strict_qual)
            if r.returncode == 0:
                raise SystemExit(f'MUTATION SURVIVED ({name}): v8_0b/report.py -O failed to reject tampering!')
            if 'ValueError' not in r.stderr:
                raise SystemExit(f'MUTATION ({name}) failed unexpectedly without ValueError:\n{r.stderr}')
            print(f'[KILLED] {name}: {r.stderr.strip().splitlines()[-1]}')

    # 1. Live header tamper on include/ga/batch.hpp
    def mut_v8b_hdr(sb: Path):
        p = sb / 'include/ga/batch.hpp'
        p.write_text(p.read_text() + '\n// tampered\n')
    expect_live_v8b_rejected('v8b_live_header_tamper', mut_v8b_hdr)

    # 2. Live qual.cpp tamper
    def mut_v8b_qual(sb: Path):
        p = sb / 'benchmarks/v8_0b/qual.cpp'
        p.write_text(p.read_text() + '\n// tampered\n')
    expect_live_v8b_rejected('v8b_qual_cpp_tamper', mut_v8b_qual)

    # 3. Identical baseline and opt binary SHA-256
    def mut_v8b_same_bin(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['provenance']['baseline_binary_sha256'] = d['provenance']['opt_binary_sha256']
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_same_base_opt_bin_sha', mut_v8b_same_bin)

    # 4. Wrong baseline Git SHA
    def mut_v8b_bad_git_sha(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['provenance']['baseline_git_sha'] = 'a' * 40
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_wrong_baseline_git_sha', mut_v8b_bad_git_sha)

    # 5. Non-zero post-warmup allocations on fixed-width persistent pool (qualification gate)
    def mut_v8b_pool_alloc(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['pool_ab'][3]['runs'][0]['pers']['post_warmup_allocs'] = 1
        d['pool_ab'][3]['max_post_warmup_allocs_pers'] = 1
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_pool_nonzero_post_warmup_allocs', mut_v8b_pool_alloc, strict_qual=True)

    # 6. Persistent pool spawned > 1 time on fixed-width case
    def mut_v8b_pool_spawns(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['pool_ab'][3]['runs'][0]['pers']['pool_spawns'] = 2
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_pool_wrong_spawn_count', mut_v8b_pool_spawns)

    # 7. Broken full trajectory parity (tampered x_multiset_xor, D02)
    def mut_v8b_pool_traj_fp(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['pool_ab'][3]['runs'][0]['pers']['x_multiset_xor'] = '0' * 16
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_pool_broken_trajectory_x_multiset_fp', mut_v8b_pool_traj_fp)

    # 8. Forged pool lifecycle speedup aggregate (D03)
    def mut_v8b_pool_speedup(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['pool_ab'][3]['lifecycle_speedup_vs_base'] += 0.5
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_pool_forged_lifecycle_speedup', mut_v8b_pool_speedup)

    # 9. Broken AB/BA ordering in pool_ab
    def mut_v8b_pool_order(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['pool_ab'][3]['runs'][1]['order'] = ['seq', 'base', 'ephem', 'pers']
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_pool_abba_order_tamper', mut_v8b_pool_order)

    # 10. Negative surrogate_queries in pool_ab despite matching parity
    def mut_v8b_pool_neg_sq(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        r0 = d['pool_ab'][3]['runs'][0]
        for k in ('seq', 'base', 'ephem', 'pers'):
            r0[k]['surrogate_queries'] = -1
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_pool_negative_surrogate_queries', mut_v8b_pool_neg_sq)

    # 11. Event trace timestamp monotonicity violation (start_ms < enqueue_ms, G01/G02)
    def mut_v8b_event_mono(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        ev0 = d['bimodal_wallclock_ab'][0]['modes']['async_schur']['runs'][0]['events'][0]
        ev0[4] = max(0.0, ev0[3] - 1.0)
        if ev0[4] >= ev0[3]:
            ev0[3] = ev0[4] + 1.0
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_event_timestamp_monotonicity', mut_v8b_event_mono)

    # 12. Event trace latency lower-bound violation (finish - start < assigned_ms, G02)
    def mut_v8b_event_lat_lb(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        ev0 = d['bimodal_wallclock_ab'][0]['modes']['async_schur']['runs'][0]['events'][0]
        ev0[2] = 50.0  # assigned 50 ms on a 20 ms job
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_event_latency_lower_bound', mut_v8b_event_lat_lb)

    # 13. Event trace observed concurrency > W=q violation (G02)
    def mut_v8b_event_conc(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        evs = d['bimodal_wallclock_ab'][0]['modes']['async_schur']['runs'][0]['events']
        # Force 5 events to overlap simultaneously on q=4
        for i in range(5):
            evs[i][3] = 0.0
            evs[i][4] = 0.1
            evs[i][5] = 25.0
            evs[i][6] = 25.1
            evs[i][7] = 25.2
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_event_concurrency_exceeds_q', mut_v8b_event_conc)

    # 14. Impossible window_utilization > 1.0 (G02)
    def mut_v8b_bimodal_util(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        r0 = d['bimodal_wallclock_ab'][0]['modes']['async_prior']['runs'][0]
        r0['window_busy_ms_sum'] = r0['q'] * r0['budget_ms'] * 1.05
        r0['window_utilization'] = 1.05
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_bimodal_impossible_window_util', mut_v8b_bimodal_util)

    # 15. Tampered bimodal physical admissible witness vector
    def mut_v8b_bimodal_witness(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['bimodal_wallclock_ab'][0]['modes']['async_schur']['runs'][0]['phys_admissible_x'][0] = 0.999
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_bimodal_phys_admissible_witness_tamper', mut_v8b_bimodal_witness)

    # 16. Post-return final_score worse than phys_admissible_score
    def mut_v8b_bimodal_final_worse(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        r0 = d['bimodal_wallclock_ab'][0]['modes']['async_prior']['runs'][0]
        r0['final_x'] = [0.0] * 6
        r0['final_score'] = -0.0008398694453816348
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_bimodal_final_worse_than_phys_adm', mut_v8b_bimodal_final_worse)

    # 17. phys_admissible_score worse than committed_admissible_score (E03 causal order)
    def mut_v8b_bimodal_phys_worse_comm(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        r0 = d['bimodal_wallclock_ab'][0]['modes']['sync_prior']['runs'][0]
        r0['phys_admissible_x'] = [0.0] * 6
        r0['phys_admissible_score'] = -0.0008398694453816348
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_bimodal_phys_worse_than_committed', mut_v8b_bimodal_phys_worse_comm)

    # 18. Token conservation violation in bimodal async run (G03)
    def mut_v8b_bimodal_tok_cons(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['bimodal_wallclock_ab'][0]['modes']['async_prior']['runs'][0]['async_proposals_issued'] += 1
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_bimodal_token_conservation', mut_v8b_bimodal_tok_cons)

    # 19. Forged throughput ratio aggregate
    def mut_v8b_bimodal_ratio(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['bimodal_wallclock_ab'][0]['throughput_ratio_async_prior_vs_sync_prior'] += 1.0
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_bimodal_throughput_ratio_tamper', mut_v8b_bimodal_ratio)

    # 20. Tautological dispatch_delay_probe (0 detected despite 15ms injected delay, E01)
    def mut_v8b_probe_taut(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        pr = d['dispatch_delay_probe']
        for ev in pr['events']:
            if ev[3] > pr['budget_ms']:
                ev[3] = pr['budget_ms'] - 1.0
        pr['dispatched_after_deadline'] = 0
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_dispatch_delay_probe_zero_detected', mut_v8b_probe_taut, strict_qual=True)

    # 21. Tampered exact discrete busy_ms_sum (must equal 690.0)
    def mut_v8b_discrete_busy_sum(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['discrete_async_ab'][0]['modes']['async_schur']['runs'][0]['sim_worker_busy_ms_sum'] = 500.0
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_discrete_busy_sum_tamper', mut_v8b_discrete_busy_sum)

    # 22. Impossible discrete makespan (1 ms -> 172.5 utilization)
    def mut_v8b_discrete_impossible_makespan(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        r0 = d['discrete_async_ab'][0]['modes']['async_schur']['runs'][0]
        r0['sim_makespan_ms'] = 1.0
        r0['sim_worker_utilization'] = 690.0 / (4.0 * 1.0)
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_discrete_impossible_makespan', mut_v8b_discrete_impossible_makespan)

    # 23. Tampered discrete Rosenbrock10 witness vector
    def mut_v8b_discrete_witness(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['discrete_async_ab'][-1]['modes']['async_schur']['runs'][0]['best_x'][1] = -1.9
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_discrete_witness_tamper', mut_v8b_discrete_witness)

    # 24. Forged discrete bootstrap 95% CI (F01)
    def mut_v8b_discrete_ci(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['discrete_async_ab'][0]['stats_async_schur_vs_async_prior']['norm_diff_ci95'][0] -= 0.25
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_discrete_forged_bootstrap_ci', mut_v8b_discrete_ci)

    # 25. Forged q=1 bit_identical_trajectory flag (F02)
    def mut_v8b_q1_flag(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['discrete_q1_control'][1]['pairs'][0]['bit_identical_trajectory'] = True
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_q1_forged_bit_identical_flag', mut_v8b_q1_flag)

    # 26. Hidden GP refit inside warm-screening timed_busy_cancel (qualification gate)
    def mut_v8b_timed_refit(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['timed_busy_cancel'][0]['runs'][0]['delta_gp_fit_attempts'] = 1
        d['timed_busy_cancel'][0]['total_gp_fit_attempts'] = 1
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_timed_busy_hidden_refit', mut_v8b_timed_refit, strict_qual=True)

    # 27. Tile conservation violation in timed_busy_cancel
    def mut_v8b_timed_tile(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['timed_busy_cancel'][0]['runs'][0]['delta_tiles_completed'] += 1
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_timed_busy_tile_conservation', mut_v8b_timed_tile)

    # 28. Busy-factor phase conservation violation in timed_busy_cancel (B03)
    def mut_v8b_timed_bfac(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        r0 = d['timed_busy_cancel'][2]['runs'][0]
        r0['delta_busy_factor_started'] = 0
        r0['delta_busy_factor_completed'] = 1
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_timed_busy_factor_conservation', mut_v8b_timed_bfac)

    # 29. Mutually exclusive produced_token=true + cancelled tile in timed_busy_cancel
    def mut_v8b_timed_mutually_exclusive(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        r0 = d['timed_busy_cancel'][0]['runs'][0]
        r0['produced_token'] = True
        r0['delta_issued'] = 1
        r0['active_after'] = r0['active_before'] + 1
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_timed_busy_mutually_exclusive', mut_v8b_timed_mutually_exclusive)

    # 30. Overshoot erasure in timed_busy_cancel
    def mut_v8b_timed_ov(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        r0 = d['timed_busy_cancel'][2]['runs'][0]
        r0['overshoot_ms'] = 0.0
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_timed_busy_overshoot_erasure', mut_v8b_timed_ov)

    # 31. Non-zero fp_mismatches in late_reply_stress (G04 qualification gate)
    def mut_v8b_late_fp_mismatch(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['late_reply_stress'][0]['runs'][0]['fp_mismatches'] = 1
        d['late_reply_stress'][0]['total_fp_mismatches'] = 1
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_late_reply_fp_mismatch', mut_v8b_late_fp_mismatch, strict_qual=True)

    # 32. Missed strict tell() rejection in late_reply_stress
    def mut_v8b_late_reject(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['late_reply_stress'][0]['runs'][0]['strict_tell_rejects'] -= 1
        d['late_reply_stress'][0]['total_strict_rejects'] -= 1
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_late_reply_missed_reject', mut_v8b_late_reject)

    # 33. Broken v8_0b_nonregression bit-exact trajectory vs V8.0a (H03)
    def mut_v8b_nonreg_drift(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['v8_0b_nonregression'][0]['runs'][0]['opt']['x_multiset_xor'] = 'f' * 16
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_nonregression_trajectory_drift', mut_v8b_nonreg_drift)

    # 34. Out-of-sync docs/REPORT-V8-0b.md rejected by --check-md
    def mut_v8b_md_sync(sb: Path):
        p = sb / 'docs/REPORT-V8-0b.md'
        p.write_text(p.read_text() + '\nTampered footnote.\n')
    expect_live_v8b_rejected('v8b_report_md_out_of_sync', mut_v8b_md_sync, check_md=True)

    # 35. Worse-than-actual valid admissible witness when better event unambiguously completed <= T (Codex #1)
    def mut_v8b_worse_adm_witness(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        r0 = d['bimodal_wallclock_ab'][0]['modes']['async_prior']['runs'][0]
        r0['phys_admissible_x'] = [0.0] * 6
        r0['phys_admissible_score'] = -0.0008398694453816348
        r0['committed_admissible_x'] = [0.0] * 6
        r0['committed_admissible_score'] = -0.0008398694453816348
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_worse_admissible_witness_codex1', mut_v8b_worse_adm_witness)

    # 36. Unverified all_state_preserved=true masking false state_fp_unchanged in timed_busy_cancel (Codex #2)
    def mut_v8b_masked_state_fp(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['timed_busy_cancel'][0]['runs'][0]['state_fp_unchanged'] = False
        d['timed_busy_cancel'][0]['all_state_preserved'] = True
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_masked_state_fp_unchanged_codex2', mut_v8b_masked_state_fp)

    # 37. Negative assigned_ms or profile mismatch in event trace (Codex #4)
    def mut_v8b_neg_assigned_ms(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['bimodal_wallclock_ab'][0]['modes']['async_prior']['runs'][0]['events'][0][2] = -1.0
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_event_negative_assigned_ms_codex4', mut_v8b_neg_assigned_ms)

    # 38. Forged 0 max_observed_concurrency on non-empty event trace (Codex #5)
    def mut_v8b_forged_zero_conc(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['bimodal_wallclock_ab'][0]['modes']['async_prior']['runs'][0]['max_observed_concurrency'] = 0
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_forged_zero_concurrency_codex5', mut_v8b_forged_zero_conc)

    # 39. Sync barrier overlap mutation (next batch enqueued before previous commit, Codex #5)
    def mut_v8b_sync_barrier_overlap(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        r0 = d['bimodal_wallclock_ab'][0]['modes']['sync_prior']['runs'][0]
        # Shift batch 1 enqueue earlier than batch 0 commit
        for i in range(4, 8):
            r0['events'][i][3] = max(0.0, r0['events'][0][7] - 5.0)
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_sync_barrier_overlap_codex5', mut_v8b_sync_barrier_overlap)

    # 40. Ordered commit sequence drift between persistent pool and sequential run (R2-B01)
    def mut_v8b_ordered_commit_drift(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        r0 = d['pool_ab'][3]['runs'][0]
        r0['pers']['commit_order_fp'] = 'deadbeef01234567'
        r0['ordered_commit_parity_pers_vs_seq'] = False
        d['pool_ab'][3]['all_ordered_commit_parity'] = False
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_pool_ordered_commit_drift_r2b01', mut_v8b_ordered_commit_drift, strict_qual=True)

    # 41. Physical attempt/success/failure conservation violation in exc_recovery (R2-B02)
    def mut_v8b_exc_fail_cons(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        exc_row = [row for row in d['v8_0b_nonregression'] if row['subtest'] == 'exc_recovery'][0]
        exc_row['runs'][0]['opt']['real_eval_attempts'] -= 1
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_nonreg_exc_failure_conservation_r2b02', mut_v8b_exc_fail_cons)

    # 42. Score tampering on a non-winning event (R2-C01)
    def mut_v8b_nonwinner_score(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        r0 = d['bimodal_wallclock_ab'][0]['modes']['async_prior']['runs'][0]
        # Pick an event whose score is strictly worse than final_score
        for ev in r0['events']:
            if float(ev[8]) > float(r0['final_score']) + 1e-3:
                ev[8] = float(ev[8]) + 0.01
                break
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_event_nonwinner_score_tamper_r2c01', mut_v8b_nonwinner_score)

    # 43. Single coordinate tampering on an event (R2-C01)
    def mut_v8b_event_coord_tamper(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        r0 = d['bimodal_wallclock_ab'][0]['modes']['async_prior']['runs'][0]
        x0 = float(r0['events'][0][10][0])
        r0['events'][0][10][0] = x0 + 0.05 if x0 < 0.9 else x0 - 0.05
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_event_coord_tamper_r2c01', mut_v8b_event_coord_tamper)

    # 44. Coordinate permutation between two events with distinct scores (R2-C01)
    def mut_v8b_event_coord_perm(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        r0 = d['bimodal_wallclock_ab'][0]['modes']['async_prior']['runs'][0]
        evs = r0['events']
        for j in range(1, len(evs)):
            if abs(float(evs[0][8]) - float(evs[j][8])) > 1e-4:
                evs[0][10], evs[j][10] = evs[j][10], evs[0][10]
                break
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_event_coord_permutation_r2c01', mut_v8b_event_coord_perm)

    # 45. Fast/slow inversion on spatial_x0_1_20 profile despite matching timing sums (R2-C01)
    def mut_v8b_spatial_invert(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        sp_row = [row for row in d['latency_regimes_ab'] if row['profile'] == 'spatial_x0_1_20'][0]
        r0 = sp_row['modes']['async_prior']['runs'][0]
        # Pick a fast event (x[0] < 0.75) and invert it to slow (assigned_ms=20, is_slow=1) with consistent durations!
        for ev in r0['events']:
            if ev[1] == 0:
                ev[1] = 1
                ev[2] = 20.0
                ev[5] = max(float(ev[5]), float(ev[4]) + 20.1)
                ev[6] = max(float(ev[6]), float(ev[5]) + 0.05)
                ev[7] = max(float(ev[7]), float(ev[6]) + 0.05)
                r0['fast_jobs'] -= 1
                r0['slow_jobs'] += 1
                r0['wall_ms'] = max(float(r0['wall_ms']), float(ev[7]) + 0.5)
                r0['worker_busy_ms_sum'] = sum(float(e[5]) - float(e[4]) for e in r0['events'])
                r0['window_busy_ms_sum'] = sum(max(0.0, min(float(e[5]), 120.0) - min(float(e[4]), 120.0)) for e in r0['events'])
                r0['full_drain_utilization'] = r0['worker_busy_ms_sum'] / (r0['q'] * r0['wall_ms'])
                r0['window_utilization'] = r0['window_busy_ms_sum'] / (r0['q'] * 120.0)
                break
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_spatial_profile_fast_slow_invert_r2c01', mut_v8b_spatial_invert)

    # 46. Valid out-of-trace witness achieving exact same Ackley10 score via coordinate permutation (R2-C01)
    def mut_v8b_out_of_trace_witness(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        ack_row = [row for row in d['bimodal_wallclock_ab'] if row['bench'] == 'ackley10'][0]
        r0 = ack_row['modes']['async_prior']['runs'][0]
        # Ackley10 is symmetric in all 10 coordinates: reversing final_x gives an EXACT bit-identical score
        # that passes py_eval_ackley10() and min(all_scores), yet is NOT in events!
        perm_x = list(reversed(r0['final_x']))
        assert perm_x != r0['final_x']
        r0['final_x'] = perm_x
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_out_of_trace_valid_witness_r2c01', mut_v8b_out_of_trace_witness)

    # 47. Forged target_phase label in timed_busy_cancel metadata (R2-D01)
    def mut_v8b_wrong_target_phase(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['timed_busy_cancel'][2]['target_phase'] = None
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_timed_busy_wrong_target_phase_r2d01', mut_v8b_wrong_target_phase)

    # 48. Divergent opt physical/engine failure counts in exc_recovery masked by all_bit_exact=True (Codex R2 #2)
    def mut_v8b_exc_count_drift_codex2(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        exc_row = [row for row in d['v8_0b_nonregression'] if row['subtest'] == 'exc_recovery'][0]
        ro = exc_row['runs'][0]['opt']
        ro['eval_attempts'] += 100
        ro['eval_failed'] += 100
        ro['real_eval_attempts'] += 100
        ro['real_eval_failures'] += 100
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_nonreg_exc_count_drift_codex2', mut_v8b_exc_count_drift_codex2)

    # 49. Impossible async coordinator refill schedule (q+1 proposals concurrently in-flight, Codex R2 #3)
    def mut_v8b_impossible_inflight_codex3(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        r0 = d['bimodal_wallclock_ab'][0]['modes']['async_prior']['runs'][0]
        # Shift event 4 enqueue timestamp earlier than event 0 commit so 5 proposals overlap [enq, cmt] with q=4!
        r0['events'][4][3] = float(r0['events'][3][3]) + 0.001
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_async_impossible_in_flight_refill_codex3', mut_v8b_impossible_inflight_codex3)

    # 50. Strictly inferior serialized final incumbent within old 1e-10 tolerance (Codex R2 #4)
    def mut_v8b_inferior_incumbent_codex4(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        import importlib.util as _ilu2
        _sp2 = _ilu2.spec_from_file_location('v8b_rep_c4', str(REPO / 'benchmarks/v8_0b/report.py'))
        _m2 = _ilu2.module_from_spec(_sp2)
        assert _sp2.loader is not None
        _sp2.loader.exec_module(_m2)
        r0 = d['bimodal_wallclock_ab'][0]['modes']['async_prior']['runs'][0]
        # Pick a post-deadline event (or any event) and set its coords to a tiny 1e-12 perturbation of final_x
        # that achieves a strictly better score by ~1e-12 while leaving final_score unchanged!
        ev_t = r0['events'][-1]
        fx = list(r0['final_x'])
        fsc = float(r0['final_score'])
        cand_best = None
        for step in (1e-12, -1e-12, 5e-12, -5e-12):
            for dim in range(6):
                px = list(fx)
                px[dim] = min(1.0, max(0.0, px[dim] + step))
                psc = _m2.py_eval_hartmann6(px)
                if psc < fsc and abs(psc - fsc) < 1e-10:
                    cand_best = (px, psc)
                    break
            if cand_best is not None:
                break
        assert cand_best is not None
        ev_t[10] = cand_best[0]
        ev_t[8] = cand_best[1]
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_inferior_serialized_incumbent_codex4', mut_v8b_inferior_incumbent_codex4)

    # 51. Contradictory timed_busy_cancel: factor_cancelled > 0 with delta_schur_cancellations == 0 (Codex R2 #6)
    def mut_v8b_missing_schur_cancel_codex6(sb: Path):
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        row = d['timed_busy_cancel'][2]
        for r in row['runs']:
            r['delta_schur_cancellations'] = 0
        row['total_schur_cancellations'] = 0
        p.write_text(json.dumps(d))
    expect_live_v8b_rejected('v8b_timed_busy_missing_schur_cancel_codex6', mut_v8b_missing_schur_cancel_codex6)

    # 40. Frozen-tree guard catches tampering of frozen historical docs/REPORT-V8-0a.md against 4c87f96
    with tempfile.TemporaryDirectory() as td_raw:
        sb = Path(td_raw) / 'repo'
        for rel in ('tools', 'codingame', 'benchmarks', 'docs'):
            shutil.copytree(REPO / rel, sb / rel)
        (sb / '.git').symlink_to(REPO / '.git')
        p = sb / 'docs/REPORT-V8-0a.md'
        p.write_text(p.read_text() + '\n# tampered frozen doc\n')
        r = subprocess.run([sys.executable, '-O', str(sb / 'tools/verify_frozen_reports.py'), '--repo', str(sb)],
                           capture_output=True, text=True)
        if r.returncode == 0 or 'ValueError' not in r.stderr:
            raise SystemExit(f'MUTATION SURVIVED (frozen_historical_doc_tamper):\n{r.stderr}')
        print(f'[KILLED] frozen_historical_doc_tamper: {r.stderr.strip().splitlines()[-1]}')

    # 41. Frozen-tree guard catches unexpected extra file in frozen directory
    with tempfile.TemporaryDirectory() as td_raw:
        sb = Path(td_raw) / 'repo'
        for rel in ('tools', 'codingame', 'benchmarks', 'docs'):
            shutil.copytree(REPO / rel, sb / rel)
        (sb / '.git').symlink_to(REPO / '.git')
        (sb / 'benchmarks/v8_0a/extra.json').write_text('{}\n')
        r = subprocess.run([sys.executable, '-O', str(sb / 'tools/verify_frozen_reports.py'), '--repo', str(sb)],
                           capture_output=True, text=True)
        if r.returncode == 0 or 'ValueError' not in r.stderr:
            raise SystemExit(f'MUTATION SURVIVED (frozen_extra_file_in_dir):\n{r.stderr}')
        print(f'[KILLED] frozen_extra_file_in_dir: {r.stderr.strip().splitlines()[-1]}')

    # 42-43. Frozen-tree guards for the V8.0b/V8.1 era (frozen against 71f11d5 when V8.2 advanced include/)
    def _frozen_guard(name: str, mutate) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            sb = Path(td_raw) / 'repo'
            for rel in ('tools', 'codingame', 'benchmarks', 'docs'):
                shutil.copytree(REPO / rel, sb / rel)
            (sb / '.git').symlink_to(REPO / '.git')
            mutate(sb)
            r = subprocess.run([sys.executable, '-O', str(sb / 'tools/verify_frozen_reports.py'), '--repo', str(sb)],
                               capture_output=True, text=True)
            if r.returncode == 0 or 'ValueError' not in r.stderr or FROZEN_V8_1_COMMIT[:12] not in r.stderr:
                raise SystemExit(f'MUTATION SURVIVED ({name}):\n{r.stderr}')
            print(f'[KILLED] {name}: {r.stderr.strip().splitlines()[-1]}')

    def _tamper_v81_doc(sb: Path) -> None:
        p = sb / 'docs/REPORT-V8-1.md'
        p.write_text(p.read_text() + '\n# tampered frozen doc\n')
    _frozen_guard('frozen_v8_1_doc_tamper', _tamper_v81_doc)
    _frozen_guard('frozen_v8_0b_extra_file_in_dir',
                  lambda sb: (sb / 'benchmarks/v8_0b/extra.json').write_text('{}\n'))

    # Positive integrity check 9 (V8.0b): physically valid missing-admissible sync row (events all finishing after T) MUST BE ACCEPTED!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_live_sandbox(Path(td_raw))
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        row = d['bimodal_wallclock_ab'][0]  # hartmann6 q=4
        q_val = row['q']
        md = row['modes']['sync_prior']
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location('v8b_report_mod', str(REPO / 'benchmarks/v8_0b/report.py'))
        _v8b_rep = _ilu.module_from_spec(_spec)
        assert _spec.loader is not None
        _spec.loader.exec_module(_v8b_rep)
        for x in md['runs']:
            fx = x['final_x']
            fsc = x['final_score']
            # Construct 4 physically valid events enqueued before T=120, starting at 119.5, finishing at 121.0..140.0
            evs = []
            for i in range(q_val):
                ass = 20.0 if i == 0 else 1.0
                fin = 119.5 + ass + 0.1
                evs.append([i, 1 if i == 0 else 0, ass, 119.0, 119.5, fin, fin + 0.05, 140.0, fsc, 0, list(fx)])
            x['events'] = evs
            x['wall_ms'] = 140.5
            x['worker_busy_ms_sum'] = sum(e[5] - e[4] for e in evs)
            x['window_busy_ms_sum'] = sum(max(0.0, min(e[5], 120.0) - min(e[4], 120.0)) for e in evs)
            x['full_drain_utilization'] = x['worker_busy_ms_sum'] / (q_val * x['wall_ms'])
            x['window_utilization'] = x['window_busy_ms_sum'] / (q_val * 120.0)
            x['max_observed_concurrency'] = q_val
            x['fast_jobs'] = q_val - 1
            x['slow_jobs'] = 1
            x['dispatched_after_deadline'] = 0
            x['started_before_deadline'] = q_val
            x['started_after_deadline'] = 0
            x['completed_before_deadline'] = 0
            x['completed_after_deadline'] = q_val
            x['committed_before_deadline'] = 0
            x['total_completed'] = q_val
            x['evaluations'] = q_val
            x['has_phys_admissible'] = False
            x['phys_admissible_score'] = None
            x.pop('phys_admissible_x', None)
            x['has_committed_admissible'] = False
            x['committed_admissible_score'] = None
            x.pop('committed_admissible_x', None)
        row['modes']['sync_prior'] = _v8b_rep.summarize_wallclock_runs(md['runs'])
        row['throughput_ratio_async_prior_vs_sync_prior'] = None
        p.write_text(json.dumps(d))
        r_ok = run_v8_0b_check(sb, optimize=True)
        if r_ok.returncode != 0:
            raise SystemExit(f'Authentic V8.0b missing-admissible bimodal row was wrongly rejected:\n{r_ok.stderr}')
        print('[ACCEPTED] v8b_authentic_missing_admissible_bimodal: PASS')

    # Positive integrity check 10 (V8.0b): authentic unfavorable 0W/0T/20L discrete_async_ab row MUST BE ACCEPTED!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_live_sandbox(Path(td_raw))
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        row = d['discrete_async_ab'][0]  # hartmann6 q=4
        worst_x = [0.0] * 6
        worst_sc = _v8b_rep.py_eval_hartmann6(worst_x)
        for x in row['modes']['async_schur']['runs']:
            x['best_x'] = worst_x
            x['best_score'] = worst_sc
        row['modes']['async_schur']['median_best_score'] = worst_sc
        ap_s = [float(r['best_score']) for r in row['modes']['async_prior']['runs']]
        as_s = [float(r['best_score']) for r in row['modes']['async_schur']['runs']]
        an_s = [float(r['best_score']) for r in row['modes']['async_none']['runs']]
        row['stats_async_schur_vs_async_prior'] = _v8b_rep.paired_stats_min(as_s, ap_s)
        row['stats_async_schur_vs_async_none'] = _v8b_rep.paired_stats_min(as_s, an_s)
        p.write_text(json.dumps(d))
        r_ok = run_v8_0b_check(sb, optimize=True)
        if r_ok.returncode != 0:
            raise SystemExit(f'Authentic unfavorable V8.0b 0/20 discrete row was wrongly rejected:\n{r_ok.stderr}')
        print('[ACCEPTED] v8b_authentic_unfavorable_0w_20l_discrete: PASS (integrity != forced wins)')

    # Positive integrity check 11 (V8.0b, G05): authentic run with 1 late dispatch (consistent with event trace)
    # MUST BE ACCEPTED by authenticity verifier (--check) AND flagged by qualification gate (--strict-qual)!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_live_sandbox(Path(td_raw))
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        row = d['bimodal_wallclock_ab'][0]
        r0 = row['modes']['async_prior']['runs'][0]
        # Shift last event to enqueue at 120.5ms (authentically late!) with consistent monotone timestamps
        ev_last = r0['events'][-1]
        old_dur = max(ev_last[2] + 0.05, ev_last[5] - ev_last[4])
        was_sb = (ev_last[4] <= 120.0)
        was_cb = (ev_last[5] <= 120.0)
        was_cmb = (ev_last[7] <= 120.0)
        ev_last[3] = 120.5
        ev_last[4] = 120.6
        ev_last[5] = 120.6 + old_dur
        ev_last[6] = ev_last[5] + 0.05
        ev_last[7] = ev_last[6] + 0.05
        r0['wall_ms'] = max(r0['wall_ms'], ev_last[7] + 0.5)
        r0['worker_busy_ms_sum'] = sum(e[5] - e[4] for e in r0['events'])
        r0['window_busy_ms_sum'] = sum(max(0.0, min(e[5], 120.0) - min(e[4], 120.0)) for e in r0['events'])
        r0['full_drain_utilization'] = r0['worker_busy_ms_sum'] / (r0['q'] * r0['wall_ms'])
        r0['window_utilization'] = r0['window_busy_ms_sum'] / (r0['q'] * 120.0)
        r0['dispatched_after_deadline'] += 1
        if was_sb:
            r0['started_before_deadline'] -= 1
            r0['started_after_deadline'] += 1
        if was_cb:
            r0['completed_before_deadline'] -= 1
            r0['completed_after_deadline'] += 1
        if was_cmb:
            r0['committed_before_deadline'] -= 1
        row['modes']['async_prior'] = _v8b_rep.summarize_wallclock_runs(row['modes']['async_prior']['runs'])
        sp_m = row['modes']['sync_prior']['median_completed_before']
        row['throughput_ratio_async_prior_vs_sync_prior'] = row['modes']['async_prior']['median_completed_before'] / sp_m
        p.write_text(json.dumps(d))
        r_auth = run_v8_0b_check(sb, optimize=True, strict_qual=False)
        r_qual = run_v8_0b_check(sb, optimize=True, strict_qual=True)
        if r_auth.returncode != 0:
            raise SystemExit(f'G05 authentic late-dispatch run wrongly rejected by authenticity verifier:\n{r_auth.stderr}')
        if r_qual.returncode == 0:
            raise SystemExit('G05 strict qualification gate failed to flag late-dispatch run!')
        print('[ACCEPTED] v8b_authentic_late_dispatch_g05_separation: PASS (auth=ACCEPT, strict_qual=FLAG)')

    # Positive integrity check 12 (V8.0b, G05): authentic async_schur run with 0 busy_schur updates -> auth ACCEPT, strict_qual FLAG!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_live_sandbox(Path(td_raw))
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        d['bimodal_wallclock_ab'][0]['modes']['async_schur']['runs'][0]['busy_schur_updates_completed'] = 0
        p.write_text(json.dumps(d))
        r_auth = run_v8_0b_check(sb, optimize=True, strict_qual=False)
        r_qual = run_v8_0b_check(sb, optimize=True, strict_qual=True)
        if r_auth.returncode != 0:
            raise SystemExit(f'G05 authentic 0-busy-Schur run wrongly rejected by authenticity verifier:\n{r_auth.stderr}')
        if r_qual.returncode == 0:
            raise SystemExit('G05 strict qualification gate failed to flag 0-busy-Schur run!')
        print('[ACCEPTED] v8b_authentic_zero_busy_schur_g05_separation: PASS (auth=ACCEPT, strict_qual=FLAG)')

    # Positive integrity check 13 (V8.0b, G05): authentic 0-distinct-candidate pool exhaustion (produced=false, abandoned=0) ACCEPTED!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_live_sandbox(Path(td_raw))
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        row = d['timed_busy_cancel'][0]
        r0 = row['runs'][0]
        r0['produced_token'] = False
        r0['delta_issued'] = 0
        r0['active_after'] = r0['active_before']
        r0['delta_abandoned_steps'] = 0
        r0['delta_tiles_cancelled'] = 0
        r0['delta_tiles_completed'] = r0['delta_tiles_started']
        r0['delta_schur_cancellations'] = 0
        row['total_tiles_cancelled'] = sum(r['delta_tiles_cancelled'] for r in row['runs'])
        row['total_schur_cancellations'] = sum(r['delta_schur_cancellations'] for r in row['runs'])
        p.write_text(json.dumps(d))
        r_auth = run_v8_0b_check(sb, optimize=True, strict_qual=False)
        if r_auth.returncode != 0:
            raise SystemExit(f'G05 authentic 0-distinct-candidate pool-exhaustion run wrongly rejected:\n{r_auth.stderr}')
        print('[ACCEPTED] v8b_authentic_zero_distinct_cand_abort: PASS (G05)')

    # Positive integrity check 14 (H02): verify_frozen_reports.py is 100% autonomous from live working-tree tools/ & benchmarks/v4/!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = Path(td_raw) / 'repo'
        for rel in ('tools', 'codingame', 'benchmarks', 'docs'):
            shutil.copytree(REPO / rel, sb / rel)
        (sb / '.git').symlink_to(REPO / '.git')
        # Deliberately break a working-tree dependency outside FROZEN_DIRS/FROZEN_DOCS -> autonomous frozen check MUST STILL PASS!
        (sb / 'tools/export_codingame.py').write_text('# deliberately broken live working-tree tool\nraise SystemExit(99)\n')
        r_h02 = subprocess.run([sys.executable, '-O', str(sb / 'tools/verify_frozen_reports.py'), '--repo', str(sb)],
                               capture_output=True, text=True)
        if r_h02.returncode != 0:
            raise SystemExit(f'H02 frozen verifier leaked dependency on live working-tree tools/:\n{r_h02.stderr}')
        print('[ACCEPTED] h02_frozen_verifier_autonomous_from_live_tree: PASS')

    # Positive integrity check 15 (V8.0b, R2-D01/G05): authentic timed_busy_cancel cell that starts busy_schur
    # but misses its explicit target_phase ('factor_cancel' -> 0 factor cancels, cancelled in busy_proj instead)
    # MUST BE ACCEPTED by authenticity verifier (--check) AND FLAGGED by qualification gate (--strict-qual)!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_live_sandbox(Path(td_raw))
        p = sb / 'benchmarks/v8_0b/results.json'
        d = json.loads(p.read_text())
        row = d['timed_busy_cancel'][2]  # M=64, B=128, target_phase='factor_cancel'
        assert row['target_phase'] == 'factor_cancel'
        for r in row['runs']:
            r['delta_busy_factor_completed'] = r['delta_busy_factor_started']
            r['delta_busy_factor_cancelled'] = 0
            r['delta_busy_proj_started'] = r['delta_busy_factor_completed']
            r['delta_busy_proj_completed'] = 0
            r['delta_busy_proj_cancelled'] = r['delta_busy_proj_started']
            r['delta_schur_cancellations'] = r['delta_busy_proj_cancelled']
        row['total_busy_factor_cancelled'] = 0
        row['total_busy_proj_cancelled'] = sum(r['delta_busy_proj_cancelled'] for r in row['runs'])
        row['total_schur_cancellations'] = sum(r['delta_schur_cancellations'] for r in row['runs'])
        p.write_text(json.dumps(d))
        r_auth = run_v8_0b_check(sb, optimize=True, strict_qual=False)
        r_qual = run_v8_0b_check(sb, optimize=True, strict_qual=True)
        if r_auth.returncode != 0:
            raise SystemExit(f'R2-D01/G05 authentic missed-target-phase run wrongly rejected by authenticity verifier:\n{r_auth.stderr}')
        if r_qual.returncode == 0:
            raise SystemExit('R2-D01 strict qualification gate failed to flag missed target_phase factor_cancel!')
        print('[ACCEPTED] v8b_authentic_missed_target_phase_r2d01_g05_separation: PASS (auth=ACCEPT, strict_qual=FLAG)')

    # === PART 8: 46 V8.1 PYTHON BINDINGS BENCHMARK MUTATIONS + 2 POSITIVE ACCEPTANCE TESTS ===
    import importlib.util as _ilu
    _v81_spec = _ilu.spec_from_file_location('_libga_v81_report', REPO / 'benchmarks/v8_1/report.py')
    if _v81_spec is None or _v81_spec.loader is None:
        raise RuntimeError('failed to load benchmarks/v8_1/report.py')
    _v81r = _ilu.module_from_spec(_v81_spec)
    _v81_spec.loader.exec_module(_v81r)

    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_v8_1_sandbox(Path(td_raw))
        for opt in (False, True):
            r_v81 = run_v8_1_check(sb, optimize=opt, check_md=True)
            if r_v81.returncode != 0:
                raise SystemExit(f'Clean V8.1 baseline failed (optimize={opt}):\n{r_v81.stderr}')

    def expect_v81_rejected(name: str, mutate_fn, expected_substr: str, check_md: bool = False) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            sb = make_v8_1_sandbox(Path(td_raw))
            mutate_fn(sb)
            r = run_v8_1_check(sb, optimize=True, check_md=check_md)
            if r.returncode == 0:
                raise SystemExit(f'V8.1 mutation escaped detection under -O: {name}')
            if 'ValueError' not in r.stderr or expected_substr not in r.stderr:
                raise SystemExit(
                    f'V8.1 mutation ({name}) failed with unexpected diagnostic (expected ValueError containing {expected_substr!r}):\n{r.stderr}'
                )
            last = (r.stderr.strip().splitlines() or [''])[-1]
            print(f'[KILLED] {name}: {last}')

    # Fixed-budget solvers must not inherit the early-stop allowance of SciPy.
    def undercount(suite, solver):
        def mutate(sb):
            p = sb / 'benchmarks/v8_1/results.json'
            data = json.loads(p.read_text())
            row = next(r for r in data[suite] if r['solver'] == solver)
            row['wrapper_evals'] = 1
            if 'unique_evals' in row:
                row['unique_evals'] = 1
            p.write_text(json.dumps(data))
        return mutate

    for solver in ('libga_lshade', 'libga_sepcma', 'optuna_cmaes'):
        expect_v81_rejected('v81_undercount_' + solver, undercount('suite2_dfree_2000', solver),
                            'suite2 invalid wrapper_evals')
    for solver in ('libga_cbo', 'libga_clshade', 'optuna_tpe_cons'):
        expect_v81_rejected('v81_undercount_' + solver, undercount('suite3_constrained_150', solver),
                            'suite3 invalid wrapper_evals')

    def mut_cpp_trace_only(sb):
        import math
        p = sb / 'benchmarks/v8_1/results.json'
        data = json.loads(p.read_text())
        ent = data['suite6_binding_runtime']['cpp_vs_py_parity']['bayesopt_hartmann6_100']
        # One ULP leaves the trajectory within tolerance but changes the C++ digest.
        cx = ent['eval_trace'][0][3]
        cx[0] = math.nextafter(cx[0], 0.5 if cx[0] != 0.5 else 0.0)
        ent['max_coord_abs_diff'] = max(abs(a - b) for x, _, _, y in ent['eval_trace']
                                        for a, b in zip(x, y))
        p.write_text(json.dumps(data))
    expect_v81_rejected('v81_cpp_independent_coords', mut_cpp_trace_only, 'cpp_trajectory_sha256 mismatch')

    def mut_gil_fingerprint(sb):
        p = sb / 'benchmarks/v8_1/results.json'
        data = json.loads(p.read_text())
        run = data['suite6_binding_runtime']['gil_release_tsp_4x_a280_fixed_work']['seq_runs'][0]
        run['run_fingerprint_sha256'] = '0' * 64
        p.write_text(json.dumps(data))
    expect_v81_rejected('v81_final_state_fingerprint', mut_gil_fingerprint, 'run_fingerprint_sha256 mismatch')

    def mut_sync_dispatch(sb):
        p = sb / 'benchmarks/v8_1/results.json'
        data = json.loads(p.read_text())
        row = next(r for r in data['suite6_binding_runtime']['py_async_bimodal'] if r['mode'] == 'sync_pool')
        row['events'][-1][2] = row['budget_ms'] + 1
        p.write_text(json.dumps(data))
    expect_v81_rejected('v81_late_sync_dispatch', mut_sync_dispatch, 'post-deadline or negative dispatch')

    # 1. Header tamper
    def mut_v81_hdr(sb: Path):
        p = sb / 'include/ga/core.hpp'
        p.write_text(p.read_text() + '\n// v8.1 tampered\n')
    expect_v81_rejected('v81_header_tamper', mut_v81_hdr, 'headers_digest mismatch')

    # 2. Python binding source tamper
    def mut_v81_pybind(sb: Path):
        p = sb / 'python/src/bind_continuous.cpp'
        p.write_text(p.read_text() + '\n// tampered\n')
    expect_v81_rejected('v81_python_binding_tamper', mut_v81_pybind, 'python_bindings_digest mismatch')

    # 3. pyproject.toml build/packaging tamper
    def mut_v81_pyproject(sb: Path):
        p = sb / 'pyproject.toml'
        p.write_text(p.read_text() + '\n# tampered\n')
    expect_v81_rejected('v81_pyproject_tamper', mut_v81_pyproject, 'python_bindings_digest mismatch')

    # 4. Benchmark script tamper
    def mut_v81_script(sb: Path):
        p = sb / 'benchmarks/v8_1/report.py'
        p.write_text(p.read_text() + '\n# tampered\n')
    expect_v81_rejected('v81_script_tamper', mut_v81_script, 'script_sha256 mismatch')

    # 5. Routing dataset tamper
    def mut_v81_dataset(sb: Path):
        p = sb / 'benchmarks/data/kroA100.txt'
        p.write_text(p.read_text() + '\n')
    expect_v81_rejected('v81_dataset_tamper', mut_v81_dataset, 'dataset SHA-256 mismatch')

    # 6. Suite 1 witness score tamper
    def mut_v81_s1_score(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite1_expensive_100'][0]['best_score'] -= 0.05
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite1_witness_score_tamper', mut_v81_s1_score, 'suite1 witness score mismatch')

    # 7. Suite 1 out-of-bounds witness
    def mut_v81_s1_oob(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite1_expensive_100'][0]['best_x'][0] = 1.5
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite1_oob_witness', mut_v81_s1_oob, 'suite1 best_x out of bounds')

    # 8. Suite 1 evaluation cap exceeded
    def mut_v81_s1_evals(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite1_expensive_100'][0]['wrapper_evals'] = 101
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite1_extra_evals', mut_v81_s1_evals, 'suite1 invalid wrapper_evals')

    # 9. Suite 2 witness score tamper
    def mut_v81_s2_score(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite2_dfree_2000'][0]['best_score'] -= 0.01
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite2_witness_tamper', mut_v81_s2_score, 'suite2 witness score mismatch')

    # 10. Suite 2 boolean wrapper_evals rejected strictly
    def mut_v81_s2_bool(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite2_dfree_2000'][0]['wrapper_evals'] = True
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite2_bool_evals', mut_v81_s2_bool, 'suite2 invalid wrapper_evals')

    # 11. Suite 3 false feasible flag on infeasible point
    def mut_v81_s3_false_feas(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        x_inf = [1.5, 0.3, 2.0]
        obj_i, g_i = _v81r.eval_spring(x_inf)
        r0 = d['suite3_constrained_150'][0]
        r0['best_x'] = x_inf
        r0['best_score'] = obj_i
        r0['best_g'] = g_i
        r0['best_violation'] = 0.0
        r0['feasible'] = True
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite3_false_feasible', mut_v81_s3_false_feas, 'suite3 feasibility flag mismatch')

    # 12. Suite 3 tampered constraint value
    def mut_v81_s3_cons(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite3_constrained_150'][0]['best_g'][0] -= 0.5
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite3_tampered_constraint', mut_v81_s3_cons, 'suite3 witness constraint mismatch')

    # 13. Suite 3 fractional wrapper_evals rejected strictly
    def mut_v81_s3_float(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite3_constrained_150'][0]['wrapper_evals'] = 100.5
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite3_float_evals', mut_v81_s3_float, 'suite3 invalid wrapper_evals')

    # 14. Suite 4 inflated Hypervolume
    def mut_v81_s4_hv(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite4_multiobj_150'][0]['all_eval_hv'] += 0.05
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite4_tampered_hv', mut_v81_s4_hv, 'suite4 HV mismatch')

    # 15. Suite 4 dominated point injected into pareto_f
    def mut_v81_s4_dom(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        r0 = d['suite4_multiobj_150'][0]  # zdt1_6d
        x_dom = [0.99, 0.99, 0.99, 0.99, 0.99, 0.99]
        r0['pareto_x'].append(x_dom)
        r0['pareto_f'].append(_v81r.eval_zdt1_6d(x_dom))
        r0['pareto_count'] = len(r0['pareto_x'])
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite4_dominated_pareto', mut_v81_s4_dom, 'suite4 dominated point')

    # 16. Suite 4 duplicate point injected into pareto_f
    def mut_v81_s4_dup(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        r0 = d['suite4_multiobj_150'][0]
        r0['pareto_x'].append(list(r0['pareto_x'][0]))
        r0['pareto_f'].append(list(r0['pareto_f'][0]))
        r0['pareto_count'] = len(r0['pareto_x'])
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite4_duplicate_pareto', mut_v81_s4_dup, 'suite4 duplicate pareto_f')

    # 17. Suite 5 TSP duplicate city in tour
    def mut_v81_s5_tsp_dup(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite5_tsp'][0]['tour'][1] = d['suite5_tsp'][0]['tour'][0]
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite5_tsp_bad_tour', mut_v81_s5_tsp_dup, 'invalid TSP city')

    # 18. Suite 5 TSP tampered tour_length
    def mut_v81_s5_tsp_len(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite5_tsp'][0]['tour_length'] -= 50.0
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite5_tsp_length_tamper', mut_v81_s5_tsp_len, 'suite5_tsp tour_length mismatch')

    # 19. Suite 5 TSP forged seed rejected against canonical key set
    def mut_v81_s5_tsp_seed(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite5_tsp'][0]['seed'] = -42
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite5_tsp_forged_seed', mut_v81_s5_tsp_seed, 'suite5_tsp unexpected/dup key')

    # 20. Suite 5 VRPTW tampered distance
    def mut_v81_s5_vrp_dist(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite5_vrptw'][0]['distance'] -= 10.0
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite5_vrptw_dist_tamper', mut_v81_s5_vrp_dist, 'suite5_vrptw distance mismatch')

    # 21. Suite 5 VRPTW dropped customer
    def mut_v81_s5_vrp_drop(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite5_vrptw'][0]['routes'][0].pop()
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite5_vrptw_dropped_customer', mut_v81_s5_vrp_drop, 'VRPTW routes did not visit every customer')

    # 22. Suite 5 VRPTW negative elapsed_ms
    def mut_v81_s5_vrp_neg_ms(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite5_vrptw'][0]['elapsed_ms'] = -1.0
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite5_vrptw_neg_elapsed', mut_v81_s5_vrp_neg_ms, 'suite5_vrptw invalid elapsed_ms')

    # 23. Suite 6 C++ vs Python parity drift
    def mut_v81_s6_parity(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        ent = d['suite6_binding_runtime']['cpp_vs_py_parity']['bayesopt_hartmann6_100']
        ent['cpp_score'] += 1e-6
        ent['abs_diff'] = abs(ent['cpp_score'] - ent['py_score'])
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite6_parity_drift', mut_v81_s6_parity, 'C++ vs Python score drift')

    # 24. Suite 6 forged delta_us_per_eval formula
    def mut_v81_s6_delta(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite6_binding_runtime']['cpp_vs_py_parity']['lshade_ackley10_2000']['delta_us_per_eval'] += 1.0
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite6_delta_formula', mut_v81_s6_delta, 'delta_us_per_eval formula mismatch')

    # 25. Suite 6 forged async done_le_T inconsistent with per-job event traces
    def mut_v81_s6_async_done(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite6_binding_runtime']['py_async_bimodal'][0]['done_le_T'] += 5
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_suite6_forged_async_done', mut_v81_s6_async_done, 'done_le_T mismatch')

    # 26. Report Markdown out of sync
    def mut_v81_md(sb: Path):
        p = sb / 'docs/REPORT-V8-1.md'
        p.write_text(p.read_text() + '\n<!-- tampered -->\n')
    expect_v81_rejected('v81_report_md_out_of_sync', mut_v81_md, 'out of sync with', check_md=True)

    # 27. R1-B01 Negative Control #1: >4 simultaneous active worker evaluations in py_async_bimodal
    def mut_v81_async_gt4_workers(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        for row in d['suite6_binding_runtime']['py_async_bimodal']:
            if row['mode'] == 'async_tokens':
                # Force first 5 events to overlap simultaneously on [1.0, 25.0] ms
                for k in range(5):
                    ev = row['events'][k]
                    ev[2] = 0.5 + 0.01 * k
                    ev[3] = 1.0
                    ev[4] = 25.0
                    ev[5] = 25.2
                row['max_active_workers'] = 5
                break
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_r1b01_gt4_simultaneous_workers', mut_v81_async_gt4_workers, 'physical concurrency violation')

    # 28. R1-B01 Negative Control #2: total elapsed_ms < last evaluation finish_ms / commit_ms
    def mut_v81_async_elapsed_lt_finish(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        row = d['suite6_binding_runtime']['py_async_bimodal'][0]
        max_fin = max(float(ev[4]) for ev in row['events'])
        row['elapsed_ms'] = round(max(1.0, max_fin - 2.0), 3)
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_r1b01_elapsed_lt_last_finish', mut_v81_async_elapsed_lt_finish, 'elapsed_ms')

    # 29. R1-B01 Token state / try_tell / integrated inconsistency
    def mut_v81_async_token_state_tamper(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        for row in d['suite6_binding_runtime']['py_async_bimodal']:
            if row['mode'] == 'async_tokens':
                row['events'][0][9] = 'cancelled'
                break
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_r1b01_token_state_mismatch', mut_v81_async_token_state_tamper, 'must be accepted/completed/integrated')

    # 30. R1-B01 Post-deadline dispatch (dispatch_ms > T_ms)
    def mut_v81_async_post_deadline_dispatch(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        for row in d['suite6_binding_runtime']['py_async_bimodal']:
            if row['mode'] == 'async_tokens':
                ev = row['events'][-1]
                ev[2] = 121.0
                ev[3] = 121.1
                ev[4] = 142.0
                ev[5] = 142.1
                row['elapsed_ms'] = max(float(row['elapsed_ms']), 145.0)
                break
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_r1b01_post_deadline_dispatch', mut_v81_async_post_deadline_dispatch, 'post-deadline or negative dispatch')

    # 31. R1-B02 Negative Control #3: 4 identical but mathematically incorrect GIL TSP scores
    def mut_v81_gil_identical_wrong_scores(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        gil = d['suite6_binding_runtime']['gil_release_tsp_4x_a280_fixed_work']
        gil['seq_scores'] = [9999.0] * 4
        gil['par_scores'] = [9999.0] * 4
        for rw in gil['seq_runs'] + gil['par_runs']:
            rw['reported_score'] = 9999.0
            rw['verified_score'] = 9999.0
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_r1b02_identical_wrong_gil_scores', mut_v81_gil_identical_wrong_scores, 'recomputed a280 tour length')

    # 32. R1-B02 Unequal work_consumed between sequential and parallel GIL runs with same tour score
    def mut_v81_gil_unequal_work(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        gil = d['suite6_binding_runtime']['gil_release_tsp_4x_a280_fixed_work']
        pr0 = gil['par_runs'][0]
        pr0['work_consumed'] += 100
        pr0['run_fingerprint_sha256'] = _v81r.compute_gil_run_fingerprint(
            pr0['seed'], pr0['work_consumed'], pr0['stats'], pr0['best_tour']
        )
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_r1b02_unequal_gil_work', mut_v81_gil_unequal_work, 'equal-work divergence')

    # 33. R1-B03 Negative Control #4: 64-character non-hexadecimal extension_sha256
    def mut_v81_nonhex_ext_sha(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['provenance']['extension_sha256'] = 'z' * 64
        d['provenance']['wheel_extension_sha256'] = 'z' * 64
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_r1b03_nonhex_extension_sha256', mut_v81_nonhex_ext_sha, 'invalid 64-hex SHA-256')

    # 34. R1-B03 Broken embedded compile-time source digest link in loaded binary
    def mut_v81_broken_embedded_digest(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['provenance']['embedded_bindings_digest'] = 'a' * 64
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_r1b03_embedded_bindings_digest_mismatch', mut_v81_broken_embedded_digest, 'embedded_bindings_digest in compiled _libga mismatch')

    # 35. R1-B04 Intermediate evaluation-sequence trajectory divergence with identical final best score
    def mut_v81_trajectory_step_tamper(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        ent = d['suite6_binding_runtime']['cpp_vs_py_parity']['bayesopt_hartmann6_100']
        # Perturb an intermediate step that is not the global optimum while keeping final scores equal
        for step in ent['eval_trace']:
            if abs(float(step[1]) - float(ent['py_score'])) > 1e-3:
                step[3][0] += 1e-3 if step[3][0] < 0.5 else -1e-3
                ent['max_coord_abs_diff'] = 1e-3
                break
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_r1b04_intermediate_trajectory_drift', mut_v81_trajectory_step_tamper, 'coordinate trajectory drift')

    # 36. Sec. 4 Multi-repetition timing median tampered vs raw py_reps_ms
    def mut_v81_timing_reps_median(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        ent = d['suite6_binding_runtime']['cpp_vs_py_parity']['bayesopt_hartmann6_100']
        ent['py_ms'] = round(float(ent['py_ms']) + 5.0, 3)
        ent['delta_us_per_eval'] = round((float(ent['py_ms']) - float(ent['cpp_ms'])) * 1000.0 / 100.0, 3)
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_sec4_timing_median_vs_reps_mismatch', mut_v81_timing_reps_median, 'py_ms median mismatch')

    # 37. Sec. 4 Routing overshoot_ms tampered vs solve_ms - budget_ms
    def mut_v81_vrptw_overshoot_tamper(sb: Path):
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        d['suite5_vrptw'][0]['overshoot_ms'] = float(d['suite5_vrptw'][0]['overshoot_ms']) + 2.5
        p.write_text(json.dumps(d))
    expect_v81_rejected('v81_sec4_vrptw_overshoot_tamper', mut_v81_vrptw_overshoot_tamper, 'overshoot_ms formula mismatch')

    # Positive acceptance test 16 (V8.1): authentic 0/10 feasible constrained libga_cbo row MUST BE ACCEPTED!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_v8_1_sandbox(Path(td_raw))
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        x_inf = [1.5, 0.3, 2.0]
        obj_i, g_i = _v81r.eval_spring(x_inf)
        viol_i = sum(v for v in g_i if v > 0.0)
        for r in d['suite3_constrained_150']:
            if r['problem'] == 'spring' and r['solver'] == 'libga_cbo':
                r['best_x'] = x_inf
                r['best_score'] = obj_i
                r['best_g'] = g_i
                r['best_violation'] = viol_i
                r['feasible'] = False
        p.write_text(json.dumps(d))
        r_ok = run_v8_1_check(sb, optimize=True)
        if r_ok.returncode != 0:
            raise SystemExit(f'Authentic unfavorable V8.1 infeasible row wrongly rejected:\n{r_ok.stderr}')
        print('[ACCEPTED] v81_authentic_unfavorable_infeasible_constrained: PASS (integrity != forced wins)')

    # Positive acceptance test 17 (V8.1): authentic suboptimal libga TSP tour (worse than OR-Tools) MUST BE ACCEPTED!
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_v8_1_sandbox(Path(td_raw))
        p = sb / 'benchmarks/v8_1/results.json'
        d = json.loads(p.read_text())
        pts = _v81r.load_tsp_file(sb / 'benchmarks/data/kroA100.txt')
        bad_tour = list(range(len(pts)))
        bad_len = _v81r.verify_tsp_tour(pts, bad_tour, True)
        for r in d['suite5_tsp']:
            if r['instance'] == 'kroA100' and r['solver'] == 'libga_tsp':
                r['tour'] = bad_tour
                r['tour_length'] = bad_len
        p.write_text(json.dumps(d))
        r_ok = run_v8_1_check(sb, optimize=True)
        if r_ok.returncode != 0:
            raise SystemExit(f'Authentic suboptimal V8.1 TSP row wrongly rejected:\n{r_ok.stderr}')
        print('[ACCEPTED] v81_authentic_suboptimal_libga_tsp: PASS (integrity != forced wins)')

    print('All 257 report integrity mutations (30 V5+V6 + 13 V4 + 20 V6.1 + 16 V6.2 + 33 V7 + 44 V8.0a frozen + 51 V8.0b frozen + 4 frozen-tree guards + 46 V8.1 frozen) killed + 17 positive acceptance tests passed under python3 -O.')


if __name__ == '__main__':
    main()
