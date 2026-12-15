#!/usr/bin/env python3
"""Mutation test suite verifying that benchmarks/v4/report.py catches tampering/staleness even under `python3 -O`."""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def make_sandbox(td: Path) -> Path:
    sb = td / 'repo'
    for rel in ('include', 'codingame', 'benchmarks/v4', 'benchmarks/v3', 'benchmarks/v2', 'docs'):
        shutil.copytree(REPO / rel, sb / rel)
    return sb


def run_check(sb: Path, optimize: bool = True) -> subprocess.CompletedProcess:
    cmd = [sys.executable] + (['-O'] if optimize else []) + [str(sb / 'benchmarks/v4/report.py'), '--repo', str(sb), '--check']
    return subprocess.run(cmd, capture_output=True, text=True)


def main() -> None:
    # Baseline: clean repo MUST pass under both normal python3 and python3 -O
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_sandbox(Path(td_raw))
        for opt in (False, True):
            r = run_check(sb, optimize=opt)
            if r.returncode != 0:
                raise SystemExit(f'Clean baseline failed (optimize={opt}):\n{r.stderr}')

    def expect_rejected(name: str, mutate_fn) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            sb = make_sandbox(Path(td_raw))
            mutate_fn(sb)
            r = run_check(sb)
            if r.returncode == 0:
                raise SystemExit(f'MUTATION SURVIVED ({name}): report.py -O failed to reject tampering!')
            if 'ValueError' not in r.stderr:
                raise SystemExit(f'MUTATION ({name}) failed unexpectedly without ValueError:\n{r.stderr}')
            print(f'[KILLED] {name}: {r.stderr.strip().splitlines()[-1]}')

    # 1. Modified header file on disk (header SHA mismatch)
    def mut_header(sb: Path):
        p = sb / 'include/ga/core.hpp'
        p.write_text(p.read_text() + '\n// tampered\n')
    expect_rejected('header_tamper', mut_header)

    # 2. Stale/mismatched binary SHA in TSPLIB meta
    def mut_meta_sha(sb: Path):
        p = sb / 'benchmarks/v4/results/tsplib-0.25s.meta.json'
        d = json.loads(p.read_text())
        d['binaries']['v4'] = '0' * 64
        p.write_text(json.dumps(d))
    expect_rejected('stale_binary_meta', mut_meta_sha)

    # 3. Tampered gap_percent in TSPLIB jsonl
    def mut_gap(sb: Path):
        p = sb / 'benchmarks/v4/results/tsplib-0.05s.jsonl'
        lines = p.read_text().splitlines()
        row = json.loads(lines[0])
        row['gap_percent'] = row['gap_percent'] + 0.123
        lines[0] = json.dumps(row)
        p.write_text('\n'.join(lines) + '\n')
    expect_rejected('tampered_gap_percent', mut_gap)

    # 4. Non-zero loop_allocations in final-work-5M.jsonl
    def mut_allocs(sb: Path):
        p = sb / 'benchmarks/v4/results/final-work-5M.jsonl'
        lines = p.read_text().splitlines()
        row = json.loads(lines[0])
        row['loop_allocations'] = 1
        lines[0] = json.dumps(row)
        p.write_text('\n'.join(lines) + '\n')
    expect_rejected('nonzero_loop_allocations', mut_allocs)

    # 5. Stale sanitizers.txt (mismatched headers_digest)
    def mut_sanitizers_stale(sb: Path):
        p = sb / 'benchmarks/v4/sanitizers.txt'
        p.write_text(p.read_text().replace('headers_digest: ', 'headers_digest: deadbeef'))
    expect_rejected('stale_sanitizers_digest', mut_sanitizers_stale)

    # 6. Missing TSAN section in sanitizers.txt
    def mut_sanitizers_no_tsan(sb: Path):
        p = sb / 'benchmarks/v4/sanitizers.txt'
        p.write_text(p.read_text().split('=== TSAN (-fsanitize=thread) ===')[0])
    expect_rejected('missing_tsan_section', mut_sanitizers_no_tsan)

    # 7. Tampered CodinGame export mismatching standalone.json
    def mut_codingame(sb: Path):
        p = sb / 'codingame/travelling_salesman.cpp'
        p.write_text(p.read_text() + '\n// extra\n')
    expect_rejected('tampered_codingame_export', mut_codingame)

    # 8. Truncated final.jsonl
    def mut_truncated_final(sb: Path):
        p = sb / 'benchmarks/v4/results/final.jsonl'
        p.write_text('\n'.join(p.read_text().splitlines()[:-1]) + '\n')
    expect_rejected('truncated_final_jsonl', mut_truncated_final)

    # 9. Mismatched seed between v3 and v4 in TSPLIB (same cardinality 5 each, broken Cartesian grid)
    def mut_tsplib_seed_mismatch(sb: Path):
        p = sb / 'benchmarks/v4/results/tsplib-0.25s.jsonl'
        lines = p.read_text().splitlines()
        for idx, line in enumerate(lines):
            row = json.loads(line)
            if row['variant'] == 'v4' and row['instance'] == 'ch150' and row['seed'] == 4105:
                row['seed'] = 9999
                lines[idx] = json.dumps(row)
                break
        p.write_text('\n'.join(lines) + '\n')
    expect_rejected('tsplib_seed_grid_mismatch', mut_tsplib_seed_mismatch)

    # 10. Removed `inputs` field from TSPLIB meta (must not silently skip corpus SHA check)
    def mut_tsplib_missing_inputs(sb: Path):
        p = sb / 'benchmarks/v4/results/tsplib-0.25s.meta.json'
        d = json.loads(p.read_text())
        del d['inputs']
        p.write_text(json.dumps(d))
    expect_rejected('tsplib_missing_inputs_meta', mut_tsplib_missing_inputs)

    # 11. Non-integer float length on integer TSPLIB instance
    def mut_tsplib_float_len(sb: Path):
        p = sb / 'benchmarks/v4/results/tsplib-0.05s.jsonl'
        lines = p.read_text().splitlines()
        row = json.loads(lines[0])
        row['length'] = float(row['length']) + 0.5
        row['gap_percent'] = 100.0 * (row['length'] / row['optimum'] - 1.0)
        row['exact'] = False
        lines[0] = json.dumps(row)
        p.write_text('\n'.join(lines) + '\n')
    expect_rejected('tsplib_non_integer_length', mut_tsplib_float_len)

    # 12. Broken Cartesian grid in anytime-3way.jsonl (same row count 756, wrong seed)
    def mut_anytime_grid(sb: Path):
        p = sb / 'benchmarks/v4/results/anytime-3way.jsonl'
        lines = p.read_text().splitlines()
        row = json.loads(lines[0])
        row['seed'] = 9999
        lines[0] = json.dumps(row)
        p.write_text('\n'.join(lines) + '\n')
    expect_rejected('anytime_3way_grid_mismatch', mut_anytime_grid)

    # 13. Corrupted corpus SHA in final.meta.json vs v2/manifest.json
    def mut_final_corpus_sha(sb: Path):
        p = sb / 'benchmarks/v4/results/final.meta.json'
        d = json.loads(p.read_text())
        d['signature']['inputs']['final-0-uniform-200'] = 'f' * 64
        p.write_text(json.dumps(d))
    expect_rejected('final_meta_corpus_sha_mismatch', mut_final_corpus_sha)

    print('All 13 report integrity mutations killed under python3 -O.')


if __name__ == '__main__':
    main()
