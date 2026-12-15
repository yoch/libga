#!/usr/bin/env python3
"""Mutation test suite verifying that benchmarks/v4/report.py catches tampering/staleness even under `python3 -O`."""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def make_sandbox(td: Path) -> Path:
    sb = td / 'repo'
    for rel in ('include', 'codingame', 'benchmarks/v4', 'benchmarks/v3', 'docs'):
        shutil.copytree(REPO / rel, sb / rel)
    return sb


def run_check(sb: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, '-O', str(sb / 'benchmarks/v4/report.py'), '--repo', str(sb), '--check'],
        capture_output=True, text=True,
    )


def main() -> None:
    # Baseline: clean repo MUST pass under python3 -O
    with tempfile.TemporaryDirectory() as td_raw:
        sb = make_sandbox(Path(td_raw))
        r = run_check(sb)
        if r.returncode != 0:
            raise SystemExit(f'Clean baseline failed under -O:\n{r.stderr}')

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

    print('All 8 report integrity mutations killed under python3 -O.')


if __name__ == '__main__':
    main()
