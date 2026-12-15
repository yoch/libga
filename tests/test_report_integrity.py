#!/usr/bin/env python3
"""Mutation test suite verifying that benchmarks/v6/report.py catches tampering/staleness even under `python3 -O`."""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def make_sandbox(td: Path) -> Path:
    sb = td / 'repo'
    for rel in ('include', 'codingame', 'benchmarks/v6', 'docs'):
        shutil.copytree(REPO / rel, sb / rel)
    return sb


def run_check(sb: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, '-O', str(sb / 'benchmarks/v6/report.py'), '--repo', str(sb), '--check'],
        capture_output=True, text=True,
    )


def main() -> None:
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

    # 1. Tampered V5/V6 header on disk
    def mut_header(sb: Path):
        p = sb / 'include/ga/surrogate.hpp'
        p.write_text(p.read_text() + '\n// tampered\n')
    expect_rejected('header_tamper', mut_header)

    # 2. Stale binary SHA in results.json
    def mut_bin_sha(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['binaries']['tsp'] = '0' * 64
        p.write_text(json.dumps(d))
    expect_rejected('stale_binary_sha', mut_bin_sha)

    # 3. Non-zero loop allocations in validation.json
    def mut_val_allocs(sb: Path):
        p = sb / 'benchmarks/v6/validation.json'
        d = json.loads(p.read_text())
        d['pfsp_check']['loop_allocations'] = 1
        p.write_text(json.dumps(d))
    expect_rejected('nonzero_validation_allocs', mut_val_allocs)

    # 4. Non-zero allocations in results.json
    def mut_res_allocs(sb: Path):
        p = sb / 'benchmarks/v6/results.json'
        d = json.loads(p.read_text())
        d['vrptw'][0]['zero_hot_allocations'] = False
        p.write_text(json.dumps(d))
    expect_rejected('nonzero_results_allocs', mut_res_allocs)

    # 5. Stale sanitizers.txt headers_digest
    def mut_san_stale(sb: Path):
        p = sb / 'benchmarks/v6/sanitizers.txt'
        p.write_text(p.read_text().replace('headers_digest: ', 'headers_digest: deadbeef'))
    expect_rejected('stale_sanitizers_digest', mut_san_stale)

    # 6. Missing TSAN section in sanitizers.txt
    def mut_san_tsan(sb: Path):
        p = sb / 'benchmarks/v6/sanitizers.txt'
        p.write_text(p.read_text().split('=== TSAN (-fsanitize=thread) ===')[0])
    expect_rejected('missing_tsan_section', mut_san_tsan)

    # 7. Tampered CodinGame export
    def mut_cg(sb: Path):
        p = sb / 'codingame/travelling_salesman.cpp'
        p.write_text(p.read_text() + '\n// extra\n')
    expect_rejected('tampered_codingame_export', mut_cg)

    print('All 7 V5+V6 report integrity mutations killed under python3 -O.')


if __name__ == '__main__':
    main()
