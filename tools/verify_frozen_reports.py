#!/usr/bin/env python3
"""Cryptographically authenticates frozen historical qualification reports (V5/V6, V6.1, V6.2, V7, V8.0a)
against their exact merged Git commit `4c87f960ab144474514b8cbcf6631ab2d254bc85` without modifying any
historical verifier, JSON artifact, or Markdown report.

All checks raise ValueError explicitly (safe under `python3 -O`).
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

REPO = Path(__file__).resolve().parents[1]
FROZEN_V8_0A_COMMIT = '4c87f960ab144474514b8cbcf6631ab2d254bc85'

FROZEN_DIRS = (
    'benchmarks/v6',
    'benchmarks/v6_1',
    'benchmarks/v6_2',
    'benchmarks/v7',
    'benchmarks/v8_0a',
)
FROZEN_DOCS = (
    'docs/REPORT-V5-V6.md',
    'docs/REPORT-V6-1.md',
    'docs/REPORT-V6-2.md',
    'docs/REPORT-V7.md',
    'docs/REPORT-V8-0a.md',
)
COMMIT_EXTRACTED_PATHS = ('include', 'apps', 'tests', 'CMakeLists.txt')


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def git_ls_files(repo: Path, sha: str, paths: List[str]) -> List[str]:
    out = subprocess.check_output(
        ['git', '-C', str(repo), 'ls-tree', '-r', '--name-only', sha, '--'] + paths,
        text=True,
    )
    return sorted(line for line in out.splitlines() if line)


def git_show_bytes(repo: Path, sha: str, rel: str) -> bytes:
    return subprocess.check_output(['git', '-C', str(repo), 'show', f'{sha}:{rel}'])


def materialize_frozen_snapshot(repo: Path, dst: Path, sha: str = FROZEN_V8_0A_COMMIT,
                                verify_disk_match: bool = True) -> Path:
    """Materializes a verification sandbox combining:
    - Live working-tree frozen artifacts (`benchmarks/{v6..v8_0a}`, `docs/REPORT-*`, `codingame/`, `tools/`, `benchmarks/data`, `benchmarks/v2..v4`)
    - Exact historical source tree (`include/`, `apps/`, `tests/`, `CMakeLists.txt`) extracted from Git commit `sha`.
    When `verify_disk_match` is True, verifies every frozen artifact on disk is byte-identical to `sha`.
    """
    if verify_disk_match:
        expected_frozen = git_ls_files(repo, sha, list(FROZEN_DIRS) + list(FROZEN_DOCS))
        require(len(expected_frozen) > 0, f'failed to list frozen artifacts at {sha}')
        # Collect exact live inventory inside every frozen directory & doc (reject extra files and symlinks!)
        live_frozen: List[str] = []
        for drel in FROZEN_DIRS:
            dpath = repo / drel
            require(dpath.is_dir() and not dpath.is_symlink(), f'missing or symlink frozen dir: {drel}')
            for p in sorted(dpath.rglob('*')):
                require(not p.is_symlink(), f'unexpected symlink inside frozen dir: {p.relative_to(repo).as_posix()}')
                if p.is_file():
                    if p.parent.name == '__pycache__' and p.suffix == '.pyc':
                        continue
                    live_frozen.append(p.relative_to(repo).as_posix())
        for frel in FROZEN_DOCS:
            fpath = repo / frel
            require(fpath.is_file() and not fpath.is_symlink(), f'missing or symlink frozen doc: {frel}')
            live_frozen.append(frel)
        live_frozen = sorted(live_frozen)
        if live_frozen != expected_frozen:
            extra = sorted(set(live_frozen) - set(expected_frozen))
            missing = sorted(set(expected_frozen) - set(live_frozen))
            raise ValueError(f'frozen artifact inventory mismatch vs {sha[:12]} (extra={extra}, missing={missing})')
        for rel in expected_frozen:
            disk_p = repo / rel
            ref_bytes = git_show_bytes(repo, sha, rel)
            if hashlib.sha256(disk_p.read_bytes()).digest() != hashlib.sha256(ref_bytes).digest():
                raise ValueError(f'frozen historical artifact modified vs {sha[:12]}: {rel}')

    for rel in ('tools', 'codingame', 'benchmarks/data', 'benchmarks/v4', 'benchmarks/v3', 'benchmarks/v2'):
        shutil.copytree(repo / rel, dst / rel)
    # Materialize authenticated frozen files directly from pinned commit `sha`
    for rel in git_ls_files(repo, sha, list(FROZEN_DIRS) + list(FROZEN_DOCS) + list(COMMIT_EXTRACTED_PATHS)):
        out_p = dst / rel
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(git_show_bytes(repo, sha, rel))

    git_dir = repo / '.git'
    if git_dir.exists():
        (dst / '.git').symlink_to(git_dir)
    return dst


def verify_all_frozen(repo: Path, sha: str = FROZEN_V8_0A_COMMIT) -> None:
    with tempfile.TemporaryDirectory(prefix='libga-frozen-check-') as td_raw:
        sb = materialize_frozen_snapshot(repo, Path(td_raw) / 'repo', sha=sha, verify_disk_match=True)
        checks = [
            ('v6', [str(sb / 'benchmarks/v6/report.py'), '--repo', str(sb), '--check']),
            ('v6_1', [str(sb / 'benchmarks/v6_1/report.py'), '--repo', str(sb), '--check']),
            ('v6_2', [str(sb / 'benchmarks/v6_2/report.py'), '--repo', str(sb), '--verify-git-ref', '--check']),
            ('v7', [str(sb / 'benchmarks/v7/report.py'), '--repo', str(sb), '--check']),
            ('v8_0a', [str(sb / 'benchmarks/v8_0a/report.py'), '--repo', str(sb), '--verify-git-ref', '--check', '--check-md']),
        ]
        for name, cmd_args in checks:
            for opt in (False, True):
                cmd = [sys.executable] + (['-O'] if opt else []) + cmd_args
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    raise ValueError(f'frozen {name} verifier failed (optimize={opt}):\n{r.stderr}')
        print(f'OK: frozen historical reports V5/V6, V6.1, V6.2, V7, V8.0a authenticated against {sha[:12]} (normal & -O).')


def main() -> None:
    ap = argparse.ArgumentParser(description='Authenticate frozen V5/V6..V8.0a reports against merged commit 4c87f96')
    ap.add_argument('--repo', type=Path, default=REPO)
    ap.add_argument('--commit', default=FROZEN_V8_0A_COMMIT)
    args = ap.parse_args()
    verify_all_frozen(args.repo.resolve(), sha=args.commit)


if __name__ == '__main__':
    main()
