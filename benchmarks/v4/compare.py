#!/usr/bin/env python3
"""Paired V3/V4 comparison on the frozen final corpus (timed or fixed-work), with independent tour checks."""
import argparse, hashlib, json, math, os, platform, random, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V2_DIR = ROOT.parent / 'v2'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--split', choices=['tuning', 'final'], default='final')
    p.add_argument('--seconds', type=float, default=4.8)
    p.add_argument('--work', type=int, default=0)
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--seed-base', type=int, default=1801)
    p.add_argument('--part', type=int, default=0)
    p.add_argument('--parts', type=int, default=1)
    args = p.parse_args()
    assert 0 <= args.part < args.parts and args.seeds > 0

    binaries = {'v3': args.baseline.resolve(), 'v4': args.candidate.resolve()}
    instances = [r for r in json.loads((V2_DIR / 'manifest.json').read_text()) if r['split'] == args.split]
    jobs = [(r, seed, v) for i, r in enumerate(instances)
            for seed in range(args.seed_base, args.seed_base + args.seeds)
            if (i * args.seeds + seed - args.seed_base) % args.parts == args.part
            for v in binaries]
    random.Random(7919).shuffle(jobs)

    signature = dict(
        binaries={v: hashlib.sha256(b.read_bytes()).hexdigest() for v, b in binaries.items()},
        inputs={r['name']: r['sha256'] for r in instances},
        seconds=args.seconds, work=args.work,
        seed_base=args.seed_base, seeds=args.seeds, part=args.part, parts=args.parts,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta = args.output.with_suffix('.meta.json')
    if meta.exists():
        assert json.loads(meta.read_text())['signature'] == signature, 'Use a fresh output for changed inputs/code.'
    else:
        assert not args.output.exists()
        meta.write_text(json.dumps(dict(
            signature=signature, platform=platform.platform(), machine=platform.machine(),
            cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        ), indent=2) + '\n')

    done = {(r['instance'], r['seed'], r['variant']) for r in map(json.loads, args.output.read_text().splitlines())} if args.output.exists() else set()
    with args.output.open('a', buffering=1) as out:
        for instance, seed, variant in jobs:
            name = instance['name']
            if (name, seed, variant) in done:
                continue
            raw = (V2_DIR / 'data' / instance['file']).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == instance['sha256']
            lines = [r for r in raw.decode().splitlines() if r.strip()]
            points = [tuple(map(float, r.split())) for r in lines[1:]]
            integer = bool(instance.get('integer', False))
            budget_args = ['--work', str(args.work)] if args.work > 0 else ['--seconds', str(args.seconds)]
            command = [str(binaries[variant]), '--seed', str(seed)] + budget_args + ['--json']
            if integer:
                command.append('--integer')
            start = time.perf_counter()
            result = subprocess.run(command, input=raw, capture_output=True, timeout=max(10.0, args.seconds + 4), check=True)
            wall = time.perf_counter() - start
            route = list(map(int, result.stdout.split()))
            assert len(route) == len(points) + 1 and route[0] == route[-1] == 0
            assert sorted(route[:-1]) == list(range(len(points)))
            length = sum((math.floor(math.dist(points[i], points[j]) + 0.5) if integer else math.dist(points[i], points[j]))
                         for i, j in zip(route, route[1:]))
            stats = json.loads(result.stderr)
            assert abs(length - stats['length']) <= 1e-7 * max(1, length) and stats['loop_allocations'] == 0
            row = dict(instance=name, seed=seed, variant=variant, wall=wall, tour=route, **stats)
            out.write(json.dumps(row) + '\n')
            print(f'{name}: {variant}, seed {seed}, length {length:.6f}, {wall:.4f}s', flush=True)

if __name__ == '__main__':
    main()
