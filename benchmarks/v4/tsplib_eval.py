#!/usr/bin/env python3
"""Evaluate V3 vs V4 on 12 official TSPLIB EUC_2D instances (150..299 cities) with published optima."""
import argparse, gzip, hashlib, json, math, platform, random, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_V1 = ROOT.parent / 'data'
DATA_V3 = ROOT.parent / 'v3' / 'tsplib'
MANIFEST_V3 = ROOT.parent / 'v3' / 'tsplib-manifest.json'

INSTANCES = [
    ('ch150', 6528, DATA_V1 / 'ch150.tsp.gz'),
    ('rat195', 2323, DATA_V3 / 'rat195.tsp.gz'),
    ('d198', 15780, DATA_V3 / 'd198.tsp.gz'),
    ('kroA200', 29368, DATA_V3 / 'kroA200.tsp.gz'),
    ('kroB200', 29437, DATA_V3 / 'kroB200.tsp.gz'),
    ('tsp225', 3916, DATA_V3 / 'tsp225.tsp.gz'),
    ('ts225', 126643, DATA_V3 / 'ts225.tsp.gz'),
    ('pr226', 80369, DATA_V1 / 'pr226.tsp.gz'),
    ('gil262', 2378, DATA_V3 / 'gil262.tsp.gz'),
    ('pr264', 49135, DATA_V3 / 'pr264.tsp.gz'),
    ('a280', 2579, DATA_V1 / 'a280.tsp.gz'),
    ('pr299', 48191, DATA_V3 / 'pr299.tsp.gz'),
]

def load_tsplib(gz_path, expected_sha=None):
    raw_gz = gz_path.read_bytes()
    sha = hashlib.sha256(raw_gz).hexdigest()
    if expected_sha is not None:
        assert sha == expected_sha, f'SHA mismatch for {gz_path}'
    text = gzip.decompress(raw_gz).decode()
    assert 'EUC_2D' in text
    rows = text.split('NODE_COORD_SECTION')[1].split('EOF')[0].strip().splitlines()
    points = [tuple(map(float, line.split()[1:3])) for line in rows if line.strip()]
    inp = f'{len(points)}\n' + ''.join(f'{x:.17g} {y:.17g}\n' for x, y in points)
    return points, inp, sha

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--seconds', type=float, default=0.25)
    p.add_argument('--work', type=int, default=0)
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--seed-base', type=int, default=4101)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()

    binaries = {'v3': args.baseline.resolve(), 'v4': args.candidate.resolve()}
    expected = {r['name']: r['gz_sha256'] for r in json.loads(MANIFEST_V3.read_text())} if MANIFEST_V3.exists() else {}
    loaded = []
    for name, opt, gz in INSTANCES:
        pts, inp, sha = load_tsplib(gz, expected.get(name))
        loaded.append((name, opt, pts, inp, sha))

    jobs = [(name, opt, pts, inp, seed, var)
            for name, opt, pts, inp, _ in loaded
            for seed in range(args.seed_base, args.seed_base + args.seeds)
            for var in ('v3', 'v4')]
    random.Random(8421).shuffle(jobs)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(
        binaries={v: hashlib.sha256(b.read_bytes()).hexdigest() for v, b in binaries.items()},
        inputs={name: sha for name, _, _, _, sha in loaded},
        seconds=args.seconds, work=args.work, seeds=args.seeds, seed_base=args.seed_base,
        platform=platform.platform(), machine=platform.machine(),
    )
    args.output.with_suffix('.meta.json').write_text(json.dumps(meta, indent=2) + '\n')

    with args.output.open('w', buffering=1) as out:
        for name, opt, pts, inp, seed, var in jobs:
            b_args = ['--work', str(args.work)] if args.work > 0 else ['--seconds', str(args.seconds)]
            cmd = [str(binaries[var]), '--integer', '--seed', str(seed)] + b_args + ['--json']
            t0 = time.perf_counter()
            r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=max(10.0, args.seconds + 4), check=True)
            wall = time.perf_counter() - t0
            route = list(map(int, r.stdout.split()))
            assert len(route) == len(pts) + 1 and route[0] == route[-1] == 0 and sorted(route[:-1]) == list(range(len(pts)))
            length = sum(math.floor(math.dist(pts[i], pts[j]) + 0.5) for i, j in zip(route, route[1:]))
            stats = json.loads(r.stderr)
            assert abs(length - stats['length']) < 1e-6 and stats['loop_allocations'] == 0
            row = dict(
                instance=name, n=len(pts), optimum=opt, seed=seed, variant=var,
                seconds=args.seconds, work=stats['work'], wall=wall, length=int(length),
                gap_percent=100.0 * (length / opt - 1.0), exact=(int(length) == opt),
                children=stats['children'], gpx_success=stats.get('gpx_success', 0),
                block2_uses=stats.get('block2_uses', 0), loop_allocations=stats['loop_allocations'],
            )
            out.write(json.dumps(row) + '\n')
    print(f'Completed {len(jobs)} TSPLIB trials -> {args.output}')

if __name__ == '__main__':
    main()
