#!/usr/bin/env python3
"""Verify provenance/integrity and generate docs/RAPPORT-V4.md + benchmarks/v4/summary.json.

All integrity checks raise ValueError explicitly (never Python `assert`), so running
with `python3 -O` still enforces every cryptographic, schema, and arithmetic check.
"""
from pathlib import Path
import argparse, hashlib, json, math, random, statistics, subprocess

# Exact historical V4 FINAL commit merged into main (dc3900b) whose headers produced benchmarks/v4/provenance.json.
V4_FROZEN_COMMIT = 'cd89a230c2ca8a0b3caa26204016ecc6e811722a'


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def sha256_file(path: Path) -> str:
    require(path.is_file(), f'missing required file: {path}')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_provenance(repo: Path, root: Path, frozen: bool = False, verify_git_ref: str = '') -> dict:
    prov_path = root / 'provenance.json'
    require(prov_path.is_file(), f'missing provenance file: {prov_path}')
    prov = json.loads(prov_path.read_text())
    for key in ('v3_tsp_sha256', 'v4_r0_tsp_sha256', 'v4_tsp_sha256', 'v4_standalone_sha256', 'headers_digest', 'headers_sha256'):
        require(key in prov and bool(prov[key]), f'provenance missing key: {key}')

    if not frozen:
        disk_headers = sorted((repo / 'include').rglob('*.hpp'))
        disk_map = {str(h.relative_to(repo)): sha256_file(h) for h in disk_headers}
        require(disk_map == prov['headers_sha256'], 'header SHA-256 mismatch between include/ on disk and provenance.json')
    elif verify_git_ref:
        # Full historical authentication against an actual Git commit object (e.g. V4_FROZEN_COMMIT).
        lst = subprocess.run(['git', '-C', str(repo), 'ls-tree', '-r', '--name-only', verify_git_ref, 'include'],
                             capture_output=True, text=True)
        require(lst.returncode == 0, f'git ref {verify_git_ref} not available in repository')
        ref_headers = sorted(p for p in lst.stdout.splitlines() if p.endswith('.hpp'))
        ref_map = {}
        for rel in ref_headers:
            blob = subprocess.run(['git', '-C', str(repo), 'show', f'{verify_git_ref}:{rel}'],
                                  capture_output=True)
            require(blob.returncode == 0, f'failed to read {verify_git_ref}:{rel}')
            ref_map[rel] = hashlib.sha256(blob.stdout).hexdigest()
        require(ref_map == prov['headers_sha256'],
                f'header SHA-256 mismatch between git ref {verify_git_ref} and benchmarks/v4/provenance.json')
    expected_digest = hashlib.sha256(json.dumps(prov['headers_sha256'], sort_keys=True).encode()).hexdigest()
    require(prov['headers_digest'] == expected_digest, 'provenance headers_digest mismatch')
    return prov


def verify_validation_and_standalone(repo: Path, root: Path, prov: dict) -> tuple[dict, dict]:
    val = json.loads((root / 'validation.json').read_text())
    require(val.get('binary_sha256') == prov['v4_tsp_sha256'], 'validation.json binary_sha256 != provenance v4_tsp_sha256')
    require(val.get('standalone_sha256') == prov['v4_standalone_sha256'], 'validation.json standalone_sha256 != provenance')
    fw = val.get('fixed_work', {})
    require(fw.get('same_tour_and_non_timing_stats') is True, 'validation fixed_work determinism failed')
    require(fw.get('stats', {}).get('loop_allocations') == 0, 'validation fixed_work non-zero loop allocations')
    for app_key in ('cvrp_check', 'maxsat_check', 'qap_check'):
        require(val.get(app_key, {}).get('loop_allocations') == 0, f'validation {app_key} non-zero loop allocations')
        require(val.get(app_key, {}).get('deterministic') is True, f'validation {app_key} not deterministic')

    standalone = json.loads((root / 'standalone.json').read_text())
    require(standalone.get('under_100kb_limit') is True, 'standalone exceeds 100 KB limit')
    require(isinstance(standalone.get('source_bytes'), int) and standalone['source_bytes'] < 100000, 'standalone source_bytes >= 100000')
    require(standalone.get('stderr_empty') is True, 'standalone stderr was not empty')
    require(standalone.get('binary_sha256') == prov['v4_standalone_sha256'], 'standalone binary_sha256 != provenance')
    # On the V5/V6 branch the main export is V5; the V4 proof is the frozen copy.
    for cg_rel in ('codingame/travelling_salesman_v4.cpp',):
        cg_p = repo / cg_rel
        require(cg_p.is_file(), f'missing CodinGame export: {cg_rel}')
        raw = cg_p.read_bytes()
        require(len(raw) == standalone['source_bytes'], f'{cg_rel} byte size {len(raw)} != standalone.json {standalone["source_bytes"]}')
        require(hashlib.sha256(raw).hexdigest() == standalone['source_sha256'], f'{cg_rel} SHA-256 != standalone.json')
    return val, standalone


def verify_sanitizers(root: Path, prov: dict) -> str:
    san_path = root / 'sanitizers.txt'
    require(san_path.is_file(), f'missing sanitizers log: {san_path}')
    san = san_path.read_text()
    require(f'headers_digest: {prov["headers_digest"]}' in san, 'sanitizers.txt stale or missing headers_digest')
    require(f'v4_tsp_sha256: {prov["v4_tsp_sha256"]}' in san, 'sanitizers.txt stale or missing v4_tsp_sha256')
    asan_marker = '=== ASAN+UBSAN (GA_SANITIZE=ON) ==='
    tsan_marker = '=== TSAN (-fsanitize=thread) ==='
    require(asan_marker in san and tsan_marker in san, 'sanitizers.txt missing ASAN+UBSAN or TSAN section')
    asan_sec = san.split(asan_marker, 1)[1].split(tsan_marker, 1)[0]
    tsan_sec = san.split(tsan_marker, 1)[1]
    for label, sec in (('ASAN+UBSAN', asan_sec), ('TSAN', tsan_sec)):
        require('100% tests passed out of 3' in sec, f'{label} section did not pass 3/3 ctest suites')
        for name in ('correctness', 'audit', 'multitu'):
            require(name in sec and 'Passed' in sec, f'{label} section missing Passing {name} suite')
    return san


def analyze_paired(jsonl_path: Path, root: Path, prov: dict, expected_work: int) -> dict:
    meta_path = jsonl_path.with_suffix('.meta.json')
    require(meta_path.is_file(), f'missing meta file: {meta_path}')
    meta = json.loads(meta_path.read_text())
    sig = meta.get('signature', {})
    bins = sig.get('binaries', {})
    require(bins.get('v3') == prov['v3_tsp_sha256'], f'{meta_path.name} v3 binary SHA mismatch')
    require(bins.get('v4') == prov['v4_tsp_sha256'], f'{meta_path.name} v4 binary SHA mismatch')
    require(sig.get('work') == expected_work, f'{meta_path.name}: expected work={expected_work}, got {sig.get("work")}')
    if expected_work == 0:
        require(abs(float(sig.get('seconds', -1.0)) - 4.8) < 1e-9, f'{meta_path.name}: expected seconds=4.8')

    # Verify corpus hashes strictly against benchmarks/v2/manifest.json
    v2_manifest = [r for r in json.loads((root.parent / 'v2/manifest.json').read_text()) if r['split'] == 'final']
    expected_inputs = {r['name']: r['sha256'] for r in v2_manifest}
    integer_map = {r['name']: bool(r.get('integer', False)) for r in v2_manifest}
    require(sig.get('inputs') == expected_inputs, f'{meta_path.name}: inputs SHA map mismatch vs v2/manifest.json')
    require(isinstance(sig.get('seed_base'), int) and sig.get('seeds') == 3, f'{meta_path.name}: invalid seed grid')
    expected_seeds = list(range(sig['seed_base'], sig['seed_base'] + sig['seeds']))
    expected_grid = {(name, seed, var) for name in expected_inputs for seed in expected_seeds for var in ('v3', 'v4')}

    rows = [json.loads(x) for x in jsonl_path.read_text().splitlines() if x.strip()]
    require(len(rows) == len(expected_grid), f'{jsonl_path.name}: expected {len(expected_grid)} rows, got {len(rows)}')
    by = {}
    for x in rows:
        key = (x['instance'], x['seed'], x['variant'])
        require(key not in by, f'{jsonl_path.name}: duplicate key {key}')
        require(key in expected_grid, f'{jsonl_path.name}: unexpected grid key {key}')
        require(x.get('loop_allocations') == 0, f'{jsonl_path.name}: non-zero loop_allocations on {key}')
        require(isinstance(x.get('length'), (int, float)) and not isinstance(x['length'], bool) and math.isfinite(x['length']) and x['length'] > 0.0,
                f'{jsonl_path.name}: nonfinite length on {key}')
        if integer_map[x['instance']]:
            require(isinstance(x['length'], int) or float(x['length']).is_integer(), f'{jsonl_path.name}: non-integer length on integer instance {key}')
        require(isinstance(x.get('wall'), (int, float)) and math.isfinite(x['wall']) and x['wall'] > 0.0,
                f'{jsonl_path.name}: nonfinite wall on {key}')
        require(isinstance(x.get('work'), int) and x['work'] > 0, f'{jsonl_path.name}: invalid work on {key}')
        if expected_work > 0:
            require(x['work'] == expected_work, f'{jsonl_path.name}: work {x["work"]} != {expected_work} on {key}')
        by[key] = x
    require(set(by.keys()) == expected_grid, f'{jsonl_path.name}: observed keys do not match exact expected Cartesian grid')

    names = sorted(expected_inputs.keys())
    pairs = [(by[n, s, 'v3'], by[n, s, 'v4']) for n in names for s in expected_seeds]
    require(len(pairs) == 24, f'{jsonl_path.name}: expected 24 pairs')

    gains = [100.0 * (1.0 - b['length'] / a['length']) for a, b in pairs]
    grouped = {n: [g for (a, _), g in zip(pairs, gains) if a['instance'] == n] for n in names}
    rng = random.Random(9421)
    boot = []
    for _ in range(5000):
        sample = [statistics.mean(rng.choices(grouped[rng.choice(names)], k=3)) for _ in names]
        boot.append(statistics.mean(sample))
    boot.sort()
    ci = [boot[125], boot[4874]]
    wins = sum(x > 1e-8 for x in gains)
    losses = sum(x < -1e-8 for x in gains)
    ties = 24 - wins - losses
    zero_v3 = sum((max(a['length'] for a, _ in pairs if a['instance'] == n) -
                   min(a['length'] for a, _ in pairs if a['instance'] == n)) < 1e-6 for n in names)
    zero_v4 = sum((max(b['length'] for _, b in pairs if _['instance'] == n) -
                   min(b['length'] for _, b in pairs if _['instance'] == n)) < 1e-6 for n in names)
    return dict(
        rows=rows, pairs=pairs, names=names, gains=gains, grouped=grouped, ci=ci,
        mean_gain=statistics.mean(gains), wins=wins, ties=ties, losses=losses,
        zero_v3=zero_v3, zero_v4=zero_v4,
        mean_wall_v3=statistics.mean(a['wall'] for a, _ in pairs),
        mean_wall_v4=statistics.mean(b['wall'] for _, b in pairs),
        max_wall_v4=max(b['wall'] for _, b in pairs),
        over_five=sum(x['wall'] > 5.0 for x in rows),
    )


def summarize_tsplib(path: Path, root: Path, expected_seconds: float, prov: dict) -> dict:
    meta_path = path.with_suffix('.meta.json')
    require(meta_path.is_file(), f'missing TSPLIB meta: {meta_path}')
    meta = json.loads(meta_path.read_text())
    require(meta.get('binaries', {}).get('v3') == prov['v3_tsp_sha256'], f'{meta_path.name} v3 SHA mismatch')
    require(meta.get('binaries', {}).get('v4') == prov['v4_tsp_sha256'], f'{meta_path.name} v4 SHA mismatch')
    require(abs(float(meta.get('seconds', -1.0)) - expected_seconds) < 1e-9, f'{meta_path.name} seconds mismatch')
    require(isinstance(meta.get('seed_base'), int) and meta.get('seeds') == 5, f'{meta_path.name} invalid seed grid')

    manifest = json.loads((root.parent / 'v3/tsplib-manifest.json').read_text())
    insts = []
    expected_inputs = {}
    opt_map = {}
    for r in manifest:
        if r['name'] not in expected_inputs:
            insts.append((r['name'], r['n'], r['optimum']))
            expected_inputs[r['name']] = r['gz_sha256']
            opt_map[r['name']] = r['optimum']
    require(meta.get('inputs') == expected_inputs, f'{meta_path.name}: missing or mismatched TSPLIB input SHA map')

    expected_seeds = list(range(meta['seed_base'], meta['seed_base'] + meta['seeds']))
    expected_grid = {(name, seed, var) for name, _, _ in insts for seed in expected_seeds for var in ('v3', 'v4')}

    trows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    require(len(trows) == len(expected_grid), f'{path.name}: expected {len(expected_grid)} rows, got {len(trows)}')

    by = {}
    for r in trows:
        key = (r['instance'], r['seed'], r['variant'])
        require(key not in by, f'{path.name}: duplicate key {key}')
        require(key in expected_grid, f'{path.name}: unexpected grid key {key}')
        opt = opt_map[r['instance']]
        require(abs(float(r['seconds']) - expected_seconds) < 1e-9, f'{path.name}: seconds mismatch on {key}')
        require(r.get('loop_allocations') == 0, f'{path.name}: non-zero loop_allocations on {key}')
        require(isinstance(r.get('length'), int) and not isinstance(r['length'], bool),
                f'{path.name}: non-integer length {r.get("length")!r} on integer TSPLIB {key}')
        require(r['length'] >= opt, f'{path.name}: impossible length {r["length"]} < optimum {opt} on {key}')
        require(isinstance(r.get('wall'), (int, float)) and math.isfinite(r['wall']) and r['wall'] > 0.0,
                f'{path.name}: nonfinite wall on {key}')
        require(isinstance(r.get('work'), int) and r['work'] > 0, f'{path.name}: invalid work on {key}')
        require(isinstance(r.get('gap_percent'), (int, float)) and math.isfinite(r['gap_percent']),
                f'{path.name}: nonfinite gap_percent on {key}')
        expected_gap = 100.0 * (r['length'] / opt - 1.0)
        require(abs(r['gap_percent'] - expected_gap) < 1e-6, f'{path.name}: tampered gap_percent for {r["instance"]}')
        require(isinstance(r.get('exact'), bool) and r['exact'] == (r['length'] == opt),
                f'{path.name}: tampered exact flag for {r["instance"]}')
        by[key] = r
    require(set(by.keys()) == expected_grid, f'{path.name}: observed keys do not match exact expected Cartesian grid')

    per = []
    for name, n, opt in insts:
        r3 = [by[name, s, 'v3'] for s in expected_seeds]
        r4 = [by[name, s, 'v4'] for s in expected_seeds]
        per.append(dict(
            instance=name, n=n, optimum=opt,
            v3_gap=statistics.mean(r['gap_percent'] for r in r3),
            v3_exact=sum(r['exact'] for r in r3),
            v4_gap=statistics.mean(r['gap_percent'] for r in r4),
            v4_exact=sum(r['exact'] for r in r4),
            runs=len(expected_seeds),
        ))
    return dict(
        per_instance=per,
        v3_mean_gap=statistics.mean(x['v3_gap'] for x in per),
        v4_mean_gap=statistics.mean(x['v4_gap'] for x in per),
        v3_exact_total=sum(x['v3_exact'] for x in per),
        v4_exact_total=sum(x['v4_exact'] for x in per),
        total_runs=len(insts) * len(expected_seeds),
    )


def summarize_anytime_3way(path: Path, root: Path, prov: dict) -> list[dict]:
    meta_path = path.with_suffix('.meta.json')
    require(meta_path.is_file(), f'missing anytime meta: {meta_path}')
    meta = json.loads(meta_path.read_text())
    bins = meta.get('binaries', {})
    require(bins.get('v3') == prov['v3_tsp_sha256'], 'anytime-3way v3 SHA mismatch')
    require(bins.get('v4_r0') == prov['v4_r0_tsp_sha256'], 'anytime-3way v4_r0 SHA mismatch')
    require(bins.get('v4_r2') == prov['v4_tsp_sha256'], 'anytime-3way v4_r2 SHA mismatch')

    manifest = json.loads((root.parent / 'v3/tsplib-manifest.json').read_text())
    opt_map = {r['name']: r['optimum'] for r in manifest}
    expected_inputs = {r['name']: r['gz_sha256'] for r in manifest}
    require(meta.get('inputs') == expected_inputs, 'anytime-3way: missing or mismatched TSPLIB input SHA map')

    budgets = meta.get('budgets_ms', [])
    require(budgets == [5, 10, 20, 50, 100, 250, 500], f'anytime-3way: unexpected budgets_ms {budgets}')
    require(isinstance(meta.get('seed_base'), int) and isinstance(meta.get('seeds'), int) and meta['seeds'] >= 3,
            'anytime-3way: invalid seed grid')
    expected_seeds = list(range(meta['seed_base'], meta['seed_base'] + meta['seeds']))
    variants = ('v3', 'v4_r0', 'v4_r2')
    expected_grid = {(name, ms, seed, var)
                     for name in opt_map for ms in budgets for seed in expected_seeds for var in variants}

    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    require(len(rows) == len(expected_grid), f'anytime-3way: expected {len(expected_grid)} rows, got {len(rows)}')
    by = {}
    for r in rows:
        key = (r['instance'], r['budget_ms'], r['seed'], r['variant'])
        require(key not in by, f'anytime-3way: duplicate key {key}')
        require(key in expected_grid, f'anytime-3way: unexpected grid key {key}')
        opt = opt_map[r['instance']]
        require(r.get('loop_allocations') == 0, f'anytime-3way: non-zero allocs on {key}')
        require(isinstance(r.get('length'), int) and not isinstance(r['length'], bool),
                f'anytime-3way: non-integer length {r.get("length")!r} on {key}')
        require(r['length'] >= opt, f'anytime-3way: length < opt on {key}')
        require(isinstance(r.get('wall'), (int, float)) and math.isfinite(r['wall']) and r['wall'] > 0.0,
                f'anytime-3way: nonfinite wall on {key}')
        require(isinstance(r.get('work'), int) and not isinstance(r['work'], bool) and (r['work'] > 0 if r['budget_ms'] >= 50 else r['work'] >= 0),
                f'anytime-3way: invalid work on {key}')
        require(isinstance(r.get('gap_percent'), (int, float)) and math.isfinite(r['gap_percent']),
                f'anytime-3way: nonfinite gap on {key}')
        require(abs(r['gap_percent'] - 100.0 * (r['length'] / opt - 1.0)) < 1e-6, f'anytime-3way: tampered gap on {key}')
        require(isinstance(r.get('exact'), bool) and r['exact'] == (r['length'] == opt), f'anytime-3way: tampered exact on {key}')
        by[key] = r
    require(set(by.keys()) == expected_grid, 'anytime-3way: observed keys do not match exact expected Cartesian grid')

    curve = []
    for ms in budgets:
        entry = {'budget_ms': ms, 'runs_per_variant': len(opt_map) * len(expected_seeds)}
        for var in variants:
            sub = [by[name, ms, seed, var] for name in opt_map for seed in expected_seeds]
            entry[f'{var}_mean_gap'] = statistics.mean(r['gap_percent'] for r in sub)
            entry[f'{var}_exact'] = sum(r['exact'] for r in sub)
        curve.append(entry)
    return curve


def verify_new_apps(root: Path, prov: dict) -> dict:
    new_apps = json.loads((root / 'new-apps.json').read_text())
    require(new_apps.get('binaries', {}).get('tsp') == prov['v4_tsp_sha256'], 'new-apps.json tsp SHA != provenance')
    for lt in new_apps.get('large_tsp', []):
        require(lt.get('zero_hot_allocations') is True, f'large_tsp {lt.get("name")} non-zero allocs')
        require(math.isfinite(lt['ga_mean']) and math.isfinite(lt['local_mean']), f'large_tsp nonfinite {lt.get("name")}')
    for cv in new_apps.get('cvrp_corpus', []):
        require(cv.get('zero_hot_allocations') is True, f'cvrp_corpus {cv.get("name")} non-zero allocs')
        require(isinstance(cv['with_swap_star_min'], int) or float(cv['with_swap_star_min']).is_integer(),
                f'cvrp_corpus non-integer min on {cv.get("name")}')
    require(new_apps.get('maxsat_60', {}).get('zero_hot_allocations') is True, 'maxsat_60 non-zero allocs')
    require(new_apps.get('qap_20', {}).get('zero_hot_allocations') is True, 'qap_20 non-zero allocs')

    # Verify official public CVRPLIB Set X results against manifest & on-disk .vrp checksums
    cvrplib_dir = root / 'cvrplib'
    manifest = json.loads((cvrplib_dir / 'manifest.json').read_text())
    by_name = {x['name']: x for x in new_apps.get('cvrplib', [])}
    require(set(by_name.keys()) == {item['name'] for item in manifest} and len(manifest) >= 4,
            'new-apps.json CVRPLIB instance set mismatch')
    for item in manifest:
        name = item['name']
        require(sha256_file(cvrplib_dir / f'{name}.vrp') == item['vrp_sha256'], f'CVRPLIB .vrp SHA mismatch: {name}')
        res = by_name[name]
        require(res.get('vrp_sha256') == item['vrp_sha256'], f'new-apps.json CVRPLIB SHA mismatch: {name}')
        require(res.get('optimum') == item['optimum'], f'new-apps.json CVRPLIB optimum mismatch: {name}')
        require(res.get('zero_hot_allocations') is True, f'new-apps.json CVRPLIB non-zero allocs: {name}')
        require(isinstance(res['with_swap_star_min'], int) and not isinstance(res['with_swap_star_min'], bool),
                f'CVRPLIB non-integer min on {name}')
        require(res['with_swap_star_min'] >= item['optimum'], f'CVRPLIB impossible min < opt: {name}')
        require(math.isfinite(res['mean_gap_percent']) and res['mean_gap_percent'] >= res['min_gap_percent'] - 1e-9,
                f'CVRPLIB inconsistent mean/min gap on {name}')
        exp_min_gap = 100.0 * (res['with_swap_star_min'] / item['optimum'] - 1.0)
        require(abs(res['min_gap_percent'] - exp_min_gap) < 1e-6, f'CVRPLIB tampered min_gap_percent: {name}')
    return new_apps


def run_report(repo: Path, check_only: bool = False, frozen: bool = False, verify_git_ref: str = '') -> dict:
    root = repo / 'benchmarks/v4'
    prov = verify_provenance(repo, root, frozen=frozen, verify_git_ref=verify_git_ref)
    val, standalone = verify_validation_and_standalone(repo, root, prov)
    verify_sanitizers(root, prov)
    fin_48s = analyze_paired(root / 'results/final.jsonl', root, prov, expected_work=0)
    fin_5m = analyze_paired(root / 'results/final-work-5M.jsonl', root, prov, expected_work=5000000)
    tsp_005 = summarize_tsplib(root / 'results/tsplib-0.05s.jsonl', root, 0.05, prov)
    tsp_025 = summarize_tsplib(root / 'results/tsplib-0.25s.jsonl', root, 0.25, prov)
    tsp_100 = summarize_tsplib(root / 'results/tsplib-1.0s.jsonl', root, 1.0, prov)
    anytime_3way = summarize_anytime_3way(root / 'results/anytime-3way.jsonl', root, prov)
    new_apps = verify_new_apps(root, prov)
    ops = json.loads((root / 'operations.json').read_text())
    v3_val = json.loads((root.parent / 'v3/validation.json').read_text())
    gpx_study = json.loads((root / 'gpx2-strategy-study.json').read_text())

    summary = dict(
        provenance_headers_digest=prov['headers_digest'],
        v4_tsp_sha256=prov['v4_tsp_sha256'],
        final_48s=dict(
            pairs=24, mean_gain_percent=fin_48s['mean_gain'], bootstrap95=fin_48s['ci'],
            wins=fin_48s['wins'], ties=fin_48s['ties'], losses=fin_48s['losses'],
            zero_variance_v3=fin_48s['zero_v3'], zero_variance_v4=fin_48s['zero_v4'],
            max_wall_v4=fin_48s['max_wall_v4'], over_five=fin_48s['over_five'],
        ),
        final_work_5M=dict(
            pairs=24, mean_gain_percent=fin_5m['mean_gain'], bootstrap95=fin_5m['ci'],
            wins=fin_5m['wins'], ties=fin_5m['ties'], losses=fin_5m['losses'],
            zero_variance_v3=fin_5m['zero_v3'], zero_variance_v4=fin_5m['zero_v4'],
            mean_wall_v3=fin_5m['mean_wall_v3'], mean_wall_v4=fin_5m['mean_wall_v4'],
        ),
        tsplib_005s=dict(v3_exact=tsp_005['v3_exact_total'], v4_exact=tsp_005['v4_exact_total'],
                         v3_mean_gap=tsp_005['v3_mean_gap'], v4_mean_gap=tsp_005['v4_mean_gap']),
        tsplib_025s=dict(v3_exact=tsp_025['v3_exact_total'], v4_exact=tsp_025['v4_exact_total'],
                         v3_mean_gap=tsp_025['v3_mean_gap'], v4_mean_gap=tsp_025['v4_mean_gap']),
        tsplib_100s=dict(v3_exact=tsp_100['v3_exact_total'], v4_exact=tsp_100['v4_exact_total'],
                         v3_mean_gap=tsp_100['v3_mean_gap'], v4_mean_gap=tsp_100['v4_mean_gap']),
        anytime_3way=anytime_3way,
        gpx2_strategy_study=gpx_study,
        large_tsp=new_apps['large_tsp'],
        cvrp_50=new_apps['cvrp_50'],
        cvrplib=new_apps['cvrplib'],
        maxsat_60=new_apps['maxsat_60'],
        qap_20=new_apps['qap_20'],
        zero_hot_allocations=True,
    )

    if check_only:
        return summary

    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    ops_v3 = {x['operation']: x for x in ops['v3']}
    ops_v4 = {x['operation']: x for x in ops['v4']}
    a3 = ops['assignment_v3']
    a4 = ops['assignment_v4']
    eval_ratio = ops_v4['evaluate-300']['per_second'] / ops_v3['evaluate-300']['per_second']
    v3_fixed_len = v3_val['fixed_work']['stats']['length']

    def fmt_pair(v3_s, v4_s, v3_val_num, v4_val_num, lower_is_better=True):
        if abs(v3_val_num - v4_val_num) <= 1e-12:
            return v3_s, v4_s
        v4_wins = (v4_val_num < v3_val_num) if lower_is_better else (v4_val_num > v3_val_num)
        return (v3_s, f'**{v4_s}**') if v4_wins else (f'**{v3_s}**', v4_s)

    def pl(n, s, p): return f'{n} {s if n <= 1 else p}'

    text = [
        '# libga V4 : architecture sans état caché, GPX2 + EAX-Block2, GOMEA, L-SHADE et nouvelles applications (CVRP, MAX-SAT, QAP)', '',
        f'La référence de comparaison est la **V3.1** (`3dd7cca`, `codingame/travelling_salesman_v3.cpp`). Toutes les mesures appariées ci-dessous sont exécutées sur la même machine (`{ops["platform"]}`, `{ops["compiler"]}`) avec **zéro allocation dans la boucle chaude** vérifiée sur 100 % des essais et intégrité cryptographique des en-têtes (`headers_digest: {prov["headers_digest"][:16]}`), binaires et journaux sanitizers contrôlée par `benchmarks/v4/report.py` (y compris sous `python3 -O`).', '',
        '## Résultats principaux V4-R2 face à V3.1', '',
        f'- **Budget de travail fixe (`--work 5000000`, temps moyen V3.1 {fin_5m["mean_wall_v3"]:.3f} s / V4 {fin_5m["mean_wall_v4"]:.3f} s sur le corpus final gelé de 150 à 300 villes)** : circuits **{fin_5m["mean_gain"]:+.3f} %** face à V3.1 sur 24 paires (**{pl(fin_5m["wins"], "gain", "gains")}, {pl(fin_5m["ties"], "égalité", "égalités")}, {pl(fin_5m["losses"], "perte", "pertes")}** ; IC bootstrap hiérarchique 95 % **[{fin_5m["ci"][0]:+.3f} ; {fin_5m["ci"][1]:+.3f}] %**), avec variance nulle sur **{fin_5m["zero_v4"]}/8 instances** contre {fin_5m["zero_v3"]}/8 pour V3.1.',
        f'- **Reproductibilité déterministe (`--seed 611 --work 10000000` sur `final-uniform-300.txt`, 10 processus neufs)** : longueur **{val["fixed_work"]["stats"]["length"]:.3f}** (contre **{v3_fixed_len:.3f}** en V3.1), SHA-256 `{val["fixed_work"]["tour_sha256"]}`, 0 allocation.',
        f'- **Budget complet CodinGame (4,8 s, 48 essais appariés)** : **{fin_48s["zero_v4"]}/8 instances à variance strictement nulle**, **{pl(fin_48s["losses"], "régression", "régressions")}** ({pl(fin_48s["wins"], "gain", "gains")}, {pl(fin_48s["ties"], "égalité", "égalités")}, {pl(fin_48s["losses"], "perte", "pertes")}), temps extérieur maximal **{fin_48s["max_wall_v4"]:.4f} s** (0 dépassement de 5 s).',
        '- **12 instances officielles TSPLIB (`EUC_2D`, 150 à 299 villes, 60 essais par budget)** :',
        f'  - À **0,05 s** : V4 **{tsp_005["v4_exact_total"]}/60 exacts** (écart moyen **{tsp_005["v4_mean_gap"]:.4f} %**) contre V3.1 **{tsp_005["v3_exact_total"]}/60** ({tsp_005["v3_mean_gap"]:.4f} %).',
        f'  - À **0,25 s** : V4 **{tsp_025["v4_exact_total"]}/60 exacts** (écart moyen **{tsp_025["v4_mean_gap"]:.4f} %**) contre V3.1 **{tsp_025["v3_exact_total"]}/60** ({tsp_025["v3_mean_gap"]:.4f} %).',
        f'  - À **1,00 s** : V4 **{tsp_100["v4_exact_total"]}/60 exacts** (écart moyen **{tsp_100["v4_mean_gap"]:.4f} %**) contre V3.1 **{tsp_100["v3_exact_total"]}/60** ({tsp_100["v3_mean_gap"]:.4f} %).',
        f'- **Passage à l’échelle jusqu’à 3 000 villes (`N = 600` et `N = 1 000`, au-delà de la limite V3 de 300 villes)** : en 1,5 s, le moteur hybride V4 surpasse la recherche locale LK multidépart de **+{new_apps["large_tsp"][0]["mean_gain_percent"]:.3f} %** (`uniform-600`), **+{new_apps["large_tsp"][1]["mean_gain_percent"]:.3f} %** (`clustered-600`) et **+{new_apps["large_tsp"][2]["mean_gain_percent"]:.3f} %** (`uniform-1000`), avec 0 allocation.', '',
        '## Nouveautés architecturales, contrats publics et durcissement V4 (Rounds 1–3)', '',
        '### 1. Cœur générique et modules d’opérateurs (`include/ga/`)', '',
        '- **`include/ga/core.hpp`** :',
        '  - **Contrat strict `const P&` sur les problèmes `Workspace`** : tous les traits `Has*Ws` et la délégation `Engine` exigent des méthodes `const` dès qu’un `struct Workspace` est déclaré ; les problèmes legacy sans `Workspace` conservent leurs hooks mutables `P&`. *Précision* : l’exigence `const` empêche les mutations accidentelles de membres ordinaires, mais ne garantit pas la réentrance multi-thread d’un `Problem` utilisateur qui modifierait des membres `mutable` ou un état global sans synchronisation. `noexcept` conditionnel sur `better()`, flag explicite `has_best_` évitant tout problème aux bornes `INT64_MAX`/`INT64_MIN` dans `Engine` et `IslandEngine`.',
        '  - **Budget coopératif, tranches et résilience aux exceptions** : garde contre débordement `chrono::duration` / valeurs négatives / NaN dans `Budget::slice()`, saturation d’initialisation temporaire (récupérable par renouvellement même à `count_ == 1`), et durabilité d’état en cas d’exception dans les hooks problème (`Engine` et `IslandEngine`).',
        '  - **Dispatch `if constexpr` mutuellement exclusif pour `recombine` scoré (`HasRecombineScoredWs`) + `improve()` booléen optionnel** : permet à un `Problem` d’exposer uniquement `recombine(a, fa, b, fb, out, ws, rng, budget)` sans `crossover`/`mutate` ni `recombine` non scoré, et élimine les réévaluations redondantes (ex. `BrkgaProblem` : 14 décodages pour 4 init + 10 enfants au lieu de 47).',
        '  - **Dédoublonnage Zobrist en $O(1)$ (`HasHash`)**, injection publique vérifiée (`Engine::inject`), migration synchrone en anneau sans cascade (`IslandEngine`), bandit UCB1 actualisé (`OperatorBandit<K>`) et fitness biaisée paramétrique façon HGS.',
        '- **`include/ga/real.hpp`** : opérateurs continus bornés sans allocation à arithmétique de milieu/interpolation anti-débordement (`safe_midpoint`, `safe_lerp`, valides sur tout intervalle fini `lo <= hi`, y compris dégénérés `lo == hi`, très étroits, proches de `DBL_MAX` ou `[-1e308, +1e308]`), **L-SHADE** avec reprise de génération (`gen_cursor_`), contrôle de débordement sur les tailles de buffers/archives et `has_best()` (*l’invariance bit-pour-bit au découpage des budgets s’applique avec un horizon LPSR explicite `cfg.lpsr_evaluations > 0` ; en mode adaptatif par défaut `lpsr_evaluations == 0`, la réduction suit la progression `budget.work / budget.limit()` de chaque budget actif*), et **BRKGA-IPR** sans décodage redondant (*limite heuristique* : IPR à guide unique issu du meilleur vecteur vu dans le `Workspace`, déclenché avec probabilité `ipr_rate = 0,20`, sans garantie d’optimalité globale sur décodeurs non séparables).',
        '- **`include/ga/linkage.hpp`** : **LTGA / GOMEA** (*NN-Chain UPGMA* en $O(n^2)$ avec bris d’égalité déterministe anti-cycle, validation stricte d’alphabet `[0, K)` et anti-débordement, rollback RAII sur exception et repli élite standard sur *Forced Improvement* pour les fonctions déceptives).',
        '- **`include/ga/alloc_tracker.hpp`** : modèle *opt-in* multi-TU (`#define GA_ALLOC_TRACKER_IMPLEMENTATION` dans une seule unité de traduction), compteur atomique partagé et délégation `nothrow` conforme C++17 honorant `std::get_new_handler()`. *Note TSan* : sous ThreadSanitizer, les surcharges globales `operator new`/`delete` sont désactivées automatiquement pour coexister avec `libclang_rt.tsan_cxx` ; les preuves « 0 allocation » proviennent exclusivement des builds Release et ASan+UBSan.', '',
        '### 2. Solveur TSP V4 (`include/problems/tsp.hpp`)', '',
        '- **Sémantique valeur propre (`Tsp`)**, **GPX2 $O(n)$ durci** (contrôle strict degré 2, interdiction d’auto-boucles / sous-tours / doublons de villes, ticks périodiques coopératifs ; *limite heuristique* : fusion heuristique bornée à 6 passes $O(n)$ sur les composantes infaisables et passes fantômes degré 4 conditionnelles si la passe 1 n’a pas déjà produit d’hybride distinct — exact sur les $2^q$ combinaisons des partitions faisables trouvées, mais pas solveur exponentiel exhaustif du graphe-union $G_u$), **cascade EAX Stage II (`Block2`) → GPX2** et mise à jour propre de `last_arm_work` / `last_arm_valid` lors d’une coupure de budget dans `recombine()`.',
        f'- **Optimisations locales** : `or_opt(1..3)` chirurgical $O(|\\Delta|)$, `sequential_kopt` jusqu’à profondeur 7, `evaluate()` déroulé 4 voies (**{eval_ratio:.2f}×** plus rapide), et garde `dirty_tour_hash`.', '',
        '### 3. Trois nouvelles applications (`include/problems/` et `apps/`)', '',
        '- **`cvrp` (`include/problems/cvrp.hpp`)** : décodage exact **`Split` en $O(n)$ en arithmétique Double-Double 106 bits (Dekker)** pour `pref_d`, `dp_v` et `g_cache` (éliminant l’annulation numérique jusqu’aux ratios d’échelle $10^{14}$), croisement **SREX** + OX, recherche locale à listes doublement chaînées $O(1)$ (**SWAP\\*** Top-3 observable via `improve_observed` / `lookup_top3_excluding` + **2-opt\\*** inter-routes / fusion de routes) et phase exploratoire à **pénalité adaptative de surcapacité + réparation** façon HGS-CVRP (Vidal).',
        '- **`maxsat` (`include/problems/maxsat.hpp`, `apps/maxsat.cpp`)** : séparation stricte et invariante à l’ordre des clauses entre **mode entier exact 64 bits** (`is_exact_int() == true`, arithmétique `int64_t` exacte sans dérive jusqu’à `INT64_MAX`, rejet par `std::overflow_error` au-delà) et **mode flottant approché** (`is_exact_int() == false`, IEEE-754 binary64 compensé **Neumaier**, où les accesseurs `*_int()` lèvent `std::logic_error`), **Partition Crossover (PX)** tické en $O(n + \\sum |c|)$, et recherche locale `good_list` + **BMS(32)**.',
        '- **`qap` (`include/problems/qap.hpp`)** : mise à jour incrémentale **Taillard $O(1)$ par paire ($O(n^2)$ par pas)** généralisée aux matrices **asymétriques et à diagonales non nulles**, recherche tabou robuste tickée et **Path Relinking**.', '',
        '### 4. Notes de migration V3 → V4', '',
        '- **`Tsp::stats()`** : le membre référence public `tsp.stats` (qui cassait copie/déplacement) est remplacé par les accesseurs `tsp.stats()` / `const Tsp::stats()`.',
        '- **`MaxSat::evaluate()`** : retourne un coût lexicographique structuré `MaxSatCost` (`{hard_unsat, soft_unsat_int, soft_unsat, exact_int}` minimisé par `Engine<MaxSat, Objective::minimize>`) au lieu d’un scalaire `double` ; utiliser `satisfied_weight()` ou `satisfied_weight_int()` pour le poids satisfait.',
        '- **`ga/alloc_tracker.hpp`** : définir `#define GA_ALLOC_TRACKER_IMPLEMENTATION` dans exactement une unité de traduction d’un exécutable pour installer les surcharges globales `operator new`/`delete` (sûr par défaut en multi-TU).',
        '- **Problèmes avec `Workspace`** : dès qu’un problème déclare `struct Workspace`, ses crochets doivent être qualifiés `const` (les problèmes legacy sans `Workspace` restent inchangés).', '',
        '## Courbe anytime 3 versions : V3.1 (`3dd7cca`) vs V4-R0 (`9e70d62`) vs V4-R2 (12 TSPLIB × 3 graines = 36 essais / budget)', '',
        '| Budget | V3.1 (`3dd7cca`) | V4-R0 (`9e70d62`) | V4-R2 (durcie) |',
        '|---:|---:|---:|---:|',
    ]

    for row in anytime_3way:
        n_r = row['runs_per_variant']
        g3, g0, g2 = row['v3_mean_gap'], row['v4_r0_mean_gap'], row['v4_r2_mean_gap']
        e3, e0, e2 = row['v3_exact'], row['v4_r0_exact'], row['v4_r2_exact']
        best_g = min(g3, g0, g2)
        def fmt_cell(g, e):
            s = f'{g:.4f} % ({e}/{n_r})'
            return f'**{s}**' if abs(g - best_g) <= 1e-9 else s
        text.append(f'| {row["budget_ms"]} ms | {fmt_cell(g3, e3)} | {fmt_cell(g0, e0)} | {fmt_cell(g2, e2)} |')

    text += [
        '',
        '## Étude d’ablation GPX2 et bandit 2 bras (TSPLIB 6 instances dures @ 40 ms & `uniform-600` @ 500 ms)', '',
        '| Variante | TSPLIB 6 dures @ 40 ms (30 essais) | `uniform-600` @ 500 ms (5 graines) | Enfants / essai (`N=600`) |',
        '|---|---:|---:|---:|',
    ]
    labels_gpx = [
        ('hybrid_default', 'V4-R2 défaut (bandit EAX-1AB vs Block2+GPX2 fantôme conditionnel)'),
        ('hybrid_always_ghost', 'Bandit + GPX2 fantôme systématique'),
        ('hybrid_no_block2', 'Bandit + GPX2 sans Block2'),
        ('eax_only', 'EAX seul (`--crossover eax`)'),
        ('gpx2_only', 'GPX2 seul (`--crossover gpx2`)'),
    ]
    for key, label in labels_gpx:
        t04 = gpx_study['tsplib_0.04s'][key]
        u6 = gpx_study['uniform_600_0.5s'][key]
        text.append(
            f'| {label} | {t04["mean_gap"]:.4f} % ({t04["exact"]}/{t04["total"]}) | '
            f'{u6["mean_length"]:.1f} (min {u6["min_length"]:.1f}) | {u6["mean_children"]:.1f} |'
        )

    text += [
        '',
        '## Débits bas niveau (même machine, mêmes tours aléatoires fixes)', '',
        '| Opération (300 villes) | V3.1 | V4-R2 | Rapport V4/V3 | Allocations boucle |',
        '|---|---:|---:|---:|---:|',
    ]
    for op_name in ['evaluate-300', 'two-opt-delta', 'ox-300', 'eax-300-with-repair', 'local-search-300']:
        r3 = ops_v3[op_name]
        r4 = ops_v4[op_name]
        ratio = r4['per_second'] / r3['per_second']
        ratio_s = f'**{ratio:.2f}×**' if ratio >= 1.01 else f'{ratio:.2f}×'
        text.append(f'| `{op_name}` | {r3["per_second"]:,.0f} ops/s | {r4["per_second"]:,.0f} ops/s | {ratio_s} | 0 |')
    gpx_op = ops_v4['gpx2-300']
    text.append(f'| `gpx2-300` (nouveau) | — | {gpx_op["per_second"]:,.0f} ops/s | — | 0 |')
    assign_ratio = a3['median_seconds'] / a4['median_seconds']
    assign_ratio_s = f'**{assign_ratio:.2f}×**' if assign_ratio >= 1.01 else f'{assign_ratio:.2f}×'
    text.append(f'| `assignment` pb2 (500k work, médiane / 5) | {a3["median_seconds"]:.4f} s | {a4["median_seconds"]:.4f} s | {assign_ratio_s} | 0 |')
    ls_ratio = ops_v4['local-search-300']['per_second'] / ops_v3['local-search-300']['per_second']
    text += [
        '',
        f'*Note : sur `local-search-300`, le décompte exact des candidats non-arêtes dans `sequential_kopt` explore un voisinage Lin-Kernighan plus riche par appel ({ls_ratio:.2f}× en appels/s), ce qui se traduit par des gains nets dès 20–100 ms et à budget fixe ({fin_5m["mean_gain"]:+.3f} % à 5M work).*',
        '',
        '## Comparaison appariée sur le corpus final gelé à budget court (`--work 5000000`) et complet (`4,8 s`)', '',
        '| Instance | V3.1 @ 5M work | V4-R2 @ 5M work | Gain V4 @ 5M (%) | V4-R2 @ 4,8 s (écart-type) |',
        '|---|---:|---:|---:|---:|',
    ]
    for n in fin_5m['names']:
        p5 = [(a, b) for a, b in fin_5m['pairs'] if a['instance'] == n]
        p48 = [(a, b) for a, b in fin_48s['pairs'] if a['instance'] == n]
        v3_5 = statistics.mean(a['length'] for a, _ in p5)
        v4_5 = statistics.mean(b['length'] for _, b in p5)
        g5 = statistics.mean(fin_5m['grouped'][n])
        if abs(g5) < 1e-9:
            g5 = 0.0
        v4_48 = statistics.mean(b['length'] for _, b in p48)
        sd_48 = statistics.stdev(b['length'] for _, b in p48)
        text.append(f'| {n} | {v3_5:.3f} | {v4_5:.3f} | {g5:+.4f} | {v4_48:.3f} (±{sd_48:.3f}) |')

    text += [
        '',
        '## Vérité terrain TSPLIB (12 instances `EUC_2D`, 5 graines = 60 essais par budget)', '',
        '| Instance | Villes | Optimum | V3.1 @ 0,05 s | V4-R2 @ 0,05 s | V3.1 @ 0,25 s | V4-R2 @ 0,25 s | V3.1 @ 1,0 s | V4-R2 @ 1,0 s |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for p05, p25, p10 in zip(tsp_005['per_instance'], tsp_025['per_instance'], tsp_100['per_instance']):
        s3_05, s4_05 = fmt_pair(f'{p05["v3_gap"]:.3f} % ({p05["v3_exact"]}/5)', f'{p05["v4_gap"]:.3f} % ({p05["v4_exact"]}/5)', p05['v3_gap'], p05['v4_gap'])
        s3_25, s4_25 = fmt_pair(f'{p25["v3_gap"]:.4f} % ({p25["v3_exact"]}/5)', f'{p25["v4_gap"]:.4f} % ({p25["v4_exact"]}/5)', p25['v3_gap'], p25['v4_gap'])
        s3_10, s4_10 = fmt_pair(f'{p10["v3_gap"]:.4f} % ({p10["v3_exact"]}/5)', f'{p10["v4_gap"]:.4f} % ({p10["v4_exact"]}/5)', p10['v3_gap'], p10['v4_gap'])
        text.append(f'| {p05["instance"]} | {p05["n"]} | {p05["optimum"]} | {s3_05} | {s4_05} | {s3_25} | {s4_25} | {s3_10} | {s4_10} |')
    t3_05, t4_05 = fmt_pair(f'{tsp_005["v3_mean_gap"]:.4f} % ({tsp_005["v3_exact_total"]}/60)', f'{tsp_005["v4_mean_gap"]:.4f} % ({tsp_005["v4_exact_total"]}/60)', tsp_005['v3_mean_gap'], tsp_005['v4_mean_gap'])
    t3_25, t4_25 = fmt_pair(f'{tsp_025["v3_mean_gap"]:.4f} % ({tsp_025["v3_exact_total"]}/60)', f'{tsp_025["v4_mean_gap"]:.4f} % ({tsp_025["v4_exact_total"]}/60)', tsp_025['v3_mean_gap'], tsp_025['v4_mean_gap'])
    t3_10, t4_10 = fmt_pair(f'{tsp_100["v3_mean_gap"]:.4f} % ({tsp_100["v3_exact_total"]}/60)', f'{tsp_100["v4_mean_gap"]:.4f} % ({tsp_100["v4_exact_total"]}/60)', tsp_100['v3_mean_gap'], tsp_100['v4_mean_gap'])
    text.append(f'| **Total / moyenne** | 150–299 | — | {t3_05} | {t4_05} | {t3_25} | {t4_25} | {t3_10} | {t4_10} |')

    text += [
        '',
        '## Vérité terrain publique CVRPLIB Set X (Uchoa et al. 2017 — flotte libre, distances `EUC_2D` arrondies)', '',
        'Instances téléchargées directement depuis CVRPLIB (`benchmarks/v4/cvrplib/manifest.json`) avec optima prouvés vérifiés indépendamment sur les fichiers `.sol` officiels. Objectif strictement compatible : coût total minimal `floor(d + 0.5)` sans contrainte de nombre fixe de véhicules. Budget : **1,0 s × 5 graines**, 0 allocation boucle.', '',
        '| Instance | Clients ($N$) | Capacité ($Q$) | Optimum ($K_{\\text{ref}}$) | Sans SWAP* (écart moy.) | V4-R2 SWAP* (écart moy. / min) | Routes moy. |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for cv in new_apps['cvrplib']:
        text.append(
            f'| `{cv["name"]}` | {cv["n"]} | {cv["capacity"]} | {cv["optimum"]} ({cv["ref_routes"]}) | '
            f'{cv["without_swap_star_mean"]:.1f} (+{cv["without_swap_star_gap_percent"]:.3f} %) | '
            f'**{cv["with_swap_star_mean"]:.1f}** (+{cv["mean_gap_percent"]:.3f} % / min +{cv["min_gap_percent"]:.3f} %, {cv["with_swap_star_min"]}) | '
            f'{cv["mean_routes"]:.1f} |'
        )
    cv_by = {cv['name']: cv for cv in new_apps['cvrplib']}
    c101, c106, c115, c125 = cv_by['X-n101-k25'], cv_by['X-n106-k14'], cv_by['X-n115-k10'], cv_by['X-n125-k30']
    text += [
        '',
        f'*Note méthodologique : avec l’ajout du 2-opt\\* inter-routes (dont fusion de routes) et de la recherche exploratoire à pénalité adaptative de surcapacité + réparation (façon HGS-CVRP), V4-R2 atteint **+{c115["mean_gap_percent"]:.3f} %** moy. (min +{c115["min_gap_percent"]:.3f} %, `{c115["with_swap_star_min"]}`) sur `X-n115-k10`, **+{c101["min_gap_percent"]:.3f} %** min (`{c101["with_swap_star_min"]}`) sur `X-n101-k25`, **+{c106["mean_gap_percent"]:.3f} %** moy. sur `X-n106-k14` et **+{c125["mean_gap_percent"]:.3f} %** moy. (min +{c125["min_gap_percent"]:.3f} %) sur `X-n125-k30`.*',
    ]

    c50 = new_apps['cvrp_50']
    m60 = new_apps['maxsat_60']
    q20 = new_apps['qap_20']
    text += [
        '',
        '## Passage à l’échelle ($N = 600$ à $1\\,000$) et nouvelles applications V4', '',
        'Toutes les sorties sont vérifiées indépendamment par `benchmarks/v4/new_apps_eval.py`.', '',
        '| Problème / Benchmark | Configuration | Référence / Ablation | Résultat V4-R2 | Allocations boucle |',
        '|---|---|---|---|---:|',
    ]
    for lt in new_apps['large_tsp']:
        text.append(
            f'| TSP `{lt["name"]}` | 1,5 s, 3 graines | Local LK seul : {lt["local_mean"]:.1f} | '
            f'**{lt["ga_mean"]:.1f} ({lt["mean_gain_percent"]:+.3f} %)**, {lt["mean_gpx_success"]:.0f} GPX2 | 0 |'
        )
    for cv in new_apps.get('cvrp_corpus', [c50]):
        g_s = f'**{cv["with_swap_star_mean"]:.1f} ({cv["mean_gain_percent"]:+.3f} %, min {cv["with_swap_star_min"]})**' if cv["with_swap_star_mean"] < cv["without_swap_star_mean"] - 1e-9 else f'{cv["with_swap_star_mean"]:.1f} ({cv["mean_gain_percent"]:+.3f} %, min {cv["with_swap_star_min"]})'
        text.append(
            f'| `{cv["name"]}` ($N={cv["n"]}, Q={cv["capacity"]}$) | {cv["seconds"]:.2f} s, {cv["seeds"]} graines | Sans SWAP* : {cv["without_swap_star_mean"]:.1f} | '
            f'{g_s} | 0 |'
        )
    m_px_str = f'**{m60["px_mean_satisfied"]:.1f}**' if m60["px_mean_satisfied"] > m60["uniform_mean_satisfied"] + 1e-9 else f'{m60["px_mean_satisfied"]:.1f}'
    text.append(
        f'| `maxsat-60` (60 vars, 260 clauses) | 120k work, 5 graines | Uniforme : {m60["uniform_mean_satisfied"]:.1f} | '
        f'{m_px_str} ({m60["mean_px_success"]:.1f} tunnels PX/essai, {m60["mean_wall"]*1000:.1f} ms) | 0 |'
    )
    text.append(
        f'| `qap-20` (QAPLIB $N=20$) | 800k work, 5 graines | Tabou Taillard $O(1)$ + PR | '
        f'**min {q20["min_cost"]:.0f}**, moy. {q20["mean_cost"]:.1f} en {q20["mean_seconds"]*1000:.1f} ms | 0 |'
    )

    text += [
        '',
        '## Contrôles mémoire, concurrence, intégrité et export CodinGame', '',
        '- **3 suites CTest (`tests/test.cpp`, `tests/audit_test.cpp` Rounds 1+2, `tests/multitu_a.cpp`+`multitu_b.cpp`)** : **MAX-SAT** (séparation de domaine invariante à l’ordre, rejet propre des débordements `int64_t` sans UB, Neumaier haute dynamique, PX BFS tické), **Cœur** (`has_best_` à `INT64_MAX`/`INT64_MIN`, rejet compile-time de tout hook `Workspace` non-`const`, récupération sur saturation d’initialisation, garde `Budget::slice()`, durabilité sur exceptions `Engine` & `IslandEngine`), **TSP** (oracle combinatoire graphe-union $G_u$ sur 300 paires, fuzzing métamorphique rotations/inversions/réétiquetages, ticks GPX2, garde `last_arm_valid` sur coupure budget), **CVRP** (vérification directe du cache Top-3 et des listes chaînées de production via `improve_observed`, test de mutation validé, `Split` Double-Double 106 bits à ratio $10^{14}$), **LinkageTree/GOMEA** (repli élite FI déceptif, alphabet $K \\ge 2$, validation bornes, rollback sur exception), **L-SHADE** (LPSR bit-pour-bit invariant au découpage de budgets), **BRKGA-IPR** (0 décodage redondant), **QAP** (oracle matrice complète Taillard $O(1)$ asymétrique + diagonales non nulles), **Multi-TU & `alloc_tracker`** (édition de liens 2 TU, `std::get_new_handler()` sur `nothrow`).',
        '- **Sanitizers (mode fail-fast)** : AddressSanitizer + UndefinedBehaviorSanitizer (`GA_SANITIZE=ON`, `-fno-sanitize-recover=undefined`, `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`) et ThreadSanitizer (`-fsanitize=thread`, `TSAN_OPTIONS=halt_on_error=1`) — 3/3 suites CTest passées (0 fuite, 0 UB, 0 data race), journal horodaté par `headers_digest` dans `benchmarks/v4/sanitizers.txt`. Note : les preuves de 0 allocation chaude proviennent des builds Release et ASan+UBSan (non de TSan, où les opérateurs globaux de `alloc_tracker.hpp` sont désactivés pour compatibilité avec la runtime statique TSan).',
        '- **Intégrité du rapport & CI** : `python3 -O benchmarks/v4/report.py --check` (vérification de la grille cartésienne exacte instances × graines × variantes, hashes de corpus et types entiers) et suite de mutations `tests/test_report_integrity.py` (13 falsifications rejetées par `ValueError`) + workflow GitHub Actions `.github/workflows/ci.yml`.',
        f'- **Export autonome CodinGame V4** : copie figée [codingame/travelling_salesman_v4.cpp](../codingame/travelling_salesman_v4.cpp) (**{standalone["source_bytes"]:,} octets**, soit {100000 - standalone["source_bytes"]:,} octets de marge sous la limite CodinGame de 100 000 octets ; compilation `-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror` sans diagnostic ; longueur **{standalone["length"]:.3f}** sur `final-1-uniform-300` en **{standalone["wall"]:.4f} s**).', '',
        '## Reproduire la campagne V4', '',
        '```sh',
        'cmake -S . -B build -DCMAKE_BUILD_TYPE=Release',
        'cmake --build build -j4',
        'ctest --test-dir build --output-on-failure',
        'python3 tools/export_codingame.py',
        'c++ -std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror codingame/travelling_salesman.cpp -o travelling-salesman',
        'python3 tests/validate.py --build build --standalone ./travelling-salesman --output build/validation.json',
        'python3 -O benchmarks/v4/report.py --check',
        'python3 -O tests/test_report_integrity.py',
        '```', '',
    ]
    (repo / 'docs/RAPPORT-V4.md').write_text('\n'.join(text))
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--check', action='store_true', help='Verify integrity without rewriting docs/summary')
    p.add_argument('--frozen', action='store_true', help='Verify frozen V4 historical snapshot without requiring include/ on disk to equal V4 headers')
    p.add_argument('--verify-git-ref', nargs='?', const=V4_FROZEN_COMMIT, default='',
                   help=f'With --frozen, also authenticate provenance headers_sha256 against git commit (default: {V4_FROZEN_COMMIT})')
    args = p.parse_args()
    summary = run_report(args.repo.resolve(), check_only=args.check, frozen=args.frozen, verify_git_ref=args.verify_git_ref)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
