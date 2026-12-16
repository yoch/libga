#!/usr/bin/env python3
"""Verify benchmarks/v6_1/results.json provenance, raw per-seed observations, and recomputed aggregates,
and generate docs/REPORT-V6-1.md (in English).

All checks raise ValueError explicitly (never Python `assert`), so `python3 -O` enforces 100% of checks.
Authentic unfavorable performance results are accepted when consistently measured and proven; integrity checks
enforce reproducibility, exact budgets, zero hot-loop allocations, and exact aggregate consistency.
"""
from pathlib import Path
import argparse, hashlib, json, math, random, re, statistics

REPO = Path(__file__).resolve().parents[2]
HEX64_RE = re.compile(r'^[0-9a-f]{64}$')
HEX40_RE = re.compile(r'^[0-9a-f]{40}$')

V6_1_SCRIPTS = (
    'CMakeLists.txt',
    'benchmarks/v6_1/qual.cpp',
    'benchmarks/v6_1/eval.py',
    'benchmarks/v6_1/report.py',
)
V6_1_CORPORA = (
    'benchmarks/data/vrptw-solomon50.txt',
    'benchmarks/data/vrptw-solomon100.txt',
    'benchmarks/data/gcp-120-k10.col',
    'benchmarks/data/gcp-dsjc140-k18.col',
    'benchmarks/data/pfsp-50x10.txt',
    'benchmarks/data/pfsp-100x10.txt',
    'benchmarks/data/ranking-bm25f-50q.txt',
)
EXPECTED_BASE_BINS = ('vrptw', 'gcp', 'pfsp')
EXPECTED_OPT_BINS = ('vrptw', 'gcp', 'pfsp', 'qual')

V6_1_MANIFEST = {
    'vrptw_ab': [
        {'case': 'solomon50-full', 'corpus': 'benchmarks/data/vrptw-solomon50.txt', 'seconds': 0.30, 'seeds': [301, 302, 303, 304, 305], 'work': 500000},
        {'case': 'solomon100-full', 'corpus': 'benchmarks/data/vrptw-solomon100.txt', 'seconds': 0.60, 'seeds': [301, 302, 303, 304, 305], 'work': 500000},
        {'case': 'solomon100-no-ls', 'corpus': 'benchmarks/data/vrptw-solomon100.txt', 'seconds': 0.60, 'seeds': [301, 302, 303, 304, 305], 'work': 2000},
    ],
    'gcp_ab': [
        {'case': 'gcp-120-k10', 'seconds': 0.30, 'seeds': [401, 402, 403, 404, 405]},
        {'case': 'gcp-dsjc140-k18', 'seconds': 0.60, 'seeds': [401, 402, 403, 404, 405]},
        {'case': 'dsjc250-k28', 'seconds': 0.60, 'seeds': [401, 402, 403]},
        {'case': 'dsjc500-k48', 'seconds': 0.80, 'seeds': [401, 402, 403]},
        {'case': 'sparse1000-k10', 'seconds': 0.60, 'seeds': [401, 402, 403]},
    ],
    'gcp_micro_cases': [
        'V500-K48-conf50pct', 'V500-K48-conf10pct', 'V500-K48-conf2pct',
        'V1000-K10-conf10pct', 'V1000-K10-conf1pct',
    ],
    'pfsp_ab': [
        {'case': 'pfsp-50x10', 'seconds': 0.25, 'seeds': [201, 202, 203, 204, 205], 'work': 150000},
        {'case': 'pfsp-100x10', 'seconds': 0.40, 'seeds': [201, 202, 203, 204, 205], 'work': 150000},
        {'case': 'ta051-50x20', 'seconds': 0.50, 'seeds': [201, 202, 203, 204, 205], 'work': 150000},
        {'case': 'ta081-100x20', 'seconds': 0.80, 'seeds': [201, 202, 203, 204, 205], 'work': 150000},
    ],
    'pfsp_decomp': {'pfsp-100x10': (100, 10), 'ta081-100x20': (100, 20)},
    'surrogate_benchmarks': ('hartmann6', 'oscillator8', 'ackley10', 'rosenbrock10'),
    'surrogate_policies': [
        ('sa-lshade', 'K=1'), ('sa-lshade', 'K=2'), ('sa-lshade', 'K=2+imp'),
        ('sa-lshade', 'K=4'), ('sa-lshade', 'K=4+imp'), ('sa-lshade', 'K=8'),
        ('sa-lshade', 'K=8+imp'), ('sa-lshade', 'per-gen'), ('sa-lshade', 'per-gen+imp'),
        ('bo', 'K=1'), ('bo', 'K=4'), ('bo', 'K=4+imp'),
    ],
    'surrogate_trace_costs': [('10us', 1.5), ('100us', 15.0), ('1ms', 150.0), ('10ms', 1500.0), ('100ms', 15000.0)],
    'surrogate_direct_costs': {
        'hartmann6': [('10us', 1.5), ('100us', 15.0), ('1ms', 150.0), ('5ms', 750.0)],
        'oscillator8': [('100us', 15.0), ('1ms', 150.0), ('5ms', 750.0)],
        'ackley10': [('10us', 1.5), ('100us', 15.0), ('1ms', 150.0), ('5ms', 750.0)],
        'rosenbrock10': [('10us', 1.5), ('100us', 15.0), ('1ms', 150.0), ('5ms', 750.0)],
    },
    'surrogate_solvers': ('lshade', 'sepcma', 'bo', 'sa-lshade', 'sa-sepcma'),
    'tsp_rows': (
        [('uniform', n, 0.5, n > 2000) for n in (2000, 2001, 4000, 8000, 15000)]
        + [(d, n, 0.5, True) for n in (4000, 15000) for d in ('clustered', 'collinear', 'anisotropic', 'coincident', 'single_outlier')]
    ),
    'moead_rows': [
        (b, ev, 10) for b in ('ZDT1', 'ZDT2', 'ZDT3', 'DTLZ2') for ev in (2000, 6000)
    ],
    'map_elites_rows': [
        ('discrete-8x8', 500), ('discrete-8x8', 2000),
        ('planar-arm-6dof-20x20', 2000), ('planar-arm-6dof-20x20', 10000),
    ],
    'ranking_solvers': ['lshade', 'sepcma', 'brkga', 'bo', 'sa-lshade', 'sa-sepcma', 'coord-ascent-200', 'coord-ascent-full'],
    'ranking_blackbox_solvers': {'lshade', 'sepcma', 'brkga', 'bo', 'sa-lshade', 'sa-sepcma'},
}


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def check_finite(val, label: str) -> float:
    require(isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)),
            f'non-finite {label}: {val}')
    return float(val)


def require_close(a: float, b: float, label: str, tol: float = 1e-8) -> None:
    fa = check_finite(a, f'{label} (reported)')
    fb = check_finite(b, f'{label} (recomputed)')
    require(abs(fa - fb) <= tol * max(1.0, abs(fb)), f'{label} mismatch: reported {fa} != recomputed {fb}')


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    require(path.is_file(), f'missing required file: {path}')
    return sha256_bytes(path.read_bytes())


def _gen_taillard_bytes(n: int, m: int, seed: int) -> tuple[bytes, list[int]]:
    M, A, B, C = 2147483647, 16807, 127773, 2836
    def unif():
        nonlocal seed
        k = seed // B
        seed = A * (seed % B) - k * C
        if seed < 0:
            seed += M
        return 1 + int(99 * (seed / float(M)))
    mat = [[0] * m for _ in range(n)]
    for j in range(m):
        for i in range(n):
            mat[i][j] = unif()
    m0 = [mat[i][0] for i in range(min(10, n))]
    txt = f'{n} {m}\n' + '\n'.join(' '.join(str(x) for x in row) for row in mat) + '\n'
    return txt.encode(), m0


def _gen_random_dimacs_bytes(V: int, p: float, K: int, seed: int) -> bytes:
    rng = random.Random(seed)
    edges = [(u + 1, v + 1) for u in range(V) for v in range(u + 1, V) if rng.random() < p]
    return (f'p edge {V} {len(edges)} {K}\n' + '\n'.join(f'e {u} {v}' for u, v in edges) + '\n').encode()


def _zdt3_hv_discretized(M: int, ref0: float = 1.1, ref1: float = 1.1) -> float:
    pi = 3.14159265358979323846
    pts = []
    min_y = 1e9
    for i in range(M):
        t = float(i) / float(M - 1)
        y = 1.0 - math.sqrt(t) - t * math.sin(10.0 * pi * t)
        if y < min_y:
            pts.append((t, y))
            min_y = y
    hv = 0.0
    cur_y = ref1
    for px, py in pts:
        if px < ref0 and py < cur_y:
            hv += (ref0 - px) * (cur_y - py)
            cur_y = py
    return hv


def _splitmix64_bootstrap_ci(diffs: list[float], seed: int, resamples: int = 2000) -> tuple[float, float]:
    """Exact replica of ga::Random (SplitMix64 + Lemire 128-bit range reduction) for independent CI verification."""
    mask64 = (1 << 64) - 1
    state = seed & mask64
    q_cnt = len(diffs)
    thresh = ((-q_cnt) & mask64) % q_cnt

    def nxt() -> int:
        nonlocal state
        state = (state + 0x9e3779b97f4a7c15) & mask64
        z = state
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & mask64
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & mask64
        return (z ^ (z >> 31)) & mask64

    def idx() -> int:
        m = nxt() * q_cnt
        l = m & mask64
        if l < q_cnt:
            while l < thresh:
                m = nxt() * q_cnt
                l = m & mask64
        return m >> 64

    boot = []
    for _ in range(resamples):
        bs = 0.0
        for _ in range(q_cnt):
            bs += diffs[idx()]
        boot.append(bs / float(q_cnt))
    boot.sort()
    return boot[50], boot[1949]


def verify_provenance(repo: Path, prov: dict) -> None:
    require(isinstance(prov, dict), 'missing provenance object')
    require(isinstance(prov.get('baseline_git_sha'), str) and HEX40_RE.match(prov['baseline_git_sha']),
            f'invalid baseline_git_sha: {prov.get("baseline_git_sha")}')
    for k in ('platform', 'machine', 'compiler', 'compile_flags'):
        require(isinstance(prov.get(k), str) and bool(prov[k].strip()), f'missing provenance.{k}')

    # Live check of headers, apps, scripts, and sources_digest against working tree
    headers = sorted((repo / 'include').rglob('*.hpp'))
    headers_sha = {str(h.relative_to(repo)): sha256_file(h) for h in headers}
    headers_digest = sha256_bytes(json.dumps(headers_sha, sort_keys=True).encode())
    require(prov.get('headers_sha256') == headers_sha, 'provenance headers_sha256 stale vs repo include/')
    require(prov.get('headers_digest') == headers_digest, 'provenance headers_digest mismatch')

    apps = sorted((repo / 'apps').glob('*.cpp'))
    apps_sha = {str(a.relative_to(repo)): sha256_file(a) for a in apps}
    apps_digest = sha256_bytes(json.dumps(apps_sha, sort_keys=True).encode())
    require(prov.get('apps_sha256') == apps_sha, 'provenance apps_sha256 stale vs repo apps/')
    require(prov.get('apps_digest') == apps_digest, 'provenance apps_digest mismatch')

    scripts_sha = {rel: sha256_file(repo / rel) for rel in V6_1_SCRIPTS}
    scripts_digest = sha256_bytes(json.dumps(scripts_sha, sort_keys=True).encode())
    require(prov.get('v6_1_scripts_sha256') == scripts_sha, 'provenance v6_1_scripts_sha256 stale vs repo scripts')
    require(prov.get('v6_1_scripts_digest') == scripts_digest, 'provenance v6_1_scripts_digest mismatch')

    sources_payload = {
        'headers_sha256': headers_sha,
        'apps_sha256': apps_sha,
        'v6_1_scripts_sha256': scripts_sha,
    }
    sources_digest = sha256_bytes(json.dumps(sources_payload, sort_keys=True).encode())
    require(prov.get('sources_digest') == sources_digest, 'provenance sources_digest mismatch')

    # Binary SHA-256 verification (and strict separation of base vs opt binaries!)
    base_bins = prov.get('base_binaries_sha256')
    opt_bins = prov.get('opt_binaries_sha256')
    require(isinstance(base_bins, dict) and set(base_bins.keys()) == set(EXPECTED_BASE_BINS),
            f'base_binaries_sha256 keys mismatch: {base_bins}')
    require(isinstance(opt_bins, dict) and set(opt_bins.keys()) == set(EXPECTED_OPT_BINS),
            f'opt_binaries_sha256 keys mismatch: {opt_bins}')
    for name, digest in base_bins.items():
        require(isinstance(digest, str) and HEX64_RE.match(digest), f'invalid base binary sha256 for {name}')
    for name, digest in opt_bins.items():
        require(isinstance(digest, str) and HEX64_RE.match(digest), f'invalid opt binary sha256 for {name}')
    for name in EXPECTED_BASE_BINS:
        require(base_bins[name] != opt_bins[name],
                f'base and opt binary SHA-256 identical for {name}: baseline swap detected!')

    # Static corpora live check + regenerated canonical SHA-256 verification for generated corpora
    corpora_sha = {rel: sha256_file(repo / rel) for rel in V6_1_CORPORA}
    require(prov.get('corpora_sha256') == corpora_sha, 'provenance corpora_sha256 mismatch vs repo data')
    gen = prov.get('generated_corpora')
    ta051_b, ta051_m0 = _gen_taillard_bytes(50, 20, 1539989115)
    ta081_b, ta081_m0 = _gen_taillard_bytes(100, 20, 450926852)
    exp_gen_sha = {
        'dsjc250-k28': sha256_bytes(_gen_random_dimacs_bytes(250, 0.5, 28, 2505)),
        'dsjc500-k48': sha256_bytes(_gen_random_dimacs_bytes(500, 0.5, 48, 5005)),
        'sparse1000-k10': sha256_bytes(_gen_random_dimacs_bytes(1000, 0.03, 10, 10003)),
        'ta051-50x20': sha256_bytes(ta051_b),
        'ta081-100x20': sha256_bytes(ta081_b),
    }
    require(isinstance(gen, dict) and set(gen.keys()) == set(exp_gen_sha.keys()),
            'provenance generated_corpora keys mismatch')
    for gn, exp_sha in exp_gen_sha.items():
        gv = gen[gn]
        require(isinstance(gv, dict) and gv.get('sha256') == exp_sha,
                f'generated corpus sha256 mismatch for {gn}: {gv.get("sha256")} != {exp_sha}')
    require(gen['ta051-50x20'].get('m0_first10') == ta051_m0, 'ta051 Taillard machine-0 prefix mismatch')
    require(gen['ta081-100x20'].get('m0_first10') == ta081_m0, 'ta081 Taillard machine-0 prefix mismatch')


def verify_and_render(repo: Path, check_only: bool = False) -> dict:
    res_p = repo / 'benchmarks/v6_1/results.json'
    require(res_p.is_file(), f'missing {res_p}')
    res = json.loads(res_p.read_text())

    for key in ('provenance', 'vrptw_ab', 'gcp_ab', 'gcp_micro', 'pfsp_ab', 'pfsp_decomp',
                'surrogate_qual', 'tsp_scaling', 'moqd_qual', 'ranking_qual'):
        require(key in res and bool(res[key]), f'missing key: {key}')

    prov = res['provenance']
    verify_provenance(repo, prov)

    # 1. VRPTW A/B verification from raw runs + raw fixed_work_check
    require(len(res['vrptw_ab']) == len(V6_1_MANIFEST['vrptw_ab']), 'vrptw_ab row count mismatch')
    for row, exp in zip(res['vrptw_ab'], V6_1_MANIFEST['vrptw_ab']):
        require(row.get('case') == exp['case'], f'VRPTW case mismatch: {row.get("case")}')
        require(row.get('corpus') == exp['corpus'], f'VRPTW corpus mismatch: {row.get("corpus")}')
        require_close(row.get('seconds'), exp['seconds'], f'VRPTW {exp["case"]} seconds')
        require(row.get('seeds') == len(exp['seeds']), f'VRPTW {exp["case"]} seed count mismatch')
        runs = row.get('runs', [])
        require(isinstance(runs, list) and [r.get('seed') for r in runs] == exp['seeds'], f'VRPTW {exp["case"]} runs/seeds mismatch')
        for idx, r in enumerate(runs):
            require(r.get('order') == ('AB' if idx % 2 == 0 else 'BA'), f'VRPTW {exp["case"]} AB/BA order mismatch')
            require(r.get('opt_loop_allocations') == 0, f'VRPTW {exp["case"]} non-zero loop allocations')
            bcps = check_finite(r['base_children'], 'bc') / max(1e-9, check_finite(r['base_elapsed'], 'be'))
            ocps = check_finite(r['opt_children'], 'oc') / max(1e-9, check_finite(r['opt_elapsed'], 'oe'))
            require_close(r['base_children_per_sec'], bcps, f'VRPTW {exp["case"]} bcps')
            require_close(r['opt_children_per_sec'], ocps, f'VRPTW {exp["case"]} ocps')
            require_close(r['paired_throughput_ratio'], ocps / max(1e-9, bcps), f'VRPTW {exp["case"]} paired ratio')
        require(row.get('zero_hot_allocations') is True, f'VRPTW alloc flag false: {exp["case"]}')
        require_close(row['base_mean_dist'], statistics.mean(r['base_dist'] for r in runs), f'VRPTW {exp["case"]} base_mean_dist')
        require_close(row['opt_mean_dist'], statistics.mean(r['opt_dist'] for r in runs), f'VRPTW {exp["case"]} opt_mean_dist')
        require(row['base_feasible'] == sum(1 for r in runs if r['base_feasible']), f'VRPTW {exp["case"]} base_feasible')
        require(row['opt_feasible'] == sum(1 for r in runs if r['opt_feasible']), f'VRPTW {exp["case"]} opt_feasible')
        require_close(row['paired_ratio_mean'], statistics.mean(r['paired_throughput_ratio'] for r in runs), f'VRPTW {exp["case"]} ratio mean')
        require_close(row['paired_ratio_median'], statistics.median(r['paired_throughput_ratio'] for r in runs), f'VRPTW {exp["case"]} ratio median')
        recomp_hit = 100.0 * sum(r['opt_split_cache_hits'] for r in runs) / max(1, sum(r['opt_split_calls'] + r['opt_split_cache_hits'] for r in runs))
        require_close(row['cache_hit_rate_pct'], recomp_hit, f'VRPTW {exp["case"]} cache_hit_rate_pct')
        fw = row.get('fixed_work_check', {})
        require(fw.get('work') == exp['work'] and fw.get('seed') == 301, f'VRPTW {exp["case"]} fixed_work metadata mismatch')
        require(fw.get('stdout_identical') is True, f'VRPTW {exp["case"]} stdout not identical')
        require(fw.get('base_children') == fw.get('opt_children') and fw.get('base_local_moves') == fw.get('opt_local_moves'),
                f'VRPTW {exp["case"]} fixed_work counters mismatch')
        recomp_exact = (
            fw['base_cost'] == fw['opt_cost']
            and fw['base_verified_cost'] == fw['opt_verified_cost']
            and fw['base_distance'] == fw['opt_distance']
            and fw['base_time_warp'] == fw['opt_time_warp']
            and fw['opt_engine_cost'] == fw['opt_cost']
        )
        recomp_num_equiv = (
            fw.get('stdout_identical') is True
            and fw.get('base_children') == fw.get('opt_children')
            and fw.get('base_local_moves') == fw.get('opt_local_moves')
            and abs(check_finite(fw['base_cost'], 'fw_bc') - check_finite(fw['opt_cost'], 'fw_oc')) <= 1e-12 * max(1.0, abs(fw['base_cost']))
            and abs(check_finite(fw['base_verified_cost'], 'fw_bvc') - check_finite(fw['opt_verified_cost'], 'fw_ovc')) <= 1e-12 * max(1.0, abs(fw['base_verified_cost']))
            and abs(check_finite(fw['base_distance'], 'fw_bd') - check_finite(fw['opt_distance'], 'fw_od')) <= 1e-12 * max(1.0, abs(fw['base_distance']))
            and abs(check_finite(fw['base_time_warp'], 'fw_btw') - check_finite(fw['opt_time_warp'], 'fw_otw')) <= 1e-12
            and abs(check_finite(fw['opt_engine_cost'], 'fw_oec') - fw['opt_cost']) <= 1e-12 * max(1.0, abs(fw['opt_cost']))
        )
        require(fw.get('exact_float_match') is recomp_exact, f'VRPTW {exp["case"]} exact_float_match dishonest')
        require(recomp_num_equiv and fw.get('numerically_equivalent_1e12') is True,
                f'VRPTW {exp["case"]} full numerical equivalence check failed')
        exp_cat = 'trajectory_identical' if recomp_exact else 'numerically_equivalent'
        require(row.get('category') == exp_cat, f'VRPTW {exp["case"]} category mismatch: {row.get("category")} != {exp_cat}')

    # 2. GCP A/B + fixed-state microbenchmark
    require(len(res['gcp_ab']) == len(V6_1_MANIFEST['gcp_ab']), 'gcp_ab row count mismatch')
    for row, exp in zip(res['gcp_ab'], V6_1_MANIFEST['gcp_ab']):
        require(row.get('case') == exp['case'], f'GCP case mismatch: {row.get("case")}')
        require_close(row.get('seconds'), exp['seconds'], f'GCP {exp["case"]} seconds')
        require(row.get('seeds') == len(exp['seeds']), f'GCP {exp["case"]} seed count mismatch')
        runs = row.get('runs', [])
        require(isinstance(runs, list) and [r.get('seed') for r in runs] == exp['seeds'], f'GCP {exp["case"]} runs/seeds mismatch')
        for idx, r in enumerate(runs):
            require(r.get('order') == ('AB' if idx % 2 == 0 else 'BA'), f'GCP {exp["case"]} AB/BA order mismatch')
            require(r.get('opt_loop_allocations') == 0, f'GCP {exp["case"]} non-zero allocs')
            bmps = check_finite(r['base_moves'], 'bm') / max(1e-9, check_finite(r['base_elapsed'], 'be'))
            omps = check_finite(r['opt_moves'], 'om') / max(1e-9, check_finite(r['opt_elapsed'], 'oe'))
            require_close(r['paired_speedup'], omps / max(1e-9, bmps), f'GCP {exp["case"]} paired_speedup')
        require(row.get('zero_hot_allocations') is True, f'GCP alloc flag false: {exp["case"]}')
        require_close(row['base_mean_conflicts'], statistics.mean(r['base_conflicts'] for r in runs), f'GCP {exp["case"]} base_conflicts')
        require_close(row['opt_mean_conflicts'], statistics.mean(r['opt_conflicts'] for r in runs), f'GCP {exp["case"]} opt_conflicts')
        require_close(row['paired_speedup_mean'], statistics.mean(r['paired_speedup'] for r in runs), f'GCP {exp["case"]} speedup_mean')
        require_close(row['paired_speedup_median'], statistics.median(r['paired_speedup'] for r in runs), f'GCP {exp["case"]} speedup_median')

    require([r.get('case') for r in res['gcp_micro']] == V6_1_MANIFEST['gcp_micro_cases'], 'gcp_micro cases mismatch')
    for r in res['gcp_micro']:
        bns = check_finite(r['base_scan_ns'], 'base_scan_ns')
        ons = check_finite(r['opt_scan_ns'], 'opt_scan_ns')
        require(bns > 0.0 and ons > 0.0, f'gcp_micro non-positive scan time: {r}')
        require_close(r['kernel_speedup'], bns / ons, f'gcp_micro {r["case"]} kernel_speedup', tol=1e-6)

    # 3. PFSP A/B + probe decomposition
    require(len(res['pfsp_ab']) == len(V6_1_MANIFEST['pfsp_ab']), 'pfsp_ab row count mismatch')
    for row, exp in zip(res['pfsp_ab'], V6_1_MANIFEST['pfsp_ab']):
        require(row.get('case') == exp['case'], f'PFSP case mismatch: {row.get("case")}')
        require_close(row.get('seconds'), exp['seconds'], f'PFSP {exp["case"]} seconds')
        require(row.get('seeds') == len(exp['seeds']), f'PFSP {exp["case"]} seed count mismatch')
        runs = row.get('runs', [])
        require(isinstance(runs, list) and [r.get('seed') for r in runs] == exp['seeds'], f'PFSP {exp["case"]} runs/seeds mismatch')
        for idx, r in enumerate(runs):
            require(r.get('order') == ('AB' if idx % 2 == 0 else 'BA'), f'PFSP {exp["case"]} AB/BA order mismatch')
            require(r.get('opt_loop_allocations') == 0, f'PFSP {exp["case"]} non-zero allocs')
            require(check_finite(r.get('base_elapsed'), 'pfsp be') > 0.0 and check_finite(r.get('opt_elapsed'), 'pfsp oe') > 0.0,
                    f'PFSP {exp["case"]} non-positive elapsed')
            bd_cps = check_finite(r.get('base_default_children_per_sec'), 'pfsp bd_cps')
            bn_cps = check_finite(r.get('base_noswap_children_per_sec'), 'pfsp bn_cps')
            of_cps = check_finite(r.get('opt_full_children_per_sec'), 'pfsp of_cps')
            require(bd_cps > 0.0 and bn_cps > 0.0 and of_cps > 0.0, f'PFSP {exp["case"]} non-positive throughput')
            require_close(r['paired_ratio_vs_default'], of_cps / bd_cps, f'PFSP {exp["case"]} paired_ratio_vs_default')
            require_close(r['paired_ratio_vs_noswap'], of_cps / bn_cps, f'PFSP {exp["case"]} paired_ratio_vs_noswap')
        require(row.get('zero_hot_allocations') is True, f'PFSP alloc flag false: {exp["case"]}')
        require_close(row['base_default_mean'], statistics.mean(r['base_default_makespan'] for r in runs), f'PFSP {exp["case"]} base_default_mean')
        require_close(row['base_noswap_mean'], statistics.mean(r['base_noswap_makespan'] for r in runs), f'PFSP {exp["case"]} base_noswap_mean')
        require_close(row['no_ls_mean'], statistics.mean(r['no_ls_makespan'] for r in runs), f'PFSP {exp["case"]} no_ls_mean')
        require_close(row['opt_full_mean'], statistics.mean(r['opt_full_makespan'] for r in runs), f'PFSP {exp["case"]} opt_full_mean')
        require_close(row['opt_cap1_mean'], statistics.mean(r['opt_cap1_makespan'] for r in runs), f'PFSP {exp["case"]} opt_cap1_mean')
        require_close(row['opt_cap2_mean'], statistics.mean(r['opt_cap2_makespan'] for r in runs), f'PFSP {exp["case"]} opt_cap2_mean')
        require_close(row['paired_ratio_vs_default_mean'], statistics.mean(r['paired_ratio_vs_default'] for r in runs), f'PFSP {exp["case"]} ratio_def')
        require_close(row['paired_ratio_vs_noswap_mean'], statistics.mean(r['paired_ratio_vs_noswap'] for r in runs), f'PFSP {exp["case"]} ratio_noswap')
        fw = row.get('fixed_work_check', {})
        require(fw.get('work') == exp['work'] and fw.get('seed') == 201, f'PFSP {exp["case"]} fixed_work metadata mismatch')
        fw_be = check_finite(fw.get('base_elapsed'), 'pfsp fw be')
        fw_oe = check_finite(fw.get('opt_elapsed'), 'pfsp fw oe')
        require(fw_be > 0.0 and fw_oe > 0.0, f'PFSP {exp["case"]} fixed_work elapsed <= 0')
        require_close(fw.get('kernel_fixed_work_speedup'), fw_be / fw_oe, f'PFSP {exp["case"]} kernel_fixed_work_speedup', tol=1e-6)
        recomp_be = (
            fw.get('stdout_identical') is True
            and fw.get('base_makespan') == fw.get('opt_makespan')
            and fw.get('base_children') == fw.get('opt_children')
            and fw.get('base_local_moves') == fw.get('opt_local_moves')
            and fw.get('base_insert_evals') == fw.get('opt_insert_evals')
        )
        require(recomp_be and fw.get('bit_exact') is True, f'PFSP {exp["case"]} kernel bit_exact check failed')

    require(set(res['pfsp_decomp'].keys()) == set(V6_1_MANIFEST['pfsp_decomp'].keys()), 'pfsp_decomp keys mismatch')
    for pk, (en, em) in V6_1_MANIFEST['pfsp_decomp'].items():
        pd = res['pfsp_decomp'][pk]
        require(pd.get('n') == en and pd.get('m') == em and pd.get('probes', 0) > 0, f'pfsp_decomp {pk} dimensions invalid')
        require_close(pd['early_prune_pct'], 100.0 * pd['positions_early_pruned'] / pd['positions_examined'], f'pfsp_decomp {pk} prune_pct', tol=1e-6)
        require_close(pd['dp_rows_saved_pct'], 100.0 * (1.0 - pd['dp_rows_opt'] / pd['dp_rows_naive']), f'pfsp_decomp {pk} dp_saved_pct', tol=1e-6)

    # 4. Surrogate refit ablation, trace-estimated & direct wall-clock rentability
    sq = res['surrogate_qual']
    require(isinstance(sq, dict) and set(sq.keys()) == set(V6_1_MANIFEST['surrogate_benchmarks']),
            f'surrogate_qual benchmarks mismatch: {set(sq.keys())}')
    sal_speedups = []
    for bn in V6_1_MANIFEST['surrogate_benchmarks']:
        bdata = sq[bn]
        check_finite(bdata.get('native_eval_us'), f'surrogate {bn} native_eval_us')
        ab = bdata.get('refit_ablation', [])
        got_pols = [(x.get('engine'), x.get('policy')) for x in ab]
        require(got_pols == V6_1_MANIFEST['surrogate_policies'], f'surrogate {bn} policies mismatch (or duplicate)')
        k1_ovh, k4_ovh = None, None
        for row in ab:
            runs = row.get('runs', [])
            require(isinstance(runs, list) and [r.get('seed') for r in runs] == [601, 602, 603, 604, 605],
                    f'surrogate {bn}/{row["policy"]} runs mismatch')
            require(all(r.get('loop_allocations') == 0 for r in runs) and row.get('loop_allocations') == 0,
                    f'surrogate {bn}/{row["policy"]} non-zero allocs')
            require_close(row['mean_score'], statistics.mean(r['score'] for r in runs), f'surrogate {bn}/{row["policy"]} mean_score')
            require_close(row['mean_overhead_ms'], statistics.mean(r['overhead_ms'] for r in runs), f'surrogate {bn}/{row["policy"]} mean_ovh')
            require_close(row['mean_gp_fits'], statistics.mean(r['gp_fits'] for r in runs), f'surrogate {bn}/{row["policy"]} mean_gp_fits')
            require_close(row['mean_gp_fit_attempts'], statistics.mean(r['gp_fit_attempts'] for r in runs), f'surrogate {bn}/{row["policy"]} attempts')
            require_close(row['mean_gp_fit_failures'], statistics.mean(r['gp_fit_failures'] for r in runs), f'surrogate {bn}/{row["policy"]} failures')
            if row['engine'] == 'sa-lshade' and row['policy'] == 'K=1':
                k1_ovh = row['mean_overhead_ms']
            elif row['engine'] == 'sa-lshade' and row['policy'] == 'K=4+imp':
                k4_ovh = row['mean_overhead_ms']
        require(k1_ovh is not None and k4_ovh is not None and k4_ovh > 0.0, f'missing K=1/K=4+imp for {bn}')
        sal_speedups.append(k1_ovh / k4_ovh)

        # Trace-estimated rentability
        rt = bdata.get('rentability_trace_estimated', [])
        require([(x.get('eval_cost'), x.get('budget_ms')) for x in rt] == V6_1_MANIFEST['surrogate_trace_costs'],
                f'surrogate {bn} trace rentability manifest mismatch')
        for row in rt:
            scs = row.get('scores', {})
            ssc = row.get('seed_scores', {})
            no_inc = row.get('no_incumbent_seeds', {})
            require(set(scs.keys()) == set(V6_1_MANIFEST['surrogate_solvers']), f'trace {bn} solvers mismatch')
            valid_scs = {}
            for s in V6_1_MANIFEST['surrogate_solvers']:
                slist = ssc.get(s, [])
                require(isinstance(slist, list) and len(slist) == 5, f'trace {bn}/{s} seed_scores len != 5')
                n_none = sum(1 for v in slist if v is None)
                require(no_inc.get(s) == n_none, f'trace {bn}/{s} no_incumbent_seeds mismatch')
                if n_none > 0:
                    require(scs[s] is None, f'trace {bn}/{s} should be null when no_incumbent_seeds > 0')
                else:
                    require_close(scs[s], statistics.mean(slist), f'trace {bn}/{row["eval_cost"]}/{s} score')
                    valid_scs[s] = scs[s]
            exp_win = min(valid_scs, key=lambda k: valid_scs[k]) if valid_scs else 'none'
            require(row.get('winner') == exp_win, f'trace {bn}/{row["eval_cost"]} winner mismatch: {row.get("winner")} != {exp_win}')

        # Direct wall-clock timed rentability
        rd = bdata.get('rentability_direct_timed', [])
        require([(x.get('eval_cost'), x.get('budget_ms')) for x in rd] == V6_1_MANIFEST['surrogate_direct_costs'][bn],
                f'surrogate {bn} direct timed rentability manifest mismatch')
        for row in rd:
            druns = row.get('runs', [])
            require(isinstance(druns, list) and len(druns) == 15, f'direct {bn}/{row["eval_cost"]} expected 15 runs (5 solvers x 3 seeds)')
            require(all(r.get('loop_allocations') == 0 for r in druns), f'direct {bn}/{row["eval_cost"]} non-zero allocs')
            scs = row.get('scores', {})
            valid_scs = {}
            for s in V6_1_MANIFEST['surrogate_solvers']:
                sruns = [r for r in druns if r.get('solver') == s]
                require([r.get('seed') for r in sruns] == [601, 602, 603], f'direct {bn}/{row["eval_cost"]}/{s} seeds mismatch')
                for r in sruns:
                    wms = check_finite(r.get('wall_ms'), 'direct wall_ms')
                    oms = check_finite(r.get('obj_ms'), 'direct obj_ms')
                    ovh = check_finite(r.get('overhead_ms'), 'direct overhead_ms')
                    ovsh = check_finite(r.get('overshoot_ms'), 'direct overshoot_ms')
                    require(wms > 0.0 and oms >= 0.0 and ovh >= 0.0 and ovsh >= 0.0, f'direct {bn}/{s} invalid timings')
                    require(isinstance(r.get('evals_before_deadline'), int) and isinstance(r.get('evals_total'), int)
                            and 0 <= r['evals_before_deadline'] <= r['evals_total'],
                            f'direct {bn}/{s} invalid evals bounds')
                    require_close(ovsh, max(0.0, wms - row['budget_ms']), f'direct {bn}/{s} overshoot_ms', tol=1e-6)
                    require_close(ovh, max(0.0, wms - oms), f'direct {bn}/{s} overhead_ms', tol=1e-6)
                if all(r.get('has_incumbent') for r in sruns):
                    require_close(scs[s], statistics.mean(r['score'] for r in sruns), f'direct {bn}/{row["eval_cost"]}/{s} score')
                    valid_scs[s] = scs[s]
                else:
                    require(scs[s] is None, f'direct {bn}/{row["eval_cost"]}/{s} should be null when missing incumbent')
                require_close(row['evals_before_deadline'][s], statistics.mean(r['evals_before_deadline'] for r in sruns),
                              f'direct {bn}/{row["eval_cost"]}/{s} evals')
                require_close(row['mean_overshoot_ms'][s], statistics.mean(r['overshoot_ms'] for r in sruns),
                              f'direct {bn}/{row["eval_cost"]}/{s} mean_overshoot_ms', tol=1e-6)
                require_close(row['mean_obj_ms'][s], statistics.mean(r['obj_ms'] for r in sruns),
                              f'direct {bn}/{row["eval_cost"]}/{s} mean_obj_ms', tol=1e-6)
                require_close(row['mean_overhead_ms'][s], statistics.mean(r['overhead_ms'] for r in sruns),
                              f'direct {bn}/{row["eval_cost"]}/{s} mean_overhead_ms', tol=1e-6)
            exp_win = min(valid_scs, key=lambda k: valid_scs[k]) if valid_scs else 'none'
            require(row.get('winner') == exp_win, f'direct {bn}/{row["eval_cost"]} winner mismatch: {row.get("winner")} != {exp_win}')

    # 5. TSP scaling (all 15 canonical rows, MiB units, end-to-end breakdown)
    tsp = res['tsp_scaling']
    got_tsp = [(r.get('distribution'), r.get('n'), r.get('seconds'), r.get('sparse')) for r in tsp]
    require(got_tsp == V6_1_MANIFEST['tsp_rows'], f'tsp_scaling rows mismatch vs manifest')
    for r in tsp:
        require(r.get('loop_allocations') == 0, f'TSP non-zero allocs: {r["distribution"]}/{r["n"]}')
        bms = check_finite(r.get('build_ms'), 'build_ms')
        ims = check_finite(r.get('engine_init_ms'), 'engine_init_ms')
        sms = check_finite(r.get('search_ms'), 'search_ms')
        require_close(r.get('total_e2e_ms'), bms + ims + sms, f'TSP {r["distribution"]}/{r["n"]} total_e2e_ms', tol=1e-6)
        require(check_finite(r.get('rss_mib'), 'rss_mib') > 0.0, 'TSP rss_mib <= 0')

    # 6. MOEA/D & MAP-Elites (NO outcome bias check like moead_hv > rand_hv; strict aggregate & archive verification!)
    mq = res['moqd_qual']
    require(mq.get('moead_dim') == 10, 'MOEA/D dim != 10')
    mo_rows = mq.get('moead', [])
    require([(r.get('benchmark'), r.get('evals'), r.get('dim')) for r in mo_rows] == V6_1_MANIFEST['moead_rows'],
            'MOEA/D rows mismatch vs manifest')
    exact_hv_ref = {
        'ZDT1': 1.21 - 1.0 / 3.0,
        'ZDT2': 1.21 - 2.0 / 3.0,
        'DTLZ2': 1.21 - math.pi / 4.0,
    }
    for r in mo_rows:
        runs = r.get('runs', [])
        require(isinstance(runs, list) and [x.get('seed') for x in runs] == [101, 102, 103, 104, 105], f'MOEA/D {r["benchmark"]} runs mismatch')
        require(all(x.get('actual_evals') == r['evals'] and x.get('loop_allocations') == 0 for x in runs) and r.get('loop_allocations') == 0,
                f'MOEA/D {r["benchmark"]} evals/allocs mismatch')
        require_close(r['moead_hv'], statistics.mean(x['moead_hv'] for x in runs), f'MOEA/D {r["benchmark"]} moead_hv')
        require_close(r['rand_hv'], statistics.mean(x['rand_hv'] for x in runs), f'MOEA/D {r["benchmark"]} rand_hv')
        require_close(r['moead_igd_plus'], statistics.mean(x['moead_igd_plus'] for x in runs), f'MOEA/D {r["benchmark"]} igd+')
        if r['benchmark'] in exact_hv_ref:
            require(r.get('true_hv_kind') == 'analytical', f'MOEA/D {r["benchmark"]} expected analytical HV')
            require_close(r['true_hv'], exact_hv_ref[r['benchmark']], f'MOEA/D {r["benchmark"]} analytical true_hv')
        else:
            require(r.get('true_hv_kind') == 'discretized_40000', 'ZDT3 expected discretized_40000 HV')
            zdt3_40k = _zdt3_hv_discretized(40000)
            zdt3_4k = _zdt3_hv_discretized(4000)
            require_close(r.get('true_hv'), zdt3_40k, 'ZDT3 true_hv (40k recomputed)', tol=1e-7)
            require_close(r.get('true_hv_disc_err'), abs(zdt3_40k - zdt3_4k), 'ZDT3 true_hv_disc_err', tol=1e-5)
            require(r['true_hv'] > 0.0 and r['true_hv_disc_err'] < 3e-4, 'ZDT3 true_hv/disc_err out of bounds')

    me_rows = mq.get('map_elites', [])
    require([(r.get('benchmark'), r.get('evals')) for r in me_rows] == V6_1_MANIFEST['map_elites_rows'],
            'MAP-Elites rows mismatch vs manifest')
    for r in me_rows:
        runs = r.get('runs', [])
        require(isinstance(runs, list) and [x.get('seed') for x in runs] == [201, 202, 203, 204, 205], f'MAP-Elites {r["benchmark"]} runs mismatch')
        require(r.get('archive_independently_verified') is True, f'MAP-Elites {r["benchmark"]} archive not verified')
        require(all(x.get('actual_evals') == r['evals'] and x.get('loop_allocations') == 0 for x in runs) and r.get('loop_allocations') == 0,
                f'MAP-Elites {r["benchmark"]} evals/allocs mismatch')
        require_close(r['me_coverage_pct'], statistics.mean(x['me_coverage_pct'] for x in runs), f'MAP-Elites {r["benchmark"]} cov')
        require_close(r['me_qd_score'], statistics.mean(x['me_qd_score'] for x in runs), f'MAP-Elites {r["benchmark"]} qd')
        require_close(r['rand_qd_score'], statistics.mean(x['rand_qd_score'] for x in runs), f'MAP-Elites {r["benchmark"]} rand_qd')
        if r['benchmark'] == 'discrete-8x8':
            require_close(r.get('opt_qd'), 64.0, 'discrete-8x8 opt_qd')
            require(r.get('opt_filled_enumerated') == 64, 'discrete-8x8 opt_filled_enumerated != 64')

    # 7. Ranking 5-fold CV & exact real_evals == 200 verification (G01, G02, G03)
    rq = res['ranking_qual']
    require(rq.get('num_queries') == 50 and rq.get('num_features') == 12 and rq.get('top_k') == 10, 'ranking corpus dimensions mismatch')
    unif = check_finite(rq.get('uniform_ndcg'), 'ranking uniform_ndcg')
    require(0.0 <= unif <= 1.0, f'ranking uniform_ndcg out of [0,1]: {unif}')
    full_50 = rq.get('full_50q', [])
    cv_5 = rq.get('cv_5fold', [])
    require([x.get('solver') for x in full_50] == V6_1_MANIFEST['ranking_solvers'], 'ranking full_50q solvers mismatch')
    require([x.get('solver') for x in cv_5] == V6_1_MANIFEST['ranking_solvers'], 'ranking cv_5fold solvers mismatch')
    for row in full_50:
        s = row['solver']
        runs = row.get('runs', [])
        require(isinstance(runs, list) and [r.get('seed') for r in runs] == [501, 502, 503, 504, 505], f'ranking full {s} runs mismatch')
        for r in runs:
            v = check_finite(r.get('ndcg'), f'ranking full {s} run ndcg')
            require(0.0 <= v <= 1.0, f'ranking full {s} run ndcg out of [0,1]: {v}')
            require(check_finite(r.get('ms'), f'ranking full {s} run ms') > 0.0, f'ranking full {s} run ms <= 0')
            require(isinstance(r.get('real_evals'), int) and r['real_evals'] >= 1, f'ranking full {s} real_evals invalid')
            require(isinstance(r.get('loop_allocations'), int) and r['loop_allocations'] >= 0, f'ranking full {s} allocs invalid')
        if s in V6_1_MANIFEST['ranking_blackbox_solvers']:
            require(all(r.get('real_evals') == 200 for r in runs), f'ranking full {s} real_evals != 200')
            require(row.get('loop_allocations') == 0 and all(r.get('loop_allocations') == 0 for r in runs), f'ranking full {s} non-zero allocs')
        else:
            require(row.get('loop_allocations') == sum(r['loop_allocations'] for r in runs), f'ranking full {s} alloc sum mismatch')
        require_close(row['mean_ndcg'], statistics.mean(r['ndcg'] for r in runs), f'ranking full {s} mean_ndcg')
        require_close(row['mean_evals'], statistics.mean(r['real_evals'] for r in runs), f'ranking full {s} mean_evals')
        require_close(row['mean_ms'], statistics.mean(r['ms'] for r in runs), f'ranking full {s} mean_ms')
    exp_cv_pairs = [(f, sd) for f in range(5) for sd in (501, 502, 503)]
    cv_by_solver = {row['solver']: row for row in cv_5}
    ref_coord_q = cv_by_solver['coord-ascent-200'].get('per_query_test_ndcg')
    require(isinstance(ref_coord_q, list) and len(ref_coord_q) == 50, 'ranking cv coord-ascent-200 missing per_query_test_ndcg')
    for si, row in enumerate(cv_5):
        s = row['solver']
        runs = row.get('runs', [])
        require(isinstance(runs, list) and [(r.get('fold'), r.get('seed')) for r in runs] == exp_cv_pairs,
                f'ranking cv {s} fold/seed coverage mismatch')
        for r in runs:
            trv = check_finite(r.get('train_ndcg'), f'ranking cv {s} train_ndcg')
            tev = check_finite(r.get('test_ndcg'), f'ranking cv {s} test_ndcg')
            require(0.0 <= trv <= 1.0 and 0.0 <= tev <= 1.0, f'ranking cv {s} ndcg out of [0,1]')
            require(isinstance(r.get('real_evals'), int) and r['real_evals'] >= 1, f'ranking cv {s} real_evals invalid')
            require(isinstance(r.get('loop_allocations'), int) and r['loop_allocations'] >= 0, f'ranking cv {s} allocs invalid')
        if s in V6_1_MANIFEST['ranking_blackbox_solvers']:
            require(all(r.get('real_evals') == 200 for r in runs), f'ranking cv {s} real_evals != 200')
            require(row.get('min_real_evals') == 200 and row.get('max_real_evals') == 200, f'ranking cv {s} min/max real_evals != 200')
            require(row.get('loop_allocations') == 0 and all(r.get('loop_allocations') == 0 for r in runs), f'ranking cv {s} non-zero allocs')
        else:
            require(row.get('loop_allocations') == sum(r['loop_allocations'] for r in runs), f'ranking cv {s} alloc sum mismatch')
        require_close(row['train_ndcg'], statistics.mean(r['train_ndcg'] for r in runs), f'ranking cv {s} train_ndcg')
        require_close(row['test_ndcg'], statistics.mean(r['test_ndcg'] for r in runs), f'ranking cv {s} test_ndcg')
        require_close(row['mean_real_evals'], statistics.mean(r['real_evals'] for r in runs), f'ranking cv {s} mean_real_evals')
        fold_means = [statistics.mean(r['test_ndcg'] for r in runs if r['fold'] == f) for f in range(5)]
        for f in range(5):
            require_close(row['fold_test_ndcg'][f], fold_means[f], f'ranking cv {s} fold {f}')
        recomp_std = math.sqrt(sum((v - row['test_ndcg']) ** 2 for v in fold_means) / 5.0)
        require_close(row['test_fold_std'], recomp_std, f'ranking cv {s} test_fold_std')
        pq = row.get('per_query_test_ndcg')
        require(isinstance(pq, list) and len(pq) == 50, f'ranking cv {s} per_query_test_ndcg len != 50')
        for qv in pq:
            vf = check_finite(qv, f'ranking cv {s} per_query')
            require(0.0 <= vf <= 1.0, f'ranking cv {s} per_query out of [0,1]')
        require_close(statistics.mean(pq), row['test_ndcg'], f'ranking cv {s} per_query mean vs test_ndcg')
        diffs = [a - b for a, b in zip(pq, ref_coord_q)]
        wc = sum(1 for d in diffs if d > 1e-9)
        lc = sum(1 for d in diffs if d < -1e-9)
        tc = 50 - wc - lc
        require((row.get('wins_vs_coord200'), row.get('ties_vs_coord200'), row.get('losses_vs_coord200')) == (wc, tc, lc),
                f'ranking cv {s} W/T/L vs coord200 mismatch')
        d_mean = statistics.mean(diffs)
        require_close(row.get('mean_diff_vs_coord200'), d_mean, f'ranking cv {s} mean_diff_vs_coord200')
        d_se = math.sqrt((sum((d - d_mean) ** 2 for d in diffs) / 49.0) / 50.0)
        require_close(row.get('paired_se_vs_coord200'), d_se, f'ranking cv {s} paired_se_vs_coord200')
        ci_lo, ci_hi = _splitmix64_bootstrap_ci(diffs, 20260601 + si)
        require_close(row.get('boot_ci95_low_vs_coord200'), ci_lo, f'ranking cv {s} boot_ci95_low')
        require_close(row.get('boot_ci95_high_vs_coord200'), ci_hi, f'ranking cv {s} boot_ci95_high')
        w, t, l = row.get('wins_vs_uniform'), row.get('ties_vs_uniform'), row.get('losses_vs_uniform')
        require(all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in (w, t, l)) and w + t + l == 50,
                f'ranking cv {s} W/T/L vs uniform invalid: {w}/{t}/{l}')

    if check_only:
        return {'status': 'ok', 'sections': 9, 'sources_digest': prov['sources_digest']}

    # Render docs/REPORT-V6-1.md (strictly English, accurate complexity & caveats)
    lines = [
        '# libga V6.1: Targeted Performance Optimizations & Extended Scientific Qualification', '',
        f'Measured on `{prov["platform"]}` (`{prov["compiler"]}`, `{prov["compile_flags"]}`).',
        f'Baseline snapshot: `{prov["baseline_git_sha"][:12]}` · Optimized sources digest: `{prov["sources_digest"][:12]}`.',
        'All A/B combinatorial experiments run in **alternating AB/BA paired order**, record per-seed raw observations, and verify **zero heap allocations inside the hot loop**.', '',
        '### Equivalence & Compatibility Taxonomy', '',
        '| Component | Classification | Contract Note |',
        '|---|---|---|',
        '| VRPTW Split Cache & Selective Pair Monoid Rebuild | **Trajectory-identical (exact)** | Bound deterministically via unique monotonic `instance_id_` and exact full giant-tour equality; verified identical stdout, counters, and costs on fixed work |',
        '| PFSP Cached-Prefix/Suffix DP & Early Abort | **Kernel bit-exact · Default changed** | Bit-identical to baseline `--no-swap` on fixed work; default `swap_polish` changed from `true` to `false` (end-to-end default trajectory differs because redundant swap probes are skipped) |',
        '| GCP Incremental Conflict List & Lazy Tabu Read | **Stochastic order changed** | Swap-with-last removal changes vertex scan order and reservoir tie-breaking vs full scan; pure kernel speedup isolated separately via fixed-state microbenchmark |',
        '| Rank-GP Pre-Scaled Immutable Snapshot & Amortized Refit | **Numerically equivalent · `ready()` semantics refined** | Pre-scaled `u * inv_ell` and `inv_L_diag` match unscaled division oracle tightly (not globally bit-identical); `ready()` now reports a valid (possibly stale) snapshot while `fresh()` checks zero pending samples since `fit()` |', '',
        '## 1. VRPTW: Deterministic Content-Verified 4-Way Split Cache & Selective Pair Monoid Rebuild', '',
        'A 4-way set-associative Split cache inside `Vrptw::Workspace` — bound deterministically via a unique monotonic `instance_id_` (never a probabilistic hash, safe across destruction/reconstruction at recycled memory addresses) and keyed by exact full giant-tour equality with a dedicated `split_chain` buffer (immune to `ws.temp`/`ws.order` aliasing) — eliminates redundant $O(n^2)$ Split DP runs across `evaluate()`, `hash()`, `distance()`, `recombine()`, and `improve()`. Inter-route `Relocate` and `2-opt*` selectively copy unchanged routes’ precomputed prefix/suffix monoid slices.', '',
        '| Case | Budget (AB/BA) | Fixed-Work Match | Splits/Child (Base → Opt) | Cache Hit Rate | Paired Throughput Ratio (Mean / Median) | Mean Dist (Base → Opt) | Feasible |',
        '|---|---:|:---:|---:|---:|---:|---:|---:|',
    ]
    for r in res['vrptw_ab']:
        fw = r['fixed_work_check']
        match_lbl = 'Exact floats + stdout' if fw['exact_float_match'] else 'Equiv (1e-12) + stdout'
        lines.append(
            f'| `{r["case"]}` | {r["seconds"]:.2f} s × {r["seeds"]} | {match_lbl} | '
            f'{r["base_splits_per_child"]:.1f} → **{r["opt_splits_per_child"]:.2f}** | '
            f'**{r["cache_hit_rate_pct"]:.1f}%** | **{r["paired_ratio_mean"]:.2f}×** / {r["paired_ratio_median"]:.2f}× | '
            f'{r["base_mean_dist"]:.2f} → **{r["opt_mean_dist"]:.2f}** | {r["opt_feasible"]}/{r["seeds"]} |'
        )

    lines += [
        '',
        '## 2. GCP: Incremental Conflicting-Vertices List & Lazy Tabu Read', '',
        '`Gcp::Workspace` maintains a dense list `conf_verts[0..conf_cnt-1]` with inverse index `conf_pos[v]` updated in $O(1)$ per neighbor whose conflict count crosses `0 <-> >0`, reducing each TabuCol move scan from $O(V \\cdot K)$ to $O(|C| \\cdot K)$ while skipping `tabu[v * K + c]` reads whenever `delta > max(best_delta, fb_delta)`. Because swap-with-last removal alters vertex traversal order (and therefore reservoir tie-breaking), Table 2b isolates pure kernel scan speedup on identical fixed states.', '',
        '### 2a. End-to-End Alternating AB/BA Throughput', '',
        '| Instance | Budget (AB/BA) | Base Conflicts | Opt Conflicts | Base Moves/s | Opt Moves/s | Paired Speedup (Mean / Median) |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in res['gcp_ab']:
        lines.append(
            f'| `{r["case"]}` | {r["seconds"]:.2f} s × {r["seeds"]} | {r["base_mean_conflicts"]:.2f} | '
            f'**{r["opt_mean_conflicts"]:.2f}** | {r["base_moves_per_sec"]/1e6:.2f}M | '
            f'**{r["opt_moves_per_sec"]/1e6:.2f}M** | **{r["paired_speedup_mean"]:.2f}×** / {r["paired_speedup_median"]:.2f}× |'
        )

    lines += [
        '',
        '### 2b. Fixed-State Pure Kernel Scan Microbenchmark (Identical State, Zero Order Difference)', '',
        '| Fixed-State Case | $V$ | $K$ | Conflicting Vertices $|C|$ | Full Scan (ns) | Incremental + Lazy Tabu (ns) | Pure Kernel Speedup |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in res['gcp_micro']:
        lines.append(
            f'| `{r["case"]}` | {r["V"]} | {r["K"]} | {r["conf_verts"]} | '
            f'{r["base_scan_ns"]:.1f} | **{r["opt_scan_ns"]:.1f}** | **{r["kernel_speedup"]:.2f}×** |'
        )

    lines += [
        '',
        '## 3. PFSP: Cached-Prefix/Suffix Taillard DP, Exact Early-Abort & Pass-Cap Ablation', '',
        'Caching the current sequence’s forward heads `full_heads[0..n-1]` and backward tails `full_tails[0..n]` cuts head+tail DP rows strictly in half (`n - 1` vs `2(n - 1)`) with zero sequence copies on non-improving probes, while the exact monotonic lower bound `fj + qt[j] >= cand_best` prunes non-improving insertion positions early. Changing default `swap_polish` from `true` to `false` removes redundant adjacent-swap probes after exhaustive 1-job insertion (which changes default work consumption vs the historical default; both `vs base default` and `vs base --no-swap` paired ratios are reported below). Taillard `ta051` (50×20, seed `1539989115`) and `ta081` (100×20, seed `450926852`) are generated via Taillard’s 1993 Schrage/Park-Miller LCG in machine-major order (verified machine-0 prefixes `[52, 95, 42, ...]` and `[12, 72, 29, ...]`).', '',
        '### 3a. End-to-End Alternating AB/BA & Pass-Cap Ablation', '',
        '| Instance | Budget | Kernel Bit-Exact (`--no-swap`) | Fixed-Work Kernel Speedup | Paired Children/s vs `--no-swap` | Paired Children/s vs Old Default | Base Default | No-LS | Opt Full | Opt 1-Pass | Opt 2-Pass |',
        '|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in res['pfsp_ab']:
        fw = r['fixed_work_check']
        lines.append(
            f'| `{r["case"]}` | {r["seconds"]:.2f} s × {r["seeds"]} | YES | **{fw["kernel_fixed_work_speedup"]:.2f}×** | '
            f'**{r["paired_ratio_vs_noswap_mean"]:.2f}×** | **{r["paired_ratio_vs_default_mean"]:.2f}×** | '
            f'{r["base_default_mean"]:.1f} | {r["no_ls_mean"]:.1f} | **{r["opt_full_mean"]:.1f}** (min {r["opt_full_min"]}) | '
            f'{r["opt_cap1_mean"]:.1f} | **{r["opt_cap2_mean"]:.1f}** (min {r["opt_cap2_min"]}) |'
        )

    lines += [
        '',
        '### 3b. PFSP Kernel Probe & Early-Pruning Decomposition (5 Seeds, 50k Work)', '',
        '| Instance | Probes | Positions Examined | Early-Pruned Positions | Early-Prune Rate | Moves Accepted | DP Rows Saved vs Full Rebuild |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for pk, pd in res['pfsp_decomp'].items():
        lines.append(
            f'| `{pk}` | {pd["probes"]:,} | {pd["positions_examined"]:,} | {pd["positions_early_pruned"]:,} | '
            f'**{pd["early_prune_pct"]:.2f}%** | {pd["moves_accepted"]} | **{pd["dp_rows_saved_pct"]:.1f}%** |'
        )

    min_sp, max_sp = min(sal_speedups), max(sal_speedups)
    lines += [
        '',
        '## 4. Rank-GP Surrogates: Pre-Scaled Immutable Snapshot, Amortized Refit & Rentability Qualification', '',
        f'`RankGpModel` stores an immutable pre-scaled fitted snapshot (`u_fit_scaled_`, `inv_ell_`, `inv_L_diag_`, `m_fit_`), removing divisions from the $O(M^2 d)$ kernel assembly and $O(Q(M d + M^2))$ full posterior prediction loops while keeping `fit()` at $O(M^2 d + M^3)$ (kernel assembly + dense Cholesky factorization). Migration note: `ready()` now indicates that a valid (possibly slightly stale) fitted snapshot exists, while `fresh()` checks strictly zero pending samples since `fit()`. Setting `SurrogateLShadeConfig::refit_interval = 4` with `refit_on_improvement = true` reduces measured `sa-lshade` surrogate overhead by **{min_sp:.2f}×–{max_sp:.2f}×** across the four benchmarks.', '',
        '### 4a. Refit Policy Ablation Separating Interval $K$ and Improvement Trigger (150 Real Evals × 5 Seeds)', '',
        '| Benchmark | Engine | Policy | Mean Score | Mean GP Fits (Attempts / Failures) | Mean Snapshot Age | Mean Overhead (ms) |',
        '|---|---|---|---:|---:|---:|---:|',
    ]
    for bn in V6_1_MANIFEST['surrogate_benchmarks']:
        for row in sq[bn]['refit_ablation']:
            lines.append(
                f'| `{bn}` | `{row["engine"]}` | `{row["policy"]}` | {row["mean_score"]:.4g} | '
                f'{row["mean_gp_fits"]:.1f} ({row["mean_gp_fit_attempts"]:.1f} / {row["mean_gp_fit_failures"]:.1f}) | '
                f'{row["mean_snapshot_age"]:.2f} | {row["mean_overhead_ms"]:.2f} |'
            )

    lines += [
        '',
        '### 4b. Trace-Based Estimated Break-Even Curves (`T = 150 × c`, Horizon Capped at 150 Evals)', '',
        'Reconstructed from recorded 150-evaluation overhead traces (`overhead[k] + (k+1)·c <= T`, checking admissibility of evaluation 0 explicitly). Entries marked `*` lie below the benchmark’s measured native evaluation time (e.g., `oscillator8` RK4 integration naturally takes ' + f'{sq["oscillator8"]["native_eval_us"]:.1f} µs/eval) and are purely hypothetical reference curves; direct wall-clock validation follows in Section 4c.', '',
        '| Benchmark (Native µs/eval) | Hypothetical Cost $c$ | Budget $T$ | `lshade` | `sepcma` | `bo` | `sa-lshade` | `sa-sepcma` | Estimated Winner |',
        '|---|---|---:|---:|---:|---:|---:|---:|---|',
    ]
    for bn in V6_1_MANIFEST['surrogate_benchmarks']:
        nat = sq[bn]['native_eval_us']
        for row in sq[bn]['rentability_trace_estimated']:
            sc = row['scores']
            def fmt_sc(v): return '—' if v is None else f'{v:.4g}'
            star = '*' if row['physically_below_native_cost'] else ''
            lines.append(
                f'| `{bn}` ({nat:.1f} µs) | `{row["eval_cost"]}`{star} | {row["budget_ms"]:.2f} ms | '
                f'{fmt_sc(sc["lshade"])} | {fmt_sc(sc["sepcma"])} | {fmt_sc(sc["bo"])} | {fmt_sc(sc["sa-lshade"])} | {fmt_sc(sc["sa-sepcma"])} | '
                f'**`{row["winner"]}`** |'
            )

    lines += [
        '',
        '### 4c. Direct Wall-Clock Timed Validation (Calibrated Busy-Wait Objective, Real `ga::Budget`, 3 Seeds)', '',
        'Each engine runs against a genuine wall-clock deadline `T = 150 × c` with a calibrated busy-wait objective wrapper enforcing at least `c` real wall-clock time per evaluation (pre-allocated engine construction excluded from `T`). Quality reflects strictly the last incumbent completed **before** `T`; overshoot and completed evaluations are reported explicitly.', '',
        '| Benchmark | Real Cost $c$ | Wall Budget $T$ | `lshade` (evals) | `sepcma` (evals) | `bo` (evals) | `sa-lshade` (evals) | `sa-sepcma` (evals) | Max Mean Overshoot (ms) | Direct Winner |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for bn in V6_1_MANIFEST['surrogate_benchmarks']:
        for row in sq[bn]['rentability_direct_timed']:
            sc = row['scores']
            ev = row['evals_before_deadline']
            max_ov = max(row['mean_overshoot_ms'].values())
            def fmt_cell(k):
                return f'— ({ev[k]:.0f})' if sc[k] is None else f'{sc[k]:.4g} ({ev[k]:.0f})'
            lines.append(
                f'| `{bn}` | `{row["eval_cost"]}` | {row["budget_ms"]:.1f} ms | '
                f'{fmt_cell("lshade")} | {fmt_cell("sepcma")} | {fmt_cell("bo")} | {fmt_cell("sa-lshade")} | {fmt_cell("sa-sepcma")} | '
                f'{max_ov:.2f} | **`{row["winner"]}`** |'
            )

    lines += [
        '',
        '## 5. Sparse TSP Scaling & Adversarial Distributions (2,000 to 15,000 Cities)', '',
        'Each row runs in an isolated process (`0.5 s` search budget, `k = 24` neighbors, 0 hot-loop allocations) for exact per-process peak RSS (reported in binary **MiB**). End-to-end time separates `build_ms` (spatial grid / candidate graph), `engine_init_ms`, and `search_ms`. Note: on `coincident` points at $N=15,000$, all tour lengths are identically `0.0` while the uniform spatial grid hits its worst-case single-cell scan (adaptive grid / coincident fast-path is intentionally scoped to a future PR).', '',
        '| Distribution | Cities ($N$) | Mode | Build (ms) | Engine Init (ms) | 1st Tour (ms) | Search (ms) | Total E2E (ms) | Best Length | Overshoot (ms) | Peak RSS (MiB) |',
        '|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in res['tsp_scaling']:
        mode = 'Sparse' if r['sparse'] else 'Dense'
        lines.append(
            f'| `{r["distribution"]}` | {r["n"]:,} | {mode} | {r["build_ms"]:.1f} | {r["engine_init_ms"]:.1f} | '
            f'{r["first_tour_ms"]:.1f} | {r["search_ms"]:.1f} | {r["total_e2e_ms"]:.1f} | '
            f'{r["best_length"]:.1f} | {r["overshoot_ms"]:.2f} | {r["rss_mib"]:.1f} |'
        )

    lines += [
        '',
        '## 6. MOEA/D & MAP-Elites Algorithmic Quality Qualification', '',
        '### 6a. MOEA/D on ZDT1–ZDT3 & DTLZ2 ($D = 10$, 5 Seeds, Analytical Continuous Pareto HV)', '',
        'All four problems use decision dimension **$D = 10$** (standard literature often uses $D=30$ for ZDT1–3 and $D=12$ for DTLZ2; compare accordingly). Reference Hypervolume at `(1.1, 1.1)` is **exact analytical** for ZDT1 (`1.21 - 1/3`), ZDT2 (`1.21 - 2/3`), and DTLZ2 (`1.21 - pi/4`), and 40,000-point discretized for ZDT3 (independently recomputed; discretization error bound `< 3e-4`, measured `~2.0e-4`). MOEA/D HV is evaluated on its final population of 60 solutions, whereas equal-budget Random Search retains **all** evaluated points (a comparison slightly favorable to Random).', '',
        '| Benchmark ($D=10$) | Budget | MOEA/D HV (% of True) | Random HV | True Pareto HV (Kind) | MOEA/D IGD+ | Random IGD+ | Extremes `(min f1, min f2)` |',
        '|---|---:|---:|---:|---:|---:|---:|---|',
    ]
    for r in mq['moead']:
        kind_s = 'exact' if r['true_hv_kind'] == 'analytical' else f'disc±{r["true_hv_disc_err"]:.1e}'
        lines.append(
            f'| `{r["benchmark"]}` | {r["evals"]:,} | **{r["moead_hv"]:.4f}** ({100*r["moead_hv"]/r["true_hv"]:.1f}%) | '
            f'{r["rand_hv"]:.4f} | {r["true_hv"]:.4f} ({kind_s}) | **{r["moead_igd_plus"]:.4f}** | {r["rand_igd_plus"]:.4f} | '
            f'({r["ext_f1"]:.3f}, {r["ext_f2"]:.3f}) |'
        )

    lines += [
        '',
        '### 6b. MAP-Elites vs Equal-Budget Random Search (5 Seeds, Archive Independently Re-Verified)', '',
        'Every occupied cell’s descriptor, cell index, fitness, and total QD-score are independently recomputed after every run. For `discrete-8x8`, exhaustive enumeration of all `8 × 8 × 16 = 1,024` genotypes empirically confirms exact optimum `QD = 64.0` (64/64 cells).', '',
        '| Benchmark | Budget | MAP-Elites Coverage | MAP-Elites QD-Score | Random Coverage | Random QD-Score | QD Ratio |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in mq['map_elites']:
        lines.append(
            f'| `{r["benchmark"]}` | {r["evals"]:,} | {r["me_coverage_pct"]:.1f}% | **{r["me_qd_score"]:.2f}** | '
            f'{r["rand_coverage_pct"]:.1f}% | {r["rand_qd_score"]:.2f} | **{r["me_qd_score"]/max(1e-9, r["rand_qd_score"]):.2f}×** |'
        )

    lines += [
        '',
        '## 7. Ranking BM25F: White-Box Heuristic Coordinate Ascent & 5-Fold Out-of-Sample Generalization', '',
        f'Uniform weights `(1, ..., 1)` achieve **{rq["uniform_ndcg"]:.5f}** NDCG@10 across the 50-query corpus (`F = 12`, `top_k = 10`). Every black-box `libga` run (full 50q and every CV fold × seed, including BRKGA via `decoder_ws.real_evals`) is verified to consume **exact 200 real objective evaluations**. `coord-ascent-200` is an explicitly heuristic white-box baseline using subsampled pairwise hyperplane midpoint intervals (`coord-ascent-full` scans all midpoint intervals `> 1e-7` up to 50k evals without claiming exact optimality over tie breakpoints). Generalization is measured on held-out queries from this 50-query corpus; paired statistics vs `coord-ascent-200` are grouped strictly at the **50-query level** (averaging the 3 seeds per query) with a 2,000-resample query-level paired bootstrap 95% CI.', '',
        '| Solver | Real Evals (CV) | Full 50q NDCG | Full Time (ms) | 5-Fold Train | 5-Fold Test (±Fold Std) | Query W/T/L vs Uniform | Query W/T/L vs `coord-ascent-200` | Paired Diff vs `coord-ascent-200` (95% Boot CI) |',
        '|---|---:|---:|---:|---:|---:|---|---|---|',
    ]
    full_map = {x['solver']: x for x in full_50}
    for row in cv_5:
        f = full_map[row['solver']]
        ev_s = f'{row["min_real_evals"]}' if row['min_real_evals'] == row['max_real_evals'] else f'{row["mean_real_evals"]:.1f}'
        diff_s = (
            'baseline' if row['solver'] == 'coord-ascent-200'
            else f'{row["mean_diff_vs_coord200"]:+.5f} ([{row["boot_ci95_low_vs_coord200"]:+.5f}, {row["boot_ci95_high_vs_coord200"]:+.5f}])'
        )
        lines.append(
            f'| `{row["solver"]}` | {ev_s} | {f["mean_ndcg"]:.5f} | {f["mean_ms"]:.2f} | '
            f'{row["train_ndcg"]:.5f} | **{row["test_ndcg"]:.5f}** (±{row["test_fold_std"]:.5f}) | '
            f'{row["wins_vs_uniform"]}W/{row["ties_vs_uniform"]}T/{row["losses_vs_uniform"]}L | '
            f'{row["wins_vs_coord200"]}W/{row["ties_vs_coord200"]}T/{row["losses_vs_coord200"]}L | '
            f'{diff_s} |'
        )

    lines += [
        '',
        '## Reproduce V6.1 Qualification', '',
        '```sh',
        f'python3 benchmarks/v6_1/eval.py --base-build /path/to/baseline/build --base-sha {prov["baseline_git_sha"]} --opt-build build',
        'python3 -O benchmarks/v6_1/report.py --check',
        '```', '',
    ]
    (repo / 'docs/REPORT-V6-1.md').write_text('\n'.join(lines))
    return {'status': 'generated', 'output': 'docs/REPORT-V6-1.md', 'sources_digest': prov['sources_digest']}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, default=REPO)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    print(json.dumps(verify_and_render(args.repo.resolve(), check_only=args.check), indent=2))


if __name__ == '__main__':
    main()
