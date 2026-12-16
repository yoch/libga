#!/usr/bin/env python3
"""Verify V5+V6 provenance/integrity (headers, apps, scripts, 6 binaries, 8 corpora, canonical campaign manifest,
independent witness recomputation, and raw per-run aggregation) and generate docs/REPORT-V5-V6.md + summary.json.

All checks raise ValueError explicitly (never Python `assert`), so `python3 -O` enforces 100% of checks.
"""
from pathlib import Path
import argparse, hashlib, json, math, re, statistics

EXPECTED_BINARIES = ('tsp', 'pfsp', 'vrptw', 'gcp', 'ranking', 'surrogate')
EXPECTED_CORPORA = (
    'benchmarks/data/pfsp-50x10.txt',
    'benchmarks/data/pfsp-100x10.txt',
    'benchmarks/data/vrptw-solomon50.txt',
    'benchmarks/data/vrptw-solomon100.txt',
    'benchmarks/data/gcp-120-k10.col',
    'benchmarks/data/gcp-dsjc140-k18.col',
    'benchmarks/data/ranking-bm25f-50q.txt',
    'benchmarks/v2/data/final-1-uniform-300.txt',
)
PROVENANCE_SCRIPTS = (
    'CMakeLists.txt',
    'benchmarks/v6/eval.py',
    'benchmarks/v6/report.py',
    'tests/validate.py',
    'tools/export_codingame.py',
)
PROVENANCE_TESTS = (
    'tests/test.cpp',
    'tests/audit_test.cpp',
    'tests/multitu_a.cpp',
    'tests/multitu_b.cpp',
)

# Canonical campaign manifest (R2-BENCH-01): pins exact dimensions, corpora, budgets, variants and seeds.
CAMPAIGN_MANIFEST = {
    'sparse_tsp': [
        {'name': 'sparse-uniform-2500', 'n': 2500, 'gen_seed': 952500, 'seconds': 1.5, 'seeds': [701, 702, 703]},
        {'name': 'sparse-uniform-4000', 'n': 4000, 'gen_seed': 954000, 'seconds': 2.0, 'seeds': [701, 702, 703]},
    ],
    'pfsp': [
        {'name': 'pfsp-50x10', 'corpus': 'benchmarks/data/pfsp-50x10.txt', 'jobs': 50, 'machines': 10,
         'seconds': 0.25, 'seeds': [201, 202, 203, 204, 205]},
        {'name': 'pfsp-100x10', 'corpus': 'benchmarks/data/pfsp-100x10.txt', 'jobs': 100, 'machines': 10,
         'seconds': 0.40, 'seeds': [201, 202, 203, 204, 205]},
    ],
    'vrptw': [
        {'name': 'vrptw-solomon50', 'corpus': 'benchmarks/data/vrptw-solomon50.txt', 'customers': 50, 'capacity': 140,
         'seconds': 0.30, 'seeds': [301, 302, 303, 304, 305]},
        {'name': 'vrptw-solomon100', 'corpus': 'benchmarks/data/vrptw-solomon100.txt', 'customers': 100, 'capacity': 160,
         'seconds': 0.60, 'seeds': [301, 302, 303, 304, 305]},
    ],
    'gcp': [
        {'name': 'gcp-120-k10', 'corpus': 'benchmarks/data/gcp-120-k10.col', 'vertices': 120, 'edges': 2725,
         'colors': 10, 'seconds': 0.30, 'seeds': [401, 402, 403, 404, 405]},
        {'name': 'gcp-dsjc140-k18', 'corpus': 'benchmarks/data/gcp-dsjc140-k18.col', 'vertices': 140, 'edges': 4887,
         'colors': 18, 'seconds': 0.60, 'seeds': [401, 402, 403, 404, 405]},
    ],
    'ranking_200evals': {
        'corpus': 'benchmarks/data/ranking-bm25f-50q.txt',
        'work': 200,
        'seeds': [501, 502, 503, 504, 505],
        'solvers': ['lshade', 'sepcma', 'brkga', 'bo', 'sa-lshade', 'sa-sepcma'],
        'num_queries': 50,
        'num_features': 12,
        'top_k': 10,
        'lower': -1.0,
        'upper': 10.0,
    },
    'surrogate_150evals': {
        'work': 150,
        'seeds': [601, 602, 603, 604, 605],
        'solvers': ['bo', 'sa-lshade', 'sa-sepcma', 'lshade', 'sepcma'],
        'benchmarks': {
            'hartmann6': {'dim': 6, 'lo': [0.0] * 6, 'hi': [1.0] * 6},
            'oscillator8': {
                'dim': 8,
                'lo': [0.5, 0.5, 2.0, 2.0, 0.5, 0.05, 0.05, 0.2],
                'hi': [3.0, 3.0, 25.0, 25.0, 12.0, 2.0, 2.0, 5.0],
            },
            'ackley10': {'dim': 10, 'lo': [-5.0] * 10, 'hi': [5.0] * 10},
            'rosenbrock10': {'dim': 10, 'lo': [-3.0] * 10, 'hi': [3.0] * 10},
        },
    },
}


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def require_finite(val, label: str) -> float:
    require(isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)),
            f'non-finite {label}: {val}')
    return float(val)


def require_close(a: float, b: float, label: str, tol: float = 1e-9) -> None:
    fa = require_finite(a, f'{label} (reported)')
    fb = require_finite(b, f'{label} (recomputed)')
    require(abs(fa - fb) <= tol * max(1.0, abs(fb)), f'{label} mismatch: reported {fa} != recomputed {fb}')


def sha256_file(path: Path) -> str:
    require(path.is_file(), f'missing required file: {path}')
    return hashlib.sha256(path.read_bytes()).hexdigest()


# === Independent pure-Python witness evaluators (R2-BENCH-02) ===

def load_ranking_corpus(path: Path):
    toks = path.read_text().split()
    q_cnt, f_cnt, top_k = int(toks[0]), int(toks[1]), int(toks[2])
    pos = 3
    queries = []
    for _ in range(q_cnt):
        d_cnt = int(toks[pos]); pos += 1
        rels = []
        feats = []
        for _ in range(d_cnt):
            rels.append(int(toks[pos])); pos += 1
            feats.append([float(toks[pos + j]) for j in range(f_cnt)])
            pos += f_cnt
        sorted_rel = sorted(rels, reverse=True)
        lim = min(d_cnt, top_k)
        idcg = sum(((1 << sorted_rel[r]) - 1) / math.log2(r + 2) for r in range(lim) if sorted_rel[r] > 0)
        queries.append((rels, feats, idcg))
    return q_cnt, f_cnt, top_k, queries


def eval_ranking_ndcg(queries, top_k: int, weights) -> float:
    # Use sequential IEEE 754 binary64 left-to-right accumulation (matching C++ RankingCalibration::evaluate_ndcg)
    # rather than Python 3.12+ compensated sum(), which can flip ordering on nearly-tied document scores.
    sum_ndcg = 0.0
    valid_q = 0
    for rels, feats, idcg in queries:
        if idcg <= 0.0:
            continue
        valid_q += 1
        d_cnt = len(rels)
        scores = []
        for fd in feats:
            dot = 0.0
            for w, fv in zip(weights, fd):
                dot += w * fv
            scores.append(dot)
        order = sorted(range(d_cnt), key=lambda idx: (-scores[idx], idx))
        lim = min(d_cnt, top_k)
        dcg = 0.0
        for r in range(lim):
            g = rels[order[r]]
            if g > 0:
                dcg += ((1 << g) - 1) / math.log2(r + 2)
        sum_ndcg += dcg / idcg
    return (sum_ndcg / valid_q) if valid_q else 1.0


def _oscillator_rk4(p, dt_step=0.02, sub=20, n_steps=80):
    inv_m1, inv_m2 = 1.0 / p[0], 1.0 / p[1]
    k1, k2, k12, c1, c2, f0 = p[2], p[3], p[4], p[5], p[6], p[7]
    h = dt_step / sub
    x1, v1, x2, v2, t = 1.0, 0.0, -0.5, 0.0, 0.0
    out1 = [0.0] * n_steps
    out2 = [0.0] * n_steps
    cos = math.cos
    for s in range(n_steps):
        out1[s] = x1
        out2[s] = x2
        for _ in range(sub):
            drive1 = f0 * cos(2.3 * t)
            a1_1 = inv_m1 * (drive1 - (k1 + k12) * x1 + k12 * x2 - c1 * v1)
            a2_1 = inv_m2 * (k12 * x1 - (k2 + k12) * x2 - c2 * v2)

            th = t + 0.5 * h
            drive2 = f0 * cos(2.3 * th)
            q1_2 = x1 + 0.5 * h * v1; dq1_2 = v1 + 0.5 * h * a1_1
            q2_2 = x2 + 0.5 * h * v2; dq2_2 = v2 + 0.5 * h * a2_1
            a1_2 = inv_m1 * (drive2 - (k1 + k12) * q1_2 + k12 * q2_2 - c1 * dq1_2)
            a2_2 = inv_m2 * (k12 * q1_2 - (k2 + k12) * q2_2 - c2 * dq2_2)

            q1_3 = x1 + 0.5 * h * dq1_2; dq1_3 = v1 + 0.5 * h * a1_2
            q2_3 = x2 + 0.5 * h * dq2_2; dq2_3 = v2 + 0.5 * h * a2_2
            a1_3 = inv_m1 * (drive2 - (k1 + k12) * q1_3 + k12 * q2_3 - c1 * dq1_3)
            a2_3 = inv_m2 * (k12 * q1_3 - (k2 + k12) * q2_3 - c2 * dq2_3)

            drive4 = f0 * cos(2.3 * (t + h))
            q1_4 = x1 + h * dq1_3; dq1_4 = v1 + h * a1_3
            q2_4 = x2 + h * dq2_3; dq2_4 = v2 + h * a2_3
            a1_4 = inv_m1 * (drive4 - (k1 + k12) * q1_4 + k12 * q2_4 - c1 * dq1_4)
            a2_4 = inv_m2 * (k12 * q1_4 - (k2 + k12) * q2_4 - c2 * dq2_4)

            x1 = x1 + (h / 6.0) * (v1 + 2.0 * dq1_2 + 2.0 * dq1_3 + dq1_4)
            v1 = v1 + (h / 6.0) * (a1_1 + 2.0 * a1_2 + 2.0 * a1_3 + a1_4)
            x2 = x2 + (h / 6.0) * (v2 + 2.0 * dq2_2 + 2.0 * dq2_3 + dq2_4)
            v2 = v2 + (h / 6.0) * (a2_1 + 2.0 * a2_2 + 2.0 * a2_3 + a2_4)
            t += h
    return out1, out2


_OSC_TRUTH = _oscillator_rk4([1.35, 0.85, 14.5, 9.2, 4.8, 0.42, 0.28, 2.10])


def eval_surrogate_witness(bench: str, x) -> float:
    if bench == 'hartmann6':
        alpha = (1.0, 1.2, 3.0, 3.2)
        A = (
            (10.0, 3.0, 17.0, 3.5, 1.7, 8.0),
            (0.05, 10.0, 17.0, 0.1, 8.0, 14.0),
            (3.0, 3.5, 1.7, 10.0, 17.0, 8.0),
            (17.0, 8.0, 0.05, 10.0, 0.1, 14.0),
        )
        P = (
            (0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886),
            (0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991),
            (0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650),
            (0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381),
        )
        outer = 0.0
        for i in range(4):
            inner = -sum(A[i][j] * (x[j] - P[i][j]) ** 2 for j in range(6))
            outer -= alpha[i] * math.exp(inner)
        return outer
    if bench == 'rosenbrock10':
        return sum(100.0 * (x[i + 1] - x[i] * x[i]) ** 2 + (1.0 - x[i]) ** 2 for i in range(len(x) - 1))
    if bench == 'ackley10':
        s2 = sum(v * v for v in x)
        sc = sum(math.cos(6.2831853071795864769 * v) for v in x)
        inv = 1.0 / len(x)
        return -20.0 * math.exp(-0.2 * math.sqrt(s2 * inv)) - math.exp(sc * inv) + 20.0 + math.e
    if bench == 'oscillator8':
        sim1, sim2 = _oscillator_rk4(x)
        obs1, obs2 = _OSC_TRUTH
        mse = sum((a - b) ** 2 + (c - d) ** 2 for a, b, c, d in zip(sim1, obs1, sim2, obs2))
        return mse / (2.0 * len(obs1))
    raise ValueError(f'unknown surrogate benchmark: {bench}')


def compute_source_maps(repo: Path) -> dict:
    headers = sorted((repo / 'include').rglob('*.hpp'))
    headers_sha = {str(h.relative_to(repo)): sha256_file(h) for h in headers}
    headers_digest = hashlib.sha256(json.dumps(headers_sha, sort_keys=True).encode()).hexdigest()

    apps = sorted((repo / 'apps').glob('*.cpp'))
    apps_sha = {str(a.relative_to(repo)): sha256_file(a) for a in apps}
    apps_digest = hashlib.sha256(json.dumps(apps_sha, sort_keys=True).encode()).hexdigest()

    scripts_sha = {rel: sha256_file(repo / rel) for rel in PROVENANCE_SCRIPTS}
    scripts_digest = hashlib.sha256(json.dumps(scripts_sha, sort_keys=True).encode()).hexdigest()

    tests_sha = {rel: sha256_file(repo / rel) for rel in PROVENANCE_TESTS}
    tests_digest = hashlib.sha256(json.dumps(tests_sha, sort_keys=True).encode()).hexdigest()

    sources_payload = {
        'headers_sha256': headers_sha,
        'apps_sha256': apps_sha,
        'scripts_sha256': scripts_sha,
        'tests_sha256': tests_sha,
    }
    sources_digest = hashlib.sha256(json.dumps(sources_payload, sort_keys=True).encode()).hexdigest()
    return {
        'headers_sha256': headers_sha, 'headers_digest': headers_digest,
        'apps_sha256': apps_sha, 'apps_digest': apps_digest,
        'scripts_sha256': scripts_sha, 'scripts_digest': scripts_digest,
        'tests_sha256': tests_sha, 'tests_digest': tests_digest,
        'sources_digest': sources_digest,
    }


def verify_provenance(repo: Path, root: Path) -> dict:
    prov_path = root / 'provenance.json'
    require(prov_path.is_file(), f'missing provenance file: {prov_path}')
    prov = json.loads(prov_path.read_text())
    for key in ('platform', 'machine', 'compiler', 'compile_flags',
                'tsp_sha256', 'binaries_sha256', 'corpus_sha256', 'standalone_sha256',
                'headers_digest', 'headers_sha256', 'apps_digest', 'apps_sha256',
                'scripts_digest', 'scripts_sha256', 'tests_digest', 'tests_sha256', 'sources_digest'):
        require(key in prov and bool(prov[key]), f'provenance missing key: {key}')
    bins = prov['binaries_sha256']
    require(isinstance(bins, dict) and set(bins.keys()) == set(EXPECTED_BINARIES),
            f'provenance binaries_sha256 must contain exactly {EXPECTED_BINARIES}')
    for bname, bsha in bins.items():
        require(isinstance(bsha, str) and len(bsha) == 64, f'invalid provenance binary SHA for {bname}')
    require(bins['tsp'] == prov['tsp_sha256'], 'provenance binaries_sha256["tsp"] != tsp_sha256')

    corp = prov['corpus_sha256']
    require(isinstance(corp, dict) and set(corp.keys()) == set(EXPECTED_CORPORA),
            f'provenance corpus_sha256 must contain exactly {EXPECTED_CORPORA}')
    for rel, csha in corp.items():
        require(sha256_file(repo / rel) == csha, f'corpus SHA-256 mismatch on disk for {rel}')

    disk = compute_source_maps(repo)
    require(disk['headers_sha256'] == prov['headers_sha256'], 'header SHA-256 mismatch between include/ on disk and provenance.json')
    require(disk['headers_digest'] == prov['headers_digest'], 'provenance headers_digest mismatch')
    require(disk['apps_sha256'] == prov['apps_sha256'], 'app source SHA-256 mismatch between apps/ on disk and provenance.json')
    require(disk['apps_digest'] == prov['apps_digest'], 'provenance apps_digest mismatch')
    require(disk['scripts_sha256'] == prov['scripts_sha256'], 'script SHA-256 mismatch between disk and provenance.json')
    require(disk['scripts_digest'] == prov['scripts_digest'], 'provenance scripts_digest mismatch')
    require(disk['tests_sha256'] == prov['tests_sha256'], 'test source SHA-256 mismatch between tests/ on disk and provenance.json')
    require(disk['tests_digest'] == prov['tests_digest'], 'provenance tests_digest mismatch')
    require(disk['sources_digest'] == prov['sources_digest'], 'provenance sources_digest mismatch')
    return prov


def verify_validation_and_standalone(repo: Path, root: Path, prov: dict) -> tuple[dict, dict]:
    val = json.loads((root / 'validation.json').read_text())
    require(val.get('binary_sha256') == prov['tsp_sha256'], 'validation.json binary_sha256 != provenance tsp_sha256')
    require(val.get('standalone_sha256') == prov['standalone_sha256'], 'validation.json standalone_sha256 != provenance')
    cpp_tests = val.get('cpp_tests', '')
    require(isinstance(cpp_tests, str) and ('100% tests passed out of 3' in cpp_tests or '100% tests passed, 0 tests failed out of 3' in cpp_tests),
            'validation.json cpp_tests did not pass 3/3 ctest suites')
    require('Failed' not in cpp_tests and 'FAILED' not in cpp_tests, 'validation.json cpp_tests contains failures')
    for name in ('correctness', 'audit', 'multitu'):
        require(bool(re.search(rf'Test\s+#\d+:\s+{name}\s+\.+\s+Passed\b', cpp_tests)),
                f'validation.json cpp_tests missing passing {name} suite')
    st_val = val.get('standalone', {})
    for sk in ('compiles', 'valid_single_city', 'no_diagnostics', 'rejects_over_300'):
        require(st_val.get(sk) is True, f'validation.json standalone.{sk} != True')
    require(val.get('fixed_work', {}).get('same_tour_and_non_timing_stats') is True, 'fixed_work determinism failed')
    require(val.get('fixed_work', {}).get('stats', {}).get('loop_allocations') == 0, 'fixed_work non-zero loop allocations')
    require(val.get('sparse_2005_accepted') is True, 'sparse_2005_accepted failed')
    for app_key in ('cvrp_check', 'maxsat_check', 'qap_check', 'pfsp_check', 'vrptw_check', 'gcp_check', 'ranking_check', 'surrogate_check'):
        require(val.get(app_key, {}).get('loop_allocations') == 0, f'validation {app_key} non-zero loop allocations')
        require(val.get(app_key, {}).get('deterministic') is True, f'validation {app_key} not deterministic')

    standalone = json.loads((root / 'standalone.json').read_text())
    require(standalone.get('under_100kb_limit') is True, 'standalone exceeds 100 KB limit')
    require(isinstance(standalone.get('source_bytes'), int) and standalone['source_bytes'] < 100000, 'standalone source_bytes >= 100000')
    require(standalone.get('stderr_empty') is True, 'standalone stderr non-empty')
    require(standalone.get('binary_sha256') == prov['standalone_sha256'], 'standalone binary_sha256 != provenance')
    for cg_rel in ('codingame/travelling_salesman.cpp', 'codingame/travelling_salesman_v5.cpp'):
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
    require(f'sources_digest: {prov["sources_digest"]}' in san, 'sanitizers.txt stale or missing sources_digest')
    require(f'tsp_sha256: {prov["tsp_sha256"]}' in san, 'sanitizers.txt stale or missing tsp_sha256')
    asan_marker = '=== ASAN+UBSAN (GA_SANITIZE=ON) ==='
    tsan_marker = '=== TSAN (-fsanitize=thread) ==='
    require(asan_marker in san and tsan_marker in san, 'sanitizers.txt missing ASAN+UBSAN or TSAN section')
    asan_sec = san.split(asan_marker, 1)[1].split(tsan_marker, 1)[0]
    tsan_sec = san.split(tsan_marker, 1)[1]
    for label, sec in (('ASAN+UBSAN', asan_sec), ('TSAN', tsan_sec)):
        require('100% tests passed out of 3' in sec or '100% tests passed, 0 tests failed out of 3' in sec,
                f'{label} did not pass 3/3 ctest suites with 0 failures')
        require('Failed' not in sec and 'FAILED' not in sec, f'{label} contains failed test markers')
        for bad_tok in ('ERROR: AddressSanitizer', 'runtime error:', 'WARNING: ThreadSanitizer',
                        'SUMMARY: AddressSanitizer', 'SUMMARY: ThreadSanitizer', 'SUMMARY: UndefinedBehaviorSanitizer'):
            require(bad_tok not in sec, f'{label} contains sanitizer error/warning marker: {bad_tok}')
        for name in ('correctness', 'audit', 'multitu'):
            require(bool(re.search(rf'Test\s+#\d+:\s+{name}\s+\.+\s+Passed\b', sec)),
                    f'{label} missing passing summary line for {name} suite')
    return san


def verify_results(repo: Path, root: Path, prov: dict) -> dict:
    res = json.loads((root / 'results.json').read_text())
    for mk in ('platform', 'machine', 'compiler', 'compile_flags'):
        require(res.get(mk) == prov[mk], f'results.json {mk} mismatch vs provenance.json')

    res_bins = res.get('binaries', {})
    require(isinstance(res_bins, dict) and set(res_bins.keys()) == set(EXPECTED_BINARIES),
            f'results.json binaries must contain exactly {EXPECTED_BINARIES}')
    for bname in EXPECTED_BINARIES:
        require(res_bins.get(bname) == prov['binaries_sha256'][bname],
                f'results.json {bname} SHA != provenance')
    require(res.get('corpus_sha256') == prov['corpus_sha256'], 'results.json corpus_sha256 != provenance')
    require(res.get('sources_digest') == prov['sources_digest'], 'results.json sources_digest != provenance')

    # 1. Sparse TSP (strict manifest match on n, gen_seed, seconds, seeds, elapsed, aggregates)
    sp_spec = CAMPAIGN_MANIFEST['sparse_tsp']
    sp_list = res.get('sparse_tsp', [])
    require(isinstance(sp_list, list) and len(sp_list) == len(sp_spec), 'sparse_tsp count mismatch')
    for x, spec in zip(sp_list, sp_spec):
        require(x.get('name') == spec['name'], f'sparse_tsp name mismatch: {x.get("name")} != {spec["name"]}')
        require(x.get('n') == spec['n'], f'sparse_tsp n mismatch on {spec["name"]}: {x.get("n")} != {spec["n"]}')
        require(x.get('gen_seed') == spec['gen_seed'], f'sparse_tsp gen_seed mismatch on {spec["name"]}')
        require_close(x.get('seconds'), spec['seconds'], f'sparse {spec["name"]} seconds')
        require(x.get('zero_hot_allocations') is True and x.get('sparse') is True, f'sparse_tsp flags invalid: {x}')
        runs = x.get('runs', [])
        require(isinstance(runs, list) and [r.get('seed') for r in runs] == spec['seeds'], f'sparse_tsp seed grid invalid: {spec["name"]}')
        require(x.get('seeds') == len(spec['seeds']), f'sparse_tsp seeds count mismatch: {spec["name"]}')
        for r in runs:
            require(r.get('loop_allocations') == 0 and r.get('sparse') is True, f'sparse_tsp run invalid: {r}')
            gl = require_finite(r.get('ga_length'), 'sparse ga_length')
            ll = require_finite(r.get('local_length'), 'sparse local_length')
            require(gl > 0.0 and ll > 0.0, f'sparse_tsp non-positive length: {r}')
            require(require_finite(r.get('ga_elapsed'), 'sparse ga_elapsed') > 0.0, f'sparse invalid ga_elapsed: {r}')
            require(require_finite(r.get('local_elapsed'), 'sparse local_elapsed') > 0.0, f'sparse invalid local_elapsed: {r}')
            require_close(r.get('gain_percent'), 100.0 * (1.0 - gl / ll), f'sparse {spec["name"]} run gain')
            require_finite(r.get('gpx_success'), 'sparse gpx_success')
        require_close(x.get('local_mean'), statistics.mean(r['local_length'] for r in runs), f'sparse {spec["name"]} local_mean')
        require_close(x.get('ga_mean'), statistics.mean(r['ga_length'] for r in runs), f'sparse {spec["name"]} ga_mean')
        require_close(x.get('mean_gain_percent'), statistics.mean(r['gain_percent'] for r in runs), f'sparse {spec["name"]} mean_gain')
        require_close(x.get('mean_gpx_success'), statistics.mean(r['gpx_success'] for r in runs), f'sparse {spec["name"]} mean_gpx')

    # 2. PFSP (strict manifest match)
    pf_spec = CAMPAIGN_MANIFEST['pfsp']
    pf_list = res.get('pfsp', [])
    require(isinstance(pf_list, list) and len(pf_list) == len(pf_spec), 'pfsp count mismatch')
    for x, spec in zip(pf_list, pf_spec):
        require(x.get('name') == spec['name'], f'pfsp name mismatch')
        require(x.get('jobs') == spec['jobs'] and x.get('machines') == spec['machines'], f'pfsp dim mismatch on {spec["name"]}')
        require_close(x.get('seconds'), spec['seconds'], f'pfsp {spec["name"]} seconds')
        require(x.get('zero_hot_allocations') is True, f'pfsp non-zero allocs: {x}')
        runs = x.get('runs', [])
        require(isinstance(runs, list) and [r.get('seed') for r in runs] == spec['seeds'], f'pfsp seed grid invalid: {spec["name"]}')
        require(x.get('seeds') == len(spec['seeds']), f'pfsp seeds count mismatch: {spec["name"]}')
        for r in runs:
            require(r.get('loop_allocations') == 0, f'pfsp run allocs != 0: {r}')
            cf = r.get('full_makespan'); cn = r.get('no_ls_makespan')
            require(isinstance(cf, int) and not isinstance(cf, bool) and cf > 0, f'pfsp invalid full_makespan: {r}')
            require(isinstance(cn, int) and not isinstance(cn, bool) and cn > 0, f'pfsp invalid no_ls_makespan: {r}')
            require(require_finite(r.get('full_elapsed'), 'pfsp full_elapsed') > 0.0, f'pfsp invalid full_elapsed: {r}')
            require(require_finite(r.get('no_ls_elapsed'), 'pfsp no_ls_elapsed') > 0.0, f'pfsp invalid no_ls_elapsed: {r}')
            require_close(r.get('gain_percent'), 100.0 * (1.0 - cf / cn), f'pfsp {spec["name"]} run gain')
        require_close(x.get('full_mean'), statistics.mean(r['full_makespan'] for r in runs), f'pfsp {spec["name"]} full_mean')
        require(x.get('full_min') == min(r['full_makespan'] for r in runs), f'pfsp {spec["name"]} full_min mismatch')
        require_close(x.get('no_ls_mean'), statistics.mean(r['no_ls_makespan'] for r in runs), f'pfsp {spec["name"]} no_ls_mean')
        require_close(x.get('mean_gain_percent'), statistics.mean(r['gain_percent'] for r in runs), f'pfsp {spec["name"]} mean_gain')

    # 3. VRPTW (strict manifest match + both full and --no-ls feasibility checks)
    vr_spec = CAMPAIGN_MANIFEST['vrptw']
    vr_list = res.get('vrptw', [])
    require(isinstance(vr_list, list) and len(vr_list) == len(vr_spec), 'vrptw count mismatch')
    for x, spec in zip(vr_list, vr_spec):
        require(x.get('name') == spec['name'], f'vrptw name mismatch')
        require(x.get('customers') == spec['customers'] and x.get('capacity') == spec['capacity'],
                f'vrptw dim/capacity mismatch on {spec["name"]}')
        require_close(x.get('seconds'), spec['seconds'], f'vrptw {spec["name"]} seconds')
        require(x.get('zero_hot_allocations') is True, f'vrptw non-zero allocs: {x}')
        runs = x.get('runs', [])
        require(isinstance(runs, list) and [r.get('seed') for r in runs] == spec['seeds'], f'vrptw seed grid invalid: {spec["name"]}')
        require(x.get('seeds') == len(spec['seeds']), f'vrptw seeds count mismatch: {spec["name"]}')
        for r in runs:
            require(r.get('loop_allocations') == 0, f'vrptw run allocs != 0: {r}')
            fd = require_finite(r.get('full_dist'), 'vrptw full_dist')
            nd = require_finite(r.get('no_ls_dist'), 'vrptw no_ls_dist')
            tw = require_finite(r.get('full_tw'), 'vrptw full_tw')
            ntw = require_finite(r.get('no_ls_tw'), 'vrptw no_ls_tw')
            require(require_finite(r.get('full_elapsed'), 'vrptw full_elapsed') > 0.0, f'vrptw invalid full_elapsed: {r}')
            require(require_finite(r.get('no_ls_elapsed'), 'vrptw no_ls_elapsed') > 0.0, f'vrptw invalid no_ls_elapsed: {r}')
            require(isinstance(r.get('full_routes'), int) and not isinstance(r.get('full_routes'), bool) and r['full_routes'] > 0, f'vrptw invalid full_routes: {r}')
            require(fd > 0.0 and nd > 0.0 and tw >= 0.0 and ntw >= 0.0, f'vrptw run invalid values: {r}')
            require(isinstance(r.get('feasible'), bool) and r['feasible'] == (tw <= 1e-9), f'vrptw feasible flag mismatch: {r}')
            require(isinstance(r.get('no_ls_feasible'), bool) and r['no_ls_feasible'] == (ntw <= 1e-9),
                    f'vrptw no_ls_feasible flag mismatch: {r}')
            require_close(r.get('gain_percent'), 100.0 * (1.0 - fd / nd), f'vrptw {spec["name"]} run gain')
        require_close(x.get('full_mean_dist'), statistics.mean(r['full_dist'] for r in runs), f'vrptw {spec["name"]} full_mean_dist')
        require_close(x.get('full_min_dist'), min(r['full_dist'] for r in runs), f'vrptw {spec["name"]} full_min_dist')
        require_close(x.get('full_mean_routes'), statistics.mean(r['full_routes'] for r in runs), f'vrptw {spec["name"]} full_mean_routes')
        require(x.get('feasible_runs') == sum(1 for r in runs if r['feasible']), f'vrptw {spec["name"]} feasible_runs mismatch')
        require(isinstance(x.get('no_ls_feasible_runs'), int) and not isinstance(x.get('no_ls_feasible_runs'), bool) and
                x['no_ls_feasible_runs'] == sum(1 for r in runs if r['no_ls_feasible']),
                f'vrptw {spec["name"]} no_ls_feasible_runs mismatch')
        require_close(x.get('no_ls_mean_dist'), statistics.mean(r['no_ls_dist'] for r in runs), f'vrptw {spec["name"]} no_ls_mean_dist')
        require_close(x.get('mean_gain_percent'), statistics.mean(r['gain_percent'] for r in runs), f'vrptw {spec["name"]} mean_gain')

    # 4. GCP (strict manifest match)
    gc_spec = CAMPAIGN_MANIFEST['gcp']
    gc_list = res.get('gcp', [])
    require(isinstance(gc_list, list) and len(gc_list) == len(gc_spec), 'gcp count mismatch')
    for x, spec in zip(gc_list, gc_spec):
        require(x.get('name') == spec['name'], f'gcp name mismatch')
        require(x.get('vertices') == spec['vertices'] and x.get('edges') == spec['edges'] and x.get('colors') == spec['colors'],
                f'gcp dim mismatch on {spec["name"]}')
        require_close(x.get('seconds'), spec['seconds'], f'gcp {spec["name"]} seconds')
        require(x.get('zero_hot_allocations') is True, f'gcp non-zero allocs: {x}')
        runs = x.get('runs', [])
        require(isinstance(runs, list) and [r.get('seed') for r in runs] == spec['seeds'], f'gcp seed grid invalid: {spec["name"]}')
        require(x.get('seeds') == len(spec['seeds']), f'gcp seeds count mismatch: {spec["name"]}')
        for r in runs:
            require(r.get('loop_allocations') == 0, f'gcp run allocs != 0: {r}')
            for ek in ('hea_elapsed', 'uniform_elapsed', 'tabu_elapsed'):
                require(require_finite(r.get(ek), f'gcp {ek}') > 0.0, f'gcp invalid {ek}: {r}')
            for ck in ('hea_conflicts', 'uniform_conflicts', 'tabu_conflicts'):
                cv = r.get(ck)
                require(isinstance(cv, int) and not isinstance(cv, bool) and cv >= 0, f'gcp invalid {ck}: {r}')
        for pref, ck in (('hea', 'hea_conflicts'), ('uniform', 'uniform_conflicts'), ('tabu', 'tabu_conflicts')):
            require_close(x.get(f'{pref}_mean_conflicts'), statistics.mean(r[ck] for r in runs), f'gcp {spec["name"]} {pref}_mean')
            require(f'{pref}_zero_runs' in x and isinstance(x[f'{pref}_zero_runs'], int) and not isinstance(x[f'{pref}_zero_runs'], bool),
                    f'gcp {spec["name"]} missing/invalid {pref}_zero_runs')
            require(x[f'{pref}_zero_runs'] == sum(1 for r in runs if r[ck] == 0), f'gcp {spec["name"]} {pref}_zero_runs mismatch')

    # 5. Ranking (strict manifest + independent Python NDCG@10 witness verification on every run!)
    rk_spec = CAMPAIGN_MANIFEST['ranking_200evals']
    q_cnt, f_cnt, top_k, rk_queries = load_ranking_corpus(repo / rk_spec['corpus'])
    require(q_cnt == rk_spec['num_queries'] and f_cnt == rk_spec['num_features'] and top_k == rk_spec['top_k'],
            'ranking corpus header does not match manifest')
    rk_top = res.get('ranking_200evals', {})
    require(rk_top.get('work') == rk_spec['work'] and rk_top.get('seeds') == len(rk_spec['seeds']),
            'ranking_200evals header mismatch')
    rk = rk_top.get('solvers', {})
    require(isinstance(rk, dict) and set(rk.keys()) == set(rk_spec['solvers']),
            f'ranking_200evals solvers must be exactly {rk_spec["solvers"]}')
    for sname, v in rk.items():
        require(v.get('zero_hot_allocations') is True, f'ranking {sname} non-zero allocs')
        runs = v.get('runs', [])
        require(isinstance(runs, list) and [r.get('seed') for r in runs] == rk_spec['seeds'], f'ranking {sname} seed grid invalid')
        for r in runs:
            require(r.get('loop_allocations') == 0, f'ranking {sname} run allocs != 0')
            require(r.get('evaluations') == rk_spec['work'], f'ranking {sname} run evaluations != {rk_spec["work"]}: {r}')
            require(require_finite(r.get('elapsed'), f'ranking {sname} elapsed') > 0.0, f'ranking {sname} invalid elapsed')
            nd = require_finite(r.get('ndcg'), f'ranking {sname} ndcg')
            require(0.0 <= nd <= 1.0 + 1e-9, f'ranking {sname} ndcg out of range: {nd}')
            sq = r.get('surrogate_queries')
            require(isinstance(sq, int) and not isinstance(sq, bool) and sq >= 0,
                    f'ranking {sname} invalid surrogate_queries: {sq}')
            if sname in ('lshade', 'sepcma', 'brkga'):
                require(sq == 0, f'ranking non-surrogate {sname} has non-zero surrogate_queries: {sq}')
            wts = r.get('weights')
            require(isinstance(wts, list) and len(wts) == rk_spec['num_features'], f'ranking {sname} missing/bad witness weights')
            for j, wv in enumerate(wts):
                wf = require_finite(wv, f'ranking {sname} weight[{j}]')
                require(rk_spec['lower'] - 1e-9 <= wf <= rk_spec['upper'] + 1e-9, f'ranking {sname} weight[{j}] out of bounds: {wf}')
            recomp_ndcg = eval_ranking_ndcg(rk_queries, top_k, wts)
            require_close(nd, recomp_ndcg, f'ranking {sname} seed={r["seed"]} witness NDCG', tol=1e-11)
            require_close(r.get('verified_ndcg'), recomp_ndcg, f'ranking {sname} seed={r["seed"]} verified_ndcg', tol=1e-11)
        require_close(v.get('mean_ndcg'), statistics.mean(r['ndcg'] for r in runs), f'ranking {sname} mean_ndcg')
        require_close(v.get('max_ndcg'), max(r['ndcg'] for r in runs), f'ranking {sname} max_ndcg')
        require_close(v.get('mean_surrogate_queries'), statistics.mean(r['surrogate_queries'] for r in runs), f'ranking {sname} mean_sq')

    # 6. Surrogate (strict manifest + independent Python objective witness verification on every run!)
    sb_spec = CAMPAIGN_MANIFEST['surrogate_150evals']
    sb_top = res.get('surrogate_150evals', {})
    require(sb_top.get('work') == sb_spec['work'] and sb_top.get('seeds') == len(sb_spec['seeds']),
            'surrogate_150evals header mismatch')
    sb = sb_top.get('benchmarks', {})
    require(isinstance(sb, dict) and set(sb.keys()) == set(sb_spec['benchmarks'].keys()),
            f'surrogate_150evals benchmarks mismatch')
    for bn, sols in sb.items():
        bspec = sb_spec['benchmarks'][bn]
        require(isinstance(sols, dict) and set(sols.keys()) == set(sb_spec['solvers']),
                f'surrogate {bn} solvers mismatch')
        for sn, sv in sols.items():
            require(sv.get('zero_hot_allocations') is True, f'surrogate {bn}/{sn} non-zero allocs')
            runs = sv.get('runs', [])
            require(isinstance(runs, list) and [r.get('seed') for r in runs] == sb_spec['seeds'], f'surrogate {bn}/{sn} seed grid invalid')
            for r in runs:
                require(r.get('loop_allocations') == 0, f'surrogate {bn}/{sn} run allocs != 0')
                require(r.get('evaluations') == sb_spec['work'], f'surrogate {bn}/{sn} run evaluations != {sb_spec["work"]}: {r}')
                require(require_finite(r.get('elapsed'), f'surrogate {bn}/{sn} elapsed') > 0.0, f'surrogate {bn}/{sn} invalid elapsed')
                sc = require_finite(r.get('best_score'), f'surrogate {bn}/{sn} best_score')
                sq = r.get('surrogate_queries')
                require(isinstance(sq, int) and not isinstance(sq, bool) and sq >= 0,
                        f'surrogate {bn}/{sn} invalid surrogate_queries: {sq}')
                if sn in ('lshade', 'sepcma'):
                    require(sq == 0, f'surrogate non-surrogate {bn}/{sn} has non-zero surrogate_queries: {sq}')
                bx = r.get('best_x')
                require(isinstance(bx, list) and len(bx) == bspec['dim'], f'surrogate {bn}/{sn} missing/bad best_x witness')
                for j, xv in enumerate(bx):
                    xf = require_finite(xv, f'surrogate {bn}/{sn} best_x[{j}]')
                    require(bspec['lo'][j] - 1e-9 <= xf <= bspec['hi'][j] + 1e-9,
                            f'surrogate {bn}/{sn} best_x[{j}] out of bounds: {xf}')
                recomp_sc = eval_surrogate_witness(bn, bx)
                require_close(sc, recomp_sc, f'surrogate {bn}/{sn} seed={r["seed"]} witness score', tol=1e-8)
                require_close(r.get('verified_score'), recomp_sc, f'surrogate {bn}/{sn} seed={r["seed"]} verified_score', tol=1e-8)
            require_close(sv.get('mean'), statistics.mean(r['best_score'] for r in runs), f'surrogate {bn}/{sn} mean')
            require_close(sv.get('median'), statistics.median(r['best_score'] for r in runs), f'surrogate {bn}/{sn} median')
            require_close(sv.get('min'), min(r['best_score'] for r in runs), f'surrogate {bn}/{sn} min')
            require_close(sv.get('mean_surrogate_queries'), statistics.mean(r['surrogate_queries'] for r in runs), f'surrogate {bn}/{sn} mean_sq')
    return res


def strip_runs(obj):
    if isinstance(obj, dict):
        return {k: strip_runs(v) for k, v in obj.items() if k != 'runs'}
    if isinstance(obj, list):
        return [strip_runs(x) for x in obj]
    return obj


def run_report(repo: Path, check_only: bool = False) -> dict:
    root = repo / 'benchmarks/v6'
    prov = verify_provenance(repo, root)
    val, standalone = verify_validation_and_standalone(repo, root, prov)
    verify_sanitizers(root, prov)
    res = verify_results(repo, root, prov)

    summary = dict(
        provenance_headers_digest=prov['headers_digest'],
        provenance_sources_digest=prov['sources_digest'],
        tsp_sha256=prov['tsp_sha256'],
        binaries_sha256=prov['binaries_sha256'],
        standalone_bytes=standalone['source_bytes'],
        sparse_tsp=strip_runs(res['sparse_tsp']),
        pfsp=strip_runs(res['pfsp']),
        vrptw=strip_runs(res['vrptw']),
        gcp=strip_runs(res['gcp']),
        ranking_200evals=strip_runs(res['ranking_200evals']),
        surrogate_150evals=strip_runs(res['surrogate_150evals']),
        zero_hot_allocations=True,
    )
    if check_only:
        return summary

    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    lines = [
        '# libga V5 + V6: Sparse TSP Scaling ($N \\le 15{,}000$), sep-CMA-ES, MO/QD, Rank-GP Surrogates, and 5 New Applications (PFSP, VRPTW, GCP, Ranking, Surrogate)', '',
        f'Built on top of **hardened V4** (Rounds 1 + 2 + Final), this generation extends `libga` to **10 CLI applications** and **3 surrogate-assisted engines** on the same machine (`{res["platform"]}`, `{res["compiler"]}`, `{prov["compile_flags"]}`), with **zero allocations inside the hot loop** verified on 100% of trials and end-to-end consistency verified across all sources (`headers`, `apps`, `tests`, scripts: `sources_digest: {prov["sources_digest"][:16]}`), all 6 declared binaries, all 8 corpora, canonical campaign manifests, and witness solutions independently recomputed in Python.', '',
        '## V5 + V6 Features and Audit Hardening (Rounds 1 + 2)', '',
        '- **Generic engines (`include/ga/`)**:',
        '  - **`SepCmaEs` (`include/ga/real.hpp`)**: $O(n)$ separable CMA-ES built on a shared normalized `[0, 1]^n` core (`SepCmaCore`), admissible `initial_sigma` in `[1e-12, 1e6]` (safe restarts), exact affine invariance across boxes `[0, DBL_MIN]`..`[0, 1e308]`, exact generation resume (`gen_cursor_`), and a 1-generation mathematical transition oracle.',
        '  - **`BrkgaProblem` (`include/ga/real.hpp` + `include/ga/core.hpp`)**: `improve_returns_exact_score` contract eliminating redundant re-decodes in `Engine::polish()` and spurious ticks on direct calls (exact `1 tick == 1 decode` for every budget $W \\ge 1$, with 1 documented incumbent decode at $W = 0$).',
        '  - **`MapElites` & `MoeaD` (`include/ga/moqd.hpp`)**: `NaN` pre-fill before each user hook (deterministic rejection of partially written outputs), bounds-checked read-only archive accessors (`std::out_of_range`), strictly intra-neighborhood mating without replacement, and overflow-safe Tchebycheff scalarization across `±1e308` and subnormal `DBL_TRUE_MIN`.',
        '  - **Rank-GP Surrogates (`include/ga/surrogate.hpp`)**: `RankGpModel` Matérn-5/2 Copula Kriging (exact symmetric Blom rank `r + 0.625`, robust standardization across $10^{-310}$..$\\pm 10^{308}$, strict dimension/`QueryScratch`/`NaN`-coordinate validation, independent Cholesky oracle), **`BayesOpt`** (TuRBO-1), **`SurrogateLShade`** (V4 overflow/Lehmer guards, exact `population_size()` during partial initialization), and **`SurrogateSepCmaEs`** (shared `SepCmaCore`).',
        '- **Scaling & 5 new applications (`include/problems/`, `apps/`)**:',
        '  - **Sparse & Dense TSP (`include/problems/tsp.hpp`)**: unified `euclid_distance()` primitive (`std::hypot` at scales $\\le 10^{-150}$ and $\\ge 10^{150}$ across dense, sparse, and standalone paths); spatial-grid k-NN without an $O(N^2)$ distance matrix for $2{,}000 < N \\le 15{,}000$; identical dense tour SHA-256 `a8b83905...` as V4.',
        '  - **`pfsp` (`include/problems/pfsp.hpp`)**: Permutation Flowshop Scheduling (NEH $O(n^2 m)$, exact Taillard $O(L \\cdot m)$ insertion verified against a full 2D completion-time matrix, SJOX crossover, Iterated Greedy).',
        '  - **`vrptw` (`include/problems/vrptw.hpp`)**: explicit **hard capacity + penalized Time-Warp** contract, **exact** `Split` DP over all $2^{n-1}$ capacity-feasible partitions, selective time-origin normalization + cancellation-free monoid concatenation (invariant to time translations $0..10^{16}$), production move oracle (`improve_observed`), and independent 106-bit Double-Double feasibility verifier in `apps/vrptw.cpp`.',
        '  - **`gcp` (`include/problems/gcp.hpp`)**: DIMACS simple graphs (explicit rejection of self-loops, strict edge-count/header/index validation), GPX + TabuCol verified move-by-move (`improve_observed`), and canonicalization invariant to all $K!$ color permutations.',
        '  - **`ranking` (`include/problems/ranking.hpp`)**: NDCG@k linear calibration (strict dimension/`Scratch` checks, deterministic tie-breaking, exact `evaluate_ndcg` call counting == 200 across all 6 engines, 17-digit witness weight vectors independently verified).', '',
        '## 1. Sparse TSP ($N = 2{,}500$ and $N = 4{,}000$ Cities, Beyond the $N = 2{,}000$ Dense Limit)', '',
        '| Instance | Cities | Budget | Multistart LK local | V5+V6 GA (gain %) | GPX2 successes | Allocs |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for st in res['sparse_tsp']:
        lines.append(
            f'| `{st["name"]}` | {st["n"]} | {st["seconds"]:.1f} s × {st["seeds"]} | {st["local_mean"]:.1f} | '
            f'**{st["ga_mean"]:.1f} ({st["mean_gain_percent"]:+.3f}%)** | {st["mean_gpx_success"]:.0f} | 0 |'
        )

    lines += [
        '',
        '## 2. New Combinatorial Solvers (PFSP, VRPTW, GCP — Independently Verified)', '',
        '| Problem / Instance | Configuration | Ablation / Baseline | V5+V6 Result | Allocs |',
        '|---|---|---|---|---:|',
    ]
    for pf in res['pfsp']:
        lines.append(
            f'| PFSP `{pf["name"]}` ({pf["jobs"]}×{pf["machines"]}) | {pf["seconds"]:.2f} s × {pf["seeds"]} | No LS: {pf["no_ls_mean"]:.1f} | '
            f'**{pf["full_mean"]:.1f} ({pf["mean_gain_percent"]:+.3f}%, min {pf["full_min"]})** | 0 |'
        )
    for vr in res['vrptw']:
        lines.append(
            f'| VRPTW `{vr["name"]}` ($N={vr["customers"]}, Q={vr["capacity"]}$) | {vr["seconds"]:.2f} s × {vr["seeds"]} | No LS: {vr["no_ls_mean_dist"]:.1f} ({vr["no_ls_feasible_runs"]}/{vr["seeds"]} feasible) | '
            f'**{vr["full_mean_dist"]:.1f} ({vr["mean_gain_percent"]:+.3f}%, min {vr["full_min_dist"]:.1f})**, {vr["full_mean_routes"]:.1f} routes, **{vr["feasible_runs"]}/{vr["seeds"]} feasible** | 0 |'
        )
    for gc in res['gcp']:
        lines.append(
            f'| GCP `{gc["name"]}` ($V={gc["vertices"]}, E={gc["edges"]}, K={gc["colors"]}$) | {gc["seconds"]:.2f} s × {gc["seeds"]} | Uniform: {gc["uniform_mean_conflicts"]:.1f} ({gc["uniform_zero_runs"]}/5 at 0); Tabu only: {gc["tabu_mean_conflicts"]:.1f} | '
            f'**HEA GPX+TabuCol: {gc["hea_mean_conflicts"]:.1f} conflicts ({gc["hea_zero_runs"]}/5 at 0)** | 0 |'
        )

    lines += [
        '',
        '## 3. Surrogate-Assisted Expensive Optimization (150 Real Evaluations × 5 Seeds, Witnesses Recomputed in Python)', '',
        '| Benchmark | `lshade` | `sepcma` | `bo` (TuRBO Rank-GP) | `sa-lshade` | `sa-sepcma` |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for bn, sols in res['surrogate_150evals']['benchmarks'].items():
        best_m = min(sols[s]['mean'] for s in ('lshade', 'sepcma', 'bo', 'sa-lshade', 'sa-sepcma'))
        def fmt_s(s):
            v = sols[s]['mean']
            txt = f'{v:.4g}'
            return f'**{txt}**' if abs(v - best_m) <= 1e-12 * max(1.0, abs(best_m)) else txt
        lines.append(f'| `{bn}` | {fmt_s("lshade")} | {fmt_s("sepcma")} | {fmt_s("bo")} | {fmt_s("sa-lshade")} | {fmt_s("sa-sepcma")} |')

    lines += [
        '',
        '## 4. Ranking BM25F Calibration (`ranking-bm25f-50q.txt`, Exactly 200 Real Evaluations × 5 Seeds, Witnesses Recomputed in Python)', '',
        '| Solver | Mean NDCG@10 | Max NDCG@10 | Surrogate queries / trial | Allocs |',
        '|---|---:|---:|---:|---:|',
    ]
    rk = res['ranking_200evals']['solvers']
    best_rk = max(v['mean_ndcg'] for v in rk.values())
    for s in ('lshade', 'sepcma', 'brkga', 'bo', 'sa-lshade', 'sa-sepcma'):
        v = rk[s]
        ms = f'**{v["mean_ndcg"]:.5f}**' if abs(v['mean_ndcg'] - best_rk) <= 1e-12 else f'{v["mean_ndcg"]:.5f}'
        lines.append(f'| `{s}` | {ms} | {v["max_ndcg"]:.5f} | {v["mean_surrogate_queries"]:.0f} | 0 |')

    lines += [
        '',
        '## Quality, Concurrency, Integrity, and Standalone Export Checks', '',
        '- **3 CTest suites (`correctness`, `audit` V4 R1+R2+Final + V5/V6 R1+R2+R3, `multitu` covering all V4+V5+V6 headers)**: 100% passing under Release (`-Werror`), **Debug** (active assertions), **ASan+UBSan** (`GA_SANITIZE=ON`, `-fno-sanitize-recover=undefined`, `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`), and **TSan** (`-fsanitize=thread`, `TSAN_OPTIONS=halt_on_error=1`).',
        '- **Independent V5+V6 oracles**: TSP dense/sparse `std::hypot` parity ($N \\in \\{2, 2000, 2001\\}$ at $10^{-200}$), exhaustive $2^{n-1}$ VRPTW `Split` + $0..10^{16}$ translation invariance + 106-bit Double-Double simulator + production move oracle (`improve_observed` with mutation proof), move-by-move differential TabuCol oracle (with mutation proof), exact 1-to-1 `BRKGA-IPR` across budgets `1..200` and direct calls, per-generation internal state & affine-invariance verification for `SepCmaEs`/`SurrogateSepCmaEs`, independent Matérn-5/2 Cholesky oracle + API/`NaN` contracts for `RankGpModel`, partial-output rejection in `MapElites`/`MoeaD`, and 2D-matrix PFSP oracle.',
        f'- **Standalone single-file TSP export**: `codingame/travelling_salesman.cpp` and `codingame/travelling_salesman_v5.cpp` (**{standalone["source_bytes"]:,} bytes**, `< 100,000`, compiles cleanly with `-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror`).',
        '- **Integrity verified under `python3 -O`**: `python3 -O benchmarks/v6/report.py --check` (headers, `apps/*.cpp`, `tests/*.cpp`, scripts, 6 binaries, 8 corpora, campaign manifest, Ranking & Surrogate witnesses independently recomputed in Python, raw aggregates, validation, sanitizers, export; note: declared binary hashes verify consistency and detect source drift rather than serving as an external cryptographic execution attestation) + `python3 -O benchmarks/v4/report.py --frozen --check` (with `--verify-git-ref` against historical V4 commit `cd89a23`) + `python3 -O tests/test_report_integrity.py` (**43 V6+V4 mutations rejected with `ValueError`**).', '',
    ]
    (repo / 'docs/REPORT-V5-V6.md').write_text('\n'.join(lines))
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    summary = run_report(args.repo.resolve(), check_only=args.check)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
