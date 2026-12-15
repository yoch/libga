#!/usr/bin/env python3
"""Verify V5+V6 provenance/integrity (headers, 6 binaries, corpora, raw per-run recomputation) and generate docs/RAPPORT-V5-V6.md + benchmarks/v6/summary.json.

All checks raise ValueError explicitly (never Python `assert`), so `python3 -O` enforces 100% of checks.
"""
from pathlib import Path
import argparse, hashlib, json, math, statistics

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
EXPECTED_SPARSE_TSP = ('sparse-uniform-2500', 'sparse-uniform-4000')
EXPECTED_PFSP = ('pfsp-50x10', 'pfsp-100x10')
EXPECTED_VRPTW = ('vrptw-solomon50', 'vrptw-solomon100')
EXPECTED_GCP = ('gcp-120-k10', 'gcp-dsjc140-k18')
EXPECTED_RANKING_SOLVERS = ('lshade', 'sepcma', 'brkga', 'bo', 'sa-lshade', 'sa-sepcma')
EXPECTED_SURROGATE_BENCHMARKS = ('hartmann6', 'oscillator8', 'ackley10', 'rosenbrock10')
EXPECTED_SURROGATE_SOLVERS = ('bo', 'sa-lshade', 'sa-sepcma', 'lshade', 'sepcma')


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def require_finite(val, label: str) -> float:
    require(isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)), f'non-finite {label}: {val}')
    return float(val)


def require_close(a: float, b: float, label: str, tol: float = 1e-9) -> None:
    fa = require_finite(a, f'{label} (reported)')
    fb = require_finite(b, f'{label} (recomputed)')
    require(abs(fa - fb) <= tol * max(1.0, abs(fb)), f'{label} mismatch: reported {fa} != recomputed {fb}')


def sha256_file(path: Path) -> str:
    require(path.is_file(), f'missing required file: {path}')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_provenance(repo: Path, root: Path) -> dict:
    prov_path = root / 'provenance.json'
    require(prov_path.is_file(), f'missing provenance file: {prov_path}')
    prov = json.loads(prov_path.read_text())
    for key in ('tsp_sha256', 'binaries_sha256', 'corpus_sha256', 'standalone_sha256', 'headers_digest', 'headers_sha256'):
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

    disk_headers = sorted((repo / 'include').rglob('*.hpp'))
    disk_map = {str(h.relative_to(repo)): sha256_file(h) for h in disk_headers}
    require(disk_map == prov['headers_sha256'], 'header SHA-256 mismatch between include/ on disk and benchmarks/v6/provenance.json')
    expected_digest = hashlib.sha256(json.dumps(disk_map, sort_keys=True).encode()).hexdigest()
    require(prov['headers_digest'] == expected_digest, 'provenance headers_digest mismatch')
    return prov


def verify_validation_and_standalone(repo: Path, root: Path, prov: dict) -> tuple[dict, dict]:
    val = json.loads((root / 'validation.json').read_text())
    require(val.get('binary_sha256') == prov['tsp_sha256'], 'validation.json binary_sha256 != provenance tsp_sha256')
    require(val.get('standalone_sha256') == prov['standalone_sha256'], 'validation.json standalone_sha256 != provenance')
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
    require(f'tsp_sha256: {prov["tsp_sha256"]}' in san, 'sanitizers.txt stale or missing tsp_sha256')
    asan_marker = '=== ASAN+UBSAN (GA_SANITIZE=ON) ==='
    tsan_marker = '=== TSAN (-fsanitize=thread) ==='
    require(asan_marker in san and tsan_marker in san, 'sanitizers.txt missing ASAN+UBSAN or TSAN section')
    asan_sec = san.split(asan_marker, 1)[1].split(tsan_marker, 1)[0]
    tsan_sec = san.split(tsan_marker, 1)[1]
    for label, sec in (('ASAN+UBSAN', asan_sec), ('TSAN', tsan_sec)):
        require('100% tests passed out of 3' in sec, f'{label} did not pass 3/3 ctest suites')
        for name in ('correctness', 'audit', 'multitu'):
            require(name in sec and 'Passed' in sec, f'{label} missing passing {name} suite')
    return san


def verify_results(root: Path, prov: dict) -> dict:
    res = json.loads((root / 'results.json').read_text())
    require(isinstance(res.get('platform'), str) and bool(res['platform']), 'results.json missing platform')
    require(isinstance(res.get('compiler'), str) and bool(res['compiler']), 'results.json missing compiler')

    res_bins = res.get('binaries', {})
    require(isinstance(res_bins, dict) and set(res_bins.keys()) == set(EXPECTED_BINARIES),
            f'results.json binaries must contain exactly {EXPECTED_BINARIES}')
    for bname in EXPECTED_BINARIES:
        require(res_bins.get(bname) == prov['binaries_sha256'][bname],
                f'results.json {bname} SHA != provenance')

    res_corp = res.get('corpus_sha256', {})
    require(res_corp == prov['corpus_sha256'], 'results.json corpus_sha256 != provenance')

    # 1. Sparse TSP (exact instances, exact seed grid 701..703, recomputed means & gains)
    sp_list = res.get('sparse_tsp', [])
    require(isinstance(sp_list, list) and [x.get('name') for x in sp_list] == list(EXPECTED_SPARSE_TSP),
            f'sparse_tsp instances mismatch: {[x.get("name") for x in sp_list] if isinstance(sp_list, list) else sp_list}')
    for x in sp_list:
        require(x.get('zero_hot_allocations') is True and x.get('sparse') is True, f'sparse_tsp flags invalid: {x}')
        require(isinstance(x.get('n'), int) and not isinstance(x.get('n'), bool) and x['n'] > 2000, f'sparse_tsp invalid n: {x}')
        require(require_finite(x.get('seconds'), f'sparse {x["name"]} seconds') > 0.0, f'sparse_tsp invalid seconds: {x}')
        runs = x.get('runs', [])
        require(isinstance(runs, list) and [r.get('seed') for r in runs] == [701, 702, 703], f'sparse_tsp seed grid invalid: {x["name"]}')
        require(x.get('seeds') == len(runs), f'sparse_tsp seeds count mismatch: {x["name"]}')
        for r in runs:
            require(r.get('loop_allocations') == 0 and r.get('sparse') is True, f'sparse_tsp run invalid: {r}')
            gl = require_finite(r.get('ga_length'), 'sparse ga_length')
            ll = require_finite(r.get('local_length'), 'sparse local_length')
            require(gl > 0.0 and ll > 0.0, f'sparse_tsp non-positive length: {r}')
            require_close(r.get('gain_percent'), 100.0 * (1.0 - gl / ll), f'sparse {x["name"]} run gain')
            require_finite(r.get('gpx_success'), 'sparse gpx_success')
        require_close(x.get('local_mean'), statistics.mean(r['local_length'] for r in runs), f'sparse {x["name"]} local_mean')
        require_close(x.get('ga_mean'), statistics.mean(r['ga_length'] for r in runs), f'sparse {x["name"]} ga_mean')
        require_close(x.get('mean_gain_percent'), statistics.mean(r['gain_percent'] for r in runs), f'sparse {x["name"]} mean_gain')
        require_close(x.get('mean_gpx_success'), statistics.mean(r['gpx_success'] for r in runs), f'sparse {x["name"]} mean_gpx')

    # 2. PFSP (exact instances, seed grid 201..205, recomputed aggregates)
    pf_list = res.get('pfsp', [])
    require(isinstance(pf_list, list) and [x.get('name') for x in pf_list] == list(EXPECTED_PFSP),
            f'pfsp instances mismatch')
    for x in pf_list:
        require(x.get('zero_hot_allocations') is True, f'pfsp non-zero allocs: {x}')
        require(isinstance(x.get('jobs'), int) and not isinstance(x.get('jobs'), bool) and x['jobs'] > 0, f'pfsp invalid jobs: {x}')
        require(isinstance(x.get('machines'), int) and not isinstance(x.get('machines'), bool) and x['machines'] > 0, f'pfsp invalid machines: {x}')
        require(require_finite(x.get('seconds'), f'pfsp {x["name"]} seconds') > 0.0, f'pfsp invalid seconds: {x}')
        runs = x.get('runs', [])
        require(isinstance(runs, list) and [r.get('seed') for r in runs] == list(range(201, 206)), f'pfsp seed grid invalid: {x["name"]}')
        require(x.get('seeds') == len(runs), f'pfsp seeds count mismatch: {x["name"]}')
        for r in runs:
            require(r.get('loop_allocations') == 0, f'pfsp run allocs != 0: {r}')
            cf = r.get('full_makespan'); cn = r.get('no_ls_makespan')
            require(isinstance(cf, int) and not isinstance(cf, bool) and cf > 0, f'pfsp invalid full_makespan: {r}')
            require(isinstance(cn, int) and not isinstance(cn, bool) and cn > 0, f'pfsp invalid no_ls_makespan: {r}')
            require_close(r.get('gain_percent'), 100.0 * (1.0 - cf / cn), f'pfsp {x["name"]} run gain')
        require_close(x.get('full_mean'), statistics.mean(r['full_makespan'] for r in runs), f'pfsp {x["name"]} full_mean')
        require(x.get('full_min') == min(r['full_makespan'] for r in runs), f'pfsp {x["name"]} full_min mismatch')
        require_close(x.get('no_ls_mean'), statistics.mean(r['no_ls_makespan'] for r in runs), f'pfsp {x["name"]} no_ls_mean')
        require_close(x.get('mean_gain_percent'), statistics.mean(r['gain_percent'] for r in runs), f'pfsp {x["name"]} mean_gain')

    # 3. VRPTW (exact instances, seed grid 301..305, recomputed aggregates & feasible count)
    vr_list = res.get('vrptw', [])
    require(isinstance(vr_list, list) and [x.get('name') for x in vr_list] == list(EXPECTED_VRPTW),
            f'vrptw instances mismatch')
    for x in vr_list:
        require(x.get('zero_hot_allocations') is True, f'vrptw non-zero allocs: {x}')
        require(isinstance(x.get('customers'), int) and not isinstance(x.get('customers'), bool) and x['customers'] > 0, f'vrptw invalid customers: {x}')
        require(isinstance(x.get('capacity'), int) and not isinstance(x.get('capacity'), bool) and x['capacity'] > 0, f'vrptw invalid capacity: {x}')
        require(require_finite(x.get('seconds'), f'vrptw {x["name"]} seconds') > 0.0, f'vrptw invalid seconds: {x}')
        runs = x.get('runs', [])
        require(isinstance(runs, list) and [r.get('seed') for r in runs] == list(range(301, 306)), f'vrptw seed grid invalid: {x["name"]}')
        require(x.get('seeds') == len(runs), f'vrptw seeds count mismatch: {x["name"]}')
        for r in runs:
            require(r.get('loop_allocations') == 0, f'vrptw run allocs != 0: {r}')
            fd = require_finite(r.get('full_dist'), 'vrptw full_dist')
            nd = require_finite(r.get('no_ls_dist'), 'vrptw no_ls_dist')
            tw = require_finite(r.get('full_tw'), 'vrptw full_tw')
            ntw = require_finite(r.get('no_ls_tw'), 'vrptw no_ls_tw')
            require(isinstance(r.get('full_routes'), int) and not isinstance(r.get('full_routes'), bool) and r['full_routes'] > 0, f'vrptw invalid full_routes: {r}')
            require(fd > 0.0 and nd > 0.0 and tw >= 0.0 and ntw >= 0.0, f'vrptw run invalid values: {r}')
            require(isinstance(r.get('feasible'), bool) and r['feasible'] == (tw <= 1e-9), f'vrptw feasible flag mismatch: {r}')
            require_close(r.get('gain_percent'), 100.0 * (1.0 - fd / nd), f'vrptw {x["name"]} run gain')
        require_close(x.get('full_mean_dist'), statistics.mean(r['full_dist'] for r in runs), f'vrptw {x["name"]} full_mean_dist')
        require_close(x.get('full_min_dist'), min(r['full_dist'] for r in runs), f'vrptw {x["name"]} full_min_dist')
        require_close(x.get('full_mean_routes'), statistics.mean(r['full_routes'] for r in runs), f'vrptw {x["name"]} full_mean_routes')
        require(x.get('feasible_runs') == sum(1 for r in runs if r['feasible']), f'vrptw {x["name"]} feasible_runs mismatch')
        require_close(x.get('no_ls_mean_dist'), statistics.mean(r['no_ls_dist'] for r in runs), f'vrptw {x["name"]} no_ls_mean_dist')
        require_close(x.get('mean_gain_percent'), statistics.mean(r['gain_percent'] for r in runs), f'vrptw {x["name"]} mean_gain')

    # 4. GCP (exact instances, seed grid 401..405, recomputed conflicts & zero-run counts)
    gc_list = res.get('gcp', [])
    require(isinstance(gc_list, list) and [x.get('name') for x in gc_list] == list(EXPECTED_GCP),
            f'gcp instances mismatch')
    for x in gc_list:
        require(x.get('zero_hot_allocations') is True, f'gcp non-zero allocs: {x}')
        for mk in ('vertices', 'edges', 'colors'):
            require(isinstance(x.get(mk), int) and not isinstance(x.get(mk), bool) and x[mk] > 0, f'gcp invalid {mk}: {x}')
        require(require_finite(x.get('seconds'), f'gcp {x["name"]} seconds') > 0.0, f'gcp invalid seconds: {x}')
        runs = x.get('runs', [])
        require(isinstance(runs, list) and [r.get('seed') for r in runs] == list(range(401, 406)), f'gcp seed grid invalid: {x["name"]}')
        require(x.get('seeds') == len(runs), f'gcp seeds count mismatch: {x["name"]}')
        for r in runs:
            require(r.get('loop_allocations') == 0, f'gcp run allocs != 0: {r}')
            for ck in ('hea_conflicts', 'uniform_conflicts', 'tabu_conflicts'):
                cv = r.get(ck)
                require(isinstance(cv, int) and not isinstance(cv, bool) and cv >= 0, f'gcp invalid {ck}: {r}')
        for pref, ck in (('hea', 'hea_conflicts'), ('uniform', 'uniform_conflicts'), ('tabu', 'tabu_conflicts')):
            require_close(x.get(f'{pref}_mean_conflicts'), statistics.mean(r[ck] for r in runs), f'gcp {x["name"]} {pref}_mean')
            require(f'{pref}_zero_runs' in x and isinstance(x[f'{pref}_zero_runs'], int) and not isinstance(x[f'{pref}_zero_runs'], bool),
                    f'gcp {x["name"]} missing/invalid {pref}_zero_runs')
            require(x[f'{pref}_zero_runs'] == sum(1 for r in runs if r[ck] == 0), f'gcp {x["name"]} {pref}_zero_runs mismatch')

    # 5. Ranking (exact 6 solvers, exact 200 real evaluations per run, seed grid 501..505)
    rk_top = res.get('ranking_200evals', {})
    require(rk_top.get('work') == 200 and rk_top.get('seeds') == 5, 'ranking_200evals header mismatch')
    rk = rk_top.get('solvers', {})
    require(isinstance(rk, dict) and set(rk.keys()) == set(EXPECTED_RANKING_SOLVERS),
            f'ranking_200evals solvers must be exactly {EXPECTED_RANKING_SOLVERS}')
    for sname, v in rk.items():
        require(v.get('zero_hot_allocations') is True, f'ranking {sname} non-zero allocs')
        runs = v.get('runs', [])
        require(isinstance(runs, list) and [r.get('seed') for r in runs] == list(range(501, 506)), f'ranking {sname} seed grid invalid')
        for r in runs:
            require(r.get('loop_allocations') == 0, f'ranking {sname} run allocs != 0')
            require(r.get('evaluations') == 200, f'ranking {sname} run evaluations != 200: {r}')
            nd = require_finite(r.get('ndcg'), f'ranking {sname} ndcg')
            require(0.0 <= nd <= 1.0 + 1e-9, f'ranking {sname} ndcg out of range: {nd}')
            require_finite(r.get('surrogate_queries'), f'ranking {sname} surrogate_queries')
        require_close(v.get('mean_ndcg'), statistics.mean(r['ndcg'] for r in runs), f'ranking {sname} mean_ndcg')
        require_close(v.get('max_ndcg'), max(r['ndcg'] for r in runs), f'ranking {sname} max_ndcg')
        require_close(v.get('mean_surrogate_queries'), statistics.mean(r['surrogate_queries'] for r in runs), f'ranking {sname} mean_sq')

    # 6. Surrogate (exact 4 benchmarks x 5 solvers, exact 150 real evaluations per run, seed grid 601..605)
    sb_top = res.get('surrogate_150evals', {})
    require(sb_top.get('work') == 150 and sb_top.get('seeds') == 5, 'surrogate_150evals header mismatch')
    sb = sb_top.get('benchmarks', {})
    require(isinstance(sb, dict) and set(sb.keys()) == set(EXPECTED_SURROGATE_BENCHMARKS),
            f'surrogate_150evals benchmarks must be exactly {EXPECTED_SURROGATE_BENCHMARKS}')
    for bn, sols in sb.items():
        require(isinstance(sols, dict) and set(sols.keys()) == set(EXPECTED_SURROGATE_SOLVERS),
                f'surrogate {bn} solvers must be exactly {EXPECTED_SURROGATE_SOLVERS}')
        for sn, sv in sols.items():
            require(sv.get('zero_hot_allocations') is True, f'surrogate {bn}/{sn} non-zero allocs')
            runs = sv.get('runs', [])
            require(isinstance(runs, list) and [r.get('seed') for r in runs] == list(range(601, 606)), f'surrogate {bn}/{sn} seed grid invalid')
            for r in runs:
                require(r.get('loop_allocations') == 0, f'surrogate {bn}/{sn} run allocs != 0')
                require(r.get('evaluations') == 150, f'surrogate {bn}/{sn} run evaluations != 150: {r}')
                require_finite(r.get('best_score'), f'surrogate {bn}/{sn} best_score')
                require_finite(r.get('surrogate_queries'), f'surrogate {bn}/{sn} surrogate_queries')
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
    res = verify_results(root, prov)

    summary = dict(
        provenance_headers_digest=prov['headers_digest'],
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
        '# libga V5 + V6 : Passage à l’échelle TSP sparse ($N \\le 15\\,000$), sep-CMA-ES, MO/QD, Surrogates Rank-GP et 5 nouvelles applications (PFSP, VRPTW, GCP, Ranking, Surrogate)', '',
        f'Empilée sur la **V4 durcie** (Rounds 1 + 2 + Final), cette génération étend `libga` à **10 applications CLI** et **3 moteurs sur-modélisés** sur la même machine (`{res["platform"]}`, `{res["compiler"]}`), avec **0 allocation dans la boucle chaude** vérifiée sur 100 % des essais et provenance vérifiée sur l’ensemble des en-têtes, des 6 binaires benchmarkés, des corpus et des essais bruts (`headers_digest: {prov["headers_digest"][:16]}`).', '',
        '## Nouveautés V5 + V6 et durcissement d’audit', '',
        '- **Moteurs génériques (`include/ga/`)** :',
        '  - **`SepCmaEs` (`include/ga/real.hpp`)** : CMA-ES séparable en $O(n)$ mémoire/candidat avec reprise exacte en milieu de génération (`gen_cursor_`, invariant bit-pour-bit au découpage de budgets), normalisation sans écrasement sur petites boîtes (`[0, 1e-15]`), oracle de transition de génération vérifié et `has_best()`.',
        '  - **`MapElites` & `MoeaD` (`include/ga/moqd.hpp`)** : Quality-Diversity en grille comportementale (`has_best_`, accesseurs lecture seule de l’archive, durabilité sur descripteur `NaN`) et décomposition Tchebycheff MOEA/D-DE (mating strictement intra-voisinage sans remise, Tchebycheff anti-débordement $\\pm 10^{308}$, durabilité anti-NaN ; chunk-invariant avec hooks atomiques).',
        '  - **Surrogates Rank-GP (`include/ga/surrogate.hpp`)** : `RankGpModel` Matérn-5/2 Copula Kriging (Blom symétrique exact `r + 0.625`, invariance monotone exacte, mode `standardized` sûr des subnormaux $10^{-310}$ jusqu’à $\\pm 10^{308}$, prédiction `const` thread-safe via `QueryScratch`, oracle Cholesky indépendant), **`BayesOpt`** (TuRBO/DYCORS), **`SurrogateLShade`** (reprise de génération, gardes anti-débordement/Lehmer, `population_size()` exact en initialisation partielle, chunk-invariant avec horizon explicite `lpsr_evaluations > 0`) et **`SurrogateSepCmaEs`** (pool sauvegardé + reprise chunk-invariante).',
        '- **Passage à l’échelle & 5 nouvelles applications (`include/problems/`, `apps/`)** :',
        '  - **TSP Sparse (`include/problems/tsp.hpp`)** : grille spatiale exacte ($O(N \\cdot k)$ attendu sur distributions régulières, quadratique au pire cas dégénéré ; `hypot` aux échelles $\\le 10^{-150}$) sans matrice $O(N^2)$ au-delà de $N = 2\\,000$ jusqu’à $N = 15\\,000$ villes (même SHA-256 dense `a8b83905...` sur `--seed 611 --work 10000000`).',
        '  - **`pfsp` (`include/problems/pfsp.hpp`)** : Flowshop de permutation (NEH $O(n^2 m)$, accélération exacte de Taillard $O(L \\cdot m)$, SJOX, Iterated Greedy).',
        '  - **`vrptw` (`include/problems/vrptw.hpp`)** : Routage à fenêtres temporelles — contrat explicite : **capacité dure (`load <= capacity`) + Time-Warp pénalisé (`dist + tw_penalty * tw`)**, `Split` DP **exact** sur les $2^{n-1}$ partitions capacité-faisables, monoïde associatif de Vidal $O(1)$, domaine numérique borné ($\\le 10^{100}$) avec garde de reconstruction, statut `feasible` explicite en sortie JSON.',
        '  - **`gcp` (`include/problems/gcp.hpp`)** : Coloration de graphes simples DIMACS (rejet explicite des self-loops, vérification stricte du nombre d’arêtes $E$, GPX de Galinier & Hao, TabuCol à delta $O(1)$ / balayage $O(N \\cdot K)$ / mise à jour $O(\\deg(v))$, canonicalisation/hachage invariant aux $K!$ permutations).',
        '  - **`ranking` (`include/problems/ranking.hpp`)** : Calibration linéaire sur métrique discontinue NDCG@k (tie-break déterministe par indice, requêtes à IDCG nul exclues) avec **comptage exact des évaluations réelles `evaluate_ndcg`** sur les 6 moteurs y compris `brkga` (réserve de tick IPR/polish).', '',
        '## 1. TSP Sparse ($N = 2\\,500$ et $N = 4\\,000$ villes, au-delà de la limite dense $N = 2\\,000$)', '',
        '| Instance | Villes | Budget | Local LK seul | GA V5+V6 (gain %) | Succès GPX2 | Allocs |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for st in res['sparse_tsp']:
        lines.append(
            f'| `{st["name"]}` | {st["n"]} | {st["seconds"]:.1f} s × {st["seeds"]} | {st["local_mean"]:.1f} | '
            f'**{st["ga_mean"]:.1f} ({st["mean_gain_percent"]:+.3f} %)** | {st["mean_gpx_success"]:.0f} | 0 |'
        )

    lines += [
        '',
        '## 2. Nouveaux solveurs combinatoires (PFSP, VRPTW, GCP — vérifiés indépendamment)', '',
        '| Problème / Instance | Configuration | Ablation / Référence | Résultat V5+V6 | Allocs |',
        '|---|---|---|---|---:|',
    ]
    for pf in res['pfsp']:
        lines.append(
            f'| PFSP `{pf["name"]}` ({pf["jobs"]}×{pf["machines"]}) | {pf["seconds"]:.2f} s × {pf["seeds"]} | Sans LS : {pf["no_ls_mean"]:.1f} | '
            f'**{pf["full_mean"]:.1f} ({pf["mean_gain_percent"]:+.3f} %, min {pf["full_min"]})** | 0 |'
        )
    for vr in res['vrptw']:
        lines.append(
            f'| VRPTW `{vr["name"]}` ($N={vr["customers"]}, Q={vr["capacity"]}$) | {vr["seconds"]:.2f} s × {vr["seeds"]} | Sans LS : {vr["no_ls_mean_dist"]:.1f} | '
            f'**{vr["full_mean_dist"]:.1f} ({vr["mean_gain_percent"]:+.3f} %, min {vr["full_min_dist"]:.1f})**, {vr["full_mean_routes"]:.1f} routes, **{vr["feasible_runs"]}/{vr["seeds"]} faisables** | 0 |'
        )
    for gc in res['gcp']:
        lines.append(
            f'| GCP `{gc["name"]}` ($V={gc["vertices"]}, E={gc["edges"]}, K={gc["colors"]}$) | {gc["seconds"]:.2f} s × {gc["seeds"]} | Uniforme : {gc["uniform_mean_conflicts"]:.1f} ({gc["uniform_zero_runs"]}/5 à 0) ; Tabu seul : {gc["tabu_mean_conflicts"]:.1f} | '
            f'**HEA GPX+TabuCol : {gc["hea_mean_conflicts"]:.1f} conflits ({gc["hea_zero_runs"]}/5 à 0)** | 0 |'
        )

    lines += [
        '',
        '## 3. Optimisation coûteuse sur-modélisée (150 évaluations réelles × 5 graines, minimisation)', '',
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
        '## 4. Calibration Ranking BM25F (`ranking-bm25f-50q.txt`, exactement 200 évaluations réelles × 5 graines)', '',
        '| Solveur | NDCG@10 moyen | NDCG@10 max | Requêtes surrogate / essai | Allocs |',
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
        '## Contrôles qualité, concurrence, intégrité et export CodinGame', '',
        '- **3 suites CTest (`correctness`, `audit` V4 R1+R2+Final + V5/V6 R1+R2, `multitu` couvrant tous les en-têtes V4+V5+V6)** : 100 % passées en Release (`-Werror`), **Debug** (assertions actives), **ASan+UBSan** (`GA_SANITIZE=ON`, `-fno-sanitize-recover=undefined`, `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`) et **TSan** (`-fsanitize=thread`, `TSAN_OPTIONS=halt_on_error=1`).',
        '- **Oracles indépendants V5+V6** : oracle `Split` VRPTW par énumération exhaustive $2^{n-1}$ + domaine borné, oracle mathématique Matérn-5/2 Cholesky / EI / LCB + Blom symétrique + subnormaux $10^{-310}$ et $\\pm 10^{308}$ pour `RankGpModel`, invariance affine `[0, 1e-15]` et oracle de transition 1 génération pour `SepCmaEs`, invariance au découpage (`SepCmaEs`, `SurrogateLShade` avec `lpsr_evaluations > 0`, `SurrogateSepCmaEs`, `MoeaD`), mating strict intra-voisinage `MoeaD`, durabilité descripteur `NaN` `MapElites`, comptage exact des décodages `BRKGA-IPR`, oracle k-NN `std::hypot` sur TSP sparse (dont échelle $10^{-200}$ et colinéaire), oracle matrice 2D PFSP, rejet self-loops/dépassements GCP, oracle NDCG@k Ranking.',
        f'- **Export CodinGame** : `codingame/travelling_salesman.cpp` et `codingame/travelling_salesman_v5.cpp` (**{standalone["source_bytes"]:,} octets**, `< 100 000`, compilation `-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror` sans diagnostic).',
        '- **Intégrité vérifiée sous `python3 -O`** : `python3 -O benchmarks/v6/report.py --check` (en-têtes, 6 binaires, 8 corpus, recalcul de tous les agrégats depuis les essais bruts, validation, sanitizers, export) + `python3 -O benchmarks/v4/report.py --frozen --check` (snapshot historique V4 préservé) + `python3 -O tests/test_report_integrity.py` (28 mutations V6+V4 rejetées par `ValueError`).', '',
    ]
    (repo / 'docs/RAPPORT-V5-V6.md').write_text('\n'.join(lines))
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
