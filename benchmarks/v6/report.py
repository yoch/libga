#!/usr/bin/env python3
"""Verify V5+V6 provenance/integrity and generate docs/RAPPORT-V5-V6.md + benchmarks/v6/summary.json.

All checks raise ValueError explicitly (never Python `assert`), so `python3 -O` enforces 100% of checks.
"""
from pathlib import Path
import argparse, hashlib, json


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def sha256_file(path: Path) -> str:
    require(path.is_file(), f'missing required file: {path}')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_provenance(repo: Path, root: Path) -> dict:
    prov_path = root / 'provenance.json'
    require(prov_path.is_file(), f'missing provenance file: {prov_path}')
    prov = json.loads(prov_path.read_text())
    for key in ('tsp_sha256', 'standalone_sha256', 'headers_digest', 'headers_sha256'):
        require(key in prov and bool(prov[key]), f'provenance missing key: {key}')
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
    require(res.get('binaries', {}).get('tsp') == prov['tsp_sha256'], 'results.json tsp SHA != provenance')
    require(len(res.get('sparse_tsp', [])) >= 2, 'missing sparse_tsp results')
    for x in res['sparse_tsp']:
        require(x.get('zero_hot_allocations') is True and x.get('sparse') is True, f'sparse_tsp check failed: {x}')
    require(len(res.get('pfsp', [])) >= 2, 'missing pfsp results')
    for x in res['pfsp']:
        require(x.get('zero_hot_allocations') is True, f'pfsp non-zero allocs: {x}')
    require(len(res.get('vrptw', [])) >= 2, 'missing vrptw results')
    for x in res['vrptw']:
        require(x.get('zero_hot_allocations') is True, f'vrptw non-zero allocs: {x}')
    require(len(res.get('gcp', [])) >= 2, 'missing gcp results')
    for x in res['gcp']:
        require(x.get('zero_hot_allocations') is True, f'gcp non-zero allocs: {x}')
    rk = res.get('ranking_200evals', {}).get('solvers', {})
    require(len(rk) == 6, 'ranking_200evals must contain all 6 solvers')
    for k, v in rk.items():
        require(v.get('zero_hot_allocations') is True and 0.0 <= v['mean_ndcg'] <= 1.0 + 1e-9, f'ranking {k} invalid')
    sb = res.get('surrogate_150evals', {}).get('benchmarks', {})
    require(len(sb) == 4, 'surrogate_150evals must contain 4 benchmarks')
    for bn, sols in sb.items():
        require(len(sols) == 5, f'surrogate {bn} must contain 5 solvers')
        for sn, sv in sols.items():
            require(sv.get('zero_hot_allocations') is True, f'surrogate {bn}/{sn} non-zero allocs')
    return res


def run_report(repo: Path, check_only: bool = False) -> dict:
    root = repo / 'benchmarks/v6'
    prov = verify_provenance(repo, root)
    val, standalone = verify_validation_and_standalone(repo, root, prov)
    verify_sanitizers(root, prov)
    res = verify_results(root, prov)

    summary = dict(
        provenance_headers_digest=prov['headers_digest'],
        tsp_sha256=prov['tsp_sha256'],
        standalone_bytes=standalone['source_bytes'],
        sparse_tsp=res['sparse_tsp'],
        pfsp=res['pfsp'],
        vrptw=res['vrptw'],
        gcp=res['gcp'],
        ranking_200evals=res['ranking_200evals'],
        surrogate_150evals=res['surrogate_150evals'],
        zero_hot_allocations=True,
    )
    if check_only:
        return summary

    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    lines = [
        '# libga V5 + V6 : Passage à l’échelle TSP sparse ($N \\le 15\\,000$), sep-CMA-ES, MO/QD, Surrogates Rank-GP et 5 nouvelles applications (PFSP, VRPTW, GCP, Ranking, Surrogate)', '',
        f'Empilée sur la **V4 durcie** (Rounds 1 + 2), cette génération étend `libga` à **10 applications CLI** et **3 moteurs sur-modélisés** sur la même machine (`{res["platform"]}`, `{res["compiler"]}`), avec **0 allocation dans la boucle chaude** vérifiée sur 100 % des essais et provenance cryptographique vérifiée (`headers_digest: {prov["headers_digest"][:16]}`).', '',
        '## Nouveautés V5 + V6 et durcissement d’audit', '',
        '- **Moteurs génériques (`include/ga/`)** :',
        '  - **`SepCmaEs` (`include/ga/real.hpp`)** : CMA-ES séparable en $O(n)$ mémoire/candidat avec reprise exacte en milieu de génération (`gen_cursor_`, invariant bit-pour-bit au découpage de budgets) et `has_best()`.',
        '  - **`MapElites` & `MoeaD` (`include/ga/moqd.hpp`)** : Quality-Diversity en grille comportementale (`has_best_`) et décomposition Tchebycheff MOEA/D-DE avec curseur de génération chunk-invariant et durabilité anti-NaN (aucune corruption de `population_size()` ou `ideal_point()` sur exception).',
        '  - **Surrogates Rank-GP (`include/ga/surrogate.hpp`)** : `RankGpModel` Matérn-5/2 Copula Kriging (invariance monotone exacte, mode `standardized` résistant au débordement jusqu’à $10^{160}$, prédiction `const` thread-safe via `QueryScratch`), **`BayesOpt`** (TuRBO/DYCORS), **`SurrogateLShade`** (reprise de génération + LPSR chunk-invariant) et **`SurrogateSepCmaEs`** (pool sauvegardé + reprise chunk-invariant).',
        '- **Passage à l’échelle & 5 nouvelles applications (`include/problems/`, `apps/`)** :',
        '  - **TSP Sparse (`include/problems/tsp.hpp`)** : grille spatiale $O(N \\cdot k)$ exacte sans matrice $O(N^2)$ au-delà de $N = 2\\,000$ jusqu’à $N = 15\\,000$ villes (sans impact sur la reproductibilité exacte dense : même SHA-256 `a8b83905...` sur `--seed 611 --work 10000000`).',
        '  - **`pfsp` (`include/problems/pfsp.hpp`)** : Flowshop de permutation (NEH, accélération exacte de Taillard $O(L \\cdot m)$, SJOX, Iterated Greedy avec destruction Fisher-Yates $O(d)$).',
        '  - **`vrptw` (`include/problems/vrptw.hpp`)** : Routage à fenêtres temporelles (monoïde associatif Time-Warp de Vidal en $O(1)$, charges 64 bits, dépôt à `service > 0`, coût nul sur route vidée, SREX, `Split` TW exact).',
        '  - **`gcp` (`include/problems/gcp.hpp`)** : Coloration de graphes DIMACS (GPX de Galinier & Hao, TabuCol incrémental $O(1)$, canonicalisation/hachage invariant aux $K!$ permutations de couleurs).',
        '  - **`ranking` (`include/problems/ranking.hpp`)** : Calibration de poids BM25F/LTR sur métrique discontinue NDCG@k (compatible 6 moteurs dont `BrkgaProblem` avec `Workspace` décodeur).', '',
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
        '## 4. Calibration Ranking BM25F (`ranking-bm25f-50q.txt`, NDCG@10 à 200 évaluations × 5 graines)', '',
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
        '- **3 suites CTest (`correctness`, `audit` V4 R1+R2 + V5/V6 deep, `multitu` couvrant tous les en-têtes V4+V5+V6)** : 100 % passées en Release (`-Werror`), **ASan+UBSan** (`GA_SANITIZE=ON`) et **TSan** (`-fsanitize=thread`).',
        '- **Oracles indépendants V5+V6** : invariance bit-pour-bit au découpage de budgets (`SepCmaEs`, `SurrogateLShade`, `SurrogateSepCmaEs`, `MoeaD`), invariance monotone exacte et anti-overflow $10^{160}$ de `RankGpModel`, oracle k-NN $O(N^2)$ sur TSP sparse ($N = 2\\,005$ et colinéaire $N = 2\\,010$), oracle exhaustif Taillard $O(L \\cdot m)$ pour PFSP, associativité du monoïde Time-Warp VRPTW, symétrie $K!$ GCP, oracle NDCG@k pour Ranking.',
        f'- **Export CodinGame** : `codingame/travelling_salesman.cpp` et `codingame/travelling_salesman_v5.cpp` (**{standalone["source_bytes"]:,} octets**, `< 100 000`, compilation `-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror` sans diagnostic).',
        '- **Intégrité vérifiée sous `python3 -O`** : `python3 -O benchmarks/v6/report.py --check` et `python3 -O tests/test_report_integrity.py`.', '',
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
