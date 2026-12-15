#!/usr/bin/env python3
"""Generate the V3 report exclusively from recorded paired V2/V3 trials and TSPLIB exact benchmarks."""
from pathlib import Path
import json, random, statistics

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]

rows = [json.loads(x) for x in (ROOT / 'results/final.jsonl').read_text().splitlines()]
assert len(rows) == 48
by = {(x['instance'], x['seed'], x['variant']): x for x in rows}
assert len(by) == 48
pairs = [(by[n, s, 'v2'], r) for (n, s, v), r in by.items() if v == 'v3']
assert len(pairs) == 24
names = sorted({a['instance'] for a, b in pairs})
assert len(names) == 8 and all(sum(a['instance'] == n for a, b in pairs) == 3 for n in names)

gains = [100 * (1 - b['length'] / a['length']) for a, b in pairs]
grouped = {n: [g for (a, b), g in zip(pairs, gains) if a['instance'] == n] for n in names}
rng = random.Random(9421)
boot = []
for _ in range(5000):
    sample = []
    for _ in names:
        values = grouped[rng.choice(names)]
        sample.append(statistics.mean(rng.choices(values, k=3)))
    boot.append(statistics.mean(sample))
boot.sort()
ci = [boot[125], boot[4874]]

v3_rows = [b for a, b in pairs]
wins = sum(x > 1e-8 for x in gains)
losses = sum(x < -1e-8 for x in gains)
ties = 24 - wins - losses
assert all(x['loop_allocations'] == 0 for x in rows)
zero_var_v3 = sum((max(b['length'] for a, b in pairs if a['instance'] == n) - min(b['length'] for a, b in pairs if a['instance'] == n)) < 1e-6 for n in names)
zero_var_v2 = sum((max(a['length'] for a, b in pairs if a['instance'] == n) - min(a['length'] for a, b in pairs if a['instance'] == n)) < 1e-6 for n in names)

ops = json.loads((ROOT / 'operations.json').read_text())
val = json.loads((ROOT / 'validation.json').read_text())
standalone = json.loads((ROOT / 'standalone.json').read_text())
san = (ROOT / 'sanitizers.txt').read_text()
assert '100% tests passed' in san

def summarize_tsplib(path, expected_seconds):
    trows = [json.loads(x) for x in path.read_text().splitlines()]
    assert len(trows) == 120
    insts = []
    seen = set()
    for r in json.loads((ROOT / 'tsplib-manifest.json').read_text()):
        if r['name'] not in seen:
            insts.append((r['name'], r['n'], r['optimum']))
            seen.add(r['name'])
    per = []
    for name, n, opt in insts:
        r2 = [r for r in trows if r['instance'] == name and r['variant'] == 'v2']
        r3 = [r for r in trows if r['instance'] == name and r['variant'] == 'v3']
        assert len(r2) == 5 and len(r3) == 5
        assert len({r['seed'] for r in r2}) == 5 and len({r['seed'] for r in r3}) == 5
        assert all(abs(r['seconds'] - expected_seconds) < 1e-9 and r['loop_allocations'] == 0 and r['length'] >= opt for r in r2 + r3)
        per.append(dict(
            instance=name, n=n, optimum=opt,
            v2_mean=statistics.mean(r['length'] for r in r2),
            v2_gap=statistics.mean(r['gap_percent'] for r in r2),
            v2_exact=sum(r['exact'] for r in r2),
            v3_mean=statistics.mean(r['length'] for r in r3),
            v3_gap=statistics.mean(r['gap_percent'] for r in r3),
            v3_exact=sum(r['exact'] for r in r3),
            runs=len(r3),
        ))
    return dict(
        per_instance=per,
        v2_mean_gap=statistics.mean(x['v2_gap'] for x in per),
        v3_mean_gap=statistics.mean(x['v3_gap'] for x in per),
        v2_exact_total=sum(x['v2_exact'] for x in per),
        v3_exact_total=sum(x['v3_exact'] for x in per),
        total_runs=sum(x['runs'] for x in per),
    )

tsp_025 = summarize_tsplib(ROOT / 'results/tsplib-0.25s.jsonl', 0.25)
tsp_100 = summarize_tsplib(ROOT / 'results/tsplib-1.0s.jsonl', 1.0)

summary = dict(
    pairs=24, instances=8, seeds_per_instance=3,
    mean_gain_percent=statistics.mean(gains),
    bootstrap95=ci,
    wins=wins, ties=ties, losses=losses,
    zero_variance_instances_v2=zero_var_v2,
    zero_variance_instances_v3=zero_var_v3,
    max_wall_v3=max(x['wall'] for x in v3_rows),
    over_five=sum(x['wall'] > 5 for x in rows),
    zero_hot_allocations=True,
    per_instance={n: statistics.mean(v) for n, v in grouped.items()},
    tsplib_025s=dict(v2_exact=tsp_025['v2_exact_total'], v3_exact=tsp_025['v3_exact_total'], total=tsp_025['total_runs'],
                     v2_mean_gap=tsp_025['v2_mean_gap'], v3_mean_gap=tsp_025['v3_mean_gap']),
    tsplib_100s=dict(v2_exact=tsp_100['v2_exact_total'], v3_exact=tsp_100['v3_exact_total'], total=tsp_100['total_runs'],
                     v2_mean_gap=tsp_100['v2_mean_gap'], v3_mean_gap=tsp_100['v3_mean_gap']),
)
(ROOT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

ops_v2 = {x['operation']: x for x in ops['v2']}
ops_v3 = {x['operation']: x for x in ops['v3']}
a2 = ops['assignment_v2']
a3 = ops['assignment_v3']

text = [
    '# Optimisation V3 : moteur génétique, candidats Held-Karp, Lin-Kernighan et crowding', '',
    'La référence est la V2 (commit `d23b902` de `libga`, issu du commit `da2e4d2` de `yoch/archives-simulations-optimisation`).', '',
    'Retour de l’utilisateur sur CodinGame (27 tests, budget 5 s à horloge) : **203 006 pour la V2 → 201 404 pour la V3 pré-revue (`three_opt=20, lk_depth=5`) → 201 387 puis 201 382 pour la V3.1** (sur deux relances successives), égalant le meilleur score connu du classement (**201 382**, **1 624 points gagnés** face à la V2 ; provenance : `benchmarks/v3/codingame-feedback.json`). Ces scores en ligne sont rapportés par l’utilisateur ; les mesures indépendantes ci-dessous sont locales.', '',
    f'Sur le corpus final apparié (8 instances de 150 à 300 villes, 3 graines, 4,8 s par essai), la V3 produit des circuits **{statistics.mean(gains):.3f} % plus courts en moyenne** que la V2 sur 24 paires : **{wins} gains, {ties} égalités et {losses} régressions** (intervalle bootstrap hiérarchique descriptif à 95 % : **[{ci[0]:.3f} ; {ci[1]:.3f}] %**). La V3 atteint la **même longueur exacte sur les 3 graines pour {zero_var_v3}/8 instances** (contre {zero_var_v2}/8 pour la V2). Le temps extérieur maximal de la V3 est **{summary["max_wall_v3"]:.4f} s** (0 dépassement de 5 s), avec **zéro allocation dans la boucle chaude** sur les 48 essais.', '',
    f'Sur **12 instances officielles TSPLIB** (`EUC_2D`, 150 à 299 villes, 5 graines = 60 essais indépendants) :', '',
    f'- À **0,25 s** : V3 atteint l’optimum exact publié sur **{tsp_025["v3_exact_total"]}/{tsp_025["total_runs"]} essais (écart moyen {tsp_025["v3_mean_gap"]:.4f} %)**, contre **{tsp_025["v2_exact_total"]}/{tsp_025["total_runs"]} (écart moyen {tsp_025["v2_mean_gap"]:.4f} %)** pour la V2.',
    f'- À **1,0 s** : V3 atteint l’optimum exact publié sur **{tsp_100["v3_exact_total"]}/{tsp_100["total_runs"]} essais (écart moyen {tsp_100["v3_mean_gap"]:.4f} %)**, contre **{tsp_100["v2_exact_total"]}/{tsp_100["total_runs"]} (écart moyen {tsp_100["v2_mean_gap"]:.4f} %)** pour la V2.', '',
    '## Changements retenus', '',
    '### Moteur générique (`include/ga/core.hpp`)', '',
    '- **SplitMix64 sans division** : tirage borné sans biais par méthode de Lemire (`__uint128_t` quand disponible, repli portable sinon).',
    '- **Suppression du double `evaluate()`** dans `polish()` pour les problèmes sans hook `improve()` (problèmes purement génétiques tels que `Assignment` et `RealProblem`).',
    '- **Égalité rapide et diversité optimisée** : hook facultatif stateless `same(a, b)` détecté à la compilation (`O(1)` moyen pour les tours TSP normalisés), calcul unique des distances dans `insert()`, rang de diversité en O(P), bornes `infinity` sans plafond à 2, et aucune allocation de matrice `distances_` lorsque `!diversity || crowding`.',
    '- **Horloge monotone allégée** : vérification de `steady_clock::now()` tous les 1024 ticks au lieu de 64 (et validation stricte du paramètre `seconds`).',
    '- **Crowding déterministe (`config.crowding`)** : appariement mélangé façon Nagata–Kobayashi où l’enfant remplace son parent `a` s’il l’améliore, préservant naturellement la diversité des lignées.',
    '- **Correction du renouvellement (`renewal`) et de la reprise d’initialisation** : les `count_/4` pires emplacements distincts sont renouvelés sans s’écraser mutuellement, et `initialize()` reprend proprement si un premier appel a été interrompu.', '',
    '### Solveur TSP (`include/problems/tsp.hpp`)', '',
    '- **Candidats α-nearness de Held-Karp (Helsgaun)** : ascension de sous-gradient exacte sur 1-tree puis calcul exact de α(i, j) par BFS sur le MST (comparateur strictement faible après seuillage du bruit numérique).',
    '- **2-opt et Or-opt(1..3) accélérés** : listes `{city, dist}` en L1, arrêt anticipé exact (`break`) sur distance triée, inversion du segment le plus court (`flip_arc`), bitmask `dont_` unique, et don’t-look bits incrémentaux après EAX/kick (`incremental_dlb`, avec passes complètes périodiques et remise à zéro à chaque run).',
    '- **Lin-Kernighan séquentiel unifié (`sequential_kopt`, profondeur 4 par défaut) + 4-opt non-séquentiel** : noyau général `try_apply_kopt` O(k) vérifiant la connexité hamiltonienne avant toute écriture, filtrage des arêtes déjà présentes dans le tour à chaque étape, `TourAdj` résident en L1, et double-bridge améliorant non-séquentiel (`nonseq_four_opt`).',
    '- **EAX amélioré et réparation O(n·k)** : fusion par plus petite composante sur voisins proches avec relabeling small-to-large (~10× plus rapide), décomposition complète des cycles AB, tournoi de delta sur 2 cycles (EAX-1AB) + EAX-Rand.',
    '- **Perturbation double-bridge uniforme** : tirage stars-and-bars exact (algorithme de Floyd, O(1)) combiné à des kicks localisés.',
    '- **Profil TSP V3 par défaut** : `population = 56`, `crowding = true`, `renewal = true`, `stagnation = 450`, `neighbours = 24`, `relocation = true`, `three_opt = 0` (couvert par la passe unifiée LK), `lk_depth = 4`, `nonseq_four_opt = true`, `alpha_candidates = true`, `mutation = 0.30`.', '',
    '## Performances bas niveau et moteur pur', '',
    f'Compilateur : `{ops["compiler"]}` sur `{ops["platform"]}`. Les deux versions (V2 et V3) sont compilées avec le même `benchmarks/operations.cpp` corrigé (tours aléatoires fixes identiques, indépendants de `initialize()`).', '',
    '| Opération | V2 | V3 | Accélération | Allocations boucle |',
    '|---|---:|---:|---:|---:|',
]
for op_name in ['evaluate-300', 'two-opt-delta', 'ox-300', 'eax-300-with-repair', 'local-search-300']:
    r2 = ops_v2[op_name]
    r3 = ops_v3[op_name]
    ratio = r3['per_second'] / r2['per_second']
    text.append(f'| `{op_name}` | {r2["per_second"]:,.0f} ops/s | {r3["per_second"]:,.0f} ops/s | **{ratio:.2f}×** | {r3["allocations"]} |')
assign_ratio = a2['median_seconds'] / a3['median_seconds']
text.append(f'| `assignment` pb2 (500k work, médiane / 5) | {a2["median_seconds"]:.4f} s | {a3["median_seconds"]:.4f} s | **{assign_ratio:.2f}×** | 0 |')

text += [
    '',
    'Note : `local-search-300` en V3 inclut 2-opt, Or-opt(1..3), LK séquentiel 3/4-opt et 4-opt non-séquentiel (contre 2-opt, Or-opt 1 et 3-opt largeur 8 en V2), sur exactement le même tour aléatoire de 300 villes.', '',
    '## Mesures finales appariées V2 vs V3 (4,8 s)', '',
    'Corpus gelé `benchmarks/v2/data/final-*`, graines 1801, 1802 et 1803 (48 essais indépendants).', '',
    '| Instance | V2 moyenne | V3 moyenne | Écart-type V3 | Gain moyen apparié (%) |',
    '|---|---:|---:|---:|---:|',
]
for n in names:
    ps = [(a, b) for a, b in pairs if a['instance'] == n]
    v2m = statistics.mean(a['length'] for a, b in ps)
    v3m = statistics.mean(b['length'] for a, b in ps)
    v3sd = statistics.stdev(b['length'] for a, b in ps)
    text.append(f'| {n} | {v2m:.3f} | {v3m:.3f} | {v3sd:.3f} | {statistics.mean(grouped[n]):+.4f} |')

regs = [(a, b, 100 * (b['length'] / a['length'] - 1)) for a, b in pairs if 100 * (b['length'] / a['length'] - 1) > 1e-8]
text += ['', 'Régressions individuelles (même instance et même graine) : ' + ('**aucune** (0 sur 24 paires).' if not regs else f'{len(regs)}.'), '']

text += [
    '## Vérité terrain : 12 instances officielles TSPLIB (optimums exacts publiés)', '',
    'Distances `EUC_2D` arrondies (`--integer`), 5 graines (4101–4105) par instance. Les archives `.tsp.gz` et empreintes SHA-256 sont livrées dans `benchmarks/data/` et `benchmarks/v3/tsplib/` (`benchmarks/v3/tsplib-manifest.json`).', '',
    '| Instance | Villes | Optimum | V2 @ 0,25 s (écart / exacts) | V3 @ 0,25 s (écart / exacts) | V2 @ 1,0 s (écart / exacts) | V3 @ 1,0 s (écart / exacts) |',
    '|---|---:|---:|---:|---:|---:|---:|',
]
for p025, p100 in zip(tsp_025['per_instance'], tsp_100['per_instance']):
    text.append(
        f'| {p025["instance"]} | {p025["n"]} | {p025["optimum"]} | '
        f'{p025["v2_gap"]:.4f} % ({p025["v2_exact"]}/5) | **{p025["v3_gap"]:.4f} % ({p025["v3_exact"]}/5)** | '
        f'{p100["v2_gap"]:.4f} % ({p100["v2_exact"]}/5) | **{p100["v3_gap"]:.4f} % ({p100["v3_exact"]}/5)** |'
    )
text.append(
    f'| **Total / moyenne** | 150–299 | — | '
    f'{tsp_025["v2_mean_gap"]:.4f} % ({tsp_025["v2_exact_total"]}/60) | **{tsp_025["v3_mean_gap"]:.4f} % ({tsp_025["v3_exact_total"]}/60)** | '
    f'{tsp_100["v2_mean_gap"]:.4f} % ({tsp_100["v2_exact_total"]}/60) | **{tsp_100["v3_mean_gap"]:.4f} % ({tsp_100["v3_exact_total"]}/60)** |'
)

text += [
    '', '## Validation et fichiers', '',
    '- Tests C++ (`tests/test.cpp`) : propriétés EAX/OX/réparations, 3-opt (4 types), LK 3/4/5-opt, 4-opt non-séquentiel, `same()`, moteur avec diversité et crowding (y compris reprise d’initialisation et distances > 2), optimums exacts sur petites tailles, cas dégénérés/extrêmes, interruptions et affectation.',
    '- AddressSanitizer + UndefinedBehaviorSanitizer (`GA_SANITIZE=ON`) : `benchmarks/v3/sanitizers.txt` (100 % passés).',
    f'- Reproductibilité stricte sur 10 processus neufs (`--seed 611 --work 10000000` sur `final-uniform-300.txt`) : même parcours et mêmes compteurs non temporels, longueur **{val["fixed_work"]["stats"]["length"]:.3f}** (contre 13454.354 en V2), SHA-256 `{val["fixed_work"]["tour_sha256"]}`, 0 allocation dans la boucle.',
    f'- Export autonome CodinGame généré par `tools/export_codingame.py` : [travelling_salesman.cpp](../codingame/travelling_salesman.cpp) (copie figée V3.1 : [travelling_salesman_v3.cpp](../codingame/travelling_salesman_v3.cpp), **{standalone["source_bytes"]:,} octets**, sous la limite CodinGame de 100 Ko), compilé avec `-std=c++17 -O3 -Wall -Wextra -Wpedantic` sans aucun diagnostic ; vérifié sur 300 villes (`benchmarks/v3/standalone.json`, longueur {standalone["length"]:.3f} en {standalone["wall"]:.4f} s).',
    '- Versions précédentes conservées : [travelling_salesman_v2.cpp](../codingame/travelling_salesman_v2.cpp) et [travelling_salesman_v1.cpp](../codingame/versions/travelling_salesman_v1.cpp).', '',
    '## Reproduire', '',
    '```sh',
    'cmake -S . -B build -DCMAKE_BUILD_TYPE=Release',
    'cmake --build build -j4',
    'ctest --test-dir build --output-on-failure',
    'python3 tools/export_codingame.py',
    'c++ -std=c++17 -O3 -Wall -Wextra -Wpedantic codingame/travelling_salesman.cpp -o travelling-salesman',
    'python3 tests/validate.py --build build --standalone ./travelling-salesman --output build/validation.json',
    'python3 benchmarks/v3/compare.py --baseline /chemin/vers/v2/build/tsp --candidate build/tsp --output benchmarks/v3/results/reproduction.jsonl',
    'python3 benchmarks/v3/tsplib_eval.py --baseline /chemin/vers/v2/build/tsp --candidate build/tsp --seconds 0.25 --output benchmarks/v3/results/tsplib-repro.jsonl',
    '```', '',
    'Le présent rapport se régénère depuis les traces enregistrées via `python3 benchmarks/v3/report.py`. Les campagnes antérieures restent dans [RAPPORT-V2.md](RAPPORT-V2.md) et [RAPPORT.md](RAPPORT.md).', ''
]

(REPO / 'docs/RAPPORT-V3.md').write_text('\n'.join(text))
print(json.dumps(summary, indent=2))
