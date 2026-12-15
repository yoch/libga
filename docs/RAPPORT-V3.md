# Optimisation V3 : moteur génétique, candidats Held-Karp, Lin-Kernighan et crowding

La référence est la V2 (commit `d23b902` de `libga`, issu du commit `da2e4d2` de `yoch/archives-simulations-optimisation`).

Retour de l’utilisateur sur CodinGame (27 tests, budget 5 s à horloge) : **203 006 pour la V2 → 201 404 pour la V3 pré-revue (`three_opt=20, lk_depth=5`) → 201 387 puis 201 382 pour la V3.1** (sur deux relances successives), égalant le meilleur score connu du classement (**201 382**, **1 624 points gagnés** face à la V2 ; provenance : `benchmarks/v3/codingame-feedback.json`). Ces scores en ligne sont rapportés par l’utilisateur ; les mesures indépendantes ci-dessous sont locales.

Sur le corpus final apparié (8 instances de 150 à 300 villes, 3 graines, 4,8 s par essai), la V3 produit des circuits **0.050 % plus courts en moyenne** que la V2 sur 24 paires : **9 gains, 15 égalités et 0 régressions** (intervalle bootstrap hiérarchique descriptif à 95 % : **[0.009 ; 0.098] %**). La V3 atteint la **même longueur exacte sur les 3 graines pour 8/8 instances** (contre 3/8 pour la V2). Le temps extérieur maximal de la V3 est **4.8095 s** (0 dépassement de 5 s), avec **zéro allocation dans la boucle chaude** sur les 48 essais.

Sur **12 instances officielles TSPLIB** (`EUC_2D`, 150 à 299 villes, 5 graines = 60 essais indépendants) :

- À **0,25 s** : V3 atteint l’optimum exact publié sur **60/60 essais (écart moyen 0.0000 %)**, contre **29/60 (écart moyen 0.1106 %)** pour la V2.
- À **1,0 s** : V3 atteint l’optimum exact publié sur **60/60 essais (écart moyen 0.0000 %)**, contre **50/60 (écart moyen 0.0407 %)** pour la V2.

## Changements retenus

### Moteur générique (`include/ga/core.hpp`)

- **SplitMix64 sans division** : tirage borné sans biais par méthode de Lemire (`__uint128_t` quand disponible, repli portable sinon).
- **Suppression du double `evaluate()`** dans `polish()` pour les problèmes sans hook `improve()` (problèmes purement génétiques tels que `Assignment` et `RealProblem`).
- **Égalité rapide et diversité optimisée** : hook facultatif stateless `same(a, b)` détecté à la compilation (`O(1)` moyen pour les tours TSP normalisés), calcul unique des distances dans `insert()`, rang de diversité en O(P), bornes `infinity` sans plafond à 2, et aucune allocation de matrice `distances_` lorsque `!diversity || crowding`.
- **Horloge monotone allégée** : vérification de `steady_clock::now()` tous les 1024 ticks au lieu de 64 (et validation stricte du paramètre `seconds`).
- **Crowding déterministe (`config.crowding`)** : appariement mélangé façon Nagata–Kobayashi où l’enfant remplace son parent `a` s’il l’améliore, préservant naturellement la diversité des lignées.
- **Correction du renouvellement (`renewal`) et de la reprise d’initialisation** : les `count_/4` pires emplacements distincts sont renouvelés sans s’écraser mutuellement, et `initialize()` reprend proprement si un premier appel a été interrompu.

### Solveur TSP (`include/problems/tsp.hpp`)

- **Candidats α-nearness de Held-Karp (Helsgaun)** : ascension de sous-gradient exacte sur 1-tree puis calcul exact de α(i, j) par BFS sur le MST (comparateur strictement faible après seuillage du bruit numérique).
- **2-opt et Or-opt(1..3) accélérés** : listes `{city, dist}` en L1, arrêt anticipé exact (`break`) sur distance triée, inversion du segment le plus court (`flip_arc`), bitmask `dont_` unique, et don’t-look bits incrémentaux après EAX/kick (`incremental_dlb`, avec passes complètes périodiques et remise à zéro à chaque run).
- **Lin-Kernighan séquentiel unifié (`sequential_kopt`, profondeur 4 par défaut) + 4-opt non-séquentiel** : noyau général `try_apply_kopt` O(k) vérifiant la connexité hamiltonienne avant toute écriture, filtrage des arêtes déjà présentes dans le tour à chaque étape, `TourAdj` résident en L1, et double-bridge améliorant non-séquentiel (`nonseq_four_opt`).
- **EAX amélioré et réparation O(n·k)** : fusion par plus petite composante sur voisins proches avec relabeling small-to-large (~10× plus rapide), décomposition complète des cycles AB, tournoi de delta sur 2 cycles (EAX-1AB) + EAX-Rand.
- **Perturbation double-bridge uniforme** : tirage stars-and-bars exact (algorithme de Floyd, O(1)) combiné à des kicks localisés.
- **Profil TSP V3 par défaut** : `population = 56`, `crowding = true`, `renewal = true`, `stagnation = 450`, `neighbours = 24`, `relocation = true`, `three_opt = 0` (couvert par la passe unifiée LK), `lk_depth = 4`, `nonseq_four_opt = true`, `alpha_candidates = true`, `mutation = 0.30`.

## Performances bas niveau et moteur pur

Compilateur : `Apple clang version 21.0.0 (clang-2100.4.1.1)` sur `macOS-27.2.1-arm64-arm-64bit-Mach-O`. Les deux versions (V2 et V3) sont compilées avec le même `benchmarks/operations.cpp` corrigé (tours aléatoires fixes identiques, indépendants de `initialize()`).

| Opération | V2 | V3 | Accélération | Allocations boucle |
|---|---:|---:|---:|---:|
| `evaluate-300` | 7,846,960 ops/s | 7,510,660 ops/s | **0.96×** | 0 |
| `two-opt-delta` | 309,927,000 ops/s | 585,128,000 ops/s | **1.89×** | 0 |
| `ox-300` | 892,354 ops/s | 1,538,270 ops/s | **1.72×** | 0 |
| `eax-300-with-repair` | 6,503 ops/s | 58,117 ops/s | **8.94×** | 0 |
| `local-search-300` | 658 ops/s | 3,053 ops/s | **4.64×** | 0 |
| `assignment` pb2 (500k work, médiane / 5) | 0.2424 s | 0.0630 s | **3.85×** | 0 |

Note : `local-search-300` en V3 inclut 2-opt, Or-opt(1..3), LK séquentiel 3/4-opt et 4-opt non-séquentiel (contre 2-opt, Or-opt 1 et 3-opt largeur 8 en V2), sur exactement le même tour aléatoire de 300 villes.

## Mesures finales appariées V2 vs V3 (4,8 s)

Corpus gelé `benchmarks/v2/data/final-*`, graines 1801, 1802 et 1803 (48 essais indépendants).

| Instance | V2 moyenne | V3 moyenne | Écart-type V3 | Gain moyen apparié (%) |
|---|---:|---:|---:|---:|
| final-0-uniform-200 | 110342.569 | 110185.739 | 0.000 | +0.1420 |
| final-1-uniform-300 | 130342.580 | 130239.822 | 0.000 | +0.0788 |
| final-2-clustered-200 | 62942.459 | 62942.459 | 0.000 | +0.0000 |
| final-3-clustered-300 | 62195.714 | 62192.199 | 0.000 | +0.0057 |
| final-4-annulus-150 | 77218.388 | 77218.388 | 0.000 | +0.0000 |
| final-5-annulus-300 | 107483.069 | 107455.841 | 0.000 | +0.0253 |
| final-6-grid-250 | 117028.457 | 116859.205 | 0.000 | +0.1446 |
| final-7-line-300 | 20101.771 | 20101.771 | 0.000 | +0.0000 |

Régressions individuelles (même instance et même graine) : **aucune** (0 sur 24 paires).

## Vérité terrain : 12 instances officielles TSPLIB (optimums exacts publiés)

Distances `EUC_2D` arrondies (`--integer`), 5 graines (4101–4105) par instance. Les archives `.tsp.gz` et empreintes SHA-256 sont livrées dans `benchmarks/data/` et `benchmarks/v3/tsplib/` (`benchmarks/v3/tsplib-manifest.json`).

| Instance | Villes | Optimum | V2 @ 0,25 s (écart / exacts) | V3 @ 0,25 s (écart / exacts) | V2 @ 1,0 s (écart / exacts) | V3 @ 1,0 s (écart / exacts) |
|---|---:|---:|---:|---:|---:|---:|
| ch150 | 150 | 6528 | 0.2574 % (1/5) | **0.0000 % (5/5)** | 0.0000 % (5/5) | **0.0000 % (5/5)** |
| rat195 | 195 | 2323 | 0.2841 % (0/5) | **0.0000 % (5/5)** | 0.2152 % (0/5) | **0.0000 % (5/5)** |
| d198 | 198 | 15780 | 0.0038 % (2/5) | **0.0000 % (5/5)** | 0.0013 % (4/5) | **0.0000 % (5/5)** |
| kroA200 | 200 | 29368 | 0.0000 % (5/5) | **0.0000 % (5/5)** | 0.0000 % (5/5) | **0.0000 % (5/5)** |
| kroB200 | 200 | 29437 | 0.0088 % (1/5) | **0.0000 % (5/5)** | 0.0000 % (5/5) | **0.0000 % (5/5)** |
| tsp225 | 225 | 3916 | 0.0766 % (4/5) | **0.0000 % (5/5)** | 0.0000 % (5/5) | **0.0000 % (5/5)** |
| ts225 | 225 | 126643 | 0.0000 % (5/5) | **0.0000 % (5/5)** | 0.0000 % (5/5) | **0.0000 % (5/5)** |
| pr226 | 226 | 80369 | 0.0306 % (2/5) | **0.0000 % (5/5)** | 0.0000 % (5/5) | **0.0000 % (5/5)** |
| gil262 | 262 | 2378 | 0.2860 % (0/5) | **0.0000 % (5/5)** | 0.0336 % (3/5) | **0.0000 % (5/5)** |
| pr264 | 264 | 49135 | 0.0000 % (5/5) | **0.0000 % (5/5)** | 0.0000 % (5/5) | **0.0000 % (5/5)** |
| a280 | 280 | 2579 | 0.3024 % (3/5) | **0.0000 % (5/5)** | 0.2171 % (4/5) | **0.0000 % (5/5)** |
| pr299 | 299 | 48191 | 0.0780 % (1/5) | **0.0000 % (5/5)** | 0.0212 % (4/5) | **0.0000 % (5/5)** |
| **Total / moyenne** | 150–299 | — | 0.1106 % (29/60) | **0.0000 % (60/60)** | 0.0407 % (50/60) | **0.0000 % (60/60)** |

## Validation et fichiers

- Tests C++ (`tests/test.cpp`) : propriétés EAX/OX/réparations, 3-opt (4 types), LK 3/4/5-opt, 4-opt non-séquentiel, `same()`, moteur avec diversité et crowding (y compris reprise d’initialisation et distances > 2), optimums exacts sur petites tailles, cas dégénérés/extrêmes, interruptions et affectation.
- AddressSanitizer + UndefinedBehaviorSanitizer (`GA_SANITIZE=ON`) : `benchmarks/v3/sanitizers.txt` (100 % passés).
- Reproductibilité stricte sur 10 processus neufs (`--seed 611 --work 10000000` sur `final-uniform-300.txt`) : même parcours et mêmes compteurs non temporels, longueur **13144.489** (contre 13454.354 en V2), SHA-256 `ac2a7054f381ee575d2289ebe1b6a8bf566995fd759ed845317a4ef66c6746bf`, 0 allocation dans la boucle.
- Export autonome CodinGame généré par `tools/export_codingame.py` : [travelling_salesman.cpp](../codingame/travelling_salesman.cpp) (copie figée V3.1 : [travelling_salesman_v3.cpp](../codingame/travelling_salesman_v3.cpp), **77,316 octets**, sous la limite CodinGame de 100 Ko), compilé avec `-std=c++17 -O3 -Wall -Wextra -Wpedantic` sans aucun diagnostic ; vérifié sur 300 villes (`benchmarks/v3/standalone.json`, longueur 130239.822 en 4.8039 s).
- Versions précédentes conservées : [travelling_salesman_v2.cpp](../codingame/travelling_salesman_v2.cpp) et [travelling_salesman_v1.cpp](../codingame/versions/travelling_salesman_v1.cpp).

## Reproduire

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
python3 tools/export_codingame.py
c++ -std=c++17 -O3 -Wall -Wextra -Wpedantic codingame/travelling_salesman.cpp -o travelling-salesman
python3 tests/validate.py --build build --standalone ./travelling-salesman --output build/validation.json
python3 benchmarks/v3/compare.py --baseline /chemin/vers/v2/build/tsp --candidate build/tsp --output benchmarks/v3/results/reproduction.jsonl
python3 benchmarks/v3/tsplib_eval.py --baseline /chemin/vers/v2/build/tsp --candidate build/tsp --seconds 0.25 --output benchmarks/v3/results/tsplib-repro.jsonl
```

Le présent rapport se régénère depuis les traces enregistrées via `python3 benchmarks/v3/report.py`. Les campagnes antérieures restent dans [RAPPORT-V2.md](RAPPORT-V2.md) et [RAPPORT.md](RAPPORT.md).
