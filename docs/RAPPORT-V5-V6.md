# libga V5 + V6 : Passage à l’échelle TSP sparse ($N \le 15\,000$), sep-CMA-ES, MO/QD, Surrogates Rank-GP et 5 nouvelles applications (PFSP, VRPTW, GCP, Ranking, Surrogate)

Empilée sur la **V4 durcie** (Rounds 1 + 2 + Final), cette génération étend `libga` à **10 applications CLI** et **3 moteurs sur-modélisés** sur la même machine (`macOS-27.2.1-arm64-arm-64bit-Mach-O`, `Apple clang version 21.0.0 (clang-2100.5.3.3)`, `Release -std=c++17 -O3 -Werror`), avec **0 allocation dans la boucle chaude** vérifiée sur 100 % des essais et cohérence vérifiée sur l’ensemble des sources (`headers`, `apps`, scripts : `sources_digest: c35a903d1f400dff`), des 6 binaires déclarés, des 8 corpus, des manifestes de campagne et des solutions témoins recalculées indépendamment en Python.

## Nouveautés V5 + V6 et durcissement d’audit (Rounds 1 + 2)

- **Moteurs génériques (`include/ga/`)** :
  - **`SepCmaEs` (`include/ga/real.hpp`)** : CMA-ES séparable en $O(n)$ avec cœur normalisé `[0, 1]^n` partagé (`SepCmaCore`), `initial_sigma` admissible dans `[1e-12, 1e6]` (restarts sûrs), invariance affine exacte sur boîtes `[0, DBL_MIN]`..`[0, 1e308]`, reprise de génération exacte (`gen_cursor_`) et oracle de transition 1 génération.
  - **`BrkgaProblem` (`include/ga/real.hpp` + `include/ga/core.hpp`)** : contrat `improve_returns_exact_score` éliminant tout redécodage redondant dans `Engine::polish()` et tout tick fantôme sur appel direct (`1 tick == 1 decode` exact pour tout budget $W \ge 1$, 1 incumbent documenté à $W = 0$).
  - **`MapElites` & `MoeaD` (`include/ga/moqd.hpp`)** : pré-remplissage `NaN` avant chaque hook (rejet déterministe des sorties partiellement écrites), accesseurs lecture seule bornés (`std::out_of_range`), mating strictement intra-voisinage sans remise, Tchebycheff sûr sur `±1e308` et subnormaux `DBL_TRUE_MIN`.
  - **Surrogates Rank-GP (`include/ga/surrogate.hpp`)** : `RankGpModel` Matérn-5/2 Copula Kriging (Blom symétrique exact `r + 0.625`, standardisation robuste $10^{-310}$..$\pm 10^{308}$, validation stricte des dimensions/`QueryScratch`/coordonnées `NaN`, oracle Cholesky indépendant), **`BayesOpt`**, **`SurrogateLShade`** (gardes V4 anti-débordement/Lehmer, `population_size()` exact en init partielle) et **`SurrogateSepCmaEs`** (cœur `SepCmaCore` partagé).
- **Passage à l’échelle & 5 nouvelles applications (`include/problems/`, `apps/`)** :
  - **TSP Sparse & Dense (`include/problems/tsp.hpp`)** : primitive unifiée `euclid_distance()` (`std::hypot` aux échelles $\le 10^{-150}$ et $\ge 10^{150}$ sur les chemins dense, sparse et CodinGame) ; grille spatiale sans matrice $O(N^2)$ pour $2\,000 < N \le 15\,000$ ; même SHA-256 dense `a8b83905...` que V4.
  - **`pfsp` (`include/problems/pfsp.hpp`)** : Flowshop de permutation (NEH $O(n^2 m)$, Taillard $O(L \cdot m)$ exact vérifié contre matrice 2D, SJOX, Iterated Greedy).
  - **`vrptw` (`include/problems/vrptw.hpp`)** : contrat explicite **capacité dure + Time-Warp pénalisé**, `Split` DP **exact** sur les $2^{n-1}$ partitions capacité-faisables, normalisation sélective de l’origine temporelle + concaténation sans annulation (invariant aux translations $0..10^{16}$), oracle de mouvements de production (`improve_observed`), et vérificateur indépendant double-double 106 bits dans `apps/vrptw.cpp`.
  - **`gcp` (`include/problems/gcp.hpp`)** : graphes simples DIMACS (rejet self-loops, vérification stricte $E$/headers/indices), GPX + TabuCol vérifié mouvement par mouvement (`improve_observed`), canonicalisation invariante aux $K!$ permutations.
  - **`ranking` (`include/problems/ranking.hpp`)** : calibration NDCG@k (validation dimensions/`Scratch`, tie-break déterministe, comptage exact des appels `evaluate_ndcg` == 200 sur les 6 moteurs, témoins 17 chiffres vérifiés indépendamment).

## 1. TSP Sparse ($N = 2\,500$ et $N = 4\,000$ villes, au-delà de la limite dense $N = 2\,000$)

| Instance | Villes | Budget | Local LK seul | GA V5+V6 (gain %) | Succès GPX2 | Allocs |
|---|---:|---:|---:|---:|---:|---:|
| `sparse-uniform-2500` | 2500 | 1.5 s × 3 | 373122.1 | **368314.3 (+1.289 %)** | 432 | 0 |
| `sparse-uniform-4000` | 4000 | 2.0 s × 3 | 469456.5 | **466133.8 (+0.708 %)** | 300 | 0 |

## 2. Nouveaux solveurs combinatoires (PFSP, VRPTW, GCP — vérifiés indépendamment)

| Problème / Instance | Configuration | Ablation / Référence | Résultat V5+V6 | Allocs |
|---|---|---|---|---:|
| PFSP `pfsp-50x10` (50×10) | 0.25 s × 5 | Sans LS : 2902.8 | **2892.4 (+0.357 %, min 2884)** | 0 |
| PFSP `pfsp-100x10` (100×10) | 0.40 s × 5 | Sans LS : 5780.4 | **5782.6 (-0.038 %, min 5779)** | 0 |
| VRPTW `vrptw-solomon50` ($N=50, Q=140$) | 0.30 s × 5 | Sans LS : 947.2 (5/5 faisables) | **857.6 (+9.441 %, min 857.6)**, 7.0 routes, **5/5 faisables** | 0 |
| VRPTW `vrptw-solomon100` ($N=100, Q=160$) | 0.60 s × 5 | Sans LS : 2034.3 (5/5 faisables) | **1523.6 (+24.955 %, min 1517.8)**, 12.2 routes, **5/5 faisables** | 0 |
| GCP `gcp-120-k10` ($V=120, E=2725, K=10$) | 0.30 s × 5 | Uniforme : 0.0 (5/5 à 0) ; Tabu seul : 0.0 | **HEA GPX+TabuCol : 0.0 conflits (5/5 à 0)** | 0 |
| GCP `gcp-dsjc140-k18` ($V=140, E=4887, K=18$) | 0.60 s × 5 | Uniforme : 1.8 (0/5 à 0) ; Tabu seul : 5.8 | **HEA GPX+TabuCol : 1.2 conflits (0/5 à 0)** | 0 |

## 3. Optimisation coûteuse sur-modélisée (150 évaluations réelles × 5 graines, témoins recalculés en Python)

| Benchmark | `lshade` | `sepcma` | `bo` (TuRBO Rank-GP) | `sa-lshade` | `sa-sepcma` |
|---|---:|---:|---:|---:|---:|
| `hartmann6` | -2.82 | -3.187 | **-3.289** | -3.246 | -3.268 |
| `oscillator8` | 0.0008849 | 0.002749 | 0.0002506 | **7.019e-05** | 0.0008594 |
| `ackley10` | 4.328 | 3.423 | 2.516 | 2.538 | **2.286** |
| `rosenbrock10` | 318 | 217.2 | 48.09 | 61.12 | **42.08** |

## 4. Calibration Ranking BM25F (`ranking-bm25f-50q.txt`, exactement 200 évaluations réelles × 5 graines, témoins recalculés en Python)

| Solveur | NDCG@10 moyen | NDCG@10 max | Requêtes surrogate / essai | Allocs |
|---|---:|---:|---:|---:|
| `lshade` | 0.85859 | 0.86605 | 0 | 0 |
| `sepcma` | 0.87708 | 0.89514 | 0 | 0 |
| `brkga` | 0.80457 | 0.83320 | 0 | 0 |
| `bo` | **0.90737** | 0.91115 | 44544 | 0 |
| `sa-lshade` | 0.89869 | 0.90161 | 789 | 0 |
| `sa-sepcma` | 0.90501 | 0.91118 | 768 | 0 |

## Contrôles qualité, concurrence, intégrité et export CodinGame

- **3 suites CTest (`correctness`, `audit` V4 R1+R2+Final + V5/V6 R1+R2+R3, `multitu` couvrant tous les en-têtes V4+V5+V6)** : 100 % passées en Release (`-Werror`), **Debug** (assertions actives), **ASan+UBSan** (`GA_SANITIZE=ON`, `-fno-sanitize-recover=undefined`, `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`) et **TSan** (`-fsanitize=thread`, `TSAN_OPTIONS=halt_on_error=1`).
- **Oracles indépendants V5+V6** : parité TSP dense/sparse `std::hypot` ($N \in \{2, 2000, 2001\}$ à $10^{-200}$), VRPTW `Split` exhaustif $2^{n-1}$ + invariance par translation $0..10^{16}$ + simulateur double-double 106 bits + oracle de mouvements de production (`improve_observed` avec preuve de mutation), oracle différentiel TabuCol mouvement par mouvement (avec preuve de mutation), `BRKGA-IPR` exact 1-pour-1 sur grille `1..200` et appel direct, états internes `SepCmaEs`/`SurrogateSepCmaEs` par génération et invariance affine, oracle Matérn-5/2 Cholesky + contrats API/NaN `RankGpModel`, détection des sorties partielles `MapElites`/`MoeaD`, oracle matrice 2D PFSP.
- **Export CodinGame** : `codingame/travelling_salesman.cpp` et `codingame/travelling_salesman_v5.cpp` (**99,503 octets**, `< 100 000`, compilation `-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror` sans diagnostic).
- **Intégrité vérifiée sous `python3 -O`** : `python3 -O benchmarks/v6/report.py --check` (en-têtes, `apps/*.cpp`, `tests/*.cpp`, scripts, 6 binaires, 8 corpus, manifeste de campagne, témoins Ranking & Surrogate recalculés indépendamment en Python, agrégats bruts, validation, sanitizers, export ; note : les empreintes de binaires vérifient la cohérence et détectent toute dérive de sources sans constituer une attestation cryptographique externe d’exécution) + `python3 -O benchmarks/v4/report.py --frozen --check` (avec option `--verify-git-ref` contre le commit historique V4 `cd89a23`) + `python3 -O tests/test_report_integrity.py` (**43 mutations V6+V4 rejetées par `ValueError`**).
