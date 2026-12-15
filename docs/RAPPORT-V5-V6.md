# libga V5 + V6 : Passage à l’échelle TSP sparse ($N \le 15\,000$), sep-CMA-ES, MO/QD, Surrogates Rank-GP et 5 nouvelles applications (PFSP, VRPTW, GCP, Ranking, Surrogate)

Empilée sur la **V4 durcie** (Rounds 1 + 2), cette génération étend `libga` à **10 applications CLI** et **3 moteurs sur-modélisés** sur la même machine (`macOS-27.2.1-arm64-arm-64bit-Mach-O`, `Apple clang version 21.0.0 (clang-2100.5.3.3)`), avec **0 allocation dans la boucle chaude** vérifiée sur 100 % des essais et provenance cryptographique vérifiée (`headers_digest: b2c8579f85a15625`).

## Nouveautés V5 + V6 et durcissement d’audit

- **Moteurs génériques (`include/ga/`)** :
  - **`SepCmaEs` (`include/ga/real.hpp`)** : CMA-ES séparable en $O(n)$ mémoire/candidat avec reprise exacte en milieu de génération (`gen_cursor_`, invariant bit-pour-bit au découpage de budgets) et `has_best()`.
  - **`MapElites` & `MoeaD` (`include/ga/moqd.hpp`)** : Quality-Diversity en grille comportementale (`has_best_`) et décomposition Tchebycheff MOEA/D-DE avec curseur de génération chunk-invariant et durabilité anti-NaN (aucune corruption de `population_size()` ou `ideal_point()` sur exception).
  - **Surrogates Rank-GP (`include/ga/surrogate.hpp`)** : `RankGpModel` Matérn-5/2 Copula Kriging (invariance monotone exacte, mode `standardized` résistant au débordement jusqu’à $10^{160}$, prédiction `const` thread-safe via `QueryScratch`), **`BayesOpt`** (TuRBO/DYCORS), **`SurrogateLShade`** (reprise de génération + LPSR chunk-invariant) et **`SurrogateSepCmaEs`** (pool sauvegardé + reprise chunk-invariant).
- **Passage à l’échelle & 5 nouvelles applications (`include/problems/`, `apps/`)** :
  - **TSP Sparse (`include/problems/tsp.hpp`)** : grille spatiale $O(N \cdot k)$ exacte sans matrice $O(N^2)$ au-delà de $N = 2\,000$ jusqu’à $N = 15\,000$ villes (sans impact sur la reproductibilité exacte dense : même SHA-256 `a8b83905...` sur `--seed 611 --work 10000000`).
  - **`pfsp` (`include/problems/pfsp.hpp`)** : Flowshop de permutation (NEH, accélération exacte de Taillard $O(L \cdot m)$, SJOX, Iterated Greedy avec destruction Fisher-Yates $O(d)$).
  - **`vrptw` (`include/problems/vrptw.hpp`)** : Routage à fenêtres temporelles (monoïde associatif Time-Warp de Vidal en $O(1)$, charges 64 bits, dépôt à `service > 0`, coût nul sur route vidée, SREX, `Split` TW exact).
  - **`gcp` (`include/problems/gcp.hpp`)** : Coloration de graphes DIMACS (GPX de Galinier & Hao, TabuCol incrémental $O(1)$, canonicalisation/hachage invariant aux $K!$ permutations de couleurs).
  - **`ranking` (`include/problems/ranking.hpp`)** : Calibration de poids BM25F/LTR sur métrique discontinue NDCG@k (compatible 6 moteurs dont `BrkgaProblem` avec `Workspace` décodeur).

## 1. TSP Sparse ($N = 2\,500$ et $N = 4\,000$ villes, au-delà de la limite dense $N = 2\,000$)

| Instance | Villes | Budget | Local LK seul | GA V5+V6 (gain %) | Succès GPX2 | Allocs |
|---|---:|---:|---:|---:|---:|---:|
| `sparse-uniform-2500` | 2500 | 1.5 s × 3 | 373122.1 | **367977.1 (+1.379 %)** | 463 | 0 |
| `sparse-uniform-4000` | 4000 | 2.0 s × 3 | 469456.5 | **466075.5 (+0.720 %)** | 314 | 0 |

## 2. Nouveaux solveurs combinatoires (PFSP, VRPTW, GCP — vérifiés indépendamment)

| Problème / Instance | Configuration | Ablation / Référence | Résultat V5+V6 | Allocs |
|---|---|---|---|---:|
| PFSP `pfsp-50x10` (50×10) | 0.25 s × 5 | Sans LS : 2902.8 | **2892.2 (+0.364 %, min 2883)** | 0 |
| PFSP `pfsp-100x10` (100×10) | 0.40 s × 5 | Sans LS : 5780.4 | **5782.6 (-0.038 %, min 5779)** | 0 |
| VRPTW `vrptw-solomon50` ($N=50, Q=140$) | 0.30 s × 5 | Sans LS : 918.2 | **857.6 (+6.568 %, min 857.6)**, 7.0 routes, **5/5 faisables** | 0 |
| VRPTW `vrptw-solomon100` ($N=100, Q=160$) | 0.60 s × 5 | Sans LS : 1947.2 | **1520.4 (+21.848 %, min 1517.8)**, 12.0 routes, **5/5 faisables** | 0 |
| GCP `gcp-120-k10` ($V=120, E=2725, K=10$) | 0.30 s × 5 | Uniforme : 0.0 (5/5 à 0) ; Tabu seul : 0.0 | **HEA GPX+TabuCol : 0.0 conflits (5/5 à 0)** | 0 |
| GCP `gcp-dsjc140-k18` ($V=140, E=4887, K=18$) | 0.60 s × 5 | Uniforme : 1.8 (0/5 à 0) ; Tabu seul : 5.8 | **HEA GPX+TabuCol : 1.2 conflits (0/5 à 0)** | 0 |

## 3. Optimisation coûteuse sur-modélisée (150 évaluations réelles × 5 graines, minimisation)

| Benchmark | `lshade` | `sepcma` | `bo` (TuRBO Rank-GP) | `sa-lshade` | `sa-sepcma` |
|---|---:|---:|---:|---:|---:|
| `hartmann6` | -2.82 | -3.187 | -3.292 | **-3.295** | -3.272 |
| `oscillator8` | 0.0008849 | 0.002749 | 0.0001313 | **9.871e-05** | 0.000446 |
| `ackley10` | 4.328 | 3.423 | **1.653** | 3.021 | 2.426 |
| `rosenbrock10` | 318 | 217.2 | **28.93** | 66.38 | 47.39 |

## 4. Calibration Ranking BM25F (`ranking-bm25f-50q.txt`, NDCG@10 à 200 évaluations × 5 graines)

| Solveur | NDCG@10 moyen | NDCG@10 max | Requêtes surrogate / essai | Allocs |
|---|---:|---:|---:|---:|
| `lshade` | 0.85859 | 0.86605 | 0 | 0 |
| `sepcma` | 0.87708 | 0.89514 | 0 | 0 |
| `brkga` | 0.80457 | 0.83320 | 0 | 0 |
| `bo` | 0.90385 | 0.91281 | 44544 | 0 |
| `sa-lshade` | 0.89606 | 0.90563 | 791 | 0 |
| `sa-sepcma` | **0.90821** | 0.91579 | 768 | 0 |

## Contrôles qualité, concurrence, intégrité et export CodinGame

- **3 suites CTest (`correctness`, `audit` V4 R1+R2 + V5/V6 deep, `multitu` couvrant tous les en-têtes V4+V5+V6)** : 100 % passées en Release (`-Werror`), **ASan+UBSan** (`GA_SANITIZE=ON`) et **TSan** (`-fsanitize=thread`).
- **Oracles indépendants V5+V6** : invariance bit-pour-bit au découpage de budgets (`SepCmaEs`, `SurrogateLShade`, `SurrogateSepCmaEs`, `MoeaD`), invariance monotone exacte et anti-overflow $10^{160}$ de `RankGpModel`, oracle k-NN $O(N^2)$ sur TSP sparse ($N = 2\,005$ et colinéaire $N = 2\,010$), oracle exhaustif Taillard $O(L \cdot m)$ pour PFSP, associativité du monoïde Time-Warp VRPTW, symétrie $K!$ GCP, oracle NDCG@k pour Ranking.
- **Export CodinGame** : `codingame/travelling_salesman.cpp` et `codingame/travelling_salesman_v5.cpp` (**99,397 octets**, `< 100 000`, compilation `-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror` sans diagnostic).
- **Intégrité vérifiée sous `python3 -O`** : `python3 -O benchmarks/v6/report.py --check` et `python3 -O tests/test_report_integrity.py`.
