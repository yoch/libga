# libga V5 + V6 : Passage à l’échelle TSP sparse ($N \le 15\,000$), sep-CMA-ES, MO/QD, Surrogates Rank-GP et 5 nouvelles applications (PFSP, VRPTW, GCP, Ranking, Surrogate)

Empilée sur la **V4 durcie** (Rounds 1 + 2 + Final), cette génération étend `libga` à **10 applications CLI** et **3 moteurs sur-modélisés** sur la même machine (`macOS-27.2.1-arm64-arm-64bit-Mach-O`, `Apple clang version 21.0.0 (clang-2100.5.3.3)`), avec **0 allocation dans la boucle chaude** vérifiée sur 100 % des essais et provenance vérifiée sur l’ensemble des en-têtes, des 6 binaires benchmarkés, des corpus et des essais bruts (`headers_digest: 8c6a3a766948b858`).

## Nouveautés V5 + V6 et durcissement d’audit

- **Moteurs génériques (`include/ga/`)** :
  - **`SepCmaEs` (`include/ga/real.hpp`)** : CMA-ES séparable en $O(n)$ mémoire/candidat avec reprise exacte en milieu de génération (`gen_cursor_`, invariant bit-pour-bit au découpage de budgets), normalisation sans écrasement sur petites boîtes (`[0, 1e-15]`), oracle de transition de génération vérifié et `has_best()`.
  - **`MapElites` & `MoeaD` (`include/ga/moqd.hpp`)** : Quality-Diversity en grille comportementale (`has_best_`, accesseurs lecture seule de l’archive, durabilité sur descripteur `NaN`) et décomposition Tchebycheff MOEA/D-DE (mating strictement intra-voisinage sans remise, Tchebycheff anti-débordement $\pm 10^{308}$, durabilité anti-NaN ; chunk-invariant avec hooks atomiques).
  - **Surrogates Rank-GP (`include/ga/surrogate.hpp`)** : `RankGpModel` Matérn-5/2 Copula Kriging (Blom symétrique exact `r + 0.625`, invariance monotone exacte, mode `standardized` sûr des subnormaux $10^{-310}$ jusqu’à $\pm 10^{308}$, prédiction `const` thread-safe via `QueryScratch`, oracle Cholesky indépendant), **`BayesOpt`** (TuRBO/DYCORS), **`SurrogateLShade`** (reprise de génération, gardes anti-débordement/Lehmer, `population_size()` exact en initialisation partielle, chunk-invariant avec horizon explicite `lpsr_evaluations > 0`) et **`SurrogateSepCmaEs`** (pool sauvegardé + reprise chunk-invariante).
- **Passage à l’échelle & 5 nouvelles applications (`include/problems/`, `apps/`)** :
  - **TSP Sparse (`include/problems/tsp.hpp`)** : grille spatiale exacte ($O(N \cdot k)$ attendu sur distributions régulières, quadratique au pire cas dégénéré ; `hypot` aux échelles $\le 10^{-150}$) sans matrice $O(N^2)$ au-delà de $N = 2\,000$ jusqu’à $N = 15\,000$ villes (même SHA-256 dense `a8b83905...` sur `--seed 611 --work 10000000`).
  - **`pfsp` (`include/problems/pfsp.hpp`)** : Flowshop de permutation (NEH $O(n^2 m)$, accélération exacte de Taillard $O(L \cdot m)$, SJOX, Iterated Greedy).
  - **`vrptw` (`include/problems/vrptw.hpp`)** : Routage à fenêtres temporelles — contrat explicite : **capacité dure (`load <= capacity`) + Time-Warp pénalisé (`dist + tw_penalty * tw`)**, `Split` DP **exact** sur les $2^{n-1}$ partitions capacité-faisables, monoïde associatif de Vidal $O(1)$, domaine numérique borné ($\le 10^{100}$) avec garde de reconstruction, statut `feasible` explicite en sortie JSON.
  - **`gcp` (`include/problems/gcp.hpp`)** : Coloration de graphes simples DIMACS (rejet explicite des self-loops, vérification stricte du nombre d’arêtes $E$, GPX de Galinier & Hao, TabuCol à delta $O(1)$ / balayage $O(N \cdot K)$ / mise à jour $O(\deg(v))$, canonicalisation/hachage invariant aux $K!$ permutations).
  - **`ranking` (`include/problems/ranking.hpp`)** : Calibration linéaire sur métrique discontinue NDCG@k (tie-break déterministe par indice, requêtes à IDCG nul exclues) avec **comptage exact des évaluations réelles `evaluate_ndcg`** sur les 6 moteurs y compris `brkga` (réserve de tick IPR/polish).

## 1. TSP Sparse ($N = 2\,500$ et $N = 4\,000$ villes, au-delà de la limite dense $N = 2\,000$)

| Instance | Villes | Budget | Local LK seul | GA V5+V6 (gain %) | Succès GPX2 | Allocs |
|---|---:|---:|---:|---:|---:|---:|
| `sparse-uniform-2500` | 2500 | 1.5 s × 3 | 373122.1 | **367977.1 (+1.379 %)** | 457 | 0 |
| `sparse-uniform-4000` | 4000 | 2.0 s × 3 | 469456.5 | **466003.0 (+0.736 %)** | 323 | 0 |

## 2. Nouveaux solveurs combinatoires (PFSP, VRPTW, GCP — vérifiés indépendamment)

| Problème / Instance | Configuration | Ablation / Référence | Résultat V5+V6 | Allocs |
|---|---|---|---|---:|
| PFSP `pfsp-50x10` (50×10) | 0.25 s × 5 | Sans LS : 2902.8 | **2892.2 (+0.364 %, min 2883)** | 0 |
| PFSP `pfsp-100x10` (100×10) | 0.40 s × 5 | Sans LS : 5780.4 | **5782.6 (-0.038 %, min 5779)** | 0 |
| VRPTW `vrptw-solomon50` ($N=50, Q=140$) | 0.30 s × 5 | Sans LS : 929.6 | **857.6 (+7.734 %, min 857.6)**, 7.0 routes, **5/5 faisables** | 0 |
| VRPTW `vrptw-solomon100` ($N=100, Q=160$) | 0.60 s × 5 | Sans LS : 2008.4 | **1519.3 (+24.195 %, min 1517.8)**, 12.0 routes, **5/5 faisables** | 0 |
| GCP `gcp-120-k10` ($V=120, E=2725, K=10$) | 0.30 s × 5 | Uniforme : 0.0 (5/5 à 0) ; Tabu seul : 0.0 | **HEA GPX+TabuCol : 0.0 conflits (5/5 à 0)** | 0 |
| GCP `gcp-dsjc140-k18` ($V=140, E=4887, K=18$) | 0.60 s × 5 | Uniforme : 1.8 (0/5 à 0) ; Tabu seul : 5.8 | **HEA GPX+TabuCol : 1.2 conflits (0/5 à 0)** | 0 |

## 3. Optimisation coûteuse sur-modélisée (150 évaluations réelles × 5 graines, minimisation)

| Benchmark | `lshade` | `sepcma` | `bo` (TuRBO Rank-GP) | `sa-lshade` | `sa-sepcma` |
|---|---:|---:|---:|---:|---:|
| `hartmann6` | -2.82 | -3.187 | **-3.289** | -3.246 | -3.268 |
| `oscillator8` | 0.0008849 | 0.002749 | 0.0002506 | **7.019e-05** | 0.0008594 |
| `ackley10` | 4.328 | 3.423 | 2.516 | 2.538 | **2.286** |
| `rosenbrock10` | 318 | 217.2 | 48.09 | 61.12 | **42.08** |

## 4. Calibration Ranking BM25F (`ranking-bm25f-50q.txt`, exactement 200 évaluations réelles × 5 graines)

| Solveur | NDCG@10 moyen | NDCG@10 max | Requêtes surrogate / essai | Allocs |
|---|---:|---:|---:|---:|
| `lshade` | 0.85859 | 0.86605 | 0 | 0 |
| `sepcma` | 0.87708 | 0.89514 | 0 | 0 |
| `brkga` | 0.80036 | 0.83142 | 0 | 0 |
| `bo` | **0.90737** | 0.91115 | 44544 | 0 |
| `sa-lshade` | 0.89869 | 0.90161 | 789 | 0 |
| `sa-sepcma` | 0.90501 | 0.91118 | 768 | 0 |

## Contrôles qualité, concurrence, intégrité et export CodinGame

- **3 suites CTest (`correctness`, `audit` V4 R1+R2+Final + V5/V6 R1+R2, `multitu` couvrant tous les en-têtes V4+V5+V6)** : 100 % passées en Release (`-Werror`), **Debug** (assertions actives), **ASan+UBSan** (`GA_SANITIZE=ON`, `-fno-sanitize-recover=undefined`, `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`) et **TSan** (`-fsanitize=thread`, `TSAN_OPTIONS=halt_on_error=1`).
- **Oracles indépendants V5+V6** : oracle `Split` VRPTW par énumération exhaustive $2^{n-1}$ + domaine borné, oracle mathématique Matérn-5/2 Cholesky / EI / LCB + Blom symétrique + subnormaux $10^{-310}$ et $\pm 10^{308}$ pour `RankGpModel`, invariance affine `[0, 1e-15]` et oracle de transition 1 génération pour `SepCmaEs`, invariance au découpage (`SepCmaEs`, `SurrogateLShade` avec `lpsr_evaluations > 0`, `SurrogateSepCmaEs`, `MoeaD`), mating strict intra-voisinage `MoeaD`, durabilité descripteur `NaN` `MapElites`, comptage exact des décodages `BRKGA-IPR`, oracle k-NN `std::hypot` sur TSP sparse (dont échelle $10^{-200}$ et colinéaire), oracle matrice 2D PFSP, rejet self-loops/dépassements GCP, oracle NDCG@k Ranking.
- **Export CodinGame** : `codingame/travelling_salesman.cpp` et `codingame/travelling_salesman_v5.cpp` (**99,397 octets**, `< 100 000`, compilation `-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror` sans diagnostic).
- **Intégrité vérifiée sous `python3 -O`** : `python3 -O benchmarks/v6/report.py --check` (en-têtes, 6 binaires, 8 corpus, recalcul de tous les agrégats depuis les essais bruts, validation, sanitizers, export) + `python3 -O benchmarks/v4/report.py --frozen --check` (snapshot historique V4 préservé) + `python3 -O tests/test_report_integrity.py` (28 mutations V6+V4 rejetées par `ValueError`).
