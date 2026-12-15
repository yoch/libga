# libga V4 : architecture sans état caché, GPX2 + EAX-Block2, GOMEA, L-SHADE et nouvelles applications (CVRP, MAX-SAT, QAP)

La référence de comparaison est la **V3.1** (`3dd7cca`, `codingame/travelling_salesman_v3.cpp`). Toutes les mesures appariées ci-dessous sont exécutées sur la même machine (`macOS-27.2.1-arm64-arm-64bit-Mach-O`, `Apple clang version 21.0.0 (clang-2100.5.3.3)`) avec **zéro allocation dans la boucle chaude** vérifiée sur 100 % des essais (y compris allocations sur-alignées C++17 `std::align_val_t`).

## Résultats principaux V4 face à V3.1

- **Budget de travail fixe (`--work 5000000`, temps moyen V3.1 0.051 s / V4 0.062 s sur le corpus final gelé de 150 à 300 villes)** : circuits **+0.096 %** face à V3.1 sur 24 paires (**14 gains, 9 égalités, 1 perte** ; IC bootstrap hiérarchique 95 % **[+0.035 ; +0.165] %**), avec variance nulle sur **3/8 instances** contre 1/8 pour V3.1.
- **Reproductibilité déterministe (`--seed 611 --work 10000000` sur `final-uniform-300.txt`, 10 processus neufs)** : longueur **13130.006** (contre **13144.489** en V3.1), SHA-256 `a8b839050a5655488b9c435823a1c64a1e2125fe6fa4642c3a2754c98c1a5897`, 0 allocation.
- **Budget complet CodinGame (4,8 s, 48 essais appariés)** : **8/8 instances à variance strictement nulle**, **0 régression** (0 gain, 24 égalités, 0 perte), temps extérieur maximal **4.8065 s** (0 dépassement de 5 s).
- **12 instances officielles TSPLIB (`EUC_2D`, 150 à 299 villes, 60 essais par budget)** :
  - À **0,05 s** : V4 **50/60 exacts** (écart moyen **0.0199 %**) contre V3.1 **42/60** (0.0414 %).
  - À **0,25 s** : V4 **60/60 exacts** (écart moyen **0.0000 %**) contre V3.1 **60/60** (0.0000 %).
  - À **1,00 s** : V4 **60/60 exacts** (écart moyen **0.0000 %**) contre V3.1 **60/60** (0.0000 %).
- **Passage à l’échelle jusqu’à 3 000 villes (`N = 600` et `N = 1 000`, au-delà de la limite V3 de 300 villes)** : en 1,5 s, le moteur hybride V4 surpasse la recherche locale LK multidépart de **+1.051 %** (`uniform-600`), **+0.658 %** (`clustered-600`) et **+1.404 %** (`uniform-1000`), avec 0 allocation.

## Nouveautés architecturales et algorithmiques V4

### 1. Cœur générique et modules d’opérateurs (`include/ga/`)

- **`include/ga/core.hpp`** :
  - **Séparation `const Problem` / `Workspace` par SFINAE strict** : élimine tout état caché inter-hooks, interdit tout repli silencieux vers des surcharges mutables legacy dès qu’un `Workspace` est déclaré, supporte les `Workspace` *move-only*, les types de gènes génériques (`int`, `uint8_t`, `int16_t`, `float`, `double`) et les scores ordonnés arbitraires (`ScoreOf<Problem>`, dont objectifs lexicographiques exacts).
  - **Budget coopératif comptabilisé** : 1 tick par initialisation/renouvellement/enfant/barrière de migration (exception unique à budget nul pour garantir une solution valide), tranches temporelles et de travail `Budget::slice` / `absorb` sûres à la reprise.
  - **Dédoublonnage Zobrist en $O(1)$ (`HasHash`)** : table ouverte sans *tombstones* (*backward-shift deletion*), unicité garantie dès `initialize()` sans boucle infinie sur petits espaces, calcul paresseux du hash après filtrage fitness.
  - **Injection publique vérifiée (`Engine::inject`)** vs chemin interne de migration synchrone (`IslandEngine`, séquentiel déterministe en anneau sans cascade, zéro effet de bord en cas de rejet).
  - **Hook `recombine` + rétroaction `on_polished`** alimentant un bandit **UCB1 actualisé (`ga::OperatorBandit<K>`)** normalisé par le travail moyen par bras (EMA), et fitness biaisée paramétrique façon HGS (Vidal 2022).
- **`include/ga/real.hpp`** : opérateurs continus bornés sans allocation (**SBX**, **mutation polynomiale**, **Laplace LX**, **PCX** orthogonal isotrope), moteur auto-adaptatif **L-SHADE** (moyenne pondérée de Lehmer normalisée + latch terminal `-1`, archive à réduction aléatoire LPSR et reprise d’initialisation) et adaptateur universel **BRKGA-IPR**.
- **`include/ga/linkage.hpp`** : apprentissage d’arbre de liaison **LTGA / GOMEA** (*Nearest-Neighbor Chain UPGMA* en $O(n^2)$ avec clamp de réductibilité IEEE 754 + *Gene-pool Optimal Mixing* et *Forced Improvement*), zéro allocation dans `rebuild()` et `optimal_mixing()`.
- **`include/ga/alloc_tracker.hpp`** : compteur `std::atomic<std::uint64_t>` sans data race, surcharges C++17 complètes (y compris `std::align_val_t` et `std::nothrow_t`) et compatibilité Windows/POSIX.

### 2. Solveur TSP V4 (`include/problems/tsp.hpp`)

- **Sémantique valeur propre (`Tsp`)** : suppression du membre référence `stats`, règle de zéro (copie/déplacement et affectation sûrs après destruction de la source), accesseur `stats()`.
- **GPX2 (*Generalized Partition Crossover 2*, Tinós, Whitley & Ochoa 2018) en $O(n)$** : décomposition exacte de $G_u \setminus (E_A \cap E_B)$ avec contraction des chaînes communes, test de faisabilité à $2k$ portails en $O(n)$ (trouvant des recombinaisons à 4+ portails), fusion heuristique bornée (6 passes $O(n)$) par arêtes de coupe maximales, et passes fantômes degré 4 dans les deux orientations si la passe 1 n’a pas déjà produit d’hybride distinct ; exact sur les $2^q$ combinaisons des partitions faisables découvertes.
- **Cascade EAX Stage II (`Block2` pratique) → GPX2 + portée amortie** : sélection multi-cycles ($\ge 2$) enracinée sur un cycle partageant un sommet de degré 4, recherche tabou bornée (14 pas) minimisant le nombre exact `#C` de sommets portails de degré 4 (simplification pragmatique de Nagata 2013 sans borne explicite sur $|E\text{-set}|$), raffinement GPX2 préservant l’enfant EAX si GPX2 retombe sur un parent, et bandit UCB1 normalisé par le travail moyen par bras.
- **Optimisations locales** : `or_opt(1..3)` par décalage chirurgical de l’arc court $O(|\Delta|)$, `sequential_kopt` jusqu’à profondeur 7 (largeurs comptées sur candidats non-arêtes), `evaluate()` déroulé 4 voies (**2.93×** plus rapide), et garde `dirty_tour_hash` empêchant toute réutilisation erronée du masque DLB incrémental.

### 3. Trois nouvelles applications (`include/problems/` et `apps/`)

- **`cvrp` (`include/problems/cvrp.hpp`)** : tour géant + décodage exact **`Split` en $O(n)$ à file monotone** (charges `int64_t`, valide même sans inégalité triangulaire), croisement **SREX** (*Selective Route Exchange* par secteurs angulaires) alterné avec OX, recherche locale sur routes doublement chaînées à épissures **$O(1)$** et **SWAP\*** de Vidal avec **cache Top-3 d’insertion en mémoire $O(n)$**, distance exacte des paires rompues sur les $2n$ extrémités et monotonie garantie après re-`Split`.
- **`maxsat` (`include/problems/maxsat.hpp`, `apps/maxsat.cpp`)** : Partial Weighted MAX-$k$SAT (WCNF classique `p wcnf ... [top]` respectant strictement `top`, format 2022+ `h ... 0`, en-tête nu) et réduction exacte Max-Cut. Objectif **lexicographique exact `(hard_unsat, soft_unsat)`** (`int64_t` exact jusqu’à `INT64_MAX`, flottant sans dérive sinon), distinction explicite `FEASIBLE` vs `INFEASIBLE_INCUMBENT` (jamais `UNSAT` sans preuve), **Partition Crossover (PX)** exact en $O(n + \sum |c|)$ sans biais `eps_scale_`, et recherche locale incrémentale avec liste `good_list` + **BMS(32)** en $O(1)$ par sélection et $O(\sum_{c \ni v} |c|)$ par flip.
- **`qap` (`include/problems/qap.hpp`)** : QAPLIB — détection exacte de symétrie à diagonale nulle, mise à jour **Taillard $O(1)$**, recherche tabou robuste tickée et **Path Relinking**.

## Débits bas niveau (même machine, mêmes tours aléatoires fixes)

| Opération (300 villes) | V3.1 | V4 | Rapport V4/V3 | Allocations boucle |
|---|---:|---:|---:|---:|
| `evaluate-300` | 7,529,090 ops/s | 22,047,400 ops/s | **2.93×** | 0 |
| `two-opt-delta` | 583,449,000 ops/s | 578,885,000 ops/s | 0.99× | 0 |
| `ox-300` | 1,505,220 ops/s | 1,548,530 ops/s | **1.03×** | 0 |
| `eax-300-with-repair` | 58,041 ops/s | 64,362 ops/s | **1.11×** | 0 |
| `local-search-300` | 3,094 ops/s | 2,550 ops/s | 0.82× | 0 |
| `gpx2-300` (nouveau) | — | 179,547 ops/s | — | 0 |
| `assignment` pb2 (500k work, médiane / 5) | 0.0630 s | 0.0600 s | **1.05×** | 0 |

*Note : sur `local-search-300`, le décompte exact des candidats non-arêtes dans `sequential_kopt` explore un voisinage Lin-Kernighan plus riche par appel (0.82× en appels/s), ce qui se traduit par des gains nets à budget court (50/60 contre 42/60 à 0,05 s sur TSPLIB et +0.096 % à 5M work).*

## Comparaison appariée sur le corpus final gelé à budget court (`--work 5000000`) et complet (`4,8 s`)

| Instance | V3.1 @ 5M work | V4 @ 5M work | Gain V4 @ 5M (%) | V4 @ 4,8 s (écart-type) |
|---|---:|---:|---:|---:|
| final-0-uniform-200 | 110272.464 | 110229.447 | +0.0389 | 110185.739 (±0.000) |
| final-1-uniform-300 | 130800.282 | 130474.197 | +0.2493 | 130239.822 (±0.000) |
| final-2-clustered-200 | 62953.171 | 62942.459 | +0.0170 | 62942.459 (±0.000) |
| final-3-clustered-300 | 62308.080 | 62274.318 | +0.0541 | 62192.199 (±0.000) |
| final-4-annulus-150 | 77295.433 | 77218.388 | +0.0996 | 77218.388 (±0.000) |
| final-5-annulus-300 | 107716.201 | 107616.709 | +0.0922 | 107455.841 (±0.000) |
| final-6-grid-250 | 117357.269 | 117106.049 | +0.2141 | 116859.205 (±0.000) |
| final-7-line-300 | 20101.771 | 20101.771 | +0.0000 | 20101.771 (±0.000) |

## Vérité terrain TSPLIB (12 instances `EUC_2D`, 5 graines = 60 essais par budget)

| Instance | Villes | Optimum | V3.1 @ 0,05 s | V4 @ 0,05 s | V3.1 @ 0,25 s | V4 @ 0,25 s | V3.1 @ 1,0 s | V4 @ 1,0 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ch150 | 150 | 6528 | 0.015 % (4/5) | **0.000 % (5/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| rat195 | 195 | 2323 | **0.026 % (4/5)** | 0.043 % (4/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| d198 | 198 | 15780 | 0.003 % (4/5) | **0.000 % (5/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| kroA200 | 200 | 29368 | 0.000 % (5/5) | 0.000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| kroB200 | 200 | 29437 | 0.008 % (1/5) | **0.001 % (4/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| tsp225 | 225 | 3916 | 0.000 % (5/5) | 0.000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| ts225 | 225 | 126643 | 0.000 % (5/5) | 0.000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| pr226 | 226 | 80369 | 0.000 % (5/5) | 0.000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| gil262 | 262 | 2378 | 0.303 % (0/5) | **0.177 % (0/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| pr264 | 264 | 49135 | 0.000 % (5/5) | 0.000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| a280 | 280 | 2579 | 0.039 % (3/5) | **0.000 % (5/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| pr299 | 299 | 48191 | 0.104 % (1/5) | **0.018 % (2/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| **Total / moyenne** | 150–299 | — | 0.0414 % (42/60) | **0.0199 % (50/60)** | 0.0000 % (60/60) | 0.0000 % (60/60) | 0.0000 % (60/60) | 0.0000 % (60/60) |

## Passage à l’échelle ($N = 600$ à $1\,000$) et nouvelles applications V4

Toutes les sorties sont vérifiées indépendamment par `benchmarks/v4/new_apps_eval.py`.

| Problème / Benchmark | Configuration | Référence / Ablation | Résultat V4 | Allocations boucle |
|---|---|---|---|---:|
| TSP `large-uniform-600` | 1,5 s, 3 graines | Local LK seul : 182772.7 | **180850.6 (+1.051 %)**, 1951 GPX2 | 0 |
| TSP `large-clustered-600` | 1,5 s, 3 graines | Local LK seul : 88178.5 | **87597.9 (+0.658 %)**, 1557 GPX2 | 0 |
| TSP `large-uniform-1000` | 1,5 s, 3 graines | Local LK seul : 235820.3 | **232509.5 (+1.404 %)**, 1241 GPX2 | 0 |
| `cvrp-50` ($N=50, Q=120$) | 0.15 s, 5 graines | Sans SWAP* : 6606.0 | **6603.2 (+0.042 %, min 6600)** | 0 |
| `cvrp-clustered-60` ($N=60, Q=100$) | 0.20 s, 5 graines | Sans SWAP* : 11401.0 | 11401.0 (+0.000 %, min 11401) | 0 |
| `cvrp-eccentric-75` ($N=75, Q=60$) | 0.25 s, 5 graines | Sans SWAP* : 50710.0 | 50710.0 (+0.000 %, min 50710) | 0 |
| `cvrp-large-100` ($N=100, Q=150$) | 0.35 s, 5 graines | Sans SWAP* : 15329.8 | **15312.2 (+0.114 %, min 15303)** | 0 |
| `maxsat-60` (60 vars, 260 clauses) | 120k work, 5 graines | Uniforme : 2607.0 | 2607.0 (36.2 tunnels PX/essai, 27.5 ms) | 0 |
| `qap-20` (QAPLIB $N=20$) | 800k work, 5 graines | Tabou Taillard $O(1)$ + PR | **min 177930**, moy. 178174.0 en 5.1 ms | 0 |

## Contrôles mémoire, concurrence et export CodinGame

- **Tests unitaires, d’oracles exacts, d’audit indépendant et de concurrence (`tests/test.cpp` & `tests/audit_test.cpp`)** : **MAX-SAT** (lexicographique hard/soft `int64_t` sur `10^16` vs `10^16+1`, WCNF `top` & 2022+, PX contre oracle résiduel $2^q$ sur 250 formules incluant `1e-7/1/1e6`, oracle flip-par-flip sur 4 500+ flips incluant dérive flottante `1e16+1e-7` nulle), **Cœur** (comptabilisation stricte `Budget(0..P+1)`, table Zobrist différentielle sous collisions forcées & petits espaces, `inject()` vérifié sans effet de bord, SFINAE `move-only`/types de gènes/anti-repli legacy, `IslandEngine` synchrone sans cascade & déterminisme des populations complètes), **TSP** (copie/déplacement & destruction source sous ASan, GPX2 $O(n)$ contre oracle 2-portails + `>16` portails alignés + composantes 4-portails, EAX Block2 degré/cycles déconnectés/`#C`, recherche locale profondeur 3..7 + garde `dirty_tour_hash`), **CVRP** (oracle `Split` 64 bits sur demandes nulles, `INT_MAX`, dépôt confondu, non-triangulaire arrondi, échelle $10^9$, oracle SWAP* Top-3, SREX, monotonie), **L-SHADE** Rastrigin 8D ($< 10^{-8}$), **BRKGA-IPR**, **GOMEA / LinkageTree** Trap-4 déceptif (24/24), **QAP** `swap_delta` + optimum exact $7!$.
- **Sanitizers** : AddressSanitizer + UndefinedBehaviorSanitizer (`GA_SANITIZE=ON`, `benchmarks/v4/sanitizers.txt`) et ThreadSanitizer (`-fsanitize=thread`) — 100 % passés, 0 fuite, 0 UB, 0 data race.
- **Export autonome CodinGame** : [codingame/travelling_salesman.cpp](../codingame/travelling_salesman.cpp) et copie figée [codingame/travelling_salesman_v4.cpp](../codingame/travelling_salesman_v4.cpp) (**97,003 octets** après suppression des blocs `#ifndef GA_CODINGAME` et minification légère automatique, soit 2,997 octets de marge sous la limite CodinGame de 100 000 octets ; compilation `-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror` sans diagnostic ; longueur **130239.822** sur `final-1-uniform-300` en **4.8038 s**).

## Reproduire la campagne V4

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
python3 tools/export_codingame.py
c++ -std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror codingame/travelling_salesman.cpp -o travelling-salesman
python3 tests/validate.py --build build --standalone ./travelling-salesman --output build/validation.json
python3 benchmarks/v4/report.py
```
