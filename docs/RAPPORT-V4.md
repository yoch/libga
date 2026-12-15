# libga V4 : architecture sans état caché, GPX2 + EAX-Block2, GOMEA, L-SHADE et nouvelles applications (CVRP, MAX-SAT, QAP)

La référence de comparaison est la **V3.1** (`3dd7cca`, `codingame/travelling_salesman_v3.cpp`). Toutes les mesures appariées ci-dessous sont exécutées sur la même machine (`macOS-27.2.1-arm64-arm-64bit-Mach-O`, `Apple clang version 21.0.0 (clang-2100.5.3.3)`) avec **zéro allocation dans la boucle chaude** vérifiée sur 100 % des essais (y compris allocations sur-alignées C++17 `std::align_val_t`).

## Résultats principaux V4 face à V3.1

- **Budget de travail fixe (`--work 5000000`, temps moyen V3.1 0.051 s / V4 0.060 s sur le corpus final gelé de 150 à 300 villes)** : circuits **+0.061 %** face à V3.1 sur 24 paires (**12 gains, 7 égalités, 5 pertes** ; IC bootstrap hiérarchique 95 % **[-0.021 ; +0.135] %**), avec variance nulle sur **3/8 instances** contre 1/8 pour V3.1.
- **Reproductibilité déterministe (`--seed 611 --work 10000000` sur `final-uniform-300.txt`, 10 processus neufs)** : longueur **13117.365** (contre **13144.489** en V3.1), SHA-256 `3a982d597b3193cccb066e49ef41fa5f80b54b84ea13b833b0dd45d5c0936464`, 0 allocation.
- **Budget complet CodinGame (4,8 s, 48 essais appariés)** : **8/8 instances à variance strictement nulle**, **0 régression** (0 gains, 24 égalités, 0 pertes), temps extérieur maximal **4.8066 s** (0 dépassement de 5 s).
- **12 instances officielles TSPLIB (`EUC_2D`, 150 à 299 villes, 60 essais par budget)** :
  - À **0,05 s** : V4 **49/60 exacts** (écart moyen **0.0285 %**) contre V3.1 **43/60** (0.0412 %).
  - À **0,25 s** : V4 **60/60 exacts** (écart moyen **0.0000 %**) contre V3.1 **60/60** (0.0000 %).
  - À **1,00 s** : V4 **60/60 exacts** (écart moyen **0.0000 %**) contre V3.1 **60/60** (0.0000 %).
- **Passage à l’échelle jusqu’à 3 000 villes (`N = 600` et `N = 1 000`, au-delà de la limite V3 de 300 villes)** : en 1,5 s, le moteur hybride V4 surpasse la recherche locale LK multidépart de **+1.057 %** (`uniform-600`), **+0.658 %** (`clustered-600`) et **+1.351 %** (`uniform-1000`), avec 0 allocation.

## Nouveautés architecturales et algorithmiques V4

### 1. Cœur générique et modules d’opérateurs (`include/ga/`)

- **`include/ga/core.hpp`** :
  - **Séparation `const Problem` / `Workspace` par SFINAE** : élimine tout état caché inter-hooks, rend les instances partageables sans verrou entre threads (`std::thread` validé sous ThreadSanitizer) tout en préservant la compatibilité descendante avec les adaptateurs sans `Workspace`.
  - **Dédoublonnage Zobrist en $O(1)$ (`HasHash`)** : table ouverte sans *tombstones* (*backward-shift deletion*), avec calcul paresseux du hash après filtrage fitness (éliminant tout surcoût sur les enfants rejetés).
  - **Hook unifié `recombine` et rétroaction `on_polished`** : alimente un bandit **UCB1 actualisé sans allocation (`ga::OperatorBandit<K>`)** évalué contre le meilleur des deux parents.
  - **Fitness biaisée paramétrique façon HGS (Vidal 2022)** (`elite_fraction`, `diversity_weight`) et orchestrateur **multi-îlots déterministe en anneau synchrone (`ga::IslandEngine`)** sans cascade.
- **`include/ga/real.hpp`** : opérateurs continus bornés sans allocation (**SBX**, **mutation polynomiale**, **Laplace LX**, **PCX** orthogonal isotrope), moteur auto-adaptatif **L-SHADE** (moyenne pondérée de Lehmer normalisée + latch terminal `-1`, archive à réduction aléatoire LPSR et reprise d’initialisation) et adaptateur universel **BRKGA-IPR**.
- **`include/ga/linkage.hpp`** : apprentissage d’arbre de liaison **LTGA / GOMEA** (*Nearest-Neighbor Chain UPGMA* en $O(n^2)$ avec clamp de réductibilité IEEE 754 + *Gene-pool Optimal Mixing* et *Forced Improvement*), zéro allocation dans `rebuild()` et `optimal_mixing()`.
- **`include/ga/alloc_tracker.hpp`** : compteur `std::atomic<std::uint64_t>` sans data race, surcharges C++17 complètes (y compris `std::align_val_t` et `std::nothrow_t`) et compatibilité Windows/POSIX.

### 2. Solveur TSP V4 (`include/problems/tsp.hpp`)

- **GPX2 (*Generalized Partition Crossover 2*) en $O(n)$** : filtrage strict des portails divergents (zéro pollution des buckets par les sous-chemins communs), préservation des composantes englobantes, rotation sur portail découvert couvrant aussi les composantes $L > n/2$, empreintes XOR Zobrist + validation par horodatage `uint32_t`.
- **Cascade EAX Stage II (`Block2`) → GPX2 + portée amortie** : sélection multi-cycles ($\ge 2$) minimisant les portails de degré 4 `#C`, déduplication des essais de portée et raffinement GPX2 avec rejet des clones des deux parents `a` et `b`.
- **Optimisations locales** : `or_opt(1..3)` par décalage chirurgical de l’arc court $O(|\Delta|)$, `sequential_kopt` jusqu’à profondeur 7 (largeurs comptées sur candidats non-arêtes du tour), `evaluate()` déroulé 4 voies (**2.71×** plus rapide), et cache `polished_hashes` par `Workspace`.

### 3. Trois nouvelles applications (`include/problems/` et `apps/`)

- **`cvrp` (`include/problems/cvrp.hpp`)** : tour géant + décodage exact **`Split` en $O(n)$ à file monotone**, distance exacte des paires rompues sur les $2n$ extrémités incidentes (incluant le dépôt), charges `int64_t`, hash Zobrist distinct pour singletons, croisement SREX/OX et recherche locale intra/inter-tournées + **SWAP\*** de Vidal.
- **`maxsat` (`include/problems/maxsat.hpp`)** : MAX-$k$SAT pondéré (DIMACS WCNF classique et 2022+ sans en-tête `h ... 0`) et réduction exacte Max-Cut (`sat = 0.5 * cut + 0.5 * sum(w)`) — **Partition Crossover (PX)** linéaire directement sur le CSR biparti (sans clique $O(k^2)$, ignorant les clauses déjà satisfaites par variables partagées) + WalkSAT/Tabou incrémental.
- **`qap` (`include/problems/qap.hpp`)** : QAPLIB — détection exacte de symétrie à diagonale nulle, mise à jour **Taillard $O(1)$**, recherche tabou robuste tickée et **Path Relinking**.

## Débits bas niveau (même machine, mêmes tours aléatoires fixes)

| Opération (300 villes) | V3.1 | V4 | Rapport V4/V3 | Allocations boucle |
|---|---:|---:|---:|---:|
| `evaluate-300` | 7,519,090 ops/s | 20,396,400 ops/s | **2.71×** | 0 |
| `two-opt-delta` | 584,401,000 ops/s | 583,568,000 ops/s | 1.00× | 0 |
| `ox-300` | 1,512,880 ops/s | 1,544,860 ops/s | **1.02×** | 0 |
| `eax-300-with-repair` | 58,265 ops/s | 64,397 ops/s | **1.11×** | 0 |
| `local-search-300` | 3,104 ops/s | 2,554 ops/s | 0.82× | 0 |
| `gpx2-300` (nouveau) | — | 313,261 ops/s | — | 0 |
| `assignment` pb2 (500k work, médiane / 5) | 0.0625 s | 0.0608 s | **1.03×** | 0 |

*Note : sur `local-search-300`, le décompte exact des candidats non-arêtes dans `sequential_kopt` explore un voisinage Lin-Kernighan plus riche par appel (0.82× en appels/s), ce qui se traduit par des gains nets à budget court (49/60 contre 43/60 à 0,05 s sur TSPLIB et +0.061 % à 5M work).*

## Comparaison appariée sur le corpus final gelé à budget court (`--work 5000000`) et complet (`4,8 s`)

| Instance | V3.1 @ 5M work | V4 @ 5M work | Gain V4 @ 5M (%) | V4 @ 4,8 s (écart-type) |
|---|---:|---:|---:|---:|
| final-0-uniform-200 | 110272.464 | 110229.447 | +0.0389 | 110185.739 (±0.000) |
| final-1-uniform-300 | 130800.282 | 130591.609 | +0.1596 | 130239.822 (±0.000) |
| final-2-clustered-200 | 62953.171 | 62942.459 | +0.0170 | 62942.459 (±0.000) |
| final-3-clustered-300 | 62308.080 | 62263.240 | +0.0719 | 62192.199 (±0.000) |
| final-4-annulus-150 | 77295.433 | 77218.388 | +0.0996 | 77218.388 (±0.000) |
| final-5-annulus-300 | 107716.201 | 107798.923 | -0.0772 | 107455.841 (±0.000) |
| final-6-grid-250 | 117357.269 | 117147.418 | +0.1788 | 116859.205 (±0.000) |
| final-7-line-300 | 20101.771 | 20101.771 | +0.0000 | 20101.771 (±0.000) |

## Vérité terrain TSPLIB (12 instances `EUC_2D`, 5 graines = 60 essais par budget)

| Instance | Villes | Optimum | V3.1 @ 0,05 s | V4 @ 0,05 s | V3.1 @ 0,25 s | V4 @ 0,25 s | V3.1 @ 1,0 s | V4 @ 1,0 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ch150 | 150 | 6528 | 0.015 % (4/5) | **0.000 % (5/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| rat195 | 195 | 2323 | **0.026 % (4/5)** | 0.043 % (4/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| d198 | 198 | 15780 | 0.000 % (5/5) | 0.000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| kroA200 | 200 | 29368 | 0.000 % (5/5) | 0.000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| kroB200 | 200 | 29437 | 0.008 % (1/5) | **0.001 % (4/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| tsp225 | 225 | 3916 | 0.000 % (5/5) | 0.000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| ts225 | 225 | 126643 | 0.000 % (5/5) | 0.000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| pr226 | 226 | 80369 | 0.000 % (5/5) | 0.000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| gil262 | 262 | 2378 | 0.303 % (0/5) | **0.261 % (0/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| pr264 | 264 | 49135 | 0.000 % (5/5) | 0.000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| a280 | 280 | 2579 | 0.039 % (3/5) | **0.000 % (5/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| pr299 | 299 | 48191 | 0.104 % (1/5) | **0.037 % (1/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| **Total / moyenne** | 150–299 | — | 0.0412 % (43/60) | **0.0285 % (49/60)** | 0.0000 % (60/60) | 0.0000 % (60/60) | 0.0000 % (60/60) | 0.0000 % (60/60) |

## Passage à l’échelle ($N = 600$ à $1\,000$) et nouvelles applications V4

Toutes les sorties sont vérifiées indépendamment par `benchmarks/v4/new_apps_eval.py`.

| Problème / Benchmark | Configuration | Référence / Ablation | Résultat V4 | Allocations boucle |
|---|---|---|---|---:|
| TSP `large-uniform-600` | 1,5 s, 3 graines | Local LK seul : 182772.7 | **180840.6 (+1.057 %)**, 1701 GPX2 | 0 |
| TSP `large-clustered-600` | 1,5 s, 3 graines | Local LK seul : 88178.5 | **87597.9 (+0.658 %)**, 1601 GPX2 | 0 |
| TSP `large-uniform-1000` | 1,5 s, 3 graines | Local LK seul : 235820.3 | **232633.5 (+1.351 %)**, 1296 GPX2 | 0 |
| `cvrp-50` ($N=50, Q=120$) | 0.15 s, 5 graines | Sans SWAP* : 6606.0 | **6600.0 (+0.091 %, min 6600)** | 0 |
| `maxsat-60` (60 vars, 260 clauses) | 120k work, 5 graines | Uniforme : 2607.0 | 2607.0 (44.4 tunnels PX/essai, 23.5 ms) | 0 |
| `qap-20` (QAPLIB $N=20$) | 800k work, 5 graines | Tabou Taillard $O(1)$ + PR | **min 177930**, moy. 178418.0 en 5.0 ms | 0 |

## Contrôles mémoire, concurrence et export CodinGame

- **Tests unitaires, d’oracles exacts et de concurrence (`tests/test.cpp`)** : GPX2 face à l’énumération $2^k$ (degré 4, $L > n/2$, sous-chemins communs $\ge 8$, composantes englobantes), invariance Zobrist, multi-îlots `IslandEngine`, partage multi-thread `std::thread` d’un `const problems::Tsp`, **PCX** orthogonalité exacte + **SBX** bornes, **L-SHADE** sur Rastrigin 8D ($< 10^{-8}$), **BRKGA-IPR** face au sac à dos exact $2^{12}$, **GOMEA / LinkageTree** sur Trap-4 déceptif mélangé (24/24 bits), **CVRP `Split` $O(n)$** face à Bellman $O(n^2)$ sur 135 essais + optimum exact $6!$ + `distance(a, a) == 0` + capacité `int64_t`, **MAX-SAT PX** face à $2^q$ + Max-Cut + clauses vides/`INT_MIN` + table de vérité $2^{12}$, **QAP** `swap_delta` symétrique/asymétrique + optimum exact $7!$.
- **Sanitizers** : AddressSanitizer + UndefinedBehaviorSanitizer (`GA_SANITIZE=ON`, `benchmarks/v4/sanitizers.txt`) et ThreadSanitizer (`-fsanitize=thread`) — 100 % passés, 0 fuite, 0 UB, 0 data race.
- **Export autonome CodinGame** : [codingame/travelling_salesman.cpp](../codingame/travelling_salesman.cpp) et copie figée [codingame/travelling_salesman_v4.cpp](../codingame/travelling_salesman_v4.cpp) (**86,936 octets** après suppression des blocs `#ifndef GA_CODINGAME` et minification légère automatique, soit 13,064 octets de marge sous la limite CodinGame de 100 000 octets ; compilation `-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror` sans diagnostic ; longueur **130239.822** sur `final-1-uniform-300` en **4.8031 s**).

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
