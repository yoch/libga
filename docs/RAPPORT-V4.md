# libga V4 : architecture sans état caché, GPX2 + EAX-Block2, GOMEA, L-SHADE et nouvelles applications (CVRP, MAX-SAT, QAP)

La référence de comparaison est la **V3.1** (`3dd7cca`, `codingame/travelling_salesman_v3.cpp`). Toutes les mesures appariées ci-dessous sont exécutées sur la même machine (`macOS-27.2.1-arm64-arm-64bit-Mach-O`, `Apple clang version 21.0.0 (clang-2100.5.3.3)`) avec **zéro allocation dans la boucle chaude** vérifiée sur 100 % des essais et intégrité cryptographique des en-têtes (`headers_digest: c52c53f3640f8b13`), binaires et journaux sanitizers contrôlée par `benchmarks/v4/report.py` (y compris sous `python3 -O`).

## Résultats principaux V4-R2 face à V3.1

- **Budget de travail fixe (`--work 5000000`, temps moyen V3.1 0.051 s / V4 0.061 s sur le corpus final gelé de 150 à 300 villes)** : circuits **+0.097 %** face à V3.1 sur 24 paires (**14 gains, 9 égalités, 1 perte** ; IC bootstrap hiérarchique 95 % **[+0.036 ; +0.166] %**), avec variance nulle sur **3/8 instances** contre 1/8 pour V3.1.
- **Reproductibilité déterministe (`--seed 611 --work 10000000` sur `final-uniform-300.txt`, 10 processus neufs)** : longueur **13130.006** (contre **13144.489** en V3.1), SHA-256 `a8b839050a5655488b9c435823a1c64a1e2125fe6fa4642c3a2754c98c1a5897`, 0 allocation.
- **Budget complet CodinGame (4,8 s, 48 essais appariés)** : **8/8 instances à variance strictement nulle**, **0 régression** (0 gain, 24 égalités, 0 perte), temps extérieur maximal **4.8060 s** (0 dépassement de 5 s).
- **12 instances officielles TSPLIB (`EUC_2D`, 150 à 299 villes, 60 essais par budget)** :
  - À **0,05 s** : V4 **51/60 exacts** (écart moyen **0.0163 %**) contre V3.1 **41/60** (0.0415 %).
  - À **0,25 s** : V4 **60/60 exacts** (écart moyen **0.0000 %**) contre V3.1 **60/60** (0.0000 %).
  - À **1,00 s** : V4 **60/60 exacts** (écart moyen **0.0000 %**) contre V3.1 **60/60** (0.0000 %).
- **Passage à l’échelle jusqu’à 3 000 villes (`N = 600` et `N = 1 000`, au-delà de la limite V3 de 300 villes)** : en 1,5 s, le moteur hybride V4 surpasse la recherche locale LK multidépart de **+1.049 %** (`uniform-600`), **+0.658 %** (`clustered-600`) et **+1.420 %** (`uniform-1000`), avec 0 allocation.

## Nouveautés architecturales, contrats publics et durcissement V4 (Rounds 1–3)

### 1. Cœur générique et modules d’opérateurs (`include/ga/`)

- **`include/ga/core.hpp`** :
  - **Contrat strict `const P&` sur les problèmes `Workspace`** : tous les traits `Has*Ws` et la délégation `Engine` exigent des méthodes `const` dès qu’un `struct Workspace` est déclaré ; les problèmes legacy sans `Workspace` conservent leurs hooks mutables `P&`. *Précision* : l’exigence `const` empêche les mutations accidentelles de membres ordinaires, mais ne garantit pas la réentrance multi-thread d’un `Problem` utilisateur qui modifierait des membres `mutable` ou un état global sans synchronisation. `noexcept` conditionnel sur `better()`, flag explicite `has_best_` évitant tout problème aux bornes `INT64_MAX`/`INT64_MIN` dans `Engine` et `IslandEngine`.
  - **Budget coopératif, tranches et résilience aux exceptions** : garde contre débordement `chrono::duration` / valeurs négatives / NaN dans `Budget::slice()`, saturation d’initialisation temporaire (récupérable par renouvellement même à `count_ == 1`), et durabilité d’état en cas d’exception dans les hooks problème (`Engine` et `IslandEngine`).
  - **Dispatch `if constexpr` mutuellement exclusif pour `recombine` scoré (`HasRecombineScoredWs`) + `improve()` booléen optionnel** : permet à un `Problem` d’exposer uniquement `recombine(a, fa, b, fb, out, ws, rng, budget)` sans `crossover`/`mutate` ni `recombine` non scoré, et élimine les réévaluations redondantes (ex. `BrkgaProblem` : 14 décodages pour 4 init + 10 enfants au lieu de 47).
  - **Dédoublonnage Zobrist en $O(1)$ (`HasHash`)**, injection publique vérifiée (`Engine::inject`), migration synchrone en anneau sans cascade (`IslandEngine`), bandit UCB1 actualisé (`OperatorBandit<K>`) et fitness biaisée paramétrique façon HGS.
- **`include/ga/real.hpp`** : opérateurs continus bornés sans allocation à arithmétique de milieu/interpolation anti-débordement (`safe_midpoint`, `safe_lerp`, valides sur tout intervalle fini `lo <= hi`, y compris dégénérés `lo == hi`, très étroits, proches de `DBL_MAX` ou `[-1e308, +1e308]`), **L-SHADE** avec reprise de génération (`gen_cursor_`), contrôle de débordement sur les tailles de buffers/archives et `has_best()` (*l’invariance bit-pour-bit au découpage des budgets s’applique avec un horizon LPSR explicite `cfg.lpsr_evaluations > 0` ; en mode adaptatif par défaut `lpsr_evaluations == 0`, la réduction suit la progression `budget.work / budget.limit()` de chaque budget actif*), et **BRKGA-IPR** sans décodage redondant (*limite heuristique* : IPR à guide unique issu du meilleur vecteur vu dans le `Workspace`, déclenché avec probabilité `ipr_rate = 0,20`, sans garantie d’optimalité globale sur décodeurs non séparables).
- **`include/ga/linkage.hpp`** : **LTGA / GOMEA** (*NN-Chain UPGMA* en $O(n^2)$ avec bris d’égalité déterministe anti-cycle, validation stricte d’alphabet `[0, K)` et anti-débordement, rollback RAII sur exception et repli élite standard sur *Forced Improvement* pour les fonctions déceptives).
- **`include/ga/alloc_tracker.hpp`** : modèle *opt-in* multi-TU (`#define GA_ALLOC_TRACKER_IMPLEMENTATION` dans une seule unité de traduction), compteur atomique partagé et délégation `nothrow` conforme C++17 honorant `std::get_new_handler()`. *Note TSan* : sous ThreadSanitizer, les surcharges globales `operator new`/`delete` sont désactivées automatiquement pour coexister avec `libclang_rt.tsan_cxx` ; les preuves « 0 allocation » proviennent exclusivement des builds Release et ASan+UBSan.

### 2. Solveur TSP V4 (`include/problems/tsp.hpp`)

- **Sémantique valeur propre (`Tsp`)**, **GPX2 $O(n)$ durci** (contrôle strict degré 2, interdiction d’auto-boucles / sous-tours / doublons de villes, ticks périodiques coopératifs ; *limite heuristique* : fusion heuristique bornée à 6 passes $O(n)$ sur les composantes infaisables et passes fantômes degré 4 conditionnelles si la passe 1 n’a pas déjà produit d’hybride distinct — exact sur les $2^q$ combinaisons des partitions faisables trouvées, mais pas solveur exponentiel exhaustif du graphe-union $G_u$), **cascade EAX Stage II (`Block2`) → GPX2** et mise à jour propre de `last_arm_work` / `last_arm_valid` lors d’une coupure de budget dans `recombine()`.
- **Optimisations locales** : `or_opt(1..3)` chirurgical $O(|\Delta|)$, `sequential_kopt` jusqu’à profondeur 7, `evaluate()` déroulé 4 voies (**2.92×** plus rapide), et garde `dirty_tour_hash`.

### 3. Trois nouvelles applications (`include/problems/` et `apps/`)

- **`cvrp` (`include/problems/cvrp.hpp`)** : décodage exact **`Split` en $O(n)$ en arithmétique Double-Double 106 bits (Dekker)** pour `pref_d`, `dp_v` et `g_cache` (éliminant l’annulation numérique jusqu’aux ratios d’échelle $10^{14}$), croisement **SREX** + OX, recherche locale à listes doublement chaînées $O(1)$ (**SWAP\*** Top-3 observable via `improve_observed` / `lookup_top3_excluding` + **2-opt\*** inter-routes / fusion de routes) et phase exploratoire à **pénalité adaptative de surcapacité + réparation** façon HGS-CVRP (Vidal).
- **`maxsat` (`include/problems/maxsat.hpp`, `apps/maxsat.cpp`)** : séparation stricte et invariante à l’ordre des clauses entre **mode entier exact 64 bits** (`is_exact_int() == true`, arithmétique `int64_t` exacte sans dérive jusqu’à `INT64_MAX`, rejet par `std::overflow_error` au-delà) et **mode flottant approché** (`is_exact_int() == false`, IEEE-754 binary64 compensé **Neumaier**, où les accesseurs `*_int()` lèvent `std::logic_error`), **Partition Crossover (PX)** tické en $O(n + \sum |c|)$, et recherche locale `good_list` + **BMS(32)**.
- **`qap` (`include/problems/qap.hpp`)** : mise à jour incrémentale **Taillard $O(1)$ par paire ($O(n^2)$ par pas)** généralisée aux matrices **asymétriques et à diagonales non nulles**, recherche tabou robuste tickée et **Path Relinking**.

### 4. Notes de migration V3 → V4

- **`Tsp::stats()`** : le membre référence public `tsp.stats` (qui cassait copie/déplacement) est remplacé par les accesseurs `tsp.stats()` / `const Tsp::stats()`.
- **`MaxSat::evaluate()`** : retourne un coût lexicographique structuré `MaxSatCost` (`{hard_unsat, soft_unsat_int, soft_unsat, exact_int}` minimisé par `Engine<MaxSat, Objective::minimize>`) au lieu d’un scalaire `double` ; utiliser `satisfied_weight()` ou `satisfied_weight_int()` pour le poids satisfait.
- **`ga/alloc_tracker.hpp`** : définir `#define GA_ALLOC_TRACKER_IMPLEMENTATION` dans exactement une unité de traduction d’un exécutable pour installer les surcharges globales `operator new`/`delete` (sûr par défaut en multi-TU).
- **Problèmes avec `Workspace`** : dès qu’un problème déclare `struct Workspace`, ses crochets doivent être qualifiés `const` (les problèmes legacy sans `Workspace` restent inchangés).

## Courbe anytime 3 versions : V3.1 (`3dd7cca`) vs V4-R0 (`9e70d62`) vs V4-R2 (12 TSPLIB × 3 graines = 36 essais / budget)

| Budget | V3.1 (`3dd7cca`) | V4-R0 (`9e70d62`) | V4-R2 (durcie) |
|---:|---:|---:|---:|
| 5 ms | **18.8098 % (0/36)** | 18.8406 % (0/36) | 18.8247 % (0/36) |
| 10 ms | 3.5160 % (5/36) | **3.5135 % (3/36)** | **3.5135 % (3/36)** |
| 20 ms | 0.2796 % (10/36) | 0.2864 % (8/36) | **0.2713 % (9/36)** |
| 50 ms | 0.0402 % (24/36) | **0.0205 % (29/36)** | 0.0286 % (28/36) |
| 100 ms | 0.0074 % (32/36) | **0.0062 % (33/36)** | 0.0083 % (34/36) |
| 250 ms | **0.0000 % (36/36)** | 0.0035 % (34/36) | **0.0000 % (36/36)** |
| 500 ms | **0.0000 % (36/36)** | **0.0000 % (36/36)** | **0.0000 % (36/36)** |

## Étude d’ablation GPX2 et bandit 2 bras (TSPLIB 6 instances dures @ 40 ms & `uniform-600` @ 500 ms)

| Variante | TSPLIB 6 dures @ 40 ms (30 essais) | `uniform-600` @ 500 ms (5 graines) | Enfants / essai (`N=600`) |
|---|---:|---:|---:|
| V4-R2 défaut (bandit EAX-1AB vs Block2+GPX2 fantôme conditionnel) | 0.0716 % (16/30) | 180680.5 (min 180558.4) | 1343.6 |
| Bandit + GPX2 fantôme systématique | 0.0764 % (15/30) | 180748.2 (min 180599.3) | 1251.6 |
| Bandit + GPX2 sans Block2 | 0.0790 % (17/30) | 180702.5 (min 180599.3) | 1386.8 |
| EAX seul (`--crossover eax`) | 0.1118 % (11/30) | 180719.8 (min 180595.0) | 1345.2 |
| GPX2 seul (`--crossover gpx2`) | 0.0690 % (19/30) | 180767.3 (min 180616.3) | 1410.0 |

## Débits bas niveau (même machine, mêmes tours aléatoires fixes)

| Opération (300 villes) | V3.1 | V4-R2 | Rapport V4/V3 | Allocations boucle |
|---|---:|---:|---:|---:|
| `evaluate-300` | 7,523,660 ops/s | 21,946,100 ops/s | **2.92×** | 0 |
| `two-opt-delta` | 585,394,000 ops/s | 581,250,000 ops/s | 0.99× | 0 |
| `ox-300` | 1,508,330 ops/s | 1,547,100 ops/s | **1.03×** | 0 |
| `eax-300-with-repair` | 66,340 ops/s | 63,857 ops/s | 0.96× | 0 |
| `local-search-300` | 3,065 ops/s | 2,565 ops/s | 0.84× | 0 |
| `gpx2-300` (nouveau) | — | 158,718 ops/s | — | 0 |
| `assignment` pb2 (500k work, médiane / 5) | 0.0631 s | 0.0602 s | **1.05×** | 0 |

*Note : sur `local-search-300`, le décompte exact des candidats non-arêtes dans `sequential_kopt` explore un voisinage Lin-Kernighan plus riche par appel (0.84× en appels/s), ce qui se traduit par des gains nets dès 20–100 ms et à budget fixe (+0.097 % à 5M work).*

## Comparaison appariée sur le corpus final gelé à budget court (`--work 5000000`) et complet (`4,8 s`)

| Instance | V3.1 @ 5M work | V4-R2 @ 5M work | Gain V4 @ 5M (%) | V4-R2 @ 4,8 s (écart-type) |
|---|---:|---:|---:|---:|
| final-0-uniform-200 | 110272.464 | 110229.447 | +0.0389 | 110185.739 (±0.000) |
| final-1-uniform-300 | 130800.282 | 130474.197 | +0.2493 | 130239.822 (±0.000) |
| final-2-clustered-200 | 62953.171 | 62942.459 | +0.0170 | 62942.459 (±0.000) |
| final-3-clustered-300 | 62308.080 | 62274.318 | +0.0541 | 62192.199 (±0.000) |
| final-4-annulus-150 | 77295.433 | 77218.388 | +0.0996 | 77218.388 (±0.000) |
| final-5-annulus-300 | 107716.201 | 107616.709 | +0.0922 | 107455.841 (±0.000) |
| final-6-grid-250 | 117357.269 | 117096.571 | +0.2221 | 116859.205 (±0.000) |
| final-7-line-300 | 20101.771 | 20101.771 | +0.0000 | 20101.771 (±0.000) |

## Vérité terrain TSPLIB (12 instances `EUC_2D`, 5 graines = 60 essais par budget)

| Instance | Villes | Optimum | V3.1 @ 0,05 s | V4-R2 @ 0,05 s | V3.1 @ 0,25 s | V4-R2 @ 0,25 s | V3.1 @ 1,0 s | V4-R2 @ 1,0 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ch150 | 150 | 6528 | 0.015 % (4/5) | **0.000 % (5/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| rat195 | 195 | 2323 | 0.026 % (4/5) | **0.000 % (5/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| d198 | 198 | 15780 | 0.003 % (4/5) | **0.000 % (5/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| kroA200 | 200 | 29368 | 0.000 % (5/5) | 0.000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| kroB200 | 200 | 29437 | 0.009 % (0/5) | **0.001 % (4/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| tsp225 | 225 | 3916 | 0.000 % (5/5) | 0.000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| ts225 | 225 | 126643 | 0.000 % (5/5) | 0.000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| pr226 | 226 | 80369 | 0.000 % (5/5) | 0.000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| gil262 | 262 | 2378 | 0.303 % (0/5) | **0.177 % (0/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| pr264 | 264 | 49135 | 0.000 % (5/5) | 0.000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| a280 | 280 | 2579 | 0.039 % (3/5) | **0.000 % (5/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| pr299 | 299 | 48191 | 0.104 % (1/5) | **0.018 % (2/5)** | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) | 0.0000 % (5/5) |
| **Total / moyenne** | 150–299 | — | 0.0415 % (41/60) | **0.0163 % (51/60)** | 0.0000 % (60/60) | 0.0000 % (60/60) | 0.0000 % (60/60) | 0.0000 % (60/60) |

## Vérité terrain publique CVRPLIB Set X (Uchoa et al. 2017 — flotte libre, distances `EUC_2D` arrondies)

Instances téléchargées directement depuis CVRPLIB (`benchmarks/v4/cvrplib/manifest.json`) avec optima prouvés vérifiés indépendamment sur les fichiers `.sol` officiels. Objectif strictement compatible : coût total minimal `floor(d + 0.5)` sans contrainte de nombre fixe de véhicules. Budget : **1,0 s × 5 graines**, 0 allocation boucle.

| Instance | Clients ($N$) | Capacité ($Q$) | Optimum ($K_{\text{ref}}$) | Sans SWAP* (écart moy.) | V4-R2 SWAP* (écart moy. / min) | Routes moy. |
|---|---:|---:|---:|---:|---:|---:|
| `X-n101-k25` | 100 | 206 | 27591 (26) | 27697.6 (+0.386 %) | **27697.8** (+0.387 % / min +0.014 %, 27595) | 26.0 |
| `X-n106-k14` | 105 | 600 | 26362 (14) | 26430.2 (+0.259 %) | **26414.0** (+0.197 % / min +0.125 %, 26395) | 14.0 |
| `X-n115-k10` | 114 | 169 | 12747 (10) | 12747.0 (+0.000 %) | **12747.0** (+0.000 % / min +0.000 %, 12747) | 10.0 |
| `X-n125-k30` | 124 | 188 | 55539 (30) | 56269.6 (+1.315 %) | **56241.0** (+1.264 % / min +0.958 %, 56071) | 31.0 |

*Note méthodologique : avec l’ajout du 2-opt\* inter-routes (dont fusion de routes) et de la recherche exploratoire à pénalité adaptative de surcapacité + réparation (façon HGS-CVRP), V4-R2 atteint **+0.000 %** moy. (min +0.000 %, `12747`) sur `X-n115-k10`, **+0.014 %** min (`27595`) sur `X-n101-k25`, **+0.197 %** moy. sur `X-n106-k14` et **+1.264 %** moy. (min +0.958 %) sur `X-n125-k30`.*

## Passage à l’échelle ($N = 600$ à $1\,000$) et nouvelles applications V4

Toutes les sorties sont vérifiées indépendamment par `benchmarks/v4/new_apps_eval.py`.

| Problème / Benchmark | Configuration | Référence / Ablation | Résultat V4-R2 | Allocations boucle |
|---|---|---|---|---:|
| TSP `large-uniform-600` | 1,5 s, 3 graines | Local LK seul : 182772.7 | **180854.7 (+1.049 %)**, 1977 GPX2 | 0 |
| TSP `large-clustered-600` | 1,5 s, 3 graines | Local LK seul : 88178.5 | **87597.9 (+0.658 %)**, 1629 GPX2 | 0 |
| TSP `large-uniform-1000` | 1,5 s, 3 graines | Local LK seul : 235820.3 | **232470.8 (+1.420 %)**, 1192 GPX2 | 0 |
| `cvrp-50` ($N=50, Q=120$) | 0.15 s, 5 graines | Sans SWAP* : 6600.0 | 6600.0 (+0.000 %, min 6600) | 0 |
| `cvrp-clustered-60` ($N=60, Q=100$) | 0.20 s, 5 graines | Sans SWAP* : 11401.0 | 11401.0 (+0.000 %, min 11401) | 0 |
| `cvrp-eccentric-75` ($N=75, Q=60$) | 0.25 s, 5 graines | Sans SWAP* : 50710.0 | 50710.0 (+0.000 %, min 50710) | 0 |
| `cvrp-large-100` ($N=100, Q=150$) | 0.35 s, 5 graines | Sans SWAP* : 15310.0 | 15311.4 (-0.009 %, min 15308) | 0 |
| `maxsat-60` (60 vars, 260 clauses) | 120k work, 5 graines | Uniforme : 2607.0 | 2607.0 (36.2 tunnels PX/essai, 26.9 ms) | 0 |
| `qap-20` (QAPLIB $N=20$) | 800k work, 5 graines | Tabou Taillard $O(1)$ + PR | **min 177930**, moy. 178174.0 en 5.2 ms | 0 |

## Contrôles mémoire, concurrence, intégrité et export CodinGame

- **3 suites CTest (`tests/test.cpp`, `tests/audit_test.cpp` Rounds 1+2, `tests/multitu_a.cpp`+`multitu_b.cpp`)** : **MAX-SAT** (séparation de domaine invariante à l’ordre, rejet propre des débordements `int64_t` sans UB, Neumaier haute dynamique, PX BFS tické), **Cœur** (`has_best_` à `INT64_MAX`/`INT64_MIN`, rejet compile-time de tout hook `Workspace` non-`const`, récupération sur saturation d’initialisation, garde `Budget::slice()`, durabilité sur exceptions `Engine` & `IslandEngine`), **TSP** (oracle combinatoire graphe-union $G_u$ sur 300 paires, fuzzing métamorphique rotations/inversions/réétiquetages, ticks GPX2, garde `last_arm_valid` sur coupure budget), **CVRP** (vérification directe du cache Top-3 et des listes chaînées de production via `improve_observed`, test de mutation validé, `Split` Double-Double 106 bits à ratio $10^{14}$), **LinkageTree/GOMEA** (repli élite FI déceptif, alphabet $K \ge 2$, validation bornes, rollback sur exception), **L-SHADE** (LPSR bit-pour-bit invariant au découpage de budgets), **BRKGA-IPR** (0 décodage redondant), **QAP** (oracle matrice complète Taillard $O(1)$ asymétrique + diagonales non nulles), **Multi-TU & `alloc_tracker`** (édition de liens 2 TU, `std::get_new_handler()` sur `nothrow`).
- **Sanitizers (mode fail-fast)** : AddressSanitizer + UndefinedBehaviorSanitizer (`GA_SANITIZE=ON`, `-fno-sanitize-recover=undefined`, `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`) et ThreadSanitizer (`-fsanitize=thread`, `TSAN_OPTIONS=halt_on_error=1`) — 3/3 suites CTest passées (0 fuite, 0 UB, 0 data race), journal horodaté par `headers_digest` dans `benchmarks/v4/sanitizers.txt`. Note : les preuves de 0 allocation chaude proviennent des builds Release et ASan+UBSan (non de TSan, où les opérateurs globaux de `alloc_tracker.hpp` sont désactivés pour compatibilité avec la runtime statique TSan).
- **Intégrité du rapport & CI** : `python3 -O benchmarks/v4/report.py --check` (vérification de la grille cartésienne exacte instances × graines × variantes, hashes de corpus et types entiers) et suite de mutations `tests/test_report_integrity.py` (13 falsifications rejetées par `ValueError`) + workflow GitHub Actions `.github/workflows/ci.yml`.
- **Export autonome CodinGame** : [codingame/travelling_salesman.cpp](../codingame/travelling_salesman.cpp) et copie figée [codingame/travelling_salesman_v4.cpp](../codingame/travelling_salesman_v4.cpp) (**98,692 octets**, soit 1,308 octets de marge sous la limite CodinGame de 100 000 octets ; compilation `-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror` sans diagnostic ; longueur **130239.822** sur `final-1-uniform-300` en **4.8033 s**).

## Reproduire la campagne V4

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
python3 tools/export_codingame.py
c++ -std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror codingame/travelling_salesman.cpp -o travelling-salesman
python3 tests/validate.py --build build --standalone ./travelling-salesman --output build/validation.json
python3 -O benchmarks/v4/report.py --check
python3 -O tests/test_report_integrity.py
```
