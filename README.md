# libga — Moteur évolutionnaire / mémétique / sur-modélisé C++17 et suite de solveurs combinatoires (V4 → V6)

Bibliothèque C++17 header-only d'algorithmes génétiques, mémétiques, multi-objectifs, Quality-Diversity et sur-modélisés sans dépendance externe, à gènes contigus, **zéro allocation dans la boucle chaude** (y compris allocations sur-alignées `std::align_val_t`), déterminisme strict à budget de travail fixe et crochets d'opérateurs résolus à la compilation.

La **génération V5 + V6** s'empile sur le cœur V4 durci et étend la bibliothèque à **10 applications CLI** :

- **Cœur générique sans état caché (`include/ga/core.hpp`)** : séparation stricte `const Problem` / `Workspace` (thread-safe, partage d'instances entre threads et îlots), dédoublonnage **Zobrist en $O(1)$** sans *tombstones*, hook `recombine` (optionnellement scoré) et dispatch `if constexpr` mutuellement exclusif acceptant un problème qui n'expose que le recombine scoré, `improve()` booléen optionnel, bandit **UCB1 actualisé (`ga::OperatorBandit<K>`)**, fitness biaisée paramétrique façon HGS et orchestrateur **multi-îlots déterministe (`ga::IslandEngine`)**.
- **Boîte à outils continue, MO/QD & surrogates (`include/ga/`)** :
  - `real.hpp` : SBX, Laplace (LX), PCX et mutation polynomiale à arithmétique anti-débordement (tout `lo <= hi` fini, y compris dégénérés, très étroits, proches de `DBL_MAX` ou `[-1e308, +1e308]`), **L-SHADE** (mémoire de Lehmer + archive + LPSR ; invariant bit-pour-bit au découpage des budgets avec horizon explicite `lpsr_evaluations > 0`, adaptatif au budget actif par défaut), **sep-CMA-ES** (reprise exacte chunk-invariante) et **BRKGA-IPR** (`Workspace` décodeur, 0 décodage redondant ; IPR heuristique à guide unique local au `Workspace`).
  - `linkage.hpp` : **Linkage Tree / GOMEA** (NN-Chain UPGMA $O(n^2)$ + GOM + repli élite FI).
  - `moqd.hpp` : **MAP-Elites** (Quality-Diversity, accesseurs lecture seule de l'archive, durabilité sur descripteur `NaN`) et **MOEA/D-DE** (décomposition Tchebycheff anti-débordement $\pm 10^{308}$, mating strict intra-voisinage ; chunk-invariant avec hooks atomiques).
  - `surrogate.hpp` : **Rank-GP Matérn-5/2** (Copula Kriging Blom symétrique exact, standardisation sûre des subnormaux $10^{-310}$ jusqu'à $\pm 10^{308}$, prédiction `const` thread-safe), **BayesOpt** (TuRBO/DYCORS), **SA-L-SHADE** (chunk-invariant avec horizon explicite `lpsr_evaluations > 0`, adaptatif par défaut) et **SA-sep-CMA-ES**.
- **Dix applications CLI prêtes à l'emploi (`include/problems/` & `apps/`)** :
  1. **`tsp`** (jusqu'à **15 000 villes** : dense $\le 2\,000$, grille spatiale sparse $O(N \cdot k)$ attendu sur distributions régulières, quadratique au pire cas dégénéré, au-delà) : EAX Stage I/II (`Block2`) + GPX2 $O(n)$ (fusion heuristique bornée à 6 passes, passes fantômes degré 4 conditionnelles) + bandit 2 bras + LK prof. 7.
  2. **`cvrp`** : `Split` Double-Double 106 bits, SREX/OX, listes $O(1)$, **SWAP\*** Top-3 + **2-opt\*** inter-routes + exploration pénalisée adaptative.
  3. **`maxsat`** : Partial Weighted MAX-$k$SAT (WCNF `top` / 2022+) et Max-Cut, séparation stricte entre mode entier exact 64 bits (`std::overflow_error` au-delà de `INT64_MAX`) et mode flottant approché Neumaier (`*_int()` lève `std::logic_error`), PX tické, `good_list` + BMS(32).
  4. **`qap`** : QAPLIB, mise à jour Taillard $O(1)$ généralisée (symétrique et asymétrique + diagonales non nulles), tabou robuste et Path Relinking.
  5. **`pfsp`** : Flowshop de permutation (NEH $O(n^2 m)$, accélération exacte de Taillard $O(L \cdot m)$, SJOX, Iterated Greedy).
  6. **`vrptw`** : Routage à fenêtres temporelles — **capacité dure (`load <= capacity`) + Time-Warp pénalisé**, `Split` DP exact sur les $2^{n-1}$ partitions capacité-faisables, monoïde associatif Time-Warp de Vidal $O(1)$, charges 64 bits, SREX, statut `feasible` explicite en JSON.
  7. **`gcp`** : Coloration de graphes simples DIMACS (rejet des self-loops, vérification du nombre d'arêtes $E$, GPX de Galinier & Hao, TabuCol à delta $O(1)$ / balayage $O(N \cdot K)$, canonicalisation/hachage invariant aux $K!$ permutations).
  8. **`ranking`** : Calibration linéaire sur métrique discontinue NDCG@k (tie-break déterministe par indice, comptage exact des appels `evaluate_ndcg` sur 6 moteurs : L-SHADE, sep-CMA-ES, BRKGA-IPR, BayesOpt, SA-L-SHADE, SA-sep-CMA-ES).
  9. **`surrogate`** : Suite boîte noire coûteuse (`hartmann6`, `oscillator8`, `ackley10`, `rosenbrock10`, `--stdin`) comparant BO / SA-L-SHADE / SA-sep-CMA-ES / L-SHADE / sep-CMA-ES.
  10. **`assignment`** : problème d'affectation historique (`const`-safe avec `Workspace`).

Voir [docs/RAPPORT-V5-V6.md](docs/RAPPORT-V5-V6.md) et [docs/RAPPORT-V4.md](docs/RAPPORT-V4.md) pour les campagnes complètes, ainsi que [docs/RAPPORT-V3.md](docs/RAPPORT-V3.md), [docs/RAPPORT-V2.md](docs/RAPPORT-V2.md) et [docs/RAPPORT.md](docs/RAPPORT.md).

## Structure du dépôt

- `include/ga/` : `core.hpp` (`Engine`, `IslandEngine`, `OperatorBandit`, `Random`, `Budget`, `View`), `real.hpp` (`LShade`, `SepCmaEs`, `BrkgaProblem`, SBX/PCX/LX), `linkage.hpp` (`LinkageTree` / GOMEA), `moqd.hpp` (MAP-Elites, MOEA/D-DE), `surrogate.hpp` (Rank-GP, BayesOpt, SA-L-SHADE, SA-sep-CMA-ES), `alloc_tracker.hpp`.
- `include/problems/` : adaptateurs `tsp.hpp`, `cvrp.hpp`, `maxsat.hpp`, `qap.hpp`, `pfsp.hpp`, `vrptw.hpp`, `gcp.hpp`, `ranking.hpp`, `assignment.hpp`, `historical_tsp.hpp`.
- `apps/` : exécutables CLI (`tsp.cpp`, `cvrp.cpp`, `maxsat.cpp`, `qap.cpp`, `pfsp.cpp`, `vrptw.cpp`, `gcp.cpp`, `ranking.cpp`, `surrogate.cpp`, `assignment.cpp`).
- `tests/` : tests unitaires, de propriétés, d'oracles exacts, d'audit indépendant, multi-TU et de concurrence C++ (`test.cpp`, `audit_test.cpp`, `multitu_a.cpp`, `multitu_b.cpp`), tests de mutations d'intégrité du rapport (`test_report_integrity.py`) et validation globale Python (`validate.py`).
- `tools/export_codingame.py` : générateur de fichier autonome C++17 sans dépendance locale (< 100 Ko).
- `codingame/` : soumissions autonomes pour *CodinGame — Travelling Salesman* (`travelling_salesman.cpp`, `travelling_salesman_v5.cpp`, `travelling_salesman_v4.cpp`, `travelling_salesman_v3.cpp`, `travelling_salesman_v2.cpp`, `versions/travelling_salesman_v1.cpp`).
- `benchmarks/` : corpus gelés (synthétiques, TSPLIB, CVRP, WCNF, QAPLIB, PFSP, VRPTW, GCP, Ranking), scripts de mesure/rapport et résultats V1 à V6.
- `docs/` : rapports détaillés ([RAPPORT-V5-V6.md](docs/RAPPORT-V5-V6.md), [RAPPORT-V4.md](docs/RAPPORT-V4.md), [RAPPORT-V3.md](docs/RAPPORT-V3.md), [RAPPORT-V2.md](docs/RAPPORT-V2.md), [RAPPORT.md](docs/RAPPORT.md)).

## Compiler et utiliser

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure

# Solveur TSP (1 à 15 000 villes, mono-moteur ou multi-îlots déterministe)
./build/tsp < benchmarks/data/final-uniform-300.txt
./build/tsp --islands 3 --work 10000000 --seed 611 --json < benchmarks/data/final-uniform-300.txt

# Applications combinatoires V4
./build/cvrp --integer --work 1500000 --seed 1 --json < benchmarks/data/cvrp-50.txt
./build/maxsat --work 150000 --seed 1 --json < benchmarks/data/maxsat-60.wcnf
./build/qap --work 800000 --seed 1 --json < benchmarks/data/qap-20.txt
./build/assignment 200000 291 < benchmarks/data/assignment-pb2.txt

# Nouvelles applications V5 + V6
./build/pfsp --work 20000 --seed 1 --json < benchmarks/data/pfsp-50x10.txt
./build/vrptw --work 50000 --seed 1 --json < benchmarks/data/vrptw-solomon50.txt
./build/gcp --work 10000 --seed 1 --json < benchmarks/data/gcp-120-k10.col
./build/ranking --solver sa-sepcma --work 200 --seed 1 --json < benchmarks/data/ranking-bm25f-50q.txt
./build/surrogate --benchmark oscillator8 --solver sa-lshade --work 150 --seed 1 --json
```

**Options CLI de `tsp`** : `--seconds` (4,8 par défaut), `--work`, `--seed`, `--integer` (arrondi `EUC_2D`), `--json`, `--mode historical|local|ga`, `--islands` (1 par défaut), `--migration-work`, `--crossover hybrid|eax|gpx2|ox|none` (`hybrid` par défaut), `--brood` (2 par défaut), `--no-block2`, `--population` (48 par défaut), `--neighbours` (24), `--mutation` (0,30), `--stagnation` (360), `--three-opt` (0), `--lk-depth` (4 par défaut, 0..7), `--no-nonseq`, `--no-alpha`, `--alpha`, `--no-inc-dlb`, `--tournament`, `--crowding`, `--diversity`, `--renewal`, `--no-relocation`.

## Réutiliser le cœur

Un problème minimal expose `size()`, `initialize(genome, rng, ordinal)`, `evaluate(genome_const)` et soit `recombine(a, b, enfant, rng, budget)` soit le couple `crossover(...)` + `mutate(...)`. Pour une réentrance complète multi-thread sans état caché, définir `struct Workspace` et `Workspace make_workspace() const` avec des crochets `const` : `ga::Engine` alloue un `Workspace` privé une seule fois à la construction et le passe automatiquement à tous les crochets `const` détectés par SFINAE (`initialize`, `evaluate`, `recombine` [optionnellement scoré, utilisable seul sans `crossover`/`mutate`] / `crossover` / `mutate`, `improve` [optionnellement booléen], `distance`, `hash`, `valid`, `on_polished`). Note : l'exigence `const` protège contre l'état partagé ordinaire mais ne garantit pas la réentrance d'un `Problem` utilisateur qui muterait des membres `mutable` ou un état global sans synchronisation. Pour le comptage global des allocations dans un exécutable multi-TU, définir `#define GA_ALLOC_TRACKER_IMPLEMENTATION` avant `#include "ga/alloc_tracker.hpp"` dans exactement une unité de traduction (surcharges globales désactivées automatiquement sous ThreadSanitizer ; les preuves « 0 allocation » proviennent des builds Release et ASan+UBSan).

### Migration V3 → V4

- **`Tsp::stats()`** : le membre référence `tsp.stats` est remplacé par les accesseurs `tsp.stats()` / `const Tsp::stats()` (sémantique valeur règle de zéro).
- **`MaxSat::evaluate()`** : retourne la structure lexicographique `MaxSatCost` (minimisée par `Engine<MaxSat, Objective::minimize>`) au lieu d'un `double` (utiliser `satisfied_weight()` / `satisfied_weight_int()` pour le poids satisfait).
- **`ga/alloc_tracker.hpp`** : nécessite `#define GA_ALLOC_TRACKER_IMPLEMENTATION` dans une seule unité de traduction pour installer les surcharges globales `operator new`/`delete`.
- **`Workspace`** : les crochets d'un problème déclarant `struct Workspace` doivent être `const` (les problèmes legacy sans `Workspace` restent mutables).

```cpp
#include "ga/core.hpp"

const Problem problem(/* données immuables */);
ga::IslandConfig icfg;
icfg.islands = 3;
icfg.base.population = 32;
ga::IslandEngine<const Problem, ga::Objective::minimize> engine(problem, 123, icfg);
ga::Budget budget(500000);
engine.run(budget);
auto solution = engine.best();
```

## Export autonome CodinGame

```sh
python3 tools/export_codingame.py
c++ -std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror codingame/travelling_salesman.cpp -o travelling-salesman
```

L'export autonome ([codingame/travelling_salesman.cpp](codingame/travelling_salesman.cpp), copie figée [codingame/travelling_salesman_v5.cpp](codingame/travelling_salesman_v5.cpp)) supprime automatiquement les blocs `#ifndef GA_CODINGAME` et applique une minification légère (commentaires et indentation) dès que le seuil de 100 Ko est atteint, pour un fichier autonome sous la limite CodinGame de 100 Ko (99 503 octets). La copie figée V4 [codingame/travelling_salesman_v4.cpp](codingame/travelling_salesman_v4.cpp) reste à 98 692 octets.

## Contrôles mémoire et validation globale

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DGA_SANITIZE=ON
cmake --build build-sanitize -j4
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize --output-on-failure

python3 tests/validate.py --build build --standalone ./travelling-salesman --output build/validation.json
```

## Origine et archives historiques

Ce projet est issu de la modernisation d'expérimentations en algorithmes génétiques conservées dans `yoch/archives-simulations-optimisation` (voir l'historique complet V1 → V6 dans `docs/`).
