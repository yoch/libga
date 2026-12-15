# libga — Moteur évolutionnaire / mémétique C++17 et suite de solveurs combinatoires (V4)

Bibliothèque C++17 header-only d'algorithmes génétiques, mémétiques et d'optimisation en boîte grise/noire sans dépendance externe, à gènes contigus, **zéro allocation dans la boucle chaude** (y compris allocations sur-alignées `std::align_val_t`), déterminisme strict à budget de travail fixe et crochets d'opérateurs résolus à la compilation.

La **version 4** étend l'architecture et les solveurs bien au-delà du TSP initial :

- **Cœur générique sans état caché (`include/ga/core.hpp`)** : séparation `const Problem` / `Workspace` (thread-safe, partage d'instances entre threads et îlots), dédoublonnage **Zobrist en $O(1)$** par table ouverte sans *tombstones*, hook `recombine` éliminant les collisions croisement/mutation, bandit **UCB1 actualisé (`ga::OperatorBandit<K>`)**, fitness biaisée paramétrique façon HGS (Vidal) et orchestrateur **multi-îlots déterministe (`ga::IslandEngine`)**.
- **Boîte à outils continue & clés aléatoires (`include/ga/real.hpp`)** : croisements **SBX**, **Laplace (LX)**, **PCX** multi-parents orthogonal et mutation polynomiale à arithmétique anti-débordement (`lo <= hi` finis arbitraires, y compris dégénérés, très étroits, proches de `DBL_MAX` ou `[-1e308, +1e308]`), évolution différentielle auto-adaptative **L-SHADE** (mémoire de Lehmer + archive + LPSR ; invariant bit-pour-bit au découpage des budgets avec horizon explicite `lpsr_evaluations > 0`, adaptatif au budget actif par défaut) et adaptateur universel **BRKGA-IPR** (sans décodage redondant ; IPR heuristique à guide unique local au `Workspace`).
- **Apprentissage de liaisons discret (`include/ga/linkage.hpp`)** : **Linkage Tree / GOMEA** (*Nearest-Neighbor Chain UPGMA* en $O(n^2)$ sur l'information mutuelle empirique + *Gene-pool Optimal Mixing* et *Forced Improvement*).
- **Cinq applications CLI prêtes à l'emploi** :
  1. **`tsp`** (`include/problems/tsp.hpp`, jusqu'à **3 000 villes**) : cascade hybride **EAX Stage I/II (`Block2` tabou minimisant `#C`) + GPX2 (*Generalized Partition Crossover 2*, Tinós et al. 2018) en $O(n)$** (fusion heuristique bornée à 6 passes et passes fantômes degré 4 conditionnelles), bandit UCB1 normalisé par travail par bras, candidats $\alpha$-nearness de Held-Karp, Or-opt(1..3) en $O(|\Delta|)$, Lin-Kernighan jusqu'à profondeur 7 et 4-opt non-séquentiel.
  2. **`cvrp`** (`include/problems/cvrp.hpp`) : routage de véhicules capacitaire hybride HGS — tour géant, décodage exact **`Split` en $O(n)$ à file monotone** (Double-Double 106 bits + charges `int64_t`), croisement **SREX** (*Selective Route Exchange*) / OX, recherche locale sur routes doublement chaînées à épissures $O(1)$ (**SWAP\*** Top-3 + **2-opt\*** inter-routes) et exploration adaptative pénalisée + réparation.
  3. **`maxsat`** (`include/problems/maxsat.hpp`) : Partial Weighted MAX-$k$SAT (DIMACS WCNF classique avec `top`, format 2022+ `h ... 0`, en-tête nu) et réduction Max-Cut — objectif **lexicographique `(hard_unsat, soft_unsat)`** séparant strictement le **mode entier exact 64 bits** (`int64_t` exact sans dérive jusqu'à `INT64_MAX`, rejet par `std::overflow_error` au-delà) du **mode flottant approché** (IEEE-754 binary64 compensé Neumaier, `*_int()` lève `std::logic_error`), **Partition Crossover (PX)** exact en $O(n + \sum |c|)$ et WalkSAT/Tabou incrémental avec `good_list` + BMS(32) en $O(1)$ par sélection.
  4. **`qap`** (`include/problems/qap.hpp`) : Problème d'Affectation Quadratique (QAPLIB) — matrice de deltas **Taillard en $O(1)$** par paire, recherche tabou robuste et **Path Relinking**.
  5. **`assignment`** (`include/problems/assignment.hpp`) : problème d'affectation historique purement génétique (`const`-safe avec `Workspace` et Zobrist $O(1)$).

Voir [docs/RAPPORT-V4.md](docs/RAPPORT-V4.md) pour la campagne complète V4, ainsi que [docs/RAPPORT-V3.md](docs/RAPPORT-V3.md), [docs/RAPPORT-V2.md](docs/RAPPORT-V2.md) et [docs/RAPPORT.md](docs/RAPPORT.md).

## Structure du dépôt

- `include/ga/` : `core.hpp` (`Engine`, `IslandEngine`, `OperatorBandit`, `Random`, `Budget`, `View`), `real.hpp` (`LShade`, `BrkgaProblem`, SBX/PCX/LX), `linkage.hpp` (`LinkageTree` / GOMEA), `alloc_tracker.hpp`.
- `include/problems/` : adaptateurs `tsp.hpp`, `cvrp.hpp`, `maxsat.hpp`, `qap.hpp`, `assignment.hpp`, `historical_tsp.hpp`.
- `apps/` : exécutables CLI (`tsp.cpp`, `cvrp.cpp`, `maxsat.cpp`, `qap.cpp`, `assignment.cpp`).
- `tests/` : tests unitaires, de propriétés, d'oracles exacts, d'audit indépendant, multi-TU et de concurrence C++ (`test.cpp`, `audit_test.cpp`, `multitu_a.cpp`, `multitu_b.cpp`), tests de mutations d'intégrité du rapport (`test_report_integrity.py`) et validation globale Python (`validate.py`).
- `tools/export_codingame.py` : générateur de fichier autonome C++17 sans dépendance locale (< 100 Ko).
- `codingame/` : soumissions autonomes pour *CodinGame — Travelling Salesman* (`travelling_salesman.cpp`, `travelling_salesman_v4.cpp`, `travelling_salesman_v3.cpp`, `travelling_salesman_v2.cpp`, `versions/travelling_salesman_v1.cpp`).
- `benchmarks/` : corpus gelés (synthétiques, TSPLIB, CVRP, WCNF, QAPLIB), scripts de mesure/rapport et résultats V1 à V4.
- `docs/` : rapports détaillés ([RAPPORT-V4.md](docs/RAPPORT-V4.md), [RAPPORT-V3.md](docs/RAPPORT-V3.md), [RAPPORT-V2.md](docs/RAPPORT-V2.md), [RAPPORT.md](docs/RAPPORT.md)).

## Compiler et utiliser

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure

# Solveur TSP (1 à 3 000 villes, mono-moteur ou multi-îlots déterministe)
./build/tsp < benchmarks/data/final-uniform-300.txt
./build/tsp --islands 3 --work 10000000 --seed 611 --json < benchmarks/data/final-uniform-300.txt

# Nouvelles applications V4
./build/cvrp --integer --work 1500000 --seed 1 --json < benchmarks/data/cvrp-50.txt
./build/maxsat --work 150000 --seed 1 --json < benchmarks/data/maxsat-60.wcnf
./build/qap --work 800000 --seed 1 --json < benchmarks/data/qap-20.txt
./build/assignment 200000 291 < benchmarks/data/assignment-pb2.txt
```

**Options CLI de `tsp`** : `--seconds` (4,8 par défaut), `--work`, `--seed`, `--integer` (arrondi `EUC_2D`), `--json`, `--mode historical|local|ga`, `--islands` (1 par défaut), `--migration-work`, `--crossover hybrid|eax|gpx2|ox|none` (`hybrid` par défaut), `--brood` (2 par défaut), `--no-block2`, `--population` (48 par défaut), `--neighbours` (24), `--mutation` (0,30), `--stagnation` (360), `--three-opt` (0), `--lk-depth` (4 par défaut, 0..7), `--no-nonseq`, `--no-alpha`, `--alpha`, `--no-inc-dlb`, `--tournament`, `--crowding`, `--diversity`, `--renewal`, `--no-relocation`.

## Réutiliser le cœur

Un problème minimal expose `size()`, `initialize(genome, rng, ordinal)`, `evaluate(genome_const)` et soit `recombine(a, b, enfant, rng, budget)` soit le couple `crossover(...)` + `mutate(...)`. Pour une réentrance complète multi-thread sans état caché, définir `struct Workspace` et `Workspace make_workspace() const` avec des crochets `const` : `ga::Engine` alloue un `Workspace` privé une seule fois à la construction et le passe automatiquement à tous les crochets `const` détectés par SFINAE (`initialize`, `evaluate`, `recombine` [optionnellement scoré, utilisable seul sans `crossover`/`mutate`] / `crossover` / `mutate`, `improve` [optionnellement booléen], `distance`, `hash`, `valid`, `on_polished`). Note : l'exigence `const` protège contre l'état partagé ordinaire mais ne garantit pas la réentrance d'un `Problem` utilisateur qui muterait des membres `mutable` ou un état global sans synchronisation. Pour le comptage global des allocations dans un exécutable multi-TU, définir `#define GA_ALLOC_TRACKER_IMPLEMENTATION` avant `#include "ga/alloc_tracker.hpp"` dans exactement une unité de traduction (désactivé automatiquement sous ThreadSanitizer).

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

L'export V4 ([codingame/travelling_salesman.cpp](codingame/travelling_salesman.cpp), copie figée [codingame/travelling_salesman_v4.cpp](codingame/travelling_salesman_v4.cpp)) supprime automatiquement les blocs `#ifndef GA_CODINGAME` et applique une minification légère (commentaires et indentation) dès que le seuil de 100 Ko est atteint, pour un fichier autonome sous la limite CodinGame de 100 Ko (98 692 octets).

## Contrôles mémoire et validation globale

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DGA_SANITIZE=ON
cmake --build build-sanitize -j4
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize --output-on-failure

python3 tests/validate.py --build build --standalone ./travelling-salesman --output build/validation.json
```

## Origine et archives historiques

Ce projet est issu de la modernisation d'expérimentations en algorithmes génétiques conservées dans `yoch/archives-simulations-optimisation` (voir l'historique complet V1 → V2 → V3 → V4 dans `docs/`).
