# libga — Moteur génétique C++17 et solveur TSP

Bibliothèque C++17 header-only d'algorithmes génétiques / mémétiques sans dépendance externe, mono-thread, à gènes contigus, zéro allocation dans la boucle chaude et opérateurs sélectionnés à la compilation.

Elle est livrée avec deux applications (voyageur de commerce hybride EAX + Held-Karp α-nearness + Lin-Kernighan 3/4-opt (5-opt configurable) + 4-opt non-séquentiel + crowding, et problème d'affectation), un export autonome prêt pour CodinGame et les campagnes de benchmarks reproductibles : voir [docs/RAPPORT-V3.md](docs/RAPPORT-V3.md) (V3 : optimisations moteur, Held-Karp, LK et crowding — **60/60 optimums exacts** sur 12 instances TSPLIB en 0,25 s, score CodinGame **201 382** rapporté), [docs/RAPPORT-V2.md](docs/RAPPORT-V2.md) (V2) et [docs/RAPPORT.md](docs/RAPPORT.md) (V1).

## Structure du dépôt

- `include/ga/core.hpp` : moteur génétique générique (`ga::Engine`, `ga::Random`, `ga::Budget`, `ga::View`).
- `include/problems/` : adaptateurs de problèmes (`tsp.hpp`, `assignment.hpp`, `historical_tsp.hpp`).
- `apps/` : exécutables CLI (`tsp.cpp`, `assignment.cpp`).
- `tests/` : tests unitaires et de propriétés C++ (`test.cpp`) + validation globale Python (`validate.py`).
- `tools/export_codingame.py` : générateur de fichier autonome C++17 sans dépendance locale.
- `codingame/` : soumissions autonomes pour [CodinGame — Travelling Salesman](https://www.codingame.com/multiplayer/optimization/travelling-salesman) (`travelling_salesman_v3.cpp`, `travelling_salesman_v2.cpp`, `versions/travelling_salesman_v1.cpp`).
- `benchmarks/` : corpus gelés (synthétiques + TSPLIB), scripts de mesure/rapport et résultats V1/V2/V3.
- `docs/` : rapports détaillés ([RAPPORT-V3.md](docs/RAPPORT-V3.md), [RAPPORT-V2.md](docs/RAPPORT-V2.md), [RAPPORT.md](docs/RAPPORT.md)).

## Compiler et utiliser

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
./build/tsp < benchmarks/data/final-uniform-300.txt
./build/tsp --work 10000000 --seed 611 --json < benchmarks/data/final-uniform-300.txt
./build/assignment 200000 291 < benchmarks/data/assignment-pb2.txt
```

**TSP** : nombre de villes, puis `x y` par ville (1 à 300). Sortie : permutation commençant en 0, avec un 0 final. La distance est euclidienne ; `--integer` utilise l'arrondi `floor(distance + 0.5)` de TSPLIB `EUC_2D`.

**Affectation** : `nombre_de_lignes nombre_de_colonnes`, puis matrice ; sortie : objectif maximisé et colonnes choisies. L'objectif historique additionne les **maxima par colonne occupée**, puis applique un plancher de zéro (ce n'est pas la somme de toutes les cases choisies).

**Budget et arrêt** : arrêt par défaut à 4,8 secondes depuis l'entrée dans `main`, saisie et préparation comprises (`--seconds` change ce délai). L'horloge est monotone. La marge de 0,2 seconde vise le budget CodinGame de 5 secondes ; elle ne protège pas contre une suspension prolongée par le système. `--work` ignore l'horloge et arrête après un nombre exact de tentatives internes. Une unité de travail est une tentative de recherche locale/réparation, une arête parcourue par EAX ou un pas du moteur : les nombres ne représentent pas des FLOP et ne sont pas interchangeables entre algorithmes.

**Options CLI de `tsp`** : `--json` écrit les mesures sur `stderr`. Options de comparaison : `--mode historical|local|ga`, `--crossover ox|eax|none`, `--population` (56 par défaut), `--neighbours` (24), `--mutation` (0,30), `--stagnation` (450), `--three-opt` (0 par défaut, couvert par la passe LK), `--lk-depth` (4 par défaut, 0..5), `--no-nonseq`, `--no-alpha`, `--alpha`, `--no-inc-dlb`, `--tournament`, `--crowding` (actif par défaut), `--no-crowding`, `--diversity`, `--no-diversity`, `--renewal` (actif par défaut), `--no-renewal`, `--no-relocation`.

## Réutiliser le cœur

Inclure `ga/core.hpp` (ou lier la cible CMake `libga::ga`). Un problème expose `size()`, `initialize(genome, rng, ordinal)`, `evaluate(genome_const)`, `crossover(parent_a_const, parent_b_const, enfant, rng, budget)` et `mutate(enfant, rng)`. Les vues sont `ga::View<T>` (pointeur et longueur, sans ownership). Le type de gène par défaut est `int` ; `using Gene = double` ou un autre type arithmétique permet une autre représentation. Les parents sont des vues constantes et le descendant dispose d'un espace distinct.

```cpp
#include "ga/core.hpp"

Problem problem(/* données */);
ga::Config config;
config.population = 32;
ga::Engine<Problem, ga::Objective::maximize> engine(problem, 123, config);
ga::Budget budget(100000);
engine.run(budget);
auto solution = engine.best(); // vue valable pendant la durée de vie du moteur
```

`improve(genome, score, rng, budget)`, `distance(a_const, b_const)` et `same(a_const, b_const)` sont facultatifs, détectés à la compilation. Sans recherche locale, l'algorithme reste purement génétique ; sans distance spécifique, il emploie la fraction de gènes différents. Une distance nulle (ou `same() == true`) signifie deux solutions équivalentes (pour les tours TSP, l'équivalence ignore sens et rotation, et `same()` conclut en $O(1)$ en moyenne sur les tours normalisés).

Le moteur supporte la sélection par tournoi (`config.tournament`, deux candidats par défaut) avec remplacement par qualité/proximité (`config.diversity`) ou par crowding déterministe (`config.crowding`, où chaque enfant remplace son parent s'il l'améliore). Il conserve une élite indépendante, élimine les doublons et renouvelle le pire quart d'emplacements distincts après stagnation (`config.renewal`). Les espaces du moteur et les espaces temporaires des deux problèmes fournis sont alloués avant les boucles ; aucun descendant ne provoque d'allocation.

`improve()` reçoit un score courant et peut le maintenir par deltas. Le moteur fait une seule évaluation complète après **toute** la recherche locale, afin de supprimer la dérive numérique. Toute fitness finale non finie est rejetée. Les adaptateurs fournis sont conçus pour un moteur à la fois.

Le flux SplitMix64 est unique et explicitement initialisé. Une graine et un budget de travail fixes produisent le même parcours et les mêmes compteurs avec le même exécutable.

## Export autonome CodinGame

La version courante générée par `tools/export_codingame.py` est [codingame/travelling_salesman.cpp](codingame/travelling_salesman.cpp) (copie figée V3.1 : [codingame/travelling_salesman_v3.cpp](codingame/travelling_salesman_v3.cpp), ~77 Ko non minifié, sous la limite CodinGame de 100 Ko). Les [V2](codingame/travelling_salesman_v2.cpp) et [V1](codingame/versions/travelling_salesman_v1.cpp) restent conservées.

```sh
python3 tools/export_codingame.py
c++ -std=c++17 -O3 codingame/travelling_salesman.cpp -o travelling-salesman
```

Le fichier généré contient le moteur et l'adaptateur TSP, n'utilise que les en-têtes standards C++17 et n'émet aucun diagnostic en usage normal. Modifier les en-têtes et régénérer plutôt qu'éditer l'export.

## Contrôles mémoire et validation

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DGA_SANITIZE=ON
cmake --build build-sanitize -j4
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize --output-on-failure
```

(Sous macOS, LeakSanitizer n'est pas activé par défaut : exécuter `ctest --test-dir build-sanitize --output-on-failure` directement.)

La validation globale (tests C++, reproductibilité sur 10 processus, export autonome, rejet d'entrées invalides et vérification exacte des optimums d'affectation `pb1`/`pb2`) ne nécessite que Python 3 standard (NumPy/SciPy sont utilisés s'ils sont installés, avec repli exact en Python pur) :

```sh
python3 tests/validate.py --build build --standalone ./travelling-salesman --output build/validation.json
```

## Refaire les mesures

Pour comparer la V3 à la V2 et rejouer les 12 instances TSPLIB, suivre le [protocole V3](docs/RAPPORT-V3.md). Les campagnes antérieures restent documentées dans [docs/RAPPORT-V2.md](docs/RAPPORT-V2.md) et [docs/RAPPORT.md](docs/RAPPORT.md).

Le corpus est déjà livré ; `benchmarks/prepare.py` peut le recréer et télécharge seulement les données TSPLIB absentes. Chaque fichier est vérifié par SHA-256 avant utilisation. Les optimums TSPLIB proviennent de la [liste officielle](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html).

```sh
# Comparaison des variantes C++ uniquement (autonome)
python3 benchmarks/run.py --binary build/tsp --split final --seconds 4.8 --seeds 5 --seed-map benchmarks/final-seeds.json --profile benchmarks/selected-profile.json --variants ga,historical,local --output benchmarks/results/reproduction.jsonl
python3 benchmarks/summarize.py benchmarks/results/reproduction.jsonl --output benchmarks/results/reproduction
```

Pour inclure également la variante historique Python (`--variants ga,historical,local,python`), NumPy/SciPy et la soumission Python archivée dans `yoch/archives-simulations-optimisation` sont requis (`--historical-source` ou variable d'environnement `GA_HISTORICAL_TSP_SOURCE`).

## Origine et archives historiques

Ce projet est issu de la modernisation d'expérimentations antérieures en algorithmes génétiques conservées dans le dépôt d'archives [`yoch/archives-simulations-optimisation`](https://github.com/yoch/archives-simulations-optimisation) (dépôt privé) :

- projet Python historique (`sources/notebook/Python/GA/ga` : problème d'affectation, variantes de croisement et de sélection) et son bundle Git d'origine (`historiques/ga-gitorious.bundle`),
- adaptation Python soumise sur CodinGame pour *Travelling Salesman* (`exercices-codingame/travelling-salesman`),
- commit de référence V1 (`a457f692130f07ea0c69fe9352d46dfbbc62e5d2`) utilisé comme base de comparaison dans [docs/RAPPORT-V2.md](docs/RAPPORT-V2.md).
