# GA C++ : implémentation et résultats

> Campagne V1 issue du commit `a457f692130f07ea0c69fe9352d46dfbbc62e5d2` du dépôt d’archives `yoch/archives-simulations-optimisation`. Les nouvelles optimisations et comparaisons figurent dans [RAPPORT-V2.md](RAPPORT-V2.md).

Ce rapport est généré par `benchmarks/report.py` à partir des parcours et mesures enregistrés. La bibliothèque, les deux applications et l’export autonome sont dans ce dépôt ; les codes Python historiques sont conservés dans le dépôt compagnon `yoch/archives-simulations-optimisation`.

## Résultat principal

- Face à **Python historique corrigé** : parcours **9.740 % plus courts en moyenne** ; intervalle bootstrap descriptif à 95 % [5.172 ; 15.565] %. Sur 75 paires : 66 gains, 9 égalités, 0 pertes.
- Face à **traduction C++ historique** : parcours **6.435 % plus courts en moyenne** ; intervalle bootstrap descriptif à 95 % [2.682 ; 12.011] %. Sur 75 paires : 58 gains, 17 égalités, 0 pertes.
- Face à **recherche locale multidépart** : parcours **0.528 % plus courts en moyenne** ; intervalle bootstrap descriptif à 95 % [0.148 ; 0.974] %. Sur 75 paires : 33 gains, 41 égalités, 1 pertes.

Les **300 circuits** ont été validés et leurs longueurs recalculées par un vérificateur indépendant. Le GA effectue **zéro allocation dans la boucle** sur les 75 essais. Son temps extérieur maximal mesuré est **4.8134 s**, pour un délai interne de 4,8 s et un budget demandé de 5 s ; 0 dépassement(s) de 5 s constaté(s) pour le GA.

À la demande de l’utilisateur, l’évaluation finale a été réduite de dix à cinq graines par instance. Les graines conservées ont été choisies automatiquement d’après le nombre de mesures déjà réalisées et un départage prédéfini, sans utiliser les longueurs obtenues ; `benchmarks/final-seeds.json` en fixe la liste exacte. Les autres essais déjà réalisés restent livrés séparément et sont exclus des moyennes finales.

Les valeurs concernent ce corpus et cette machine. Elles ne constituent pas un classement général des solveurs TSP. Les régressions individuelles et l’apport du GA par rapport à la même recherche locale figurent ci-dessous.

## Architecture et optimisations

- `include/ga/core.hpp` : moteur paramétré par problème, type de gène et sens de l’objectif. Sélection par tournoi, remplacement, élite indépendante, doublons, diversité et renouvellement optionnels. Vues constantes pour les parents ; population contiguë et descendant préalloué.
- Générateur SplitMix64 unique, avec tirage borné sans biais et graine explicite. Arrêt temporel monotone ou budget déterministe de tentatives ; contrôles réguliers pendant 2-opt, Or-opt, parcours EAX et réparation.
- `include/problems/tsp.hpp` : matrice symétrique contiguë, voisins proches, positions inverses et espaces temporaires réutilisés. Les boucles de coût et les accès aux voisins du circuit évitent la division entière modulo.
- 2-opt guidé par les voisins et marques d’abandon, complété par Or-opt à une ville. Les deltas coûtent O(1), une inversion ou un déplacement O(longueur du segment). Une évaluation complète après toute la recherche locale garantit un score sans dérive ; aucun recalcul complet à chaque tentative.
- Initialisation gloutonne, gloutonne diversifiée et aléatoire améliorée. OX et EAX disponibles. EAX décompose le graphe coloré des parents par appariement des demi-arêtes, échange un circuit alternant, puis rejoint les sous-circuits par la meilleure connexion de deux arêtes. Si la réparation est interrompue, le descendant reste égal au parent valide.
- Détection des circuits équivalents par leurs arêtes ; comparaison exacte, y compris rotation et inversion de sens. Le remplacement facultatif par rangs de qualité/proximité conserve le meilleur membre. Perturbation double bridge ; renouvellement partiel configurable.

## Profil retenu, réglage et ablations

390 essais de balayage à 0,4 s, 128 essais à 4,8 s et 30 essais de confirmation à 4,8 s utilisent exclusivement les données de réglage. Les corpus, tailles et graines de génération sont distincts du corpus final. Profil : **population 24, 24 voisins, EAX, mutation 0,5, diversité active, renouvellement désactivé, 2-opt + Or-opt**.

Le renouvellement reste disponible mais son gain n’a pas été confirmé au budget visé ; il est désactivé par défaut. EAX donne un avantage lors du balayage court et un meilleur débit que OX à budget complet. Les différences finales entre EAX/OX et entre les politiques de diversité sont petites sur le corpus de réglage ; leur supériorité générale n’est pas établie. La recombinaison et Or-opt apportent des gains observés sur les cas difficiles de réglage.

Une valeur positive signifie que le GA de référence de la phase fait mieux que la variante privée du mécanisme. Chaque phase conserve ses options et son binaire dans ses métadonnées ; la confirmation utilise le profil sans renouvellement.

| Phase | Variante comparée | Paires | Gain moyen du GA (%) | Gains / égalités / pertes |
|---|---|---:|---:|---|
| Balayage | ox | 30 | 0.0214 | 3 / 22 / 5 |
| Balayage | no-crossover | 30 | 0.2428 | 7 / 21 / 2 |
| Balayage | no-diversity | 30 | 0.0144 | 4 / 22 / 4 |
| Balayage | no-renewal | 30 | -0.0007 | 1 / 27 / 2 |
| Balayage | no-relocation | 30 | 0.1556 | 10 / 18 / 2 |
| Budget complet | ox | 16 | -0.0005 | 0 / 15 / 1 |
| Budget complet | no-crossover | 16 | 0.0225 | 6 / 9 / 1 |
| Budget complet | no-diversity | 16 | 0.0013 | 2 / 13 / 1 |
| Budget complet | no-renewal | 16 | -0.0005 | 0 / 15 / 1 |
| Budget complet | no-relocation | 16 | 0.1258 | 8 / 8 / 0 |
| Confirmation | ox | 6 | -0.0013 | 0 / 5 / 1 |
| Confirmation | no-crossover | 6 | 0.1170 | 2 / 3 / 1 |
| Confirmation | no-diversity | 6 | -0.0013 | 0 / 5 / 1 |
| Confirmation | renewal | 6 | -0.0013 | 0 / 5 / 1 |

Le dernier changement avant les mesures finales supprime des modulos et calcule une seule moitié de la matrice symétrique ; il conserve les règles de l’algorithme. Les différences de vitesse peuvent changer le nombre d’itérations à l’horloge, mais les tests à budget de travail vérifient la stabilité avec le binaire final. Aucun paramètre n’a été choisi à partir des résultats finaux.

## Qualité sur chaque instance finale

Longueur moyenne sur cinq graines ; minimisation. Les coordonnées synthétiques sont entières mais leurs distances euclidiennes restent réelles. Les trois instances TSPLIB utilisent exclusivement les distances EUC_2D arrondies.

| Instance | Python | C++ historique | Local seul | GA | Gain GA/Python (%) | Gain GA/local (%) |
|---|---:|---:|---:|---:|---:|---:|
| a280 | 3204.400 | 2958.600 | 2608.600 | 2579.000 | 19.517 | 1.135 |
| ch150 | 7392.400 | 7103.000 | 6542.800 | 6532.200 | 11.636 | 0.162 |
| final-circle-150 | 2976.520 | 2581.363 | 2581.363 | 2581.363 | 13.276 | 0.000 |
| final-circle-300 | 4789.574 | 4556.763 | 2744.507 | 2744.507 | 42.698 | 0.000 |
| final-circle-50 | 2515.645 | 2515.645 | 2515.645 | 2515.645 | 0.000 | 0.000 |
| final-clustered-150 | 4492.319 | 4580.899 | 4279.913 | 4275.297 | 4.831 | 0.108 |
| final-clustered-300 | 6034.904 | 5756.730 | 5467.825 | 5318.595 | 11.869 | 2.729 |
| final-clustered-50 | 3455.576 | 3348.814 | 3332.821 | 3332.821 | 3.552 | 0.000 |
| final-line-150 | 1980.276 | 1980.088 | 1979.041 | 1979.041 | 0.062 | 0.000 |
| final-line-300 | 2145.855 | 2002.879 | 2000.896 | 2000.896 | 6.755 | 0.000 |
| final-line-50 | 1967.439 | 1967.347 | 1967.347 | 1967.347 | 0.005 | 0.000 |
| final-uniform-150 | 10580.587 | 10352.455 | 9591.505 | 9458.804 | 10.602 | 1.384 |
| final-uniform-300 | 15647.877 | 14638.554 | 13392.572 | 13146.695 | 15.984 | 1.836 |
| final-uniform-50 | 6507.209 | 6301.936 | 6250.046 | 6250.046 | 3.952 | 0.000 |
| pr226 | 88263.000 | 84776.800 | 80828.800 | 80369.000 | 8.944 | 0.569 |

L’écart type, le minimum, le maximum et les débits par instance sont disponibles dans [instances.csv](../benchmarks/results/final/instances.csv). Les parcours complets sont dans [final.jsonl](../benchmarks/results/final.jsonl).

## Régressions et variabilité

- Face à Python : aucune régression de moyenne par instance.
- Face à C++ historique : aucune régression de moyenne par instance.
- Face à local seul : aucune régression de moyenne par instance.

Régressions individuelles, même instance et même graine :

| Référence | Instance | Graine | GA | Référence | Excès de longueur (%) |
|---|---|---:|---:|---:|---:|
| local | ch150 | 1507 | 6549.000 | 6544.000 | 0.0764 |

Les gains globaux utilisent les pourcentages par paire instance/graine, avec le même poids par instance. Le bootstrap rééchantillonne d’abord les instances puis les graines de chacune ; il ne traite pas les 75 essais comme 75 instances indépendantes. Les égalités utilisent une tolérance relative de 1e-10. Les intervalles restent descriptifs pour ce petit corpus, dont certaines familles sont corrélées.

## TSPLIB et optimums publiés

| Instance | Optimum | GA minimum | GA moyenne | GA maximum | Écart moyen (%) | Optimum atteint / 5 |
|---|---:|---:|---:|---:|---:|---:|
| a280 | 2579 | 2579 | 2579.0 | 2579 | 0.0000 | 5 |
| ch150 | 6528 | 6528 | 6532.2 | 6549 | 0.0643 | 4 |
| pr226 | 80369 | 80369 | 80369.0 | 80369 | 0.0000 | 5 |

Les données brutes compressées, URL et empreintes sont livrées. Les optimums sont vérifiés dans la [liste TSPLIB officielle](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html). Aucune distance réelle n’est comparée à un optimum entier.

## Temps, débit et allocations

| Solveur | Temps moyen extérieur (s) | Maximum (s) | Dépassements de 5 s | Tentatives locales/s | Descendants ou départs/s |
|---|---:|---:|---:|---:|---:|
| python | 4.8283 | 4.8554 | 0 | 73223 | 6085 |
| historical | 4.7855 | 4.7943 | 0 | 8425985 | 702148 |
| local | 4.8055 | 4.8114 | 0 | 81683605 | 3120 |
| ga | 4.8056 | 4.8134 | 0 | 77492301 | 6179 |

Ces débits décrivent des travaux différents : une tentative aléatoire historique, une tentative guidée hybride et un départ multidépart ne sont pas équivalents. Ils ne mesurent pas un facteur d’accélération universel. Les temps CPU sont également enregistrés pour détecter une attente du système.

| Micro-opération C++ (300 villes) | Opérations/s | Allocations pendant la boucle |
|---|---:|---:|
| evaluate-300 | 2446280 | 0 |
| two-opt-delta | 51388800 | 0 |
| ox-300 | 312911 | 0 |
| eax-300-with-repair | 1432 | 0 |
| local-search-300 | 151 | 0 |

Le comptage C++ intercepte `operator new/new[]` ; les espaces de travail sont construits avant les boucles mesurées. Tous les essais C++ livrés ont zéro allocation pendant leur boucle. Le contrôle Python séparé avec `tracemalloc`, sur 100 générations/1 600 descendants, mesure un pic de **109763 octets** et 261 blocs vivants nets supplémentaires. Ce pic Python n’est pas une mesure cumulée d’allocations comparable au compteur C++ ; l’instrumentation intrusive ne participe pas aux comparaisons chronométrées.

## Réutilisation et correction

La seconde application conserve exactement l’objectif de `ht_individus.py` sur les gènes valides : somme des maxima par colonne occupée, bornée inférieurement par zéro. Les codes binaires invalides ont disparu ; les gènes désignent directement une colonne. La mutation peut changer une colonne ou échanger deux gènes. Le moteur est utilisé en maximisation, sans hook de recherche locale ni mesure de diversité spécifique.

| Données historiques | Score obtenu | Optimum indépendant |
|---|---:|---:|
| pb1 | 44 | 44 |
| pb2 | 217 | 217 |

Pour pb1, l’optimum est confirmé par énumération exhaustive et par appariement. Pour pb2, les valeurs étant non négatives et la matrice carrée, le même optimum se déduit d’un appariement maximal : les lignes réalisant les maxima des colonnes occupées sont distinctes et peuvent être complétées en appariement. SciPy est utilisé seulement comme oracle de validation.

Les tests C++ exécutent 7 200 essais de croisements/recherches locales sur les tailles 1 à 90, avec interruptions à différents points ; ils testent aussi explicitement une couverture de trois triangles à réparer. Les coûts incrémentaux sont comparés aux longueurs complètes. Vingt-quatre problèmes, dont coordonnées identiques, alignement et doublons, vérifient les caches de toute la population, l’élite et une seconde exécution identique. Les petites tailles sont comparées par programmation dynamique exacte. Un troisième adaptateur de test à gènes réels valide le paramétrage du type et l’absence des hooks facultatifs.

Le test de reproductibilité lance **10 processus neufs**, avec la graine 611 et 10,000,000 unités de travail sur 300 villes : parcours et compteurs non temporels identiques. SHA-256 du parcours : `b23d9f5f903f09e573683a6a77c5171614319bb4771c364d6cd6967f16a2a059`. Un arrêt à l’horloge ne garantit pas cette identité.

AddressSanitizer, UndefinedBehaviorSanitizer et LeakSanitizer passent sur le code final ; voir [sanitizers.txt](../benchmarks/results/sanitizers.txt). L’export autonome est compilé séparément et testé sans diagnostics. Les sources Python historiques (conservées dans `yoch/archives-simulations-optimisation`) sont chargées sans modification puis adaptées en mémoire : correction du cache d’élite, graines explicites, deadline globale et derniers essais bornés. La traduction C++ conserve le même algorithme, mais son RNG et ses départages de tri diffèrent de NumPy ; les comparaisons portent sur des distributions, pas sur une identité de traces entre langages.

## Protocole et reproduction

Machine : Intel(R) Core(TM) i7-3770 CPU @ 3.40GHz. Compilation : g++ (Ubuntu 12.4.0-2ubuntu1~24.04.1) 12.4.0, C++17 Release (`-O3 -DNDEBUG`), sans instructions imposées ni calcul flottant approximatif. Deux travailleurs de benchmark sont fixés aux cœurs physiques 1 et 2 ; chaque solveur reste mono-thread. Chaque paire instance/graine utilise le même cœur pour les quatre variantes, dans un ordre mélangé fixe. Les graines 1501–1505 proviennent du premier cœur, 1506–1510 du second ; cinq graines sont retenues par instance selon la liste livrée. Les processus sont neufs, avec les bibliothèques numériques Python limitées à un thread. La référence Python termine directement après avoir vidé ses sorties : le système libère sa mémoire, ce qui évite le coût variable de fermeture de NumPy/SciPy hors de la boucle mesurée. Des essais pilotes avec la fermeture normale avaient dépassé cinq secondes ; ils sont conservés séparément dans `pilot-python-teardown` et exclus des 300 comparaisons finales.

Le temps extérieur inclut création et fin du processus ; le temps interne commence au début de `main` en C++ et avant les imports NumPy/SciPy en Python. L’exécutable vise 4,8 s, ce qui laisse une marge pour le budget de 5 s. Un système qui suspend longtemps le processus peut consommer cette marge : aucun contrôle purement applicatif ne garantit un temps extérieur sous toute charge. La validation CodinGame en ligne n’a pas été effectuée ; les mesures sont locales.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
python3 tools/export_codingame.py
c++ -std=c++17 -O3 codingame/travelling_salesman.cpp -o travelling-salesman
python3 tests/validate.py --build build --standalone ./travelling-salesman --output benchmarks/results/validation-reproduite.json
python3 benchmarks/run.py --binary build/tsp --split final --seconds 4.8 --seeds 5 --seed-base 1501 --seed-map benchmarks/final-seeds.json --profile benchmarks/selected-profile.json --output benchmarks/results/reproduction.jsonl
python3 benchmarks/summarize.py benchmarks/results/reproduction.jsonl --output benchmarks/results/reproduction
```

La reproduction séquentielle prend environ 24 minutes pour 300 essais ; les résultats à l’horloge varieront. Les essais d’ablation sont identifiés séparément et ne sont pas inclus dans les 300 essais finaux. Les empreintes des binaires, de l’adaptateur Python et du corpus sont dans les métadonnées ; l’export et les sources sont livrés pour reconstruire les exécutables.

## Références et portée

Les principes de transmission des arêtes et de réparation viennent de la famille [EAX, Nagata et Kobayashi (2013)](https://pubsonline.informs.org/doi/10.1287/ijoc.1120.0506). L’implémentation livrée est un EAX simplifié à un circuit alternant. Les [travaux de Heins, Whitley et Kerschke (2025)](https://arxiv.org/abs/2505.00803) soulignent l’importance de détecter les sous-circuits et du coût de réparation ; ici une décomposition linéaire précède la réparation et l’échéance est contrôlée à chaque boucle. Leurs raffinements complets ne sont pas implémentés.

La combinaison de recherche locale, population et contrôle de proximité reprend les principes de [recherche génétique hybride de Vidal (2022)](https://arxiv.org/abs/2012.10384), un travail portant sur le CVRP. Le présent solveur résout le TSP symétrique et n’inclut pas les contraintes ni voisinages propres au CVRP. Aucun code de ces solveurs externes n’a été intégré ; il s’agit d’une nouvelle implémentation dans le dépôt de l’utilisateur.
