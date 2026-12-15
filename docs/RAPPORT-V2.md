# TSP V2 : recherche 3-opt et sélection des parents

La référence est la V1 du commit `a457f692130f07ea0c69fe9352d46dfbbc62e5d2` (dans `yoch/archives-simulations-optimisation`). Retour de l’utilisateur le 11 octobre 2026 : **203182 pour la V1, 203006 pour la V2**, soit **176 points gagnés (0,0866 %)**. Le meilleur score du classement indiqué est **201382** : il reste **1624 points (0,8000 % du score V2)** pour le rejoindre. Ce meilleur score connu ne constitue pas un optimum démontré. Ces résultats en ligne sont rapportés par l’utilisateur ; les mesures indépendantes ci-dessous sont locales. La provenance est conservée dans `benchmarks/v2/codingame-feedback.json`.

La V2 produit des circuits **0.166 % plus courts en moyenne** que la V1 sur 24 paires : **13 gains, 8 égalités et 3 régressions**. Les deux versions disposent de 4,8 secondes. Le temps extérieur maximal de la V2 est **4.8117 s** ; aucun des 48 essais ne dépasse cinq secondes. Tous les circuits ont été vérifiés indépendamment et les boucles restent sans allocation.

Intervalle bootstrap hiérarchique descriptif à 95 % : **[0.015 ; 0.358] %**, en rééchantillonnant les huit instances puis leurs trois graines. Le gain est modeste et dépend de la géométrie. Cette moyenne de pourcentages ne prédit pas directement le score CodinGame, qui porte sur son propre corpus.

## Changements retenus

- Une fois 2-opt et le déplacement de ville épuisés, recherche des quatre reconnexions 3-opt propres au TSP symétrique. Deux listes de huit voisins limitent les essais ; seules les transformations améliorantes sont appliquées, puis 2-opt reprend.
- Les variations de longueur utilisent les six extrémités des trois arêtes ; le segment concerné n’est réécrit que lorsqu’un mouvement est accepté. Les espaces temporaires existants sont réutilisés, avec vérification du budget pendant la recherche.
- Le choix d’un parent compare quatre candidats au lieu de deux. Ce paramètre reste générique et configurable ; le moteur réutilisable garde deux candidats par défaut, le profil TSP en demande quatre.
- Population 24, 24 voisins généraux, EAX, mutation 0,5, diversité active et renouvellement désactivé restent les réglages du TSP.

`--three-opt 0` désactive 3-opt ; `--three-opt 8` et `--tournament 4` reproduisent les nouveaux réglages. Les options n’existent que dans l’exécutable de travail ; le fichier autonome fixe les paramètres et reste silencieux.

## Mesures finales indépendantes

Les coordonnées, données et empreintes sont dans `benchmarks/v2`. Huit instances nouvelles, de 150 à 300 villes, utilisent les graines 1801, 1802 et 1803. Les paramètres ont été figés avant de lancer ces 48 essais. Chaque paire utilise le même cœur physique ; deux travailleurs occupent les cœurs 1 et 2. Tous les solveurs restent mono-thread.

| Instance | V1 moyenne | V2 moyenne | Gain moyen apparié (%) |
|---|---:|---:|---:|
| final-0-uniform-200 | 110264.154 | 110350.879 | -0.0787 |
| final-1-uniform-300 | 130553.233 | 130450.687 | 0.0785 |
| final-2-clustered-200 | 62945.345 | 62942.459 | 0.0046 |
| final-3-clustered-300 | 62262.826 | 62214.373 | 0.0778 |
| final-4-annulus-150 | 77757.413 | 77218.388 | 0.6932 |
| final-5-annulus-300 | 107994.616 | 107543.117 | 0.4172 |
| final-6-grid-250 | 117467.557 | 117310.200 | 0.1339 |
| final-7-line-300 | 20101.771 | 20101.771 | 0.0000 |

Régressions individuelles :

| Instance | Graine | V1 | V2 | Excès (%) |
|---|---:|---:|---:|---:|
| final-0-uniform-200 | 1801 | 110185.739 | 110445.914 | 0.2361 |
| final-1-uniform-300 | 1802 | 130442.785 | 130506.556 | 0.0489 |
| final-3-clustered-300 | 1802 | 62248.126 | 62255.480 | 0.0118 |

## Réglage et pistes écartées

Les 96 essais de préparation utilisent six autres instances de 300 villes. La validation finale est restée distincte. Les recherches plus larges, mutations plus rares et voisins enrichis par un arbre couvrant n’ont pas été retenus. Les traces de chaque essai sont conservées dans `benchmarks/v2/results` ; les configurations expérimentales ne sont pas toutes exposées dans le code de production.

| Phase | Référence | Variante | Paires | Gain de la variante (%) |
|---|---|---|---:|---:|
| screen | v1 | three8 | 6 | 0.2363 |
| screen | v1 | three16 | 6 | -0.2242 |
| full-screen | v1 | three8 | 6 | 0.2418 |
| full-screen | v1 | three8m05 | 6 | 0.0634 |
| full-screen | v1 | three8p8 | 6 | 0.2195 |
| mst-screen | v1 | mst | 6 | -0.1318 |
| mst-screen | v1 | mst3 | 6 | 0.0436 |
| selection-screen | three8 | three8t4 | 6 | 0.0687 |
| selection-screen | three8 | three8t8 | 6 | 0.0521 |
| confirm | three8 | three8t4 | 6 | 0.0578 |

`three8/16` : 3-opt avec huit/seize voisins ; `m05` : mutation 0,05 ; `p8` : population huit ; `t4/t8` : tournoi de quatre/huit candidats ; `mst` : voisins enrichis par arbre couvrant ; `mst3` : cette variante avec 3-opt. Le balayage initial dure 0,8 s, celui des voisins 1,2 s ; les autres phases durent 4,8 s. Le contrôle de sélection sur une deuxième graine confirme le gain moyen du tournoi de quatre candidats.

## Validation et fichiers

- Tests C++ : permutations, élite, scores, optimums exacts sur petites tailles, doublons, coordonnées identiques, interruptions et objectif d’affectation. Les 1 155 essais supplémentaires de 3-opt couvrent explicitement ses quatre reconnexions et comparent les deltas au coût complet.
- AddressSanitizer, UndefinedBehaviorSanitizer et LeakSanitizer passent : `benchmarks/v2/sanitizers.txt`.
- Dix processus neufs à graine 611 et budget de 10 000 000 unités donnent le même parcours et les mêmes compteurs non temporels : SHA-256 `56d2fc43436784208dee484a7d6326b4028c87ae46c48d8c7a5fedca87d8c4fa`. Un arrêt à l’horloge ne promet pas cette identité.
- L’export compile avec GCC 12 et Clang ; les deux exécutables autonomes ont été vérifiés sur 300 villes, sortie valide et aucun diagnostic. Les mesures sont dans `benchmarks/v2/standalone.json`.
- Nouvelle soumission : [travelling_salesman_v2.cpp](../codingame/travelling_salesman_v2.cpp). Version précédente : [travelling_salesman_v1.cpp](../codingame/versions/travelling_salesman_v1.cpp).

## Reproduire

Construire la V1 depuis le commit de référence dans une copie séparée de `yoch/archives-simulations-optimisation`, et la V2 depuis ce dépôt. Le script de comparaison exige les deux exécutables de travail (avec `--json`), pas les exports CodinGame.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
python3 tools/export_codingame.py
python3 benchmarks/v2/prepare.py
python3 benchmarks/v2/compare.py --baseline /chemin/vers/v1/build/tsp --candidate build/tsp --output benchmarks/v2/results/reproduction.jsonl
```

La comparaison complète prend environ quatre minutes en séquentiel. Le rapport livré se régénère avec `python3 benchmarks/v2/report.py` à partir des traces finales conservées ; `summary.json` contient les calculs synthétiques. Les empreintes des sources et exécutables sont dans `provenance.json`. Les résultats historiques de la première campagne restent dans [RAPPORT.md](RAPPORT.md).
