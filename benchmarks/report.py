#!/usr/bin/env python3
"""Build the reproducible French report from checked raw evidence; no invented scores."""
import json,statistics
from collections import defaultdict
from pathlib import Path
from summarize import load,paired,summary
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'benchmarks/results'
rows=load(RESULTS/'final.jsonl');assert len(rows)==300
s=summary(rows);by={(r['instance'],r['variant']):r for r in s}
variants=['python','historical','local','ga'];names=sorted({r['instance'] for r in rows})
assert len(names)==15 and all(by[n,v]['runs']==5 for n in names for v in variants)
comparisons={v:paired(rows,v) for v in variants[:-1]}
validation=json.loads((RESULTS/'validation.json').read_text())
ops=load(RESULTS/'operations.jsonl')
alloc=json.loads((RESULTS/'python-allocations.json').read_text())
meta=json.loads((RESULTS/'final.meta.json').read_text())
profile=json.loads((ROOT/'benchmarks/selected-profile.json').read_text())
full=load(RESULTS/'full-tuning.jsonl');confirmation=load(RESULTS/'confirmation.jsonl');screen=load(RESULTS/'screening.jsonl')
text=['# GA C++ : implémentation et résultats', '', '> Campagne V1 issue du commit `a457f692130f07ea0c69fe9352d46dfbbc62e5d2` du dépôt d’archives `yoch/archives-simulations-optimisation`. Les nouvelles optimisations et comparaisons figurent dans [RAPPORT-V2.md](RAPPORT-V2.md).', '',
'Ce rapport est généré par `benchmarks/report.py` à partir des parcours et mesures enregistrés. La bibliothèque, les deux applications et l’export autonome sont dans ce dépôt ; les codes Python historiques sont conservés dans le dépôt compagnon `yoch/archives-simulations-optimisation`.', '',
'## Résultat principal', '']
for v,label in [('python','Python historique corrigé'),('historical','traduction C++ historique'),('local','recherche locale multidépart')]:
    c=comparisons[v];lo,hi=c['bootstrap95']
    text.append(f'- Face à **{label}** : parcours **{c["mean_improvement_percent"]:.3f} % plus courts en moyenne** ; intervalle bootstrap descriptif à 95 % [{lo:.3f} ; {hi:.3f}] %. Sur 75 paires : {c["wins"]} gains, {c["ties"]} égalités, {c["losses"]} pertes.')
ga_rows=[r for r in rows if r['variant']=='ga']
text+=['',f'Les **{len(rows)} circuits** ont été validés et leurs longueurs recalculées par un vérificateur indépendant. Le GA effectue **zéro allocation dans la boucle** sur les {len(ga_rows)} essais. Son temps extérieur maximal mesuré est **{max(r["wall"] for r in ga_rows):.4f} s**, pour un délai interne de 4,8 s et un budget demandé de 5 s ; {sum(r["wall"]>5 for r in ga_rows)} dépassement(s) de 5 s constaté(s) pour le GA.', '',
'À la demande de l’utilisateur, l’évaluation finale a été réduite de dix à cinq graines par instance. Les graines conservées ont été choisies automatiquement d’après le nombre de mesures déjà réalisées et un départage prédéfini, sans utiliser les longueurs obtenues ; `benchmarks/final-seeds.json` en fixe la liste exacte. Les autres essais déjà réalisés restent livrés séparément et sont exclus des moyennes finales.\n\nLes valeurs concernent ce corpus et cette machine. Elles ne constituent pas un classement général des solveurs TSP. Les régressions individuelles et l’apport du GA par rapport à la même recherche locale figurent ci-dessous.', '',
'## Architecture et optimisations', '',
'- `include/ga/core.hpp` : moteur paramétré par problème, type de gène et sens de l’objectif. Sélection par tournoi, remplacement, élite indépendante, doublons, diversité et renouvellement optionnels. Vues constantes pour les parents ; population contiguë et descendant préalloué.',
'- Générateur SplitMix64 unique, avec tirage borné sans biais et graine explicite. Arrêt temporel monotone ou budget déterministe de tentatives ; contrôles réguliers pendant 2-opt, Or-opt, parcours EAX et réparation.',
'- `include/problems/tsp.hpp` : matrice symétrique contiguë, voisins proches, positions inverses et espaces temporaires réutilisés. Les boucles de coût et les accès aux voisins du circuit évitent la division entière modulo.',
'- 2-opt guidé par les voisins et marques d’abandon, complété par Or-opt à une ville. Les deltas coûtent O(1), une inversion ou un déplacement O(longueur du segment). Une évaluation complète après toute la recherche locale garantit un score sans dérive ; aucun recalcul complet à chaque tentative.',
'- Initialisation gloutonne, gloutonne diversifiée et aléatoire améliorée. OX et EAX disponibles. EAX décompose le graphe coloré des parents par appariement des demi-arêtes, échange un circuit alternant, puis rejoint les sous-circuits par la meilleure connexion de deux arêtes. Si la réparation est interrompue, le descendant reste égal au parent valide.',
'- Détection des circuits équivalents par leurs arêtes ; comparaison exacte, y compris rotation et inversion de sens. Le remplacement facultatif par rangs de qualité/proximité conserve le meilleur membre. Perturbation double bridge ; renouvellement partiel configurable.', '',
'## Profil retenu, réglage et ablations', '',
f'{len(screen)} essais de balayage à 0,4 s, {len(full)} essais à 4,8 s et {len(confirmation)} essais de confirmation à 4,8 s utilisent exclusivement les données de réglage. Les corpus, tailles et graines de génération sont distincts du corpus final. Profil : **population 24, 24 voisins, EAX, mutation 0,5, diversité active, renouvellement désactivé, 2-opt + Or-opt**.', '',
'Le renouvellement reste disponible mais son gain n’a pas été confirmé au budget visé ; il est désactivé par défaut. EAX donne un avantage lors du balayage court et un meilleur débit que OX à budget complet. Les différences finales entre EAX/OX et entre les politiques de diversité sont petites sur le corpus de réglage ; leur supériorité générale n’est pas établie. La recombinaison et Or-opt apportent des gains observés sur les cas difficiles de réglage.', '',
'Une valeur positive signifie que le GA de référence de la phase fait mieux que la variante privée du mécanisme. Chaque phase conserve ses options et son binaire dans ses métadonnées ; la confirmation utilise le profil sans renouvellement.', '',
'| Phase | Variante comparée | Paires | Gain moyen du GA (%) | Gains / égalités / pertes |', '|---|---|---:|---:|---|']
for label,rs,others in [('Balayage',screen,['ox','no-crossover','no-diversity','no-renewal','no-relocation']),('Budget complet',full,['ox','no-crossover','no-diversity','no-renewal','no-relocation']),('Confirmation',confirmation,['ox','no-crossover','no-diversity','renewal'])]:
    for v in others:
        c=paired(rs,v);text.append(f'| {label} | {v} | {c["pairs"]} | {c["mean_improvement_percent"]:.4f} | {c["wins"]} / {c["ties"]} / {c["losses"]} |')
text+=['',
'Le dernier changement avant les mesures finales supprime des modulos et calcule une seule moitié de la matrice symétrique ; il conserve les règles de l’algorithme. Les différences de vitesse peuvent changer le nombre d’itérations à l’horloge, mais les tests à budget de travail vérifient la stabilité avec le binaire final. Aucun paramètre n’a été choisi à partir des résultats finaux.', '',
'## Qualité sur chaque instance finale', '',
'Longueur moyenne sur cinq graines ; minimisation. Les coordonnées synthétiques sont entières mais leurs distances euclidiennes restent réelles. Les trois instances TSPLIB utilisent exclusivement les distances EUC_2D arrondies.', '',
'| Instance | Python | C++ historique | Local seul | GA | Gain GA/Python (%) | Gain GA/local (%) |', '|---|---:|---:|---:|---:|---:|---:|']
for n in names:
    means=[by[n,v]['mean'] for v in variants];gp=100*(1-means[3]/means[0]);gl=100*(1-means[3]/means[2]);text.append(f'| {n} | '+' | '.join(f'{x:.3f}' for x in means)+f' | {gp:.3f} | {gl:.3f} |')
text+=['', 'L’écart type, le minimum, le maximum et les débits par instance sont disponibles dans [instances.csv](../benchmarks/results/final/instances.csv). Les parcours complets sont dans [final.jsonl](../benchmarks/results/final.jsonl).', '',
'## Régressions et variabilité', '']
for v,label in [('python','Python'),('historical','C++ historique'),('local','local seul')]:
    reg=[(n,d) for n,d in comparisons[v]['per_instance'].items() if d < -1e-8]
    text.append(f'- Face à {label} : '+('; '.join(f'{n} ({d:.4f} %)' for n,d in sorted(reg)) if reg else 'aucune régression de moyenne par instance')+'.')
paired_rows={(r['instance'],r['seed'],r['variant']):r for r in rows}
text+=['', 'Régressions individuelles, même instance et même graine :', '', '| Référence | Instance | Graine | GA | Référence | Excès de longueur (%) |', '|---|---|---:|---:|---:|---:|']
for r in ga_rows:
    for v in variants[:-1]:
        ref=paired_rows[r['instance'],r['seed'],v]
        excess=100*(r['length']/ref['length']-1)
        if excess>1e-8:
            text.append(f'| {v} | {r["instance"]} | {r["seed"]} | {r["length"]:.3f} | {ref["length"]:.3f} | {excess:.4f} |')
text+=['',
'Les gains globaux utilisent les pourcentages par paire instance/graine, avec le même poids par instance. Le bootstrap rééchantillonne d’abord les instances puis les graines de chacune ; il ne traite pas les 75 essais comme 75 instances indépendantes. Les égalités utilisent une tolérance relative de 1e-10. Les intervalles restent descriptifs pour ce petit corpus, dont certaines familles sont corrélées.', '',
'## TSPLIB et optimums publiés', '', '| Instance | Optimum | GA minimum | GA moyenne | GA maximum | Écart moyen (%) | Optimum atteint / 5 |', '|---|---:|---:|---:|---:|---:|---:|']
for n in names:
    rs=[r for r in ga_rows if r['instance']==n]
    if 'optimum' not in rs[0]:continue
    b=by[n,'ga'];opt=rs[0]['optimum'];text.append(f'| {n} | {opt} | {b["min"]:.0f} | {b["mean"]:.1f} | {b["max"]:.0f} | {100*(b["mean"]/opt-1):.4f} | {sum(r["length"]==opt for r in rs)} |')
text+=['',
'Les données brutes compressées, URL et empreintes sont livrées. Les optimums sont vérifiés dans la [liste TSPLIB officielle](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html). Aucune distance réelle n’est comparée à un optimum entier.', '',
'## Temps, débit et allocations', '', '| Solveur | Temps moyen extérieur (s) | Maximum (s) | Dépassements de 5 s | Tentatives locales/s | Descendants ou départs/s |', '|---|---:|---:|---:|---:|---:|']
for v in variants:
    rs=[r for r in rows if r['variant']==v];text.append(f'| {v} | {statistics.mean(r["wall"] for r in rs):.4f} | {max(r["wall"] for r in rs):.4f} | {sum(r["wall"]>5 for r in rs)} | {statistics.mean(r.get("opt_attempts",0)/r["wall"] for r in rs):.0f} | {statistics.mean(r["children"]/r["wall"] for r in rs):.0f} |')
text+=['',
'Ces débits décrivent des travaux différents : une tentative aléatoire historique, une tentative guidée hybride et un départ multidépart ne sont pas équivalents. Ils ne mesurent pas un facteur d’accélération universel. Les temps CPU sont également enregistrés pour détecter une attente du système.', '',
'| Micro-opération C++ (300 villes) | Opérations/s | Allocations pendant la boucle |', '|---|---:|---:|']
for r in ops:text.append(f'| {r["operation"]} | {r["per_second"]:.0f} | {r["allocations"]} |')
text+=['',f'Le comptage C++ intercepte `operator new/new[]` ; les espaces de travail sont construits avant les boucles mesurées. Tous les essais C++ livrés ont zéro allocation pendant leur boucle. Le contrôle Python séparé avec `tracemalloc`, sur 100 générations/1 600 descendants, mesure un pic de **{alloc["peak_traced_bytes"]} octets** et {alloc["net_live_block_change"]} blocs vivants nets supplémentaires. Ce pic Python n’est pas une mesure cumulée d’allocations comparable au compteur C++ ; l’instrumentation intrusive ne participe pas aux comparaisons chronométrées.', '',
'## Réutilisation et correction', '',
'La seconde application conserve exactement l’objectif de `ht_individus.py` sur les gènes valides : somme des maxima par colonne occupée, bornée inférieurement par zéro. Les codes binaires invalides ont disparu ; les gènes désignent directement une colonne. La mutation peut changer une colonne ou échanger deux gènes. Le moteur est utilisé en maximisation, sans hook de recherche locale ni mesure de diversité spécifique.', '',
'| Données historiques | Score obtenu | Optimum indépendant |', '|---|---:|---:|']
for r in validation['assignment']:text.append(f'| {r["dataset"]} | {r["score"]:.0f} | {r["optimum"]} |')
text+=['',
'Pour pb1, l’optimum est confirmé par énumération exhaustive et par appariement. Pour pb2, les valeurs étant non négatives et la matrice carrée, le même optimum se déduit d’un appariement maximal : les lignes réalisant les maxima des colonnes occupées sont distinctes et peuvent être complétées en appariement. SciPy est utilisé seulement comme oracle de validation.', '',
'Les tests C++ exécutent 7 200 essais de croisements/recherches locales sur les tailles 1 à 90, avec interruptions à différents points ; ils testent aussi explicitement une couverture de trois triangles à réparer. Les coûts incrémentaux sont comparés aux longueurs complètes. Vingt-quatre problèmes, dont coordonnées identiques, alignement et doublons, vérifient les caches de toute la population, l’élite et une seconde exécution identique. Les petites tailles sont comparées par programmation dynamique exacte. Un troisième adaptateur de test à gènes réels valide le paramétrage du type et l’absence des hooks facultatifs.', '',
f'Le test de reproductibilité lance **{validation["fixed_work"]["repeats"]} processus neufs**, avec la graine {validation["fixed_work"]["seed"]} et {validation["fixed_work"]["work"]:,} unités de travail sur 300 villes : parcours et compteurs non temporels identiques. SHA-256 du parcours : `{validation["fixed_work"]["tour_sha256"]}`. Un arrêt à l’horloge ne garantit pas cette identité.', '',
'AddressSanitizer, UndefinedBehaviorSanitizer et LeakSanitizer passent sur le code final ; voir [sanitizers.txt](../benchmarks/results/sanitizers.txt). L’export autonome est compilé séparément et testé sans diagnostics. Les sources Python historiques (conservées dans `yoch/archives-simulations-optimisation`) sont chargées sans modification puis adaptées en mémoire : correction du cache d’élite, graines explicites, deadline globale et derniers essais bornés. La traduction C++ conserve le même algorithme, mais son RNG et ses départages de tri diffèrent de NumPy ; les comparaisons portent sur des distributions, pas sur une identité de traces entre langages.', '',
'## Protocole et reproduction', '',
f'Machine : {meta["shards"][0]["cpu"]}. Compilation : {meta["shards"][0]["compiler"]}, C++17 Release (`-O3 -DNDEBUG`), sans instructions imposées ni calcul flottant approximatif. Deux travailleurs de benchmark sont fixés aux cœurs physiques 1 et 2 ; chaque solveur reste mono-thread. Chaque paire instance/graine utilise le même cœur pour les quatre variantes, dans un ordre mélangé fixe. Les graines 1501–1505 proviennent du premier cœur, 1506–1510 du second ; cinq graines sont retenues par instance selon la liste livrée. Les processus sont neufs, avec les bibliothèques numériques Python limitées à un thread. La référence Python termine directement après avoir vidé ses sorties : le système libère sa mémoire, ce qui évite le coût variable de fermeture de NumPy/SciPy hors de la boucle mesurée. Des essais pilotes avec la fermeture normale avaient dépassé cinq secondes ; ils sont conservés séparément dans `pilot-python-teardown` et exclus des 300 comparaisons finales.', '',
'Le temps extérieur inclut création et fin du processus ; le temps interne commence au début de `main` en C++ et avant les imports NumPy/SciPy en Python. L’exécutable vise 4,8 s, ce qui laisse une marge pour le budget de 5 s. Un système qui suspend longtemps le processus peut consommer cette marge : aucun contrôle purement applicatif ne garantit un temps extérieur sous toute charge. La validation CodinGame en ligne n’a pas été effectuée ; les mesures sont locales.', '',
'```sh',
'cmake -S . -B build -DCMAKE_BUILD_TYPE=Release',
'cmake --build build -j2',
'ctest --test-dir build --output-on-failure',
'python3 tools/export_codingame.py',
'c++ -std=c++17 -O3 codingame/travelling_salesman.cpp -o travelling-salesman',
'python3 tests/validate.py --build build --standalone ./travelling-salesman --output benchmarks/results/validation-reproduite.json',
'python3 benchmarks/run.py --binary build/tsp --split final --seconds 4.8 --seeds 5 --seed-base 1501 --seed-map benchmarks/final-seeds.json --profile benchmarks/selected-profile.json --output benchmarks/results/reproduction.jsonl',
'python3 benchmarks/summarize.py benchmarks/results/reproduction.jsonl --output benchmarks/results/reproduction',
'```','',
'La reproduction séquentielle prend environ 24 minutes pour 300 essais ; les résultats à l’horloge varieront. Les essais d’ablation sont identifiés séparément et ne sont pas inclus dans les 300 essais finaux. Les empreintes des binaires, de l’adaptateur Python et du corpus sont dans les métadonnées ; l’export et les sources sont livrés pour reconstruire les exécutables.', '',
'## Références et portée', '',
'Les principes de transmission des arêtes et de réparation viennent de la famille [EAX, Nagata et Kobayashi (2013)](https://pubsonline.informs.org/doi/10.1287/ijoc.1120.0506). L’implémentation livrée est un EAX simplifié à un circuit alternant. Les [travaux de Heins, Whitley et Kerschke (2025)](https://arxiv.org/abs/2505.00803) soulignent l’importance de détecter les sous-circuits et du coût de réparation ; ici une décomposition linéaire précède la réparation et l’échéance est contrôlée à chaque boucle. Leurs raffinements complets ne sont pas implémentés.', '',
'La combinaison de recherche locale, population et contrôle de proximité reprend les principes de [recherche génétique hybride de Vidal (2022)](https://arxiv.org/abs/2012.10384), un travail portant sur le CVRP. Le présent solveur résout le TSP symétrique et n’inclut pas les contraintes ni voisinages propres au CVRP. Aucun code de ces solveurs externes n’a été intégré ; il s’agit d’une nouvelle implémentation dans le dépôt de l’utilisateur.', '']
(ROOT/'docs/RAPPORT.md').write_text('\n'.join(text))
print('Report regenerated from 300 checked trials.')
