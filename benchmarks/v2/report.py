#!/usr/bin/env python3
"""Generate the V2 report exclusively from recorded paired trials."""
from pathlib import Path
from collections import defaultdict
import json,random,statistics
ROOT=Path(__file__).resolve().parent
rows=[json.loads(x) for x in (ROOT/'results/final.jsonl').read_text().splitlines()]
assert len(rows)==48
by={(x['instance'],x['seed'],x['variant']):x for x in rows}
assert len(by)==48
pairs=[(by[n,s,'v1'],r) for (n,s,v),r in by.items() if v=='candidate']
assert len(pairs)==24
names=sorted({a['instance'] for a,b in pairs})
assert len(names)==8 and all(sum(a['instance']==n for a,b in pairs)==3 for n in names)
gains=[100*(1-b['length']/a['length']) for a,b in pairs]
grouped={n:[g for (a,b),g in zip(pairs,gains) if a['instance']==n] for n in names}
rng=random.Random(8163);boot=[]
for _ in range(5000):
    sample=[]
    for _ in names:
        values=grouped[rng.choice(names)];sample.append(statistics.mean(rng.choices(values,k=3)))
    boot.append(statistics.mean(sample))
boot.sort();ci=[boot[125],boot[4874]]
new=[b for a,b in pairs];wins=sum(x>1e-8 for x in gains);losses=sum(x< -1e-8 for x in gains);ties=24-wins-losses
assert all(x['loop_allocations']==0 for x in rows)
validation=json.loads((ROOT/'validation.json').read_text());san=(ROOT/'sanitizers.txt').read_text();assert 'checks passed' in san
standalone=json.loads((ROOT/'standalone.json').read_text())
summary=dict(pairs=24,instances=8,seeds_per_instance=3,mean_gain_percent=statistics.mean(gains),bootstrap95=ci,wins=wins,ties=ties,losses=losses,max_wall_v2=max(x['wall'] for x in new),over_five=sum(x['wall']>5 for x in rows),zero_hot_allocations=True,per_instance={n:statistics.mean(v) for n,v in grouped.items()})
(ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
text=['# TSP V2 : recherche 3-opt et sélection des parents','',
'La référence est la V1 du commit `a457f692130f07ea0c69fe9352d46dfbbc62e5d2` (dans `yoch/archives-simulations-optimisation`). Retour de l’utilisateur le 11 octobre 2026 : **203182 pour la V1, 203006 pour la V2**, soit **176 points gagnés (0,0866 %)**. Le meilleur score du classement indiqué est **201382** : il reste **1624 points (0,8000 % du score V2)** pour le rejoindre. Ce meilleur score connu ne constitue pas un optimum démontré. Ces résultats en ligne sont rapportés par l’utilisateur ; les mesures indépendantes ci-dessous sont locales. La provenance est conservée dans `benchmarks/v2/codingame-feedback.json`.', '',
f'La V2 produit des circuits **{statistics.mean(gains):.3f} % plus courts en moyenne** que la V1 sur 24 paires : **{wins} gains, {ties} égalités et {losses} régressions**. Les deux versions disposent de 4,8 secondes. Le temps extérieur maximal de la V2 est **{summary["max_wall_v2"]:.4f} s** ; aucun des 48 essais ne dépasse cinq secondes. Tous les circuits ont été vérifiés indépendamment et les boucles restent sans allocation.', '',
f'Intervalle bootstrap hiérarchique descriptif à 95 % : **[{ci[0]:.3f} ; {ci[1]:.3f}] %**, en rééchantillonnant les huit instances puis leurs trois graines. Le gain est modeste et dépend de la géométrie. Cette moyenne de pourcentages ne prédit pas directement le score CodinGame, qui porte sur son propre corpus.', '',
'## Changements retenus', '',
'- Une fois 2-opt et le déplacement de ville épuisés, recherche des quatre reconnexions 3-opt propres au TSP symétrique. Deux listes de huit voisins limitent les essais ; seules les transformations améliorantes sont appliquées, puis 2-opt reprend.',
'- Les variations de longueur utilisent les six extrémités des trois arêtes ; le segment concerné n’est réécrit que lorsqu’un mouvement est accepté. Les espaces temporaires existants sont réutilisés, avec vérification du budget pendant la recherche.',
'- Le choix d’un parent compare quatre candidats au lieu de deux. Ce paramètre reste générique et configurable ; le moteur réutilisable garde deux candidats par défaut, le profil TSP en demande quatre.',
'- Population 24, 24 voisins généraux, EAX, mutation 0,5, diversité active et renouvellement désactivé restent les réglages du TSP.', '',
'`--three-opt 0` désactive 3-opt ; `--three-opt 8` et `--tournament 4` reproduisent les nouveaux réglages. Les options n’existent que dans l’exécutable de travail ; le fichier autonome fixe les paramètres et reste silencieux.', '',
'## Mesures finales indépendantes', '',
'Les coordonnées, données et empreintes sont dans `benchmarks/v2`. Huit instances nouvelles, de 150 à 300 villes, utilisent les graines 1801, 1802 et 1803. Les paramètres ont été figés avant de lancer ces 48 essais. Chaque paire utilise le même cœur physique ; deux travailleurs occupent les cœurs 1 et 2. Tous les solveurs restent mono-thread.', '',
'| Instance | V1 moyenne | V2 moyenne | Gain moyen apparié (%) |', '|---|---:|---:|---:|']
for n in names:
    ps=[(a,b) for a,b in pairs if a['instance']==n]
    text.append(f'| {n} | {statistics.mean(a["length"] for a,b in ps):.3f} | {statistics.mean(b["length"] for a,b in ps):.3f} | {statistics.mean(grouped[n]):.4f} |')
text+=['','Régressions individuelles :','','| Instance | Graine | V1 | V2 | Excès (%) |','|---|---:|---:|---:|---:|']
for a,b in pairs:
    excess=100*(b['length']/a['length']-1)
    if excess>1e-8:text.append(f'| {a["instance"]} | {a["seed"]} | {a["length"]:.3f} | {b["length"]:.3f} | {excess:.4f} |')
text+=['','## Réglage et pistes écartées','','Les 96 essais de préparation utilisent six autres instances de 300 villes. La validation finale est restée distincte. Les recherches plus larges, mutations plus rares et voisins enrichis par un arbre couvrant n’ont pas été retenus. Les traces de chaque essai sont conservées dans `benchmarks/v2/results` ; les configurations expérimentales ne sont pas toutes exposées dans le code de production.','','| Phase | Référence | Variante | Paires | Gain de la variante (%) |','|---|---|---|---:|---:|']
for phase,ref,variants in [('screen','v1',['three8','three16']),('full-screen','v1',['three8','three8m05','three8p8']),('mst-screen','v1',['mst','mst3']),('selection-screen','three8',['three8t4','three8t8']),('confirm','three8',['three8t4'])]:
    rr=[json.loads(l) for p in sorted((ROOT/'results').glob(phase+'-*.jsonl')) for l in p.read_text().splitlines()]
    d={(x['instance'],x['seed'],x['variant']):x for x in rr}
    for variant in variants:
        gs=[100*(1-x['length']/d[x['instance'],x['seed'],ref]['length']) for x in rr if x['variant']==variant]
        text.append(f'| {phase} | {ref} | {variant} | {len(gs)} | {statistics.mean(gs):.4f} |')
text+=['','`three8/16` : 3-opt avec huit/seize voisins ; `m05` : mutation 0,05 ; `p8` : population huit ; `t4/t8` : tournoi de quatre/huit candidats ; `mst` : voisins enrichis par arbre couvrant ; `mst3` : cette variante avec 3-opt. Le balayage initial dure 0,8 s, celui des voisins 1,2 s ; les autres phases durent 4,8 s. Le contrôle de sélection sur une deuxième graine confirme le gain moyen du tournoi de quatre candidats.', '',
'## Validation et fichiers', '',
'- Tests C++ : permutations, élite, scores, optimums exacts sur petites tailles, doublons, coordonnées identiques, interruptions et objectif d’affectation. Les 1 155 essais supplémentaires de 3-opt couvrent explicitement ses quatre reconnexions et comparent les deltas au coût complet.',
'- AddressSanitizer, UndefinedBehaviorSanitizer et LeakSanitizer passent : `benchmarks/v2/sanitizers.txt`.',
f'- Dix processus neufs à graine 611 et budget de 10 000 000 unités donnent le même parcours et les mêmes compteurs non temporels : SHA-256 `{validation["fixed_work"]["tour_sha256"]}`. Un arrêt à l’horloge ne promet pas cette identité.',
'- L’export compile avec GCC 12 et Clang ; les deux exécutables autonomes ont été vérifiés sur 300 villes, sortie valide et aucun diagnostic. Les mesures sont dans `benchmarks/v2/standalone.json`.',
'- Nouvelle soumission : [travelling_salesman_v2.cpp](../codingame/travelling_salesman_v2.cpp). Version précédente : [travelling_salesman_v1.cpp](../codingame/versions/travelling_salesman_v1.cpp).', '',
'## Reproduire', '',
'Construire la V1 depuis le commit de référence dans une copie séparée de `yoch/archives-simulations-optimisation`, et la V2 depuis ce dépôt. Le script de comparaison exige les deux exécutables de travail (avec `--json`), pas les exports CodinGame.', '',
'```sh','cmake -S . -B build -DCMAKE_BUILD_TYPE=Release','cmake --build build -j2','ctest --test-dir build --output-on-failure','python3 tools/export_codingame.py','python3 benchmarks/v2/prepare.py','python3 benchmarks/v2/compare.py --baseline /chemin/vers/v1/build/tsp --candidate build/tsp --output benchmarks/v2/results/reproduction.jsonl','```','',
'La comparaison complète prend environ quatre minutes en séquentiel. Le rapport livré se régénère avec `python3 benchmarks/v2/report.py` à partir des traces finales conservées ; `summary.json` contient les calculs synthétiques. Les empreintes des sources et exécutables sont dans `provenance.json`. Les résultats historiques de la première campagne restent dans [RAPPORT.md](RAPPORT.md).','']
(ROOT.parents[1]/'docs/RAPPORT-V2.md').write_text('\n'.join(text));print(json.dumps(summary,indent=2))
