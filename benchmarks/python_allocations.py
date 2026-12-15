#!/usr/bin/env python3
"""Separate, intrusive Python allocation measurement. Never used in time comparisons.
Tracemalloc reports peak bytes and live-block differences, not cumulative malloc count.

Requires the archived Python submission from `yoch/archives-simulations-optimisation`.
Pass `--historical-source` or set `GA_HISTORICAL_TSP_SOURCE` if not checked out as a sibling.
"""
import argparse,ast,json,os,random,tracemalloc
from pathlib import Path

RELATIVE_HISTORICAL='exercices-codingame/travelling-salesman/soumissions/tsp-best-latest-2024-10-27-221142.py'

def resolve_historical_source(explicit):
    candidates=[]
    if explicit:candidates.append(Path(explicit))
    env_path=os.environ.get('GA_HISTORICAL_TSP_SOURCE')
    if env_path:candidates.append(Path(env_path))
    repo_root=Path(__file__).resolve().parents[1]
    candidates.append(repo_root.parent/'archives-simulations-optimisation'/RELATIVE_HISTORICAL)
    for candidate in candidates:
        if candidate.is_file():return candidate
    raise FileNotFoundError(
        'Historical Python TSP submission not found. It is archived in '
        'yoch/archives-simulations-optimisation ('+RELATIVE_HISTORICAL+'). '
        'Pass --historical-source PATH or set GA_HISTORICAL_TSP_SOURCE.'
    )

parser=argparse.ArgumentParser()
parser.add_argument('--historical-source',type=Path)
args=parser.parse_args()
source=resolve_historical_source(args.historical_source)

import numpy as np
from scipy.spatial.distance import cdist

module=ast.parse(source.read_text());module.body=[n for n in module.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.ClassDef,ast.FunctionDef))];exec(compile(module,str(source),'exec'),globals())
N=300;random.seed(1);np.random.seed(1);DIST=cdist(np.random.random((N,2)),np.random.random((N,2)))
# Distances must be symmetric for the TSP operator.
DIST=(DIST+DIST.T)/2;np.fill_diagonal(DIST,0)
Individu.PCROSS=.20;Individu.PMUTAT=.12
population=[Individu() for _ in range(16)];ga=GA(population,lambda a,b:Individu.make_individus(a,b,crossorder));ga.collect()
tracemalloc.start();before=tracemalloc.take_snapshot()
for _ in range(100):
    ga.population=ga.reproduction(ga.selection(),ga.generator);ga.collect();ga.scores[-1]=ga.population[-1].score
current,peak=tracemalloc.get_traced_memory();after=tracemalloc.take_snapshot()
blocks=sum(s.count_diff for s in after.compare_to(before,'lineno'));tracemalloc.stop()
print(json.dumps({'generations':100,'children':1600,'peak_traced_bytes':peak,'live_traced_bytes':current,'net_live_block_change':blocks,'warning':'Python peak/live allocations and C++ cumulative operator-new counts are different measurements.'},indent=2))
