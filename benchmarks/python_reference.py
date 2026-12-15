#!/usr/bin/env python3
"""Run the historical algorithm; preserve archived source, fix elite cache and global budget.
Timing begins before NumPy/SciPy import. Both historical RNGs explicitly seeded.
No algorithmic change to selection, crossover, mutation or 12 random 2-opt trials.

The archived Python submission lives in the companion repository
`yoch/archives-simulations-optimisation`
(`exercices-codingame/travelling-salesman/soumissions/tsp-best-latest-2024-10-27-221142.py`).
Pass `--historical-source` or set `GA_HISTORICAL_TSP_SOURCE` if not checked out as a sibling.
"""
import time
START=time.perf_counter()
import ast
import os
import argparse
import json
import random
import sys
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
parser.add_argument('--seconds',type=float,default=4.8)
parser.add_argument('--seed',type=int,default=1)
parser.add_argument('--integer',action='store_true')
parser.add_argument('--historical-source',type=Path)
args=parser.parse_args()
source=resolve_historical_source(args.historical_source)

import numpy as np
from scipy.spatial.distance import cdist

random.seed(args.seed);np.random.seed(args.seed%(2**32))
N=int(input());nodes=np.array([list(map(float,input().split())) for _ in range(N)]);DIST=cdist(nodes,nodes,'euclidean')
if args.integer:DIST=np.floor(DIST+0.5)
module=ast.parse(source.read_text())
module.body=[node for node in module.body if isinstance(node,(ast.Import,ast.ImportFrom,ast.ClassDef,ast.FunctionDef))]
exec(compile(module,str(source),'exec'),globals())
# The historical import of time() above does not affect START (perf_counter).
deadline=START+args.seconds
GA.show_stats=lambda self:None
old_collect=GA.collect
def collect(self):
    old_collect(self)
    self.scores[-1]=self.population[-1].score
GA.collect=collect
Individu.decode=lambda self: 1000000/max(self.total_dist(),1e-200)
old_optimize=Individu.optimize
attempts=0
class Stop(Exception):pass
def optimize(self):
    global attempts
    if time_module.perf_counter()>=local_deadline:raise Stop()
    attempts+=1
    if N>=3:old_optimize(self)
import time as time_module
Individu.optimize=optimize
old_mutate=Individu.mutate
Individu.mutate=lambda self:old_mutate(self) if N>=3 else None
Individu.PCROSS=0.20;Individu.PMUTAT=0.12
population=[Individu() for _ in range(16)]
ga=GA(population,lambda a,b:Individu.make_individus(a,b,crossorder),method='rank');ga.collect()
children=0
# Reserve the final 1000 historical attempts, but cap them at the same total deadline.
local_deadline=deadline-min(0.02,max(0,args.seconds)*0.1)
while time_module.perf_counter()<local_deadline:
    genitors=ga.selection();random.shuffle(genitors);new=[]
    try:
        for a,b in zip(*[iter(genitors)]*2):
            offspring=ga.generator(a,b);new.extend(offspring);children+=2
    except Stop:
        for child in new:
            if child.score>ga.best.score:ga.best=child
        break
    ga.population=new;ga.collect();ga.it+=1
local_deadline=deadline
try:
    for _ in range(1000):ga.best.optimize()
except Stop:pass
print(' '.join(ga.best.solution()),flush=True)
print(json.dumps({'length':float(ga.best.total_dist()),'elapsed':time_module.perf_counter()-START,'children':children,'opt_attempts':attempts,'work':attempts,'generations':ga.it}),file=sys.stderr)

# Buffers are flushed explicitly. The OS reclaims this short-lived reference process.
# Avoid unpredictable interpreter/NumPy/SciPy teardown outside the global time budget.
sys.stderr.flush()
os._exit(0)
