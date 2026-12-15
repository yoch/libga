#!/usr/bin/env python3
"""Generate per-instance and paired comparisons, with seeds as the statistical unit."""
import argparse,csv,json,math,random,statistics
from collections import defaultdict
from pathlib import Path

def load(path):return [json.loads(s) for s in path.read_text().splitlines()]
def summary(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['instance'],r['variant']].append(r)
    result=[]
    for (name,variant),rs in sorted(groups.items()):
        lengths=[r['length'] for r in rs]
        result.append(dict(instance=name,variant=variant,runs=len(rs),mean=statistics.mean(lengths),stddev=statistics.stdev(lengths) if len(lengths)>1 else 0,min=min(lengths),max=max(lengths),mean_wall=statistics.mean(r['wall'] for r in rs),max_wall=max(r['wall'] for r in rs),mean_attempts_per_second=statistics.mean(r.get('opt_attempts',0)/r['wall'] for r in rs),mean_children_per_second=statistics.mean(r.get('children',0)/r['wall'] for r in rs),gap_mean=statistics.mean(r.get('gap_percent',0) for r in rs) if 'optimum' in rs[0] else None))
    return result

def paired(rows,other):
    by={(r['instance'],r['seed'],r['variant']):r for r in rows}
    improvements=[];instances=defaultdict(list);wins=ties=losses=0
    for key,r in by.items():
        name,seed,variant=key
        if variant!='ga' or (name,seed,other) not in by:continue
        ref=by[name,seed,other];delta=100*(1-r['length']/ref['length']);improvements.append(delta);instances[name].append(delta)
        if delta>1e-8:wins+=1
        elif delta < -1e-8:losses+=1
        else:ties+=1
    # Hierarchical bootstrap: sample instances, then seed pairs within each sampled instance.
    # More conservative than treating the 150 runs as independent instances.
    rng=random.Random(6164);names=list(instances);boot=[]
    for _ in range(5000):
        values=[]
        for _ in names:
            ds=instances[rng.choice(names)];values.append(statistics.mean(rng.choices(ds,k=len(ds))))
        boot.append(statistics.mean(values))
    boot.sort()
    return dict(comparator=other,pairs=len(improvements),mean_improvement_percent=statistics.mean(improvements),median_improvement_percent=statistics.median(improvements),bootstrap95=[boot[125],boot[4874]],wins=wins,ties=ties,losses=losses,per_instance={k:statistics.mean(v) for k,v in instances.items()})
def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--output',type=Path,required=True);args=p.parse_args();rows=load(args.input);groups=summary(rows)
    args.output.mkdir(exist_ok=True,parents=True)
    with (args.output/'instances.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=groups[0].keys(),lineterminator='\n');w.writeheader();w.writerows(groups)
    comparators=sorted({r['variant'] for r in rows}-{'ga'})
    comparisons=[paired(rows,o) for o in comparators]
    result=dict(runs=len(rows),valid=sum(r['valid'] for r in rows),max_wall=max(r['wall'] for r in rows),over_five_seconds=sum(r['wall']>5 for r in rows),zero_hot_allocations=all(r.get('loop_allocations',0)==0 for r in rows if r['variant']!='python'),comparisons=comparisons)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
