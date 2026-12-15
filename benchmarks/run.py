#!/usr/bin/env python3
"""Serial trials per worker, matched time, independent route validation, resumable JSONL evidence."""
import argparse,hashlib,json,math,os,platform,random,resource,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
VARIANTS={
    'ga':[],
    'ox':['--crossover','ox'],
    'no-crossover':['--crossover','none'],
    'no-diversity':['--no-diversity'],
    'no-renewal':['--no-renewal'],
    'renewal':['--renewal'],
    'diversity':['--diversity'],
    'no-relocation':['--no-relocation'],
    'population12':['--population','12'],
    'population40':['--population','40'],
    'neighbours12':['--neighbours','12'],
    'neighbours40':['--neighbours','40'],
    'mutation50':['--mutation','0.5'],
    'mutation08':['--mutation','0.08'],
    'renewal150':['--stagnation','150'],
    'historical':['--mode','historical'],
    'local':['--mode','local'],
    'python':None,
}
def validate(text,points,integer):
    route=list(map(int,text.split()));n=len(points)
    assert len(route)==n+1 and route[0]==route[-1]==0 and sorted(route[:-1])==list(range(n)),route
    length=0
    for i,j in zip(route,route[1:]):
        d=math.hypot(points[i][0]-points[j][0],points[i][1]-points[j][1]);length+=math.floor(d+0.5) if integer else d
    return length,route

def detect_cpu():
    cpuinfo=Path('/proc/cpuinfo')
    if cpuinfo.exists():
        return next((s.split(':',1)[1].strip() for s in cpuinfo.read_text().splitlines() if s.startswith('model name')),'')
    return platform.processor() or platform.machine()

def detect_compiler():
    for compiler in ('g++','c++','clang++'):
        if shutil.which(compiler):
            return subprocess.run([compiler,'--version'],capture_output=True,text=True).stdout.splitlines()[0]
    return ''

def main():
    p=argparse.ArgumentParser();p.add_argument('--binary',type=Path,required=True);p.add_argument('--split',choices=['tuning','final'],default='tuning')
    p.add_argument('--seconds',type=float,default=4.8);p.add_argument('--seeds',type=int,default=10);p.add_argument('--seed-base',type=int,default=901)
    p.add_argument('--variants',default='ga,historical,local,python');p.add_argument('--names',default='');p.add_argument('--output',type=Path,required=True);p.add_argument('--profile',type=Path);p.add_argument('--seed-map',type=Path);p.add_argument('--historical-source',type=Path)
    args=p.parse_args();binary=args.binary.resolve();variants=args.variants.split(',')
    assert all(v in VARIANTS for v in variants)
    options=json.loads(args.profile.read_text())['options'] if args.profile else []
    instances=[i for i in json.loads((ROOT/'manifest.json').read_text()) if i['split']==args.split and (not args.names or i['name'] in args.names.split(','))]
    seed_map=json.loads(args.seed_map.read_text()) if args.seed_map else None
    args.output.parent.mkdir(exist_ok=True,parents=True)
    bin_hash=hashlib.sha256(binary.read_bytes()).hexdigest()
    source_hash=hashlib.sha256((ROOT/'python_reference.py').read_bytes()).hexdigest()
    signature=dict(binary_sha256=bin_hash,python_sha256=source_hash,seconds=args.seconds,seeds=args.seeds,seed_base=args.seed_base,variants=variants,instances=[i['name'] for i in instances],profile=options,seed_map=seed_map)
    meta_path=args.output.with_suffix('.meta.json')
    if meta_path.exists():assert json.loads(meta_path.read_text())['signature']==signature,'different code or experiment: use a fresh output'
    else:
        meta_path.write_text(json.dumps(dict(signature=signature,platform=platform.platform(),python=sys.version,compiler=detect_compiler(),cpu=detect_cpu(),serial_per_worker=True,cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,started=time.strftime('%Y-%m-%dT%H:%M:%S%z')),indent=2)+'\n')
    done={(r['instance'],r['seed'],r['variant']) for r in map(json.loads,args.output.read_text().splitlines())} if args.output.exists() else set()
    jobs=[(instance,seed,v) for instance in instances for seed in (seed_map[instance['name']] if seed_map is not None else range(args.seed_base,args.seed_base+args.seeds)) for v in variants]
    random.Random(51771).shuffle(jobs);total=len(jobs);completed=len(done)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONHASHSEED='0')
    with args.output.open('a',buffering=1) as out:
        for instance,seed,variant in jobs:
            if (instance['name'],seed,variant) in done:continue
            raw=(ROOT/'data'/instance['file']).read_text();assert hashlib.sha256(raw.encode()).hexdigest()==instance['sha256']
            points=[tuple(map(float,s.split())) for s in raw.splitlines()[1:]]
            if variant=='python':
                cmd=[sys.executable,str(ROOT/'python_reference.py')]
                if args.historical_source:cmd+=['--historical-source',str(args.historical_source)]
            else:
                cmd=[str(binary),'--json']+options+VARIANTS[variant]
            cmd+=['--seconds',str(args.seconds),'--seed',str(seed)]
            if instance['integer']:cmd+=['--integer']
            cpu_before=resource.getrusage(resource.RUSAGE_CHILDREN);start=time.perf_counter()
            result=subprocess.run(cmd,input=raw,capture_output=True,text=True,env=env,timeout=args.seconds+3)
            wall=time.perf_counter()-start;cpu_after=resource.getrusage(resource.RUSAGE_CHILDREN)
            if result.returncode:raise RuntimeError(f'{cmd}: {result.stderr}')
            stats=json.loads(result.stderr.strip().splitlines()[-1]);length,route=validate(result.stdout,points,instance['integer'])
            assert abs(length-stats['length'])<=1e-7*max(1,length),(length,stats)
            if variant in ('ga','local'):assert stats['loop_allocations']==0,stats
            row=dict(instance=instance['name'],n=instance['n'],kind=instance['kind'],seed=seed,variant=variant,seconds=args.seconds,wall=wall,cpu_seconds=cpu_after.ru_utime+cpu_after.ru_stime-cpu_before.ru_utime-cpu_before.ru_stime,length=length,tour=route,valid=True,**{k:v for k,v in stats.items() if k!='length'})
            if 'optimum' in instance:row['optimum']=instance['optimum'];row['gap_percent']=100*(length/instance['optimum']-1)
            out.write(json.dumps(row,separators=(',',':'))+'\n');completed+=1
            print(f'{completed}/{total} {variant:16} {instance["name"]:25} seed={seed} length={length:.4f} wall={wall:.3f}s',flush=True)
    print('Complete.',flush=True)
if __name__=='__main__':main()
