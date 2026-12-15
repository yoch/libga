#!/usr/bin/env python3
"""CLI, standalone export, assignment objective and fixed-work reproducibility."""
import argparse,hashlib,itertools,json,math,os,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]

def read_matrix(path):
    lines=[line.split() for line in path.read_text().splitlines() if line.strip()]
    n,m=map(int,lines[0])
    matrix=[list(map(int,row)) for row in lines[1:]]
    assert len(matrix)==n and all(len(row)==m for row in matrix)
    return matrix

def max_assignment_optimum(matrix):
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        rows,cols=linear_sum_assignment(np.array(matrix),maximize=True)
        return int(sum(matrix[i][j] for i,j in zip(rows,cols)))
    except ImportError:
        n=len(matrix);m=len(matrix[0]);assert n==m
        top=max(max(row) for row in matrix)
        cost=[[top-val for val in row] for row in matrix]
        u=[0]*(n+1);v=[0]*(m+1);p=[0]*(m+1);way=[0]*(m+1)
        for i in range(1,n+1):
            p[0]=i;j0=0;minv=[math.inf]*(m+1);used=[False]*(m+1)
            while True:
                used[j0]=True;i0=p[j0];delta=math.inf;j1=0
                for j in range(1,m+1):
                    if not used[j]:
                        cur=cost[i0-1][j-1]-u[i0]-v[j]
                        if cur<minv[j]:minv[j]=cur;way[j]=j0
                        if minv[j]<delta:delta=minv[j];j1=j
                for j in range(m+1):
                    if used[j]:u[p[j]]+=delta;v[j]-=delta
                    else:minv[j]-=delta
                j0=j1
                if p[j0]==0:break
            while True:
                j1=way[j0];p[j0]=p[j1];j0=j1
                if j0==0:break
        return int(sum(matrix[p[j]-1][j-1] for j in range(1,m+1)))

p=argparse.ArgumentParser();p.add_argument('--build',type=Path,required=True);p.add_argument('--standalone',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
build=args.build.resolve();standalone=args.standalone.resolve()
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
result={'binary_sha256':hashlib.sha256((build/'tsp').read_bytes()).hexdigest(),'standalone_sha256':hashlib.sha256(standalone.read_bytes()).hexdigest()}
check=subprocess.run(['ctest','--test-dir',str(build),'--output-on-failure'],capture_output=True,text=True,env=env,check=True);result['cpp_tests']=check.stdout
raw=(root/'benchmarks/data/final-uniform-300.txt').read_text();runs=[]
for _ in range(10):
    r=subprocess.run([str(build/'tsp'),'--seed','611','--work','10000000','--json'],input=raw,capture_output=True,text=True,env=env,check=True)
    data=json.loads(r.stderr);assert data['work']==10000000 and data['loop_allocations']==0
    data.pop('elapsed');runs.append((r.stdout,data))
assert all(r==runs[0] for r in runs)
result['fixed_work']={'repeats':10,'seed':611,'work':10000000,'same_tour_and_non_timing_stats':True,'tour_sha256':hashlib.sha256(runs[0][0].encode()).hexdigest(),'stats':runs[0][1]}
# The two standalone/default applications share the same default seed and operators.
a=subprocess.run([str(build/'tsp'),'--seed','1','--seconds','4.8'],input='1\n0 0\n',capture_output=True,text=True,check=True)
b=subprocess.run([str(standalone)],input='1\n0 0\n',capture_output=True,text=True,check=True)
assert a.stdout==b.stdout=='0 0\n' and not b.stderr
# This degenerate instance intentionally exercises the complete 4.8 second loop.
result['standalone']={'compiles':True,'valid_single_city':True,'no_diagnostics':True}
for text in ['0\n','301\n','2\n0 0\n','2\nnan 0\n0 1\n']:
    r=subprocess.run([str(build/'tsp'),'--work','0'],input=text,capture_output=True,text=True);assert r.returncode!=0
result['invalid_inputs_rejected']=4
def historical_score(matrix,genes):
    columns={}
    for i,j in enumerate(genes):columns[j]=max(columns.get(j,-math.inf),matrix[i][j])
    return max(sum(columns.values()),0)
assignment=[]
for name in ['pb1','pb2']:
    matrix=read_matrix(root/'benchmarks/data'/f'assignment-{name}.txt');n=len(matrix);m=len(matrix[0]);raw=f'{n} {m}\n'+''.join(' '.join(map(str,row))+'\n' for row in matrix)
    r=subprocess.run([str(build/'assignment'),'200000','291'],input=raw,capture_output=True,text=True,check=True)
    score=float(r.stdout.splitlines()[0]);genes=list(map(int,r.stdout.splitlines()[1].split()));assert len(genes)==n and all(0<=v<m for v in genes)
    assert score==historical_score(matrix,genes)
    # For square positive matrices the maxima objective has the same optimum as a matching:
    # choose the distinct rows attaining each occupied column maximum; then complete the matching.
    optimum=max_assignment_optimum(matrix)
    if name=='pb1':assert optimum==max(historical_score(matrix,g) for g in itertools.product(range(m),repeat=n))
    assert score==optimum
    assignment.append({'dataset':name,'score':score,'optimum':int(optimum),'genes':genes,'same_as_historical_decode':True})
result['assignment']=assignment
args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
