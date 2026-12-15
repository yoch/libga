#!/usr/bin/env python3
"""Regenerate the frozen independent tuning/final V2 corpora."""
from pathlib import Path
import hashlib,json,math,random
root=Path(__file__).resolve().parent
data=root/'data';data.mkdir(exist_ok=True)
manifest=[]
for split in ['tuning','final']:
 for z,(kind,n) in enumerate(([('uniform',300),('uniform',300),('clustered',300),('clustered',300),('annulus',300),('grid',300)] if split=='tuning' else [('uniform',200),('uniform',300),('clustered',200),('clustered',300),('annulus',150),('annulus',300),('grid',250),('line',300)])):
  name=f'{split}-{z}-{kind}-{n}';rng=random.Random((811241 if split=='tuning' else 902543)+z)
  centres=[(rng.uniform(0,10000),rng.uniform(0,10000)) for _ in range(12)]
  pts=[]
  for i in range(n):
   if kind=='uniform':x,y=rng.uniform(0,10000),rng.uniform(0,10000)
   elif kind=='clustered':
    cx,cy=centres[rng.randrange(len(centres))];x,y=cx+rng.gauss(0,250),cy+rng.gauss(0,250)
   elif kind=='annulus':
    theta=rng.random()*2*math.pi;rad=rng.uniform(2000,5000);x,y=5000+rad*math.cos(theta),5000+rad*math.sin(theta)
   elif kind=='grid':x,y=(i%18)*500+rng.randrange(-100,101),(i//18)*500+rng.randrange(-100,101)
   else:x,y=rng.randrange(10000),rng.gauss(0,15)
   pts.append((round(x),round(y)))
  raw=str(n)+'\n'+''.join(f'{x} {y}\n' for x,y in pts);(data/(name+'.txt')).write_text(raw);manifest.append(dict(name=name,file=name+'.txt',split=split,index=z,kind=kind,n=n,integer=False,sha256=hashlib.sha256(raw.encode()).hexdigest()))
manifest.sort(key=lambda x:(x['split'],x['index']))
(root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
