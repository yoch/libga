#!/usr/bin/env python3
"""Frozen corpus: tuning and final differ in sizes, instance seeds and TSPLIB names."""
import gzip,hashlib,json,math,random,urllib.request
from pathlib import Path
root=Path(__file__).resolve().parent
data=root/'data';data.mkdir(exist_ok=True)
manifest=[]
def save(name,points,split,kind,**metadata):
    text=str(len(points))+'\n'+''.join(f'{x:.12g} {y:.12g}\n' for x,y in points)
    path=data/(name+'.txt');path.write_text(text)
    manifest.append(dict(name=name,file=path.name,n=len(points),split=split,kind=kind,sha256=hashlib.sha256(text.encode()).hexdigest(),**metadata))
for split,sizes,seed in [('tuning',[100,200],582109),('final',[50,150,300],9236701)]:
    for k,kind in enumerate(['uniform','clustered','circle','line']):
        for n in sizes:
            rng=random.Random(seed+k*1000+n);points=[]
            centres=[(rng.uniform(100,900),rng.uniform(100,900)) for _ in range(7)]
            for i in range(n):
                if kind=='uniform':p=(rng.uniform(0,1000),rng.uniform(0,1000))
                elif kind=='clustered':
                    cx,cy=centres[rng.randrange(len(centres))];p=(cx+rng.gauss(0,35),cy+rng.gauss(0,35))
                elif kind=='circle':
                    angle=rng.random()*2*math.pi;radius=400+rng.gauss(0,2);p=(500+radius*math.cos(angle),500+radius*math.sin(angle))
                else:p=(rng.random()*1000,500+rng.gauss(0,0.8))
                points.append(p)
            # Codingame coordinates are integer. Avoid an unrealistically exact circle/line.
            points=[(round(x),round(y)) for x,y in points]
            save(f'{split}-{kind}-{n}',points,split,kind,integer=False,generator_seed=seed+k*1000+n)
for name,optimum,split in [('berlin52',7542,'tuning'),('kroA100',21282,'tuning'),('ch150',6528,'final'),('pr226',80369,'final'),('a280',2579,'final')]:
    url=f'https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/{name}.tsp.gz'
    path=data/(name+'.tsp.gz')
    if not path.exists():path.write_bytes(urllib.request.urlopen(url,timeout=30).read())
    text=gzip.decompress(path.read_bytes()).decode();assert 'EUC_2D' in text
    rows=text.split('NODE_COORD_SECTION')[1].split('EOF')[0].strip().splitlines()
    points=[tuple(map(float,line.split()[1:3])) for line in rows if line.strip()]
    save(name,points,split,'tsplib',integer=True,optimum=optimum,url=url,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
(root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(f'{len(manifest)} instances frozen ({sum(x["split"]=="final" for x in manifest)} final).')
