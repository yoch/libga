#!/usr/bin/env python3
"""Merge disjoint serial-per-core shards and assert complete coverage."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('shards',type=Path,nargs='+');p.add_argument('--output',type=Path,required=True);args=p.parse_args()
rows=[];metas=[];seen=set()
for path in args.shards:
    metas.append(json.loads(path.with_suffix('.meta.json').read_text()))
    for line in path.read_text().splitlines():
        r=json.loads(line);key=(r['instance'],r['variant'],r['seed']);assert key not in seen;seen.add(key);rows.append(r)
reference=metas[0]['signature']
for meta in metas:
    sig=meta['signature'];assert all(sig[k]==reference[k] for k in ('binary_sha256','python_sha256','seconds','seeds','variants','profile'))
    expected={(name,variant,seed) for name in sig['instances'] for variant in sig['variants'] for seed in (sig['seed_map'][name] if sig.get('seed_map') is not None else range(sig['seed_base'],sig['seed_base']+sig['seeds']))}
    assert expected<=seen
rows.sort(key=lambda r:(r['instance'],r['seed'],r['variant']))
args.output.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
args.output.with_suffix('.meta.json').write_text(json.dumps({'shards':metas,'parallel_workers':len(metas),'solver_threads':1,'rows':len(rows),'merged_sha256':hashlib.sha256(args.output.read_bytes()).hexdigest()},indent=2)+'\n')
print(len(rows),'trials merged and checked')
