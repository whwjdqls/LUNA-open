"""Check every reference/target label against the released ARG run, then average held-out frames."""
import csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from tracked_report import ROOT,METRICS,write

out=ROOT/'lhm_track_fp32'
table=[]
for n in (2,4):
    with (ROOT/'arg/neuman'/f'run{n}-rows.jsonl').open() as f: arg=[json.loads(line) for line in f]
    matched={}
    for path in (out/'matched/lhmpp/neu').glob(f'*/n{n}/metrics.csv'):
        with path.open() as f:
            for r in csv.DictReader(f):
                matched[r['rel']]=r['input']=='True'
    assert len(arg)==len(matched)==429
    sums=defaultdict(list)
    seen=set()
    for r in arg:
        key='/'.join(Path(r['path']).parts[-3:])
        assert matched[key]==r['input'] and key not in seen
        seen.add(key)
        if not r['input']:
            v=[float(r[k]) for k in METRICS]
            sums[key.split('/')[0]].append(v)
            sums['all'].append(v)
    assert len(sums['all'])==429-6*n
    for scene,values in sums.items():
        table.append(dict(model='ARG-Avatar',views=n,scene=scene,frames=len(values),
                          **dict(zip(METRICS,np.mean(values,axis=0)))))
write(out/'arg-control.csv',table)
