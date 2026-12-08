import csv
import json
import shutil
import sys
import time
from study import ROOT,Study,dump
from distinct import ensure_distinct
from post import process

i=int(sys.argv[1])
case=json.loads((ROOT/'sampling_manifest.json').read_text())['outfits'][i]
p=ROOT/case['dataset']/case['id']
while not (p/'final.done.json').is_file():time.sleep(8)
changed=ensure_distinct(case)
if changed:
    sel=json.loads((p/'selection.json').read_text())
    if all(n.startswith('C0') for n in changed):
        aliases=sel['aliases'];scores=sel['validation_lpips']
        for n in changed:
            a='S'+str(case['candidate'].index(case['C'][n][0][0]))
            aliases[n]=a;scores[n]=scores[a]
        old=aliases['C0']
        aliases['C0']=min((f'C0r{r}' for r in range(3)),key=scores.get)
        with (p/'metrics.csv').open() as f:rows=list(csv.DictReader(f))
        for n in changed+['C0']:
            a=aliases[n]
            while a in aliases:a=aliases[a]
            rows=[r for r in rows if r['method']!=n]+[dict(r,method=n) for r in rows if r['method']==a]
        with (p/'metrics.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        dump(p/'selection.json',sel)
        if old!=aliases['C0'] or old in changed:
            m=Study(case)
            from study import load
            m.canonical('A',load(p/'latents'/(aliases['A']+'.pt')).cuda())
            m.canonical('C0',load(p/'latents'/(aliases[aliases['C0']]+'.pt')).cuda())
            del m
            process(i)
    else:
        hold=p/'repeated_subset_pilot';hold.mkdir(exist_ok=True)
        for n in ['optimization','selection.json','metrics.csv','post.done.json','comparisons','method_pca.pt']:
            if (p/n).exists():shutil.move(str(p/n),hold/n)
        for n in changed:
            (p/'latents'/(n+'.pt')).rename(hold/(n+'.pt'))
            (p/'evaluations'/n).rename(hold/n)
        for f in (p/'evaluations').glob('E*'):f.rename(hold/f.name)
        m=Study(case);m.run();del m
        new=json.loads((p/'selection.json').read_text())
        keep=changed+['E']
        new['per_method']=[r for r in sel['per_method'] if r['method'] not in keep]+[r for r in new['per_method'] if r['method'] in keep]
        dump(p/'selection.json',new);process(i)
dump(p/'distinct.done.json',dict(changed=changed))
