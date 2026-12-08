"""Enforce multi-timestamp-only initialization for E on earlier cached pilot outputs."""
import json
import shutil
import sys
from pathlib import Path
from study import ROOT,Study,dump
from post import process

i=int(sys.argv[1])
c=json.loads((ROOT/'sampling_manifest.json').read_text())['outfits'][i];p=ROOT/c['dataset']/c['id']
sel=json.loads((p/'selection.json').read_text())
if sel['E_configuration']=='C0':
    hold=p/'single_timestamp_init_control';hold.mkdir(exist_ok=True)
    for parent in ['canonical_renders','novel_pose_renders','evaluations']:
        (hold/parent).mkdir(exist_ok=True)
        for f in (p/parent).glob('E*'):shutil.move(str(f),hold/parent/f.name)
    for n in ['optimization','metrics.csv','selection.json','post.done.json','comparisons','method_pca.pt']:
        if (p/n).exists():shutil.move(str(p/n),hold/n)
    Study(c).run()
    new=json.loads((p/'selection.json').read_text())
    new['per_method']=[r for r in sel['per_method'] if r['method']!='E']+[r for r in new['per_method'] if r['method']=='E']
    assert new['E_configuration'] in ('C1','C2','C3')
    dump(p/'selection.json',new)
    process(i)
dump(p/'final.done.json',dict(id=c['id'],multi_timestamp=True))
