"""Audit native camera projection and summarize both NeuMan evaluation denominators."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image

from tracked_records import records_for

ROOT=Path('/ceph/projects/lingjie6/impossible/jungbinc/experiments/arg-lhm-viewcount-20261207')
OUT=ROOT/({'fp32':'lhm_track_fp32','1':'lhm_track'}[os.getenv('BENCH_LHM_TRACK','1')])
SCENES=('bike','citron','jogging','lab','parkinglot','seattle')
METRICS=('psnr','ssim','lpips','iou')
def write(path,rows):
    with path.open('w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)

def audit(scene):
    import smplx
    import torch
    torch.set_num_threads(3)
    obs=json.loads((ROOT/'prep/neu'/scene/'manifest.json').read_text())['observations']
    recs=records_for(ROOT,'neu/'+scene,obs,run=OUT.name)
    smpl=smplx.create('/vast/projects/lingjie6/impossible/jungbinc/assets/lhm_prior_official/pretrained_models/human_model_files',
                       model_type='smplx',use_pca=False,flat_hand_mean=True).eval().cuda()
    rows=[]
    with torch.no_grad():
        for rec in recs:
            args={k:torch.as_tensor(v,device='cuda',dtype=torch.float).reshape(1,-1) for k,v in rec['body'].items()}
            xyz=smpl(**args).vertices[0].cpu().numpy()
            assert xyz[:,2].min()>0
            xy=xyz@np.array(rec['K']).T
            xy=xy[:,:2]/xy[:,2:]
            low=xy.min(0)
            high=xy.max(0)
            mask=np.asarray(Image.open(rec['mask']).convert('L'))>127
            y,x=np.where(mask)
            lo=np.array([x.min(),y.min()])
            hi=np.array([x.max()+1,y.max()+1])
            area=np.maximum(0,np.minimum(hi,high)-np.maximum(lo,low)).prod()
            iou=area/((hi-lo).prod()+(high-low).prod()-area)
            rows.append(dict(scene=scene,rel=rec['rel'],bbox_iou=iou))
    write(OUT/'tracks'/scene/'projection.csv',rows)
    print('Projection check',scene,len(rows),np.mean([r['bbox_iou'] for r in rows]),flush=True)

def summarize():
    from collections import defaultdict
    grouped=defaultdict(list)
    counts={'matched':{'lhm':[1,3,6],'lhmpp':[1,2,3,4,6]},'portrait-white':{'lhmpp':[2,4]}}
    all_rows=[]
    for scene in SCENES:
        obs=json.loads((ROOT/'prep/neu'/scene/'manifest.json').read_text())['observations']
        for crop,models in counts.items():
            for model,ns in models.items():
                for n in ns:
                    with (OUT/crop/model/'neu'/scene/f'n{n}'/'metrics.csv').open() as f:
                        rows=list(csv.DictReader(f))
                    assert [r['rel'] for r in rows]==[r['rel'] for r in obs]
                    for idx,row in enumerate(rows):
                        assert (row['input']=='True')==(idx<n)
                        vals=np.array([float(row[k]) for k in METRICS])
                        assert np.isfinite(vals).all()
                        all_rows.append(dict(scene=scene,crop=crop,model=model,n=n,**row))
                        for name,eligible in [('released',idx>=n),('common',idx>=6)]:
                            if eligible:
                                for s in (scene,'all'):grouped[(crop,model,n,name,s)].append(vals)
    write(OUT/'per-frame.csv',all_rows)
    results=[]
    for (crop,model,n,name,scene),values in sorted(grouped.items()):
        if scene=='all':assert len(values)==(393 if name=='common' else 429-6*n)
        results.append(dict(crop=crop,model=model,views=n,split=name,scene=scene,frames=len(values),
                            **dict(zip(METRICS,np.mean(values,axis=0).tolist()))))
    write(OUT/'summary.csv',results)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--audit',choices=SCENES)
    args=p.parse_args()
    audit(args.audit) if args.audit else summarize()
