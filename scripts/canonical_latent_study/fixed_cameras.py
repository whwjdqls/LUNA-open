"""Matched-camera sensitivity control using the six views selected at candidate zero."""
import csv
import itertools
import json
import sys
from pathlib import Path
import torch
from study import ROOT,Study,load,dump
from post import csvout

def run(index):
    case=json.loads((ROOT/'sampling_manifest.json').read_text())['outfits'][index]
    m=Study(case);p=m.out;dest=p/'fixed_camera_sensitivity';dest.mkdir(exist_ok=True)
    cams=[cam for _,cam in case['singles'][str(case['candidate'][0])]]
    shared=load(ROOT/'latent_statistics/shared.pt');sd=shared['std'].clamp_min(1e-7).cuda().float()
    rows=[];fixed=[];original=[]
    with torch.no_grad():
        for j,t in enumerate(case['candidate']):
            a=load(p/'latents'/f'S{j}.pt').cuda();original.append(a)
            obs=[[t,cam] for cam in cams]
            unchanged=case['singles'][str(t)]==obs
            # Reuse only identical image order. ARG may respond to order.
            name=f'FixedS{j}'
            tick=m.tick()
            b=a if unchanged else m.encode(name,obs)
            fixed.append(b)
            m.evaluate(name,b,'test')
            m.record(name,*tick,6)
            rows.append(dict(dataset=case['dataset'],outfit=case['id'],timestamp=t,unchanged_order=unchanged,
                             common_cameras=len(set(cams)&set(c for _,c in case['singles'][str(t)])),
                             same_time_camera_change_norm_mse=float(((a-b)/sd).square().mean())))
        pairs=[]
        for i,j in itertools.combinations(range(10),2):
            pairs.append(dict(dataset=case['dataset'],outfit=case['id'],i=i,j=j,
                              fixed_cameras_norm_mse=float(((fixed[i]-fixed[j])/sd).square().mean()),
                              original_norm_mse=float(((original[i]-original[j])/sd).square().mean())))
    csvout(dest/'pairs.csv',pairs);csvout(dest/'camera_change.csv',rows);csvout(dest/'metrics.csv',m.rows)
    # Keep control assets together and outside the primary method caches.
    for j in range(10):
        n=f'FixedS{j}'
        for section in ('latents','evaluations','novel_pose_renders'):
            a=p/section/(n+('.pt' if section=='latents' else ''))
            if a.exists():
                b=dest/section/a.name;b.parent.mkdir(exist_ok=True);a.rename(b)
    dump(dest/'complete.json',dict(cameras=cams,per_method=m.perf))
    print('Fixed-camera control complete',case['id'],flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
