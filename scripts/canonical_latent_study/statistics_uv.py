"""Shared token-space statistics from construction candidates only."""
import itertools
import json
import csv
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(sys.argv[1])
cases=json.loads((ROOT/'sampling_manifest.json').read_text())['outfits']
dest=ROOT/'latent_statistics';dest.mkdir(exist_ok=True)
def read(p):return torch.load(p,map_location='cpu',weights_only=True)
def token(path):return read(path).squeeze(0).cuda().float()
def writecsv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def raw(case):return ROOT/case['dataset']/case['id']
paths=[raw(c)/'latents'/f'S{i}.pt' for c in cases for i in range(10)]
torch.backends.cuda.matmul.allow_tf32=False
z=torch.stack([token(p) for p in paths])
N,L,D=z.shape;assert N==100 and L==9284 and D==1024
layout=read(raw(cases[0])/'layout.pt')
for c in cases:
    other=read(raw(c)/'layout.pt')
    assert all(a['id']==b['id'] and a['width']==b['width'] and a['height']==b['height'] and torch.equal(a['indices'],b['indices']) for a,b in zip(layout,other,strict=True))
n=N*L
mean=z.sum(dim=(0,1),dtype=torch.float64)/n
cov=mean.new_zeros(D,D)
for group in z.split(2):
    x=group.flatten(0,1).double()-mean
    cov+=x.T@x
cov/=n
std=cov.diag().sqrt();good=std>1e-7
assert good.any()
# PCA of standardized token features on the common (100 reconstruction) basis.
s=std.clamp_min(1e-7); corr=cov/s[:,None]/s[None,:]
e,v=torch.linalg.eigh(corr); basis=v[:,-3:].flip(1)
sign=basis[basis.abs().argmax(0),torch.arange(3)].sign();basis*=sign
mean=mean.float();s=s.float();basis=basis.float()
torch.save(dict(mean=mean.cpu(),std=std.cpu(),basis=basis.cpu(),explained=(e[-3:].flip(0)/e.sum()).cpu(),tokens=L,observations=N),dest/'shared.pt')
writecsv(dest/'channels.csv',[dict(channel=i,mean=float(mu),std=float(sd)) for i,(mu,sd) in enumerate(zip(mean.cpu(),std.cpu()))])
flat=z.flatten(1)
def gram_metrics(x):
    gram=x@x.T/x.shape[1];diag=gram.diag()
    mse=(diag[:,None]+diag[None,:]-2*gram).clamp_min(0)
    cos=gram/(diag[:,None]*diag[None,:]).clamp_min(1e-15).sqrt()
    return mse.cpu().numpy(),cos.cpu().numpy()
dist,cos=gram_metrics(flat)
z.sub_(mean).div_(s)
ndist,ncos=gram_metrics(flat)
rows=[]
for a,b in itertools.combinations(range(N),2):
    i,j=a//10,b//10
    rows.append(dict(outfit_a=cases[i]['id'],timestamp_a=cases[i]['candidate'][a%10],
        outfit_b=cases[j]['id'],timestamp_b=cases[j]['candidate'][b%10],dataset_a=cases[i]['dataset'],
        dataset_b=cases[j]['dataset'],same_outfit=(i==j),mse=float(dist[a,b]),cos=float(cos[a,b]),
        norm_mse=float(ndist[a,b]),norm_cos=float(ncos[a,b])))
writecsv(dest/'pairs.csv',rows)
maps=z@basis
q=torch.quantile(maps.flatten(0,1),maps.new_tensor([.01,.99]),dim=0).cpu()
# Outfit-level PCA uses one global basis fitted to mean-pooled candidate representations.
pooled=z.mean(1);u,sv,vh=torch.linalg.svd(pooled-pooled.mean(0),full_matrices=False)
coords=(u[:,:2]*sv[:2]).cpu().numpy()
writecsv(dest/'outfit_pca.csv',[dict(outfit=cases[i//10]['id'],timestamp=cases[i//10]['candidate'][i%10],
                      x=float(row[0]),y=float(row[1])) for i,row in enumerate(coords)])
vmax=[]; intra=[]
for i,c in enumerate(cases):
    x=z[i*10:(i+1)*10]
    var=x.var(0,unbiased=False).mean(-1).cpu()
    t=ndist[i*10:(i+1)*10,i*10:(i+1)*10]
    inter=ndist[i*10:(i+1)*10,np.arange(N)//10!=i]
    same_ds=np.array([d['dataset']==c['dataset'] and j!=i for j,d in enumerate(cases) for _ in range(10)])
    ds_inter=ndist[i*10:(i+1)*10,same_ds]
    iu=np.triu_indices(10,1)
    intra.append(dict(outfit=c['id'],dataset=c['dataset'],within_norm_mse=float(t[iu].mean()),within_max_rms=float(t.max()**.5),
        between_norm_mse=float(inter.mean()),between_same_dataset_mse=float(ds_inter.mean()),ratio=float(t[iu].mean()/ds_inter.mean()),
        within_raw_mse=float(dist[i*10:(i+1)*10,i*10:(i+1)*10][iu].mean()),within_raw_cos=float(cos[i*10:(i+1)*10,i*10:(i+1)*10][iu].mean()),
        within_norm_cos=float(ncos[i*10:(i+1)*10,i*10:(i+1)*10][iu].mean())))
    torch.save(dict(variance=var,pca=maps[10*i:10*i+10].cpu(),pooled=x.mean(1).cpu()),raw(c)/'token_maps.pt')
    vmax.append(var)
writecsv(dest/'outfits.csv',intra)
torch.save(dict(colors=q,variance_max=float(torch.quantile(torch.cat(vmax),.99))),dest/'plot_ranges.pt')
print('Shared statistics complete',N,L,D,flush=True)
