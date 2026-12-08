"""Validate the experiment ledger, aggregate at the outfit level and write the results."""
import argparse,csv,json,itertools,zipfile,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from distinct import ensure_distinct
R=Path(argparse.ArgumentParser().parse_known_args()[1][0])
M=json.loads((R/'sampling_manifest.json').read_text())
cases=M['outfits'];dsnames=['MVHumanNet++','DNA-Rendering'];metrics=['psnr','ssim','lpips','iou']
names=['A','B','C0','C1','C2','C3','D','E','F']
def read(p):return pd.read_csv(p,dtype={k:str for k in ['outfit','outfit_a','outfit_b','dataset','method']})
def save(x,f):x.to_csv(R/f,index=False)
def md(x):return x.to_markdown(index=False,floatfmt='.4f')
def jsonread(p):return json.loads(p.read_text())
def records():return [],[],[],[],[],[],[],[],[],[]
measure,geometry,drifts,distribution,resources,regions,fixed,fixedimg,fixedmetrics,wins=records()
for c in cases:
    ensure_distinct(c)
    dataset,id=c['dataset'],c['id'];p=R/dataset/id
    assert all((p/f).is_file() for f in ('post.done.json','fixed_camera_sensitivity/complete.json','chart_variance.csv','comparisons/latent-maps.jpg'))
    assert len(set(c['candidate']+c['test']+c['validation']))==20
    assert len(set(c['input_pool'])&set(c['evaluation_cameras']))==0
    for j in range(4):
        assert len({tuple(sorted(map(tuple,c['C'][f'C{j}r{k}']))) for k in range(3)})==3
    a=read(p/'metrics.csv').assign(dataset=dataset,outfit=id)
    for (method,split),rows in a.groupby(['method','split']):
        assert set(zip(rows.timestamp,rows.camera))==set(itertools.product(c[split],c['evaluation_cameras'])) and len(rows)==20
    assert set(names[:8]+(['F'] if c['F'] else []))<=set(a.method)
    assert np.isfinite(a[metrics]).all().all()
    measure.append(a);geom=read(p/'geometry_pairs.csv');assert len(geom)==45;geometry.append(geom)
    regions.append(read(p/'chart_variance.csv'));drifts.append(read(p/'optimization/deviation.csv').assign(dataset=dataset,outfit=id))
    distribution.append(dict(**jsonread(p/'optimization/distribution.json'),dataset=dataset,outfit=id))
    fixed.append(read(p/'fixed_camera_sensitivity/pairs.csv'));fixedimg.append(read(p/'fixed_camera_sensitivity/camera_change.csv'))
    fixedmetrics.append(read(p/'fixed_camera_sensitivity/metrics.csv').assign(dataset=dataset,outfit=id))
    sel=jsonread(p/'selection.json')
    assert sel['E_configuration'] in ('C1','C2','C3')
    for rr in sel['per_method']+jsonread(p/'fixed_camera_sensitivity/complete.json')['per_method']:
        resources.append(dict(**rr,dataset=dataset,outfit=id))
    trace=[json.loads(ln) for ln in (p/'optimization/trace.jsonl').read_text().splitlines()]
    assert len(trace)==1000 and all(v['t'] in c['candidate'] and v['camera'] in c['input_pool'] for v in trace)
    assert all(np.isfinite(v['grad_norm']) and v['grad_norm']>0 for v in trace)
    c['observed_statistics']=dict(E_initial=sel['E_init'],optimization_distinct_images=len({(v['t'],v['camera']) for v in trace}))
# Keep canonical manifest free of derived statistics. Persist exact fixed C subsets used in the final comparison.
clean=dict(M,outfits=[{k:v for k,v in c.items() if k!='observed_statistics'} for c in cases])
(R/'sampling_manifest.json').write_text(json.dumps(clean,indent=2)+'\n')
m=pd.concat(measure,ignore_index=True)
m=m[['dataset','outfit','method','split','timestamp','camera','psnr','ssim','lpips','iou','rgb_l1','alpha_l1']]
save(m,'metrics.csv');avg=m.groupby(['dataset','outfit','split','method'],sort=False)[metrics].mean().reset_index()
save(avg,'outfit_means.csv');t=avg[avg.split=='test']
g=t[t.method.isin(names)].groupby(['dataset','method'])[metrics]
stats=g.mean().join(g.std(),rsuffix='_sd').reset_index();save(stats,'dataset_means.csv')
w=t.pivot(index=['dataset','outfit'],columns='method',values='lpips')
for idx,r in w.iterrows():
    available=r[names].dropna();frozen=available.drop('E')
    def winners(x):return ','.join(x[np.isclose(x,x.min(),rtol=0,atol=1e-9)].index)
    wins.append(dict(dataset=idx[0],outfit=idx[1],best_overall=winners(available),best_frozen=winners(frozen),E_init=dict((c['id'],c['observed_statistics']['E_initial']) for c in cases)[idx[1]],E0=r.E0,E100=r.E100,E300=r.E300,E1000=r.E,improvement_percent=100*(r.E0-r.E)/r.E0))
winst=pd.DataFrame(wins);save(winst,'outfit_wins.csv')
reps=t[t.method.str.match('^C[0-3]r[0-2]$')].copy();reps['configuration']=reps.method.str[:2]
repeat=reps.groupby(['dataset','outfit','configuration'])[metrics].mean().join(reps.groupby(['dataset','outfit','configuration']).lpips.std().rename('within_repeat_lpips_sd')).reset_index()
save(repeat,'repeat_means.csv')
single=t[t.method.str.match('^S[0-9]$')].groupby(['dataset','outfit']).lpips.agg(['min','max','mean','std']).reset_index()
save(single,'single_timestamp_sensitivity.csv')
geom=pd.concat(geometry);save(geom,'latent_statistics/geometry_pairs.csv')
gc=['xyz_rms_mm','scale_rms_mm','rotation_rms_deg','sh_rms','log_scale_rms']
corr=[]
for (ds,id),s in geom.groupby(['dataset','outfit']):
    corr.append(dict(dataset=ds,outfit=id,**{k:spearmanr(s.norm_latent_mse,s[k]).statistic for k in gc}))
corr=pd.DataFrame(corr);save(corr,'latent_statistics/geometry_correlations.csv')
deviation=pd.concat(drifts);save(deviation,'latent_statistics/optimization_deviation.csv')
distribution=pd.DataFrame(distribution);save(distribution,'latent_statistics/optimization_distribution.csv')
reg=pd.concat(regions);save(reg,'latent_statistics/chart_variance.csv')
fc=pd.concat(fixed);cam=pd.concat(fixedimg);fcmetrics=pd.concat(fixedmetrics)
save(fc,'latent_statistics/fixed_camera_pairs.csv');save(cam,'latent_statistics/same_timestamp_camera_change.csv');save(fcmetrics,'fixed_camera_metrics.csv')
resource=pd.DataFrame(resources);save(resource,'resources.csv')
pair=read(R/'latent_statistics/pairs.csv');out=read(R/'latent_statistics/outfits.csv');pcs=read(R/'latent_statistics/outfit_pca.csv')
groups=['within outfit','between outfits, same dataset','between datasets']
pair['comparison']=np.select([pair.same_outfit,pair.dataset_a==pair.dataset_b],groups[:2],default=groups[2])
pair_summary=pair.groupby('comparison')[['mse','cos','norm_mse','norm_cos']].mean().reindex(groups)
save(pair_summary.reset_index(),'latent_statistics/distance_summary.csv')
budget=[]
for c in cases:
    ds,id=c['dataset'],c['id'];p=R/ds/id
    rr=resource[(resource.dataset==ds)&(resource.outfit==id)].set_index('method')
    a=jsonread(p/'selection.json')['aliases']
    for n in names:
        if n=='F' and not c['F']:continue
        keys=[a['A']] if n=='A' else [f'S{i}' for i in range(10)] if n=='B' else [n+'r'+str(i) for i in range(3)] if n.startswith('C') else [n]
        sub=rr.loc[keys]
        budget.append(dict(dataset=ds,outfit=id,method=n,input_observations=(60 if n in ('B','D') else 18 if n.startswith('C') else c['observed_statistics']['optimization_distinct_images'] if n=='E' else 6),logical_initialization_forwards=(10 if n in ('B','D') else 3 if n.startswith('C') else 9 if n=='E' else 1),measured_stage_forwards=int(sub.ARG_forwards.sum()),measured_stage_renders=int(sub.renders.sum()),measured_seconds=float(sub.wall_seconds.sum()),peak_GiB=float(sub.peak_GiB.max()),iterations=int(sub.iterations.sum())))
bd=pd.DataFrame(budget);save(bd,'method_resources.csv')
# Scientific plots have shared axes and one point per independent outfit where possible.
fig,axs=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
for ax,ds in zip(axs,dsnames):
    tab=t[(t.dataset==ds)&t.method.isin(names)].pivot(index='outfit',columns='method',values='lpips')
    order=[n for n in names if n in tab]
    for _,row in tab.iterrows():ax.plot(order,row[order],'.-',alpha=.38,color='#477389',lw=1)
    ax.plot(order,tab[order].mean(), 'o-',color='#ac472b',lw=2.3,label='Outfit mean');ax.set_title(ds);ax.set_ylabel('Held-out LPIPS  (lower is better)');ax.grid(axis='y',alpha=.2)
fig.savefig(R/'plots/heldout.png',dpi=170);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,5),layout='constrained')
for c,color in zip(cases,plt.get_cmap('tab10').colors):
    s=pcs[pcs.outfit==c['id']];ax.scatter(s.x,s.y,s=28,color=color,marker='o' if c['dataset']==dsnames[0] else '^',label=c['id'])
ax.set_xlabel('PC 1');ax.set_ylabel('PC 2');ax.set_title('Canonical tokens pooled across valid patches');ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.14)
fig.savefig(R/'plots/outfit_pca.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,ds in zip(axs,dsnames):
    for id,row in w.loc[ds].iterrows():
        ax.plot([0,100,300,1000],row[['E0','E100','E300','E1000']],'.-',label=id)
    ax.set_title(ds);ax.set_ylabel('Held-out LPIPS');ax.set_xlabel('Latent optimizer update');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.savefig(R/'plots/optimization.png',dpi=160);plt.close(fig)
def table(key,dat):return key+'\n\n'+md(dat)+'\n'
def d(x):return f'{x:.4f}'
def pct(x):return f'{100*x:.1f}%'
def agg(x):return float(x.mean())
parts=['# Constructing an outfit-level canonical ARG-Avatar latent']
parts.append('Frozen, released ARG-Avatar was evaluated on five MVHumanNet++ outfits and five DNA-Rendering outfits. Each outfit contributed ten construction timestamps, five validation timestamps and five held-out timestamps. All method comparisons use the same four reserved physical cameras, for 200 held-out observations across ten outfits. The unit of replication is the outfit.')
gmean=stats.set_index(['dataset','method'])
e0=w.E0.mean();end=w.E.mean();beats=(w.E<w.E0).sum()
parts.append(f'## Result\n\nUse the validation-selected multi-timestamp initialization followed by per-outfit latent optimization when building an offline target set. Its mean held-out LPIPS moved from {e0:.4f} to {end:.4f} ({pct(1-end/e0)} lower). It improved over its own starting point on {beats}/10 outfits and had the lowest held-out LPIPS on {(winst.best_overall=="E").sum()}/10 outfits. The galleries include every outfit, every candidate input set and every optimization checkpoint.')
parts.append('## Held-out reconstruction\n\nA uses a random timestamp. B chooses the best of ten single timestamps by validation LPIPS. C0/C1/C2/C3 respectively use 1×6, 2×3, 3×2 and 6×1 timestamp/view combinations. Their displayed avatars use the validation-selected repeat. D averages the ten single-timestamp token tensors. E optimizes the selected true multi-timestamp initialization for 1,000 updates. F uses the six-view DNA A-pose matched to the specific outfit.')
for ds in dsnames:
    sub=gmean.loc[ds].reindex([n for n in names if (ds,n) in gmean.index]).reset_index()
    parts.append(table('### '+ds,sub[['method']+metrics+['lpips_sd']].rename(columns={'lpips_sd':'across-outfit LPIPS SD'})))
parts.append(table('### Per-outfit winners and optimization trajectory',winst[['dataset','outfit','best_frozen','best_overall','E_init','E0','E100','E300','E1000']]))
parts.append('### Six-image budget and timestamp selection')
rs=repeat.groupby(['dataset','configuration'])[['lpips','psnr','ssim','iou','within_repeat_lpips_sd']].mean().reset_index()
parts.append(table('These are unselected means over three distinct observation subsets per outfit. The last column is the mean within-outfit sample SD over repeats.',rs))
for ds in dsnames:
    v=rs[rs.dataset==ds].set_index('configuration');best=v.lpips.idxmin();sg=single[single.dataset==ds]
    wr=w.loc[ds];rb=repeat[repeat.dataset==ds].pivot(index='outfit',columns='configuration',values='lpips')
    parts.append(f'On {ds}, {best} had the lowest repeat-averaged LPIPS ({v.loc[best,"lpips"]:.4f}). C0 was {v.loc["C0","lpips"]:.4f}. A mixed configuration beat C0 on {int((rb[["C1","C2","C3"]].min(axis=1)<rb.C0).sum())}/5 outfits (best retrospective configuration per outfit). Across the ten single timestamps, the mean within-outfit LPIPS span was {(sg["max"]-sg["min"]).mean():.4f}. Validation-selected B beat random A on {int((wr.B<wr.A-1e-9).sum())}/5. Averaging D beat A on {int((wr.D<wr.A-1e-9).sum())}/5 and B on {int((wr.D<wr.B-1e-9).sum())}/5.')
fd=w.loc['DNA-Rendering'];parts.append(f'The verified A-pose F averaged {fd.F.mean():.4f} LPIPS versus {fd.E0.mean():.4f} for the selected mixed starting latent and {fd.E.mean():.4f} after optimization. F beat the mixed initialization on {int((fd.F<fd.E0).sum())}/5 DNA outfits and E on {int((fd.F<fd.E).sum())}/5. The A-pose capture and its inferred mattes are an additional source of variation.')
parts.append(table('## Cross-timestamp consistency\n\nDistances use a fixed mean and standard deviation per channel estimated on the 100 candidate reconstructions. Each comparison uses all 9,284 valid spatial tokens. Cosine uses the flattened token tensor.',pair_summary.reset_index()))
for ds in dsnames:
    s=out[out.dataset==ds];x=fc[fc.dataset==ds];y=cam[(cam.dataset==ds)&(~cam.unchanged_order)];gv=geom[geom.dataset==ds];regq=reg[reg.dataset==ds].groupby('chart').mean(numeric_only=True).mean_variance.nlargest(3)
    parts.append(f'On {ds}, the mean per-outfit ratio of within-outfit MSE to between-outfit MSE in the same dataset was {s.ratio.mean():.3f}. With the same six physical cameras and image order held fixed across all ten timestamps, mean standardized MSE was {x.fixed_cameras_norm_mse.mean():.3f}, versus {x.original_norm_mse.mean():.3f} in the primary protocol. At the same timestamp, changing views/order gave mean MSE {y.same_time_camera_change_norm_mse.mean():.3f} over {len(y)} changed input sets. The highest average chart variances were '+', '.join(f'{k} ({v:.3f})' for k,v in regq.items())+'.')
parts.append('Holding all six cameras fixed preserves most of the cross-timestamp variation. Pose, visibility, time-dependent garment deformation and errors in the input fits remain coupled in that comparison.')
parts.append(table('### Decoded canonical geometry\n\nMeans over 45 corresponding Gaussian-field comparisons per outfit. XYZ is RMS Euclidean offset difference, scale is per-axis physical RMS, rotation uses the sign-invariant quaternion angle, and SH is coefficient RMS.',geom.groupby('dataset')[gc].mean().reset_index()))
parts.append(table('Mean within-outfit Spearman correlation between standardized latent MSE and each geometric or appearance difference. Repeated pairs share timestamps, so these are descriptive coefficients.',corr.groupby('dataset')[gc].mean().reset_index()))
parts.append('The cross-timestamp latents decode to different canonical surfaces and SH appearance. The rotation RMS values are below 0.001 degrees in these captures. The largest measured geometry change is in canonical position. Absolute reconstruction error against a true canonical mesh remains unknown.')
parts.append('### Optimization and feature distribution')
for ds in dsnames:
    sub=deviation[deviation.dataset==ds];last=sub[sub.step==1000];first=sub[sub.step==0];di=distribution[distribution.dataset==ds];wr=w.loc[ds];mt=t[t.dataset==ds].groupby('method')[metrics].mean(); e=mt.loc['E']-mt.loc['E0']
    parts.append(f'On {ds}, at step 1,000 the mean standardized RMS movement from initialization was {last.normalized_rms.mean():.3f}, compared with {di.candidate_pair_max_rms.mean():.3f} for the mean outfit maximum between two candidate timestamps. The fraction of scalar features outside ±3 shared channel SDs changed from {pct(first.outside_3sd.mean())} to {pct(last.outside_3sd.mean())}. Mean held-out changes were {e.psnr:+.2f} dB PSNR, {e.ssim:+.4f} SSIM, {e.lpips:+.4f} LPIPS and {e.iou:+.4f} mask IoU.')
parts.append(f'{int(distribution.regularized_comparison_triggered.sum())}/10 outfits crossed the prespecified drift trigger. The saved nearest-candidate distances and per-channel statistics measure displacement in the sampled feature distribution. They do not establish whether an optimized latent lies on the full pretrained model manifold.')
consider=t[t.method.isin(['E0','E100','E300','E1000'])].groupby('method')[metrics].mean()
frac=(consider.loc['E0','lpips']-consider.loc['E300','lpips'])/(consider.loc['E0','lpips']-consider.loc['E1000','lpips'])
parts.append(f"At 300 updates, the held-out LPIPS gain was {pct(frac)} of the gain after 1,000. The 300-update targets are an available lower-cost option. All four checkpoints are saved for each outfit.")
parts.append('## Compute and reproducibility')
budgetgroup=bd.groupby('method').agg(mean_stage_seconds=('measured_seconds','mean'),max_peak_GiB=('peak_GiB','max'),mean_stage_renders=('measured_stage_renders','mean')).reindex(names).reset_index()
parts.append(table('Measured wall times on allocated B200s include image I/O, latent extraction, rendering and scoring within each stage. Elapsed times varied with shared compute. GPU memory is peak allocated PyTorch memory. Aliases reuse cached work.',budgetgroup))
parts.append('For one standalone avatar A and F each use six images and one encoder pass. B uses 60 observations and ten passes, with 200 validation renders to rank the candidates. D reuses the same ten passes. C uses six images and one pass per repeat. Three repeats cost up to three passes, with C0 reused from the singles. E searches nine six-image mixed subsets on validation, then samples 1,000 timestamp/camera observations with replacement. E’s 1,176 stage renders comprise 1,000 optimization renders, 160 validation/test checkpoint renders and 16 canonical views. Fixed-camera controls, gallery rendering and smoke-test resources are separate. The per-outfit resource ledgers give both logical and incremental costs.')
parts.append('## Protocol and limits\n\nThe candidate-only coordinate median fixes MHR identity, scale coefficients and expanded bone scales for the entire outfit. Pose and physical camera parameters stay paired with each image. The released final pass supplies [1, 9,284, 1,024] tokens. Replaying the canonical coarse token head and dense Gaussian decoder reproduced all six saved Gaussian fields within the numerical smoke-test tolerances. The released held-out driving-pose branch supplies pose-dependent displacement, followed by MHR LBS. All model and perceptual-network parameters stayed frozen. Adam updated only the latent, at 0.001. The loss was 0.8 masked RGB L1 + 0.2 (1 − SSIM) + 1.0 VGG LPIPS + 0.5 alpha L1. Held-out views were used only to measure the prespecified checkpoints and final methods.\n\nPSNR and SSIM follow the released ARG metric implementation. They multiply predicted and captured images by the ground-truth mask, then reduce over the entire calibrated frame. LPIPS uses white background composites. Silhouette IoU thresholds alpha and mask at 0.5. Frames preserve aspect ratio with long side capped at 768 pixels. Absolute image scores depend on subject size in frame. Validation determined B, the displayed C repeats and E initialization. E was scored after a fixed 1,000 updates.\n\nDNA samples come from the 39 indexed Part 1 outfits with a verified action-to-A-pose correspondence. One motion capture was selected per verified outfit identity. The official A-pose RGB captures lacked person masks in our index, so six BiRefNet-HR mattes per outfit were used for input preparation. MVHumanNet++ has substantially wider spacing between released timestamps. Five outfits per dataset limit generalization. The nominal canonical views use zero joint motion and the fixed shape of the outfit. A matching canonical photograph is unavailable.\n\nShared channel and PCA statistics, all 4,950 pairwise comparisons, all 450 canonical geometry comparisons, per-view measurements and the exact seed-42 sampling manifest accompany this report. The shared statistics are calibrated on these ten outfits. A full target-building pipeline should estimate production normalization on its training split. Source checkpoint ARGAvatar-Final.pth, SHA-256 9a62fc4be38143742f7d9b572d0db43913ea8b6256668af6a7d5c38624bd45a2, upstream ARG-Avatar commit 19a6583b262ca6238b8926742b4393748a523468.')
(R/'summary.md').write_text('\n\n'.join(parts)+'\n')
print('Finished',len(m),'primary and alias camera-level rows,',len(fcmetrics),'fixed-camera control rows',flush=True)
