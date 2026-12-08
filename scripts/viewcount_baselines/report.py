"""Verify observation identities and aggregate exactly the released ARG reductions."""
import csv,json,sys,hashlib,zipfile,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
ROOT=Path('/ceph/projects/lingjie6/impossible/jungbinc/experiments/arg-lhm-viewcount-20261207');OLD=Path('/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-view-count-20261202-v1');UP=Path('/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-animator-tta-20261128/upstream');MET=['psnr','ssim','lpips','iou']
datasets={'dress':'4D-DRESS','dna':'DNA-Rendering','mvh':'MVHumanNet++','neu':'NeuMan'}
cases={c['key']:c for ds in ['dress','dna','mvh'] for c in json.loads((OLD/f'{ds}-cases.json').read_text())}
scenes=['bike','citron','jogging','lab','parkinglot','seattle']
keys=list(cases)+['neu/'+s for s in scenes]
methods=['ARG-Avatar','LHM','LHM++'];counts=(1,3,6)
rows=[];pose=[];manifests={}
def jsonread(f):return json.loads(f.read_text())
def add(method,n,key,index,rec,ismain,score):
    rows.append(dict(model=method,variant='query-feature mean' if method=='LHM' and n!=1 else 'released',photos=n,dataset=datasets[key.split('/')[0]],capture=key,index=index,image=rec['rel'],input=ismain,common_cross=index>=6,**{k:float(score[k]) for k in MET}))
for key in keys:
    keyslug=key.replace('/','-')
    assert (ROOT/'gallery'/keyslug/'ready').is_file()
    data=jsonread(ROOT/'prep'/key/'manifest.json');obs=data['observations'];manifests[key]=[dict(index=i,image=a['rel'],K=a['K'],E=a['E'],size=a['size']) for i,a in enumerate(obs)]
    for rec in obs:pose.append(dict(capture=key,index=rec['index'],mean_mm=rec['body']['mean_mm'],p95_mm=rec['body']['p95_mm']))
    neu=key.startswith('neu/');scene=key.split('/')[-1]
    for n in counts:
        if neu:
            ag=[x for x in map(json.loads,(ROOT/f'arg/neuman/run{n}-rows.jsonl').read_text().splitlines()) if Path(x['path']).parts[-3]==scene]
            assert len(ag)==len(obs)
            for i,(a,o) in enumerate(zip(ag,obs)):
                assert a['path'].endswith('/'+o['rel']) and a['input']==(i<n)
                add('ARG-Avatar',n,key,i,o,i<n,a)
        else:
            ag=jsonread(ROOT/'arg/results'/key/f'n{n:02d}.json')
            assert ag['refs']==cases[key]['refs'][:n]
            for i,(a,o) in enumerate(zip(ag['rows'],obs[6:],strict=True)):
                assert [a['frame'],a['camera']]==cases[key]['targets'][i]
                add('ARG-Avatar',n,key,i+6,o,False,a)
        for m,k in [('LHM','lhm'),('LHM++','lhmpp')]:
            f=ROOT/k/key/f'n{n}';assert (f/'done.json').is_file()
            scores=list(csv.DictReader((f/'metrics.csv').open()))
            assert len(scores)==(len(obs) if neu else 6)
            for score in scores:
                i=int(score['index']);o=obs[i]
                assert score['rel']==o['rel'] and (score['input']=='True')==(i<n)
                add(m,n,key,i,o,i<n,score)
raw=pd.DataFrame(rows);assert raw[MET].notna().all().all()
raw.to_csv(ROOT/'per_view.csv',index=False)
pd.DataFrame(pose).to_csv(ROOT/'pose_transfer.csv',index=False)
(ROOT/'observations.json').write_text(json.dumps(manifests,indent=1))
neu=raw[raw.dataset=='NeuMan']
assert all(len(g)==429 for _,g in neu.groupby(['model','photos']))
def average(df,group):return df.groupby(group,sort=False)[MET].mean().reset_index()
sc=average(neu[~neu.input],['capture','model','photos']);sc.to_csv(ROOT/'neuman_per_scene.csv',index=False)
tables=[]
for sub,group in [('cross',neu[~neu.input]),('input',neu[neu.input]),('common cross',neu[neu.common_cross])]:
    for (m,n),g in group.groupby(['model','photos']):
        z={k:g[k].mean() for k in MET}
        if m=='ARG-Avatar' and sub!='common cross':
            orig=jsonread(ROOT/f'arg/neuman/run{n}/eval_results.json')['datasets']['Neuman']
            assert len(g)==orig['n_'+sub]
            for k in MET[:3]:assert abs(z[k]-orig[k+'_'+sub])<.0001,(n,sub,k,z[k],orig[k+'_'+sub])
        tables.append(dict(split=sub,model=m,photos=n,observations=len(g),**z))
tables=pd.DataFrame(tables);tables.to_csv(ROOT/'neuman_scores.csv',index=False)
capture=average(raw[raw.dataset!='NeuMan'],['dataset','capture','model','photos']);capture.to_csv(ROOT/'capture_scores.csv',index=False)
table=average(capture,['dataset','model','photos']);table.to_csv(ROOT/'cross_dataset.csv',index=False)
stage=average(neu[neu.common_cross],['capture','model','photos']);stage.to_csv(ROOT/'neuman_common_per_scene.csv',index=False)
def name(m,n):return m+' (feature mean)' if m=='LHM' and n>1 else m
def pretty(df):
    j=df.copy()
    j['model']=[name(m,n) for m,n in zip(j.model,j.photos)]
    return j.rename(columns=dict(model='Model',photos='Photos',observations='Targets',psnr='PSNR ↑',ssim='SSIM ↑',lpips='LPIPS ↓',iou='IoU ↑')).to_markdown(index=False,floatfmt='.4f')
def top(sub):return tables[tables.split==sub].drop(columns='split').sort_values(['model','photos'])
def coord(sub,m,n,metric):return float(tables[(tables.split==sub)&(tables.model==m)&(tables.photos==n)][metric].iloc[0])
def delta(sub,m,k):return coord(sub,m,6,k)-coord(sub,m,1,k)
style={'ARG-Avatar':'#175f83','LHM':'#b45b36','LHM++':'#477848'}
fig,ax=plt.subplots(1,3,figsize=(11,3.9),layout='constrained')
for pane,k,y in zip(ax,['psnr','lpips','iou'],['PSNR (dB)','LPIPS-Alex','Silhouette IoU']):
    for m in methods:
        ys=[coord('common cross',m,n,k) for n in counts];pane.plot(counts,ys,marker='o',label=m+(' with feature mean at 3/6' if m=='LHM' else ''),color=style[m],ls='--' if m=='LHM' else '-')
    pane.set_xlabel('Reference photos');pane.set_xticks(counts);pane.set_ylabel(y);pane.grid(alpha=.2)
ax[1].legend(loc='best',fontsize=7)
fig.suptitle('NeuMan · identical 393 held-out photographs, six subjects')
fig.savefig(ROOT/'publication/neuman.png',dpi=160);plt.close(fig)
def wcount(m):
    j=stage[stage.model==m].pivot(index='capture',columns='photos',values='lpips')
    return int((j[6]<j[1]).sum())
means=pd.DataFrame(pose)
def err(ds):
    j=means[means.capture.str.startswith(ds+'/')];return np.mean(j.mean_mm)
report=['# ARG-Avatar, LHM and LHM++ with one, three and six reference photographs',
'We evaluated the released ARG-Avatar, LHM-500M and LHM++-700M checkpoints without training or per-subject optimization. The three capture datasets reuse all nine outfits, ordered photographs and held-out poses from the earlier view-count study. NeuMan uses the released ARG-Avatar evaluation protocol for all six scenes.',
'## NeuMan results on the same photographs',
'The common comparison contains 393 photographs after removing all six candidate references for each scene. Every cell below evaluates identical physical frames. Images are weighted equally, as in the released evaluator.',
pretty(top('common cross'))]
for m in methods:
    phrase=name(m,6)
    report.append(f'{phrase} moved from {coord("common cross",m,1,"psnr"):.2f} to {coord("common cross",m,6,"psnr"):.2f} dB and from {coord("common cross",m,1,"lpips"):.4f} to {coord("common cross",m,6,"lpips"):.4f} LPIPS. Six references reduced mean LPIPS relative to one on {wcount(m)}/6 scenes.')
report+=['## Released NeuMan protocol',
'ARG’s native cross group contains every photograph outside the current input prefix. This yields 423, 411 and 393 cross images at one, three and six references. The six candidate reference photographs per subject appear once in the 429-image sequence and are classified according to the current prefix. Scores below are image-weighted across scenes.',
pretty(top('cross')),'### Input-view reconstruction',pretty(top('input')),
'## Same outfits as the earlier study',
'Each capture has three held-out poses viewed by two physical cameras. Each dataset has three captures. The tables average within capture, then across captures. DNA-Rendering and MVHumanNet++ use distinct physical cameras at one timestamp. Four cameras are available for 4D-DRESS. The six-photo condition uses four cameras at the first timestamp and two cameras at a second timestamp. NeuMan is monocular video with references from different timestamps and camera positions.']
for ds in ('4D-DRESS','DNA-Rendering','MVHumanNet++'):
    report.extend(['### '+ds,pretty(table[table.dataset==ds].drop(columns='dataset').sort_values(['model','photos']))])
report+=['## Model interfaces and cameras',
'ARG-Avatar and LHM++ both consume all selected reference images jointly. LHM++ uses its native multiview attention, Gaussian features and DPT RGB/mask decoder. The released LHM identity encoder accepts one image. For the 3- and 6-photo LHM adaptation we evaluate each image independently at the same native neutral query points, average the query features in FP32, and decode the mean once with the released Gaussian head. One photo retains the single-image pathway. We label the added fusion operation in each quantitative table. A gallery cell labeled LHM with 3 or 6 photos refers to this adaptation.',
'All three models use the same nested source photographs. ARG uses its high-resolution body crop with the original scene background. LHM uses its released mask-guided portrait preprocessing with the supplied reference masks and a white background. LHM++ uses the same foreground composition resized to the 840 × 504 portrait canvas in its example inference pipeline. The input sheets show the exact body crops for each model. LHM also uses its released face detector and restoration on that same source photo. The original raw-camera intrinsics, orientations and image dimensions determine scoring. NeuMan uses ARG’s height cap of 1,024 pixels. The earlier three-dataset study used 720. LHM++ pads the right and bottom to a multiple of its seven-pixel DPT patch and crops the result back to the original evaluation rectangle. The captured target image and mask never enter appearance reconstruction.',
'ARG uses its MHR body and pose-dependent Gaussian deformation. LHM and LHM++ use their SMPL-X animation. We transferred the supplied root-factored MHR pose onto the released neutral SMPL-X topology with Meta’s barycentric MHR→SMPL-X correspondence and GPU geometry fitter. The first reference determines identity shape across all counts. The original body-to-camera transform is preserved, with the MHR-to-OpenCV axis conversion applied once. No target appearance enters the fit. The table records the residual difference between corresponding MHR and fitted SMPL-X surface points. The benchmark compares complete animation pipelines, including this transfer.',
'| Dataset | Mean per-image transfer error (mm) |\n| --- | ---: |\n'+'\n'.join(f'| {datasets[ds]} | {err(ds):.2f} |' for ds in ('neu','dress','dna','mvh')),
'ARG computes PSNR and SSIM on full calibrated images after applying the ground-truth foreground mask. LPIPS uses the released AlexNet backbone and background-filled RGB. We also report IoU with mask and predicted alpha thresholded at 0.5. Absolute scores depend on the subject size inside each image. The native LHM++ mask comes from its DPT decoder. All render and metric inputs were floating point. PNGs and H.264 were exported for display only.',
'The fitted SMPL-X body approximates the supplied MHR surface, and the two models have different LBS and appearance renderers. Differences between model families therefore include body transfer, articulation and appearance. Within a model, all three reference budgets retain the same target fits. Three captures per dataset and six NeuMan subjects limit generalization.',
'The orbit cameras replay the earlier study’s exact turntable center, radius, physical held-out pose and view direction. Each four-second orbit contains 48 synchronized frames. The photograph sheets identify the actual reference prefix. The NeuMan gallery shows six evenly indexed common-cross targets per subject, and the quantitative evaluation uses every target.',
'## Sources and artifacts',
'Released ARG-Avatar checkpoint and evaluation code, commit 19a6583b262ca6238b8926742b4393748a523468. [Evaluation source](https://github.com/AtlantixJJ/ARG-Avatar/blob/19a6583b262ca6238b8926742b4393748a523468/evaluation/argavatar/eval_argavatar.py)',
'Released LHM and LHM++ implementations. [LHM](https://github.com/aigc3d/LHM) · [LHM++](https://github.com/aigc3d/LHM-plusplus)',
'The archive contains measurements for each camera image, the ordered camera manifest, pose-transfer residuals, study code and reproduction instructions.']
control_file=ROOT/'shared_arg_crop_control/neuman_scores.csv'
if control_file.is_file():
    control=pd.read_csv(control_file)
    control=control[(control.split=='common cross')&(control.model!='ARG-Avatar')].copy()
    primary=top('common cross')
    joined=primary.merge(control,on=['model','photos'],suffixes=('_portrait','_arg_crop'))
    joined.to_csv(ROOT/'preprocessing_control.csv',index=False)
    lines=['## Reference preprocessing control','The same LHM and LHM++ predictions were also evaluated with the unmasked, square ARG body crop. This isolates the combined effect of foreground preparation and portrait framing. All poses, target images and metrics are identical.']
    for _,row in joined.iterrows():
        if row.photos==1:lines.append(f"{row.model} with one photo changed from {row.psnr_arg_crop:.2f} to {row.psnr_portrait:.2f} dB and from {row.lpips_arg_crop:.4f} to {row.lpips_portrait:.4f} LPIPS on the identical 393 frames when using the foreground portrait.")
    report[report.index('## Sources and artifacts'):report.index('## Sources and artifacts')]=lines
(ROOT/'summary.md').write_text('\n\n'.join(report)+'\n')
(ROOT/'publication/summary.json').write_text(json.dumps(dict(subjects=len(keys),total_metric_rows=len(raw),matched_frames=393,official_cross=[423,411,393],common=top('common cross').to_dict('records'),native=top('cross').to_dict('records'),wins={m:wcount(m) for m in methods}),indent=2))
with zipfile.ZipFile(ROOT/'publication/viewcount-measurements.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in [*ROOT.glob('*.csv'),ROOT/'summary.md',ROOT/'observations.json',ROOT/'publication/neuman.png',ROOT/'publication/summary.json']:
        z.write(f,f.name)
    for n in counts:z.write(ROOT/f'arg/neuman/run{n}/eval_results.json',f'official-arg-n{n}.json')
    for f in Path(__file__).parent.iterdir():
        if f.suffix in ('.py','.md','.sh'):z.write(f,'code/'+f.name)
print('Verified',len(rows),'camera-level measurements.',flush=True)
