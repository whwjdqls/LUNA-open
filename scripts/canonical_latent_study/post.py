"""Geometry, displacement, and identical-motion visualizations after selection is frozen."""
import csv
import json
import math
import random
import sqlite3
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from study import ROOT, Study, dump, save, load, png

FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FFMPEG=next(Path('/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-view-count-20261202-v1/orbit-codec/imageio_ffmpeg/binaries').glob('ffmpeg-linux*'))
def csvout(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def fields(m,z):
    g=m.decode(z)
    return [g[k].float().reshape(-1,d) for k,d in [('offset_xyz',3),('scale',3),('rotation',4),('sh',12)]]
def rms(x):return float(x.square().mean().sqrt())
def renderimage(x):
    return Image.fromarray(x.detach().clamp(0,1).mul(255).round().byte().cpu().permute(1,2,0).numpy())
def tile(canvas,image,box,label):
    x,y,w,h=box
    im=ImageOps.contain(image,(w-4,h-28),method=Image.Resampling.LANCZOS)
    canvas.paste(im,(x+(w-im.width)//2,y+25+(h-27-im.height)//2))
    ImageDraw.Draw(canvas).text((x+6,y+4),label,font=ImageFont.truetype(FONT,16),fill='#172735')
def metricrows(model,z,t,c):
    rgb,alpha=model.render(model.articulate(z,model.decode(z),t),model.target(t,c)[2])
    return rgb,alpha

def process(i):
    mfest=json.loads((ROOT/'sampling_manifest.json').read_text())
    c=mfest['outfits'][i];m=Study(c);p=m.out
    sel=json.loads((p/'selection.json').read_text());aliases=sel['aliases']
    def path(name):
        while name in aliases:name=aliases[name]
        return p/('optimization' if name.startswith('E') else 'latents')/(name+'.pt')
    shared=load(ROOT/'latent_statistics/shared.pt')
    sd=shared['std'].float().cuda().clamp_min(1e-7);mu=shared['mean'].cuda();basis=shared['basis'].cuda()
    with torch.no_grad():
        zs=[load(path(f'S{k}')).cuda() for k in range(10)]
        geom=[fields(m,z) for z in zs]
        pairs=[]
        for j in range(10):
            for k in range(j+1,10):
                a,b=geom[j],geom[k]
                qa=torch.nn.functional.normalize(a[2],dim=-1);qb=torch.nn.functional.normalize(b[2],dim=-1)
                chord=torch.minimum((qa-qb).norm(dim=-1),(qa+qb).norm(dim=-1))
                degrees=4*torch.asin((chord/2).clamp(max=1))*180/math.pi
                pairs.append(dict(outfit=c['id'],dataset=c['dataset'],i=j,j=k,
                    norm_latent_mse=float(((zs[j]-zs[k])/sd).square().mean()),
                    xyz_rms_mm=float((a[0]-b[0]).square().sum(-1).mean().sqrt()*1000),
                    scale_rms_mm=1000*rms(a[1]-b[1]),log_scale_rms=rms(a[1].log()-b[1].log()),
                    rotation_rms_deg=rms(degrees),sh_rms=rms(a[3]-b[3])))
        csvout(p/'geometry_pairs.csv',pairs);del geom
        methods=['A','B','C0','C1','C2','C3','D','E']+(['F'] if c['F'] else [])
        Z={n:load(path(n)).cuda() for n in methods}
        pcs={n:(((z[0]-mu)/sd)@basis).cpu() for n,z in Z.items()}
        save(p/'method_pca.pt',pcs)
        init=load(path(sel['E_init'])).cuda()
        Erows=[]
        for n in [0,100,300,1000]:
            z=load(path('E'+str(n))).cuda()
            Erows.append(dict(step=n,raw_rms=rms(z-init),normalized_rms=rms((z-init)/sd),
                nearest_candidate_rms=min(rms((z-v)/sd) for v in zs),
                outside_3sd=float((((z-mu)/sd).abs()>3).float().mean())))
        candidate_3sd=float(np.mean([float((((z-mu)/sd).abs()>3).float().mean()) for z in zs]))
        csvout(p/'optimization/deviation.csv',Erows)
        threshold=max(v['norm_latent_mse'] for v in pairs)**.5
        dump(p/'optimization/distribution.json',dict(candidate_3sd=candidate_3sd,
                    candidate_pair_max_rms=threshold,regularized_comparison_triggered=Erows[-1]['normalized_rms']>threshold))
        zmethods={k:(v,m.decode(v)) for k,v in Z.items()}
        cam=c['evaluation_cameras'][0]
        db=sqlite3.connect(Path(mfest['index']).as_uri()+'?mode=ro&immutable=1',uri=True)
        frames=db.execute("""select numeric_frame,path,c.selected_directory,s.masked_ids from frames f
            join captures c on c.id=f.capture_id join camera_sets s on s.id=f.camera_set_id
            where c.key=? and numeric_frame is not null order by numeric_frame""",(c['key'],)).fetchall()
        frames=[v for v in frames if cam in json.loads(v[3])]
        # Consecutive *released* timestamps; this qualitative motion is never used for selection.
        begin=(len(frames)-24)//2;frames=frames[begin:begin+24]
        dest=p/'comparisons';dest.mkdir(exist_ok=True)
        cmd=[str(FFMPEG),'-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1100x612','-r',
             '10' if c['F'] else '4','-i','pipe:0','-c:v','libx264','-threads','2','-pix_fmt','yuv420p',
             '-movflags','+faststart','-y',str(dest/'synchronized.mp4')]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        try:
            for t,file,folder,_ in frames:
                if t not in m.fits:
                    with np.load(Path(folder)/Path(file).name) as fit:m.fits[t]={k:fit[k] for k in fit.files}
                    f=m.fits[t];f['shape']=m.identity['shape'];f['scale']=m.identity['scale'];f['mhr_model_params'][127:]=m.identity['mhr_model_params']
                gt,mask,view=m.target(t,cam)
                yy,xx=torch.where(mask[0]>.5);margin=int((yy.max()-yy.min()).item()*.09+2)
                box=(max(0,xx.min().item()-margin),max(0,yy.min().item()-margin),min(gt.shape[-1],xx.max().item()+margin),min(gt.shape[-2],yy.max().item()+margin))
                canvas=Image.new('RGB',(1100,612),'white');draw=ImageDraw.Draw(canvas)
                draw.text((9,6),f"{c['dataset']}   {c['id']}   ·   driving frame {t}   ·   camera {cam}",font=ImageFont.truetype(FONT,18),fill='black')
                for cell,n in enumerate(['A','B','C0','C1','C2','C3','D','E','F','GT']):
                    if n=='F' and not c['F']: continue
                    rgb=gt if n=='GT' else m.render(m.articulate(*zmethods[n],t),view)[0]
                    tile(canvas,renderimage(rgb).crop(box),((cell%5)*220,32+(cell//5)*290,220,290),n)
                proc.stdin.write(canvas.tobytes())
        finally:proc.stdin.close()
        if proc.wait():raise RuntimeError('ffmpeg failed')
        dump(dest/'animation.json',dict(frames=[r[0] for r in frames],camera=cam))
        del zmethods,Z,zs
    if Erows[-1]['normalized_rms']>threshold:
        z=init.clone().requires_grad_(True);opt=torch.optim.Adam([z],lr=.001);rng=random.Random('42/optimization/'+c['id'])
        for step in range(1001):
            if step in (0,100,300,1000):
                name=f'Ereg{step}'
                save(p/'optimization'/(name+'.pt'),z.detach().cpu())
                for split in ('validation','test'):m.evaluate(name,z.detach(),split)
            if step==1000:break
            t=rng.choice(c['candidate']);cam=rng.choice(c['input_pool']);opt.zero_grad(set_to_none=True)
            loss=m.step(z,t,cam)+.1*((z-init)/sd).square().mean();loss.backward()
            if not torch.isfinite(z.grad).all():raise FloatingPointError(step)
            opt.step()
        csvout(p/'optimization/regularized.csv',m.rows)
    dump(p/'post.done.json',dict(frames=len(frames),geometry_pairs=len(pairs),shared_stats='candidate-only'))
    print('POST COMPLETE',c['id'],flush=True)
if __name__=='__main__':process(int(sys.argv[1]))
