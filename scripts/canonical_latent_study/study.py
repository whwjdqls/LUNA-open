"""Frozen ARG canonical-token study. Run in the pinned ARG inference environment."""
import argparse
import csv
import hashlib
import json
import math
import random
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import lpips
from scripts.inference import infer_argavatar as arg
from scripts.inference.canonical_view import _orbit_camera
from xlib.dataset.collate import collate_with_pil_images
from xlib.train.metrics import compute_lpips_masked, compute_psnr, compute_ssim
from synchronized import InMemoryARGImages
from arg_pose import camera_pose
from captures import Capture

ATTR = ('xyz','offset_xyz','scale','rotation','sh','opacity')
ROOT=Path('/ceph/projects/lingjie6/impossible/jungbinc/experiments/canonical_latent_study')


def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(path)


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(path)


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def png(path,x):
    path.parent.mkdir(parents=True,exist_ok=True)
    a=x.detach().float().clamp(0,1).mul(255).round().byte().cpu().permute(1,2,0).numpy()
    Image.fromarray(a).save(path)


def gpu(value):
    if torch.is_tensor(value):return value.cuda()
    if isinstance(value,dict):return {k:gpu(v) for k,v in value.items()}
    return value


class Study:
    def __init__(self, case):
        self.case=case
        self.out=ROOT/case['dataset']/case['id']
        self.out.mkdir(parents=True,exist_ok=True)
        self.processor=InMemoryARGImages()
        self.capture=Capture(case['source'],cache_rectification=True).__enter__()
        self.ap=Capture(case['F']['source'],cache_rectification=True).__enter__() if case['F'] else None
        cv2.setNumThreads(1)
        torch.manual_seed(42)
        args=arg.load_config('configs/ARGAvatar-Final.yaml')
        cfg=arg.resolve_sam3d_cfg(args,'configs/ARGAvatar-Final.yaml')
        arg.set_gaussian_type('3d')
        self.model=arg.setup_model_sam3d(args,cfg,torch.device('cuda')).eval().requires_grad_(False)
        self.model.return_intermediate_results=False
        self.lossnet=lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
        self.fits={}
        for label,path in case['frames'].items():
            with np.load(path) as fit:self.fits[int(label)]={k:fit[k] for k in fit.files}
        if self.ap:
            with np.load(case['F']['fit']) as fit:self.fits['F']={k:fit[k] for k in fit.files}
        self.identity={}
        for key in ('shape','scale','mhr_model_params'):
            v=np.stack([self.fits[t][key] for t in case['candidate']])
            if key=='mhr_model_params':v=v[:,127:]
            self.identity[key]=np.median(v,axis=0).astype('float32')
        for fit in self.fits.values():
            fit['shape']=self.identity['shape'];fit['scale']=self.identity['scale']
            fit['mhr_model_params'][127:]=self.identity['mhr_model_params']
        self.anchors=self.model._prepare_gs_tpose(1)
        enc=self.model.uv_encoding
        assert enc.use_patch_mask
        self.layout=[dict(id=int(c.component_id),height=c.n_patches_h,width=c.n_patches_w,
                          indices=c.patch_mask.flatten().nonzero().flatten().cpu()) for c in enc.components]
        save(self.out/'layout.pt',self.layout)
        np.savez(self.out/'identity.npz',**self.identity)
        self.matte=None
        self.perf=[]
        self.rows=[]
        self.encodes=0;self.renders=0

    def pose(self,t,c):
        return camera_pose(self.fits[t],c)

    def raw(self,t,c):
        cam=self.ap if t=='F' else self.capture
        stamp=self.case['F']['time'] if t=='F' else t
        rgb,mask,K,E=cam.pixels(stamp,c)
        pose=self.pose(t,c);fit=self.fits[t]
        np.testing.assert_allclose(pose['cam_rot'],E[:3,:3]@fit['world_rot'],atol=1e-5)
        np.testing.assert_allclose(pose['pred_cam_t'],E[:3,:3]@fit['world_trans']+E[:3,3],atol=1e-5)
        if mask is None:
            assert t=='F'
            path=self.out/'inputs'/f'apose-mask-{c}.png'
            if not path.exists():raise ValueError(f'Missing precomputed A-pose matte {path}')
            mask=np.asarray(Image.open(path).convert('L'))
        assert np.any(mask>=128)
        return rgb,mask,K

    @lru_cache(maxsize=80)
    def reference(self,t,c):
        rgb,mask,K=self.raw(t,c)
        view=self.processor.prepare(f'{self.case["id"]}/{t}/{c}',rgb,mask,K)
        p=self.out/'inputs'/f'{t}-{c}.jpg';p.parent.mkdir(exist_ok=True)
        im=Image.fromarray(rgb);im.thumbnail((384,384));im.save(p,quality=90)
        return view

    def batch(self,obs):
        views=[self.reference(t,c) for t,c in obs]
        poses=[self.pose(t,c) for t,c in obs]
        sample={k:torch.stack([v[k] for v in views]) for k in self.processor.STACK_FIELDS}
        sample.update({k:torch.tensor([v[k] for v in views],dtype=torch.float32) for k in self.processor.TENSOR_FIELDS})
        for k in ('image_paths','raw_images','raw_masks'):sample[k]=[v[k] for v in views]
        sample['masks']=sample['masks'][:,:1]
        sample['input_view_mask']=torch.ones(len(obs),dtype=torch.bool)
        sample['input_pose_dic']={k:torch.stack([p[k] for p in poses]) for k in poses[0]}
        return gpu(collate_with_pil_images([sample]))

    def decode(self,z):
        m=self.model
        with torch.autocast('cuda',torch.bfloat16):
            token,_=m._predict_token_gs_for_block(z,len(m.rope3d_blocks)-1)
            raw=m._decode_dense_outputs(z,self.anchors,token['offset_xyz'].squeeze(1))['output_canonical_gs_dic']
        return {k:raw[k] for k in ATTR}

    @torch.no_grad()
    def encode(self,name,obs):
        file=self.out/'latents'/(name+'.pt')
        if file.exists():return load(file).cuda()
        batch=self.batch(obs)
        with torch.autocast('cuda',torch.bfloat16):
            out=self.model.two_phase_model_forward(batch)['passes'][-1]
        self.encodes+=1
        z=out['avatar_tokens'].float().detach()
        assert z.shape==(1,sum(len(c['indices']) for c in self.layout),1024)
        gs=self.decode(z)
        for k in ATTR:
            torch.testing.assert_close(gs[k].float(),out['output_canonical_gs_dic'][k].float(),rtol=.002,atol=.00002)
        save(file,z.cpu())
        return z

    @lru_cache(maxsize=384)
    def target(self,t,c):
        rgb,mask,K=self.raw(t,c)
        h,w=mask.shape[:2]
        ratio=min(1,768/max(h,w)); W,H=round(w*ratio),round(h*ratio)
        K=K.copy();K[0]*=W/w;K[1]*=H/h
        rgb=cv2.resize(rgb,(W,H),interpolation=cv2.INTER_AREA)
        mask=cv2.resize((mask>=128).astype('float32'),(W,H),interpolation=cv2.INTER_AREA)
        gt=torch.from_numpy(rgb).cuda().permute(2,0,1).float()/255
        mask=torch.from_numpy(mask).cuda()[None]
        p=gpu(self.pose(t,c))
        cam,_=arg.build_gs_camera(p['pred_cam_t'],torch.from_numpy(K).float().cuda(),H,W,
                                   cam_rot=p['cam_rot'],model_trans=p['cam_trans'])
        return (gt*mask+1-mask,mask,cam)

    @lru_cache(maxsize=24)
    @torch.no_grad()
    def lbs(self,t):
        f=self.fits[self.case['candidate'][0] if t=='rest' else t]
        m=torch.from_numpy(f['mhr_model_params']).float().cuda().view(1,1,-1).clone()
        if t=='rest':m[:,:,:127]=0
        frame=dict(model_params=m,shape_params=torch.from_numpy(self.identity['shape']).cuda().view(1,-1),
                   expr_params=m.new_zeros(1,1,72))
        return self.model.mhr_animatable_gs.precompute_lbs_cache([frame]),m.reshape(1,-1)

    def articulate(self,z,gs,t):
        cache,params=self.lbs(t)
        offset=None
        if t!='rest':
            # Released inference uses the held-out driving-pose branch for novel motion.
            with torch.autocast('cuda',torch.bfloat16):
                offset=arg.compute_frame_offset_pose(self.model,z,params)
        return arg.animate_gs(self.model.mhr_animatable_gs,gs,None,lbs_cache=cache,
                              pose_indices=[0],to_colmap=True,offset_pose=offset)[0]

    def render(self,obj,cam):
        result=arg.render_posed_gs(obj,0,cam,torch.ones(3,device='cuda'))['body']
        self.renders+=1
        return result['image'][0].float(),result['mask'][0].float()

    def scores(self,rgb,alpha,gt,mask):
        l1=((rgb-gt).abs()*mask).sum()/(3*mask.sum()).clamp_min(1)
        perc=compute_lpips_masked(rgb,gt,mask,torch.ones(3,device='cuda'),self.lossnet)
        ssim=compute_ssim(rgb,gt,mask)
        fg=mask>.5;pd=alpha>.5
        return dict(rgb_l1=l1,lpips=perc,ssim=ssim,alpha_l1=(alpha-mask).abs().mean(),
                    psnr=compute_psnr(rgb,gt,mask),iou=(fg&pd).sum()/(fg|pd).sum().clamp_min(1))

    @torch.no_grad()
    def evaluate(self,name,z,split):
        receipt=self.out/'evaluations'/name/(split+'.json')
        if receipt.is_file():
            rows=json.loads(receipt.read_text());self.rows.extend(rows)
            return np.mean([v['lpips'] for v in rows])
        gs=self.decode(z); rows=[]
        for t in self.case[split]:
            obj=self.articulate(z,gs,t)
            for c in self.case['evaluation_cameras']:
                gt,mask,cam=self.target(t,c)
                rgb,alpha=self.render(obj,cam)
                row=dict(method=name,split=split,timestamp=t,camera=c)
                row.update({k:float(v) for k,v in self.scores(rgb,alpha,gt,mask).items()})
                assert all(math.isfinite(row[k]) for k in ('psnr','lpips','iou','ssim'))
                rows.append(row)
                if split=='test' and c==self.case['evaluation_cameras'][0]:
                    png(self.out/'novel_pose_renders'/name/f'{t}.jpg',rgb)
                    png(self.out/'novel_pose_renders'/'GT'/f'{t}.jpg',gt)
        dump(receipt,rows)
        self.rows.extend(rows)
        return np.mean([v['lpips'] for v in rows])

    def step(self,z,t,c):
        gt,mask,cam=self.target(t,c)
        rgb,alpha=self.render(self.articulate(z,self.decode(z),t),cam)
        m=self.scores(rgb,alpha,gt,mask)
        return .8*m['rgb_l1'] + m['lpips'] + .2*(1-m['ssim']) + .5*m['alpha_l1']

    @torch.no_grad()
    def canonical(self,name,z):
        obj=self.articulate(z,self.decode(z),'rest')
        if not hasattr(self,'orbit'):
            xyz=obj.xyz[0,0].float();center=(xyz.amax(0)+xyz.amin(0))/2;q=xyz-center
            radius=q[:,[0,2]].norm(dim=-1);ratio=1.2/.435
            depth=1.035*max((radius+ratio*q[:,1].abs()).max().item(),radius.max().item()*math.sqrt(1+ratio**2))
            K=xyz.new_tensor([[460.8,0,192],[0,460.8,192],[0,0,1]])
            self.orbit=[_orbit_camera(center,depth,a,K,384,384)[0] for a in [0,math.pi,math.pi/2,-math.pi/2]]
        for label,cam in zip(['front','back','left','right'],self.orbit):
            png(self.out/'canonical_renders'/name/(label+'.jpg'),self.render(obj,cam)[0])

    def smoke(self):
        z=self.encode('S0',self.case['singles'][str(self.case['candidate'][0])])
        self.encode('C1r0',self.case['C']['C1r0'])
        z=z.detach().requires_grad_(True)
        t=self.case['candidate'][1];c=self.case['input_pool'][0]
        opt=torch.optim.Adam([z],lr=.001)
        loss=self.step(z,t,c);loss.backward()
        norm=float(z.grad.norm());assert norm>0 and torch.isfinite(z.grad).all()
        assert all(p.grad is None and not p.requires_grad for p in self.model.parameters())
        before=z.detach().clone();opt.step()
        delta=float((before-z.detach()).abs().mean());assert delta>0
        dump(self.out/'smoke.json',dict(loss=loss.item(),gradient_norm=norm,mean_update=delta,
             tokens=list(z.shape),coarse_dense_replay=True,pose_dependent=True,peak_GiB=torch.cuda.max_memory_allocated()/2**30))
        print('SMOKE PASSED',self.case['id'],flush=True)

    def record(self,name,start,enc,renders,images,iterations=0):
        torch.cuda.synchronize()
        self.perf.append(dict(method=name,wall_seconds=time.monotonic()-start,ARG_forwards=self.encodes-enc,
            renders=self.renders-renders,peak_GiB=torch.cuda.max_memory_allocated()/2**30,input_images=images,iterations=iterations))
    def tick(self):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        return time.monotonic(),self.encodes,self.renders

    def run(self):
        c=self.case; zdict={};val={};aliases={}
        for i,t in enumerate(c['candidate']):
            n=f'S{i}'; tick=self.tick(); z=self.encode(n,c['singles'][str(t)]);zdict[n]=z.cpu()
            val[n]=self.evaluate(n,z,'validation');self.evaluate(n,z,'test')
            self.record(n,*tick,6)
        aliases['A']=f'S{c["candidate"].index(c["A"])}'
        aliases['B']=min(val,key=val.get)
        for n,obs in sorted(c['C'].items()):
            tick=self.tick()
            if n.startswith('C0'):
                alias=f'S{c["candidate"].index(obs[0][0])}';aliases[n]=alias;val[n]=val[alias]
            else:
                z=self.encode(n,obs);zdict[n]=z.cpu();val[n]=self.evaluate(n,z,'validation');self.evaluate(n,z,'test')
            self.record(n,*tick,6)
        for i in range(4):
            names=[f'C{i}r{r}' for r in range(3)]
            aliases[f'C{i}']=min(names,key=val.get)
        best_cfg=min(range(1,4),key=lambda i:np.mean([val[f'C{i}r{r}'] for r in range(3)]))
        init=aliases[f'C{best_cfg}']
        def actual(n):
            while n in aliases:n=aliases[n]
            return n
        tick=self.tick()
        z=sum(zdict[f'S{i}']/10 for i in range(10)).cuda()
        save(self.out/'latents/D.pt',z.cpu());zdict['D']=z.cpu()
        self.evaluate('D',z,'validation');self.evaluate('D',z,'test');self.record('D',*tick,60)
        if self.ap:
            tick=self.tick();z=self.encode('F',[['F',cam] for cam in c['F']['cameras']]);zdict['F']=z.cpu()
            self.evaluate('F',z,'validation');self.evaluate('F',z,'test');self.record('F',*tick,6)
        for n in ['A','B','C0','C1','C2','C3','D']+(['F'] if self.ap else []):
            self.canonical(n,zdict[actual(n)].cuda())
        # Checkpoints use held-out scores only after E's initialization/iteration budget are fixed.
        tick=self.tick();initial=zdict[actual(init)].cuda()
        z=initial.detach().clone().requires_grad_(True);opt=torch.optim.Adam([z],lr=.001)
        rand=random.Random('42/optimization/'+c['id'])
        for step in range(1001):
            if step in (0,100,300,1000):
                name=f'E{step}';save(self.out/'optimization'/(name+'.pt'),z.detach().cpu())
                self.evaluate(name,z.detach(),'validation');self.evaluate(name,z.detach(),'test');self.canonical(name,z.detach())
                print(c['id'],name,'RMS delta',float((z-initial).square().mean().sqrt()),flush=True)
            if step==1000:break
            t=rand.choice(c['candidate']);cam=rand.choice(c['input_pool'])
            opt.zero_grad(set_to_none=True);loss=self.step(z,t,cam);loss.backward()
            if not torch.isfinite(loss) or not torch.isfinite(z.grad).all():raise FloatingPointError((step,t,cam))
            gn=float(z.grad.norm());opt.step()
            with (self.out/'optimization'/'trace.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=step+1,loss=loss.item(),grad_norm=gn,t=t,camera=cam))+'\n')
        self.record('E',*tick,len(c['candidate'])*len(c['input_pool']),1000)
        aliases['E']='E1000'
        original=list(self.rows)
        for n in aliases:
            self.rows.extend([{**r,'method':n} for r in original if r['method']==actual(n)])
        with (self.out/'metrics.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(self.rows[0]));w.writeheader();w.writerows(self.rows)
        dump(self.out/'selection.json',dict(aliases=aliases,validation_lpips=val,E_init=actual(init),
             E_configuration=f'C{best_cfg}',per_method=self.perf))
        print('OUTFIT COMPLETE',c['id'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('index',type=int);p.add_argument('stage',choices=['smoke','run'])
    a=p.parse_args();case=json.loads((ROOT/'sampling_manifest.json').read_text())['outfits'][a.index]
    runner=Study(case);getattr(runner,a.stage)()
