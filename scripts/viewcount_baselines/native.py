"""Released LHM/LHM++ evaluation at ARG's actual output cameras and resolution."""
import csv,dataclasses,gc,hashlib,importlib.util,json,math,os,subprocess,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch,torch.nn.functional as F,lpips
from foreground import MATCHED
from luna_open.frozen_lhm import FrozenNative
from luna_open.native_baselines import blank_motion
from luna_open.native_rng import isolated_generators
ROOT=Path('/ceph/projects/lingjie6/impossible/jungbinc/experiments/arg-lhm-viewcount-20261207');V=Path('/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-view-count-20261202-v1');WORK=Path('/vast/projects/lingjie6/impossible/jungbinc')
EXE=next((V/'orbit-codec/imageio_ffmpeg/binaries').glob('ffmpeg-linux*'))
spec=importlib.util.spec_from_file_location('arg_metrics','/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-animator-tta-20261128/upstream/xlib/train/metrics.py')
metrics=importlib.util.module_from_spec(spec);spec.loader.exec_module(metrics)
def T(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
def arr(x):
    return x.float().clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy()
def body(raw,bind):
    m=blank_motion(torch.device('cuda'))
    for s,k,shape in [('global_orient','root_pose',(3,)),('body_pose','body_pose',(21,3)),('left_hand_pose','lhand_pose',(15,3)),('right_hand_pose','rhand_pose',(15,3)),('transl','trans',(3,))]:
        m[k]=T(raw[s]).reshape(1,1,*shape)
    for k in ('jaw_pose','leye_pose','reye_pose','expr'):
        if k in raw:m[k]=T(raw[k]).reshape_as(m[k])
    m['betas']=T(raw['betas']).reshape(1,10);m['transform_mat_neutral_pose']=bind
    return m
def inputs(prep,recs,method):
    output=[]
    for i,rec in enumerate(recs[:6]):
        p=Path(rec['path']);digest=hashlib.sha256(p.read_bytes()).hexdigest()
        with Image.open(prep/f'{method}{i}.png') as im:
            rgb=torch.from_numpy(np.asarray(im.convert('RGB')).copy()).permute(2,0,1).float()/255
        output.append(dict(rgb=rgb,source_image_path=str(p),sources={'image':digest}))
    return output
def lhm_predictions(native,refs,counts):
    # Common neutral query locations and bind frame are reused for every image.
    model=native.model
    with torch.autocast('cuda',torch.bfloat16):
        query,initial=model.renderer.get_query_points(blank_motion(torch.device('cuda')),torch.device('cuda'))
        accum=None;out={};first=None
        for n,ref in enumerate(refs[:max(counts)],1):
            image=ref['rgb'][None].cuda()
            face,_=native.head_crop.get(ref);face=face[None,None].cuda()
            if model.facesr:face=model.obtain_facesr(face)
            z,imfeat=model.forward_latent_points(image,face[:,0],None,query)
            if first is None:first=(imfeat,image)
            accum=z.float() if accum is None else accum+z.float()
            if n in counts:
                q=query.clone()
                gs,qq,init=model.renderer.forward_gs((accum/n).to(z.dtype),q,dict(initial),additional_features=dict(image_feats=first[0],image=first[1]))
                out[n]=dict(attributes={f.name:getattr(gs[0],f.name) for f in dataclasses.fields(gs[0])},query=qq,bind=init['transform_mat_neutral_pose'])
    return out
def render_fn(native,frozen,raw):
    model=native.model;rr=model.renderer
    gs=native._lbs(frozen,raw)
    if native.method=='lhm':
        from LHM.models.rendering.gs_renderer import GaussianModel
    else:
        from core.structures.gaussian_model import GaussianModel
    obj=GaussianModel(gs.means[0].float(),gs.opacities[0,:,None].float(),gs.quaternions[0].float(),gs.scales[0].float(),gs.colors[0,:,None].float(),True)
    def render(E,K,h,w,bg):
        c2w=torch.linalg.inv(E)[None]
        if native.method=='lhm':
            y=rr.forward_single_batch([obj],c2w,K[None],h,w,bg[None])
            return y['comp_rgb'][0].permute(2,0,1).float(),y['comp_mask'][0].permute(2,0,1).float()
        ex=frozen['extra'];patch=model.neural_renderer.enc_patch_size
        H=math.ceil(h/patch)*patch;W=math.ceil(w/patch)*patch
        y=rr._render_views([obj],c2w,K[None],H,W,bg[None],False,patch_size=model.neural_renderer_patch_size,features=ex['latent'][0])
        y=rr._combine_outputs([y],[])
        with torch.autocast('cuda',torch.bfloat16):
            rgb,mask=model.neural_renderer(ex['image'],y['comp_features'],ex['embedding'],H,W,pos_emb_list=ex['positions'])
        return rgb[0,0,:h,:w].permute(2,0,1).float(),mask[0,0,:h,:w].reshape(h,w)[None].float()
    return render
def orbit(render,qa,path):
    K=T([[460.8,0,192],[0,460.8,192],[0,0,1]])
    center=T(qa['center']);depth=qa['depth'];flip=torch.diag(T([1,-1,-1]))
    tmp=path.with_suffix('.part.mp4')
    cmd=[str(EXE),'-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','384x384','-r','12','-i','pipe:0','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart','-y',str(tmp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for i in range(48):
            a=2*math.pi*i/48;s=math.sin(a);c=math.cos(a);rot=T([[c,0,-s],[0,1,0],[s,0,c]])
            eye=center+depth*T([-s,0,-c]);E=torch.eye(4,device='cuda');E[:3,:3]=rot@flip;E[:3,3]=-rot@eye
            rgb,alpha=render(E,K,384,384,T([1,1,1]))
            assert torch.isfinite(rgb).all() and (alpha>.3).any()
            proc.stdin.write(arr(rgb).tobytes())
    finally:proc.stdin.close()
    if proc.wait():raise RuntimeError(path)
    tmp.replace(path)
def ground(rec,limit):
    w0,h0=rec['size'];scale=min(1,limit/h0);h=round(h0*scale);w=round(w0*scale)
    def read(f,color):
        with Image.open(f) as im:a=np.asarray(im.convert(color)).copy()
        if a.ndim==2:a=a[:,:,None]
        a=torch.from_numpy(a).permute(2,0,1).cuda().float()/255
        return F.interpolate(a[None],(h,w),mode='bilinear',align_corners=False)[0] if scale<1 else a
    image=read(rec['path'],'RGB');mask=read(rec['mask'],'L');bg=T(rec['bg']).reshape(3)
    K=T(rec['K']);K[:2]*=scale
    return image*mask+(1-mask)*bg[:,None,None],mask,bg,T(rec['E']),K,h,w
@torch.inference_mode()
def run(native,key,net,counts):
    prep=ROOT/'prep'/key
    while not (prep/'manifest.json').is_file():time.sleep(5)
    data=json.loads((prep/'manifest.json').read_text());recs=data['observations']
    from references import build
    if not (prep/'lhmpp5.png').exists():
        import fcntl
        with (prep/'input-crop.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (prep/'lhmpp5.png').exists():build(recs,prep)
    mode = os.getenv('BENCH_INPUT_MODE', 'original')
    crop_study = mode in ('released-input','benchmark-input','pack-input')
    if not crop_study and mode not in ('original','matched','portrait-white','square-scene-white'):
        raise ValueError(mode)
    neu=key.startswith('neu/')
    root=ROOT
    if crop_study:
        if not neu or os.getenv('BENCH_LHM_TRACK')!='fp32':
            raise ValueError('Reference crop comparison requires NeuMan FP32 LHM-Track records')
        folder=ROOT/'lhm_track_fp32/source_crop_study/inputs'/mode/native.method/key.split('/')[1]
        refs=[]
        for i,rec in enumerate(recs[:max(counts)]):
            audit=json.loads((folder/f'{i}.json').read_text())
            digest=hashlib.sha256(Path(rec['path']).read_bytes()).hexdigest()
            assert audit['rel']==rec['rel'] and audit['sha256']==digest
            rgb=torch.load(folder/f'{i}.pt',map_location='cpu',weights_only=True)
            assert list(rgb.shape)==audit['shape'] and torch.isfinite(rgb).all()
            refs.append(dict(rgb=rgb,source_image_path=rec['path'],sources={'image':digest}))
    elif mode=='matched':
        root=MATCHED
        folder=MATCHED/'prep'/key
        if not (folder/'audit.json').exists(): raise FileNotFoundError(folder/'audit.json')
        refs=[]
        for i,rec in enumerate(recs[:6]):
            image=torch.load(folder/f'body{i}.pt',map_location='cpu',weights_only=True)
            refs.append(dict(rgb=image,source_image_path=rec['path'],sources={'image':hashlib.sha256(Path(rec['path']).read_bytes()).hexdigest()}))
    else:
        refs=inputs(prep,recs,'ref' if mode=='square-scene-white' or os.getenv('BENCH_ARG_CROP')=='1' else native.method)
        if mode=='portrait-white':root=ROOT/'portrait_white'
        elif mode=='square-scene-white':root=ROOT/'square_scene_white'
        elif os.getenv('BENCH_ARG_CROP')=='1':root=ROOT/'shared_arg_crop_control'
    public_camera=os.environ.get('BENCH_EXAVATAR_CAMERA')
    if public_camera:
        if mode!='matched':raise ValueError('Public pose comparison requires matched references')
        from public_neuman import records_for
        recs=records_for(ROOT,key,recs,public_camera)
        root=ROOT/'public_smplx'/public_camera
    if os.environ.get('BENCH_LHM_TRACK'):
        if public_camera or not neu or (not crop_study and mode not in ('matched','portrait-white')):
            raise ValueError('LHM-Track requires a NeuMan reference configuration')
        from tracked_records import records_for
        track_run={'1':'lhm_track','fp32':'lhm_track_fp32'}[os.environ['BENCH_LHM_TRACK']]
        recs=records_for(ROOT,key,recs,run=track_run)
        root=(ROOT/track_run/'source_crop_study' if crop_study else ROOT/track_run)/mode
    if not neu:qa=json.loads((V/'orbit-qa/final'/(key.replace('/','-')+'.json')).read_text())
    native.motion=body
    if native.method=='lhm':
        with isolated_generators(native.model):torch.manual_seed(42);zs=lhm_predictions(native,refs,counts)
    for n in counts:
        folder=root/native.method/key/f'n{n}';folder.mkdir(parents=True,exist_ok=True)
        if (folder/'done.json').exists():continue
        if native.method=='lhm':frozen=zs[n]
        else:
            with isolated_generators(native.model),torch.autocast('cuda',torch.bfloat16):
                torch.manual_seed(42)
                model=native.model;images=torch.stack([v['rgb'] for v in refs[:n]])[None].cuda()
                query,initial=model.renderer.get_query_points(None,blank_motion(torch.device('cuda')),device=images.device)
                z,im,emb,pos,_,_=model.forward_latent_points(images,None,query,ref_imgs_bool=torch.ones(images.shape[:2],dtype=torch.bool,device='cuda'))
                attrs,query,initial=model.renderer.forward_gs(z,query,initial,additional_features=dict(image_feats=im,image=images[:,0]))
                frozen=dict(attributes={f.name:getattr(attrs[0],f.name) for f in dataclasses.fields(attrs[0])},query=query,bind=initial['transform_mat_neutral_pose'],extra=dict(image=im,embedding=emb,positions=pos,latent=z))
        rows=[];tasks=list(range(len(recs))) if neu else list(range(6,len(recs)))
        show=set(np.round(np.linspace(6,len(recs)-1,6)).astype(int)) if neu else set(tasks)
        for i in tasks:
            rec=recs[i]
            # The official NeuMan evaluator sets its target background to one.
            if neu and (crop_study or mode in ('matched','portrait-white','square-scene-white')):rec=dict(rec,bg=[1.,1.,1.])
            gt,mask,bg,E,K,h,w=ground(rec,1024 if neu else 720)
            with torch.autocast('cuda',enabled=False):
                fn=render_fn(native,frozen,rec['body']);rgb,alpha=fn(E,K,h,w,bg)
            assert rgb.shape==gt.shape and alpha.shape==mask.shape,(rgb.shape,alpha.shape,mask.shape)
            fg=mask>.5;pd=alpha>.5
            assert torch.isfinite(rgb).all() and torch.isfinite(alpha).all()
            vals=[float(v) for v in (metrics.compute_psnr(rgb,gt,mask),metrics.compute_ssim(rgb,gt,mask),metrics.compute_lpips_masked(rgb,gt,mask,bg,net),(fg&pd).sum()/(fg|pd).sum().clamp_min(1))]
            assert np.isfinite(vals).all()
            rows.append(dict(index=i,rel=rec['rel'],input=(i<n),psnr=vals[0],ssim=vals[1],lpips=vals[2],iou=vals[3]))
            if i in show:
                Image.fromarray(arr(rgb)).save(folder/f'view{i:03d}.png')
                if n==counts[0] and native.method=='lhm':
                    Image.fromarray(arr(gt)).save(folder/f'gt{i:03d}.png')
        if not neu:
            for tag,record in [('canonical',data['rest']),('posed',recs[6+qa['target_index']]['body'])]:
                fn=render_fn(native,frozen,record);orbit(fn,qa,folder/(tag+'.mp4'))
        with (folder/'metrics.csv').open('w') as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
        (folder/'done.json').write_text(json.dumps(dict(key=key,method=native.method,refs=n,images=len(rows),mean_iou=float(np.mean([a['iou'] for a in rows])))))
        print('COMPLETE',native.method,key,n,len(rows),flush=True)
        del frozen;torch.cuda.empty_cache()
    gc.collect()
if __name__=='__main__':
    method=sys.argv[1];counts=list(map(int,sys.argv[2].split(',')));keys=sys.argv[3:]
    torch.set_num_threads(4)
    nd=ROOT/'runtime'/method/keys[0].replace('/','-');nd.mkdir(parents=True,exist_ok=True)
    native=FrozenNative(method,WORK,nd,reference_size=1024,face_restoration=True)
    net=lpips.LPIPS(net='alex').cuda().eval().requires_grad_(False)
    for key in keys:run(native,key,net,counts)
