"""Build model-specific NeuMan reference tensors without altering target records."""
import argparse
import hashlib
import json
import ast
import bisect
from pathlib import Path

import numpy as np
import torch
from PIL import Image

WORK=Path('/vast/projects/lingjie6/impossible/jungbinc')
ROOT=Path('/ceph/projects/lingjie6/impossible/jungbinc/experiments/arg-lhm-viewcount-20261207')
OUT=ROOT/'lhm_track_fp32/source_crop_study'
def observations(scene):
    return json.loads((ROOT/'prep/neu'/scene/'manifest.json').read_text())['observations'][:6]

def save(mode,method,scene,i,rec,rgb,mask):
    dest=OUT/'inputs'/mode/method/scene
    dest.mkdir(parents=True,exist_ok=True)
    rgb=rgb.contiguous().cpu().float()
    assert rgb.ndim==3 and rgb.shape[0]==3 and torch.isfinite(rgb).all() and rgb.min()>-0.1 and rgb.max()<1.1, (rgb.shape, rgb.min(), rgb.max())
    torch.save(rgb,dest/f'{i}.pt')
    Image.fromarray(rgb.permute(1,2,0).clamp(0,1).mul(255).round().byte().numpy()).save(dest/f'{i}.png')
    (dest/f'{i}.json').write_text(json.dumps(dict(rel=rec['rel'],sha256=hashlib.sha256(Path(rec['path']).read_bytes()).hexdigest(),
       shape=list(rgb.shape),rgb_range=[float(rgb.min()),float(rgb.max())], foreground_fraction=None if mask is None else float((mask>.5).mean()))))

def lhm(scenes,mode):
    from references import load_preprocessor
    crop=load_preprocessor()
    # The released parser calls np.float when packaging a preview.
    if 'float' not in np.__dict__: np.float=float
    if mode=='released-input':
        from engine.SegmentAPI import SAM
        weights=WORK/'assets/lhm_track_official/pretrained_models'
        SAM.SAM2_WEIGHT=str(weights/'sam2/sam2.1_hiera_large.pt')
        SAM.BIREFNET_WEIGHT=str(weights/'BiRefNet-general-epoch_244.pth')
        parser=SAM.SAM2Seg()
    for scene in scenes:
        rec=observations(scene)[0]
        if mode=='released-input':
            parsed=parser(img_path=rec['path'],bbox=None)
            m=(parsed.masks*255).astype(np.uint8)
        else:
            m=np.asarray(Image.open(rec['mask']).convert('L'))
        rgb,alpha,_=crop(rec['path'],m,None,0,1.,896,5/3,[1.,1.],1024,14,True)
        save(mode,'lhm',scene,0,rec,rgb[0],alpha[0].numpy())

def lhmpp(scenes,mode):
    import cv2
    upstream=WORK/'references/LHM-plusplus'
    scope=dict(cv2=cv2, np=np, torch=torch, bisect=bisect)
    for path,names in [
        ('core/structures/bbox.py',{'Bbox'}),
        ('core/datasets/data_utils.py',{'src_center_crop_according_to_mask','PadRatio','PadRatioWithScale'}),
        ('scripts/inference/dynamic/video_benchmark_infer_helpers.py',{'_pad_rgb_hwc_u8_to_aspect_standard'})
    ]:
        source=upstream/path
        selected=[n for n in ast.parse(source.read_text()).body if getattr(n,'name',None) in names]
        assert len(selected)==len(names)
        exec(compile(ast.Module(body=selected,type_ignores=[]),str(source),'exec'),scope)
    src_center_crop_according_to_mask=scope['src_center_crop_according_to_mask']
    PadRatioWithScale=scope['PadRatioWithScale']
    _pad_rgb_hwc_u8_to_aspect_standard=scope['_pad_rgb_hwc_u8_to_aspect_standard']
    for scene in scenes:
        for i,rec in enumerate(observations(scene)):
            rgb=np.asarray(Image.open(rec['path']).convert('RGB'))
            if mode=='pack-input':
                matches=json.loads((OUT/'pack-matches.json').read_text())
                item=matches[scene].get(rec['rel'])
                if item is None:
                    continue
                disk=np.asarray(Image.open(item['crop']).convert('RGB'))
                arr=cv2.resize(_pad_rgb_hwc_u8_to_aspect_standard(disk,5/3),(616,1036),interpolation=cv2.INTER_AREA)
                save(mode,'lhmpp',scene,i,rec,torch.from_numpy(arr).permute(2,0,1)/255.,None)
                continue
            if mode=='released-input':
                m=np.asarray(Image.open(OUT/'rembg'/scene/f'{i}.png').convert('L'))
            else:
                m=np.asarray(Image.open(rec['mask']).convert('L'))
                rgb=np.where(m[:,:,None]>127,rgb,255).astype('uint8')
                m=np.where(m>127,255,0).astype('uint8')
            src,alpha,*_=src_center_crop_according_to_mask(rgb,m/255.,5/3,[1.,1.],None)
            if mode=='released-input':
                pad=PadRatioWithScale(5/3,[840],val=True)
                arr=(pad([src/255.])[0]*255).astype(np.uint8)
                # Piggyback on the same transform to measure the mask. Padding is white.
                alpha=1-pad([np.repeat((1-alpha)[:,:,None],3,axis=2)])[0][:,:,0]
            else:
                padded=_pad_rgb_hwc_u8_to_aspect_standard(src,5/3)
                arr=cv2.resize(padded,(616,1036),interpolation=cv2.INTER_AREA)
                am=np.repeat(((1-alpha)*255).astype('uint8')[:,:,None],3,axis=2)
                alpha=1-cv2.resize(_pad_rgb_hwc_u8_to_aspect_standard(am,5/3),(616,1036),interpolation=cv2.INTER_AREA)[:,:,0]/255.
            save(mode,'lhmpp',scene,i,rec,torch.from_numpy(arr).permute(2,0,1)/255.,alpha)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('method',choices=['lhm','lhmpp'])
    p.add_argument('mode',choices=['released-input','benchmark-input','pack-input'])
    p.add_argument('scenes',nargs='+')
    a=p.parse_args()
    if a.method=='lhm':
        assert a.mode in ('released-input','benchmark-input')
        lhm(a.scenes,a.mode)
    else:lhmpp(a.scenes,a.mode)
