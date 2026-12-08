"""Measure human extent in the actual ARG and LHM reference tensors."""
import json, sys, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from foreground import ROOT, MATCHED, white_foreground
from prepare import V, UP, SAM3DImageDataset, as_image
from references import load_preprocessor

def box(mask):
    ys, xs = np.where(mask > 0.5)
    return [int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)]

def occupancy(mask):
    h, w = mask.shape
    x0, y0, x1, y1 = b = box(mask)
    return dict(canvas=[w,h], box=b, width=(x1-x0)/w, height=(y1-y0)/h,
                area=float((mask>.5).mean()), bbox_area=(x1-x0)*(y1-y0)/(w*h))

def make(key, pre):
    neu=key.startswith('neu/')
    base=UP/'data/AnimatableHuman/Rendering/NeuMan' if neu else V/'inputs'/key
    ds=SAM3DImageDataset(str(base),'val_hierarchy.json' if neu else 'hierarchy.json',
        num_input_views=6,num_sup_views=0,hr_image_size=(1024,1024),
        image_list=str(UP/'expr/val_lists/Neuman_val_list.yaml' if neu else base/'views.json'),use_sam3db_cache=neu)
    prep=ROOT/'prep'/key
    out=MATCHED/'prep'/key;out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,rec in enumerate(json.loads((prep/'manifest.json').read_text())['observations'][:6]):
        v=ds._process_view(*ds._resolve_path_list_view(rec['rel']))
        assert Path(v['image_paths']).resolve()==Path(rec['path']).resolve()
        hi=v['hr_images']; lo=v['images']; m=v['masks'][:1]
        assert np.array_equal(np.array(as_image(hi)),np.array(Image.open(prep/f'ref{i}.png')))
        batch=white_foreground(dict(images=lo[None,None],hr_images=hi[None,None],masks=m[None,None]))
        rgb=batch['hr_images'][0,0].contiguous(); temp=out/f'body{i}.tmp'
        torch.save(rgb,temp);temp.replace(out/f'body{i}.pt')
        as_image(rgb).save(out/f'body{i}.png')
        a=F.interpolate(m[None],size=hi.shape[-2:],mode='bilinear',align_corners=False)[0,0].numpy()
        raw=np.array(Image.open(rec['mask']).convert('L'))
        portrait, mask,_=pre(rec['path'],mask=raw,intr=None,pad_ratio=0,bg_color=1.,max_tgt_size=896,aspect_standard=5/3,enlarge_ratio=[1.,1.],render_tgt_size=1024,multiply=14,need_mask=True)
        assert np.array_equal(np.array(as_image(portrait[0])),np.array(Image.open(prep/f'lhm{i}.png')))
        pp=Image.open(prep/f'lhmpp{i}.png')
        assert np.array_equal(np.asarray(as_image(portrait[0]).resize(pp.size,Image.Resampling.LANCZOS)),np.asarray(pp))
        a2=mask[0,0].numpy()
        data=dict(index=i,image=rec['rel'],raw_box=box(raw/255),raw_size=rec['size'],
              arg_loader_box=torch.as_tensor(v['crop_bboxes']).flatten().tolist(),
              arg_affine=torch.as_tensor(v['affine_trans']).tolist(),
              arg=occupancy(a),lhm=occupancy(a2),lhmpp=occupancy(np.array(Image.fromarray(a2).resize(pp.size,Image.Resampling.LANCZOS))),
              arg_low=list(lo.shape[-2:]),matched_hash=hashlib.sha256(rgb.numpy().tobytes()).hexdigest())
        rows.append(data)
    p=out/'audit.tmp';p.write_text(json.dumps(rows));p.replace(out/'audit.json')
    print('Checked',key,flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    pre=load_preprocessor()
    for key in sys.argv[1:]:make(key,pre)
