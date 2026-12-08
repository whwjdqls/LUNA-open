"""Derive input-only mattes where the official DNA A-pose release has RGB only."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torchvision import transforms
from transformers import AutoModelForImageSegmentation
from PIL import Image
from captures import Capture
root=Path(sys.argv[1])
assets=Path('/vast/projects/lingjie6/impossible/jungbinc/assets/birefnet-hr-matting')
model,info=AutoModelForImageSegmentation.from_pretrained(str(assets),local_files_only=True,trust_remote_code=True,
                torch_dtype=torch.float16,output_loading_info=True)
assert not info['missing_keys'] and not info['mismatched_keys']
model.eval().cuda().requires_grad_(False)
transform=transforms.Compose([transforms.Resize((2048,2048)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
with torch.inference_mode():
    for case in json.loads((root/'sampling_manifest.json').read_text())['outfits']:
        f=case['F']
        if not f:continue
        dest=root/case['dataset']/case['id']/'inputs';dest.mkdir(parents=True,exist_ok=True)
        with Capture(f['source'],cache_rectification=True) as cap:
            for c in f['cameras']:
                path=dest/f'apose-mask-{c}.png'
                if path.exists():continue
                rgb,mask,_,_=cap.pixels(f['time'],c)
                if mask is None:
                    out=model(transform(Image.fromarray(rgb))[None].cuda().half())[-1]
                    alpha=torch.nn.functional.interpolate(out.float().sigmoid(),size=rgb.shape[:2],mode='bilinear',align_corners=False)[0,0]
                    assert torch.isfinite(alpha).all() and .001 < (alpha>.5).float().mean() < .8
                    mask=alpha.mul(255).round().byte().cpu().numpy()
                Image.fromarray(mask).save(path)
                print(case['id'],c,float(np.mean(mask>127)),flush=True)
