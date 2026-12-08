"""Compare tracked mesh contours to the captured foreground before avatar rendering."""
import json
import cv2
import numpy as np
import smplx
import torch
from PIL import Image,ImageDraw,ImageFont,ImageOps
from tracked_records import records_for
from tracked_report import ROOT,SCENES

torch.set_num_threads(2)
body=smplx.create('/vast/projects/lingjie6/impossible/jungbinc/assets/lhm_prior_official/pretrained_models/human_model_files',
                  model_type='smplx',flat_hand_mean=True,use_pca=False).eval()
faces=body.faces
W,H=198,215
canvas=Image.new('RGB',(155+W*3,H*len(SCENES)+84),'white')
draw=ImageDraw.Draw(canvas)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
draw.text((8,5),'Captured foreground outline in cyan. Projected SMPL-X mesh outline in orange.',fill='black',font=font)
for j,s in enumerate(['Captured image','Tracker FP16','Tracker FP32']):
    draw.text((155+W*j,48),s,fill='black',font=font)
for i,sc in enumerate(SCENES):
    key='neu/'+sc
    obs=json.loads((ROOT/'prep'/key/'manifest.json').read_text())['observations']
    idx=int(np.round(np.linspace(6,len(obs)-1,6))[2]);r=obs[idx]
    rgb=np.asarray(Image.open(r['path']).convert('RGB')).copy()
    mask=(np.asarray(Image.open(r['mask']).convert('L'))>127).astype('uint8')
    boundary=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    tiles=[rgb];extent=mask.copy()
    for run in ('lhm_track','lhm_track_fp32'):
        rec=records_for(ROOT,key,obs,run=run)[idx]
        args={k:torch.as_tensor(v,dtype=torch.float32).reshape(1,-1) for k,v in rec['body'].items()}
        with torch.no_grad():verts=body(**args).vertices[0].numpy()
        v=verts@np.array(rec['K']).T
        xy=np.rint(v[:,:2]/v[:,2:]).astype('int32')
        pred=np.zeros_like(mask)
        for tri in xy[faces]:cv2.fillConvexPoly(pred,tri,1)
        contour=cv2.findContours(pred,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        im=rgb.copy()
        cv2.drawContours(im,boundary,-1,(0,235,255),3)
        cv2.drawContours(im,contour,-1,(255,123,0),3)
        tiles.append(im)
        extent|=pred
    y,x=np.where(extent)
    box=(max(0,x.min()-8),max(0,y.min()-8),min(mask.shape[1],x.max()+9),min(mask.shape[0],y.max()+9))
    ypos=84+i*H
    draw.text((5,ypos+64),sc+'\n'+r['rel'].split('/')[-1],fill='black',font=font)
    for j,im in enumerate(tiles):
        crop=ImageOps.contain(Image.fromarray(im).crop(box),(W-4,H-6))
        canvas.paste(crop,(155+j*W+(W-crop.width)//2,ypos+(H-crop.height)//2))
canvas.save(ROOT/'lhm_track_fp32/mesh-comparison.jpg',quality=95)
