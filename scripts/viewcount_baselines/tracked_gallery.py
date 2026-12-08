"""Display the same novel pose from each scene, across both crops and view counts."""
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from tracked_report import ROOT, OUT, SCENES

W,H=164,198
grid=Image.new('RGB',(135+6*W,50+6*H),'white')
ink=ImageDraw.Draw(grid)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
for i,title in enumerate(['Ground truth','LHM / 1','Square / 2','Square / 4','Portrait / 2','Portrait / 4']):
    ink.text((140+i*W,15),title,font=font,fill='black')
for j,scene in enumerate(SCENES):
    key='neu/'+scene
    obs=json.loads((ROOT/'prep'/key/'manifest.json').read_text())['observations']
    idx=int(np.round(np.linspace(6,len(obs)-1,6))[2])
    row=obs[idx]
    mask=Image.open(row['mask']).convert('L')
    left,top,right,bottom=mask.getbbox()
    box=(max(0,left-16),max(0,top-15),min(mask.width,right+16),min(mask.height,bottom+15))
    y=50+H*j
    ink.text((5,y+65),scene+'\n'+row['rel'].split('/')[-1],font=font,fill='black')
    gt=Image.composite(Image.open(row['path']).convert('RGB'),Image.new('RGB',mask.size,'white'),mask)
    froms=[('matched','lhm',1),('matched','lhmpp',2),('matched','lhmpp',4),
           ('portrait-white','lhmpp',2),('portrait-white','lhmpp',4)]
    tiles=[gt]+[Image.open(OUT/c/m/key/f'n{n}'/f'view{idx:03d}.png') for c,m,n in froms]
    for i,im in enumerate(tiles):
        out=ImageOps.contain(im.convert('RGB').crop(box),(W-4,H-8))
        grid.paste(out,(135+i*W+(W-out.width)//2,y+(H-out.height)//2))
grid.save(OUT/'tracked-neuman-gallery.jpg',quality=94)
