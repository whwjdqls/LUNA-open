"""Compare each tracker setting and reference crop on the same photographs."""
import json
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont
from tracked_report import ROOT,SCENES

width,height=168,208
out=Image.new('RGB',(123+6*width,60+6*height),'white')
pen=ImageDraw.Draw(out)
ft=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
for k,t in enumerate(['Real target','AMP / square\n2 views','FP32 / square\n2 views','FP32 / square\n4 views','FP32 / portrait\n2 views','FP32 / portrait\n4 views']):
    pen.text((125+k*width,9),t,font=ft,fill='black')
for row,scene in enumerate(SCENES):
    obs=json.loads((ROOT/'prep/neu'/scene/'manifest.json').read_text())['observations']
    idx=int(np.round(np.linspace(6,len(obs)-1,6))[2])
    rec=obs[idx];mask=Image.open(rec['mask']).convert('L')
    ims=[Image.composite(Image.open(rec['path']).convert('RGB'),Image.new('RGB',mask.size,'white'),mask)]
    for run,crop,n in [('lhm_track','matched',2),('lhm_track_fp32','matched',2),('lhm_track_fp32','matched',4),
                       ('lhm_track_fp32','portrait-white',2),('lhm_track_fp32','portrait-white',4)]:
        ims.append(Image.open(ROOT/run/crop/'lhmpp/neu'/scene/f'n{n}'/f'view{idx:03}.png'))
    left,top,right,bottom=mask.getbbox()
    box=(max(0,left-28),max(0,top-18),min(mask.width,right+28),min(mask.height,bottom+18))
    y=60+height*row
    pen.text((4,y+60),scene+'\n'+rec['rel'].split('/')[-1],font=ft,fill='black')
    for i,im in enumerate(ims):
        tile=ImageOps.contain(im.convert('RGB').crop(box),(width-6,height-8))
        out.paste(tile,(123+i*width+(width-tile.width)//2,y+(height-tile.height)//2))
out.save(ROOT/'lhm_track_fp32/tracker-precision-comparison.jpg',quality=95)
