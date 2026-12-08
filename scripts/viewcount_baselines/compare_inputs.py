"""Export per-reference measurements and show the exact foreground crop in image space."""
import csv, json, os, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps

ROOT=Path('/ceph/projects/lingjie6/impossible/jungbinc/experiments/arg-lhm-viewcount-20261207')
OUT=ROOT/'matched_foreground'
DATASETS={'dress':'4D-DRESS','dna':'DNA-Rendering','mvh':'MVHumanNet++','neu':'NeuMan'}
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def font(size):return ImageFont.truetype(FONT,size)
def draw_image(canvas,xy,src,box,height,width):
    im=Image.open(src).convert('RGB')
    scale=min((width-4)/im.width,(height-4)/im.height)
    new=(max(1,round(im.width*scale)),max(1,round(im.height*scale)))
    im=im.resize(new,Image.Resampling.LANCZOS)
    draw=ImageDraw.Draw(im)
    pts=[round(v*scale) for v in box]
    draw.rectangle(pts,outline=(228,105,13),width=2)
    px=xy[0]+(width-im.width)//2;py=xy[1]+(height-im.height)//2
    canvas.paste(im,(px,py));ImageDraw.Draw(canvas).rectangle([px,py,px+im.width-1,py+im.height-1],outline='#8795a2')
def export():
    pub=OUT/'publication'
    records=[];examples={};geometry=[]
    for f in sorted((OUT/'prep').rglob('audit.json')):
        key=f.parent.relative_to(OUT/'prep');ds=key.parts[0]
        obs=json.loads((ROOT/'prep'/key/'manifest.json').read_text())['observations']; rows=json.loads(f.read_text())
        assert len(rows)==6
        examples.setdefault(ds,(key,obs[0],rows[0]))
        for a in rows:
            assert np.allclose(a['arg_loader_box'],a['raw_box'])
            geometry.append(dict(capture=str(key),**a))
            for method in ('arg','lhm','lhmpp'):
                t=a[method]
                records.append(dict(dataset=DATASETS[ds],capture=str(key),image=a['image'],method=method,index=a['index'],source_size=a['raw_size'],source_person_box_xyxy=a['raw_box'],canvas=t['canvas'],body_box_xyxy=t['box'],body_height_fraction=t['height'],body_width_fraction=t['width'],foreground_fraction=t['area'],body_box_area_fraction=t['bbox_area']))
    assert len(records)==270
    with (pub/'body-framing.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0]));wr.writeheader();wr.writerows(records)
    (pub/'reference-affines.json').write_text(json.dumps(geometry))
    w,h=258,216; canvas=Image.new('RGB',(170+5*w,99+4*h),'#ffffff');draw=ImageDraw.Draw(canvas)
    draw.text((13,8),'How the same reference photograph reaches each avatar model',font=font(25),fill='#152b40')
    draw.text((13,44),'Orange rectangle: person bounds in that image. Border: canvas extent. The last column is the body input for every model in the corrected control.',font=font(15),fill='#34485b')
    for j,s in enumerate(['Source photograph','ARG, previous','LHM, previous','LHM++, previous','Matched foreground']):
        draw.text((173+j*w,77),s,font=font(16),fill='#193046')
    for i,ds in enumerate(('dress','dna','mvh','neu')):
        k,rec,a=examples[ds]; y=101+i*h;p=ROOT/'prep'/k;q=OUT/'prep'/k
        draw.text((10,y+56),DATASETS[ds],font=font(18),fill='#182f40')
        draw.text((10,y+85),k.name,font=font(14),fill='#374a5a')
        choices=[(rec['path'],a['raw_box']),(q/'body0.png' if ds=='neu' else p/'ref0.png',a['arg']['box']),(p/'lhm0.png',a['lhm']['box']),(p/'lhmpp0.png',a['lhmpp']['box']),(q/'body0.png',a['arg']['box'])]
        for j,(im,box) in enumerate(choices):draw_image(canvas,(170+j*w,y),im,box,h-7,w)
    canvas.save(pub/'foreground-framing.jpg',quality=95)
if __name__=='__main__':export()
