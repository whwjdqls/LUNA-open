"""Produce comparable input, output, optimization and native-chart panels."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont
import torch
from matplotlib import colormaps
from distinct import ensure_distinct

FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def font(s):return ImageFont.truetype(FONT,s)
INK='#192d40';MUTED='#465b70'
NAMES=['Face','Body','R hand','L hand','R leg','L leg','R arm','L arm','R foot upper','L foot upper','R foot lower','L foot lower']
def label(im,xy,s,size=16):ImageDraw.Draw(im).text(xy,str(s),fill=INK,font=font(size))
def tile(canvas,im,x,y,w,h):
    im=ImageOps.contain(im,(w-4,h-4),Image.Resampling.LANCZOS)
    canvas.paste(im,(x+(w-im.width)//2,y+(h-im.height)//2))
def img(path):
    with Image.open(path) as im:return im.convert('RGB')
def cropbox(im):
    a=np.asarray(im);ys,xs=np.where(a.min(-1)<226)
    if len(xs)<30:return (0,0,im.width,im.height)
    m=max(5,int((ys.max()-ys.min())*.07))
    return max(0,xs.min()-m),max(0,ys.min()-m),min(im.width,xs.max()+m+1),min(im.height,ys.max()+m+1)
def heading(w,h,title,caption):
    im=Image.new('RGB',(w,h),'white');label(im,(12,6),title,24);label(im,(12,39),caption,15)
    return im
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def generate(root,c):
    ensure_distinct(c)
    p=root/c['dataset']/c['id'];d=p/'comparisons'
    assert (p/'post.done.json').is_file()
    subject=c['dataset']+'  /  '+c['id']
    selection=json.loads((p/'selection.json').read_text());aliases=selection['aliases']
    def resolve(n):
        while n in aliases:n=aliases[n]
        return n
    stdrows=[('S'+str(k),c['singles'][str(t)]) for k,t in enumerate(c['candidate'])]
    mixedrows=[(n,c['C'][n]) for n in sorted(c['C'])]
    if c['F']:stdrows.append(('F',[('F',cam) for cam in c['F']['cameras']]))
    def inputs(rows,name,title):
        tw,th=145,150
        sheet=heading(65+6*tw,70+th*len(rows),subject+'  |  '+title,'Each cell shows its original camera frame. Labels give timestamp / physical camera.')
        for i,(n,obs) in enumerate(rows):
            y=68+th*i;label(sheet,(7,y+47),n,16)
            for j,(t,cam) in enumerate(obs):
                x=65+j*tw;tile(sheet,img(p/'inputs'/f'{t}-{cam}.jpg'),x,y,tw,th-21)
                label(sheet,(x+8,y+th-23),f'{t} / {cam}',13)
        sheet.save(d/name,quality=88,optimize=True)
    inputs(stdrows,'inputs.jpg','Ten six-view reconstructions'+(' and matching A-pose' if c['F'] else ''))
    inputs(mixedrows,'mixed-inputs.jpg','Six-image subsets for C0–C3')
    methods=['A','B','C0','C1','C2','C3','D','E','F','GT']
    def board(ms,rows,name,title,caption):
        tw,th=156,184;sheet=heading(115+tw*len(ms),98+th*len(rows),subject+'  |  '+title,caption)
        for j,n in enumerate(ms):label(sheet,(115+tw*j+tw//2-15,69),n,18)
        for i,(can,key) in enumerate(rows):
            y=98+i*th;label(sheet,(6,y+55),('Canonical' if can else 'Motion'),14);label(sheet,(6,y+78),key,16)
            def path(n):
                if can:
                    return p/'canonical_renders'/('E1000' if n=='E' else n)/(key+'.jpg')
                return p/'novel_pose_renders'/resolve(n)/(str(key)+'.jpg')
            ref=img(path(ms[0] if can else 'GT'));box=cropbox(ref)
            for j,n in enumerate(ms):
                if (n=='F' and not c['F']) or (can and n=='GT'):continue
                tile(sheet,img(path(n)).crop(box),115+tw*j,y,tw,th)
        sheet.save(d/name,quality=92,optimize=True)
    poses=[(False,t) for t in c['test']]
    board(methods,[(True,s) for s in ('front','back','left','right')]+poses,'methods.jpg','Canonical and held-out comparisons',f"Same camera {c['evaluation_cameras'][0]} for all motion rows. All methods share the crop. Canonical GT is unavailable.")
    board(['E0','E100','E300','E1000','GT'],poses,'optimization.jpg','Latent optimization',f"Initialization {selection['E_init']}. Each column uses the same five held-out motion frames and camera {c['evaluation_cameras'][0]}.")
    layout=load(p/'layout.pt');ranges=load(root/'latent_statistics/plot_ranges.pt')
    variance=load(p/'token_maps.pt')['variance'].numpy();vmax=ranges['variance_max'];pcs=load(p/'method_pca.pt')
    bounds=ranges['colors'].numpy();cmap=colormaps['inferno']
    def chart(colors,w=672,h=440):
        canvas=Image.new('RGB',(w,h),'white');start=0
        cellw=w//4;cellh=h//3
        for j,o in enumerate(layout):
            hh,ww=o['height'],o['width'];inds=o['indices'].numpy();count=len(inds)
            mat=np.full((hh*ww,3),[229,234,237],np.uint8);mat[inds]=colors[start:start+count];start+=count
            im=Image.fromarray(mat.reshape(hh,ww,3))
            size=min((cellw-10)/ww,(cellh-24)/hh);im=im.resize((max(1,round(ww*size)),max(1,round(hh*size))),Image.Resampling.NEAREST)
            x=j%4*cellw;y=j//4*cellh
            canvas.paste(im,(x+(cellw-im.width)//2,y+22+(cellh-22-im.height)//2));label(canvas,(x+4,y+2),NAMES[o['id']],max(10,min(16,w//39)))
        assert start==len(colors)
        return canvas
    cols=(cmap(np.clip(variance/vmax,0,1))[:,:3]*255).astype(np.uint8)
    panel=heading(820,637,subject+'  |  Across-timestamp token variance','Ten reconstructions. Units are channel-standardized variance, averaged over the 1,024 channels.')
    panel.paste(chart(cols,816,499),(2,75));bar=(cmap(np.linspace(0,1,620))[:,:3]*255).astype(np.uint8)
    panel.paste(Image.fromarray(np.repeat(bar[None],15,axis=0)),(96,584));label(panel,(96,602),'0',14);label(panel,(637,602),f'{vmax:.3f} and up',13)
    panel.save(d/'variance.png')
    chartrows=[];start=0
    for o in layout:
        n=len(o['indices']);v=variance[start:start+n];start+=n
        chartrows.append(dict(dataset=c['dataset'],outfit=c['id'],chart=NAMES[o['id']],valid_tokens=n,mean_variance=float(v.mean()),p90_variance=float(np.quantile(v,.9))))
    with (p/'chart_variance.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(chartrows[0]));w.writeheader();w.writerows(chartrows)
    panel=heading(1365,1010,subject+'  |  Canonical latent PCA','One common basis and 1st–99th percentile color limits for every outfit and method. Gray marks invalid patch locations.')
    for j,(n,v) in enumerate(pcs.items()):
        x=(j%3)*455;y=64+(j//3)*312;label(panel,(x+5,y),n,22)
        rgb=(np.clip((v.numpy()-bounds[0])/(bounds[1]-bounds[0]),0,1)*255).astype(np.uint8)
        panel.paste(chart(rgb,452,277),(x,y+28))
    panel.save(d/'latent-maps.jpg',quality=93,optimize=True)
if __name__=='__main__':
    import time
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('indices',type=int,nargs='*');args=ap.parse_args()
    cases=json.loads((args.root/'sampling_manifest.json').read_text())['outfits']
    for i in (args.indices or range(len(cases))):
        c=cases[i];p=args.root/c['dataset']/c['id']
        while not ((p/'distinct.done.json').is_file() or ((p/'post.done.json').is_file() and not ensure_distinct(json.loads(json.dumps(c))))):time.sleep(4)
        generate(args.root,c);print('Figures complete',c['id'],flush=True)
