"""Paired NeuMan crop scores and the corresponding source and target images."""
import csv
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from tracked_report import ROOT, SCENES, METRICS

TRACK = ROOT / 'lhm_track_fp32'
OUT = TRACK / 'source_crop_study'
MODES = ('matched', 'portrait-white', 'benchmark-input', 'released-input', 'pack-input')
def folder(mode, method, scene, n):
    return (TRACK if mode in MODES[:2] else OUT) / mode / method / 'neu' / scene / f'n{n}'

def write_csv(name, rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def metrics():
    totals=[];frames=[];paired=[];pack=json.loads((OUT/'pack-matches.json').read_text())
    for model in ['lhm','lhmpp']:
        for mode in MODES:
            if mode=='pack-input' and model=='lhm':continue
            counts=([1,2,4] if mode=='portrait-white' else [1,2,3,4,6]) if model=='lhmpp' else [1]
            for n in counts:
                subsets={'released':[], 'common':[]}
                for scene in SCENES:
                    obs=json.loads((ROOT/'prep/neu'/scene/'manifest.json').read_text())['observations']
                    if mode=='pack-input' and not all(r['rel'] in pack[scene] for r in obs[:n]):continue
                    def read(m):
                        with (folder(m,model,scene,n)/'metrics.csv').open() as f:return list(csv.DictReader(f))
                    rows=read(mode);square=read('matched')
                    assert len(rows)==len(square)==len(obs)
                    for i,(r,control,rec) in enumerate(zip(rows,square,obs)):
                        assert r['rel']==control['rel']==rec['rel'] and int(r['index'])==int(control['index'])==i
                        assert (r['input']=='True')==(control['input']=='True')==(i<n)
                        frames.append(dict(model=model,mode=mode,views=n,scene=scene,**r))
                    for name,k in [('released',n),('common',6)]:
                        vals=np.array([[float(r[m]) for m in METRICS] for r in rows[k:]])
                        ctrl=np.array([[float(r[m]) for m in METRICS] for r in square[k:]])
                        assert np.isfinite(vals).all()
                        delta=(vals-ctrl).mean(axis=0)
                        paired.append(dict(model=model,mode=mode,views=n,scene=scene,split=name,frames=len(vals),
                                     **dict(zip(METRICS,vals.mean(0))),**dict(zip(('delta_'+m for m in METRICS),delta))))
                        subsets[name].append((vals,ctrl))
                for name,pairs in subsets.items():
                    if not pairs:continue
                    val=np.concatenate([v for v,c in pairs]);ctrl=np.concatenate([c for v,c in pairs])
                    if len(pairs)==6:assert len(val)==(393 if name=='common' else 429-6*n)
                    totals.append(dict(model=model,mode=mode,views=n,split=name,scenes=len(pairs),frames=len(val),
                        **dict(zip(METRICS,val.mean(0))),**dict(zip(('delta_'+m for m in METRICS),(val-ctrl).mean(0)))))
    write_csv('scores.csv',totals);write_csv('by-scene.csv',paired);write_csv('by-frame.csv',frames)

def gallery(is_source):
    names=(['Original photo','Shared square','LHM\nparser + crop','LHM++\nraw-frame demo','LHM++\nmask + crop','LHM++\npublished crop'] if is_source else
           ['Real target','LHM\nsquare','LHM\nparser + crop','LHM++\nsquare','LHM++\nraw-frame demo','LHM++\nmask + crop','LHM++\npublished crop'])
    cw,ch=198,220
    im=Image.new('RGB',(112+cw*len(names),57+len(SCENES)*ch),(240,243,245))
    pen=ImageDraw.Draw(im)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    for j,label in enumerate(names):pen.multiline_text((116+j*cw,8),label,fill='black',font=font,spacing=2)
    for i,scene in enumerate(SCENES):
        rows=json.loads((ROOT/'prep/neu'/scene/'manifest.json').read_text())['observations']
        k=0 if is_source else int(np.round(np.linspace(6,len(rows)-1,6))[2])
        rec=rows[k]
        if is_source:
            files=[Path(rec['path']),ROOT/'matched_foreground/prep/neu'/scene/'body0.png']
            files.extend(OUT/'inputs'/mode/method/scene/'0.png' for mode,method in
                        [('released-input','lhm'),('released-input','lhmpp'),('benchmark-input','lhmpp'),('pack-input','lhmpp')])
        else:
            files=[folder('matched','lhm',scene,1)/f'gt{k:03d}.png']
            files.extend(folder(mode,method,scene,1)/f'view{k:03d}.png' for mode,method in
                         [('matched','lhm'),('released-input','lhm'),('matched','lhmpp'),('released-input','lhmpp'),('benchmark-input','lhmpp'),('pack-input','lhmpp')])
        y=57+i*ch
        pen.multiline_text((5,y+82),scene+'\n'+Path(rec['rel']).stem,fill='black',font=font)
        for j,path in enumerate(files):
            if not path.exists():
                assert j==len(files)-1 and rec['rel'] in [r['rel'] for r in rows]
                pen.text((122+j*cw,y+95),'Unavailable',font=font,fill='black');continue
            with Image.open(path) as source:tile=source.convert('RGB')
            if not is_source:
                m=Image.open(rec['mask']).convert('L').resize(tile.size)
                l,t,r,b=m.getbbox();tile=tile.crop((max(0,l-24),max(0,t-18),min(tile.width,r+24),min(tile.height,b+18)))
            # Gray cell surrounds the actual input canvas, including its native white padding.
            tile=ImageOps.contain(tile,(cw-9,ch-8))
            im.paste(tile,(112+j*cw+(cw-tile.width)//2,y+(ch-tile.height)//2))
    im.save(OUT/('source-crops.jpg' if is_source else 'held-out-renders.jpg'),quality=94)
def main():
    metrics();gallery(True);gallery(False)
    with zipfile.ZipFile(OUT/'paired-crop-results.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in ['scores.csv','by-scene.csv','by-frame.csv','pack-matches.json','pack-pixel-audit.json','source-crops.jpg','held-out-renders.jpg']:
            z.write(OUT/f,f)
        for f in (OUT/'inputs').rglob('*.json'):z.write(f,f.relative_to(OUT))
if __name__=='__main__':main()
