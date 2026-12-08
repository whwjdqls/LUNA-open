"""Reduce paired camera-level scores while retaining the complete original measurements."""
import json, zipfile
from pathlib import Path
import pandas as pd
import numpy as np
from compare_inputs import ROOT,OUT
CODE=Path(__file__).parent
MET=['psnr','ssim','lpips','iou']
def collect():
    base=pd.read_csv(ROOT/'per_view.csv')
    assert len(base)==4347
    matched=[];portraits=[];scenes=[]
    for (capture,model,n),g in base.groupby(['capture','model','photos'],sort=False):
        neu=capture.startswith('neu/')
        def native(folder):
            tab=pd.read_csv(folder/'metrics.csv')
            assert tab['index'].tolist()==g['index'].tolist() and tab['rel'].tolist()==g['image'].tolist()
            return tab[MET].to_numpy()
        h=g.copy()
        if model=='ARG-Avatar':
            if not neu:
                arg=json.loads((OUT/'arg/results'/capture/f'n{n:02d}.json').read_text())['rows']
                for row,filename in zip(arg,g.image,strict=True):
                    assert filename==f"pose-{row['frame']}/images/camera-{row['camera']:03d}.png"
                h[MET]=pd.DataFrame(arg)[MET].to_numpy()
        else:
            m={'LHM':'lhm','LHM++':'lhmpp'}[model]
            h[MET]=native(OUT/m/capture/f'n{n}')
            if neu:
                normal=g.copy()
                normal[MET]=native(ROOT/'portrait_white'/m/capture/f'n{n}')
                portraits.append(normal)
                raw=g.copy();raw[MET]=native(ROOT/'square_scene_white'/m/capture/f'n{n}');scenes.append(raw)
        matched.append(h)
    measures=pd.concat(matched);portraits=pd.concat(portraits);scenes=pd.concat(scenes)
    assert len(measures)==4347 and len(portraits)==len(scenes)==2574
    for t in (measures,portraits,scenes):assert np.isfinite(t[MET].to_numpy()).all()
    pub=OUT/'publication'
    measures.to_csv(pub/'matched-per-view.csv',index=False)
    portraits.to_csv(pub/'portrait-white-controls.csv',index=False)
    scenes.to_csv(pub/'square-scene-white-controls.csv',index=False)
    rows=[]
    for name,t in [('matched square, corrected background',measures),('original inputs and background',base),('portrait, corrected background',portraits),('square with scene, corrected background',scenes)]:
        t=t[t.dataset=='NeuMan']
        for split,subset in [('393 common targets',t[t.common_cross]),('released cross set',t[~t.input])]:
            for (model,n),a in subset.groupby(['model','photos']):
                assert len(a)==(393 if split=='393 common targets' else 429-6*n)
                rows.append(dict(input_condition=name,split=split,model=model,photos=n,targets=len(a),**a[MET].mean().to_dict()))
    pd.DataFrame(rows).to_csv(pub/'neuman-framing-scores.csv',index=False)
    means=(measures[measures.dataset!='NeuMan'].groupby(['dataset','capture','model','photos'])[MET].mean()
        .groupby(['dataset','model','photos']).mean())
    means.to_csv(pub/'matched-dataset-scores.csv')
    with zipfile.ZipFile(pub/'framing-measurements.zip','w',zipfile.ZIP_DEFLATED) as z:
        for n in ('matched-per-view.csv','portrait-white-controls.csv','square-scene-white-controls.csv','neuman-framing-scores.csv','matched-dataset-scores.csv','body-framing.csv','reference-affines.json'):
            z.write(pub/n,n)
        for p in sorted(CODE.glob('*.py')):z.write(p,'code/'+p.name)
        z.write(CODE/'REPRODUCE.md','code/REPRODUCE.md')
    print('Verified',len(measures),'matched observations and',len(portraits)+len(scenes),'control observations.',flush=True)
if __name__=='__main__':collect()
