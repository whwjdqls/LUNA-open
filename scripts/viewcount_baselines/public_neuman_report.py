"""Validate published fit alignment, pair identical target photographs and report per-frame metrics."""
import csv,hashlib,io,json,sys,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw,ImageFont,ImageOps
from concurrent.futures import ThreadPoolExecutor
from public_neuman import records_for
from foreground_paths import input_paths
ROOT=Path('/ceph/projects/lingjie6/impossible/jungbinc/experiments/arg-lhm-viewcount-20261207')
OUT=ROOT/'public_smplx'
SCENES=('bike','citron','jogging','lab','parkinglot','seattle')
MET=['psnr','ssim','lpips','iou']
def audit(scene):
    obs=json.loads((ROOT/'prep/neu'/scene/'manifest.json').read_text())['observations']
    track=records_for(ROOT,'neu/'+scene,obs,'colmap')
    rows=[]
    with zipfile.ZipFile(OUT/'source'/(scene+'.zip')) as z:
        for a,b in zip(obs,track,strict=True):
            stem=Path(a['rel']).stem
            mesh=z.read('smplx_optimized/meshes/'+stem+'_smplx.ply')
            head,body=mesh.split(b'end_header\n',1);sz=int(head.split(b'element vertex ')[1].splitlines()[0])
            if b'format ascii' in head:
                v=np.loadtxt(io.BytesIO(body),max_rows=sz,usecols=(0,1,2))
            else:
                import trimesh
                v=np.asarray(trimesh.load(io.BytesIO(mesh),file_type='ply',process=False).vertices)
                assert len(v)==sz
            assert (v[:,2]>0).all()
            m=np.asarray(Image.open(a['mask']).convert('L'))>127;y,x=np.where(m)
            lo=np.array([x.min(),y.min()]);hi=np.array([x.max()+1,y.max()+1])
            row=dict(scene=scene,image=a['rel'])
            for k,rec in [('benchmark',a),('colmap',b)]:
                q=v@np.array(rec['K']).T;px=q[:,:2]/q[:,2:]
                low=px.min(0);high=px.max(0);inter=np.maximum(0,np.minimum(hi,high)-np.maximum(lo,low)).prod()
                row[k+'_box_iou']=inter/((hi-lo).prod()+(high-low).prod()-inter)
            rows.append(row)
    return rows
def summarize():
    tables=[]
    for scene in SCENES:
        for method in ('lhm','lhmpp'):
            for n in (1,3,6):
                ds=[]
                for label,folder in [('MHR transfer',ROOT/'matched_foreground'),('Public, benchmark K',OUT/'benchmark'),('Public, COLMAP K',OUT/'colmap')]:
                    a=pd.read_csv(folder/method/'neu'/scene/f'n{n}'/'metrics.csv')
                    if ds:pd.testing.assert_frame_equal(ds[0][['rel','index','input']],a[['rel','index','input']])
                    ds.append(a);tables.append(a.assign(track=label,scene=scene,model=method,photos=n))
    full=pd.concat(tables);assert np.isfinite(full[MET]).all().all() and len(full)==429*3*2*3
    full.to_csv(OUT/'per-frame.csv',index=False)
    for split in ['common','released']:
        ss=full[full['index']>=6] if split=='common' else full[~full.input]
        g=ss.groupby(['track','model','photos']);assert all(g.size().values==(393 if split=='common' else np.array([429-6*i[2] for i in g.groups])))
        g[MET].mean().to_csv(OUT/(split+'.csv'))
        ss.groupby(['scene','track','model','photos'])[MET].mean().to_csv(OUT/(split+'-per-scene.csv'))
def gallery():
    paths=[('MHR transfer',ROOT/'matched_foreground'),('Public / benchmark K',OUT/'benchmark'),('Public / COLMAP K',OUT/'colmap')]
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    im=Image.new('RGB',(1270,6*200+70),'white');pen=ImageDraw.Draw(im)
    for j,(s,_) in enumerate(paths):
        for k,m in enumerate(['LHM','LHM++']):pen.text((82+(2*j+k)*171,9),m+'\n'+s,font=font,fill='black')
    pen.text((1110,20),'Captured',font=font,fill='black')
    for i,sc in enumerate(SCENES):
        p='neu/'+sc
        a=json.loads((ROOT/'prep'/p/'manifest.json').read_text())['observations']
        j=round(6+(len(a)-1-6)*0.4)
        box=Image.open(a[j]['mask']).convert('L').getbbox()
        box=(max(0,box[0]-12),max(0,box[1]-12),box[2]+12,box[3]+12)
        y=68+i*200
        pen.text((1,y+75),sc+'\n'+Path(a[j]['rel']).stem,font=font,fill='black')
        files=[base/m/p/'n6'/f'view{j:03}.png' for _,base in paths for m in ('lhm','lhmpp')]+[OUT/'benchmark/lhm'/p/'n1'/f'gt{j:03}.png']
        for k,f in enumerate(files):
            tile=ImageOps.contain(Image.open(f).convert('RGB').crop(box),(158,192));im.paste(tile,(83+k*171+(158-tile.width)//2,y))
    im.save(OUT/'six-view-comparison.jpg',quality=94)
if __name__=='__main__':
    if sys.argv[1:] == ['audit']:
        with ThreadPoolExecutor(max_workers=6) as pool: rows=sum(pool.map(audit,SCENES),[])
        assert len(rows)==429
        pd.DataFrame(rows).to_csv(OUT/'mesh-projection-check.csv',index=False)
    else:summarize();gallery()
