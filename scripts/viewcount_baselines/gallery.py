"""Compose synchronized, identically cropped comparison sheets and orbits."""
import json,os,subprocess,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path('/ceph/projects/lingjie6/impossible/jungbinc/experiments/arg-lhm-viewcount-20261207');OLD=Path('/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-view-count-20261202-v1');EXE=next((OLD/'orbit-codec/imageio_ffmpeg/binaries').glob('ffmpeg-linux*'))
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def label(im,x,y,text,size=17):
    ImageDraw.Draw(im).text((x,y),text,font=ImageFont.truetype(FONT,size),fill='#182c40')
def load(path):
    with Image.open(path) as im:return im.convert('RGB')
def tile(canvas,im,x,y,w,h):
    im=ImageOps.contain(im,(w-4,h-4),Image.Resampling.LANCZOS)
    canvas.paste(im,(x+(w-im.width)//2,y+(h-im.height)//2))
def bbox(im):
    mask=np.asarray(im.convert('L'))>127;y,x=np.where(mask)
    assert len(x);m=max(3,int((y.max()-y.min())*.07));return max(0,x.min()-m),max(0,y.min()-m),min(im.width,x.max()+m+1),min(im.height,y.max()+m+1)
def compose(key):
    from foreground_paths import input_paths
    root,p,shared,body_inputs=input_paths(ROOT,key)
    meta=json.loads((p/'manifest.json').read_text());rec=meta['observations'];slug=key.replace('/','-')
    out=root/'gallery'/slug;out.mkdir(parents=True,exist_ok=True);neu=key.startswith('neu/')
    ds={'mvh':'MVHumanNet++','dna':'DNA-Rendering','dress':'4D-DRESS','neu':'NeuMan'}[key.split('/')[0]]
    title=ds+'  /  '+key.rsplit('/',1)[-1];counts=[1,3,6];names=['ARG','LHM','LHM++']
    nativeonly=not (root/'lhm'/key/'n3/done.json').exists()
    sheet=Image.new('RGB',(1158,662),'white');label(sheet,11,6,title+'   |   Reference photos in input order',22)
    label(sheet,11,39,('Identical masked body RGB for all three models. LHM also receives its native head crop.' if shared else 'The 1-, 3- and 6-photo conditions use nested prefixes. LHM also receives its detected head crop.'),15)
    for row,(method,base) in enumerate(body_inputs):
        y=66+row*191;label(sheet,8,y+80,method,17)
        for i,v in enumerate(rec[:6]):
            x=105+i*175;tile(sheet,load(base.parent/f'{base.name}{i}.png'),x,y,173,160)
            lab=Path(v['rel']).stem if neu else v['rel'].split('/')[0]+' '+Path(v['rel']).stem
            label(sheet,x+4,y+164,f'{i+1}  {lab}',12)
    sheet.save(out/'inputs.jpg',quality=93)
    if os.getenv('BENCH_INPUTS_ONLY')=='1':return
    idx=list(np.round(np.linspace(6,len(rec)-1,6)).astype(int)) if neu else list(range(6,12))
    cw=150;ch=174;cols=10;lm=110
    sheet=Image.new('RGB',(lm+cols*cw,96+len(idx)*ch),'white');label(sheet,10,6,title+'   |   Reconstructions in held-out photographs',22)
    sub='LHM at 3 and 6 uses mean query features. Every cell in a row uses the same target and crop.' if not nativeonly else 'All models use their released input interfaces. Every cell in a row uses the same target and crop.'
    label(sheet,10,39,sub,15)
    def kind(m):return {'LHM':'lhm','LHM++':'lhmpp'}[m]
    def outpath(m,n,i):
        if m!='ARG':return root/kind(m)/key/f'n{n}'/f'view{i:03d}.png'
        if not neu:return root/'arg/results'/key/f'n{n:02d}-t{i-6}.png'
        seg=key.split('/')[1];fn=Path(rec[i]['rel']).name
        return root/f'arg/neuman/run{n}/vis/Neuman'/(seg+'_0')/'render'/(seg+'__images__'+fn)
    for j,(m,n) in enumerate([(m,n) for n in counts for m in names]+[('GT',0)]):
        label(sheet,lm+cw*j+8,69,'Captured' if m=='GT' else f'{m} · {n}',16)
        for t,i in enumerate(idx):
            gt=root/'lhm'/key/'n1'/f'gt{i:03d}.png'
            im=load(gt); origmask=Image.open(rec[i]['mask']).convert('L').resize(im.size,Image.Resampling.BILINEAR);box=bbox(origmask)
            if j==0:
                label(sheet,4,112+ch*t,'Frame',13)
                path=Path(rec[i]['rel']);label(sheet,4,135+ch*t,path.stem if neu else path.parts[0].replace('pose-',''),16)
                if not neu:label(sheet,4,160+ch*t,path.stem,12)
            if m!='GT':
                if nativeonly and m=='LHM' and n!=1:continue
                im=load(outpath(m,n,i))
            tile(sheet,im.crop(box),lm+cw*j,96+ch*t,cw,ch)
    sheet.save(out/'posed.jpg',quality=94,optimize=True)
    if neu:return
    for tag in ['canonical','posed']:
        videos=[]
        for m in names:
            for n in counts:
                if nativeonly and m=='LHM' and n!=1:videos.append(None);continue
                v=root/'arg/orbits'/f'{slug}-n{n:02d}-{tag}.mp4' if m=='ARG' else root/kind(m)/key/f'n{n}/{tag}.mp4'
                cmd=[str(EXE),'-v','error','-threads','1','-i',str(v),'-vf','scale=234:234','-threads','1','-f','rawvideo','-pix_fmt','rgb24','-']
                buf=subprocess.run(cmd,check=True,capture_output=True).stdout
                frames=np.frombuffer(buf,np.uint8).reshape(-1,234,234,3);assert len(frames)==48;videos.append(frames)
        frame=Image.new('RGB',(820,790),'white')
        label(frame,9,6,title+'   |   '+('Canonical rest pose' if tag=='canonical' else 'Fixed captured pose')+'   |   Camera orbit',20)
        for j,n in enumerate(counts):label(frame,153+234*j,48,f'{n} reference'+('s' if n>1 else ''),16)
        for i,m in enumerate(names):label(frame,7,166+234*i,m,18)
        for i in range(48):
            for j,frames in enumerate(videos):
                if frames is not None:frame.paste(Image.fromarray(frames[i]),(112+j%3*234,75+j//3*234))
            if i==0:
                proc=subprocess.Popen([str(EXE),'-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','820x790','-r','12','-i','pipe:0','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart','-y',str(out/(tag+'.mp4'))],stdin=subprocess.PIPE)
                frame.save(out/(tag+'-front.jpg'),quality=93)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close();assert proc.wait()==0
if __name__=='__main__':
    for key in sys.argv[1:]:compose(key);print('Gallery complete',key,flush=True)
