"""Verify ambiguous published crop matches using aligned foreground texture."""
import json
from pathlib import Path
import cv2
import numpy as np
from match_reference_pack import descriptors

def image_descriptors(im):
    h,w=im.shape
    resized=cv2.resize(im,(max(1,round(w*520/h)),520),interpolation=cv2.INTER_AREA)
    pts,desc=descriptors(im)
    return resized,pts,desc

def distance(source, reference):
    raw,p,a=source
    crop,q,matcher=reference
    good=[m for m,n in matcher.knnMatch(a,k=2) if m.distance<.8*n.distance]
    if len(good)<5:return 999.
    trans,keep=cv2.estimateAffinePartial2D(np.float32([p[m.queryIdx] for m in good]),np.float32([q[m.trainIdx] for m in good]),method=cv2.RANSAC,ransacReprojThreshold=3)
    if trans is None or keep.sum()<6:return 999.
    warped=cv2.warpAffine(raw,trans,(crop.shape[1],crop.shape[0]),borderValue=255)
    fg=cv2.erode((crop<248).astype('uint8'),np.ones((5,5),np.uint8)).astype(bool)
    # Score a fixed set of target foreground pixels for each source candidate.
    a=cv2.GaussianBlur(warped,(5,5),1.).astype(float)
    b=cv2.GaussianBlur(crop,(5,5),1.).astype(float)
    return float(abs(a-b)[fg].mean())

def main(root):
    out=root/'lhm_track_fp32/source_crop_study'
    previous=json.loads((out/'pack-matches.json').read_text())
    audit={}
    for scene in previous:
        rows=json.loads((root/'prep/neu'/scene/'manifest.json').read_text())['observations']
        crops=out/'runtime/dynamic_benchmark/neuman'/scene/'ref_imgs_png'
        sources=[]
        for r in rows:
            raw=cv2.imread(r['path'],0)
            mask=cv2.imread(r['mask'],0)
            x,y,w,h=cv2.boundingRect((mask>127).astype('uint8'))
            raw[mask<=127]=255
            sources.append(image_descriptors(raw[y:y+h,x:x+w]))
        audit[scene]={}
        for r in rows[:6]:
            f=crops/(f"{int(Path(r['rel']).stem)+1:05d}.png")
            if not f.exists():continue
            crop,points,desc=image_descriptors(cv2.imread(str(f),0))
            matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=48))
            matcher.add([desc]);matcher.train()
            err=np.array([distance(s,(crop,points,matcher)) for s in sources])
            best,second=np.argsort(err)[:2]
            record=dict(crop=str(f),best=rows[best]['rel'],runner_up=rows[second]['rel'],mae=float(err[best]),second_mae=float(err[second]))
            audit[scene][r['rel']]=record
            if best==rows.index(r) and err[best]<10 and err[best]<0.65*err[second]:
                previous[scene].setdefault(r['rel'],dict(crop=str(f))).update(pixel_mae=float(err[best]),second_mae=float(err[second]))
            print(scene,r['rel'],record['best'],round(record['mae'],1),round(record['second_mae'],1),flush=True)
    (out/'pack-pixel-audit.json').write_text(json.dumps(audit,indent=2))
    (out/'pack-matches.json').write_text(json.dumps(previous,indent=2))
if __name__=='__main__':
    import sys
    cv2.setNumThreads(1);cv2.setRNGSeed(42)
    main(Path(sys.argv[1]))
