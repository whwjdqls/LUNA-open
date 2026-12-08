"""Identify released NeuMan LHM++ reference crops against the original photo pixels."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

def descriptors(image, mask=None):
    if mask is not None:
        x,y,w,h=cv2.boundingRect((mask>127).astype('uint8'))
        image=image[y:y+h,x:x+w].copy()
        image[mask[y:y+h,x:x+w]<=127]=255
    image=cv2.resize(image,(max(1,round(image.shape[1]*520/image.shape[0])),520),interpolation=cv2.INTER_AREA)
    kp, desc=cv2.SIFT_create(nfeatures=500).detectAndCompute(image,None)
    points=np.float32([k.pt for k in kp])
    return points,desc

def inliers(src, ref):
    p,a=src;q,b=ref
    if min(len(p),len(q))<4:return 0
    # Query source descriptors against the indexed crop.
    pairs=b.knnMatch(a,k=2)
    good=[m for m,n in pairs if m.distance<0.72*n.distance]
    if len(good)<4:return 0
    transform,keep=cv2.estimateAffinePartial2D(np.float32([p[m.queryIdx] for m in good]),np.float32([q[m.trainIdx] for m in good]),method=cv2.RANSAC,ransacReprojThreshold=3.0)
    return int(keep.sum()) if transform is not None else 0

def main(root, scenes):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    out=root/'lhm_track_fp32/source_crop_study'
    result={}
    for scene in scenes:
        rows=json.loads((root/'prep/neu'/scene/'manifest.json').read_text())['observations']
        files=sorted((out/'runtime/dynamic_benchmark/neuman'/scene/'ref_imgs_png').glob('*.png'))
        assert files, scene
        source=[descriptors(cv2.imread(r['path'],0),cv2.imread(r['mask'],0)) for r in rows]
        matches={}
        for f in files:
            points,desc=descriptors(cv2.imread(str(f),0))
            matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=48))
            matcher.add([desc]);matcher.train()
            scores=np.array([inliers(s,(points,matcher)) for s in source])
            best,second=np.argsort(scores)[-2:][::-1]
            if best<6 and scores[best]>=18 and scores[best]>=1.7*max(1,scores[second]):
                rel=rows[best]['rel']
                assert rel not in matches
                matches[rel]=dict(crop=str(f),inliers=int(scores[best]),runner_up=int(scores[second]),second_rel=rows[second]['rel'])
        result[scene]=matches
        print(scene,[(k,v['inliers'],v['runner_up']) for k,v in matches.items()],flush=True)
    (out/'pack-matches.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('scenes',nargs='+')
    a=p.parse_args();main(a.root,a.scenes)
