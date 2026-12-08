"""Load the public ExAvatar fits in their native OpenCV camera frame, without refitting."""
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np

WORK = Path('/vast/projects/lingjie6/impossible/jungbinc')

def records_for(root, key, observations, camera):
    if camera not in ('benchmark', 'colmap') or not key.startswith('neu/'):
        raise ValueError((key,camera))
    scene=key.split('/')[1]
    archive=root/'public_smplx'/'source'/(scene+'.zip')
    cam_file=WORK/'data/neuman/dataset'/scene/'sparse/cameras.txt'
    cols=next(line.split() for line in cam_file.read_text().splitlines() if line and not line.startswith('#'))
    _,kind,w,h,fx,fy,cx,cy=cols
    assert kind=='PINHOLE'
    K=[[float(fx),0.,float(cx)],[0.,float(fy),float(cy)],[0.,0.,1.]]
    # ExAvatar's SMPL-X constructor adds the rest hand mean to its axis angles.
    template=WORK/'baselines/lhm-runtime-v1/pretrained_models/human_model_files/smplx/SMPLX_MALE.npz'
    with np.load(template) as t:means=[t[k].reshape(15,3) for k in ('hands_meanl','hands_meanr')]
    ans=[]
    with zipfile.ZipFile(archive) as z:
        p='smplx_optimized/'
        betas=json.loads(z.read(p+'shape_param.json'));assert len(betas)==100
        for rec in observations:
            stem=Path(rec['rel']).stem
            assert rec['size']==[int(w),int(h)] and len(stem)==5
            a=json.loads(z.read(p+'smplx_params/'+stem+'.json'))
            motion=dict(global_orient=a['root_pose'],body_pose=a['body_pose'],transl=a['trans'],
                betas=betas[:10],left_hand_pose=(np.array(a['lhand_pose'])+means[0]).tolist(),
                right_hand_pose=(np.array(a['rhand_pose'])+means[1]).tolist(),
                jaw_pose=a['jaw_pose'],leye_pose=a['leye_pose'],reye_pose=a['reye_pose'],
                expr=np.pad(np.array(a['expr']),(0,100-len(a['expr']))).tolist())
            ans.append(dict(rec,E=np.eye(4).tolist(),K=rec['K'] if camera=='benchmark' else K,body=motion))
    return ans
