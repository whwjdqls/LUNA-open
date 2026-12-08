"""Pair frames by original ID and project camera-space LHM-Track fits into unpadded images."""
import json
from pathlib import Path

import numpy as np

def records_for(root, key, observations, run='lhm_track'):
    scene = key.split('/')[1]
    base = root/run/'tracks'/scene
    mapping = json.loads((base/'frame-map.json').read_text())
    assert set(mapping) == {Path(r['rel']).stem for r in observations}
    aligned = []
    for rec in observations:
        fid = mapping[Path(rec['rel']).stem]
        a = json.loads((base/'smplx_params'/(fid+'.json')).read_text())
        w, h = rec['size']
        W, H = a['img_size_wh']
        assert (W,H) == (round(w*(1+a['pad_ratio'])),round(h*(1+a['pad_ratio'])))
        cx, cy = a['princpt']
        fx, fy = a['focal']
        K = [[fx,0,cx-(W-w)//2],[0,fy,cy-(H-h)//2],[0,0,1]]
        body = dict(global_orient=a['root_pose'],body_pose=a['body_pose'],transl=a['trans'],
                    betas=a['betas'],left_hand_pose=a['lhand_pose'],right_hand_pose=a['rhand_pose'],
                    jaw_pose=a['jaw_pose'],leye_pose=a['leye_pose'],reye_pose=a['reye_pose'])
        if not all(np.isfinite(x).all() for x in body.values()) or body['transl'][2]<=0:
            raise ValueError(f'Invalid tracker fit for {scene}/{fid}')
        aligned.append(dict(rec, E=np.eye(4).tolist(), K=K, body=body))
    return aligned
