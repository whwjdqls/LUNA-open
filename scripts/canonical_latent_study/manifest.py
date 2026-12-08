"""Freeze source captures, physical camera IDs and the candidate/validation/test protocol."""
import argparse
import hashlib
import json
import random
import sqlite3
from collections import defaultdict
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spread(values, n, rng, vectors):
    remaining = list(values)
    selected = [remaining.pop(rng.randrange(len(remaining)))]
    while len(selected) < n:
        score = [min(np.linalg.norm(vectors[k]-vectors[j]) for j in selected) for k in remaining]
        selected.append(remaining.pop(int(np.argmax(score))))
    return selected


def prepare(root):
    proof = Path('/ceph/projects/lingjie6/impossible/jungbinc/data/arg-framewise-mhr-v1/_provenance')
    release = json.loads((proof/'final-release.json').read_text())
    database = proof/release['training_database']
    db = sqlite3.connect(database.as_uri()+'?mode=ro&immutable=1', uri=True)
    db.row_factory = sqlite3.Row
    mapping = Path('/vast/projects/lingjie6/impossible/jungbinc/data/dna_rendering/part1/dna_rendering_part1_apose/part1_action_apose_mapping.json')
    rows = {r['key']:dict(r) for r in db.execute("SELECT * FROM captures WHERE dataset IN ('mvh','dna') ORDER BY key")}
    # One motion take per verified actor/outfit; no cross-motion association is inferred.
    matched = defaultdict(list)
    for motion,apose in json.loads(mapping.read_text()).items():
        key,ap = 'dna/1/'+motion,'dna/1/'+apose
        assert motion.split('_')[0] == apose.split('_')[0]
        if key in rows and ap in rows:
            matched[ap].append(key)
    rng = random.Random(42)
    mv = rng.sample(sorted(k for k in rows if k.startswith('mvh/train/')),5)
    dna = rng.sample(sorted(matched),5)
    choices = [(k,None) for k in mv] + [(rng.choice(sorted(matched[a])),a) for a in dna]
    cases = []
    for key, ap in choices:
        r = random.Random('42/'+key)
        def frames(k, apose=False):
            return {t:dict(fit=str(Path(rows[k]['selected_directory'])/Path(path).name),
                           cams=json.loads(mask)) for t,path,mask in db.execute(
                """select numeric_frame,path,case when ? then pose_ids else masked_ids end from frames f join camera_sets s on f.camera_set_id=s.id
                   where capture_id=? and numeric_frame is not null and (? or masked_count>=10) order by numeric_frame""",
                (apose,rows[k]['id'],apose))}
        avail = frames(key); stamps = sorted(avail)
        # Uniform coverage with randomized phase, no adjacent video frames.
        offset = r.random()
        times = [stamps[int((i+offset)*len(stamps)/20)] for i in range(20)]
        assert len(set(times))==20 and min(np.diff(times)) >= (5 if ap else 25)
        r.shuffle(times); cand,val,test=times[:10],sorted(times[10:15]),sorted(times[15:])
        common = sorted(set.intersection(*(set(avail[t]['cams']) for t in times)))
        assert len(common)>=10, (key, len(common))
        with np.load(avail[cand[0]]['fit']) as f:
            E=f['available_world_to_camera']; camids=f['available_camera_ids']
            eyes=-np.einsum('nji,nj->ni',E[:,:3,:3],E[:,:3,3])
            eyes-=eyes.mean(0);eyes/=np.linalg.norm(eyes,axis=1)[:,None]
            vec=dict(zip(camids.tolist(),eyes))
        ev=spread(common,4,r,vec); pool=sorted(set(common)-set(ev))
        singles={str(t):[[t,c] for c in spread(pool,6,r,vec)] for t in cand}
        pose={}
        for t in cand:
            with np.load(avail[t]['fit']) as f: pose[t]=f['mhr_model_params'][6:127]
        arms={}
        for repeat in range(3):
            for count in (1,2,3,6):
                ts=spread(cand,count,r,pose)
                cams=spread(pool,6,r,vec)
                arms[f'C{[1,2,3,6].index(count)}r{repeat}']=(singles[str(ts[0])] if count==1 else
                    [[t,c] for i,t in enumerate(ts) for c in cams[i::count]])
        apdata=None
        if ap:
            af=frames(ap,True); t=r.choice(sorted(af))
            ids=sorted(set(af[t]['cams'])-set(ev))
            with np.load(af[t]['fit']) as f:
                E=f['available_world_to_camera']; eyes=-np.einsum('nji,nj->ni',E[:,:3,:3],E[:,:3,3]);eyes-=eyes.mean(0);eyes/=np.linalg.norm(eyes,axis=1)[:,None]
                avec=dict(zip(f['available_camera_ids'].tolist(),eyes))
            apdata=dict(key=ap,source=json.loads(rows[ap]['source_json']),time=t,fit=af[t]['fit'],cameras=spread(ids,6,r,avec))
        cases.append(dict(dataset='DNA-Rendering' if ap else 'MVHumanNet++',id=key.split('/')[-1],key=key,source=json.loads(rows[key]['source_json']),
                          candidate=cand,validation=val,test=test,frames={t:avail[t]['fit'] for t in times},
                          evaluation_cameras=ev,input_pool=pool,singles=singles,C=arms,A=r.choice(cand),F=apdata))
    from distinct import ensure_distinct
    for case in cases: ensure_distinct(case)
    out=dict(seed=42,index=str(database),index_sha256=release['training_database_sha256'],dna_mapping=str(mapping),
             mapping_sha256=sha(mapping),eligible_mvh=len([k for k in rows if k.startswith('mvh/train/')]),eligible_mapped_dna_outfits=len(matched),outfits=cases)
    (root/'sampling_manifest.json').write_text(json.dumps(out,indent=2)+'\n')
    print([(c['key'],c['F']['key'] if c['F'] else None) for c in cases])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);prepare(p.parse_args().root)
