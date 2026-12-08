"""Archive per-image metrics, tracker fits and before/after projection diagnostics."""
import csv
import json
import re
import zipfile

from tracked_report import OUT,ROOT,SCENES,write
rows=[]
for scene in SCENES:
    base=OUT/'tracks'/scene
    prefix='track-fp32' if OUT.name.endswith('fp32') else 'track3'
    log=(ROOT/'logs'/f'{prefix}-{scene}.log').read_text(errors='replace')
    assert f'Tracked {scene} ' in log
    forward_fills={int(x) for x in re.findall(r'^([0-9]{1,3})$',log,re.M)}
    frame_map=json.loads((base/'frame-map.json').read_text())
    with (base/'projection.csv').open() as f:
        projection={r['rel'].split('/')[-1][:-4]:r['bbox_iou'] for r in csv.DictReader(f)}
    assert set(projection)==set(frame_map)
    for orig,idx in frame_map.items():
        rows.append(dict(scene=scene,source=orig,tracker_id=idx,forward_filled=int(idx)-1 in forward_fills,
                         box_iou=projection[orig]))
assert len(rows)==429
write(OUT/'detection-audit.csv',rows)
with zipfile.ZipFile(OUT/'tracked-neuman-data.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for path in [OUT/'summary.csv',OUT/'per-frame.csv',OUT/'detection-audit.csv',
                 *OUT.glob('tracks/*/projection.csv'),*OUT.glob('tracks/*/frame-map.json'),
                 *OUT.glob('tracks/*/smplx_params/*.json')]:
        z.write(path,path.relative_to(OUT))
