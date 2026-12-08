"""Bundle small results and verify published figures without bundling multi-GB latents."""
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from PIL import Image

root=Path(sys.argv[1]);code=Path(__file__).resolve().parent
cases=json.loads((root/'sampling_manifest.json').read_text())['outfits']
ffmpeg=next(Path('/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-view-count-20261202-v1/orbit-codec/imageio_ffmpeg/binaries').glob('ffmpeg-linux*'))
src=root/'code';src.mkdir(exist_ok=True)
for f in code.iterdir():
    if f.is_file() and f.suffix in ('.md','.py','.sh','.yaml') and src/f.name!=f:shutil.copy2(f,src/f.name)
media=[]
for c in cases:
    p=root/c['dataset']/c['id']
    for n in ('inputs.jpg','mixed-inputs.jpg','methods.jpg','optimization.jpg','variance.png','latent-maps.jpg','synchronized.mp4'):
        f=p/'comparisons'/n
        if n.endswith('mp4'):
            result=subprocess.run([str(ffmpeg),'-v','error','-i',str(f),'-map','0:v:0','-f','framemd5','-'],check=True,capture_output=True,text=True)
            assert sum(line.strip() and not line.startswith('#') for line in result.stdout.splitlines())==24
        else:
            with Image.open(f) as im:im.verify()
        media.append({'outfit':c['id'],'relative_path':str(f.relative_to(root)),'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()})
(root/'publication/media_integrity.json').write_text(json.dumps(media,indent=2))
with ZipFile(root/'publication/measurements-and-code.zip','w',compression=ZIP_DEFLATED,compresslevel=6) as z:
    def add(f): z.write(f,str(f.relative_to(root)))
    for f in [root/'config.yaml',root/'sampling_manifest.json',root/'summary.md',*root.glob('*.csv'),*src.iterdir(),*(root/'latent_statistics').glob('*.csv'),*(root/'plots').glob('*.png'),root/'publication/media_integrity.json']:
        if f.is_file():add(f)
    for c in cases:
        p=root/c['dataset']/c['id']
        for f in [p/'selection.json',p/'comparisons/animation.json',p/'optimization/deviation.csv',p/'optimization/distribution.json',p/'fixed_camera_sensitivity/complete.json',p/'identity.npz',p/'layout.pt',p/'smoke.json',p/'optimization/trace.jsonl']:
            if f.is_file():add(f)
print(len(media),'media validated;', (root/'publication/measurements-and-code.zip').stat().st_size,'archive bytes')
