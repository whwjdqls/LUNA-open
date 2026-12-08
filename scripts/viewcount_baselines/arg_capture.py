"""Repeat the earlier nine-capture evaluation with nested 1/3/6 references."""
import json,os,sys
from pathlib import Path
V=Path('/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-view-count-20261202-v1')
OUT=Path('/ceph/projects/lingjie6/impossible/jungbinc/experiments/arg-lhm-viewcount-20261207')
sys.path.insert(0,str(V))
import evaluate
import turntables as orbit
if os.getenv('BENCH_INPUT_MODE')=='matched':
    from foreground import MATCHED, matched_collator
    OUT=MATCHED
    evaluate.collate_with_pil_images=matched_collator(evaluate.collate_with_pil_images)
    orbit.collate_with_pil_images=evaluate.collate_with_pil_images
ds=sys.argv[1]
cases=json.loads((V/f'{ds}-cases.json').read_text())
evaluate.run([(c,evaluate.root,str(OUT/'arg'),[1,3,6],None) for c in cases])
orbit.qa=OUT/'arg/orbit-qa';orbit.pub=OUT/'arg/orbits'
for p in (orbit.qa,orbit.pub):p.mkdir(parents=True,exist_ok=True)
for c in cases:
    f=c['key'].replace('/','-')+'.json'
    if not (orbit.qa/f).exists():(orbit.qa/f).symlink_to(V/'orbit-qa/final'/f)
orig=orbit.check_target
def replay(*args):
    old=orbit.w;orbit.w=OUT/'arg'
    try:return orig(*args)
    finally:orbit.w=old
orbit.check_target=replay
orbit.frames=48;orbit.size=384;orbit.fps=12
for n in (1,3,6):orbit.main(ds,n)
