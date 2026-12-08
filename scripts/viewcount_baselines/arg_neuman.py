"""Execute the released evaluator, recording its individual scores before averaging."""
from pathlib import Path
import sys
import json
import torch
root=Path('/ceph/projects/lingjie6/impossible/jungbinc/experiments/arg-lhm-viewcount-20261207')/'arg/neuman'
root.mkdir(parents=True,exist_ok=True)
source=Path('evaluation/argavatar/eval_argavatar.py')
s=source.read_text()
needle='                        if is_input:\n'
assert s.count(needle)==1
new="""                        alpha=entry['render_result']['body']['mask'][0].squeeze()>.5
                        foreground=mask.squeeze()>.5
                        iou=((alpha & foreground).sum()/(alpha | foreground).sum().clamp_min(1)).item()
                        with open(str(args.output_folder)+'-rows.jsonl','a') as log:
                            import json as _json
                            log.write(_json.dumps(dict(refs=n_views,path=str(entry['image_path']),input=is_input,psnr=psnr_val.item(),ssim=ssim_val.item(),lpips=lpips_val.item(),iou=iou))+'\\n')
"""
s=s.replace(needle,new+needle)
n=sys.argv[1]
prefix=root/f'run{n}'
if Path(str(prefix)+'-rows.jsonl').exists():raise FileExistsError(prefix)
sys.argv=[str(source),'--config','configs/ARGAvatar-Final.yaml','--checkpoint_path','checkpoints/ARGAvatar-Final.pth','--output_folder',str(prefix),'--eval_views',n,'--n_vis','6','--num_workers','2']
sys.path.insert(0,str(source.parent.resolve()));sys.path.insert(0,str(Path.cwd()))
exec(compile(s,str(source),'exec'),dict(__name__='__main__',__file__=str(source.resolve())))
