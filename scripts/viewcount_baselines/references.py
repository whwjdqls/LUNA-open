"""Portrait conditioning crops from the same source images and reference masks."""
import ast,sys,cv2,numpy as np,torch
from PIL import Image
from pathlib import Path
lhm=Path('/vast/projects/lingjie6/impossible/jungbinc/outputs/../references/LHM').resolve()
def load_preprocessor():
    sys.path.insert(0,str(lhm))
    from engine.SegmentAPI.base import Bbox
    scope=dict(np=np,cv2=cv2,torch=torch,Image=Image,Bbox=Bbox)
    for f,names in [(lhm/'LHM/runners/infer/utils.py',{'scale_intrs','calc_new_tgt_size_by_aspect','resize_image_keepaspect_np','center_crop_according_to_mask'}),(lhm/'LHM/runners/infer/human_lrm.py',{'get_bbox','infer_preprocess_image'})]:
        tree=ast.parse(f.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        assert {n.name for n in nodes}==names
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(f),'exec'),scope)
    return scope['infer_preprocess_image']
def build(files,path):
    pre=load_preprocessor()
    for i,rec in enumerate(files[:6]):
        mask=np.asarray(Image.open(rec['mask']).convert('L')).copy()
        # The upstream LHM path assumes a portrait foreground bounding box.
        # Use the same aspect-and-mask fallback for a horizontal body if needed.
        try:
            body,_,_=pre(rec['path'],mask=mask,intr=None,pad_ratio=0,bg_color=1.,max_tgt_size=896,aspect_standard=5/3,enlarge_ratio=[1.,1.],render_tgt_size=1024,multiply=14,need_mask=True)
            body=body[0].float().permute(1,2,0).cpu().numpy()
            im=Image.fromarray(np.uint8(np.round(255*body.clip(0,1))))
        except AssertionError:
            rgb=Image.open(rec['path']).convert('RGB');alpha=Image.fromarray(mask);canvas=Image.new('RGB',rgb.size,'white');canvas.paste(rgb,(0,0),alpha)
            crop=canvas.crop(alpha.getbbox());crop.thumbnail((560,936));im=Image.new('RGB',(616,1022),'white');im.paste(crop,((616-crop.width)//2,(1022-crop.height)//2))
            (path/f'wide-body-{i}.txt').touch()
        im.save(path/f'lhm{i}.png')
        pp=im.resize((504,840),Image.Resampling.LANCZOS);pp.save(path/f'lhmpp{i}.png')
