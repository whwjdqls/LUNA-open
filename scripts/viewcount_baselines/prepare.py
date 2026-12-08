"""Transfer the exact evaluation MHR pose to LHM's SMPL-X mesh, with camera replay."""
import sys,json,gc
from pathlib import Path
import numpy as np,torch,yaml,smplx,trimesh
from PIL import Image
V=Path('/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-view-count-20261202-v1'); OUT=Path('/ceph/projects/lingjie6/impossible/jungbinc/experiments/arg-lhm-viewcount-20261207');WORK=Path('/vast/projects/lingjie6/impossible/jungbinc');UP=Path('/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-animator-tta-20261128/upstream')
sys.path.insert(0,str(V))
from evaluate import SAM3DImageDataset,FramewisePoseDataset,root,as_image
sys.path.insert(0,str(WORK/'outputs/neuman-sam3d-smplx-20261102-v1'))
from official_smpl_fitter import PyTorchSMPLFitting
from xlib.dataset.common import binary_mask_from_pil
def write(f,x):
    f.parent.mkdir(exist_ok=True,parents=True);tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(x));tmp.replace(f)
def dataset(key):
    if key.startswith('neu/'):
        scene=key.split('/')[1];base=UP/'data/AnimatableHuman/Rendering/NeuMan'
        y=UP/'expr/val_lists/Neuman_val_list.yaml'
        k=scene+'/0';spec=yaml.safe_load(y.read_text())['items'][k]
        ds=SAM3DImageDataset(str(base),'val_hierarchy.json',num_input_views=6,num_sup_views=-1,hr_image_size=(1024,1024),image_list=str(y))
        ds.set_image_list(dict(items={k:spec},data_root=str(base)))
        return ds[0],base,spec['input_images']+spec['images']
    base=V/'inputs'/key;mapping=json.loads((base/'fits.json').read_text());a=json.loads((base/'views.json').read_text())['items']['example']
    ds=SAM3DImageDataset(str(base),'hierarchy.json',num_input_views=6,num_sup_views=6,hr_image_size=(1024,1024),image_list=str(base/'views.json'),use_sam3db_cache=False)
    return FramewisePoseDataset(ds,root,mapping)[0],base,a['input_images'][:6]+a['images']
def process(key,rig,body,solver,tri,bary):
    dest=OUT/'prep'/key;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'manifest.json').exists():return
    sample,base,paths=dataset(key)
    assert [Path(v).resolve() for v in sample['image_paths']]==[(base/v).resolve() for v in paths]
    pose=sample['input_pose_dic'];assert torch.all(pose['is_factorized']>.5)
    shape=pose['shape'].reshape(len(paths),-1)[0:1].cuda()
    params=pose['mhr_model_params'].reshape(len(paths),-1).cuda();assert params[:,:6].abs().max()<1e-5
    maskdir=dest/'masks';maskdir.mkdir(exist_ok=True)
    data=[]
    for i,rel in enumerate(paths):
        img=sample['raw_images'][i];mask=sample['raw_masks'][i]
        maskfile=maskdir/f'{i:03d}.png';Image.fromarray(binary_mask_from_pil(mask)[:,:,0]).save(maskfile)
        if i<6:as_image(sample['hr_images'][i]).save(dest/f'ref{i}.png')
        K=sample['K_raw'][i];rot=pose['cam_rot'][i].reshape(3,3);t=(pose['pred_cam_t'][i]+pose['cam_trans'][i]).reshape(3)
        E=torch.eye(4);E[:3,:3]=rot@torch.diag(torch.tensor([1.,-1.,-1.]));E[:3,3]=t
        data.append(dict(index=i,rel=rel,path=str(base/rel),mask=str(maskfile),K=K.tolist(),E=E.tolist(),size=img.size,bg=sample['bg_color'][i].tolist()))
    del sample,pose
    with torch.no_grad():
        mp=torch.cat((torch.zeros_like(params[:1]),params))
        targets=[]
        for b in mp.split(12):
            v,_=rig(shape.expand(len(b),-1).contiguous(),b,torch.zeros(len(b),72,device='cuda'))
            assert v.shape[1]>int(tri.max())
            targets.append((v[:,tri]*bary).sum(2)*.01)
        targets=torch.cat(targets).contiguous()
    # One common identity from the first input pose. No extra views supply shape to a one-image model.
    # Canonical rest gets the same fixed betas as all observations.
    ref=solver.fit(targets[1:2].clone(),single_identity=True,is_tracking=False,known_parameters={'expression':torch.zeros(1,10,device='cuda')})
    beta=ref['betas'][0:1].detach().clone()
    unique,inverse=torch.unique(mp,dim=0,return_inverse=True)
    buf=[]
    for j in range(len(unique)):buf.append(targets[torch.where(inverse==j)[0][0]])
    unique_targets=torch.stack(buf)
    result=[]
    for a in torch.split(unique_targets,16):
        params=solver.fit(a.clone(),single_identity=True,is_tracking=False,known_parameters={'betas':beta,'expression':torch.zeros(len(a),10,device='cuda')})
        with torch.no_grad():
            body_args={k:v.detach() for k,v in params.items()}
            for tag in ('jaw_pose','leye_pose','reye_pose'):body_args[tag]=a.new_zeros(len(a),3)
            verts=body(**body_args).vertices
            error=(verts-a).norm(dim=-1)*1000
            for ix in range(len(a)):
                fields={k:params[k][ix].detach().cpu().tolist() for k in ('global_orient','body_pose','left_hand_pose','right_hand_pose','transl')}
                fields.update(betas=beta[0].cpu().tolist(),mean_mm=float(error[ix].mean()),p95_mm=float(torch.quantile(error[ix],.95)))
                assert np.isfinite(fields['mean_mm'])
                result.append(fields)
    for j,rec in enumerate(data):
        idx=int(inverse[j+1]);rec['body']=result[idx]
        # Camera-target alignment diagnostic, independent of reconstruction/rendering.
        cam=targets[j+1]@torch.tensor(rec['E'],device='cuda')[:3,:3].T+torch.tensor(rec['E'],device='cuda')[:3,3]
        assert cam[:,2].min()>.05
    write(dest/'manifest.json',dict(key=key,rest=result[int(inverse[0])],observations=data,first_ref_shape=shape[0].cpu().tolist()))
    print('POSES READY',key,len(data),max(r['p95_mm'] for r in result),flush=True)
if __name__=='__main__':
    rig=torch.jit.load(str(WORK/'assets/sam-3d-body-dinov3/assets/mhr_model.pt'),map_location='cuda').eval()
    body=smplx.SMPLX(str(WORK/'baselines/lhm-runtime-v1/pretrained_models/human_model_files/smplx/SMPLX_NEUTRAL.npz'),use_pca=False,flat_hand_mean=True,num_betas=10,num_expression_coeffs=10).cuda()
    body.posedirs.zero_();body.requires_grad_(False)
    edges=torch.tensor(trimesh.Trimesh(body.v_template.cpu().numpy(),body.faces,process=False).edges_unique.copy()).long().cuda()
    solver=PyTorchSMPLFitting(body,edges,'smplx',45,device='cuda',batch_size=16)
    mapping=np.load(WORK/'references/MHR-neuman-20261102/tools/mhr_smpl_conversion/assets/mhr2smplx_mapping.npz')
    faces=np.load('/ceph/projects/lingjie6/impossible/jungbinc/experiments/neuman-sam3d-smplx-20261102-v1/mhr-faces.npy')
    tri=torch.tensor(faces[mapping['triangle_ids']].copy()).long().cuda();bary=torch.tensor(mapping['baryc_coords']).float().cuda()[None,:,:,None]
    for key in sys.argv[1:]:process(key,rig,body,solver,tri,bary);gc.collect();torch.cuda.empty_cache()
