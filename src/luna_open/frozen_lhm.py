"""Frozen official reconstruction, native LBS teacher, and neural animation bridge.

No common-body replacement. Canonical attributes and point identities retain
the upstream query/bind frame. Neural outputs are in the RGB driver's OpenCV
camera frame; relative calibrated cameras provide other render views.
"""
import dataclasses
import copy
import hashlib
import json
import math
import types
from pathlib import Path

import torch
from safetensors.torch import load_file

from .avatar import CanonicalAvatar, Gaussians
from .geometry import matrix_to_quaternion, quaternion_multiply
from .native_baselines import NativeReconstruction
from .native_source import expression_transfer, source_motion
from .official_mvh import atomic_json
from .provenance import file_sha256
from .lhm_head_crop import OfficialLHMHead, OFFICIAL_HEAD, LEGACY_HEAD
from .eye_motion import SOURCE_EYES, apply_eye_policy, validate_eye_policy

OFFICIAL=dict(
    lhm=('3DAIGC/LHM-500M','7b9c7036404f9c21d8c4891ee4053e58c6ca2427',
         'cdd8f0e798bb4f23e47d9e103c0abbc189cff27dcb28c1015c9ab72f5e8f4286'),
    lhmpp=('3DAIGC/LHMPP-700M','fc9f73664b9bfcc457e96210ddc06fe7caf0d559',
           '1897beb3c1ab8f0e198892f9813870aa82d2ada7ec4d043bb8cb293e1d65b725'))


def cuda_backend(work):
    from torch.utils.cpp_extension import _import_module_from_library
    from xformers.ops import fmha
    fmha._set_use_fa3(False)  # independently diagnosed B200 FA3 discrepancy
    folder = Path(work) / 'cache/comparison-extensions-lhm-sm100/gsplat_cuda'
    if folder.is_dir():
        import sys
        backend = types.ModuleType('gsplat.cuda._backend')
        backend._C = _import_module_from_library('gsplat_cuda', str(folder), True)
        sys.modules['gsplat.cuda._backend'] = backend


def to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: to_device(v, device) for k,v in value.items()}
    if isinstance(value, list):
        return [to_device(v,device) for v in value]
    if isinstance(value, tuple):
        return tuple(to_device(v,device) for v in value)
    return value


def lhm_face_input(reference):
    """Preserve the legacy upper-center region in normalized crop coordinates."""
    h, w = reference.shape[-2:]
    if h != w or h not in (512, 1024):
        raise ValueError('Frozen LHM reference must be a 512 or 1024 square')
    scale = h // 512
    return torch.nn.functional.interpolate(reference[..., :180*scale,166*scale:346*scale],
        (112,112),mode='bilinear',align_corners=False)


class FrozenNative:
    def __init__(self, method, work, evidence, reference_size=512, lhm_face_mode=OFFICIAL_HEAD, face_restoration=True, head_cache_root=None, eye_motion_policy=SOURCE_EYES):
        self.method, self.work = method, Path(work)
        self.eye_motion_policy = validate_eye_policy(eye_motion_policy)
        if reference_size not in (512,1024):raise ValueError('Unsupported frozen reference size')
        if type(face_restoration) is not bool:
            raise ValueError("face_restoration must be an explicit boolean")
        self.reference_size = reference_size
        self.face_restoration = face_restoration
        cuda_backend(self.work)
        self.native = NativeReconstruction(method, self.work/'references'/('LHM' if method=='lhm' else 'LHM-plusplus'),
                                           self.work/'baselines'/('lhm-runtime-v1' if method=='lhm' else 'lhmpp-runtime-v1'),
                                           self.work/'assets'/('lhm_500m' if method=='lhm' else 'lhmpp_700m')/'config.json')
        if lhm_face_mode not in (OFFICIAL_HEAD, LEGACY_HEAD):
            raise ValueError(f"Unknown LHM face mode: {lhm_face_mode}")
        self.head_crop = (OfficialLHMHead(self.work, Path(evidence)/"head-cache", precomputed=head_cache_root)
                          if method == "lhm" and lhm_face_mode == OFFICIAL_HEAD else None)
        self.model = self.native.model
        checkpoint = self.work/'assets'/('lhm_500m' if method=='lhm' else 'lhmpp_700m')/'model.safetensors'
        checkpoint_sha=file_sha256(checkpoint)
        if checkpoint_sha!=OFFICIAL[method][2]:raise ValueError('Weights differ from the pinned official checkpoint')
        state = load_file(str(checkpoint), device='cpu')
        result = self.model.load_state_dict(state, strict=False)
        allowed = ('fine_encoder.',) if method=='lhm' else ()
        if result.unexpected_keys or any(not k.startswith(allowed) for k in result.missing_keys):
            raise ValueError(f'Incomplete official checkpoint: {result}')
        self.model.cuda()
        self.model.eval()
        self.model.requires_grad_(False)
        self.native.provenance.update(initialization='official released checkpoint; all identity modules frozen',
                                      training_policy='identity frozen; animator parameters only')
        self.model.renderer.device = torch.device('cuda')
        self.model.renderer.hyper_step(10000000)
        asset = self.work/'baselines'/('lhm-runtime-v1' if method=='lhm' else 'lhmpp-runtime-v1')/'pretrained_models/human_model_files/smplx/SMPLX_NEUTRAL.npz'
        import smplx
        source = smplx.SMPLX(str(asset), use_pca=True, num_pca_comps=6, flat_hand_mean=True,
                             num_betas=10, num_expression_coeffs=10).eval()
        native_body = self.model.renderer.smplx_model.smplx_layer
        self.mapping, quality = expression_transfer(source.expr_dirs.numpy(), native_body.expr_dirs.detach().cpu().numpy())
        self.components = {s:getattr(source,s+'_hand_components').numpy() for s in ['left','right']}
        self.provenance = dict(method=method, official_checkpoint=str(checkpoint),
                               checkpoint_sha256=checkpoint_sha,repository=OFFICIAL[method][0],revision=OFFICIAL[method][1],native=self.native.provenance,
                               expression_transfer=quality, missing_separate_encoder_keys=result.missing_keys,
                               frozen=True, body_adaptation=None, xformers_fa3=False)
        self.provenance['reference_preprocessing'] = dict(size=reference_size,background='white',
            crop='GT-mask square with calibrated intrinsics',
            face=('fixed upper crop [:180,166:346], resized 112, native face restoration' if reference_size==512
                  else 'fixed upper crop [:360,332:692], resized 112, native face restoration') if method=='lhm' else None)
        if method == 'lhm':
            self.provenance['reference_preprocessing']['face_restoration'] = bool(self.face_restoration and self.model.facesr)
        if self.head_crop is not None:
            self.provenance['reference_preprocessing']['face'] = self.head_crop.identity
        self.provenance['canonical_rng']='SHA256(method, checkpoint, reference sources); isolated native token-graph generators'
        self.provenance['motion_expression']='source SMPL-X10 mapped into actual native FLAME100; mesh/view audited per scored pose'
        self.provenance['eye_motion_policy'] = self.eye_motion_policy
        atomic_json(Path(evidence)/f'{method}-official-load.json', self.provenance)
        self.source_body = source.cuda()
        # Private diagnostic layers: never modify frozen upstream buffers.
        self.audit_native_body = copy.deepcopy(native_body).eval().requires_grad_(False)
        self.source_body.posedirs.zero_()
        self.audit_native_body.posedirs.zero_()
        self.audit_count = 0

    @torch.no_grad()
    def audit_motion(self, record, view):
        """Check source PCA/expression conversion on matched corrective meshes."""
        record = apply_eye_policy(record, self.eye_motion_policy)
        from .geometry import project_points
        values={k:torch.as_tensor(v,device='cuda',dtype=torch.float32) for k,v in record.items()}
        source_keys=('global_orient','body_pose','left_hand_pose','right_hand_pose','jaw_pose','expression','betas','transl')
        args={k:values[k] for k in source_keys}
        args.update({k:values[k] for k in ('leye_pose','reye_pose') if k in values})
        matched=self.source_body(**args).vertices
        raw=source_motion(record,self.components,self.mapping)
        native_args=dict(global_orient=torch.tensor(raw['root_pose'],device='cuda')[None],
            body_pose=torch.tensor(raw['body_pose'],device='cuda').reshape(1,63),
            left_hand_pose=torch.tensor(raw['lhand_pose'],device='cuda').reshape(1,45),
            right_hand_pose=torch.tensor(raw['rhand_pose'],device='cuda').reshape(1,45),
            jaw_pose=values['jaw_pose'],expression=torch.tensor(raw['expr'],device='cuda')[None],
            betas=values['betas'],transl=values['transl'],
            leye_pose=torch.tensor(raw['leye_pose'],device='cuda')[None],
            reye_pose=torch.tensor(raw['reye_pose'],device='cuda')[None])
        mapped=self.audit_native_body(**native_args).vertices
        error=(mapped-matched).norm(dim=-1).flatten()
        w=view['world_to_camera'].cuda();K=view['K'].cuda()[None]
        points=[v@w[:3,:3].T+w[:3,3] for v in (mapped,matched)]
        if min(float(v[...,2].min()) for v in points)<=.1:raise ValueError('Mapped body has nonpositive camera depth')
        pixels=[project_points(v,K)[0] for v in points]
        delta=(pixels[0]-pixels[1]).norm(dim=-1).flatten()
        quality=dict(mean_mm=float(error.mean()*1000),p95_mm=float(torch.quantile(error,.95)*1000),
                     mean_pixels=float(delta.mean()),p95_pixels=float(torch.quantile(delta,.95)))
        from .native_source import passing_quality
        if not passing_quality(quality):raise ValueError(f'Native source mapping failed: {quality}')
        self.audit_count+=1
        return quality

    def motion(self, record, bind):
        record = apply_eye_policy(record, self.eye_motion_policy)
        raw = source_motion(record, self.components, self.mapping)
        result = {k:torch.tensor(v,device='cuda',dtype=torch.float32)[None,None] for k,v in raw.items() if k!='betas'}
        result['betas'] = torch.tensor(raw['betas'],device='cuda',dtype=torch.float32)[None]
        result['transform_mat_neutral_pose'] = bind
        return result

    @torch.no_grad()
    def reconstruct(self, refs):
        return self._seeded_reconstruct(refs)

    def reconstruct_trainable(self, refs):
        """Differentiable reconstruction for explicit LHM adapter experiments."""
        if self.method!='lhm':raise ValueError('Trainable adapters currently support LHM only')
        return self._seeded_reconstruct(refs)

    def _seeded_reconstruct(self, refs):
        from .native_rng import isolated_generators
        identity=dict(method=self.method,checkpoint=self.provenance['checkpoint_sha256'],references=[r['sources'] for r in refs])
        seed=int(hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16],16)%(2**63-1)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            with isolated_generators(self.model):return self._reconstruct(refs)

    def _reconstruct(self, refs):
        from .native_baselines import blank_motion
        reference = torch.stack([x['rgb'] for x in refs])[None].cuda()
        if reference.shape[-2:] != (self.reference_size,self.reference_size):
            raise ValueError('Reference tensor does not match declared preprocessing')
        initial = blank_motion(torch.device('cuda'))
        if self.method=='lhm':
            if self.head_crop is not None:
                head, head_receipt = self.head_crop.get(refs[0])
                face = head[None].to(reference.device)
            else:
                face = lhm_face_input(reference[:,0])
                head_receipt = dict(mode=LEGACY_HEAD)
            face = self.model.obtain_facesr(face[:,None]) if self.face_restoration and self.model.facesr else face[:,None]
            query, initial = self.model.renderer.get_query_points(initial, reference.device)
            latent, image = self.model.forward_latent_points(reference[:,0],face[:,0],None,query)
            extra = dict(head_detection=head_receipt)
        else:
            query, initial = self.model.renderer.get_query_points(None,initial,device=reference.device)
            latent,image,embedding,positions,_,_ = self.model.forward_latent_points(reference,None,query,
                ref_imgs_bool=torch.ones(reference.shape[:2],device='cuda',dtype=torch.bool))
            extra = dict(image=image,embedding=embedding,positions=positions,latent=latent)
        attributes, query, initial = self.model.renderer.forward_gs(latent,query,initial,
            additional_features=dict(image_feats=image,image=reference[:,0]))
        attr = attributes[0]
        raw = {field.name:getattr(attr,field.name) for field in dataclasses.fields(attr)}
        count = query.shape[1] if self.method=='lhm' else query['neutral_coords'].shape[1]
        assert latent.shape[1] == count == attr.offset_xyz.shape[0]
        return dict(attributes=raw,query=query,bind=initial['transform_mat_neutral_pose'],tokens=latent.to(torch.bfloat16),extra=extra)

    def canonical(self, frozen):
        attr = frozen['attributes']
        # Use the reconstruction's neutral query/bind frame. The native
        # renderer's appended template row is a different pose, and includes
        # the supplied target betas; it must not introduce GT shape into inputs.
        query = frozen['query'] if self.method == 'lhm' else frozen['query']['neutral_coords']
        return CanonicalAvatar(Gaussians(query + attr['offset_xyz'][None],attr['rotation'][None],
                                        attr['scaling'][None],attr['opacity'][None,:,0],attr['shs'][None,:,0]),frozen['tokens'])

    def pack_canonical(self, frozen):
        """Omit repeated frozen LHM++ mesh buffers, without changing any values."""
        if self.method == 'lhm':
            return frozen
        mesh = self.model.renderer.smplx_model.obtain_query_info(1)
        if frozen['query']['mesh_meta'].keys() != mesh.keys() or any(
            not torch.equal(value, mesh[key]) for key, value in frozen['query']['mesh_meta'].items()
        ):
            raise ValueError('Canonical mesh metadata is not the pinned native body table')
        result = dict(frozen)
        result['query'] = dict(frozen['query'], mesh_meta=None)
        result['_mesh_metadata'] = 'pinned-native-body-buffers-v1'
        # Native point features may remain FP32 after backbone residuals. Keep
        # those exact renderer values and derive the identical BF16 animator
        # inputs instead of storing a second 41 MB tensor for every outfit.
        if not torch.equal(frozen['extra']['latent'].to(torch.bfloat16), frozen['tokens']):
            raise ValueError('Identity tokens are not the BF16 native renderer features')
        result['tokens'] = None
        result['_identity_tokens'] = 'native-renderer-features-to-bfloat16-v1'
        return result

    def anatomical_routing(self, segmentation):
        """V3 labels using native LHM's dense-sample K=1 template correspondence.

        Same operation as LHM smpl_x_voxel_dense_sampling.py:smplx_init;
        the upstream query_indx is temporary, so recompute it once on demand.
        No identity weights, buffers, offsets, or LBS weights are changed.
        """
        from .anatomical_routing import build_anatomical_routing
        from pytorch3d.ops import knn_points
        if self.method != 'lhm':
            raise ValueError('Anatomical routing currently supports LHM, not LHM++')
        digest = file_sha256(segmentation)
        if hasattr(self, '_anatomical_routing'):
            if self._anatomical_segmentation_sha != digest:
                raise ValueError('Cannot change segmentation on an existing routing table')
            return self._anatomical_routing
        body = self.model.renderer.smplx_model
        template = body.smplx_layer.v_template.detach()
        with torch.no_grad():
            indices = knn_points(body.dense_pts.to(template)[None], template[None],
                                 K=1, return_nn=False).idx[0, :, 0]
        self._anatomical_routing = build_anatomical_routing(
            segmentation, template, body.smplx_layer.faces_tensor, indices)
        self._anatomical_segmentation_sha = digest
        return self._anatomical_routing

    def unpack_canonical(self, frozen):
        if self.method == 'lhm':
            return frozen
        if frozen.get('_mesh_metadata') != 'pinned-native-body-buffers-v1':
            raise ValueError('Unsupported LHM++ canonical cache format')
        if frozen.get('_identity_tokens') != 'native-renderer-features-to-bfloat16-v1':
            raise ValueError('Unsupported LHM++ identity token cache format')
        result = dict(frozen)
        result['query'] = dict(frozen['query'], mesh_meta=self.model.renderer.smplx_model.obtain_query_info(1))
        result['tokens'] = frozen['extra']['latent'].to(torch.bfloat16)
        return result

    @torch.no_grad()
    def lbs(self, frozen, record):
        return self._lbs(frozen, record)

    def lbs_trainable(self, frozen, record):
        """Keep native LHM skinning derivatives for adapted canonical centers.

        The fixed LBS supervision continues to use ``lbs`` under no_grad.
        This entry point is only for the LoRA student's shape conditioning.
        """
        if self.method != 'lhm':
            raise ValueError('Differentiable shape conditioning currently requires LHM')
        return self._lbs(frozen, record)

    def _lbs(self, frozen, record):
        # Native LHM++ imports use their own output class with the same fields.
        if self.method=='lhm':
            from LHM.outputs.output import GaussianAppOutput
        else:
            from core.outputs.output import GaussianAppOutput
        attrs = GaussianAppOutput(**frozen['attributes'])
        motion = self.motion(record,frozen['bind'])
        if self.method=='lhm':
            models,_ = self.model.renderer.animate_gs_model(attrs,frozen['query'][0],
                self.model.renderer.get_single_batch_smpl_data(motion,0))
        else:
            renderer = self.model.renderer
            models,_ = renderer.animate_gs_model(attrs,frozen['query']['neutral_coords'][0],
                renderer._get_single_batch_data(motion,0),mesh_meta=frozen['query']['mesh_meta'])
        gs = models[0]
        return Gaussians(gs.xyz[None],gs.rotation[None],gs.scaling[None],gs.opacity[None,:,0],gs.shs[None,:,0])

    @torch.autocast('cuda',enabled=False)
    def render_gaussians(self, gaussian, view, relative=None, frozen=None):
        if self.method == 'lhm':
            from LHM.models.rendering.gs_renderer import GaussianModel
        else:
            from core.structures.gaussian_model import GaussianModel
        gs = GaussianModel(gaussian.means[0].float(),gaussian.opacities[0,:,None].float(),gaussian.quaternions[0].float(),
                           gaussian.scales[0].float(),gaussian.colors[0,:,None].float(),True)
        w2c = view['world_to_camera'].cuda() if relative is None else relative
        if self.method == 'lhmpp':
            if frozen is None:
                raise ValueError('Native LHM++ DPT rendering requires frozen reference features')
            extra = frozen['extra']
            patch = self.model.neural_renderer.enc_patch_size
            side = math.ceil(512/patch)*patch
            rendered = self.model.renderer._render_views([gs],torch.linalg.inv(w2c)[None],
                view['K'][None].cuda(),side,side,torch.ones(1,3,device='cuda'),False,
                patch_size=self.model.neural_renderer_patch_size,features=extra['latent'][0])
            rendered = self.model.renderer._combine_outputs([rendered],[])
            # Match the native [B, Nv, channels, patchH, patchW] contract. All
            # DPT parameters are frozen, but keep autograd through the splat
            # features and DPT into predicted point positions and rotations.
            rgb,alpha = self.model.neural_renderer(extra['image'],rendered['comp_features'],
                extra['embedding'],side,side,pos_emb_list=extra['positions'])
            rgb = rgb[:,0].permute(0,3,1,2)
            alpha = alpha[:,0]
            alpha = alpha.permute(0,3,1,2) if alpha.ndim==4 else alpha[:,None]
            return dict(rgb=rgb[...,:512,:512],alpha=alpha[...,:512,:512])
        result = self.model.renderer.forward_single_batch([gs],torch.linalg.inv(w2c)[None],view['K'][None].cuda(),
            512,512,torch.ones(1,3,device='cuda'))
        return dict(rgb=result['comp_rgb'].permute(0,3,1,2),alpha=result['comp_mask'].permute(0,3,1,2))

    @torch.no_grad()
    def baseline(self, frozen, record, view):
        if self.method=='lhm':
            return self.render_gaussians(self.lbs(frozen,record),view)
        from core.outputs.output import GaussianAppOutput
        extra = frozen['extra']
        patch = self.model.neural_renderer.enc_patch_size
        side = math.ceil(512/patch)*patch
        rendered = self.model.renderer.forward_animate_gs([GaussianAppOutput(**frozen['attributes'])],frozen['query'],
            self.motion(record,frozen['bind']),torch.linalg.inv(view['world_to_camera'][None,None].cuda()),
            view['K'][None,None].cuda(),side,side,torch.ones(1,1,3,device='cuda'),
            features=extra['latent'],patch_size=self.model.neural_renderer_patch_size)
        rgb,alpha = self.model.neural_renderer(extra['image'],rendered['comp_features'],extra['embedding'],side,side,
                                              pos_emb_list=extra['positions'])
        rgb = rgb[:,0].permute(0,3,1,2)
        alpha = alpha[:,0]
        alpha = alpha.permute(0,3,1,2) if alpha.ndim==4 else alpha[:,None]
        return dict(rgb=rgb[...,:512,:512],alpha=alpha[...,:512,:512])


def camera_gaussians(gaussian, world_to_camera):
    rotation = world_to_camera[:3,:3]
    quaternion = matrix_to_quaternion(rotation)
    return Gaussians(gaussian.means@rotation.T+world_to_camera[:3,3],
                     quaternion_multiply(quaternion[None,None],gaussian.quaternions),
                     gaussian.scales,gaussian.opacities,gaussian.colors)
