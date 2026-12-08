"""Render ARG MHR attributes on the exact B4 reference and calibrated target crops."""
import numpy as np
import torch
from gsplat import rasterization
from torch.nn import functional as F

from luna_open.geometry import quaternion_multiply, quaternion_to_matrix
from scripts.mhr.arg_pose import FramewiseFitStore
from .fit import stack_views
from .train_wan_mvh import CaptureProtocol


class MHRCapture(CaptureProtocol):
    def __init__(self, args, cfg, topology):
        self.setup_capture_data(args, cfg)
        from xlib.model.mhr_animatable_gaussians import MHRAnimatableGaussians
        self.rig = MHRAnimatableGaussians(device=torch.device("cuda"), lod=1, mhr_model_path=str(args.mhr_model))
        torch.testing.assert_close(self.rig.query_points.cpu(), topology["vertices"])
        if not torch.equal(self.rig.faces.cpu(), topology["faces"]):
            raise ValueError("MHR model differs from ARG's exported topology")
        self.triangles = topology["triangles"].cuda()
        self.barycentric = topology["barycentric"].cuda()
        self.store = FramewiseFitStore(args.fit_root)

    @torch.no_grad()
    def pose(self, outfit, stamp):
        # B4 train and validation identities are both under MVH's official train tree.
        file = self.store.path(f"mvh/train/{outfit}/{stamp:06d}.npz")
        with np.load(file, allow_pickle=False) as fit:
            get = lambda key: torch.from_numpy(fit[key]).float().cuda()
            shape, motion = get("shape")[None], get("mhr_model_params")[None, None]
            root = torch.eye(4, device="cuda")
            root[:3, :3], root[:3, 3] = get("world_rot"), get("world_trans")
        self.rig.set_animate_params(shape, motion, shape.new_zeros(1, 1, 72))
        cache = self.rig.precompute_lbs_cache(pose_indices=[0])
        def interpolate(key):
            values = cache[key][0, 0][self.triangles]
            return (values * self.barycentric[..., None]).sum(-2)
        return interpolate("posed_mesh_verts"), F.normalize(interpolate("rigid_quat"), dim=-1), root

    def targets(self, split, outfit, pairs):
        frames = list(self.pool.map(lambda pair: self.data[split].target(outfit, *pair), pairs))
        return frames, stack_views(frames)


def render_mhr(dense, pose, target, size):
    anchors, rigid, root = pose
    offset, quat, log_scale, coeff = dense.split((3, 4, 3, 12), -1)
    flip = dense.new_tensor([1., 1., -1., -1.])
    centers = (anchors + (quaternion_to_matrix(rigid) @ offset[..., None]).squeeze(-1)) * flip[1:]
    rotation = quaternion_multiply(rigid, F.normalize(quat, dim=-1)) * flip
    cameras = target["world_to_camera"] @ root
    # Match ARG's unclamped SH1 colors in the local COLMAP coordinate frame.
    eye = torch.linalg.inv(cameras)[:, :3, 3]
    direction = F.normalize(centers[None] - eye[:, None], dim=-1)
    x, y, z = direction.unbind(-1)
    basis = torch.stack((torch.full_like(x, .28209479177387814), -.4886025119029199*y,
                         .4886025119029199*z, -.4886025119029199*x), -1)
    colors = .5 + torch.einsum("cng,ngd->cnd", basis, coeff.unflatten(-1, (4, 3)))
    h, w = size
    return rasterization(means=centers.contiguous(), quats=rotation.contiguous(),
                         scales=log_scale.clamp(-18, 0).exp().contiguous(),
                         opacities=torch.ones_like(centers[:, 0]).contiguous(), colors=colors.contiguous(),
                         viewmats=cameras, Ks=target["K"], width=w, height=h, packed=False,
                         near_plane=.01, far_plane=100, backgrounds=dense.new_ones(len(cameras), 3))[:2]
