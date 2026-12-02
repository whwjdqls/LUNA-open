"""Closed-form camera-to-world conversion for MHR's extrinsic XYZ root angles."""

import torch
import nvidia_core as nv
from pytorch3d.transforms import euler_angles_to_matrix


@torch.no_grad()
def world_init(layer, src, k3, c2w):
    """Move an extrinsic XYZ MHR root into world coordinates and verify physical joint alignment."""
    flip = src["global_rot"].new_tensor([1.0, -1.0, -1.0])
    angles = src["global_rot"]
    # The released MHR rig applies Rz(yaw) @ Ry(pitch) @ Rx(roll).
    current = euler_angles_to_matrix(angles.flip(-1), "ZYX")
    world_rotation = (flip[:, None] * c2w[:3, :3] * flip) @ current
    r = world_rotation
    horizontal = torch.hypot(r[..., 0, 0], r[..., 1, 0])
    gimbal = horizontal < 1.0e-6
    pitch = torch.atan2(-r[..., 2, 0], horizontal)
    roll = torch.where(gimbal, torch.zeros_like(pitch), torch.atan2(r[..., 2, 1], r[..., 2, 2]))
    yaw = torch.where(
        gimbal, torch.atan2(-r[..., 0, 1], r[..., 1, 1]), torch.atan2(r[..., 1, 0], r[..., 0, 0])
    )
    result = dict(
        src,
        global_rot=torch.stack((roll, pitch, yaw), -1),
        global_trans=torch.zeros_like(src["global_trans"]),
    )
    camera_joints = layer(src, keypoints_only=True)["pred_keypoints_3d"]
    target = nv.transform_points_camera_to_world(camera_joints, c2w)
    rotated = layer(result, keypoints_only=True)["pred_keypoints_3d"]
    result["global_trans"] = (target - rotated).mean(1) * flip
    joints = layer(result, keypoints_only=True)["pred_keypoints_3d"]
    residual = (joints - target).norm(dim=-1)
    maximum = float(residual.max())
    if not 0 <= maximum <= 5e-5:
        return _iterative_world_init(layer, src, k3, c2w)
    return result, dict(
        camera_reported_max_m=float((camera_joints - k3).norm(dim=-1).max()),
        after_mean_m=float(residual.mean()),
        after_max_m=maximum,
    )


@torch.no_grad()
def _iterative_world_init(layer, src, k3, c2w):
    def pred(p):
        return layer(p, keypoints_only=True)["pred_keypoints_3d"]

    def center(p):
        return p - p.mean(1, keepdim=True)

    p = {k: v.clone() for k, v in src.items()}
    F = len(k3)
    camera_k = pred(p)
    source_err = (camera_k - k3).norm(dim=-1).max().item()
    target = nv.transform_points_camera_to_world(camera_k, c2w)
    p["global_trans"] = torch.zeros_like(p["global_trans"])
    y = center(target)
    seeds = []
    scores = []
    for mode in nv.ROOT_ROT_TRANSFORM_MODES:
        q = nv.transform_mhr_params({k: v.clone() for k, v in p.items()}, c2w, root_rot_mode=mode)
        x = q["global_rot"]
        v = center(pred(dict(p, global_rot=x)))
        seeds.append(x)
        scores.append((v - y).square().mean((1, 2)))
    ix = torch.stack(scores, 1).argmin(1)
    rr = torch.arange(F, device=k3.device)
    x = torch.stack(seeds, 1)[rr, ix]
    eye = torch.eye(3, device=k3.device)
    eps = 0.0007
    pp = {k: v.repeat_interleave(3, 0) for k, v in p.items()}
    for it in range(48):
        v = center(pred(dict(p, global_rot=x)))
        res = y - v
        before = res.square().mean((1, 2))
        if res.norm(dim=-1).max() < 5e-5:
            break
        pert = x[:, None] + eps * eye
        shifted = center(pred(dict(pp, global_rot=pert.flatten(0, 1)))).reshape(F, 3, *v.shape[1:])
        jac = ((shifted - v[:, None]) / eps).flatten(2).transpose(1, 2)
        jt = jac.transpose(1, 2)
        step = torch.linalg.solve(jt @ jac + 1e-4 * eye, jt @ res.flatten(1).unsqueeze(-1)).squeeze(
            -1
        )
        step = step / (step.norm(dim=1, keepdim=True) / 0.6).clamp_min(1)
        best = before
        nx = x
        for rate in (1.0, 0.5, 0.125):
            z = x + rate * step
            sc = (center(pred(dict(p, global_rot=z))) - y).square().mean((1, 2))
            use = sc < best
            nx = torch.where(use[:, None], z, nx)
            best = torch.minimum(best, sc)
        x = nx
    p["global_rot"] = x
    shift = (target - pred(p)).mean(1) * x.new_tensor([1.0, -1.0, -1.0])
    p["global_trans"] = shift
    err = (target - pred(p)).norm(dim=-1)
    diag = {
        "camera_reported_max_m": source_err,
        "after_mean_m": err.mean().item(),
        "after_max_m": err.max().item(),
    }
    if not 0 <= diag["after_max_m"] <= 0.002:
        raise ValueError(diag)
    return p, diag
