import torch
import nvidia_core as nv


@torch.no_grad()
def world_init(layer, src, k3, c2w):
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
    if diag["after_max_m"] > 0.002:
        raise ValueError(diag)
    return p, diag
