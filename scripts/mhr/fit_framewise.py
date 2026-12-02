"""Fit independent calibrated MHR frames and write the factorized ARG-Avatar pose."""

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time
import traceback

import cv2
import numpy as np
import torch

from captures import Capture


class NeutralFace(torch.nn.Module):
    """Use the neutral expression only in the fitting layer."""

    def __init__(self, head):
        super().__init__()
        self.head = head

    @property
    def faces(self):
        return self.head.faces

    def mhr_forward(self, **kwargs):
        shape = kwargs["shape_params"]
        return self.head.mhr_forward(**kwargs, expr_params=shape.new_zeros(len(shape), 72))


def gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


@torch.no_grad()
def pack(head, params, extrinsics):
    expression = params["shape_params"].new_zeros(1, 72)
    vertices, full = head.mhr_forward(**params, expr_params=expression, return_model_params=True)
    flip = full.new_tensor([1.0, -1.0, -1.0])
    world = vertices * flip
    local = full.clone()
    local[:, :6] = 0
    raw, _ = head.mhr(params["shape_params"], local, expression)
    local_vertices = raw * 0.01 * flip
    x, y = local_vertices[0].double(), world[0].double()
    cx, cy = x.mean(0), y.mean(0)
    u, _, vh = torch.linalg.svd((x - cx).T @ (y - cy))
    rotation = (vh.T @ u.T).float()
    translation = (cy - cx @ rotation.double().T).float()
    error = (local_vertices @ rotation.T + translation - world).norm(dim=-1).max()
    if not (rotation.det() > 0.99999 and error < 1e-4):
        raise ValueError(f"Invalid root factorization, max vertex error {error.item()} m")
    return dict(
        mhr_model_params=local[0],
        full_model_params=full[0],
        shape=params["shape_params"][0],
        scale=params["scale_params"][0],
        hand=params["hand_pose_params"][0],
        body=params["body_pose_params"][0],
        global_rot=params["global_rot"][0],
        global_trans=params["global_trans"][0],
        world_rot=rotation,
        world_trans=translation,
        cam_rot=extrinsics[:, :3, :3] @ rotation,
        pred_cam_t=extrinsics[:, :3, :3] @ translation + extrinsics[:, :3, 3],
        factorized_vertex_max_m=error,
    )


def fit(capture, frame, model, estimator, nv, layer, steps):
    from world_root import world_init
    from upstream.torch_fn import reproject_multiview
    from upstream.visibility_local import compute_keypoint_visibility_raycast_gpu

    camera_ids, params, cameras, intrinsics, targets, visibility, root_errors = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    needed = (
        "pred_vertices",
        "pred_cam_t",
        "pred_keypoints_3d",
        "pred_keypoints_2d",
        "body_pose_params",
        "global_rot",
        "hand_pose_params",
        "scale_params",
        "shape_params",
    )
    for camera in sorted(capture.frames[frame]):
        view = capture.view(frame, camera)
        if view is None:
            continue
        rgb, bbox, K, E = view
        K, E = gpu(K), gpu(E)
        with torch.no_grad():
            (prediction,) = estimator.process_one_image(
                rgb, bboxes=bbox, cam_int=K[None], inference_type="full"
            )
            a = {k: gpu(prediction[k]).unsqueeze(0) for k in needed}
            joints = a["pred_keypoints_3d"] + a["pred_cam_t"][:, None]
            vertices = a["pred_vertices"] + a["pred_cam_t"][:, None]
            p, diag = world_init(layer, nv.extract_mhr_inputs(a), joints, E.inverse())
            occ = compute_keypoint_visibility_raycast_gpu(
                joints, vertices, layer.faces, K, torch.eye(4, device=K.device), rgb.shape[1::-1]
            )
            params.append(p)
            camera_ids.append(camera)
            root_errors.append(diag["after_max_m"])
            cameras.append(E)
            intrinsics.append(K)
            targets.append(a["pred_keypoints_2d"])
            visibility.append(0.3 + 0.7 * occ)
    if len(cameras) < 2:
        raise ValueError("Fewer than two usable camera views")
    E, K, target, weight = map(torch.stack, (cameras, intrinsics, targets, visibility))
    with torch.no_grad():
        init = nv.build_robust_initial_mhr_inputs(layer, nv.average_mhr_inputs(params), params)

    def errors(p):
        joints = layer(p, keypoints_only=True)["pred_keypoints_3d"]
        uv, valid = reproject_multiview(joints, K, E)
        if not valid.all():
            raise ValueError("Reprojected joint behind camera")
        return ((uv - target).norm(dim=-1) * weight).sum((1, 2)) / weight.sum((1, 2))

    with torch.no_grad():
        initial_px = errors(init)
    # Only one frame. The temporal term in the upstream sequence solver has an empty reduction.
    variables = {
        k: v.detach().requires_grad_(True) for k, v in nv.mhr_inputs_to_opt_params(init).items()
    }
    optimizer = torch.optim.Adam(variables.values(), lr=0.003)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        current = nv.opt_params_to_mhr_inputs(variables)
        joints = layer(current, keypoints_only=True)["pred_keypoints_3d"]
        loss = nv.reprojection_error(target, weight, joints, K, E.inverse())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(variables.values(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        result = nv.opt_params_to_mhr_inputs(variables)
        fields = pack(model.head_pose, result, E)
        fields.update(
            K=K,
            world_to_camera=E,
            reprojection_initial_px=initial_px,
            reprojection_final_px=errors(result),
        )
    arrays = {k: v.detach().cpu().numpy() for k, v in fields.items()}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Nonfinite MHR fit")
    return dict(
        **arrays,
        frame=frame,
        capture=capture.row["key"],
        camera_ids=camera_ids,
        available_camera_ids=sorted(capture.frames[frame]),
        root_transform_max_m=root_errors,
        has_pose=True,
        is_factorized=1,
        iterations=steps,
        schema_version=1,
    )


def save(path, data):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as file:
        try:
            np.savez_compressed(file, **data)
            file.flush()
            os.fsync(file.fileno())
            os.replace(file.name, path)
        finally:
            Path(file.name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "output", "weights", "fitter"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit-per-capture", type=int)
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    if not (0 <= args.shard < args.shards and args.iterations > 0):
        parser.error("Invalid shard or iteration count")
    sys.path.insert(0, str(args.fitter.resolve()))
    import nvidia_core as nv
    from sam_3d_body import build_models, SAM3DBodyEstimator

    cv2.setNumThreads(2)
    model, cfg = build_models.load_sam_3d_body(
        str(args.weights / "model.ckpt"), mhr_path=str(args.weights / "assets/mhr_model.pt")
    )
    model.eval().requires_grad_(False)
    estimator = SAM3DBodyEstimator(model, cfg)
    layer = nv.MHRLayer(NeutralFace(model.head_pose))
    failures = 0
    consecutive_errors = 0
    for row in json.loads(args.manifest.read_text())[args.shard :: args.shards]:
        folder = args.output / row["key"]
        folder.mkdir(parents=True, exist_ok=True)
        try:
            with Capture(row) as capture:
                eligible = sorted(
                    (t for t, cams in capture.frames.items() if len(cams) >= 2),
                    key=lambda t: (isinstance(t, str), t),
                )
                print("CAPTURE", row["key"], len(eligible), flush=True)
                for frame in eligible[: args.limit_per_capture]:
                    stem = f"{frame:06d}" if isinstance(frame, int) else frame
                    path = folder / (stem + ".npz")
                    if path.is_file():
                        with np.load(path, allow_pickle=False) as existing:
                            if (
                                int(existing["iterations"]) != args.iterations
                                or int(existing["schema_version"]) != 1
                            ):
                                raise ValueError(
                                    f"Incompatible saved fit at {path}. Select a new output directory."
                                )
                            previous = set(existing["available_camera_ids"].tolist())
                        available = set(capture.frames[frame])
                        if previous.issuperset(available):
                            continue
                        if not previous.issubset(available):
                            raise ValueError(
                                f"Combine all previously available cameras before extending {path}"
                            )
                    started = time.monotonic()
                    try:
                        with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
                            data = fit(capture, frame, model, estimator, nv, layer, args.iterations)
                        save(path, data)
                        consecutive_errors = 0
                        print(
                            "SAVED",
                            path,
                            len(data["camera_ids"]),
                            round(time.monotonic() - started, 2),
                            flush=True,
                        )
                    except Exception:
                        traceback.print_exc()
                        print("FAILED frame", row["key"], frame, flush=True)
                        failures += 1
                        consecutive_errors += 1
                        if consecutive_errors >= 3:
                            raise
        except Exception:
            traceback.print_exc()
            print("FAILED capture", row["key"], flush=True)
            failures += 1
            consecutive_errors += 1
            if consecutive_errors >= 3:
                raise
    sys.exit(int(failures > 0))


if __name__ == "__main__":
    main()
