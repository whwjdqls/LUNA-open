"""Fit independent calibrated MHR frames and write the factorized ARG-Avatar pose."""

import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stdout
from copy import copy
from dataclasses import dataclass
from functools import partial
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch
from captures import Capture


class NeutralFace(torch.nn.Module):
    """Use the neutral expression only in the fitting layer."""

    def __init__(self, head, cache_hand_layout=False):
        super().__init__()
        self.head = head
        self.hand_layout = None
        if cache_hand_layout:
            from hand_layout import HandLayout

            self.hand_layout = HandLayout(head)

    @property
    def faces(self):
        return self.head.faces

    def mhr_forward(self, **kwargs):
        shape = kwargs["shape_params"]
        if self.hand_layout is not None and kwargs.get("hand_pose_params") is not None:
            hands = kwargs["hand_pose_params"]
            kwargs["body_pose_params"] = self.hand_layout.insert(
                self.head, kwargs["body_pose_params"], hands
            )
            kwargs["hand_pose_params"] = None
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


class PersonDetector:
    """Supply initial boxes for calibrated captures distributed without foreground mattes."""

    def __init__(self, weights):
        self.weights = weights
        self.model = None
        self.image_size = 640

    def _predict(self, images):
        if self.weights is None:
            raise ValueError(
                "This capture needs --person-detector with local person detection weights"
            )
        if self.model is None:
            from ultralytics import YOLO

            self.model = YOLO(str(self.weights))
        results = self.model.predict(images, classes=[0], conf=0.35, imgsz=self.image_size,
                                     device="cuda", verbose=False)
        boxes = []
        for result in results:
            if len(result.boxes):
                index = int(result.boxes.conf.argmax())
                boxes.append(result.boxes.xyxy[index : index + 1].detach().cpu().numpy())
            else:
                boxes.append(None)
        return boxes

    def box(self, rgb):
        box, = self._predict(rgb[:, :, ::-1])
        return box

    def boxes(self, images):
        # YOLO uses a different letterbox for mixed image shapes in a rectangular batch.
        if len(images) == 1 or any(im.shape != images[0].shape for im in images):
            return [self.box(im) for im in images]
        return self._predict([im[:, :, ::-1] for im in images])


@dataclass
class FrameProblem:
    initial: dict
    target: torch.Tensor
    weight: torch.Tensor
    K: torch.Tensor
    world_to_camera: torch.Tensor
    initial_px: torch.Tensor
    metadata: dict


def joint_errors(layer, state, K, E, target, weight):
    from upstream.torch_fn import reproject_multiview

    joints = layer(state, keypoints_only=True)["pred_keypoints_3d"]
    uv, valid = reproject_multiview(joints, K, E)
    if not valid.all():
        raise ValueError("Reprojected joint behind camera")
    return ((uv - target).norm(dim=-1) * weight).sum((1, 2)) / weight.sum((1, 2))


def read_views(read, cameras_by_frame, workers):
    """Decode a bounded window of views, yielding in the original frame/camera order."""
    keys = ((frame, cam) for frame, cameras in cameras_by_frame.items() for cam in cameras)
    if workers == 1:
        for frame, cam in keys:
            yield frame, cam, read(frame, cam)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque((f, c, pool.submit(read, f, c)) for f, c in islice(keys, workers))
        while pending:
            frame, cam, future = pending.popleft()
            key = next(keys, None)
            if key is not None:
                pending.append((*key, pool.submit(read, *key)))
            yield frame, cam, future.result()


def read_masked_views(capture, cameras_by_frame, workers):
    return read_views(capture.view, cameras_by_frame, workers)


@torch.no_grad()
def predict_masked_frames(
    capture, cameras_by_frame, estimator, batch_size, group_keypoint_prompts, view_read_workers=1
):
    """Batch image inference while routing each crop back to its source frame and camera."""
    from sam_views import estimate_views

    observed = {frame: [] for frame in cameras_by_frame}
    with closing(read_masked_views(capture, cameras_by_frame, view_read_workers)) as crops:
        usable = (entry for entry in crops if entry[2] is not None)
        while group := list(islice(usable, batch_size)):
            predictions = estimate_views(
                estimator,
                [view for _, _, view in group],
                group_keypoint_prompts=group_keypoint_prompts,
            )
            for (frame, camera, (rgb, bbox, K, E)), pred in zip(group, predictions, strict=True):
                observed[frame].append(
                    (camera, rgb.shape[1::-1], bbox, K, E, "mask", pred, len(group))
                )
    return observed


def detector_seeds(capture, frame, cameras, detector, needed, batch_size, workers):
    """Keep the original camera priority, reading fallback views only until enough boxes exist."""
    if batch_size < 1 or workers < 1:
        raise ValueError("Detector batch size and reader count must be positive")
    cameras = iter(cameras)
    seeds = []
    while len(seeds) < needed:
        group = list(islice(cameras, min(batch_size, needed - len(seeds))))
        if not group:
            break
        views = list(read_views(capture.pixels, {frame: group}, workers))
        images = [pixels[0] for _, _, pixels in views]
        boxes = detector.boxes(images) if len(images) > 1 else [detector.box(images[0])]
        for (_, camera, (rgb, _, K, E)), box in zip(views, boxes, strict=True):
            if box is not None:
                seeds.append((camera, (rgb, box, K, E), "detector"))
    return seeds


def independent_seeds(capture, frame, cameras, detector, masked_count, batch_size, workers):
    needed = 4 - masked_count
    seeds = detector_seeds(capture, frame, cameras, detector, needed, batch_size, workers)
    if masked_count + len(seeds) >= 2 or not isinstance(detector, PersonDetector):
        return seeds, []
    # Rescore only missed views of this timestamp. Keep the model and confidence threshold.
    retry = copy(detector)
    retry.image_size = 960
    found = {camera for camera, _, _ in seeds}
    remaining = [camera for camera in cameras if camera not in found]
    extra = detector_seeds(capture, frame, remaining, retry, needed - len(seeds),
                           batch_size, workers)
    return seeds + extra, [camera for camera, _, _ in extra]


@torch.no_grad()
def prepare_frame(
    capture,
    frame,
    estimator,
    nv,
    layer,
    detector,
    view_batch_size,
    *,
    group_keypoint_prompts=False,
    masked_observations=None,
    rgb_seed_batch_size=1,
    unmasked_read_workers=1,
):
    from sam_views import SAM_FIELDS, estimate_views
    from upstream.visibility_local import compute_keypoint_visibility_raycast_gpu
    from world_root import world_init

    camera_ids, params, cameras, intrinsics, targets, visibility, root_errors = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    boxes, box_sources, crop_batch_sizes = [], [], []
    predict_views = (
        partial(estimate_views, group_keypoint_prompts=True)
        if group_keypoint_prompts
        else estimate_views
    )

    def observe_group(observations):
        usable = (entry for entry in observations if entry[1] is not None)
        while group := list(islice(usable, view_batch_size)):
            predictions = predict_views(estimator, [view for _, view, _ in group])
            for (camera, (rgb, bbox, K, E), source), prediction in zip(
                group, predictions, strict=True
            ):
                record(camera, rgb.shape[1::-1], bbox, K, E, source, prediction, len(group))

    def observe_seeds(candidates, high_resolution=False):
        # Start around the rig before searching the other simultaneous views.
        seed_indices = np.linspace(
            0, len(candidates), min(4, len(candidates)), endpoint=False, dtype=int
        )
        preferred = [candidates[i] for i in seed_indices]
        order = preferred + [c for c in candidates if c not in preferred]
        if high_resolution:
            retry = copy(detector)
            retry.image_size = 1600
            seeds = detector_seeds(
                capture, frame, order, retry, 4 - len(params),
                rgb_seed_batch_size, unmasked_read_workers,
            )
            detector_1600_cameras.extend(camera for camera, _, _ in seeds)
        else:
            seeds, rescored = independent_seeds(
                capture, frame, order, detector or PersonDetector(None), len(params),
                rgb_seed_batch_size, unmasked_read_workers,
            )
            higher_resolution_cameras.extend(rescored)
        observe_group(seeds)

    def record(camera, image_size, bbox, K, E, source, prediction, crop_count):
        K, E = gpu(K), gpu(E)
        crop_batch_sizes.append(crop_count)
        a = {k: gpu(prediction[k]).unsqueeze(0) for k in SAM_FIELDS}
        joints = a["pred_keypoints_3d"] + a["pred_cam_t"][:, None]
        vertices = a["pred_vertices"] + a["pred_cam_t"][:, None]
        p, diag = world_init(layer, nv.extract_mhr_inputs(a), joints, E.inverse())
        occ = compute_keypoint_visibility_raycast_gpu(
            joints, vertices, layer.faces, K, torch.eye(4, device=K.device), image_size
        )
        params.append(p)
        camera_ids.append(camera)
        boxes.append(bbox[0])
        box_sources.append(source)
        root_errors.append(diag["after_max_m"])
        cameras.append(E)
        intrinsics.append(K)
        targets.append(a["pred_keypoints_2d"])
        visibility.append(0.3 + 0.7 * occ)

    available = sorted(capture.frames[frame])
    limit = getattr(capture, "camera_limit", None)
    selected = capture.selected_cameras(frame) if limit else available
    masked = [camera for camera in selected if capture.has_mask(frame, camera)]
    without_mask = [camera for camera in selected if camera not in masked]
    higher_resolution_cameras = []
    detector_1600_cameras = []
    if masked_observations is None:
        observe_group((camera, capture.view(frame, camera), "mask") for camera in masked)
    else:
        for observation in masked_observations:
            record(*observation)
    if without_mask and len(params) < 2:
        observe_seeds(without_mask)
    if len(params) < 2 and len(selected) < len(available):
        # Recover an under-observed frame using its remaining source cameras.
        additional = [camera for camera in available if camera not in selected]
        additional_masked = [camera for camera in additional if capture.has_mask(frame, camera)]
        additional_rgb = [camera for camera in additional if camera not in additional_masked]
        observe_group((camera, capture.view(frame, camera), "mask") for camera in additional_masked)
        if additional_rgb and len(params) < 2:
            observe_seeds(additional_rgb)
        without_mask.extend(additional_rgb)
        selected = available
        limit = len(available)
    without_mask = [camera for camera in without_mask if camera not in camera_ids]
    if without_mask and len(params) < 2 and isinstance(detector, PersonDetector):
        # Resolve small subjects at higher resolution using the same confidence threshold.
        observe_seeds(without_mask, high_resolution=True)
        without_mask = [camera for camera in without_mask if camera not in camera_ids]
    if without_mask and len(params) >= 2:
        # Estimate the prompt using only simultaneous calibrated observations.
        # The extra camera supplies its own independent SAM joints to the final fit.
        seed = nv.build_robust_initial_mhr_inputs(layer, nv.average_mhr_inputs(params), params)
        world_vertices = layer(seed)["pred_vertices"][0].cpu().numpy()
        def read_projected(t, camera):
            return capture.view(t, camera, world_vertices)

        with closing(read_views(read_projected, {frame: without_mask}, unmasked_read_workers)) as views:
            observe_group((camera, view, "projected") for _, camera, view in views)
    if len(cameras) < 2:
        raise ValueError("Fewer than two usable camera views")
    E, K, target, weight = map(torch.stack, (cameras, intrinsics, targets, visibility))
    init = nv.build_robust_initial_mhr_inputs(layer, nv.average_mhr_inputs(params), params)
    initial_px = joint_errors(layer, init, K, E, target, weight)
    metadata = dict(
        frame=frame,
        capture=capture.row["key"],
        camera_ids=camera_ids,
        bbox_xyxy=np.asarray(boxes),
        bbox_source=np.asarray(box_sources),
        available_camera_ids=available,
        selected_camera_ids=selected,
        camera_limit=limit or 0,
        root_transform_max_m=root_errors,
        has_pose=True,
        is_factorized=1,
        schema_version=1,
        view_batch_size=view_batch_size,
        group_keypoint_prompts=group_keypoint_prompts,
        cached_hand_layout=getattr(getattr(layer, "mhr_head", None), "hand_layout", None)
        is not None,
    )
    if higher_resolution_cameras:
        metadata["detector_960_camera_ids"] = np.asarray(higher_resolution_cameras, dtype=np.int32)
    if detector_1600_cameras:
        metadata["detector_1600_camera_ids"] = np.asarray(detector_1600_cameras, dtype=np.int32)
    if masked_observations is not None:
        metadata["sam_crop_batch_sizes"] = np.asarray(crop_batch_sizes, dtype=np.int32)
    if len(selected) < len(available):
        metadata["available_world_to_camera"] = np.stack(
            [capture.extrinsic(frame, camera) for camera in available]
        ).astype(np.float32)
    # Convert each timestamp separately: the upstream converter averages shape/scale over its input.
    return FrameProblem(
        nv.mhr_inputs_to_opt_params(init), target, weight, K, E, initial_px, metadata
    )


def solve_frames(problems, nv, layer, steps):
    variables = {
        key: torch.cat([p.initial[key] for p in problems]).detach().requires_grad_(True)
        for key in problems[0].initial
    }
    camera_to_world = [p.world_to_camera.inverse() for p in problems]
    optimizer = torch.optim.Adam(variables.values(), lr=0.003)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        current = nv.opt_params_to_mhr_inputs(variables)
        joints = layer(current, keypoints_only=True)["pred_keypoints_3d"]
        # Each row owns its body, hands, shape, scales and camera-weight denominator.
        losses = [
            nv.reprojection_error(p.target, p.weight, joints[i : i + 1], p.K, camera_to_world[i])
            for i, p in enumerate(problems)
        ]
        torch.stack(losses).sum().backward()
        torch.nn.utils.clip_grad_norm_(variables.values(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        return [
            nv.opt_params_to_mhr_inputs({k: v[i : i + 1] for k, v in variables.items()})
            for i in range(len(problems))
        ]


@torch.no_grad()
def finish_frame(problem, state, model, layer, steps, batch_size):
    fields = pack(model.head_pose, state, problem.world_to_camera)
    fields.update(
        K=problem.K,
        world_to_camera=problem.world_to_camera,
        reprojection_initial_px=problem.initial_px,
        reprojection_final_px=joint_errors(
            layer, state, problem.K, problem.world_to_camera, problem.target, problem.weight
        ),
    )
    arrays = {k: v.detach().cpu().numpy() for k, v in fields.items()}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Nonfinite MHR fit")
    return dict(**arrays, **problem.metadata, iterations=steps, frame_batch_size=batch_size)


def fit_frames(
    capture,
    frames,
    model,
    estimator,
    nv,
    layer,
    steps,
    detector=None,
    view_batch_size=1,
    view_batch_min_cameras=1,
    view_batch_masked_camera_count=None,
    graph_solver=None,
    group_keypoint_prompts=False,
    sam_crop_batch_size=None,
    view_read_workers=1,
    rgb_seed_batch_size=None,
):
    prepare = (
        partial(prepare_frame, group_keypoint_prompts=True)
        if group_keypoint_prompts
        else prepare_frame
    )
    frame_batches = []
    masked_cameras = {}
    for frame in frames:
        cameras = (
            capture.selected_cameras(frame)
            if getattr(capture, "camera_limit", None)
            else capture.frames[frame]
        )
        batch_views = len(cameras) >= view_batch_min_cameras or (
            len(cameras) == view_batch_masked_camera_count
            and all(capture.has_mask(frame, camera) for camera in cameras)
        )
        camera_batch = view_batch_size if batch_views else 1
        frame_batches.append((frame, camera_batch))
        if (
            sam_crop_batch_size is not None
            and batch_views
            and sam_crop_batch_size > camera_batch
            and all(capture.has_mask(frame, camera) for camera in cameras)
        ):
            masked_cameras[frame] = sorted(cameras)

    packed = {}
    if len(masked_cameras) > 1:
        packed = predict_masked_frames(
            capture,
            masked_cameras,
            estimator,
            sam_crop_batch_size,
            group_keypoint_prompts,
            view_read_workers,
        )
    problems = []
    for frame, camera_batch in frame_batches:
        kwargs = {"masked_observations": packed[frame]} if frame in packed else {}
        if rgb_seed_batch_size is not None and frame not in packed:
            kwargs.update(rgb_seed_batch_size=rgb_seed_batch_size, unmasked_read_workers=view_read_workers)
        problem = prepare(capture, frame, estimator, nv, layer, detector, camera_batch, **kwargs)
        if frame in packed:
            problem.metadata["sam_crop_batch_limit"] = sam_crop_batch_size
            if view_read_workers > 1:
                problem.metadata["view_read_workers"] = view_read_workers
        if rgb_seed_batch_size is not None and "detector" in problem.metadata.get("bbox_source", ()):
            problem.metadata["rgb_seed_batch_size"] = rgb_seed_batch_size
            problem.metadata["view_read_workers"] = view_read_workers
        if getattr(capture, "cache_rectification", False):
            problem.metadata["cache_rectification"] = True
        if graph_solver is not None:
            problem.metadata["cuda_graph_solver"] = True
        problems.append(problem)
    if graph_solver is None:
        states = solve_frames(problems, nv, layer, steps)
    else:
        states = graph_solver(problems, steps)
    return [
        finish_frame(p, state, model, layer, steps, len(problems))
        for p, state in zip(problems, states, strict=True)
    ]


def fit(capture, frame, model, estimator, nv, layer, steps, detector=None, view_batch_size=1):
    return fit_frames(
        capture, [frame], model, estimator, nv, layer, steps, detector, view_batch_size
    )[0]


def save(path, data):
    with NamedTemporaryFile(dir=path.parent, prefix=".mhr-", suffix=".partial", delete=False) as file:
        try:
            np.savez_compressed(file, **data)
            file.flush()
            os.fsync(file.fileno())
            os.replace(file.name, path)
        finally:
            Path(file.name).unlink(missing_ok=True)


def pending_frames(capture, frames, folder, steps):
    for frame in frames:
        stem = f"{frame:06d}" if isinstance(frame, int) else frame
        path = folder / (stem + ".npz")
        if path.is_file():
            with np.load(path, allow_pickle=False) as existing:
                if int(existing["iterations"]) != steps or int(existing["schema_version"]) != 1:
                    raise ValueError(
                        f"Incompatible saved fit at {path}. Select a new output directory."
                    )
                previous = set(existing["available_camera_ids"].tolist())
                previous_selection = (
                    set(existing["selected_camera_ids"].tolist())
                    if "selected_camera_ids" in existing
                    else previous
                )
            available = set(capture.frames[frame])
            desired = (
                set(capture.selected_cameras(frame))
                if getattr(capture, "camera_limit", None)
                else available
            )
            if previous.issuperset(available) and previous_selection.issuperset(desired):
                continue
            if not previous.issubset(available) or not previous_selection.issubset(desired):
                raise ValueError(
                    f"Combine all previously available cameras before extending {path}"
                )
        yield frame, path


def fit_to_storage(pending, batch_size, run_fit):
    """Publish each frame atomically; retry singleton fits if a batch cannot be solved."""
    while group := list(islice(pending, batch_size)):
        queue = [group]
        while queue:
            batch = queue.pop()
            frames, paths = zip(*batch, strict=True)
            started = time.monotonic()
            try:
                with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
                    outputs = run_fit(frames)
            except Exception:
                traceback.print_exc()
                if len(batch) == 1:
                    yield frames[0], False
                else:
                    print("Retrying frame batch individually", paths[0].parent, frames, flush=True)
                    queue.extend([entry] for entry in reversed(batch))
                continue

            for frame, path, data in zip(frames, paths, outputs, strict=True):
                try:
                    save(path, data)
                except Exception:
                    traceback.print_exc()
                    yield frame, False
                    continue
                print(
                    "SAVED",
                    path,
                    len(data["camera_ids"]),
                    round((time.monotonic() - started) / len(batch), 2),
                    flush=True,
                )
                yield frame, True


def coordinated_captures(rows, lock_dir):
    """Hold each capture through the caller's writes. Revisit busy captures on the last pass."""
    if lock_dir is None:
        yield from rows
        return
    lock_dir.mkdir(parents=True, exist_ok=True)
    deferred = []
    for batch, mode in ((rows, fcntl.LOCK_EX | fcntl.LOCK_NB), (deferred, fcntl.LOCK_EX)):
        for row in batch:
            lock_name = hashlib.sha256(row["key"].encode()).hexdigest()
            with (lock_dir / lock_name).open("a+b") as lock:
                try:
                    fcntl.flock(lock, mode)
                except BlockingIOError:
                    if mode == fcntl.LOCK_EX:
                        raise
                    deferred.append(row)
                    continue
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "output", "weights", "fitter"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument(
        "--capture-lock-dir",
        type=Path,
        help="Shared lock directory for cooperating workers writing the same set of captures",
    )
    parser.add_argument("--limit-per-capture", type=int)
    parser.add_argument(
        "--rgb-seed-batch-size", type=int, choices=(1, 2, 3, 4),
        help="Group same-size YOLO seed views and enable parallel reads on unmasked cameras",
    )
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument(
        "--cuda-graph-solver",
        action="store_true",
        help="Replay the independent MHR fitting loss and backward pass with a CUDA graph",
    )
    parser.add_argument(
        "--cache-hand-layout",
        action="store_true",
        help="Reuse fixed hand rotation channel indices across independent MHR fitting iterations",
    )
    parser.add_argument(
        "--person-detector",
        type=Path,
        help="Optional local YOLO weights for captures without mattes",
    )
    parser.add_argument(
        "--view-batch-size",
        type=int,
        default=1,
        help="Number of independent camera crops per SAM batch",
    )
    parser.add_argument(
        "--view-batch-min-cameras",
        type=int,
        default=1,
        help="Use a single crop per SAM pass below this many available cameras at a timestamp",
    )
    parser.add_argument(
        "--view-batch-masked-camera-count",
        type=int,
        help="Also batch a rig of this exact size when every available view has a foreground mask",
    )
    parser.add_argument(
        "--frame-batch-size",
        type=int,
        default=1,
        help="Number of independent timestamp fits per MHR optimizer batch",
    )
    parser.add_argument(
        "--max-cameras",
        type=int,
        help="Select up to this many calibrated views at evenly spaced rig azimuths",
    )
    parser.add_argument(
        "--group-keypoint-prompts",
        action="store_true",
        help="Batch SAM refinements for cameras with the same number of valid wrist/elbow prompts",
    )
    parser.add_argument(
        "--sam-crop-batch-size",
        type=int,
        help="Maximum SAM crops across fully masked timestamps of the same capture",
    )
    parser.add_argument(
        "--view-read-workers",
        type=int,
        default=1,
        help="CPU readers for masked crop batches and for unmasked views when --rgb-seed-batch-size is set",
    )
    parser.add_argument(
        "--cache-rectification",
        action="store_true",
        help="Reuse fixed OpenCV distortion maps within each calibrated capture",
    )
    args = parser.parse_args()
    if not (
        0 <= args.shard < args.shards
        and args.iterations > 0
        and args.view_batch_size > 0
        and args.view_batch_min_cameras > 0
        and (args.view_batch_masked_camera_count is None or args.view_batch_masked_camera_count > 0)
        and (args.max_cameras is None or args.max_cameras >= 2)
        and (args.sam_crop_batch_size is None or args.sam_crop_batch_size > 0)
        and args.frame_batch_size > 0
        and args.view_read_workers > 0
    ):
        parser.error("Invalid shard or iteration count")
    sys.path.insert(0, str(args.fitter.resolve()))
    import nvidia_core as nv
    from sam_3d_body import SAM3DBodyEstimator, build_models

    cv2.setNumThreads(2)
    model, cfg = build_models.load_sam_3d_body(
        str(args.weights / "model.ckpt"), mhr_path=str(args.weights / "assets/mhr_model.pt")
    )
    model.eval().requires_grad_(False)
    estimator = SAM3DBodyEstimator(model, cfg)
    layer = nv.MHRLayer(NeutralFace(model.head_pose, args.cache_hand_layout))
    graph_solver = None
    if args.cuda_graph_solver:
        from graph_solver import GraphSolver

        graph_solver = GraphSolver(nv, NeutralFace(model.head_pose, cache_hand_layout=True))
    detector = PersonDetector(args.person_detector)
    failures = 0
    consecutive_errors = 0
    rows = json.loads(args.manifest.read_text())[args.shard :: args.shards]
    for row in coordinated_captures(rows, args.capture_lock_dir):
        folder = args.output / row["key"]
        folder.mkdir(parents=True, exist_ok=True)
        try:
            with Capture(row, cache_rectification=args.cache_rectification) as capture:
                capture.camera_limit = args.max_cameras
                eligible = sorted(
                    (t for t, cams in capture.frames.items() if len(cams) >= 2),
                    key=lambda t: (isinstance(t, str), t),
                )
                print("CAPTURE", row["key"], len(eligible), flush=True)
                pending = pending_frames(
                    capture, eligible[: args.limit_per_capture], folder, args.iterations
                )
                run_fit = partial(
                    fit_frames,
                    capture,
                    model=model,
                    estimator=estimator,
                    nv=nv,
                    layer=layer,
                    steps=args.iterations,
                    detector=detector,
                    view_batch_size=args.view_batch_size,
                    view_batch_min_cameras=args.view_batch_min_cameras,
                    view_batch_masked_camera_count=args.view_batch_masked_camera_count,
                    graph_solver=graph_solver,
                    group_keypoint_prompts=args.group_keypoint_prompts,
                    sam_crop_batch_size=args.sam_crop_batch_size,
                    view_read_workers=args.view_read_workers,
                    rgb_seed_batch_size=args.rgb_seed_batch_size,
                )
                for frame, saved in fit_to_storage(pending, args.frame_batch_size, run_fit):
                    if saved:
                        consecutive_errors = 0
                        continue
                    print("FAILED frame", row["key"], frame, flush=True)
                    failures += 1
                    consecutive_errors += 1
                    if consecutive_errors >= 3:
                        raise RuntimeError("Three consecutive frame fitting or storage errors")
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
