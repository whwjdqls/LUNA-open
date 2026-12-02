"""Batch SAM body and hand crops while keeping keypoint refinement independent per image."""

from collections import defaultdict
from itertools import chain

import numpy as np
import torch
from sam_3d_body.data.utils.prepare_batch import prepare_batch
from sam_3d_body.utils import recursive_to

# Public estimator names and their corresponding fields in the full MHR forward output.
SAM_FIELDS = {
    "pred_vertices": "pred_vertices",
    "pred_cam_t": "pred_cam_t",
    "pred_keypoints_3d": "pred_keypoints_3d",
    "pred_keypoints_2d": "pred_keypoints_2d",
    "global_rot": "global_rot",
    "body_pose_params": "body_pose",
    "hand_pose_params": "hand",
    "scale_params": "scale",
    "shape_params": "shape",
}


def _select_camera(output, index, count):
    if isinstance(output, dict):
        return {k: _select_camera(value, index, count) for k, value in output.items()}
    if output is None or isinstance(output, np.ndarray):
        # The rig's triangle-index array is shared across cameras.
        return output
    if torch.is_tensor(output) and output.shape[0] == count:
        return output[index : index + 1]
    raise ValueError(
        f"Unexpected SAM batch output {type(output)} with shape {getattr(output, 'shape', None)}"
    )


def _forward_crops(model, inputs, branch):
    # Each physical camera is a batch entry with one person and one intrinsic matrix.
    merged = {
        key: torch.cat([row[key] for row in inputs], dim=0)
        if torch.is_tensor(inputs[0][key])
        else list(chain.from_iterable(row[key] for row in inputs))
        for key in inputs[0]
    }
    model._initialize_batch(merged)
    output = model.forward_step(merged, decoder_type=branch)
    if branch == "body":
        for i, row in enumerate(inputs):
            row["ray_cond"] = merged["ray_cond"][i : i + 1]
    return [_select_camera(output, i, len(inputs)) for i in range(len(inputs))]


class _SingleCameraPasses:
    """Supply evaluated crops to the original one-person full-body inference routine."""

    def __init__(self, model, body, left, right):
        self.model = model
        self.passes = iter((("body", body), ("hand", left), ("hand", right)))

    def __getattr__(self, key):
        return getattr(self.model, key)

    def forward_step(self, batch, decoder_type):
        branch, output = next(self.passes)
        if branch != decoder_type or batch["img"].shape[:2] != (1, 1):
            raise ValueError("Unexpected SAM single-person crop order or shape")
        return output

    def run_keypoint_prompt(self, *args):
        self.model.hand_batch_idx = []
        self.model.body_batch_idx = [0]
        return self.model.run_keypoint_prompt(*args)


class _PromptRequest(Exception):
    """Return control at the released model's per-camera prompt decoder call."""


class _GroupedCameraPasses(_SingleCameraPasses):
    def __init__(self, model, body, left, right, refinement):
        super().__init__(model, body, left, right)
        self.refinement = refinement

    def run_keypoint_prompt(self, batch, output, keypoints):
        if self.refinement is None:
            raise _PromptRequest(batch, output, keypoints)
        expected, refined = self.refinement
        if not torch.equal(keypoints, expected):
            return super().run_keypoint_prompt(batch, output, keypoints)
        output["mhr"] = refined
        return output, keypoints


def _refine_prompts(model, requests):
    """Combine independent decoder inputs with equal numbers of valid prompt tokens."""
    indices, batches, outputs, keypoints = zip(*requests, strict=True)
    count = len(indices)
    if count == 1:
        batch = batches[0]
        output = dict(outputs[0])  # Keep the original body prediction for its wrist gate.
    else:
        batch = {
            key: torch.cat([row[key] for row in batches])
            for key, value in batches[0].items()
            if torch.is_tensor(value)
        }
        fields = ("pred_pose_raw", "shape", "scale", "hand", "face", "pred_cam")
        output = {
            "mhr": {
                key: torch.cat([row["mhr"][key] for row in outputs])
                for key in fields
                if key in outputs[0]["mhr"]
            }
        }
        for key in ("image_embeddings", "condition_info"):
            output[key] = (
                torch.cat([row[key] for row in outputs]) if outputs[0][key] is not None else None
            )
    model._initialize_batch(batch)
    model.hand_batch_idx = []
    model.body_batch_idx = list(range(count))
    updated, _ = model.run_keypoint_prompt(batch, output, torch.cat(keypoints))
    return [
        (index, (prompt, _select_camera(updated["mhr"], j, count)))
        for j, (index, prompt) in enumerate(zip(indices, keypoints, strict=True))
    ]


def _grouped_poses(model, count, finish_camera):
    poses = [None] * count
    groups = defaultdict(list)
    for index in range(count):
        try:
            poses[index] = finish_camera(index)
        except _PromptRequest as request:
            batch, output, keypoints = request.args
            groups[keypoints.shape[1]].append((index, batch, output, keypoints))
    for requests in groups.values():
        for index, refinement in _refine_prompts(model, requests):
            poses[index] = finish_camera(index, refinement)
    return poses


@torch.no_grad()
def estimate_views(estimator, views, *, group_keypoint_prompts=False):
    if len(views) == 1:
        rgb, box, K, _ = views[0]
        (prediction,) = estimator.process_one_image(
            rgb,
            bboxes=box,
            cam_int=torch.as_tensor(K, device="cuda", dtype=torch.float32)[None],
            inference_type="full",
        )
        return [prediction]

    model = estimator.model

    def prepare(rgb, box, K, transform):
        sample = prepare_batch(rgb, transform, box, cam_int=torch.as_tensor(K)[None])
        return recursive_to(sample, "cuda")

    bodies = [prepare(rgb, box, K, estimator.transform) for rgb, box, K, _ in views]
    body_results = _forward_crops(model, bodies, "body")
    hands = []
    for (rgb, _, K, _), batch, body in zip(views, bodies, body_results):
        left, right = model._get_hand_box(body, batch)
        flipped = left.copy()
        flipped[:, [0, 2]] = rgb.shape[1] - left[:, [2, 0]] - 1
        hands.extend(
            (
                prepare(rgb[:, ::-1], flipped, K, estimator.transform_hand),
                prepare(rgb, right, K, estimator.transform_hand),
            )
        )
    hand_results = _forward_crops(model, hands, "hand")

    def finish_camera(i, refinement=None):
        rgb, batch, body = views[i][0], bodies[i], body_results[i]
        model._initialize_batch(batch)
        passes = (model, body, hand_results[2 * i], hand_results[2 * i + 1])
        cached = (
            _GroupedCameraPasses(*passes, refinement)
            if group_keypoint_prompts
            else _SingleCameraPasses(*passes)
        )
        # The released single-camera routine retains its wrist validity decisions,
        # inverse kinematics and reprojection. Its hand unflip always reads the
        # original right-hand channels, including when replaying the gate.
        pose, *_ = type(model).run_inference(
            cached,
            rgb,
            batch,
            inference_type="full",
            transform_hand=estimator.transform_hand,
            thresh_wrist_angle=estimator.thresh_wrist_angle,
        )
        return pose

    poses = (
        _grouped_poses(model, len(views), finish_camera)
        if group_keypoint_prompts
        else [finish_camera(i) for i in range(len(views))]
    )
    return [{name: pose["mhr"][field][0] for name, field in SAM_FIELDS.items()} for pose in poses]
