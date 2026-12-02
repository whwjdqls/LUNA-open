"""Batch SAM body and hand crops while keeping keypoint refinement independent per image."""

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


@torch.no_grad()
def estimate_views(estimator, views):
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
    predictions = []
    for i, ((rgb, _, _, _), batch, body) in enumerate(zip(views, bodies, body_results)):
        model._initialize_batch(batch)
        cached = _SingleCameraPasses(model, body, hand_results[2 * i], hand_results[2 * i + 1])
        # The stock routine filters invalid wrist prompts differently for one person
        # and a batch. Retain its original single-image decisions, IK and reprojection.
        pose, *_ = type(model).run_inference(
            cached,
            rgb,
            batch,
            inference_type="full",
            transform_hand=estimator.transform_hand,
            thresh_wrist_angle=estimator.thresh_wrist_angle,
        )
        predictions.append({name: pose["mhr"][field][0] for name, field in SAM_FIELDS.items()})
    return predictions
