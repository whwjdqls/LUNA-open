"""Read a calibrated camera's pose into ARG-Avatar's per-view tensor convention."""

import numpy as np
import torch


def camera_pose(fit, camera_id):
    """Return unbatched CPU tensors for one physical camera in an open frame NPZ."""
    if int(fit["schema_version"]) != 1 or not (fit["has_pose"] and fit["is_factorized"]):
        raise ValueError("Expected a factorized framewise MHR fit")
    rows = np.flatnonzero(fit["camera_ids"] == camera_id)
    if len(rows) == 1:
        index = rows.item()
        rotation = fit["cam_rot"][index]
        translation = fit["pred_cam_t"][index]
    elif not len(rows) and "available_world_to_camera" in fit:
        available = np.flatnonzero(fit["available_camera_ids"] == camera_id)
        if len(available) != 1:
            raise ValueError(f"Missing calibration for camera {camera_id}")
        extrinsic = fit["available_world_to_camera"][available.item()]
        rotation = extrinsic[:3, :3] @ fit["world_rot"]
        translation = extrinsic[:3, :3] @ fit["world_trans"] + extrinsic[:3, 3]
    else:
        raise ValueError(
            f"Expected one fitted observation for camera {camera_id}, found {len(rows)}"
        )
    pose = {
        key: torch.as_tensor(fit[key], dtype=torch.float32)
        for key in ("mhr_model_params", "shape", "scale", "hand")
    }
    translation = torch.as_tensor(translation, dtype=torch.float32)
    return {
        **pose,
        "face": translation.new_zeros(72),  # The multiview fit uses neutral expression.
        "pred_cam_t": translation,
        "cam_rot": torch.as_tensor(rotation, dtype=torch.float32),
        # ARG adds cam_trans to pred_cam_t. The saved pred_cam_t includes the full translation.
        "cam_trans": torch.zeros_like(translation),
        "has_pose": torch.tensor(True),
        "is_factorized": torch.tensor(1.0),
    }
