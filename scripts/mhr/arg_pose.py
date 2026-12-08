"""Read a calibrated camera's pose into ARG-Avatar's per-view tensor convention."""

import gzip
import json
from pathlib import Path

import numpy as np
import torch


class FramewiseFitStore:
    """Resolve saved poses using the verified capture choices at dataset construction."""

    def __init__(self, root, *, use_preferred=True):
        self.root = Path(root)
        self.capture_dirs = {}
        manifest = self.root / "_provenance" / "preferred-captures.json"
        if use_preferred and manifest.is_file():
            config = json.loads(manifest.read_text())
            if config["version"] != 1:
                raise ValueError(f"Unknown MHR capture manifest version in {manifest}")
            self.capture_dirs = {
                key: self.root / spec["directory"] for key, spec in config["captures"].items()
            }

    def capture_path(self, capture):
        """Return the directory that supplies this dataset's capture."""
        capture = Path(capture)
        return self.capture_dirs.get(capture.as_posix(), self.root / capture)

    def path(self, frame):
        """Resolve a frame relative to the fit root, or use an explicitly supplied absolute path."""
        frame = Path(frame)
        if frame.is_absolute():
            return frame
        return self.capture_path(frame.parent) / frame.name

    def verified_frames(self, index_path="verified-fits.jsonl.gz"):
        """Read a verified frame index relative to _provenance, resolving selected fits."""
        with gzip.open(self.root / "_provenance" / index_path, "rt") as index:
            for line in index:
                row = json.loads(line)
                frame = Path(row["path"])
                if frame.parent.as_posix() in self.capture_dirs:
                    with np.load(self.path(frame), allow_pickle=False) as fit:
                        used = fit["camera_ids"].tolist()
                        available = set(fit["available_camera_ids"].tolist())
                        selected = set(fit["selected_camera_ids"].tolist()) if "selected_camera_ids" in fit else available
                        row["camera_ids"] = used
                        for field, value in (
                            ("unused_camera_ids", sorted(available.difference(used))),
                            ("intentionally_unselected_camera_ids", sorted(available - selected)),
                            ("group_keypoint_prompts", bool(fit.get("group_keypoint_prompts", False))),
                        ):
                            if value:
                                row[field] = value
                            else:
                                row.pop(field, None)
                yield row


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
