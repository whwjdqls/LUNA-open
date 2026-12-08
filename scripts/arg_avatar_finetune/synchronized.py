"""Read synchronized camera sets from the verified framewise MHR release."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import sqlite3

import numpy as np
from PIL import Image
import torch

from arg_pose import camera_pose
from captures import Capture
from xlib.dataset.collate import collate_with_pil_images
from xlib.dataset.sam3d_image_dataset import SAM3DImageDataset


def split_for_capture(dataset, key, official_split):
    if dataset == "mvh":
        return "val" if official_split == "test" else "train"
    subject = Path(key).name.split("_", 1)[0]
    digest = hashlib.sha256(f"{dataset}/{subject}".encode()).digest()
    return "val" if int.from_bytes(digest[:4], "big") % 10 == 0 else "train"


def select_cameras(cameras, max_refs, target_count, rng):
    cameras = sorted(cameras)
    if len(cameras) != len(set(cameras)) or len(cameras) < 3:
        raise ValueError(f"Expected at least three distinct cameras, got {cameras}")
    n_targets = min(target_count, 1 if len(cameras) <= 4 else len(cameras) - 2)
    shuffled = rng.sample(cameras, len(cameras))
    return shuffled[n_targets:n_targets + max_refs], shuffled[:n_targets]


class InMemoryARGImages(SAM3DImageDataset):
    """Reuse the release's RGB, mask, crop and intrinsics pipeline on decoded pixels."""

    def __init__(self):
        super().__init__(".", "", hr_image_size=(1024, 1024), use_sam3db_cache=False)

    def _load_hierarchy(self):
        self.hierarchy_inverse = {"frame": ("capture", "frame")}

    def _ensure_path_index(self):
        pass

    def _safe_load(self, img_path, msk_path):
        return self.pixels

    def _load_intrinsics_from_scene(self, pose_dir, cam_idx, height, width):
        return self.intrinsics

    def prepare(self, path, rgb, mask, intrinsics):
        self.pixels = Image.fromarray(rgb), Image.fromarray(np.uint8(mask >= 128) * 255)
        self.intrinsics = intrinsics
        try:
            return self._process_view_full("", 0, path, path, path, None)
        finally:
            del self.pixels, self.intrinsics


class SynchronizedSamples:
    def __init__(self, database, max_refs, target_count, reference_counts=None):
        self.max_refs = max_refs
        self.target_count = target_count
        self.db = sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        self.db.row_factory = sqlite3.Row
        self.groups = defaultdict(list)
        # DNA and MVH have wide rigs. Four-camera 4D-DRESS is sampled separately.
        wide_min = max(reference_counts) + target_count if reference_counts else min(14, max_refs + target_count)
        self.min_cameras = {
            "dress": 4,
            "dna": wide_min,
            "mvh": wide_min,
        }
        for row in self.db.execute("""
            SELECT c.* FROM captures c JOIN frames f ON f.capture_id=c.id
            JOIN camera_sets s ON s.id=f.camera_set_id
            WHERE s.masked_count >= CASE WHEN c.dataset='dress' THEN 4 ELSE ? END
            GROUP BY c.id ORDER BY c.key
        """, (self.min_cameras["dna"],)):
            self.groups[split_for_capture(row["dataset"], row["key"], row["split"]), row["dataset"]].append(row)
        self.processor = InMemoryARGImages()

    def sample(self, split, dataset, seed, reference_count=None, *, capture_index=None):
        rng = random.Random(seed)
        pools = self.groups[split, dataset]
        capture = rng.choice(pools) if capture_index is None else pools[capture_index]
        frames = self.db.execute("""
            SELECT f.path, f.frame, f.numeric_frame, s.masked_ids
            FROM frames f JOIN camera_sets s ON s.id=f.camera_set_id
            WHERE f.capture_id=? AND s.masked_count>=? ORDER BY f.frame
        """, (capture["id"], self.min_cameras[dataset])).fetchall()
        frame = rng.choice(frames)
        timestamp = frame["frame"] if frame["numeric_frame"] is None else frame["numeric_frame"]
        refs, targets = select_cameras(
            json.loads(frame["masked_ids"]), reference_count or self.max_refs, self.target_count, rng
        )
        if reference_count is not None and len(refs) != reference_count:
            raise ValueError(f"Requested {reference_count} reference cameras but found {len(refs)}")
        fit_path = Path(capture["selected_directory"]) / Path(frame["path"]).name
        source = json.loads(capture["source_json"])
        views, poses = [], []
        with Capture(source) as images, np.load(fit_path, allow_pickle=False) as fit:
            for camera in refs + targets:
                rgb, mask, intrinsics, extrinsics = images.pixels(timestamp, camera)
                path = f"{capture['key']}/{timestamp}/camera-{camera}"
                if mask is None or not np.any(mask >= 128):
                    raise ValueError(f"Empty foreground mask at {path}")
                pose = camera_pose(fit, camera)
                np.testing.assert_allclose(pose["cam_rot"], extrinsics[:3, :3] @ fit["world_rot"], atol=1e-5)
                np.testing.assert_allclose(
                    pose["pred_cam_t"], extrinsics[:3, :3] @ fit["world_trans"] + extrinsics[:3, 3],
                    atol=1e-5,
                )
                poses.append(pose)
                views.append(self.processor.prepare(path, rgb, mask, intrinsics))
        sample = {}
        for field in self.processor.STACK_FIELDS:
            sample[field] = torch.stack([view[field] for view in views])
        for field in self.processor.TENSOR_FIELDS:
            sample[field] = torch.tensor([view[field] for view in views], dtype=torch.float32)
        for field in ("image_paths", "raw_images", "raw_masks"):
            sample[field] = [view[field] for view in views]
        sample["masks"] = sample["masks"][:, :1]
        sample["input_view_mask"] = torch.arange(len(views)) < len(refs)
        sample["input_pose_dic"] = {key: torch.stack([pose[key] for pose in poses]) for key in poses[0]}
        report = {
            "dataset": dataset, "capture": capture["key"], "timestamp": timestamp,
            "fit_path": str(fit_path), "reference_cameras": refs, "target_cameras": targets,
        }
        return collate_with_pil_images([sample]), report
