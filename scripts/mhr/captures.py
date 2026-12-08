"""Read synchronized, calibrated original views. Frame IDs retain their source numbering."""

import json
import pickle
from collections import defaultdict
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import cv2
import h5py
import numpy as np


def id_map(keys):
    mapping = {}
    for key in keys:
        if str(key).isdigit():
            number = int(key)
            if number in mapping:
                raise ValueError(f"Duplicate numeric ID {key}")
            mapping[number] = key
    return mapping


def decode(buffer, color):
    image = cv2.imdecode(np.frombuffer(buffer, np.uint8), color)
    if image is None:
        raise ValueError("Undecodable capture image")
    return image


class Capture(ExitStack):
    def __init__(self, row, *, cache_rectification=False):
        super().__init__()
        self.row = row
        self.kind = row["kind"]
        self.root = Path(row.get("path", "."))
        self.camera_limit = None
        self.calibration = {}
        self.cache_rectification = cache_rectification
        if cache_rectification:
            calibration = self.calibration

            @lru_cache(maxsize=8)
            def maps(camera, width, height):
                K, _, distortion = calibration[camera]
                K = np.asarray(K, np.float64)
                return cv2.initUndistortRectifyMap(
                    K, distortion, None, K, (width, height), cv2.CV_16SC2
                )

            self.rectification_maps = maps
            self.callback(maps.cache_clear)
        self.frames = defaultdict(dict)

    def __enter__(self):
        super().__enter__()
        try:
            getattr(self, "open_" + self.kind)()
        except BaseException:
            self.close()
            raise
        return self

    def open_union(self):
        # Alternate exports of one take can contain different cameras or timestamps.
        self.children = []
        for source in self.row["sources"]:
            child = self.enter_context(
                Capture(
                    dict(key=self.row["key"], **source),
                    cache_rectification=self.cache_rectification,
                )
            )
            self.children.append(child)
            for frame, observations in child.frames.items():
                for camera in observations:
                    existing = self.frames[frame].get(camera)
                    if existing is None or (
                        child.has_mask(frame, camera) and not existing.has_mask(frame, camera)
                    ):
                        self.frames[frame][camera] = child

    def extrinsic(self, frame, camera):
        if self.kind == "union":
            return self.frames[frame][camera].extrinsic(frame, camera)
        return np.asarray(self.calibration[camera][1], dtype=np.float64)[:3]

    def selected_cameras(self, frame):
        cameras = sorted(self.frames[frame])
        if self.camera_limit is None or len(cameras) <= self.camera_limit:
            return cameras
        extrinsics = np.stack([self.extrinsic(frame, camera) for camera in cameras])
        centers = -np.einsum("nji,nj->ni", extrinsics[:, :, :3], extrinsics[:, :, 3])
        # Project the calibrated camera centers onto the rig's principal plane.
        # Choose equally spaced azimuths starting at the lowest camera ID.
        centers -= centers.mean(0)
        _, singular, axes = np.linalg.svd(centers, full_matrices=False)
        if singular[1] < 1e-8:
            raise ValueError("Camera rig has no identifiable azimuth plane")
        projected = centers @ axes[:2].T
        angles = np.arctan2(projected[:, 1], projected[:, 0])
        targets = angles[0] + np.arange(self.camera_limit) * (2 * np.pi / self.camera_limit)
        # Joint assignment also handles rigs with several elevation rings.
        from scipy.optimize import linear_sum_assignment

        distances = np.abs(np.angle(np.exp(1j * (targets[:, None] - angles))))
        _, chosen = linear_sum_assignment(distances)
        return sorted(cameras[i] for i in chosen)

    def has_mask(self, frame, camera):
        observation = self.frames[frame][camera]
        if self.kind == "union":
            return observation.has_mask(frame, camera)
        return observation[1] is not None

    def open_mvh(self):
        for calibration in sorted(self.root.glob("cameras/cam_*/camera.npz")):
            name = calibration.parent.name
            camera = int(name.split("_")[-1])
            with np.load(calibration) as c:
                self.calibration[camera] = c["intrinsic"], c["extrinsic"], None
            masks = {p.stem: p for p in (self.root / "masks" / name).glob("*.png")}
            for image in (self.root / "images" / name).glob("*.jpg"):
                mask = masks.get(image.stem)
                frame = int(image.stem) if image.stem.isdecimal() else image.stem
                self.frames[frame][camera] = image, mask

    def open_dress(self):
        with (self.root / "cameras.pkl").open("rb") as file:
            cameras = pickle.load(file)
        for name, c in cameras.items():
            camera = int(name)
            self.calibration[camera] = c["intrinsics"], c["extrinsics"], None
            for image in (self.root / name / "images").glob("capture-f*.png"):
                stem = image.stem.split("-f")[-1]
                mask = self.root / name / "masks" / ("mask-f" + stem + ".png")
                self.frames[int(stem)][camera] = image, mask if mask.is_file() else None

    def open_dress_zip(self):
        self.archive = self.enter_context(ZipFile(self.root))
        entries = set(self.archive.namelist())
        cameras = json.loads(self.archive.read("cameras.json"))
        for name, c in cameras.items():
            self.calibration[int(name)] = c["K"], c["w2c"], None
        for item in entries:
            if "/images/" in item:
                cam, _, filename = item.split("/")
                mask = item.replace("/images/", "/masks/")
                if int(cam) in self.calibration:
                    self.frames[int(Path(filename).stem)][int(cam)] = (
                        item,
                        mask if mask in entries else None,
                    )

    def open_dna(self):
        self.rgb = self.enter_context(h5py.File(self.root, "r"))
        self.ann = self.enter_context(h5py.File(self.row["annotations"], "r"))
        calibration_group = self.ann["Camera_Parameter"]
        calibrations = id_map(calibration_group)
        packed_masks = defaultdict(dict)
        if self.row.get("mask_pack"):
            self.archive = self.enter_context(ZipFile(self.row["mask_pack"]))
            self.crops = json.loads(self.archive.read("bbox_orig.json"))
            for item in self.archive.namelist():
                if item.endswith(".png"):
                    camera, filename = item.split("/")
                    packed_masks[int(camera)][int(Path(filename).stem)] = item
        mask_group = self.ann.get("Mask", {})
        masks = id_map(mask_group)
        for group in ("Camera_5mp", "Camera_12mp"):
            camera_group = self.rgb.get(group, {})
            for cam, name in id_map(camera_group).items():
                if cam not in calibrations:
                    continue
                if (group == "Camera_12mp") != (cam >= 48):
                    raise ValueError(f"Ambiguous global camera ID {group}/{name}")
                cg = calibration_group[calibrations[cam]]
                self.calibration[cam] = (
                    cg["K"][()],
                    np.linalg.inv(cg["RT"][()]),
                    cg["D"][()].ravel(),
                )
                colors = camera_group[name]["color"]
                color_prefix = colors.name + "/"
                routes = dict(packed_masks.get(cam, {}))
                if cam in masks:
                    mattes = mask_group[masks[cam]]["mask"]
                    mask_prefix = mattes.name + "/"
                    routes.update((f, mask_prefix + k) for f, k in id_map(mattes).items())
                for frame, image_key in id_map(colors).items():
                    self.frames[frame][cam] = color_prefix + image_key, routes.get(frame)

    def pixels(self, frame, camera):
        """Return source RGB, matte and calibrated cameras on the same rectified canvas."""
        if self.kind == "union":
            return self.frames[frame][camera].pixels(frame, camera)
        image, mask = self.frames[frame][camera]
        if self.kind == "dna":
            image = decode(self.rgb[image][()], cv2.IMREAD_COLOR)
            if mask is not None and mask.startswith("/"):
                mask = decode(self.ann[mask][()], cv2.IMREAD_GRAYSCALE)
            elif mask is not None:
                cropped = decode(self.archive.read(mask), cv2.IMREAD_GRAYSCALE)
                x0, y0, x1, y1 = self.crops[f"{camera:02d}"]["bbox"]
                mask = np.zeros(image.shape[:2], dtype=np.uint8)
                mask[y0 : y1 + 1, x0 : x1 + 1] = cropped
        elif self.kind == "dress_zip":
            image = decode(self.archive.read(image), cv2.IMREAD_COLOR)
            if mask is not None:
                mask = decode(self.archive.read(mask), cv2.IMREAD_GRAYSCALE)
        else:
            image = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if mask is not None:
                mask = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise ValueError("Undecodable foreground mask")
        if image is None or (mask is not None and image.shape[:2] != mask.shape):
            raise ValueError(f"Invalid input for {self.row['key']}/{frame}/{camera}")
        K, extrinsics, distortion = self.calibration[camera]
        K = np.asarray(K, np.float64)
        E = np.eye(4)
        E[:3] = np.asarray(extrinsics)[:3]
        if not np.isfinite(K).all() or not np.allclose(
            E[:3, :3].T @ E[:3, :3], np.eye(3), atol=1e-4
        ):
            raise ValueError("Invalid camera calibration")
        if distortion is not None and np.any(distortion):
            h, w = image.shape[:2]
            if self.cache_rectification:
                x, y = self.rectification_maps(camera, w, h)
            else:
                x, y = cv2.initUndistortRectifyMap(K, distortion, None, K, (w, h), cv2.CV_16SC2)
            image = cv2.remap(image, x, y, cv2.INTER_LINEAR)
            if mask is not None:
                mask = cv2.remap(mask, x, y, cv2.INTER_NEAREST)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), mask, K, E

    def view(self, frame, camera, world_vertices=None):
        image, mask, K, E = self.pixels(frame, camera)
        if mask is None:
            if world_vertices is None:
                raise ValueError(f"Missing person box for {frame}/{camera}")
            box = projected_box(world_vertices, K, E, image.shape[:2])
            if box is None:
                return None
            return image, box, K, E
        box = cv2.boundingRect((mask >= 128).astype(np.uint8))
        x, y, w, h = box
        if min(w, h) < 2:
            return None
        return image, np.float32([[x, y, x + w, y + h]]), K, E


def projected_box(world_vertices, intrinsic, extrinsic, image_size):
    """A padded SAM prompt on an additional calibrated view of the same timestamp."""
    camera = world_vertices @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    if not np.isfinite(camera).all() or (camera[:, 2] <= 0).any():
        return None
    projected = camera @ intrinsic.T
    xy = projected[:, :2] / projected[:, 2:]
    low, high = xy.min(0), xy.max(0)
    margin = 0.125 * (high - low)
    low = np.maximum(0.0, low - margin)
    high = np.minimum(image_size[::-1], high + margin)
    if (high - low).min() < 2:
        return None
    return np.asarray([[*low, *high]], dtype=np.float32)
