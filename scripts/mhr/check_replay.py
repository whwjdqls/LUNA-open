"""Replay saved ARG-Avatar camera poses and measure agreement with captured silhouettes."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from captures import Capture


def mask_from_vertices(vertices, faces, intrinsic, size):
    if (vertices[:, 2] <= 0).any():
        raise ValueError("MHR vertices are behind the camera")
    projective = vertices @ intrinsic.T
    uv = np.rint(projective[:, :2] / projective[:, 2:]).astype(np.int32)
    mask = np.zeros(size, np.uint8)
    for tri in uv[faces]:
        cv2.fillConvexPoly(mask, tri, 1)
    return mask.astype(bool)


def contour(image, mask, color):
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(image, contours, -1, color, 2, cv2.LINE_AA)


@torch.inference_mode()
def replay(rig, row, sample, faces, output, cameras=None):
    def verts(params):
        shape = torch.from_numpy(sample["shape"][None])
        vertices, _ = rig(shape, torch.from_numpy(sample[params][None]), shape.new_zeros(1, 72))
        return vertices.numpy()[0] * np.float32([0.01, -0.01, -0.01])

    local = verts("mhr_model_params")
    direct = verts("full_model_params")
    world = local @ sample["world_rot"].T + sample["world_trans"]
    world_error = np.linalg.norm(world - direct, axis=1).max()
    if world_error >= 1e-4:
        raise ValueError(f"World replay failed with {world_error} m error")
    metrics, previews = [], []
    frame = sample["frame"].item()
    with Capture(row) as capture:
        fit_index = {int(cam): i for i, cam in enumerate(sample["camera_ids"])}
        selected = list(fit_index) if cameras is None else list(cameras)
        preview_cameras = {
            selected[i]
            for i in np.linspace(0, len(selected) - 1, min(4, len(selected))).round().astype(int)
        }
        for cam in selected:
            rgb, alpha, K, E = capture.pixels(frame, cam)
            i = fit_index.get(cam)
            if i is not None:
                if not np.allclose(K, sample["K"][i]) or not np.allclose(
                    E, sample["world_to_camera"][i], atol=1e-6
                ):
                    raise ValueError(f"Source and saved camera disagree at {row['key']}/{cam}")
                camera = local @ sample["cam_rot"][i].T + sample["pred_cam_t"][i]
            else:
                camera = world @ E[:3, :3].T + E[:3, 3]
            reference = direct @ E[:3, :3].T + E[:3, 3]
            camera_error = np.linalg.norm(reference - camera, axis=1).max()
            if camera_error >= 1e-4:
                raise ValueError(f"Camera replay failed with {camera_error} m error")
            # Use the native rectified K and a documented isotropic preview scale for silhouettes.
            h, w = rgb.shape[:2]
            shrink = min(1.0, 960 / max(h, w))
            size = (round(w * shrink), round(h * shrink))
            display_K = np.diag([size[0] / w, size[1] / h, 1.0]) @ K
            prediction = mask_from_vertices(camera, faces, display_K, size[::-1])
            target = (
                None
                if alpha is None
                else cv2.resize(alpha, size, interpolation=cv2.INTER_NEAREST) >= 128
            )
            iou = precision = recall = None
            if target is not None:
                overlap = np.logical_and(target, prediction).sum()
                iou = float(overlap / max(1, np.logical_or(target, prediction).sum()))
                precision = float(overlap / max(1, prediction.sum()))
                recall = float(overlap / max(1, target.sum()))
            metrics.append(
                dict(
                    capture=row["key"],
                    frame=frame,
                    camera=int(cam),
                    mask_iou=iou,
                    precision=precision,
                    recall=recall,
                    used_in_fit=i is not None,
                    mean_sam_joint_px=float(sample["reprojection_final_px"][i])
                    if i is not None
                    else None,
                    max_world_vertex_m=float(world_error),
                    max_camera_vertex_m=float(camera_error),
                )
            )
            if cam in preview_cameras:
                img = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
                if target is not None:
                    contour(img, target, (0, 225, 245))
                contour(img, prediction, (255, 150, 30))
                foreground = prediction if target is None else (target | prediction)
                x, y, bw, bh = cv2.boundingRect(foreground.astype(np.uint8))
                # A shared aspect ratio makes front and side views comparable.
                height = max(round(bh * 1.10), round(bw * 1.10 * 1.4))
                width = round(height / 1.4)
                x0, y0 = x + bw // 2 - width // 2, y + bh // 2 - height // 2
                img = cv2.getRectSubPix(
                    img, (width, height), (x0 + (width - 1) / 2, y0 + (height - 1) / 2)
                )
                img = cv2.resize(img, (250, 350), interpolation=cv2.INTER_AREA)
                cv2.rectangle(img, (0, 0), (249, 23), (26, 26, 26), -1)
                cv2.putText(
                    img,
                    (f"cam {cam}   IoU {iou:.3f}" if iou is not None else f"cam {cam}"),
                    (7, 17),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                previews.append(img)
    if not previews:
        raise ValueError("No cameras available for replay")
    panel = np.concatenate(previews, axis=1)
    panel = cv2.copyMakeBorder(panel, 56, 0, 0, 0, cv2.BORDER_CONSTANT, value=(26, 26, 26))
    cv2.putText(
        panel,
        f"{row['key']}    frame {frame}",
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        "Captured foreground (cyan)    Fitted MHR (orange)",
        (8, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(output), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)):
        raise OSError(output)
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "fit-root", "rig", "faces", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("samples", nargs="+", help="Paths relative to fit-root, including .npz")
    p.add_argument(
        "--cameras",
        nargs="+",
        type=int,
        help="Score specific camera IDs, including held-out cameras",
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    rig = torch.jit.load(str(args.rig), map_location="cpu").eval()
    faces = np.load(args.faces, allow_pickle=False)
    rows = {r["key"]: r for r in json.loads(args.manifest.read_text())}
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = []
    for rel in args.samples:
        with np.load(args.fit_root / rel, allow_pickle=False) as sample:
            key = sample["capture"].item()
            values = replay(
                rig,
                rows[key],
                sample,
                faces,
                args.output / (rel.replace("/", "_") + ".png"),
                args.cameras,
            )
            metrics.extend(values)
            ious = [r["mask_iou"] for r in values if r["mask_iou"] is not None]
            print(rel, len(values), np.mean(ious) if ious else None, flush=True)
    with (args.output / "silhouettes.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=metrics[0].keys())
        writer.writeheader()
        writer.writerows(metrics)


if __name__ == "__main__":
    main()
