"""Compare a sampled canonical MHR avatar with its teacher on the same camera rays."""

import argparse
import json
from pathlib import Path

from PIL import Image
import torch
from torchvision.utils import save_image

from evaluation.argavatar.eval_argavatar import render_in_raw_space
from scripts.inference import infer_argavatar as arg
from synchronized import SynchronizedSamples
from xlib.model_input_utils import slice_batch_views
from xlib.train.metrics import compute_psnr, compute_ssim

from uv_gaussian_avatar.arg_uv import unpack_attributes
from uv_gaussian_avatar.export_arg_uv import to_gpu


def uv_preview(template, attributes, path):
    dc = (.5 + .28209479177387814 * attributes[:, 10:13].float()).clamp(0, 1)
    charts = []
    offset = 0
    for chart in template["charts"]:
        height, width = chart["size"]
        x = torch.zeros(height, width, 3, dtype=torch.uint8)
        count = chart["samples"]
        x[chart["mask"]] = dc[offset:offset + count].mul(255).round().byte()
        image = Image.fromarray(x.numpy())
        image.thumbnail((192, 192))
        charts.append(image)
        offset += count
    grid = Image.new("RGB", (192 * 4, 192 * ((len(charts) + 3) // 4)))
    for i, image in enumerate(charts):
        grid.paste(image, ((i % 4) * 192, (i // 4) * 192))
    grid.save(path)


@torch.inference_mode()
def render(args):
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = torch.load(args.cache / "manifest.pt", weights_only=True, map_location="cpu")
    template = manifest["template"]
    samples = SynchronizedSamples(args.database, args.teacher_views, 2, [args.teacher_views])
    arg.set_gaussian_type("3d")
    config = arg.load_config(args.config)
    sam = arg.resolve_sam3d_cfg(config, args.config)
    model = arg.setup_model_sam3d(config, sam, torch.device("cuda")).eval().requires_grad_(False)
    for path in args.preview:
        prediction = torch.load(path, weights_only=True, map_location="cpu")
        row = torch.load(args.cache / prediction["sample"], weights_only=True, map_location="cpu")
        references = row["reference_cameras"]
        sample, metadata = samples.sample(
            "val", row["dataset"], row["seed"], len(references), capture_index=row["capture_index"]
        )
        for key in ("capture", "timestamp", "reference_cameras", "target_cameras"):
            if metadata[key] != row[key]:
                raise ValueError(f"Preview mismatch for {key}")
        sample = to_gpu(sample)
        targets = ~sample["input_view_mask"][0]
        batch = slice_batch_views(sample, targets)
        batch["image_paths"] = [sample["image_paths"][i] for i in targets.nonzero().flatten().tolist()]
        renders = []
        folder = args.output / path.stem
        folder.mkdir(exist_ok=True)
        save_image(row["images"][0].float().div(255), folder / "single-condition.png")
        for name, dense in (("teacher", row["attributes"]), ("student", prediction["attributes"])):
            uv_preview(template, dense, folder / f"{name}-uv-rgb.png")
            gs = unpack_attributes(dense.cuda(), template)
            if not all(value.isfinite().all() for value in gs.values()):
                raise FloatingPointError(f"Nonfinite canonical attributes in {path}")
            renders.append(render_in_raw_space(model, batch, gs, None, torch.device("cuda"), max_render_height=512))
        scores = []
        for camera, teacher, student in zip(row["target_cameras"], *renders, strict=True):
            gt, mask = teacher["gt_image"], teacher["gt_mask"]
            images = [result["render_result"]["body"]["image"][0].float() for result in (teacher, student)]
            save_image(torch.cat((gt, *images), dim=-1).clamp(0, 1), folder / f"camera-{camera}.jpg")
            scores.append({
                "camera": camera,
                **{
                    name: {"psnr": float(compute_psnr(im, gt, mask)), "ssim": float(compute_ssim(im, gt, mask))}
                    for name, im in zip(("teacher", "student"), images, strict=True)
                },
            })
        (folder / "renders.json").write_text(json.dumps({
            "step": prediction["step"], **metadata, "columns": ["capture", "teacher", "student"], "scores": scores,
        }, indent=2, allow_nan=False) + "\n")
        print(path.name, scores, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/ARGAvatar-Final.yaml")
    p.add_argument("--database", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--teacher-views", type=int, default=12)
    p.add_argument("preview", type=Path, nargs="+")
    render(p.parse_args())
