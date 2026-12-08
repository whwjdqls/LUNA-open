"""Fine-tune the released ARG-Avatar checkpoint with real synchronized cameras."""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import time

import cv2
import lpips
import torch
from torch import distributed as dist, nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torchvision.utils import save_image

from evaluation.argavatar.eval_argavatar import render_in_raw_space
from scripts.inference import infer_argavatar as arg
from synchronized import SynchronizedSamples
from xlib.model_input_utils import slice_batch_views
from xlib.train.metrics import compute_lpips_masked, compute_psnr, compute_ssim


DATASETS = ("dna", "mvh", "dress")
TRAIN_SCHEDULE = ("dna", "mvh", "dna", "mvh", "dress")


def gpu(value):
    if isinstance(value, dict):
        return {key: gpu(item) for key, item in value.items()}
    return value.cuda() if torch.is_tensor(value) else value


def checkpoint_fields(model):
    parameters = {name: value for name, value in model.named_parameters() if value.requires_grad}
    prefixes = tuple(name + "." for name in model.trainable_modules)
    buffers = {name: value for name, value in model.named_buffers() if name.startswith(prefixes)}
    return parameters, buffers


class TrainableAvatar(nn.Module):
    def __init__(self, model, max_height):
        super().__init__()
        self.avatar = model
        self.max_height = max_height
        self.perceptual = lpips.LPIPS(net="vgg").cuda().eval().requires_grad_(False)

    def forward(self, batch, preview=False):
        reference = batch["input_view_mask"][0]
        targets = ~reference
        with torch.autocast("cuda", dtype=torch.bfloat16):
            final = self.avatar.two_phase_model_forward(batch)["passes"][-1]
        target_batch = slice_batch_views(batch, targets)
        indices = targets.nonzero().flatten().tolist()
        target_batch["image_paths"] = [batch["image_paths"][index] for index in indices]
        gaussians = final["output_canonical_gs_dic"]
        offsets = final["offset_pose"]
        if offsets.shape[0] != reference.numel():
            raise ValueError("Pose offset count must match the complete sample")
        renders = render_in_raw_space(
            self.avatar, target_batch, gaussians, offsets[targets],
            batch["images"].device, max_render_height=self.max_height,
        )
        scores = defaultdict(list)
        examples = []
        for render in renders:
            body = render["render_result"]["body"]
            rgb, alpha = body["image"][0].float(), body["mask"][0].float()
            gt, mask = render["gt_image"].float(), render["gt_mask"].float()
            l1 = ((rgb - gt).abs() * mask).sum() / (3 * mask.sum()).clamp_min(1)
            perceptual = compute_lpips_masked(rgb, gt, mask, render["bg_color"], self.perceptual)
            ssim = compute_ssim(rgb, gt, mask)
            alpha_l1 = (alpha - mask).abs().mean()
            scores["loss"].append(.8 * l1 + perceptual + .2 * (1 - ssim) + .5 * alpha_l1)
            scores["rgb_l1"].append(l1.detach())
            scores["lpips"].append(perceptual.detach())
            scores["ssim"].append(ssim.detach())
            scores["alpha_l1"].append(alpha_l1.detach())
            with torch.no_grad():
                scores["psnr"].append(compute_psnr(rgb, gt, mask))
                foreground = alpha > .5
                decision = mask > .5
                scores["iou"].append((foreground & decision).sum() / (foreground | decision).sum().clamp_min(1))
            if preview:
                examples.append(torch.cat([gt, rgb.detach().clamp(0, 1)], dim=2).cpu())
        metrics = {name: torch.stack(values).mean() for name, values in scores.items()}
        loss = metrics.pop("loss")
        return loss, metrics, examples


def write_row(output, name, row):
    with (output / f"{name}.jsonl").open("a") as stream:
        print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    print(name, json.dumps(row, allow_nan=False), flush=True)


def validation_subset(batch, count):
    reference = batch["input_view_mask"][0]
    keep = ~reference
    keep[reference.nonzero().flatten()[:count]] = True
    subset = slice_batch_views(batch, keep)
    subset["input_view_mask"] = batch["input_view_mask"][:, keep]
    subset["image_paths"] = [batch["image_paths"][i] for i in keep.nonzero().flatten().tolist()]
    return subset


@torch.no_grad()
def validate(module, samples, params, step):
    module.eval()
    for dataset in DATASETS:
        counts = (3,) if dataset == "dress" and params.reference_counts else params.reference_counts
        for index in range(params.validation_captures):
            batch, metadata = samples.sample(
                "val", dataset, params.seed + 100_000_000 + index, max(counts) if counts else None
            )
            batch = gpu(batch)
            for count in counts or (len(metadata["reference_cameras"]),):
                selected = validation_subset(batch, count)
                loss, metrics, images = module(selected, preview=index == 0)
                row = {
                    **metadata, "reference_cameras": metadata["reference_cameras"][:count],
                    "step": step, "loss": float(loss), **{name: float(v) for name, v in metrics.items()},
                }
                write_row(params.output, "validation", row)
                if images:
                    suffix = f"{dataset}-{count:02d}refs" if counts else dataset
                    save_image(images[0], params.output / f"validation-{step:05d}-{suffix}.jpg")
                    if step == 0:
                        refs = selected["images"][0, selected["input_view_mask"][0]]
                        crops = F.interpolate(refs, (192, 192), mode="bilinear", align_corners=False)
                        save_image(crops, params.output / f"references-{suffix}.jpg", nrow=4)
    module.avatar.setup_avatar_training()


def train_selection(sample_index, dataset_override, counts):
    cycle, offset = divmod(sample_index, len(TRAIN_SCHEDULE))
    dataset = dataset_override or TRAIN_SCHEDULE[offset]
    if not counts:
        return dataset, None
    if dataset == "dress":
        return dataset, 3
    occurrence = sample_index if dataset_override else (
        cycle * TRAIN_SCHEDULE.count(dataset) + TRAIN_SCHEDULE[:offset].count(dataset)
    )
    # Offset MVH so the two wide-rig datasets can cover different widths in one update.
    phase = len(counts) // 2 if not dataset_override and dataset == "mvh" else 0
    return dataset, counts[(occurrence + phase) % len(counts)]


def main(params):
    if params.max_refs < 2 or params.held_out < 1 or params.steps < 1 or params.interval < 1:
        raise ValueError("Specify at least two references, one held-out camera, and positive step and interval counts")
    if params.reference_counts and (
        sorted(set(params.reference_counts)) != params.reference_counts
        or min(params.reference_counts) < 2
        or max(params.reference_counts) > params.max_refs
    ):
        raise ValueError("Reference counts must be unique, increasing, and between 2 and --max-refs")
    rank = int(os.environ.get("RANK", "0"))
    workers = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(0)
    if workers > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", 0))
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(params.seed)
    samples = SynchronizedSamples(params.database, params.max_refs, params.held_out, params.reference_counts)
    sampling = [str(params.database.resolve()), params.max_refs, params.held_out, params.seed, workers]
    if params.reference_counts:
        sampling.append(params.reference_counts)
    if rank == 0:
        params.output.mkdir(parents=True, exist_ok=True)
        print("Eligible captures", {str(key): len(captures) for key, captures in samples.groups.items()}, flush=True)
    arg.set_gaussian_type("3d")
    config = arg.load_config(params.config)
    sam_cfg = arg.resolve_sam3d_cfg(config, params.config)
    avatar = arg.setup_model_sam3d(config, sam_cfg, torch.device("cuda", 0))
    avatar.return_intermediate_results = False
    module = TrainableAvatar(avatar, params.render_height)
    trainable, buffers = checkpoint_fields(avatar)
    if not trainable:
        raise RuntimeError("ARG setup did not enable trainable avatar parameters")
    optimizer = torch.optim.AdamW(trainable.values(), lr=params.lr, weight_decay=1e-4)
    start = 0
    torch.manual_seed(params.seed + rank)
    if params.resume:
        state = torch.load(params.resume, weights_only=True, map_location="cpu")
        if state["trainable"].keys() != trainable.keys() or state["buffers"].keys() != buffers.keys():
            raise ValueError("Checkpoint trainable state is incompatible")
        if state["sampling"] != sampling:
            raise ValueError("Checkpoint sampling configuration is incompatible")
        with torch.no_grad():
            for name, tensor in (trainable | buffers).items():
                tensor.copy_((state["trainable"] | state["buffers"])[name])
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        torch.set_rng_state(state["rng_cpu"][rank])
        torch.cuda.set_rng_state(state["rng_cuda"][rank])
    network = module
    if workers > 1:
        network = DistributedDataParallel(module, device_ids=[0], find_unused_parameters=True, broadcast_buffers=False)
    if rank == 0:
        print("Trainable parameters", sum(p.numel() for p in trainable.values()), flush=True)
        if params.validation_captures and start == 0:
            validate(module, samples, params, 0)
    if workers > 1:
        dist.barrier()
    for step in range(start + 1, params.steps + 1):
        sample_index = (step - 1) * workers + rank
        dataset, refs = train_selection(sample_index, params.dataset, params.reference_counts)
        tick = time.monotonic()
        batch, metadata = samples.sample("train", dataset, params.seed + sample_index, refs)
        loaded = time.monotonic()
        batch = gpu(batch)
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        loss, metrics, _ = network(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step} on rank {rank}, {metadata}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable.values(), 1., error_if_nonfinite=True)
        if norm <= 0:
            raise FloatingPointError(f"Zero gradient at step {step}")
        warmup = min(step / max(params.warmup, 1), 1.0)
        progress = max(step - params.warmup, 0) / max(params.steps - params.warmup, 1)
        lr = params.lr * warmup * (.1 + .9 * .5 * (1 + math.cos(math.pi * progress)))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.step()
        torch.cuda.synchronize()
        row = {
            **metadata, "step": step, "rank": rank, "lr": lr, "loss": float(loss.detach()),
            **{name: float(v) for name, v in metrics.items()}, "grad_norm": float(norm),
            "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
            "load_seconds": loaded - tick, "step_seconds": time.monotonic() - tick,
        }
        write_row(params.output, f"train-rank{rank}", row)
        del batch, loss, metrics
        if step % params.interval == 0 or step == params.steps:
            local_rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
            states = [local_rng]
            if workers > 1:
                states = [None] * workers
                dist.all_gather_object(states, local_rng)
            if rank == 0:
                path = params.output / f"checkpoint-{step:05d}.pt"
                temporary = path.with_suffix(".tmp")
                torch.save({
                    "step": step, "trainable": trainable, "buffers": buffers, "optimizer": optimizer.state_dict(),
                    "rng_cpu": [state[0] for state in states], "rng_cuda": [state[1] for state in states],
                    "sampling": sampling,
                }, temporary)
                temporary.replace(path)
                if params.validation_captures:
                    validate(module, samples, params, step)
            if workers > 1:
                dist.barrier()
    if workers > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", default="configs/ARGAvatar-Final.yaml")
    parser.add_argument("--max-refs", type=int, default=16)
    parser.add_argument("--reference-counts", type=int, nargs="+", help="Cycle these counts on wide rigs and use 3 on 4D-DRESS")
    parser.add_argument("--held-out", type=int, default=2)
    parser.add_argument("--render-height", type=int, default=720)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--interval", type=int, default=250)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--validation-captures", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--resume", type=Path)
    main(parser.parse_args())
