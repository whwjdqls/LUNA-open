"""Single-photo Wan rectified flow on fixed ARG-Avatar canonical Gaussian targets."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .arg_uv import ArgUVLayout, CHANNELS, gaussian_flow_skip
from .uv_flow import FlowNetwork, sample, wan_schedule


def load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def atomic_save(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def prepare(cache, train_per_dataset, val_per_dataset):
    """Verify all export shards, then fit attribute statistics on train pixels only."""
    torch.set_num_threads(6)
    layouts = sorted(cache.glob("layout-*.pt"))
    if len(layouts) != 4:
        raise ValueError(f"Expected four teacher layouts, found {len(layouts)}")
    template = load(layouts[0])
    for path in layouts[1:]:
        other = load(path)
        for key, value in template.items():
            if key == "charts":
                assert len(value) == len(other[key])
                for chart, alternate in zip(value, other[key], strict=True):
                    assert all(torch.equal(v, alternate[k]) if torch.is_tensor(v) else v == alternate[k]
                               for k, v in chart.items()), (path, key)
            else:
                assert torch.equal(value, other[key]) if torch.is_tensor(value) else value == other[key], (path, key)
    teacher = template["teacher_sha256"]
    sums = torch.zeros(CHANNELS, dtype=torch.float64)
    squares = torch.zeros_like(sums)
    pixels = 0
    paths = {"train": [], "val": []}
    for split, limit in (("train", train_per_dataset), ("val", val_per_dataset)):
        for dataset in ("dna", "mvh", "dress"):
            selection = sorted((cache / split / dataset).glob("*.pt"))
            if len(selection) != limit:
                raise ValueError(f"Incomplete {split}/{dataset} cache: {len(selection)}/{limit}")
            captures = set()
            for path in selection:
                row = load(path)
                attributes = row["attributes"]
                if (row["teacher_sha256"] != teacher or attributes.shape != (template["gaussian_count"], CHANNELS)
                        or row["capture"] in captures or row["split"] != split or row["dataset"] != dataset):
                    raise ValueError(f"Invalid teacher sample at {path}")
                captures.add(row["capture"])
                paths[split].append(str(path.relative_to(cache)))
                if split == "train":
                    x = attributes.double()
                    if not x.isfinite().all():
                        raise FloatingPointError(path)
                    sums += x.sum(0)
                    squares += x.square().sum(0)
                    pixels += len(x)
            print(f"Verified {split}/{dataset}: {len(selection)} distinct captures", flush=True)
    mean = sums / pixels
    std = (squares / pixels - mean.square()).clamp_min(1e-6).sqrt()
    atomic_save({
        "template": template, "mean": mean.float(), "std": std.float(), "pixels": pixels, "samples": paths,
    }, cache / "manifest.pt")
    print(f"Published {len(paths['train'])} training / {len(paths['val'])} validation teacher targets", flush=True)


def write_line(path, row):
    line = json.dumps(row, allow_nan=False)
    with path.open("a") as stream:
        print(line, file=stream)
    return line


@torch.no_grad()
def preview(model, layout, stats, params, step, valid):
    model.eval()
    mean, std = stats["mean"].cuda(), stats["std"].cuda()
    for dataset in ("dna", "mvh", "dress"):
        relative = next(p for p in stats["samples"]["val"] if p.startswith(f"val/{dataset}/"))
        row = load(params.cache / relative)
        image = row["images"][0].cuda().float().div(255)
        encoded = model.encoder.encode_image(image)[None]
        state = sample(
            model, params.wan_source, encoded, layout.num_tokens, params.seed + 331,
            steps=params.inference_steps, channels=layout.width, valid=valid, velocity_skip=gaussian_flow_skip,
        )
        decoded = (layout.unpack(state[0]) * std + mean).cpu()
        truth = row["attributes"].float()
        metrics = {
            "step": step, "dataset": dataset, "capture": row["capture"], "timestamp": row["timestamp"],
            "input_camera": row["student_cameras"][0], "teacher_cameras": row["reference_cameras"],
            "inference_steps": params.inference_steps, "normalized_uv_mse": float(((decoded - truth) / std.cpu()).square().mean()),
            "offset_mae_m": float((decoded[:, :3] - truth[:, :3]).abs().mean()),
            "log_scale_mae": float((decoded[:, 7:10] - truth[:, 7:10]).abs().mean()),
            "sh_mae": float((decoded[:, 10:] - truth[:, 10:]).abs().mean()),
        }
        atomic_save({"attributes": decoded, "sample": relative, **metrics}, params.output / f"preview-{step:06d}-{dataset}.pt")
        print(write_line(params.output / "validation.jsonl", metrics), flush=True)
    model.train()


def train(params):
    if min(params.steps, params.batch, params.save_every, params.inference_steps, params.rank) < 1:
        raise ValueError("Steps, batches, intervals, and LoRA rank must be positive")
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(0)
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", 0))
    params.output.mkdir(parents=True, exist_ok=True)
    manifest = params.cache / "manifest.pt"
    with manifest.open("rb") as stream:
        manifest_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    stats = load(manifest)
    layout = ArgUVLayout(stats["template"])
    layout.indices = layout.indices.cuda()
    valid = layout.validity("cuda")
    mean, std = stats["mean"].cuda(), stats["std"].cuda()
    paths = stats["samples"]["train"]
    if len(paths) < params.batch * world:
        raise ValueError("Training needs a distinct cached target for each sample in an update")
    torch.manual_seed(params.seed)
    params.variant = "lora"
    model = FlowNetwork(params, layout, channels=layout.width).cuda().train()
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    model_config = {
        "world": world, "batch": params.batch, "lora_rank": params.rank,
        "tokens": layout.num_tokens, "channels": layout.width, "gaussians": len(layout.indices),
        "teacher_sha256": stats["template"]["teacher_sha256"], "cache_manifest_sha256": manifest_hash,
        "samples": len(paths), "steps": params.steps, "learning_rate": params.lr, "warmup": params.warmup,
        "seed": params.seed, "trainable": sum(p.numel() for p in trainable.values()),
        "velocity_parameterization": "Gaussian linear skip plus learned residual",
    }
    optimizer = torch.optim.AdamW(trainable.values(), lr=params.lr, betas=(.9, .95), weight_decay=.0005, fused=True)
    start = 0
    if params.resume:
        state = load(params.resume)
        if state["config"] != model_config or trainable.keys() != state["trainable"].keys():
            raise ValueError("Checkpoint and current ARG diffusion configuration differ")
        with torch.no_grad():
            for name, p in trainable.items():
                p.copy_(state["trainable"][name])
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
    model_ddp = (DistributedDataParallel(model, device_ids=[0], broadcast_buffers=False,
                                         gradient_as_bucket_view=True) if world > 1 else model)
    if rank == 0:
        (params.output / "model.json").write_text(json.dumps(model_config, indent=2) + "\n")
        print(json.dumps(model_config), flush=True)
    schedule = wan_schedule(params.wan_source, 1000)
    sigmas, times = schedule.sigmas.cuda(), schedule.timesteps.cuda()
    stop = params.stop_after or params.steps
    if not start < stop <= params.steps:
        raise ValueError("Stop must follow the restored step and stay within the training schedule")
    for step in range(start + 1, stop + 1):
        tick = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        chooser = random.Random(params.seed + step)
        selected = chooser.sample(paths, params.batch * world)[rank * params.batch:(rank + 1) * params.batch]
        clean, images = [], []
        for path in selected:
            row = load(params.cache / path)
            index = chooser.randrange(len(row["images"]))
            image = row["images"][index].cuda().float().div(255)
            images.append(model.encoder.encode_image(image))
            clean.append((row["attributes"].cuda().float() - mean) / std)
        clean = layout.pack(torch.stack(clean))
        encoded = torch.stack(images)
        generator = torch.Generator(device="cuda").manual_seed(params.seed + step * 100003 + rank)
        idx = torch.randint(1000, (params.batch,), device="cuda", generator=generator)
        sigma = sigmas[idx, None, None]
        noise = torch.randn(clean.shape, device="cuda", generator=generator) * valid
        noisy = (1 - sigma) * clean + sigma * noise
        optimizer.zero_grad(set_to_none=True)
        velocity = model_ddp(noisy, encoded, times[idx]) + gaussian_flow_skip(noisy, sigma)
        loss = (layout.unpack(velocity) - layout.unpack(noise - clean)).square().mean()
        if not loss.isfinite():
            raise FloatingPointError(f"Nonfinite flow loss at step {step}, rank {rank}, cases {selected}")
        loss.backward()
        if step == start + 1 and any(p.grad is None for p in trainable.values()):
            raise RuntimeError(f"Trainable parameters omitted: {[n for n, p in trainable.items() if p.grad is None]}")
        norm = torch.nn.utils.clip_grad_norm_(trainable.values(), .1, error_if_nonfinite=True)
        if not norm > 0:
            raise FloatingPointError(f"Zero flow gradient at step {step}")
        warmup = min(step / max(1, params.warmup), 1.)
        progress = max(step - params.warmup, 0) / max(params.steps - params.warmup, 1)
        lr = params.lr * warmup * .5 * (1 + math.cos(math.pi * progress))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.step()
        torch.cuda.synchronize()
        log = {
            "step": step, "rank": rank, "uv_velocity_mse": float(loss.detach()), "grad_norm": float(norm),
            "lr": lr, "epoch_equivalent": step * params.batch * world / len(paths),
            "seconds": time.monotonic() - tick, "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        print(write_line(params.output / f"rank-{rank}.jsonl", log), flush=True)
        if step == start + 1 or step % params.save_every == 0 or step == stop:
            if world > 1:
                first = next(iter(trainable.values())).detach().flatten()[:1024].float()
                copies = [torch.empty_like(first) for _ in range(world)]
                dist.all_gather(copies, first)
                if any(not torch.equal(copies[0], value) for value in copies[1:]):
                    raise RuntimeError(f"Optimization ranks diverged at step {step}")
            if rank == 0:
                atomic_save({
                    "step": step, "config": model_config, "trainable": trainable, "optimizer": optimizer.state_dict(),
                }, params.output / f"step-{step:06d}.pt")
                if step % params.save_every == 0 or step == stop:
                    preview(model, layout, stats, params, step, valid)
            if world > 1:
                dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--train-per-dataset", type=int, default=128)
    p.add_argument("--val-per-dataset", type=int, default=4)
    for key in ("output", "wan-source", "wan-checkpoint", "wan-deps", "resume"):
        p.add_argument(f"--{key}", type=Path)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--inference-steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=20261207)
    args = p.parse_args()
    if args.prepare:
        prepare(args.cache, args.train_per_dataset, args.val_per_dataset)
    elif not all((args.output, args.wan_source, args.wan_checkpoint, args.wan_deps)):
        p.error("Specify --output and all three Wan asset paths for training")
    else:
        train(args)
