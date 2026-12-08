"""Full Wan B4 off-policy diffusion on released multiview ARG canonical maps."""
import argparse
from contextlib import nullcontext
from copy import copy
from datetime import timedelta
import fcntl
import json
import math
import os
from pathlib import Path
import random
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from luna_open.identity_rgb import learning_rate
from luna_open.metrics import image_metrics
from luna_open.official_mvh import atomic_json
from luna_open.provenance import file_sha256
from .arg_b4 import ARGMapDiffusion
from .arg_b4_capture import MHRCapture, render_mhr
from .evaluate_uv_flow import HISTORICAL, select_ids, target_groups
from .flow_targets import setup
from .train_arg_uv_flow import load
from .train_render_diffusion import grad_norm, reconcile_history, restore, save
from .train_uv_flow import select_batch, write_line
from .train_wan_mvh import render_terms
from .visualize import as_rgb, panel


def color_image(t):
    return as_rgb(t.float().cpu().numpy())


def uv_chart_image(template, dense):
    from PIL import Image
    rgb = (.5 + .28209479177387814 * dense[:, 10:13]).clamp(0, 1).cpu()
    sheet = Image.new("RGB", (4 * 160, 3 * 160), "white")
    start = 0
    for i, chart in enumerate(template["charts"]):
        canvas = torch.full((*chart["size"], 3), .85)
        count = chart["samples"]
        canvas[chart["mask"]] = rgb[start:start + count]
        start += count
        im = Image.fromarray(color_image(canvas))
        im.thumbnail((160, 160))
        sheet.paste(im, (i % 4 * 160, i // 4 * 160))
    import numpy as np
    return np.asarray(sheet)


@torch.no_grad()
def validate(model, data, output, step, scope, rank, world):
    ids = select_ids(data.data["val"].ids, scope, None)
    dest = output / "validation" / f"{step:06d}"
    dest.mkdir(parents=True, exist_ok=True)
    model.eval()
    for outfit in ids[rank::world]:
        selection = data.fixed[outfit]
        ref = data.fixed_reference(outfit, selection["references"][0])
        cond = model.transformer.encoder.encode_image(ref["body"].cuda())[None]
        for seed in (331, 332) if outfit in HISTORICAL else (331,):
            dense = model.generate(cond, seed)[0]
            rows = []
            for stamp, pairs in target_groups(selection).items():
                frames, target = data.targets("val", outfit, pairs)
                rgb, alpha = render_mhr(dense, data.pose(outfit, stamp), target, data.size)
                scores = image_metrics(dict(rgb=rgb.permute(0,3,1,2), alpha=alpha.permute(0,3,1,2)),
                                       target["rgb"].permute(0,3,1,2), target["mask"].permute(0,3,1,2),
                                       data.eval_perceptual)
                if not rows:
                    first = {k: float(v.mean()) for k, v in scores.items()}
                    if outfit in HISTORICAL:
                        panels = [[("Single reference", color_image(ref["body"].permute(1,2,0))),
                                   ("Predicted MHR UV RGB", uv_chart_image(model.layout.template, dense))],
                                  [(f"Capture {c}", color_image(im)) for (c, _), im in zip(pairs, target["rgb"])],
                                  [(f"Render {c}", color_image(im)) for (c, _), im in zip(pairs, rgb)]]
                        panel(panels, title=f"Wan with ARG UV targets · {step:,} updates · outfit {outfit}",
                              subtitle=f"{model.steps} Euler steps · seed {seed} · frame {stamp}",
                              thumbnail=(195,245)).save(dest / f"{outfit}-seed-{seed}.png")
                for i, ((c, t), frame) in enumerate(zip(pairs, frames, strict=True)):
                    rows.append(dict(camera=c, time=t, sources=frame["sources"],
                                     metrics={k: float(v[i]) for k, v in scores.items()}))
            means = {k: sum(row["metrics"][k] for row in rows) / len(rows) for k in first}
            if not all(math.isfinite(v) for v in means.values()):
                raise FloatingPointError(f"Nonfinite metrics for {outfit}")
            atomic_json(dest/f"{outfit}-seed-{seed}.json", dict(step=step, outfit=outfit, seed=seed,
                        first_pose_metrics=first, metrics=means, reference=selection["references"][0], frames=rows))
    if world > 1:
        dist.barrier()
    if rank == 0:
        scores = [json.loads((dest/f"{outfit}-seed-331.json").read_text())["metrics"] for outfit in ids]
        atomic_json(dest/f"{scope}.json", dict(step=step, steps=model.steps, seed=331, outfits=ids,
                    metrics={k: sum(s[k] for s in scores)/len(ids) for k in scores[0]}))
    model.train()


def get_target(cache, outfit, protocol_hash, teacher_hash, wait_seconds):
    path = cache / "train" / "mvh" / f"{outfit}.pt"
    deadline = time.monotonic() + wait_seconds
    if not path.is_file() and wait_seconds:
        print(f"Waiting for scheduled multiview target {outfit}", flush=True)
        while not path.is_file() and time.monotonic() < deadline:
            time.sleep(3)
    row = load(path)
    if (row["outfit"], row["capture"], row["split"], row["protocol_sha256"], row["teacher_sha256"]) != (
            outfit, f"mvh/train/{outfit}", "train", protocol_hash, teacher_hash):
        raise ValueError(f"Wrong target or split for {outfit}")
    return row["attributes"].float().cuda()


def train_outfit(args, protocol, model, ddp, spec, record, noise_seed, accumulation):
    outfit, ref, stamps, pairs = record
    physical = get_target(args.cache, outfit, protocol.protocol_hash, spec["teacher"], args.wait_target_seconds)
    clean = (physical - model.mean) / model.std
    cond = model.transformer.encoder.encode_image(ref["body"].cuda())[None]
    rng = torch.Generator(device="cuda").manual_seed(noise_seed)
    timestep = torch.randint(1, 1001, (1,), generator=rng, device="cuda").float()
    sigma = timestep / 1000
    noise = torch.randn(clean.shape, generator=rng, device="cuda")
    state = (1-sigma)*clean + sigma*noise
    pred = ddp(state[None], cond, timestep)[0]
    # Accumulate a single physical-map adjoint over all target poses and cameras.
    leaf = (pred.detach() * model.std + model.mean).requires_grad_()
    sums = dict.fromkeys(protocol.weights, 0.)
    for stamp in stamps:
        _, target = protocol.targets("train", outfit, [p for p in pairs if p[1] == stamp])
        rgb, alpha = render_mhr(leaf, protocol.pose(outfit, stamp), target, protocol.size)
        parts = render_terms(rgb, alpha, target, protocol.perceptual)
        (sum(protocol.weights[k]*v for k, v in parts.items()) / len(stamps)).backward()
        for k, v in parts.items():
            sums[k] += v.detach() / len(stamps)
        del rgb, alpha, parts
    error = pred.detach() - clean
    sums["uv_mse"] = error.square().mean()
    pred.backward((leaf.grad * model.std + (2 / error.numel()) * error) / accumulation)
    return sums, float(sigma)


def train(args):
    rank, world = (int(os.environ.get(k, default)) for k, default in (("RANK", 0), ("WORLD_SIZE", 1)))
    global_batch = world if args.smoke_outfit else 4
    if global_batch % world:
        raise ValueError("GPU count must divide the global outfit batch")
    accumulation = global_batch // world
    torch.cuda.set_device(0)
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", 0), timeout=timedelta(hours=3))
    cfg = setup(args)
    torch.manual_seed(cfg["seed"])
    local = copy(args)
    local.output = args.output / f"rank-{rank}"
    local.output.mkdir(parents=True, exist_ok=True)
    template = load(args.cache / "layout-0.pt")
    topology = load(args.cache / "topology.pt")
    if template["teacher_sha256"] != topology["teacher_sha256"]:
        raise ValueError("MHR correspondence and ARG targets come from different releases")
    protocol = MHRCapture(local, cfg, topology)
    protocol.build_perceptual()
    if tuple(len(protocol.data[k].ids) for k in ("train", "val")) != (5992, 666):
        raise ValueError("Expected B4 MVHumanNet++ split")
    # Fixed units, independent of any outfit. Identity quaternion and 2 mm scale map to zero.
    mean = torch.tensor([0.]*3 + [1.,0.,0.,0.] + [math.log(.002)]*3 + [0.]*12)
    std = torch.tensor([.03]*3 + [1.]*19)
    model = ARGMapDiffusion(args, template, topology, mean, std).cuda()
    if not all(p.requires_grad for p in model.transformer.wan.parameters()):
        raise ValueError("Full Wan optimization is required")
    groups = [list(m.parameters()) for m in (model.transformer, model.decoder)]
    nparams = [sum(p.numel() for p in group) for group in groups]
    settings = cfg["training"]
    spec = dict(mode="arg-mhr-b4-clean-map-v1", batch=global_batch, world=world, steps=args.inference_steps,
                training_timesteps=1000, trainable=nparams, protocol=protocol.protocol_hash,
                fixed=protocol.fixed_hash, front=protocol.front_hash, config=file_sha256(args.config),
                layout=file_sha256(args.cache/"layout-0.pt"), topology=file_sha256(args.cache/"topology.pt"),
                checkpoint_index=file_sha256(args.wan_checkpoint/"diffusion_pytorch_model.safetensors.index.json"),
                teacher=template["teacher_sha256"], tokens=model.layout.num_tokens, gaussians=len(model.packed_index),
                loss=dict(**protocol.weights, uv_mse=1.), seed=cfg["seed"], smoke_outfit=args.smoke_outfit)
    latest = args.output / "latest.json"
    if rank == 0:
        args.checkpoint_root.mkdir(parents=True, exist_ok=True)
        locks = []
        for folder in (args.checkpoint_root, args.output):
            lock = (folder/".writer-lock").open("a+")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(lock)
        owner = args.checkpoint_root / "owner.json"
        if owner.exists() and json.loads(owner.read_text())["output"] != str(args.output.resolve()):
            raise ValueError("Checkpoint directory belongs to a different run")
        files = sorted(args.checkpoint_root.glob("step-*.pt"))
        if files and not owner.exists():
            raise ValueError("Unidentified checkpoints")
        if files:
            atomic_json(latest, dict(step=int(files[-1].stem.split("-")[1]), path=str(files[-1].resolve())))
        atomic_json(owner, dict(output=str(args.output.resolve())))
    if world > 1:
        dist.barrier()
    optim = torch.optim.AdamW([dict(params=g) for g in groups], lr=settings["learning_rate"],
                weight_decay=settings["weight_decay"], betas=settings["betas"], fused=True)
    start = 0
    if latest.exists():
        path = Path(json.loads(latest.read_text())["path"])
        if path.parent.resolve() != args.checkpoint_root.resolve():
            raise ValueError("Checkpoint root differs from the saved run")
        start = restore(path, model, optim, spec)
    ddp = (DistributedDataParallel(model, device_ids=[0], broadcast_buffers=False, gradient_as_bucket_view=True)
           if world > 1 else model)
    reconcile_history(local.output/"training.jsonl", start)
    atomic_json(local.output/"model.json", spec)
    for step in range(start+1, (args.stop_after or settings["updates"])+1):
        tick = time.monotonic()
        optim.zero_grad(set_to_none=True)
        if args.smoke_outfit:
            from luna_open.identity_v2_data import sample_references, sample_targets
            outfit = args.smoke_outfit
            train_data = protocol.data["train"]
            rand = random.Random(2026)
            refs = sample_references(train_data, outfit, 1, protocol.front, protocol.detector, rand)
            stamps, pairs = sample_targets(train_data, outfit, refs, 4, 4, rand)
            records = [(outfit, refs[0], stamps, pairs)]
        else:
            records = select_batch(protocol, cfg["seed"], step, accumulation, rank, world)
        sums = dict.fromkeys(spec["loss"], 0.)
        sigmas = []
        for index, record in enumerate(records):
            slot = rank * accumulation + index
            seed = cfg["seed"] + step * global_batch + slot
            sync = ddp.no_sync() if world > 1 and index + 1 < accumulation else nullcontext()
            with sync:
                terms, sigma = train_outfit(args, protocol, model, ddp, spec, record, seed, accumulation)
            sigmas.append(sigma)
            for k, value in terms.items():
                sums[k] += value / accumulation
        norms = [grad_norm(g) for g in groups]
        if any(not n.isfinite() or n <= 0 for n in norms):
            raise FloatingPointError("Missing or nonfinite Wan/CNN gradients")
        clip = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
        lr = learning_rate(step, settings)
        for group in optim.param_groups:
            group["lr"] = lr
        optim.step()
        summary = torch.stack(list(sums.values()))
        if world > 1:
            dist.all_reduce(summary)
            summary /= world
        sums = dict(zip(sums, summary.tolist()))
        row = dict(step=step, loss=sum(v*spec["loss"][k] for k,v in sums.items()), **sums,
                   lr=lr, sigma=sum(sigmas)/len(sigmas), transformer_grad_norm=float(norms[0]), decoder_grad_norm=float(norms[1]),
                   grad_norm=float(clip), global_batch=global_batch, seconds=time.monotonic()-tick,
                   peak_GiB=torch.cuda.max_memory_allocated()/2**30, outfit=records[0][0], outfits=[r[0] for r in records], uv_states=[])
        write_line(local.output/"training.jsonl", row)
        atomic_json(local.output/"progress.json", row)
        if rank == 0:
            print(json.dumps(row), flush=True)
        if step % settings["checkpoint_every"] == 0 or step == settings["updates"]:
            if rank == 0:
                save(args.checkpoint_root, latest, step, model, optim, spec, settings["keep_recent_checkpoints"])
            if world > 1:
                dist.barrier()
        if step == 1 or step % settings["validate_every"] == 0:
            full = step % 1000 == 0
            validate(model, protocol, args.output, step, "full" if full else "preview", rank, world)
    protocol.pool.shutdown()
    protocol.detector.db.close()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config","output","cache","checkpoint-root","mhr-model","fit-root","wan-source",
                 "wan-deps","wan-checkpoint","cuda-extension"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--wait-target-seconds", type=int, default=0)
    p.add_argument("--smoke-outfit")
    p.add_argument("--stop-after", type=int)
    p.add_argument("--inference-steps", type=int, default=50)
    p.set_defaults(variant="full", rgb_weight=.8, lpips_weight=1., ssim_weight=.2, mask_weight=.5)
    args = p.parse_args()
    if not 1 <= args.inference_steps <= 1000:
        p.error("Expected 1 to 1,000 Euler sampling steps")
    train(args)
