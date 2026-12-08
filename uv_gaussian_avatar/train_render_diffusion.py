"""Train or evaluate a pretrained Wan UV generator directly through real multiview renders."""

import argparse
import fcntl
import json
import os
import time
from contextlib import nullcontext
from copy import copy
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from luna_open.identity_rgb import learning_rate
from luna_open.official_mvh import atomic_json
from luna_open.provenance import file_sha256

from .evaluate_uv_flow import HISTORICAL, score_outfit, select_ids
from .fit import render, stack_views
from .flow_targets import setup
from .render_diffusion import RenderDiffusion, accumulate_render_gradient, draw_noise
from .representation import PosedSurface
from .train_uv_flow import select_batch, write_line
from .train_wan_mvh import CaptureProtocol, render_terms
from .uv_flow import FlowNetwork, NativeFeatureDecoder
from .wan_avatar import animate_prediction


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def pose_losses(protocol, record):
    outfit, reference, stamps, observations = record
    _, surface, views = protocol.load_outfit("train", outfit, reference, stamps, observations)

    def terms(fields):
        for i, stamp in enumerate(stamps):
            target = stack_views([v for v in views if v["observation"][1] == stamp])
            posed = PosedSurface(surface.anchors[i], surface.rotation[i])
            rgb, alpha = render(animate_prediction(fields, posed), target, protocol.size)
            yield render_terms(rgb, alpha, target, protocol.perceptual)

    return terms


def contract(args, cfg, protocol):
    return dict(
        mode="end-to-end-uv-euler-v1",
        steps=args.steps,
        features=259,
        tokens=protocol.layout.num_tokens,
        gaussians=len(protocol.base_log_scale),
        protocol=protocol.protocol_hash,
        fixed=protocol.fixed_hash,
        front=protocol.front_hash,
        config=file_sha256(args.config),
        checkpoint_index=file_sha256(args.wan_checkpoint / "diffusion_pytorch_model.safetensors.index.json"),
        wan_config=file_sha256(args.wan_checkpoint / "config.json"),
        loss=protocol.weights,
        seed=cfg["seed"],
        overfit=args.overfit,
        batch=args.batch,
        world=int(os.environ.get("WORLD_SIZE", 1)),
    )


def restore(path, model, optimizer, spec):
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if "contract" not in saved or "decoder" not in saved:
        raise ValueError("Expected a joint render-diffusion checkpoint with a trainable decoder")
    recorded = saved["contract"]
    for key, value in spec.items():
        if optimizer is None and key in ("batch", "world", "overfit"):
            continue
        if recorded[key] != value:
            raise ValueError(f"Checkpoint {key} mismatch: {recorded[key]} versus {value}")
    with torch.no_grad():
        for name in ("transformer", "decoder"):
            params = dict(getattr(model, name).named_parameters())
            weights = saved[name]
            if params.keys() != weights.keys():
                raise ValueError(f"Incompatible {name} parameters")
            for key, param in params.items():
                if param.shape != weights[key].shape or param.dtype != weights[key].dtype:
                    raise ValueError(f"Incompatible {name}.{key}")
                param.copy_(weights[key])
    if optimizer is not None:
        optimizer.load_state_dict(saved["optimizer"])
    return saved["step"]


def save(folder, latest, step, model, optimizer, spec, keep):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"step-{step:06d}.pt"
    temp = path.with_suffix(".tmp")
    torch.save(
        dict(
            contract=spec,
            step=step,
            transformer=dict(model.transformer.named_parameters()),
            decoder=dict(model.decoder.named_parameters()),
            optimizer=optimizer.state_dict(),
        ),
        temp,
    )
    temp.replace(path)
    atomic_json(latest, dict(step=step, path=str(path.resolve())))
    for old in sorted(folder.glob("step-*.pt"))[:-keep]:
        old.unlink()


def reconcile_history(path, step):
    """Drop updates logged after the durable checkpoint, including a partial last line."""
    if not path.exists():
        return
    temp = path.with_suffix(".tmp")
    with path.open() as source, temp.open("w") as destination:
        for line in source:
            if not line.endswith("\n") or json.loads(line)["step"] > step:
                break
            destination.write(line)
    temp.replace(path)


def seeded_noise(condition, tokens, seed):
    generator = torch.Generator(device=condition.device).manual_seed(seed)
    return draw_noise(condition, tokens, generator)


@torch.no_grad()
def validate(model, protocol, output, step, scope):
    model.eval()
    ids = select_ids(protocol.data["val"].ids, scope, None)
    dest = output / "validation" / f"{step:06d}"
    dest.mkdir(parents=True, exist_ok=True)
    metrics = []
    for outfit in ids:
        selection = protocol.fixed[outfit]
        ref = protocol.fixed_reference(outfit, selection["references"][0])
        cond = model.transformer.encoder.encode_image(ref["body"].cuda())[None]
        for seed in (331, 332) if outfit in HISTORICAL else (331,):
            meta = dict(
                step=step,
                seed=seed,
                evaluation_id=f"euler-{model.steps}-{step}-{seed}",
                inference_steps=model.steps,
                panel_sampler=f"{model.steps} Euler steps from noise · seed {seed}",
                variant="End-to-end Wan",
            )
            fields, _, _ = model(cond, seeded_noise(cond, protocol.layout.num_tokens, seed))
            panel = dest / f"{outfit}-seed-{seed}.png" if outfit in HISTORICAL else None
            record = score_outfit(protocol, ref, selection, outfit, fields, meta, panel)
            atomic_json(dest / f"{outfit}-seed-{seed}.json", record)
            if seed == 331:
                metrics.append(record["metrics"])
    result = {key: sum(row[key] for row in metrics) / len(metrics) for key in metrics[0]}
    atomic_json(
        dest / f"{scope}.json", dict(step=step, steps=model.steps, seed=331, outfits=ids, metrics=result)
    )
    model.train()


def grad_norm(params):
    return torch.linalg.vector_norm(torch.stack([p.grad.detach().norm() for p in params]))


@torch.no_grad()
def fixed_loss(model, protocol, cond, record):
    model.eval()
    fields, _, _ = model(cond, seeded_noise(cond, protocol.layout.num_tokens, 331))
    terms = pose_losses(protocol, record)
    total = sum(sum(protocol.weights[k] * v for k, v in row.items()) for row in terms(fields))
    model.train()
    return float(total / len(record[2]))


def train(args):
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if args.evaluate and world != 1:
        raise ValueError("Use one evaluation process per output")
    device = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", device))
    cfg = setup(args)
    torch.manual_seed(cfg["seed"])
    local = copy(args)
    local.output = args.output / f"rank-{rank}"
    local.output.mkdir(parents=True, exist_ok=True)
    protocol = CaptureProtocol(local, cfg)
    if (protocol.layout.num_tokens, len(protocol.base_log_scale)) != (1253, 265936):
        raise ValueError("Expected the native 528 atlas with 1253 patches and 265936 Gaussians")
    model = RenderDiffusion(
        FlowNetwork(args, protocol.layout), NativeFeatureDecoder(protocol), args.steps
    ).cuda()
    protocol.build_perceptual()
    spec = contract(args, cfg, protocol)
    latest = args.output / "latest.json"
    if args.evaluate:
        resume_path = args.checkpoint or Path(json.loads(latest.read_text())["path"])
        step = restore(resume_path, model, None, spec)
        validate(model, protocol, args.output, step, args.evaluate)
        protocol.pool.shutdown()
        protocol.detector.db.close()
        return
    settings = cfg["training"]
    folder = args.checkpoint_root or args.output / "checkpoints"
    if rank == 0:
        folder.mkdir(parents=True, exist_ok=True)
        # A checkpoint rotation owns one run directory exclusively.
        run_lock = (args.output / ".training-lock").open("a+")
        checkpoint_lock = (folder / ".run-lock").open("a+")
        for lock in (run_lock, checkpoint_lock):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner = folder / "owner.json"
        if owner.exists() and json.loads(owner.read_text())["output"] != str(args.output.resolve()):
            raise ValueError("Checkpoint directory belongs to another run")
        # A crash may occur after renaming a completed checkpoint but before publishing its pointer.
        committed = sorted(folder.glob("step-*.pt"))
        if committed and not owner.exists():
            raise ValueError("Checkpoint directory has no ownership record")
        if (
            latest.exists()
            and Path(json.loads(latest.read_text())["path"]).resolve().parent != folder.resolve()
        ):
            raise ValueError("Resume requires the original checkpoint root")
        if committed:
            last = committed[-1]
            atomic_json(latest, dict(step=int(last.stem.split("-")[1]), path=str(last.resolve())))
        atomic_json(owner, dict(output=str(args.output.resolve())))
    if world > 1:
        dist.barrier()
    params = [list(m.parameters()) for m in (model.transformer, model.decoder)]
    optimizer = torch.optim.AdamW(
        [dict(params=p) for p in params],
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
        betas=settings["betas"],
        fused=True,
    )
    start = 0
    if latest.exists():
        resume_path = Path(json.loads(latest.read_text())["path"])
        if resume_path.resolve().parent != folder.resolve():
            raise ValueError("Resume requires the original checkpoint root")
        start = restore(resume_path, model, optimizer, spec)
    reconcile_history(local.output / "training.jsonl", start)
    ddp = (
        DistributedDataParallel(
            model, device_ids=[device], broadcast_buffers=False, gradient_as_bucket_view=True
        )
        if world > 1
        else model
    )
    model.train()
    atomic_json(
        local.output / "model.json",
        dict(
            **spec,
            start=start,
            trainable=[sum(p.numel() for p in group) for group in params],
            optimizer="FP32 AdamW, BF16 mixed precision",
        ),
    )
    stop = args.stop_after or settings["updates"]
    if not start <= stop <= settings["updates"]:
        raise ValueError("Requested stop outside run budget")
    for step in range(start + 1, stop + 1):
        begin = clock()
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        records = select_batch(protocol, cfg["seed"], 1 if args.overfit else step, args.batch, rank, world)
        sums = dict.fromkeys(protocol.weights, 0.0)
        stats, state_grads, velocity_grads = [], [], []
        forward = rendering = backward = 0.0
        audit = args.verify and step == start + 1
        selected = [model.transformer.wan.blocks[0].self_attn.q.weight, model.decoder.cnn[-1].weight]
        before = [p.detach().flatten()[:4096].clone() for p in selected] if audit else []
        for i, record in enumerate(records):
            tick = clock()
            with torch.no_grad():
                cond = model.transformer.encoder.encode_image(record[1]["body"].cuda())[None]
            if args.overfit and i == 0 and step in (1, start + 1):
                before_fixed = fixed_loss(model, protocol, cond, record)
            seed = cfg["seed"] + (step * world + rank) * args.batch + i
            noise = seeded_noise(cond, protocol.layout.num_tokens, seed)
            if audit:
                noise.requires_grad_()
            sync = ddp.no_sync() if world > 1 and i + 1 < args.batch else nullcontext()
            with sync:
                fields, states, velocities = ddp(cond, noise, audit)
                if audit:
                    with torch.no_grad():
                        model.eval()
                        replay_fields, replay_states, _ = model(cond, noise)
                        parity = max(
                            float((a - b).abs().max())
                            for a, b in zip(
                                [*states, *fields.values()],
                                [*replay_states, *replay_fields.values()],
                                strict=True,
                            )
                        )
                        del replay_fields, replay_states
                        model.train()
                        if parity > 1e-5:
                            raise ValueError(f"Training/inference replay differs: {parity}")
                stats.append(
                    torch.stack([torch.stack(torch.std_mean(s.detach(), unbiased=False)) for s in states])
                )
                t1 = clock()
                forward += t1 - tick
                split = []
                totals = accumulate_render_gradient(
                    fields,
                    pose_losses(protocol, record),
                    protocol.weights,
                    len(record[2]),
                    args.batch,
                    before_model_backward=lambda: split.append(clock()),
                )
                t2 = clock()
                rendering += split[0] - t1
                backward += t2 - split[0]
                for k, v in totals.items():
                    sums[k] += v
                if audit:
                    state_grads.append([float(s.grad.norm()) for s in states])
                    velocity_grads.append([float(v.grad.norm()) for v in velocities])
                del fields, states, velocities
        if any(p.grad is None for group in params for p in group):
            raise ValueError("Missing gradient for a trainable parameter")
        norms = [grad_norm(group) for group in params]
        clip = torch.nn.utils.clip_grad_norm_(
            model.parameters(), settings["gradient_clip"], error_if_nonfinite=True
        )
        lr = settings["learning_rate"] if args.overfit else learning_rate(step, settings)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        summary = torch.stack(list(sums.values()))
        if world > 1:
            dist.all_reduce(summary)
            summary /= world
        sums = dict(zip(sums, summary.tolist()))
        state_stats = torch.stack(stats).mean(0).tolist()
        row = dict(
            step=step,
            loss=sum(protocol.weights[k] * v for k, v in sums.items()),
            **sums,
            transformer_grad_norm=float(norms[0]),
            decoder_grad_norm=float(norms[1]),
            grad_norm=float(clip),
            uv_states=[dict(sigma=1 - i / args.steps, std=s, mean=m) for i, (s, m) in enumerate(state_stats)],
            lr=lr,
            forward_seconds=forward,
            render_seconds=rendering,
            backward_seconds=backward,
            seconds=clock() - begin,
            peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
            reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
            batch_per_gpu=args.batch,
            global_batch=args.batch * world,
            noise_seeds=[cfg["seed"] + (step * world + rank) * args.batch + i for i in range(args.batch)],
        )
        if audit:
            changes = [
                float((p.detach().flatten()[:4096] - old).abs().max()) for p, old in zip(selected, before)
            ]
            evidence = torch.tensor([*changes, *norms, *sum(state_grads, []), *sum(velocity_grads, [])])
            if not (evidence.isfinite() & (evidence > 0)).all():
                raise ValueError(f"Failed gradient or update audit: {evidence}")
            row.update(
                uv_state_grad_norms=state_grads,
                velocity_grad_norms=velocity_grads,
                sampled_weight_updates=changes,
                train_eval_max_abs=parity,
            )
        if args.overfit:
            if step == start + 1:
                row["fixed_loss_before"] = before_fixed
            if step == stop or step == start + 1:
                row["fixed_loss_after"] = fixed_loss(model, protocol, cond, records[0])
        write_line(local.output / "training.jsonl", row)
        atomic_json(local.output / "progress.json", row)
        if rank == 0:
            print(json.dumps(row, allow_nan=False), flush=True)
        if step % settings["checkpoint_every"] == 0 or step == stop:
            if rank == 0:
                save(folder, latest, step, model, optimizer, spec, settings["keep_recent_checkpoints"])
        full = args.full_validation_every > 0 and step % args.full_validation_every == 0
        preview = (args.initial_preview and step == 1) or step % settings["validate_every"] == 0 or step == stop
        if rank == 0 and (full or preview):
            validate(model, protocol, args.output, step, "full" if full else "preview")
        if world > 1 and (step % settings["checkpoint_every"] == 0 or preview or full):
            dist.barrier()
    protocol.pool.shutdown()
    protocol.detector.db.close()
    if world > 1:
        dist.destroy_process_group()


def render_diffusion_parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "wan-source", "wan-checkpoint", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("wan-deps", "cuda-extension", "checkpoint-root", "checkpoint"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--steps", type=int, choices=[1, 2, 4, 8], default=4)
    p.add_argument("--batch", type=int, default=4, help="Serial outfits per GPU per optimizer update")
    p.add_argument("--initial-preview", action="store_true", help="Render the four fixed validation outfits after update 1")
    p.add_argument("--full-validation-every", type=int, default=0, help="Score the full held-out split every N updates")
    p.add_argument("--stop-after", type=int)
    p.add_argument("--evaluate", choices=["preview", "full"])
    p.add_argument(
        "--overfit",
        action="store_true",
        help="Fixed training records, fresh noise, peak LR for a short smoke",
    )
    p.add_argument(
        "--verify", action="store_true", help="Check gradients, updates and train/eval replay on first update"
    )
    p.set_defaults(
        variant="full",
        uv_representation="native-islands",
        uv_patch_size=16,
        adaptive_decoder=True,
        adaptive_body_scale=1.2,
        atlas_size=528,
        coarse_to_fine=True,
        coarse_range=0.135,
        fine_range=0.015,
        rgb_weight=0.8,
        lpips_weight=1.0,
        ssim_weight=0.2,
        mask_weight=0.5,
    )
    return p


def main():
    p = render_diffusion_parser()
    args = p.parse_args()
    if (
        args.batch < 1
        or args.full_validation_every < 0
        or (args.overfit and args.batch != 1)
        or (args.stop_after is not None and args.stop_after < 1)
    ):
        p.error("Use a positive batch and stop step; the overfit check uses one outfit per GPU")
    if args.checkpoint and not args.evaluate:
        p.error("--checkpoint is for evaluation; training resumes from its own latest.json")
    train(args)


if __name__ == "__main__":
    main()
