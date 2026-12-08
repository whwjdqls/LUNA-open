"""Publish real UV Euler training curves and paired held-out galleries to W&B."""

import argparse
import fcntl
import os
import time
from pathlib import Path
from statistics import mean

import yaml
from watch_uv_flow_wandb import (
    EVAL_METRICS,
    FIXED_GALLERY,
    FIXED_VALIDATION_SHA256,
    complete_rows,
    private_project,
    read_json,
    save_json,
    stable_id,
)

import wandb


def training(row, weights):
    event = {"optimizer_step": row["step"]}
    for key, value in row.items():
        if key != "step" and isinstance(value, (int, float)):
            event[f"train/{key}"] = value
    for key, weight in weights.items():
        event[f"loss/raw/{key}"] = row[key]
        event[f"loss/weighted/{key}"] = row[key] * weight
    for i, state in enumerate(row["uv_states"]):
        for key, value in state.items():
            event[f"uv/state_{i}/{key}"] = value
    return event


def validation(path, steps):
    summary = read_json(path)
    ids = summary["outfits"]
    step = int(path.parent.name)
    full = path.stem == "full"
    if (summary["step"], summary["steps"], summary["seed"]) != (step, steps, 331):
        raise ValueError(f"Validation scope or step mismatch at {path}")
    if tuple(ids[:4]) != FIXED_GALLERY or len(set(ids)) != (666 if full else 4):
        raise ValueError(f"Unexpected validation split at {path}")
    event = {"optimizer_step": step, "validation/example_outfit_ids": ",".join(FIXED_GALLERY)}
    fixed = []
    for seed in (331, 332):
        gallery = []
        for outfit in FIXED_GALLERY:
            record = read_json(path.parent / f"{outfit}-seed-{seed}.json")
            if record["seed"] != seed or record["outfit"] != outfit or len(record["frames"]) != 12:
                raise ValueError(f"Incomplete validation for {outfit} at {path}")
            if seed == 331:
                fixed.append(record)
            ref = record["reference"]
            caption = (
                f"Outfit {outfit} · update {step:,} · {steps} Euler step(s) · seed {seed}. "
                f"Reference camera {ref['camera']}, frame {ref['time']}. "
                "Reference and UV RGB above ground-truth captures and matched renders."
            )
            gallery.append(wandb.Image(str(path.parent / f"{outfit}-seed-{seed}.png"), caption=caption))
        if seed == 331:
            event["validation/examples"] = gallery
            event["validation/1ref/fixed_examples"] = gallery
        else:
            event["validation/examples_seed332"] = gallery
    for key in EVAL_METRICS:
        event[f"validation/{key}"] = fixed[0]["first_pose_metrics"][key]
        fixed_mean = mean(record["metrics"][key] for record in fixed)
        event[f"validation/fixed4/{key}"] = fixed_mean
        if full:
            event[f"validation/1ref/{key}"] = summary["metrics"][key]
        elif abs(summary["metrics"][key] - fixed_mean) > 1e-6:
            raise ValueError(f"Four-outfit aggregate differs at {path}")
    if full:
        event.update({"validation/1ref/outfit_count": len(ids), "validation/1ref/view_count": 12 * len(ids)})
    return event


def history_steps(remote, key):
    return {
        int(row["optimizer_step"])
        for row in remote.scan_history(keys=["optimizer_step", key], page_size=1000, use_cache=False)
    }


def publish(args):
    output = args.output.resolve()
    monitor = output / "wandb-monitor"
    monitor.mkdir(parents=True, exist_ok=True)
    lock = (monitor / "writer.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rank = output / "rank-0"
    exit_file = output / "trainer-exit.json"
    while not (rank / "model.json").exists():
        if exit_file.exists():
            raise RuntimeError("Trainer exited before producing its model configuration")
        time.sleep(3)
    header = read_json(rank / "model.json")
    if header["fixed"] != FIXED_VALIDATION_SHA256:
        raise ValueError("Held-out references differ from the previous UV runs")
    cfg = yaml.safe_load(args.config.read_text())
    private_project(args.entity, args.project)
    arg_target = header.get("mode") == "arg-mhr-b4-clean-map-v1"
    name = (f"ARG UV targets · Wan2.2 full · {header['steps']}-step Euler · B{header['batch']}" if arg_target
            else f"Teacher-free UV · Wan2.2 · {header['steps']}-step Euler · B{header['batch']}")
    run = wandb.init(
        entity=args.entity,
        project=args.project,
        name=name,
        id=stable_id(output),
        group=output.parent.name,
        resume="allow",
        mode="online",
        dir=str(monitor),
        job_type="training",
        tags=["arg-mhr-uv" if arg_target else "teacher-free", "uv-diffusion", "full-wan", "trainable-decoder"],
        config=dict(
            **header,
            optimizer_settings=cfg["training"],
            render_size=cfg["model"]["render_size"],
            image_encoder="frozen Wan2.2 VAE",
            solver="Euler",
            initialization="fresh CNN; pretrained Wan",
            supervision="multiview ARG clean UV target and real multiview captures" if arg_target else "real multiview captures",
            fixed_gallery=list(FIXED_GALLERY),
            validation_canary="100850, first pose, four cameras",
            full_validation_every=args.full_every,
            preview_every=cfg["training"]["validate_every"],
            qualitative_seeds=[331, 332],
        ),
        settings=wandb.Settings(x_disable_stats=True, disable_git=True, save_code=False, console="off"),
    )
    run.define_metric("optimizer_step")
    run.define_metric("*", step_metric="optimizer_step")
    save_json(output / "wandb-run.json", dict(id=run.id, url=run.url, entity=run.entity, project=run.project))
    seen, previews, fulls = set(), set(), set()
    if run.resumed:
        remote = wandb.Api(timeout=90).run(f"{run.entity}/{run.project}/{run.id}")
        seen = history_steps(remote, "train/loss")
        previews = history_steps(remote, "validation/examples_seed332")
        fulls = history_steps(remote, "validation/1ref/view_count")
    position, inode = 0, None
    journal = rank / "training.jsonl"
    while True:
        if journal.is_file():
            with journal.open("rb") as handle:
                stat = os.fstat(handle.fileno())
                if inode != stat.st_ino or stat.st_size < position:
                    position = 0
                inode = stat.st_ino
                handle.seek(position)
                for row in complete_rows(handle):
                    step = row["step"]
                    if step not in seen:
                        run.log(training(row, header["loss"]))
                        seen.add(step)
                position = handle.tell()
        for scope, sent in (("preview", previews), ("full", fulls)):
            for path in sorted((output / "validation").glob(f"*/{scope}.json")):
                step = int(path.parent.name)
                if step not in sent:
                    run.log(validation(path, header["steps"]))
                    sent.add(step)
        save_json(
            monitor / "heartbeat.json",
            dict(
                last_update=max(seen, default=0),
                train_rows=len(seen),
                preview_steps=sorted(previews),
                full_steps=sorted(fulls),
                time=time.time(),
            ),
        )
        if exit_file.exists():
            code = read_json(exit_file)["exit_code"]
            # The final scalar and gallery manifests may appear later than the exit record on NFS.
            if code or (
                cfg["training"]["updates"] in seen and cfg["training"]["updates"] in previews | fulls
            ):
                run.finish(exit_code=code)
                return
        time.sleep(5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--entity", default="jungbinc-upenn")
    p.add_argument("--project", default="luna-identity")
    p.add_argument("--full-every", type=int, default=1000)
    publish(p.parse_args())
