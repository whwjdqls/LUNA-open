"""Cache canonical dense UV targets from synchronized images and released ARG weights."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import cv2
import torch

from evaluation.argavatar.eval_argavatar import render_in_raw_space
from scripts.inference import infer_argavatar as arg
from synchronized import SynchronizedSamples
from xlib.model_input_utils import slice_batch_views

from uv_gaussian_avatar.arg_uv import ArgUVLayout, build_layout, pack_attributes, unpack_attributes


def atomic_save(value, path):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def to_gpu(value):
    if isinstance(value, dict):
        return {name: to_gpu(item) for name, item in value.items()}
    return value.cuda() if torch.is_tensor(value) else value


def selected_samples(samples, options):
    if options.capture_protocol is not None:
        protocol = json.loads(options.capture_protocol.read_bytes())
        # B4's train and validation outfits both live in the official MVH train tree.
        pool = {Path(row["key"]).name: i for i, row in enumerate(samples.groups["train", "mvh"])}
        train, val = (protocol["splits"][key] for key in ("train", "val"))
        if set(train) & set(val) or (set(train) | set(val)) - pool.keys():
            raise ValueError("Protocol splits overlap or include outfits without synchronized MHR")
        # Publish targets in the order the unchanged global-B4 sampler first uses them.
        # Each outfit still has one deterministic teacher timestamp, independent of order.
        priority = {}
        for step in range(1, 20001):
            for outfit in random.Random(2026 + step).sample(train, 4):
                priority.setdefault(outfit, step)
        ordered = [("val", oid) for oid in val[:4][options.shard::options.shards]]
        ordered += [("train", oid) for oid in sorted(train[options.shard::options.shards],
                                                      key=lambda oid: priority.get(oid, 20001))]
        ordered += [("val", oid) for i, oid in enumerate(val) if i >= 4 and i % options.shards == options.shard]
        for split, outfit in ordered:
            yield split, "mvh", f"{options.seed}/{split}/{outfit}", pool[outfit], int(outfit)
        return
    for split, limit in (("train", options.train_per_dataset), ("val", options.val_per_dataset)):
        for dataset in ("dna", "mvh", "dress"):
            choices = list(range(len(samples.groups[split, dataset])))
            random.Random(f"{options.seed}/{split}/{dataset}").shuffle(choices)
            for ordinal, index in enumerate(choices[:limit]):
                if ordinal % options.shards == options.shard:
                    seed = f"{options.seed}/{split}/{dataset}/{index}"
                    yield split, dataset, seed, index, ordinal


@torch.inference_mode()
def export(options):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.manual_seed(options.seed)
    samples = SynchronizedSamples(options.database, options.teacher_views, 2, [options.teacher_views])
    options.output.mkdir(parents=True, exist_ok=True)
    arg.set_gaussian_type("3d")
    args = arg.load_config(options.config)
    cfg = arg.resolve_sam3d_cfg(args, options.config)
    checkpoint = Path(args.model.load_checkpoint)
    with checkpoint.open("rb") as stream:
        teacher_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    model = arg.setup_model_sam3d(args, cfg, torch.device("cuda")).eval().requires_grad_(False)
    model.return_intermediate_results = False
    protocol_digest = (hashlib.sha256(options.capture_protocol.read_bytes()).hexdigest()
                       if options.capture_protocol else None)
    template = None
    count = 0
    for split, dataset, seed, index, ordinal in selected_samples(samples, options):
        output = options.output / split / dataset
        output.mkdir(parents=True, exist_ok=True)
        path = output / f"{ordinal:06d}.pt"
        if path.is_file():
            continue
        tick = time.monotonic()
        batch, metadata = samples.sample(
            "train" if protocol_digest else split, dataset, seed,
            3 if dataset == "dress" else options.teacher_views, capture_index=index
        )
        if protocol_digest and metadata["capture"] != f"mvh/train/{ordinal}":
            raise ValueError("Mismatched protocol outfit")
        indices = batch["input_view_mask"][0].nonzero().flatten()[:3]
        masks = batch["masks"][0, indices].clamp(0, 1)
        rgb = (batch["images"][0, indices] * masks + 1 - masks).clamp(0, 1)
        rgb = rgb.mul(255).round().byte()
        batch = to_gpu(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            canonical = model.two_phase_model_forward(batch)["passes"][-1]["output_canonical_gs_dic"]
        dense = pack_attributes(canonical)
        if template is None:
            template = build_layout(model.uv_encoding, canonical, options.patch_size)
            template["teacher_sha256"] = teacher_hash
            layout = ArgUVLayout(template)
            assert torch.equal(layout.unpack(layout.pack(dense)), dense), "Dense UV roundtrip changed samples"
            atomic_save(template, options.output / f"layout-{options.shard}.pt")
            print(json.dumps({
                "teacher_sha256": teacher_hash, "gaussians": len(dense), "patches": layout.num_tokens,
                "patch_size": options.patch_size, "attributes_per_sample": dense.shape[-1],
                "charts": [{"size": c["size"], "tokens": c["tokens"], "samples": c["samples"]} for c in layout.islands],
            }), flush=True)
        if len(dense) != template["gaussian_count"] or not torch.equal(
            canonical["xyz"].reshape(-1, 3).float(), template["anchors"].cuda()
        ):
            raise ValueError("Teacher changed canonical Gaussian anchors or ordering")
        stored = dense.half()
        if not stored.isfinite().all():
            raise FloatingPointError("Canonical parameters exceeded the cache dtype")
        if count == 0:
            targets = ~batch["input_view_mask"][0]
            target_batch = slice_batch_views(batch, targets)
            target_batch["image_paths"] = [batch["image_paths"][i] for i in targets.nonzero().flatten().tolist()]
            original = {key: canonical[key] for key in ("xyz", "offset_xyz", "rotation", "scale", "opacity", "sh")}
            recovered = unpack_attributes(stored, template)
            renders = [
                render_in_raw_space(model, target_batch, gs, None, torch.device("cuda"), max_render_height=512)
                for gs in (original, recovered)
            ]
            errors = [
                float((a["render_result"]["body"]["image"] - b["render_result"]["body"]["image"]).square().mean())
                for a, b in zip(*renders, strict=True)
            ]
            if max(errors) > 1e-4:
                raise ValueError(f"Cache quantization altered the canonical render: {errors}")
            print("Canonical cache RGB roundtrip MSE", errors, flush=True)
            del original, recovered, renders, target_batch
        row = {
            **metadata, "capture_index": index, "seed": seed, "split": split,
            "teacher_sha256": teacher_hash, "attributes": stored.cpu(), "images": rgb,
            "student_cameras": [metadata["reference_cameras"][i] for i in range(len(rgb))],
        }
        if protocol_digest:
            row.update(protocol_sha256=protocol_digest, outfit=str(ordinal))
            del row["images"], row["student_cameras"]  # B4 selects its own reference online.
        atomic_save(row, path)
        print(json.dumps({
            "sample": str(path.relative_to(options.output)), "capture": metadata["capture"],
            "frame": metadata["timestamp"], "references": len(metadata["reference_cameras"]),
            "seconds": time.monotonic() - tick,
        }), flush=True)
        count += 1
        del row, batch, canonical, dense, stored
    print(f"Shard {options.shard} finished, wrote {count} targets", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/ARGAvatar-Final.yaml")
    p.add_argument("--database", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--teacher-views", type=int, default=12)
    p.add_argument("--train-per-dataset", type=int, default=128)
    p.add_argument("--val-per-dataset", type=int, default=4)
    p.add_argument("--capture-protocol", type=Path, help="Use the exact B4 MVHumanNet++ train and val IDs")
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    if args.patch_size < 1 or args.teacher_views < 2 or not 0 <= args.shard < args.shards:
        p.error("Specify a positive patch size, at least two teacher views, and a valid shard")
    export(args)
