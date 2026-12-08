"""Render matched reference, bind-pose orbit, and held-out posed views from a B4 checkpoint."""
import json
import random
import shutil
import subprocess

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from luna_open.official_mvh import atomic_json
from .evaluate_uv_flow import HISTORICAL, target_groups
from .fit import render, stack_views
from .flow_targets import setup
from .render_diffusion import RenderDiffusion
from .representation import PosedSurface
from .train_render_diffusion import contract, render_diffusion_parser, restore, seeded_noise
from .train_wan_mvh import CaptureProtocol
from .uv_flow import FlowNetwork, NativeFeatureDecoder
from .visualize import as_rgb, orbit_views, panel
from .wan_avatar import animate_prediction


def byte_image(tensor):
    return as_rgb(tensor.detach().cpu().numpy())


def make_clip(path, ref, frames, posed, targets, cameras):
    import imageio_ffmpeg
    encoder = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    w, h = 300, 394
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    ref = Image.fromarray(ref)
    with subprocess.Popen([encoder, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{4*w}x{h+38}", "-r", "12", "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-threads", "2", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-y", str(path)], stdin=subprocess.PIPE) as proc:
        for i, canonical in enumerate(frames):
            j = i * len(posed) // len(frames)
            canvas = Image.new("RGB", (w*4,h+38), "white")
            draw = ImageDraw.Draw(canvas)
            for index, (label, im) in enumerate((("Input photo", ref.copy()),
                    ("Canonical avatar", Image.fromarray(canonical)),
                    (f"Posed avatar · cam {cameras[j]}", Image.fromarray(posed[j])),
                    (f"Capture · cam {cameras[j]}", Image.fromarray(targets[j])))):
                im.thumbnail((w-4,h), Image.Resampling.LANCZOS)
                draw.text((index*w+8,7),label,font=font,fill="black")
                canvas.paste(im,(index*w+(w-im.width)//2,36+(h-im.height)//2))
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("H.264 encoding failed")


@torch.no_grad()
def gallery(args):
    cfg = setup(args)
    destination = args.output
    args.output = destination / f"worker-{args.shard}"
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = CaptureProtocol(args, cfg)
    model = RenderDiffusion(FlowNetwork(args, protocol.layout), NativeFeatureDecoder(protocol), 4).cuda().eval()
    step = restore(args.checkpoint, model, None, contract(args, cfg, protocol))
    if step != 20000 or args.steps != 4:
        raise ValueError("Expected the final four-step B4 checkpoint")
    ids = random.Random(1207).sample([oid for oid in protocol.data["val"].ids if oid not in HISTORICAL],9)
    for outfit in ids[args.shard::3]:
        sel = protocol.fixed[outfit]
        ref = protocol.fixed_reference(outfit, sel["references"][0])
        cond = model.transformer.encoder.encode_image(ref["body"].cuda())[None]
        fields, _, _ = model(cond, seeded_noise(cond, protocol.layout.num_tokens, 331))
        ref_img = byte_image(ref["body"].permute(1,2,0))
        ref_camera, ref_stamp = ref["observation"]
        body = protocol.body.records([protocol.data["val"].body(outfit, ref_stamp)], "cuda")
        verts, _ = protocol.body.mesh(protocol.bind_pose, body["betas"], torch.zeros_like(body["expression"]))
        bind = protocol.atlas.sample(verts[0])
        identity = bind.new_zeros(len(bind),4)
        identity[:,0] = 1
        canonical = animate_prediction(fields, PosedSurface(bind,identity))
        orbit_size = (430, 430)
        cams = orbit_views(canonical.means, orbit_size, list(range(0,360,5)))
        orbit = []
        for i in range(0,72,4):
            view = {k:v[i:i+4] for k,v in cams.items()}
            rgb,_ = render(canonical, view, orbit_size)
            orbit.extend(byte_image(rgb))
        groups = target_groups(sel)
        # Use a separate pose from the input photo when available.
        stamp = next((t for t in groups if t != ref_stamp),next(iter(groups)))
        pairs = [(c,stamp) for c in range(16)]
        _, surfaces, views = protocol.load_outfit("val",outfit,ref,[stamp],pairs)
        posed = animate_prediction(fields,PosedSurface(surfaces.anchors[0],surfaces.rotation[0]))
        predictions, captures = [], []
        for i in range(0,len(views),4):
            batch = stack_views(views[i:i+4])
            prediction,_ = render(posed,batch,protocol.size)
            predictions.extend(byte_image(prediction))
            captures.extend(byte_image(batch["rgb"]))
        # Order the original camera views around the subject by rig azimuth.
        ext = torch.stack([v["world_to_camera"] for v in views]).float()
        eye = torch.linalg.inv(ext)[:,:3,3]
        up = torch.nn.functional.normalize(-ext[:,1,:3].mean(0),dim=0)
        radial = eye - eye.mean(0)
        radial = radial - (radial @ up)[:,None] * up
        axis = torch.nn.functional.normalize(radial[2],dim=0)
        azimuth = torch.atan2(radial @ torch.linalg.cross(up,axis),radial @ axis)
        order = torch.remainder(azimuth,2*torch.pi).argsort().tolist()
        idx = order.index(2)
        order = order[idx:] + order[:idx]
        out = destination / outfit
        out.mkdir(exist_ok=True)
        panel([[("Input photo",ref_img),("Canonical · front",orbit[0]),("Canonical · back",orbit[36]),
                ("Posed · cam 2",predictions[2]),("Capture · cam 2",captures[2])]],
              title=f"Outfit {outfit}", subtitle=f"Reference camera {ref_camera}, frame {ref_stamp}    ·    Posed frame {stamp}",
              thumbnail=(245,338)).save(out/"comparison.jpg",quality=93)
        make_clip(out/"orbit.mp4",ref_img,orbit,[predictions[i] for i in order],[captures[i] for i in order],order)
        # Confirm the exact held-out camera/frame projection against its saved final-checkpoint metric.
        rgb = torch.from_numpy(predictions[2]).float()/255
        target = torch.from_numpy(captures[2]).float()/255
        psnr = float(-10*torch.log10((rgb-target).square().mean()))
        score = json.loads((args.baseline_validation/f"{outfit}-seed-331.json").read_text())
        expected = next(v["metrics"]["psnr"] for v in score["frames"] if v["time"]==stamp and v["camera"]==2)
        if abs(psnr-expected) > .15:
            raise ValueError(f"{outfit} camera 2 differs from archived evaluation: {psnr} vs {expected}")
        atomic_json(out/"sample.json",dict(outfit=outfit,step=step,seed=331,reference_camera=ref_camera,
                    reference_frame=ref_stamp,posed_frame=stamp,camera_order=order,check_psnr=psnr,
                    archived_psnr=expected))
        print(outfit,step,psnr,expected,flush=True)
    protocol.pool.shutdown()
    protocol.detector.db.close()


if __name__ == "__main__":
    from pathlib import Path
    parser = render_diffusion_parser()
    parser.add_argument("--shard",type=int,choices=range(3),required=True)
    parser.add_argument("--baseline-validation",type=Path,required=True)
    gallery(parser.parse_args())
