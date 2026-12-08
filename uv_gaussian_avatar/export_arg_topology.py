"""Export the pinned ARG raster-to-MHR correspondence used to animate B4 targets."""
import argparse
from pathlib import Path

import torch
from scripts.inference import infer_argavatar as arg


@torch.no_grad()
def export(args):
    arg.set_gaussian_type("3d")
    config = arg.load_config(args.config)
    model = arg.setup_model_sam3d(config, arg.resolve_sam3d_cfg(config, args.config), torch.device("cuda"))
    topology = model.uv_encoding.sample_topology
    rig = model.mhr_animatable_gs
    indices = rig.faces[topology.face_ids].long()
    weights = topology.bary_coords.float()
    anchors = (rig.query_points[indices] * weights[..., None]).sum(-2)
    layout = torch.load(args.layout, weights_only=True, map_location="cpu")
    torch.testing.assert_close(anchors.cpu(), layout["anchors"], atol=2e-6, rtol=0)
    output = dict(triangles=indices.cpu(), barycentric=weights.cpu(), vertices=rig.query_points.cpu(),
                  faces=rig.faces.cpu(), teacher_sha256=layout["teacher_sha256"])
    temp = args.output.with_suffix(".tmp")
    torch.save(output, temp)
    temp.replace(args.output)
    print("Verified teacher anchor correspondence", tuple(indices.shape), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/ARGAvatar-Final.yaml")
    p.add_argument("--layout", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    export(p.parse_args())
