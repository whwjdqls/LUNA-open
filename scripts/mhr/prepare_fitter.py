"""Install the calibrated fitter adapter from an unmodified, pinned NVIDIA checkout."""

import argparse
import hashlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_to_data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    modules = args.video_to_data / "reconstruction/modules"
    source = modules / "v2d_sam3d_body/lib"
    upstream = args.output / "upstream"
    upstream.mkdir(parents=True, exist_ok=True)
    files = [
        (
            source / "mv_optimize_mhr_params.py",
            "7d4d709d12389bdf7ab44081aa5f2d0d1d84db764886703d18a80e43d73f11e0",
        ),
        (
            source / "renderer_gpu.py",
            "32fa90cd701399148a2a6a702e4efb149e3b753878027ef1016bc30bed1a6324",
        ),
        (
            source / "visibility.py",
            "dae9ad663d946170c2519cb562069f2f3ce2c039b94e20c0b13cc363cb89e502",
        ),
        (
            modules / "v2d_mv/math/torch_fn.py",
            "83aa91c0a8a04b171d877720114ea56ba54d426461dd4cd6ff017a14a28bc9f8",
        ),
    ]
    for path, digest in files:
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected source revision for {path}")
        text = data.decode()
        if path.name == "mv_optimize_mhr_params.py":
            imports = text[
                text.index("from pytorch3d.transforms import") : text.index("import torch\n")
            ]
            source_body = text[text.index("DEVICE = ") : text.index("def temporal_smoothness(")]
            upstream_root = (
                "matrix_to_euler_angles(\n"
                '            rotation_6d_to_matrix(opt_params["global_rot_6d"]), "ZYX"\n'
                "        )"
            )
            if source_body.count(upstream_root) != 1:
                raise ValueError("Could not identify the optimizer root conversion")
            source_body = source_body.replace(
                upstream_root, 'matrix_to_zyx(rotation_6d_to_matrix(opt_params["global_rot_6d"]))'
            )
            header = text[: text.index("import math")]
            output = header + "import numpy as np\nimport torch\n" + imports
            output += "from sam_3d_body.models.modules import mhr_utils\n"
            output += "from upstream.torch_fn import geman_mcclure_distance, l2_distance, reproject, reproject_multiview, se3_inv\n"
            output += "from mhr_joint_tables import install_tables\ninstall_tables(mhr_utils)\n"
            output += "from root_rotation import matrix_to_zyx\n"
            (args.output / "nvidia_core.py").write_text(output + source_body)
        elif path.name == "visibility.py":
            # Only the GPU raycast routine is called by the fitter.
            start = text.index("def compute_keypoint_visibility_raycast_gpu(")
            body = (
                text[: text.index("from v2d.mv.math.numpy_fn")]
                + "ZBUF_EPS = 0.005\n\n"
                + text[start:]
            )
            (upstream / "visibility_local.py").write_text(body)
        else:
            (upstream / path.name).write_bytes(data)


if __name__ == "__main__":
    main()
