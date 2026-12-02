"""Index local take folders, packed 4D-DRESS takes, paired DNA SMCs, and MVHumanNet++ outfits."""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dna", type=Path, action="append", default=[], help="Root containing Part N folders"
    )
    parser.add_argument(
        "--dress",
        type=Path,
        action="append",
        default=[],
        help="Root containing original Capture folders",
    )
    parser.add_argument("--dress-packs", type=Path, action="append", default=[])
    parser.add_argument("--mvh", type=Path, help="Root containing train and test folders")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dna-manifest", type=Path, action="append", default=[])
    parser.add_argument(
        "--unavailable-json", type=Path, help="Record local SMCs without readable calibrated RGB"
    )
    args = parser.parse_args()
    groups = defaultdict(list)

    def add(key, **source):
        if source not in groups[key]:
            groups[key].append(source)

    for root in args.dress:
        for calibration in sorted(root.glob("*/*/Take*/Capture/cameras.pkl")):
            capture = calibration.parent
            subject, outfit, take = capture.parts[-4:-1]
            add(
                f"dress/{subject}_{outfit.lower()}_{int(take[4:])}", kind="dress", path=str(capture)
            )
    for root in args.dress_packs:
        for pack in sorted(root.glob("*.zip")):
            if re.fullmatch(r"\d+_(inner|outer)_\d+", pack.stem):
                add("dress/" + pack.stem, kind="dress_zip", path=str(pack))
    released = [
        row
        for manifest in args.dna_manifest
        for row in json.loads(manifest.read_text())["captures"]
    ]
    known = {row["rgb"]: row["calibration"] for row in released}
    unavailable = {}
    for root in args.dna:
        motion = root.glob("Part */*_main/*.smc")
        apose = root.glob("Part */*_apose/apose_main/*.smc")
        for rgb in sorted([*motion, *apose]):
            # A-pose RGB archives are nested one directory below the motion layout.
            part_root = rgb.parents[2] if rgb.parent.name == "apose_main" else rgb.parents[1]
            part = int(part_root.name.split()[-1])
            annotations = (
                part_root / f"dna_rendering_part{part}_annotations" / (rgb.stem + "_annots.smc")
            )
            if not annotations.is_file():
                if str(rgb) in known:
                    annotations = Path(known[str(rgb)])
                else:
                    import h5py

                    try:
                        with h5py.File(rgb, "r") as f:
                            if len(f["Camera_Parameter"]) < 2 or len(f["Camera_5mp"]) < 2:
                                raise ValueError("Fewer than two RGB or calibrated cameras")
                            # A truncated HDF5 stub can have intact root metadata.
                            colors = next(iter(f["Camera_5mp"].values()))["color"]
                            encoded = colors[next(iter(colors))]
                            import cv2

                            if (
                                encoded.size < 32
                                or cv2.imdecode(encoded[()], cv2.IMREAD_REDUCED_COLOR_8) is None
                            ):
                                raise ValueError("Unreadable encoded color frame")
                    except (KeyError, RuntimeError, OSError, ValueError, StopIteration) as error:
                        unavailable[str(rgb)] = str(error)
                        continue
                    annotations = rgb
            add(f"dna/{part}/{rgb.stem}", kind="dna", path=str(rgb), annotations=str(annotations))
    for row in released:
        source = dict(kind="dna", path=row["rgb"], annotations=row["calibration"])
        if source in groups[row["key"]]:
            groups[row["key"]].remove(source)
        add(row["key"], **source, mask_pack=row["mask_pack"])
    if args.unavailable_json:
        args.unavailable_json.write_text(json.dumps(unavailable, indent=2) + "\n")
    if unavailable:
        print(f"{len(unavailable)} unpaired SMCs lack readable calibrated RGB", file=sys.stderr)
    if args.mvh:
        for split in ("test", "train"):
            for outfit in sorted((args.mvh / split).iterdir()):
                if outfit.is_dir() and (outfit / "cameras").is_dir():
                    add(f"mvh/{split}/{outfit.name}", kind="mvh", path=str(outfit))

    rows = []
    for key, sources in groups.items():
        rows.append(
            dict(key=key, **sources[0])
            if len(sources) == 1
            else dict(key=key, kind="union", sources=sources)
        )
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
