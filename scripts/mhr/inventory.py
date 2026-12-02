"""Index local take folders, packed 4D-DRESS takes, paired DNA SMCs, and MVHumanNet++ outfits."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re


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
    for root in args.dna:
        for rgb in sorted(root.glob("Part */*_main/*.smc")):
            part = int(rgb.parents[1].name.split()[-1])
            annotations = (
                rgb.parents[1]
                / f"dna_rendering_part{part}_annotations"
                / (rgb.stem + "_annots.smc")
            )
            if annotations.is_file():
                add(
                    f"dna/{part}/{rgb.stem}",
                    kind="dna",
                    path=str(rgb),
                    annotations=str(annotations),
                )
    for manifest in args.dna_manifest:
        for row in json.loads(manifest.read_text())["captures"]:
            source = dict(kind="dna", path=row["rgb"], annotations=row["calibration"])
            # Replace the direct pair with its superset if crop masks add more observations.
            if source in groups[row["key"]]:
                groups[row["key"]].remove(source)
            add(row["key"], **source, mask_pack=row["mask_pack"])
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
