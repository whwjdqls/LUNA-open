"""Apply the LHM++ raw-frame demo's U2Net mask to selected source images."""
import json
import sys
from pathlib import Path

import cv2
from rembg import new_session, remove

def main(root, scenes):
    session = new_session("u2net", providers=["CPUExecutionProvider"])
    for scene in scenes:
        samples = json.loads((root / "prep/neu" / scene / "manifest.json").read_text())
        dest = root / "lhm_track_fp32/source_crop_study/rembg" / scene
        dest.mkdir(parents=True, exist_ok=True)
        for i, row in enumerate(samples["observations"][:6]):
            image = cv2.imread(row["path"])
            alpha = remove(image, session=session)[:, :, 3]
            assert alpha.max() > 127 and cv2.imwrite(str(dest / f"{i}.png"), alpha)
        print(scene, flush=True)

if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
