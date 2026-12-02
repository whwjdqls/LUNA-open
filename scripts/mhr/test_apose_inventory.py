"""Index overlapping DNA A-pose exports under their own capture and timestamp IDs."""

import json
import sys

import cv2
import h5py
import numpy as np
from captures import Capture
from inventory import main


def test_apose_and_motion_with_same_subject(tmp_path, monkeypatch):
    success, jpeg = cv2.imencode(".jpg", np.ones((16, 16, 3), dtype=np.uint8))
    assert success

    def source(root, relative, cameras):
        path = root / "Part 4" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as h:
            for cam in cameras:
                cal = h.create_group(f"Camera_Parameter/{cam:02d}")
                for name, value in (("K", np.eye(3)), ("RT", np.eye(4)), ("D", np.zeros(5))):
                    cal.create_dataset(name, data=value)
                group = "Camera_12mp" if cam >= 48 else "Camera_5mp"
                for time in (2, 5):
                    h.create_dataset(f"{group}/{cam}/color/{time}", data=jpeg)

    lhs, rhs = tmp_path / "full", tmp_path / "subset"
    path = "dna_rendering_part4_apose/apose_main/0382_apose02.smc"
    source(lhs, path, (0, 1, 49))
    source(rhs, path, (1, 7))
    source(lhs, "dna_rendering_part4_main/0382_02.smc", (0, 1))
    manifest = tmp_path / "captures.json"
    monkeypatch.setattr(
        sys, "argv", ["inventory", "--dna", str(lhs), "--dna", str(rhs), "--output", str(manifest)]
    )
    main()
    rows = {r["key"]: r for r in json.loads(manifest.read_text())}
    assert set(rows) == {"dna/4/0382_apose02", "dna/4/0382_02"}
    with Capture(rows["dna/4/0382_apose02"]) as c:
        assert set(c.frames) == {2, 5}
        assert set(c.frames[5]) == {0, 1, 7, 49}
        for cam in c.frames[2]:
            pixels, mask, _, _ = c.pixels(2, cam)
            assert pixels.shape == (16, 16, 3) and mask is None
