import gzip
import json

import numpy as np
import pytest
import torch

from arg_pose import FramewiseFitStore, camera_pose


def test_per_capture_choice_is_stable_for_an_open_dataset(tmp_path):
    frame = "dna/1/take/000003.npz"
    manifest = tmp_path / "_provenance" / "preferred-captures.json"
    original = FramewiseFitStore(tmp_path)
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({"version": 1, "captures": {"dna/1/take": {"directory": "wide/take"}}}))
    preferred = FramewiseFitStore(tmp_path)
    assert preferred.path(frame) == tmp_path / "wide/take/000003.npz"
    assert preferred.path("mvh/test/other/apose.npz") == tmp_path / "mvh/test/other/apose.npz"
    assert preferred.path(tmp_path / frame) == tmp_path / frame
    assert original.path(frame) == FramewiseFitStore(tmp_path, use_preferred=False).path(frame) == tmp_path / frame
    manifest.unlink()
    assert preferred.path(frame) == tmp_path / "wide/take/000003.npz"


def test_verified_frames_match_selected_fit_camera_membership(tmp_path):
    capture = "mvh/train/outfit"
    default = {"path": "dress/take/000002.npz", "frame": "2", "camera_ids": [4, 28]}
    rows = [default] + [
        {"path": f"{capture}/{stem}.npz", "frame": frame, "camera_ids": [1, 3],
         "unused_camera_ids": [2, 4], "intentionally_unselected_camera_ids": [2, 4],
         "group_keypoint_prompts": True}
        for stem, frame in [("000003", "3"), ("A-100", "A-100")]
    ]
    prov = tmp_path / "_provenance"
    prov.mkdir()
    with gzip.open(prov / "verified-fits.jsonl.gz", "wt") as index:
        for row in rows:
            index.write(json.dumps(row) + "\n")
    (prov / "preferred-captures.json").write_text(json.dumps({
        "version": 1, "captures": {capture: {"directory": "wider/take"}}
    }))
    directory = tmp_path / "wider/take"
    directory.mkdir(parents=True)
    np.savez(directory / "000003.npz", camera_ids=[4, 3, 2, 1], available_camera_ids=[1, 2, 3, 4])
    np.savez(directory / "A-100.npz", camera_ids=[3, 1], available_camera_ids=[1, 2, 3, 4],
             selected_camera_ids=[1, 2, 3], group_keypoint_prompts=True)
    store = FramewiseFitStore(tmp_path)
    assert store.capture_path(capture) == directory
    untouched, wide, partial = list(store.verified_frames())
    assert untouched == default
    assert wide == {"path": rows[1]["path"], "frame": "3", "camera_ids": [4, 3, 2, 1]}
    assert partial == {**rows[2], "camera_ids": [3, 1], "intentionally_unselected_camera_ids": [4]}
    assert list(FramewiseFitStore(tmp_path, use_preferred=False).verified_frames()) == rows

    capture_index = prov / "restored" / "take.jsonl.gz"
    capture_index.parent.mkdir()
    with gzip.open(capture_index, "wt") as index:
        index.write(json.dumps(rows[1]) + "\n")
    assert list(store.verified_frames(capture_index.relative_to(prov))) == [wide]


def test_factorized_camera_from_early_frame_record(tmp_path):
    path = tmp_path / "000011.npz"
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
    np.savez(
        path,
        schema_version=1,
        has_pose=True,
        is_factorized=1,
        camera_ids=[52, 4],
        cam_rot=np.stack([np.eye(3), rotation]),
        pred_cam_t=[[0, 0, 1], [2, 3, 4]],
        mhr_model_params=np.r_[np.zeros(6), np.arange(198)],
        hand=np.arange(108),
        scale=np.arange(28),
        shape=np.arange(45),
    )
    with np.load(path, allow_pickle=False) as fit:
        pose = camera_pose(fit, 4)
        for field in ("mhr_model_params", "shape", "hand", "scale"):
            torch.testing.assert_close(pose[field], torch.tensor(fit[field], dtype=torch.float32))
        with pytest.raises(ValueError, match="camera 0"):
            camera_pose(fit, 0)

    assert pose["has_pose"].item() and pose["is_factorized"].item() == 1
    torch.testing.assert_close(pose["cam_rot"], torch.from_numpy(rotation))
    torch.testing.assert_close(pose["pred_cam_t"], torch.tensor([2.0, 3.0, 4.0]))
    torch.testing.assert_close(pose["cam_trans"], torch.zeros(3))
    torch.testing.assert_close(pose["face"], torch.zeros(72))
