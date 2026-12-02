"""Independent timestamps retain their own parameters, observations and saved records."""

from types import SimpleNamespace

import numpy as np
import torch
from fit_framewise import FrameProblem, fit_to_storage, solve_frames


def test_solver_keeps_independent_rows():
    def layer(params, keypoints_only):
        assert keypoints_only
        return {"pred_keypoints_3d": params["pose"] * params["shape"] + params["scale"]}

    def reprojection(target, weight, prediction, K, camera_to_world):
        difference = prediction * K[:, 0, 0, None] + camera_to_world[:, 0, 3, None] - target
        return (difference.square() * weight).sum() / weight.sum()

    nv = SimpleNamespace(opt_params_to_mhr_inputs=lambda x: x, reprojection_error=reprojection)

    def problem(views, seed):
        g = torch.Generator().manual_seed(seed)
        cams = torch.eye(4).repeat(views, 1, 1)
        cams[:, 0, 3] = torch.randn(views, generator=g)
        initial = {key: torch.randn(1, 3, generator=g) for key in ("shape", "pose", "scale")}
        return FrameProblem(
            initial,
            torch.randn(views, 3, generator=g),
            torch.rand(views, 1, generator=g),
            torch.eye(3).repeat(views, 1, 1),
            cams,
            torch.empty(0),
            {},
        )

    problems = [problem(4, 1), problem(16, 2), problem(7, 3)]
    baseline = [solve_frames([p], nv, layer, 10)[0] for p in problems]
    batched = solve_frames(problems, nv, layer, 10)
    for old, new in zip(baseline, batched, strict=True):
        for name in old:
            torch.testing.assert_close(old[name], new[name], rtol=0, atol=1e-7)


def test_batched_save_retries_singletons_and_preserves_frame_names(tmp_path):
    def fit(frames):
        if 9 in frames:
            raise ValueError("Incorrect calibration in frame 9")
        return [dict(camera_ids=[0, 4], frame=f, frame_batch_size=len(frames)) for f in frames]

    ids = [1, 9, 10, 16, "A-34"]
    pending = ((t, tmp_path / (str(t) + ".npz")) for t in ids)
    assert list(fit_to_storage(pending, 3, fit)) == [(t, t != 9) for t in ids]
    assert not (tmp_path / "9.npz").exists()
    for t, size in [(1, 1), (10, 1), (16, 2), ("A-34", 2)]:
        with np.load(tmp_path / (str(t) + ".npz")) as record:
            assert int(record["frame_batch_size"]) == size
            assert record["frame"].item() == t


def test_view_batch_threshold_preserves_independent_camera_sets(monkeypatch):
    import fit_framewise as fw

    capture = SimpleNamespace(frames={4: list(range(16)), 7: list(range(47)), 9: list(range(60))})
    monkeypatch.setattr(
        fw, "prepare_frame", lambda cap, frame, est, nv, layer, det, batch: (frame, batch)
    )
    monkeypatch.setattr(
        fw, "solve_frames", lambda problems, nv, layer, steps: [None] * len(problems)
    )
    monkeypatch.setattr(fw, "finish_frame", lambda p, *args: p)
    args = capture, [4, 7, 9], None, None, None, None, 200
    assert fw.fit_frames(*args, view_batch_size=4, view_batch_min_cameras=47) == [
        (4, 1),
        (7, 4),
        (9, 4),
    ]
    assert fw.fit_frames(*args, view_batch_size=4) == [(4, 4), (7, 4), (9, 4)]
    capture.frames[10] = list(range(16))
    capture.frames[11] = list(range(15))
    capture.has_mask = lambda frame, camera: (frame, camera) != (10, 15)
    result = fw.fit_frames(
        capture,
        [4, 7, 9, 10, 11],
        *args[2:],
        view_batch_size=4,
        view_batch_min_cameras=47,
        view_batch_masked_camera_count=16,
    )
    assert result == [(4, 4), (7, 4), (9, 4), (10, 1), (11, 1)]


def test_crop_batches_preserve_frame_camera_order_and_skip_invalid_masks(monkeypatch):
    import sys

    import fit_framewise as fw

    def view(frame, camera):
        if (frame, camera) == (7, 1):
            return None
        # Include the timestamp in the image and use varying image widths.
        return np.full((1, camera + 1, 3), frame), [camera], camera + 20, frame + 50

    calls = []

    def predict(estimator, views, *, group_keypoint_prompts):
        assert estimator == "model" and group_keypoint_prompts
        values = [(int(rgb[0, 0, 0]), bbox[0], K, E) for rgb, bbox, K, E in views]
        calls.append(values)
        return values

    monkeypatch.setitem(sys.modules, "sam_views", SimpleNamespace(estimate_views=predict))
    out = fw.predict_masked_frames(
        SimpleNamespace(view=view), {3: [1, 4], 7: [1, 2], 8: [5]}, "model", 3, True
    )
    assert list(out) == [3, 7, 8]
    assert [len(c) for c in calls] == [3, 1]
    for frame, cameras in {3: [1, 4], 7: [2], 8: [5]}.items():
        for entry, camera in zip(out[frame], cameras, strict=True):
            c, size, bbox, K, E, source, prediction, batch = entry
            assert c == bbox[0] == camera and size == (camera + 1, 1) and source == "mask"
            assert prediction == (frame, camera, K, E)
            assert batch == (1 if frame == 8 else 3)


def test_partial_mask_frame_keeps_original_preparation_between_packed_frames(monkeypatch):
    import fit_framewise as fw

    cap = SimpleNamespace(
        frames={1: [4, 1], 2: [9, 3], 3: [8, 2]}, has_mask=lambda t, c: (t, c) != (2, 9)
    )

    def pack(cap, by_frame, estimator, size, prompts):
        assert by_frame == {1: [1, 4], 3: [2, 8]} and size == 4
        return {f: [f] for f in by_frame}

    def prepare(cap, frame, est, nv, layer, detector, size, *, masked_observations=None):
        assert masked_observations == (None if frame == 2 else [frame])
        return SimpleNamespace(frame=frame, metadata={})

    monkeypatch.setattr(fw, "predict_masked_frames", pack)
    monkeypatch.setattr(fw, "prepare_frame", prepare)
    monkeypatch.setattr(fw, "solve_frames", lambda problems, *args: list(range(len(problems))))
    monkeypatch.setattr(fw, "finish_frame", lambda p, *args: (p.frame, p.metadata))
    assert fw.fit_frames(
        cap, [1, 2, 3, 2], None, None, None, None, 200, view_batch_size=2, sam_crop_batch_size=4
    ) == [(1, {"sam_crop_batch_limit": 4}), (2, {}), (3, {"sam_crop_batch_limit": 4}), (2, {})]
