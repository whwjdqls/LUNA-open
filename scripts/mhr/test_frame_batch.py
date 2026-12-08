"""Independent timestamps retain their own parameters, observations and saved records."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fit_framewise import FrameProblem, fit_to_storage, solve_frames


@pytest.mark.parametrize("size,workers", [(1, 1), (4, 4)])
def test_detector_seeds_keep_camera_priority_after_two_failed_detections(size, workers):
    from fit_framewise import detector_seeds

    visited = []
    groups = []

    def pixels(frame, camera):
        assert frame == 23
        visited.append(camera)
        return camera, None, camera + 20, frame + 50

    def box(image):
        return None if image in (9, 4) else [image]

    def boxes(images):
        groups.append(images)
        return [box(im) for im in images]

    order = [9, 3, 4, 8, 2, 7, 1]
    seeds = detector_seeds(SimpleNamespace(pixels=pixels), 23, order,
                           SimpleNamespace(box=box, boxes=boxes), 4, size, workers)
    assert sorted(visited) == sorted(order[:6])
    assert [c for c, _, _ in seeds] == [3, 8, 2, 7]
    assert all(data == (c, [c], c + 20, 73) and source == "detector" for c, data, source in seeds)
    assert groups == ([] if size == 1 else [[9, 3, 4, 8], [2, 7]])


@pytest.mark.parametrize("initial, expected_retry", [({3}, [7, 9]), ({3, 7}, [])])
def test_retry_boxes_only_on_missed_views_at_same_timestamp(initial, expected_retry):
    from fit_framewise import independent_seeds, PersonDetector

    calls = []

    class Detector(PersonDetector):
        def box(self, camera):
            calls.append((camera, self.image_size))
            found = initial if self.image_size == 640 else {7, 9}
            return [camera] if camera in found else None

    def pixels(frame, camera):
        assert frame == 8
        return camera, None, None, None

    detector = Detector(None)
    seeds, retried = independent_seeds(SimpleNamespace(pixels=pixels), 8, [3, 7, 9],
                                       detector, 0, 1, 1)
    assert retried == expected_retry
    assert [c for c, _, _ in seeds] == sorted(initial.union(expected_retry))
    assert [c for c, size in calls if size == 960] == expected_retry
    assert detector.image_size == 640


def test_mixed_resolution_detection_keeps_individual_letterboxes(monkeypatch):
    from fit_framewise import PersonDetector

    detector = PersonDetector(None)
    images = [np.zeros((6, 5, 3)), np.zeros((5, 6, 3))]
    monkeypatch.setattr(detector, "_predict", lambda rgb: [rgb.shape])
    assert detector.boxes(images) == [im.shape for im in images]


@pytest.mark.parametrize("initial_views,extra_views", [([1], [4]), ([1], []), ([1, 7], [])])
def test_prepare_frame_recovers_missing_camera_seeds(monkeypatch, initial_views, extra_views):
    import sys

    import fit_framewise as fw

    prediction = dict(
        pred_keypoints_3d=torch.zeros(1, 3), pred_cam_t=torch.zeros(3),
        pred_vertices=torch.zeros(3, 3), pred_keypoints_2d=torch.zeros(1, 2),
    )
    monkeypatch.setitem(sys.modules, "sam_views", SimpleNamespace(
        SAM_FIELDS=tuple(prediction), estimate_views=lambda _, views: [prediction] * len(views),
    ))
    monkeypatch.setitem(sys.modules, "upstream.visibility_local", SimpleNamespace(
        compute_keypoint_visibility_raycast_gpu=lambda *args: torch.ones(1, 1),
    ))
    monkeypatch.setitem(sys.modules, "world_root", SimpleNamespace(
        world_init=lambda *args: ({}, {"after_max_m": 0.0}),
    ))
    monkeypatch.setattr(fw, "gpu", torch.as_tensor)
    monkeypatch.setattr(fw, "joint_errors", lambda *args: torch.zeros(1))

    camera_sets = []
    high_resolution_sets = []
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    view = (image, np.zeros((1, 4)), np.eye(3), np.eye(4))

    def independent_seeds(capture, frame, candidates, *args):
        assert frame == 27
        camera_sets.append(candidates)
        found = initial_views if candidates == [1, 7] else extra_views
        return [(camera, view, "detector") for camera in found], []

    monkeypatch.setattr(fw, "independent_seeds", independent_seeds)

    def detector_seeds(capture, frame, candidates, detector, *args):
        assert frame == 27
        assert detector.image_size == 1600
        high_resolution_sets.append(candidates)
        return [(4, view, "detector")]

    monkeypatch.setattr(fw, "detector_seeds", detector_seeds)
    capture = SimpleNamespace(
        row={"key": "dna/test"}, frames={27: [1, 4, 7, 10]}, camera_limit=2,
        selected_cameras=lambda frame: [1, 7], has_mask=lambda frame, camera: False,
        view=lambda *args: None, extrinsic=lambda *args: np.eye(4),
    )
    nv = SimpleNamespace(
        extract_mhr_inputs=lambda params: params, average_mhr_inputs=lambda params: params[0],
        build_robust_initial_mhr_inputs=lambda layer, seed, params: seed,
        mhr_inputs_to_opt_params=lambda params: params,
    )

    def layer(params):
        return {"pred_vertices": torch.zeros(1, 3, 3)}

    layer.faces = None
    detector = fw.PersonDetector(None)
    fitted = fw.prepare_frame(capture, 27, None, nv, layer, detector, 4)
    assert detector.image_size == 640
    if len(initial_views) == 1:
        assert camera_sets == [[1, 7], [4, 10]]
        assert fitted.metadata["selected_camera_ids"] == [1, 4, 7, 10]
        assert fitted.metadata["camera_ids"] == [1, 4]
        assert fitted.metadata["camera_limit"] == 4
    else:
        assert camera_sets == [[1, 7]]
        assert fitted.metadata["selected_camera_ids"] == [1, 7]
        assert fitted.metadata["camera_ids"] == [1, 7]
        assert fitted.metadata["camera_limit"] == 2
    if len(initial_views) == 1 and not extra_views:
        assert high_resolution_sets == [[7, 4, 10]]
        assert fitted.metadata["detector_1600_camera_ids"].tolist() == [4]
    else:
        assert not high_resolution_sets
        assert "detector_1600_camera_ids" not in fitted.metadata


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


@pytest.mark.parametrize("workers", [1, 4])
def test_crop_batches_preserve_frame_camera_order_and_skip_invalid_masks(monkeypatch, workers):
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
        SimpleNamespace(view=view), {3: [1, 4], 7: [1, 2], 8: [5]}, "model", 3, True, workers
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

    def pack(cap, by_frame, estimator, size, prompts, workers):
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


def test_prefetch_finishes_reads_before_propagating_inference_failure(monkeypatch):
    import sys
    from threading import Event

    import fit_framewise as fw

    started, release, finished = Event(), Event(), Event()

    def view(frame, camera):
        if camera == 2:
            started.set()
            assert release.wait(5)
            finished.set()
        return np.zeros((1, 1, 3)), [camera], 0, 0

    def fail(*args, **kwargs):
        assert started.wait(5)
        release.set()
        raise ValueError("inference failed")

    monkeypatch.setitem(sys.modules, "sam_views", SimpleNamespace(estimate_views=fail))
    with pytest.raises(ValueError, match="inference failed"):
        fw.predict_masked_frames(SimpleNamespace(view=view), {0: [1, 2]}, None, 1, False, 2)
    assert finished.is_set()


def test_busy_capture_is_rechecked_after_the_other_worker_exits(tmp_path):
    from fit_framewise import coordinated_captures

    rows = [{"key": "mvh/train/1"}, {"key": "mvh/train/2"}]
    owner = coordinated_captures(rows, tmp_path)
    helper = coordinated_captures(rows, tmp_path)
    assert next(owner) == rows[0]
    assert next(helper) == rows[1]
    owner.close()  # The first capture can have unfinished frames after an interruption.
    assert next(helper) == rows[0]
    assert list(helper) == []
    assert list(coordinated_captures(rows, tmp_path)) == rows
    assert list(coordinated_captures(rows, None)) == rows
