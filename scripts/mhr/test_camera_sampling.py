import numpy as np
from arg_pose import camera_pose
from captures import Capture
from fit_framewise import pending_frames


def ring(count):
    cap = Capture({"kind": "mvh"})
    for i in reversed(range(count)):
        angle = 2 * np.pi * (i * 3 % count) / count
        center = np.array([np.cos(angle), 0.04 * (-1) ** i, np.sin(angle)])
        extrinsic = np.column_stack((np.eye(3), -center))
        cap.calibration[i] = np.eye(3), extrinsic, None
        cap.frames[0][i] = (None, None)
    return cap


def test_angular_coverage_and_union():
    cap = ring(16)
    union = Capture({"kind": "union"})
    union.frames[0] = dict.fromkeys(reversed(range(16)), cap)
    cap.camera_limit = union.camera_limit = 8
    assert cap.selected_cameras(0) == union.selected_cameras(0) == list(range(0, 16, 2))
    dress = ring(4)
    dress.camera_limit = 8
    assert dress.selected_cameras(0) == list(range(4))


def test_resume_preserves_wider_fits_and_can_upgrade_narrower_fits(tmp_path):
    cap = ring(16)
    path = tmp_path / "000000.npz"
    fields = dict(schema_version=1, iterations=200, available_camera_ids=sorted(cap.frames[0]))
    np.savez(path, **fields)
    cap.camera_limit = 8
    assert not list(pending_frames(cap, [0], tmp_path, 200))
    np.savez(path, **fields, selected_camera_ids=cap.selected_cameras(0))
    assert not list(pending_frames(cap, [0], tmp_path, 200))
    cap.camera_limit = None
    assert list(pending_frames(cap, [0], tmp_path, 200)) == [(0, path)]


def test_unfitted_observation_uses_world_pose_and_source_calibration():
    E = np.array([[0, 0, 1, 1], [0, 1, 0, 2], [-1, 0, 0, 3]], dtype=np.float32)
    fit = dict(
        schema_version=1,
        has_pose=1,
        is_factorized=1,
        camera_ids=np.array([4]),
        available_camera_ids=np.array([4, 9]),
        available_world_to_camera=np.stack([E, E]),
        world_rot=np.diag([-1.0, -1.0, 1.0]),
        world_trans=np.array([1.0, 0.0, 4.0]),
        mhr_model_params=np.zeros(204),
        shape=np.zeros(45),
        scale=np.zeros(28),
        hand=np.zeros(108),
    )
    pose = camera_pose(fit, 9)
    np.testing.assert_allclose(pose["cam_rot"], E[:, :3] @ fit["world_rot"])
    np.testing.assert_allclose(pose["pred_cam_t"], [5, 2, 2])


def test_cached_rectification_matches_uncached_with_distortion(tmp_path):
    import cv2

    rng = np.random.default_rng(17)
    rgb = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    mask = np.zeros((48, 64), np.uint8)
    mask[14:34, 7:37] = 255
    for name, data in (("rgb", rgb), ("mask", mask)):
        assert cv2.imwrite(str(tmp_path / f"{name}.png"), data)
    cameras = [Capture({"kind": "mvh"}, cache_rectification=flag) for flag in (False, True)]
    for cap in cameras:
        cap.calibration[2] = (
            np.array([[45, 0, 32], [0, 48, 24], [0, 0, 1]]),
            np.eye(4),
            np.array([0.1, -0.03, 0, 0, 0]),
        )
        for f in (0, 1):
            cap.frames[f][2] = tmp_path / "rgb.png", tmp_path / "mask.png"
    for f in (0, 1):
        for a, b in zip(cameras[0].pixels(f, 2), cameras[1].pixels(f, 2), strict=True):
            np.testing.assert_array_equal(a, b)
    assert cameras[1].rectification_maps.cache_info().hits == 1
    for cap in cameras:
        cap.close()
