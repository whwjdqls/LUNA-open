import numpy as np
import pytest
import torch

from arg_pose import camera_pose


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
