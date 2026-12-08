"""Real standard SMPL-X face/hand geometry and shared renderer interface."""

import os
from pathlib import Path

import pytest
import torch

from luna_open.avatar import Gaussians
from luna_open.lhm_smplx import LHMSMPLXBody, independent_smplx_surface, smplx_motion
from luna_open.smplx_teacher import SMPLXTeacher


def test_standard_motion_preserves_all_face_hand_expression_fields():
    item = dict(
        pose=torch.arange(165).float() / 100,
        betas=torch.arange(10).float() / 10,
        expression=torch.arange(10).float() / 20,
    )
    motion = smplx_motion(item, torch.device("cpu"))
    keys = (
        "root_pose",
        "body_pose",
        "jaw_pose",
        "leye_pose",
        "reye_pose",
        "lhand_pose",
        "rhand_pose",
    )
    torch.testing.assert_close(torch.cat([motion[key].reshape(-1) for key in keys]), item["pose"])
    torch.testing.assert_close(motion["expr"].reshape(-1), item["expression"])
    assert torch.count_nonzero(motion["trans"]) == 0
    wrong = dict(item, expression=torch.zeros(100))
    with pytest.raises(ValueError, match="ten-expression"):
        smplx_motion(wrong, torch.device("cpu"))


def test_actual_standard_smplx_teacher_adapter_face_hands_shape_and_gradients():
    asset = os.environ.get("LUNA_TEST_SMPLX_MODEL")
    if not asset or not Path(asset).is_file():
        pytest.skip("Licensed standard SMPL-X asset required")
    torch.set_num_threads(2)
    adapter = LHMSMPLXBody(asset, num_queries=256)
    teacher = adapter.teacher
    assert teacher.body_specification["joints"] == 55
    assert teacher.body_specification["expression_coefficients"] == 10
    assert teacher.body_specification["pose_correctives"] is True
    pose = torch.linspace(-0.12, 0.12, 165)[None]
    pose[:, :3] = torch.tensor([0.2, -0.1, 0.15])
    betas = torch.linspace(-0.8, 0.8, 10)[None]
    expression = torch.linspace(-0.2, 0.2, 10)[None]
    with torch.no_grad():
        full = teacher.body(
            global_orient=pose[:, :3],
            body_pose=pose[:, 3:66],
            jaw_pose=pose[:, 66:69],
            leye_pose=pose[:, 69:72],
            reye_pose=pose[:, 72:75],
            left_hand_pose=pose[:, 75:120],
            right_hand_pose=pose[:, 120:165],
            betas=betas,
            expression=expression,
            transl=torch.zeros(1, 3),
        ).vertices
        expected = teacher.interpolate(full)
        surface, linear = teacher.deformation(pose, betas, expression)
    torch.testing.assert_close(surface, expected, atol=3e-6, rtol=0)
    independent = independent_smplx_surface(
        teacher, pose[0].numpy(), betas[0].numpy(), expression[0].numpy()
    )
    torch.testing.assert_close(
        surface[0].double(), torch.from_numpy(independent["surface"]), atol=3e-6, rtol=0
    )
    torch.testing.assert_close(
        linear[0].double(), torch.from_numpy(independent["linear"]), atol=3e-6, rtol=0
    )
    item = dict(pose=pose[0], betas=betas[0], expression=expression[0])
    motion = smplx_motion(item, torch.device("cpu"))
    _, _, bind = adapter.get_query_points(motion, torch.device("cpu"))
    assert bind.shape == (1, 55, 4, 4)
    assert int(teacher.head_sample.sum()) == 64
    flat = {key: value[0] if key != "betas" else value for key, value in motion.items()}
    flat["trans"] = torch.tensor([[0.3, -0.2, 2.0]])
    offset = torch.linspace(-0.01, 0.01, 256 * 3).reshape(1, 256, 3)
    means = (teacher.shaped_anchors(betas) + offset).requires_grad_(True)
    actual, transforms = adapter.transform_to_posed_verts_from_neutral_pose(
        means, flat, teacher.anchors[None], bind, torch.device("cpu")
    )
    target = expected + torch.einsum("bnij,bnj->bni", linear, offset) + flat["trans"][:, None]
    torch.testing.assert_close(actual, target, atol=3e-6, rtol=0)
    torch.testing.assert_close(
        actual,
        torch.einsum("bnij,bnj->bni", transforms[..., :3, :3], means) + transforms[..., :3, 3],
        atol=1e-7,
        rtol=0,
    )
    camera = torch.eye(4)[None]
    camera[:, :3, 3] = flat["trans"]
    canonical = Gaussians(
        means,
        torch.tensor([1.0, 0, 0, 0]).expand(1, 256, 4),
        torch.full((1, 256, 3), 0.008),
        torch.full((1, 256), 0.5),
        torch.full((1, 256, 3), 0.5),
    )
    result = teacher(canonical, pose, betas, camera, detach=False, expression=expression)
    torch.testing.assert_close(result.means, target, atol=3e-6, rtol=0)
    result.means.square().mean().backward()
    assert (
        means.grad is not None and torch.isfinite(means.grad).all() and means.grad.abs().sum() > 0
    )
    without_expression = teacher(
        canonical, pose, betas, camera, expression=torch.zeros_like(expression)
    )
    assert (without_expression.means - result.means).abs().max() > 1e-6
    # LUNA uses the same geometry with its own area samples and query count.
    luna_teacher = SMPLXTeacher(asset, num_queries=128)
    assert luna_teacher.body_specification == teacher.body_specification
