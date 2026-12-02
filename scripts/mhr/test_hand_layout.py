from types import SimpleNamespace

import pytest
import torch


def test_cached_hand_channels_match_released_rig_and_gradients():
    hand_utils = pytest.importorskip("sam_3d_body.models.modules.mhr_utils")
    from hand_layout import HandLayout

    random = torch.Generator().manual_seed(17)
    head = SimpleNamespace(
        enable_hand_model=False,
        num_hand_pose_comps=54,
        hand_pose_mean=torch.randn(54, generator=random),
        hand_pose_comps=torch.randn(54, 54, generator=random),
        hand_joint_idxs_left=torch.arange(6, 60, 2),
        hand_joint_idxs_right=torch.arange(7, 61, 2),
    )
    layout = HandLayout(head)
    coefficients = torch.randn(3, 108, generator=random, requires_grad=True)
    body = torch.randn(3, 133, generator=random, requires_grad=True)
    result = layout.insert(head, body, coefficients)

    expected = body.clone()
    for indices, hand in zip((layout.left, layout.right), coefficients.split(54, dim=1)):
        compact = head.hand_pose_mean + torch.einsum("da,ab->db", hand, head.hand_pose_comps)
        expected[:, indices] = hand_utils.compact_cont_to_model_params_hand(compact)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)

    signal = torch.randn(result.shape, generator=random)
    actual_grads = torch.autograd.grad(result, (coefficients, body), signal)
    expected_grads = torch.autograd.grad(expected, (coefficients, body), signal)
    for actual, reference in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
