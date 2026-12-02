import math

import pytest
import torch
from pytorch3d.transforms import (
    euler_angles_to_matrix,
    matrix_to_euler_angles,
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)
from root_rotation import matrix_to_zyx


def test_regular_rotation_matches_upstream_values_and_gradients():
    torch.manual_seed(5)
    roots = torch.randn(32, 6, dtype=torch.float64, requires_grad=True)
    matrices = rotation_6d_to_matrix(roots)
    weights = torch.randn(32, 3, dtype=roots.dtype)
    old = matrix_to_euler_angles(matrices, "ZYX")
    new = matrix_to_zyx(matrices)
    for angles in (old, new):
        assert (angles[:, 1].abs() < math.pi / 2 - 1e-4).all()
    torch.testing.assert_close(new, old, rtol=0, atol=0)
    old_grad = torch.autograd.grad((old * weights).sum(), roots, retain_graph=True)[0]
    new_grad = torch.autograd.grad((new * weights).sum(), roots)[0]
    torch.testing.assert_close(new_grad, old_grad)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("distance", [0.0, 1e-4])
def test_vertical_rotations_round_trip_with_finite_gradients(sign, distance):
    angles = torch.tensor([0.35, sign * (math.pi / 2 - distance), -0.24])
    source = euler_angles_to_matrix(angles, "ZYX")
    roots = matrix_to_rotation_6d(source).requires_grad_()
    matrix = rotation_6d_to_matrix(roots)
    assert matrix[2, 0].abs() >= 1 - torch.finfo(matrix.dtype).eps
    restored = matrix_to_zyx(matrix)
    torch.testing.assert_close(euler_angles_to_matrix(restored, "ZYX"), source, atol=2e-6, rtol=0)
    restored.sum().backward()
    assert torch.isfinite(roots.grad).all()


def test_exact_zero_horizontal_has_finite_gradients():
    matrix = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], requires_grad=True)
    angles = matrix_to_zyx(matrix)
    angles.sum().backward()
    assert torch.isfinite(matrix.grad).all()
    torch.testing.assert_close(euler_angles_to_matrix(angles, "ZYX"), matrix)
