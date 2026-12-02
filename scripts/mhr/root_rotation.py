"""Differentiable ZYX Euler coordinates for the calibrated MHR optimizer."""

import torch


def matrix_to_zyx(matrix):
    """Return yaw, pitch, roll for Rz @ Ry @ Rx, including near-vertical roots."""
    sin_pitch = -matrix[..., 2, 0]
    horizontal = torch.linalg.vector_norm(matrix[..., :2, 0], dim=-1)
    eps = torch.finfo(matrix.dtype).eps
    # A valid FP32 matrix can have |R20| == 1 while its first column still
    # distinguishes the pitch from pi/2. asin has an infinite derivative there.
    near_pole = sin_pitch.abs() >= 1 - 8 * eps
    ordinary_pitch = torch.asin(torch.where(near_pole, 0.0, sin_pitch))
    pitch = torch.where(near_pole, torch.atan2(sin_pitch, horizontal), ordinary_pitch)

    # At gimbal lock only a combination of yaw and roll is identifiable.
    # Use the roll=0 representative. Select inputs before atan2 so the
    # unused chart never differentiates atan2(0, 0).
    locked = horizontal <= 4 * eps
    yaw = torch.atan2(
        torch.where(locked, -matrix[..., 0, 1], matrix[..., 1, 0]),
        torch.where(locked, matrix[..., 1, 1], matrix[..., 0, 0]),
    )
    roll = torch.atan2(
        torch.where(locked, 0.0, matrix[..., 2, 1]),
        torch.where(locked, 1.0, matrix[..., 2, 2]),
    )
    return torch.stack((yaw, pitch, roll), dim=-1)
