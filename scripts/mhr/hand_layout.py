"""Cached channel indices for the released MHR body rig's 27-parameter hands."""

import torch
from sam_3d_body.models.modules.mhr_utils import batchXYZfrom6D


class HandLayout(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        # In the compact hand code, each model angle occupies two input channels.
        # Three-degree-of-freedom joints decode six channels together as a rotation.
        dofs = (3, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1, 2, 3, 1, 1)
        xyz = torch.tensor(
            [dof == 3 for dof in dofs for _ in range(dof)], device=head.hand_pose_mean.device
        )
        for label, mask in (("input", xyz.repeat_interleave(2)), ("output", xyz)):
            self.register_buffer(label + "_xyz", mask.nonzero().flatten())
            self.register_buffer(label + "_angle", (~mask).nonzero().flatten())
        # The head indexes the concatenation [translation, rotation, body pose].
        self.register_buffer("left", head.hand_joint_idxs_left - 6)
        self.register_buffer("right", head.hand_joint_idxs_right - 6)
        indices = torch.cat((self.left, self.right))
        if (
            head.enable_hand_model
            or indices.numel() != 54
            or indices.unique().numel() != 54
            or indices.min() < 0
            or indices.max() >= 130
        ):
            raise ValueError("Expected the released MHR full-body hand layout")

    def decode(self, compact):
        xyz = compact[..., self.input_xyz].unflatten(-1, (-1, 6))
        angle = compact[..., self.input_angle].unflatten(-1, (-1, 2))
        pose = compact.new_zeros((*compact.shape[:-1], 27))
        pose[..., self.output_xyz] = batchXYZfrom6D(xyz).flatten(-2)
        pose[..., self.output_angle] = torch.atan2(angle[..., 0], angle[..., 1])
        return pose

    def insert(self, head, body, hands):
        result = body.clone()
        for indices, coefficients in zip(
            (self.left, self.right), hands.split(head.num_hand_pose_comps, dim=1), strict=True
        ):
            compact = head.hand_pose_mean + torch.einsum(
                "da,ab->db", coefficients, head.hand_pose_comps
            )
            result[:, indices] = self.decode(compact)
        return result
