"""Shared standard SMPL-X template and training teacher.

LUNA sections 3.1/3.3 motivate template anchors and a training LBS teacher.
The user substitutes SMPL-X for MHR. This uses the dataset's standard neutral
SMPL-X shape/expression bases, flat-mean full hand rotations, and pose correctives.
It does not use LHM's substituted FLAME expression basis.
"""

import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from .avatar import Gaussians
from .geometry import matrix_to_quaternion, proper_rotation, quaternion_multiply, transform_points
from .provenance import file_sha256
from .smpl import SMPLTeacher


def smplx_specification(teacher, asset):
    shapes = dict(
        v_template=(10475, 3),
        shapedirs=(10475, 3, 10),
        expr_dirs=(10475, 3, 10),
        posedirs=(486, 31425),
        J_regressor=(55, 10475),
        lbs_weights=(10475, 55),
        parents=(55,),
        faces_tensor=(20908, 3),
        pose_mean=(165,),
    )
    geometry = {}
    for name, shape in shapes.items():
        value = getattr(teacher.body, name).detach().cpu()
        if tuple(value.shape) != shape or not torch.isfinite(value).all():
            raise ValueError(f"Unexpected standard SMPL-X buffer: {name}")
        if name == "pose_mean" and torch.any(value != 0):
            raise ValueError("Common SMPL-X requires a flat hand mean")
        array = value.numpy().astype("<i8" if name in {"parents", "faces_tensor"} else "<f4")
        geometry[name] = dict(shape=list(shape), sha256=hashlib.sha256(array.tobytes()).hexdigest())
    return dict(
        schema_version=1,
        model_type="smplx",
        gender="neutral",
        joints=55,
        length_units="meters",
        rotation_format="axis_angle",
        shape_coefficients=10,
        expression_coefficients=10,
        expression_basis="standard_smplx",
        hand_pose="absolute_axis_angle_flat_mean",
        pose_correctives=teacher.pose_blend_shapes,
        canonical_pose="zero",
        asset_sha256=file_sha256(asset),
        geometry_sha256=hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest(),
        geometry=geometry,
    )


class SMPLXTeacher(SMPLTeacher):
    def __init__(
        self, model_path, num_queries=8192, seed=2026, pose_blend_shapes=True, head_fraction=False
    ):
        nn.Module.__init__(self)
        import smplx

        if not Path(model_path).is_file():
            raise FileNotFoundError("Licensed neutral SMPL-X asset is required")
        if type(pose_blend_shapes) is not bool or type(num_queries) is not int or num_queries < 4:
            raise ValueError("Invalid SMPL-X template settings")
        if head_fraction and num_queries % 4:
            raise ValueError("LHM SMPL-X sampling requires a 3:1 body/head allocation")
        self.pose_blend_shapes = pose_blend_shapes
        self.body = smplx.SMPLX(
            str(model_path),
            gender="neutral",
            num_betas=10,
            num_expression_coeffs=10,
            use_pca=False,
            flat_hand_mean=True,
            use_face_contour=False,
            create_betas=False,
            create_expression=False,
            create_global_orient=False,
            create_body_pose=False,
            create_left_hand_pose=False,
            create_right_hand_pose=False,
            create_jaw_pose=False,
            create_leye_pose=False,
            create_reye_pose=False,
            create_transl=False,
        )
        self.body.requires_grad_(False)
        vertices, faces = self.body.v_template, self.body.faces_tensor
        triangles = vertices[faces]
        areas = torch.linalg.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        ).norm(dim=-1)
        labels = self.body.lbs_weights.argmax(-1)
        head_faces = torch.isin(labels[faces], torch.tensor([15, 22, 23, 24])).sum(-1) >= 2
        generator = torch.Generator().manual_seed(seed)
        if head_fraction:
            face_ids = torch.cat(
                [
                    torch.multinomial(areas * region, count, replacement=True, generator=generator)
                    for region, count in (
                        (~head_faces, num_queries * 3 // 4),
                        (head_faces, num_queries // 4),
                    )
                ]
            )
        else:
            face_ids = torch.multinomial(areas, num_queries, replacement=True, generator=generator)
        uniform = torch.rand(num_queries, 2, generator=generator)
        root = uniform[:, 0].sqrt()
        bary = torch.stack((1 - root, root * (1 - uniform[:, 1]), root * uniform[:, 1]), -1)
        indices = faces[face_ids]
        self.register_buffer("vertex_indices", indices)
        self.register_buffer("barycentric", bary)
        self.register_buffer("anchors", (vertices[indices] * bary[..., None]).sum(-2))
        self.register_buffer("weights", (self.body.lbs_weights[indices] * bary[..., None]).sum(-2))
        self.register_buffer("semantic_labels", self.weights.argmax(-1))
        self.register_buffer("head_sample", head_faces[face_ids])
        self.body_specification = smplx_specification(self, model_path)

    def shaped_vertices(self, betas, expression=None):
        from smplx.lbs import blend_shapes

        shaped = self.body.v_template + blend_shapes(betas, self.body.shapedirs)
        if expression is not None:
            if expression.shape != (len(betas), 10) or not torch.isfinite(expression).all():
                raise ValueError("Standard SMPL-X requires ten finite expression coefficients")
            shaped = shaped + blend_shapes(expression, self.body.expr_dirs)
        return shaped

    @torch.autocast(device_type="cuda", enabled=False)
    def deformation(self, pose, betas, expression=None):
        from smplx.lbs import batch_rigid_transform, batch_rodrigues, vertices2joints

        if (
            pose.shape != (len(betas), 165)
            or betas.shape[1:] != (10,)
            or not torch.isfinite(pose).all()
            or not torch.isfinite(betas).all()
        ):
            raise ValueError("SMPL-X requires finite pose[N,165] and betas[N,10]")
        shaped = self.shaped_vertices(
            betas.float(), expression.float() if expression is not None else None
        )
        joints = vertices2joints(self.body.J_regressor, shaped)
        rotations = batch_rodrigues(pose.float().reshape(-1, 3)).reshape(len(pose), 55, 3, 3)
        feature = (rotations[:, 1:] - torch.eye(3, device=pose.device)).reshape(len(pose), -1)
        offsets = (
            (feature @ self.body.posedirs).reshape(len(pose), -1, 3)
            if self.pose_blend_shapes
            else torch.zeros_like(shaped)
        )
        _, transforms = batch_rigid_transform(rotations, joints, self.body.parents)
        vertex_transforms = torch.einsum("vj,bjmn->bvmn", self.body.lbs_weights, transforms)
        vertices = (
            torch.einsum("bvij,bvj->bvi", vertex_transforms[..., :3, :3], shaped + offsets)
            + vertex_transforms[..., :3, 3]
        )
        linear = torch.einsum("kj,bjmn->bkmn", self.weights, transforms)[..., :3, :3]
        return self.interpolate(vertices), linear

    @torch.no_grad()
    @torch.autocast(device_type="cuda", enabled=False)
    def global_motion(self, pose, betas, body_to_camera, expression=None):
        from smplx.lbs import vertices2joints

        from .geometry import axis_angle_to_quaternion, quaternion_to_matrix

        root = vertices2joints(self.body.J_regressor, self.shaped_vertices(betas, expression))[:, 0]
        rotation = quaternion_to_matrix(axis_angle_to_quaternion(pose[:, :3]))
        pivot = root - torch.einsum("bij,bj->bi", rotation, root)
        camera_rotation = body_to_camera[:, :3, :3] @ rotation
        translation = (
            torch.einsum("bij,bj->bi", body_to_camera[:, :3, :3], pivot) + body_to_camera[:, :3, 3]
        )
        return camera_rotation, translation

    @torch.autocast(device_type="cuda", enabled=False)
    def forward(self, canonical, pose, betas, body_to_camera, detach=True, expression=None):
        with torch.no_grad():
            surface, linear = self.deformation(pose.float(), betas.float(), expression)
            rotation = proper_rotation(body_to_camera[:, None, :3, :3] @ linear)
            rotation_q = matrix_to_quaternion(rotation)
        # Expressions are motion; subtract only the identity's beta-shaped anchor.
        displacement = canonical.means.float() - self.shaped_anchors(betas.float())
        posed = surface + torch.einsum("bkij,bkj->bki", linear, displacement)
        result = Gaussians(
            transform_points(body_to_camera, posed),
            quaternion_multiply(rotation_q, canonical.quaternions.float()),
            canonical.scales,
            canonical.opacities,
            canonical.colors,
        )
        return result.detach() if detach else result
