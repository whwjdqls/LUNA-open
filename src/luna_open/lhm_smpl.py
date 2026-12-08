"""Project SMPL body adapter for pinned LHM reconstruction.

LUNA section 3.1 motivates retaining LHM's image/point reconstruction network.
The user requires a common SMPL template. This adapter supplies the interfaces
used by LHM 4f88aaeb's GS3DRenderer, without loading its SMPL-X/FLAME geometry.
It is an adapted LHM experiment, not the released native body implementation.
Canonical points use zero-pose SMPL in meters. Body/head sampling is 3:1;
the head region is a project approximation from dominant SMPL head weights.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from .provenance import file_sha256
from .smpl import SMPLTeacher


def shared_smpl_options(configuration, resolve_path):
    options = dict(configuration["models"]["lhm"]["body_model"])
    luna = yaml.safe_load(resolve_path(configuration["models"]["luna"]["config"]).read_text())
    asset = resolve_path(options["model"])
    if (
        options["type"] != "smpl"
        or options["num_queries"] != 40000
        or options["seed"] != 2026
        or type(options["pose_blend_shapes"]) is not bool
        or options["pose_blend_shapes"] != luna["smpl_pose_blend_shapes"]
        or file_sha256(asset) != file_sha256(resolve_path(luna["smpl_model"]))
    ):
        raise ValueError("Both identity models must bind the same SMPL asset and conventions")
    options["model"] = str(asset)
    return options


def validate_shared_smpl_code_gate(gate_path, repository, options):
    """Reject stale construction/test evidence before publishing readiness."""
    gate = json.loads(Path(gate_path).read_text())
    required = {
        "src/luna_open/lhm_smpl.py",
        "src/luna_open/smpl.py",
        "src/luna_open/native_baselines.py",
        "src/luna_open/comparison_training.py",
        "scripts/prepare_mvh_shared_smpl.py",
        "scripts/train_mvh_identity_parcc.sh",
        "configs/mvh256_identity_shared_smpl_parcc.yaml",
    }
    if (
        gate.get("schema_version") != 1
        or gate.get("constructor_passed") is not True
        or gate.get("focused_tests_passed") is not True
        or gate.get("body_model") != "smpl"
        or gate.get("joints") != 24
        or gate.get("query_count") != options["num_queries"]
        or gate.get("smpl_asset_sha256") != file_sha256(options["model"])
        or gate.get("body_specification", {}).get("pose_correctives")
        != options["pose_blend_shapes"]
        or not required <= gate.get("source_sha256", {}).keys()
    ):
        raise ValueError("Shared SMPL code gate does not verify the selected body and runner")
    repository = Path(repository).resolve()
    for relative, digest in gate["source_sha256"].items():
        filename = (repository / relative).resolve()
        if not filename.is_relative_to(repository) or file_sha256(filename) != digest:
            raise ValueError(f"Shared SMPL code gate is stale: {relative}")
    return gate


def smpl_motion(item, device):
    pose = item["pose"].to(device=device, dtype=torch.float32)
    betas = item["betas"].to(device=device, dtype=torch.float32)
    if (
        pose.shape != (72,)
        or betas.shape != (10,)
        or not torch.isfinite(pose).all()
        or not torch.isfinite(betas).all()
    ):
        raise ValueError("Common SMPL motion requires finite 72-pose and ten-beta labels")
    motion = dict(
        root_pose=pose[:3].reshape(1, 1, 3),
        body_pose=pose[3:].reshape(1, 1, 23, 3),
        betas=betas[None],
        # Dataset body_to_camera already includes the world translation.
        trans=torch.zeros(1, 1, 3, device=device),
    )
    for key, shape in dict(
        jaw_pose=(3,),
        leye_pose=(3,),
        reye_pose=(3,),
        lhand_pose=(15, 3),
        rhand_pose=(15, 3),
        expr=(100,),
    ).items():
        motion[key] = torch.zeros(1, 1, *shape, device=device)
    return motion


def smpl_specification(teacher, asset):
    body = teacher.body
    shapes = dict(
        v_template=(6890, 3),
        shapedirs=(6890, 3, 10),
        posedirs=(207, 20670),
        J_regressor=(24, 6890),
        lbs_weights=(6890, 24),
        parents=(24,),
        faces_tensor=(13776, 3),
    )
    geometry = {}
    for name, shape in shapes.items():
        value = getattr(body, name).detach().cpu()
        if tuple(value.shape) != shape or not torch.isfinite(value).all():
            raise ValueError(f"Unexpected SMPL buffer: {name}")
        array = value.numpy().astype("<i8" if name in {"parents", "faces_tensor"} else "<f4")
        geometry[name] = dict(shape=list(shape), sha256=hashlib.sha256(array.tobytes()).hexdigest())
    return dict(
        schema_version=1,
        model_type="smpl",
        gender="neutral",
        joints=24,
        length_units="meters",
        rotation_format="axis_angle",
        shape_coefficients=10,
        pose_correctives=teacher.pose_blend_shapes,
        canonical_pose="zero",
        asset_sha256=file_sha256(asset),
        geometry_sha256=hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest(),
        geometry=geometry,
    )


def independent_smpl_surface(teacher, pose, betas):
    """FP64 reference using SciPy rotations and explicit SMPL joint composition.

    This verification path does not call the teacher's deformation, smplx.lbs
    or PyTorch rotation helpers. It returns all sampled shaped/posed points and
    their LBS linear parts in the zero-translation body frame.
    """
    from scipy.spatial.transform import Rotation

    pose, betas = np.asarray(pose), np.asarray(betas)
    if (
        pose.shape != (72,)
        or betas.shape != (10,)
        or not np.isfinite(pose).all()
        or not np.isfinite(betas).all()
    ):
        raise ValueError("Independent SMPL requires finite 72-pose and ten-beta inputs")
    body = teacher.body
    buffers = {
        name: getattr(body, name).detach().cpu().numpy().astype(np.float64)
        for name in ("v_template", "shapedirs", "posedirs", "J_regressor", "lbs_weights")
    }
    parents = body.parents.detach().cpu().numpy()
    shaped = buffers["v_template"] + np.einsum("vci,i->vc", buffers["shapedirs"], betas)
    joints = buffers["J_regressor"] @ shaped
    rotations = Rotation.from_rotvec(pose.astype(np.float64).reshape(24, 3)).as_matrix()
    transforms = np.tile(np.eye(4), (24, 1, 1))
    for index, parent in enumerate(parents):
        if (index == 0 and parent != -1) or (index > 0 and not 0 <= parent < index):
            raise ValueError("SMPL joints must have a topologically ordered 24-joint tree")
        local = np.eye(4)
        local[:3, :3] = rotations[index]
        local[:3, 3] = joints[index] if index == 0 else joints[index] - joints[parent]
        transforms[index] = local if index == 0 else transforms[parent] @ local
    transforms[:, :3, 3] -= np.einsum("nij,nj->ni", transforms[:, :3, :3], joints)
    offsets = (
        ((rotations[1:] - np.eye(3)).reshape(207) @ buffers["posedirs"]).reshape(6890, 3)
        if teacher.pose_blend_shapes
        else np.zeros_like(shaped)
    )
    vertex_transforms = (buffers["lbs_weights"] @ transforms.reshape(24, 16)).reshape(-1, 4, 4)
    posed = np.einsum("vij,vj->vi", vertex_transforms[:, :3, :3], shaped + offsets)
    posed += vertex_transforms[:, :3, 3]
    indices = teacher.vertex_indices.detach().cpu().numpy()
    barycentric = teacher.barycentric.detach().cpu().numpy().astype(np.float64)
    weights = teacher.weights.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(weights).all() or np.abs(weights.sum(-1) - 1).max() > 2e-6:
        raise ValueError("Shared SMPL query weights must be normalized")
    return dict(
        shaped=(shaped[indices] * barycentric[..., None]).sum(-2),
        surface=(posed[indices] * barycentric[..., None]).sum(-2),
        linear=(weights @ transforms.reshape(24, 16)).reshape(-1, 4, 4)[:, :3, :3],
    )


def audit_shared_smpl_geometry(model, corpus):
    """Verify actual training geometry before updates; no corpus accuracy waiver."""
    from .data.neuman import crop_affine

    if not corpus.shared_smpl:
        raise ValueError("Shared SMPL geometry audit requires the explicit common protocol")
    native = hasattr(model, "method") and model.method == "lhm"
    adapter = model.model.renderer.smplx_model if native else None
    teacher = adapter.teacher if native else model.teacher
    if native and not isinstance(adapter, LHMSMPLBody):
        raise ValueError("Shared SMPL LHM renderer must use the declared body adapter")
    device = teacher.anchors.device
    if device.type != "cuda":
        raise ValueError("Training geometry admission requires actual GPU execution")
    specification = smpl_specification(teacher, corpus.smpl_options["model"])
    if specification["pose_correctives"] != corpus.smpl_options["pose_blend_shapes"]:
        raise ValueError("Shared SMPL pose-corrective convention differs")
    camera = np.eye(4)
    camera[2, 3] = 3.5
    calibration = np.array([[512.0, 0, 256], [0, 512.0, 256], [0, 0, 1]])
    synthetic = np.zeros(72, dtype=np.float32)
    synthetic[:6] = [0.2, -0.1, 0.15, 0.15, 0.03, -0.12]
    synthetic[66:] = [0.1, -0.1, 0.2, -0.12, 0.08, -0.2]
    cases = [
        ("zero", np.zeros(72), np.zeros(10), camera, calibration),
        ("root_body_hands_shape", synthetic, np.linspace(-0.8, 0.8, 10), camera, calibration),
    ]
    for name, data in corpus.datasets.items():
        scenes = sorted(data.metadata)
        for index in sorted({0, len(scenes) // 2, len(scenes) - 1}):
            scene = scenes[index]
            rows = data.metadata[scene]["frames"]
            times = sorted({row["frame_id"] for row in rows})
            for position in sorted({0, len(times) // 2, len(times) - 1}):
                row = next(row for row in rows if row["frame_id"] == times[position])
                annotation = data.frame_annotation(scene, row)
                edges = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
                K = crop_affine(tuple(row["crop_xyxy"]), corpus.contract["image_size"])
                K = K @ edges @ np.asarray(row["K_opencv"])
                cases.append(
                    (
                        f"{name}/{scene}/{row['name']}",
                        annotation["pose"],
                        annotation["betas"],
                        annotation["body_to_camera"],
                        K,
                    )
                )
    report = dict(
        schema_version=1,
        scope="Zero, articulated root/body/hands/shape and nine real motions per dataset; all queries; independent FP64 SMPL FK and projection",
        body_specification=specification,
        maximum_coordinate_error_m=2e-5,
        maximum_linear_error=2e-5,
        maximum_projection_error_pixels=0.02,
        cases=[],
    )
    # Deterministic off-surface points exercise learned clothing displacements
    # without consuming or changing the training RNG state.
    offsets = (0.005 * np.sin(np.arange(len(teacher.anchors) * 3))).reshape(-1, 3)
    with torch.no_grad():
        for observation, pose, betas, body_to_camera, K in cases:
            reference = independent_smpl_surface(teacher, pose, betas)
            pose = torch.as_tensor(pose, device=device, dtype=torch.float32)[None]
            betas = torch.as_tensor(betas, device=device, dtype=torch.float32)[None]
            displacement = torch.as_tensor(offsets, device=device, dtype=torch.float32)[None]
            if native:
                motion = smpl_motion(dict(pose=pose[0], betas=betas[0]), device)
                _, _, bind = adapter.get_query_points(motion, device)
                flat = {key: value[0] if key != "betas" else value for key, value in motion.items()}
                shaped = teacher.shaped_anchors(betas)
                actual, transforms = adapter.transform_to_posed_verts_from_neutral_pose(
                    shaped + displacement, flat, teacher.anchors[None], bind, device
                )
                linear = transforms[0, :, :3, :3].cpu().numpy()
            else:
                surface, linear_tensor = teacher.deformation(pose, betas)
                actual = surface + torch.einsum("bnij,bnj->bni", linear_tensor, displacement)
                linear = linear_tensor[0].cpu().numpy()
            expected = reference["surface"] + np.einsum("nij,nj->ni", reference["linear"], offsets)
            actual = actual[0].cpu().numpy()
            maximum = float(np.abs(actual - expected).max())
            linear_error = float(np.abs(linear - reference["linear"]).max())
            projections = []
            for points in (actual, expected):
                camera_points = points @ body_to_camera[:3, :3].T + body_to_camera[:3, 3]
                if not np.isfinite(camera_points).all() or np.any(camera_points[:, 2] <= 0):
                    raise ValueError(
                        "Shared SMPL audit points must be finite and in front of the camera"
                    )
                projected = camera_points @ K.T
                projections.append(projected[:, :2] / projected[:, 2:])
            projection_error = float(np.abs(projections[0] - projections[1]).max())
            if (
                maximum > report["maximum_coordinate_error_m"]
                or linear_error > report["maximum_linear_error"]
                or projection_error > report["maximum_projection_error_pixels"]
                or not np.isfinite([maximum, linear_error, projection_error]).all()
            ):
                raise ValueError(
                    f"Shared SMPL geometry differs: {observation}, coordinate={maximum}, linear={linear_error}, projection={projection_error}"
                )
            report["cases"].append(
                dict(
                    observation=observation,
                    points=len(expected),
                    maximum_error_m=maximum,
                    maximum_linear_error=linear_error,
                    maximum_projection_error_pixels=projection_error,
                )
            )
    report["all_passed"] = True
    return report


class LHMSMPLBody(nn.Module):
    def __init__(self, asset, num_queries=40000, seed=2026, pose_blend_shapes=True):
        super().__init__()
        if type(num_queries) is not int or num_queries < 4 or num_queries % 4:
            raise ValueError("LHM SMPL queries require a positive 3:1 body/head allocation")
        self.teacher = SMPLTeacher(asset, num_queries, seed, pose_blend_shapes)
        body = self.teacher.body
        faces = body.faces_tensor
        vertices = body.v_template
        labels = body.lbs_weights.argmax(-1)
        head_faces = (labels[faces] == 15).sum(-1) >= 2
        triangles = vertices[faces]
        areas = torch.linalg.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        ).norm(dim=-1)
        generator = torch.Generator().manual_seed(seed)
        face_ids = torch.cat(
            [
                torch.multinomial(areas * region, count, replacement=True, generator=generator)
                for region, count in (
                    (~head_faces, num_queries * 3 // 4),
                    (head_faces, num_queries // 4),
                )
            ]
        )
        uniform = torch.rand(num_queries, 2, generator=generator)
        root = uniform[:, 0].sqrt()
        bary = torch.stack((1 - root, root * (1 - uniform[:, 1]), root * uniform[:, 1]), -1)
        indices = faces[face_ids]
        self.teacher.vertex_indices = indices
        self.teacher.barycentric = bary
        self.teacher.anchors = (vertices[indices] * bary[..., None]).sum(-2)
        self.teacher.weights = (body.lbs_weights[indices] * bary[..., None]).sum(-2)
        self.teacher.semantic_labels = self.teacher.weights.argmax(-1)
        self.register_buffer("head_sample", head_faces[face_ids])
        point_labels = self.teacher.semantic_labels
        self.register_buffer("is_lhand", torch.isin(point_labels, torch.tensor([20, 22])))
        self.register_buffer("is_rhand", torch.isin(point_labels, torch.tensor([21, 23])))
        self.register_buffer("is_face", point_labels == 15)
        upper = torch.tensor([0, 3, 6, 9, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23])
        self.register_buffer("is_upper_body", torch.isin(point_labels, upper))
        # The released prior belongs to its SMPL-X mesh; it cannot be relabeled.
        self.register_buffer("is_constrain_body", torch.zeros(num_queries, dtype=torch.bool))
        self.body_specification = smpl_specification(self.teacher, asset)
        self.provenance = dict(
            adaptation="lhm_smpl_v1",
            body=self.body_specification,
            num_queries=num_queries,
            query_seed=seed,
            sampling="3:1 body/head surface area; head from dominant SMPL head weights",
            canonical_pose="zero-pose SMPL, matching LUNA",
            deformation="shared SMPL teacher surface plus interpolated LBS displacements",
            shape="subtract per-frame shaped anchor to avoid applying identity shape twice",
            native_smplx_rotation_prior="disabled; source-specific mask has no verified SMPL mapping",
            covariance="retained native LHM quaternion extraction from blended linear transforms",
        )

    def get_query_points(self, motion, device):
        betas = motion["betas"]
        if betas.ndim != 2 or betas.shape[1] != 10:
            raise ValueError("SMPL query inputs require ten shape coefficients")
        if self.teacher.anchors.device != torch.device(device):
            raise ValueError("SMPL body and query device differ")
        query = self.teacher.anchors[None].expand(len(betas), -1, -1)
        inverse_bind = torch.eye(4, device=device).expand(len(betas), 24, 4, 4).clone()
        return query, query, inverse_bind

    @torch.autocast(device_type="cuda", enabled=False)
    def transform_to_posed_verts_from_neutral_pose(
        self, mean_3d, motion, mesh_neutral_pose, transform_mat_neutral_pose, device
    ):
        batch, count, coordinates = mean_3d.shape
        if coordinates != 3 or count != len(self.teacher.anchors):
            raise ValueError("SMPL Gaussian query dimensions differ")
        if mesh_neutral_pose.shape != mean_3d.shape or transform_mat_neutral_pose.shape != (
            batch,
            24,
            4,
            4,
        ):
            raise ValueError("SMPL canonical geometry requires 24-joint inverse binds")
        if motion["body_pose"].shape != (batch, 23, 3) or motion["root_pose"].shape != (batch, 3):
            raise ValueError("SMPL requires all 23 body rotations and one root rotation")
        if any(
            torch.any(motion[key] != 0)
            for key in ("jaw_pose", "leye_pose", "reye_pose", "lhand_pose", "rhand_pose", "expr")
        ):
            raise ValueError("SMPL has no SMPL-X face/finger/expression motion")
        pose = torch.cat((motion["root_pose"], motion["body_pose"].reshape(batch, 69)), -1).float()
        betas = motion["betas"].float().expand(batch, -1)
        with torch.no_grad():
            surface, linear = self.teacher.deformation(pose, betas)
            shaped = self.teacher.shaped_anchors(betas)
            shift = surface - torch.einsum("bnij,bnj->bni", linear, shaped)
            shift = shift + motion["trans"].float()[:, None]
            transforms = torch.eye(4, device=device).expand(batch, count, 4, 4).clone()
            transforms[..., :3, :3] = linear
            transforms[..., :3, 3] = shift
        posed = torch.einsum("bnij,bnj->bni", linear, mean_3d.float()) + shift
        return posed, transforms
