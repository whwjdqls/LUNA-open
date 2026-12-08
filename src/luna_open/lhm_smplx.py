"""Pinned LHM body interface adapted to the user's common standard SMPL-X."""

import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from .provenance import file_sha256
from .smplx_teacher import SMPLXTeacher, smplx_specification


def shared_smplx_options(configuration, resolve_path):
    options = dict(configuration["models"]["lhm"]["body_model"])
    luna = yaml.safe_load(resolve_path(configuration["models"]["luna"]["config"]).read_text())
    asset = resolve_path(options["model"])
    if (
        options["type"] != "smplx"
        or luna.get("body_model") != "smplx"
        or options["num_queries"] != 40000
        or options["seed"] != 2026
        or options["pose_blend_shapes"] is not True
        or luna["smpl_pose_blend_shapes"] is not True
        or file_sha256(asset) != file_sha256(resolve_path(luna["smplx_model"]))
        or luna["model"]["num_parts"] != 55
    ):
        raise ValueError(
            "Both identity models must use the same standard SMPL-X asset and conventions"
        )
    options["model"] = str(asset)
    return options


def smplx_motion(item, device):
    pose = item["pose"].to(device=device, dtype=torch.float32)
    betas = item["betas"].to(device=device, dtype=torch.float32)
    expression = item["expression"].to(device=device, dtype=torch.float32)
    if (
        pose.shape != (165,)
        or betas.shape != (10,)
        or expression.shape != (10,)
        or any(not torch.isfinite(x).all() for x in (pose, betas, expression))
    ):
        raise ValueError(
            "Standard SMPL-X motion needs finite 165-pose, ten-beta and ten-expression labels"
        )
    return dict(
        root_pose=pose[:3].reshape(1, 1, 3),
        body_pose=pose[3:66].reshape(1, 1, 21, 3),
        jaw_pose=pose[66:69].reshape(1, 1, 3),
        leye_pose=pose[69:72].reshape(1, 1, 3),
        reye_pose=pose[72:75].reshape(1, 1, 3),
        lhand_pose=pose[75:120].reshape(1, 1, 15, 3),
        rhand_pose=pose[120:165].reshape(1, 1, 15, 3),
        betas=betas[None],
        expr=expression.reshape(1, 1, 10),
        trans=torch.zeros(1, 1, 3, device=device),
    )


class LHMSMPLXBody(nn.Module):
    def __init__(self, asset, num_queries=40000, seed=2026, pose_blend_shapes=True):
        super().__init__()
        self.teacher = SMPLXTeacher(asset, num_queries, seed, pose_blend_shapes, head_fraction=True)
        labels = self.teacher.semantic_labels
        self.register_buffer("is_lhand", (labels == 20) | ((labels >= 25) & (labels < 40)))
        self.register_buffer("is_rhand", (labels == 21) | (labels >= 40))
        self.register_buffer("is_face", torch.isin(labels, torch.tensor([15, 22, 23, 24])))
        self.register_buffer(
            "is_upper_body", ~torch.isin(labels, torch.tensor([1, 2, 4, 5, 7, 8, 10, 11]))
        )
        self.register_buffer("is_constrain_body", torch.zeros(num_queries, dtype=torch.bool))
        self.body_specification = self.teacher.body_specification
        self.provenance = dict(
            adaptation="lhm_standard_smplx_v1",
            body=self.body_specification,
            num_queries=num_queries,
            query_seed=seed,
            canonical_pose="zero",
            sampling="3:1 body/head surface area; head from standard SMPL-X joint weights",
            expression="ten standard source SMPL-X directions; native FLAME basis replaced",
            deformation="shared standard SMPL-X surface and interpolated LBS displacement",
            native_rotation_prior="disabled; source-specific mask has no verified mapping to new samples",
            covariance="native LHM quaternion extraction retained",
        )

    def get_query_points(self, motion, device):
        betas = motion["betas"]
        if (
            betas.ndim != 2
            or betas.shape[1] != 10
            or self.teacher.anchors.device != torch.device(device)
        ):
            raise ValueError("Invalid shared SMPL-X query shape or device")
        query = self.teacher.anchors[None].expand(len(betas), -1, -1)
        return query, query, torch.eye(4, device=device).expand(len(betas), 55, 4, 4).clone()

    @torch.autocast(device_type="cuda", enabled=False)
    def transform_to_posed_verts_from_neutral_pose(
        self, mean_3d, motion, mesh_neutral_pose, transform_mat_neutral_pose, device
    ):
        batch, count, coordinates = mean_3d.shape
        if (
            coordinates != 3
            or count != len(self.teacher.anchors)
            or mesh_neutral_pose.shape != mean_3d.shape
            or transform_mat_neutral_pose.shape != (batch, 55, 4, 4)
        ):
            raise ValueError("Common SMPL-X needs matching sampled points and 55-joint binds")
        expected = dict(
            root_pose=(3,),
            body_pose=(21, 3),
            jaw_pose=(3,),
            leye_pose=(3,),
            reye_pose=(3,),
            lhand_pose=(15, 3),
            rhand_pose=(15, 3),
            expr=(10,),
            trans=(3,),
        )
        if any(
            motion[key].shape != (batch, *shape) or not torch.isfinite(motion[key]).all()
            for key, shape in expected.items()
        ):
            raise ValueError("Invalid standard SMPL-X pose or expression fields")
        pose = torch.cat(
            [
                motion[key].reshape(batch, -1)
                for key in (
                    "root_pose",
                    "body_pose",
                    "jaw_pose",
                    "leye_pose",
                    "reye_pose",
                    "lhand_pose",
                    "rhand_pose",
                )
            ],
            -1,
        ).float()
        betas = motion["betas"].float().expand(batch, -1)
        with torch.no_grad():
            surface, linear = self.teacher.deformation(pose, betas, motion["expr"].float())
            shaped = self.teacher.shaped_anchors(betas)
            shift = (
                surface
                - torch.einsum("bnij,bnj->bni", linear, shaped)
                + motion["trans"].float()[:, None]
            )
            transforms = torch.eye(4, device=device).expand(batch, count, 4, 4).clone()
            transforms[..., :3, :3] = linear
            transforms[..., :3, 3] = shift
        return torch.einsum("bnij,bnj->bni", linear, mean_3d.float()) + shift, transforms


def validate_shared_smplx_code_gate(gate_path, repository, options):
    """Reject stale construction/test evidence before publishing readiness."""
    gate = json.loads(Path(gate_path).read_text())
    required = {
        "src/luna_open/lhm_smplx.py",
        "src/luna_open/smplx_teacher.py",
        "src/luna_open/native_baselines.py",
        "src/luna_open/comparison_training.py",
        "src/luna_open/data/mvh_smplx.py",
        "src/luna_open/data/smplx_records.py",
        "src/luna_open/data/mvhuman.py",
        "src/luna_open/data/__init__.py",
        "src/luna_open/native_source.py",
        "src/luna_open/training.py",
        "src/luna_open/luna_objective.py",
        "configs/mvh256_luna_smplx_model.yaml",
        "scripts/prepare_mvh_shared_smplx.py",
        "scripts/train_mvh_identity_parcc.sh",
        "scripts/inspect_comparison.py",
        "configs/mvh256_identity_shared_smplx_parcc.yaml",
    }
    if (
        gate.get("schema_version") != 1
        or gate.get("constructor_passed") is not True
        or gate.get("focused_tests_passed") is not True
        or gate.get("body_model") != "smplx"
        or gate.get("joints") != 55
        or gate.get("query_count") != options["num_queries"]
        or gate.get("smpl_asset_sha256") != file_sha256(options["model"])
        or gate.get("body_specification", {}).get("pose_correctives")
        != options["pose_blend_shapes"]
        or not required <= gate.get("source_sha256", {}).keys()
    ):
        raise ValueError("Shared SMPL-X code gate does not verify the selected body and runner")
    repository = Path(repository).resolve()
    for relative, digest in gate["source_sha256"].items():
        filename = (repository / relative).resolve()
        if not filename.is_relative_to(repository) or file_sha256(filename) != digest:
            raise ValueError(f"Shared SMPL-X code gate is stale: {relative}")
    return gate


def independent_smplx_surface(teacher, pose, betas, expression):
    """FP64 reference using SciPy rotations and explicit SMPL-X joint composition.

    This verification path does not call the teacher's deformation, smplx.lbs
    or PyTorch rotation helpers. It returns all sampled shaped/posed points and
    their LBS linear parts in the zero-translation body frame.
    """
    from scipy.spatial.transform import Rotation

    pose, betas, expression = np.asarray(pose), np.asarray(betas), np.asarray(expression)
    if (
        pose.shape != (165,)
        or betas.shape != (10,)
        or expression.shape != (10,)
        or not np.isfinite(expression).all()
        or not np.isfinite(pose).all()
        or not np.isfinite(betas).all()
    ):
        raise ValueError(
            "Independent SMPL-X requires finite 165-pose, ten-beta and ten-expression inputs"
        )
    body = teacher.body
    buffers = {
        name: getattr(body, name).detach().cpu().numpy().astype(np.float64)
        for name in (
            "v_template",
            "shapedirs",
            "expr_dirs",
            "posedirs",
            "J_regressor",
            "lbs_weights",
        )
    }
    parents = body.parents.detach().cpu().numpy()
    shaped = buffers["v_template"] + np.einsum("vci,i->vc", buffers["shapedirs"], betas)
    identity_shaped = shaped.copy()
    shaped += np.einsum("vci,i->vc", buffers["expr_dirs"], expression)
    joints = buffers["J_regressor"] @ shaped
    rotations = Rotation.from_rotvec(pose.astype(np.float64).reshape(55, 3)).as_matrix()
    transforms = np.tile(np.eye(4), (55, 1, 1))
    for index, parent in enumerate(parents):
        if (index == 0 and parent != -1) or (index > 0 and not 0 <= parent < index):
            raise ValueError("SMPL-X joints must have a topologically ordered 55-joint tree")
        local = np.eye(4)
        local[:3, :3] = rotations[index]
        local[:3, 3] = joints[index] if index == 0 else joints[index] - joints[parent]
        transforms[index] = local if index == 0 else transforms[parent] @ local
    transforms[:, :3, 3] -= np.einsum("nij,nj->ni", transforms[:, :3, :3], joints)
    offsets = (
        ((rotations[1:] - np.eye(3)).reshape(486) @ buffers["posedirs"]).reshape(10475, 3)
        if teacher.pose_blend_shapes
        else np.zeros_like(shaped)
    )
    vertex_transforms = (buffers["lbs_weights"] @ transforms.reshape(55, 16)).reshape(-1, 4, 4)
    posed = np.einsum("vij,vj->vi", vertex_transforms[:, :3, :3], shaped + offsets)
    posed += vertex_transforms[:, :3, 3]
    indices = teacher.vertex_indices.detach().cpu().numpy()
    barycentric = teacher.barycentric.detach().cpu().numpy().astype(np.float64)
    weights = teacher.weights.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(weights).all() or np.abs(weights.sum(-1) - 1).max() > 2e-6:
        raise ValueError("Shared SMPL-X query weights must be normalized")
    return dict(
        shaped=(identity_shaped[indices] * barycentric[..., None]).sum(-2),
        surface=(posed[indices] * barycentric[..., None]).sum(-2),
        linear=(weights @ transforms.reshape(55, 16)).reshape(-1, 4, 4)[:, :3, :3],
    )


def audit_shared_smplx_geometry(model, corpus):
    """Verify actual training geometry before updates; no corpus accuracy waiver."""
    from .data.neuman import crop_affine

    if not corpus.shared_smplx:
        raise ValueError("Shared SMPL-X geometry audit requires the explicit common protocol")
    native = hasattr(model, "method") and model.method == "lhm"
    adapter = model.model.renderer.smplx_model if native else None
    teacher = adapter.teacher if native else model.teacher
    if native and not isinstance(adapter, LHMSMPLXBody):
        raise ValueError("Shared SMPL-X LHM renderer must use the declared body adapter")
    device = teacher.anchors.device
    if device.type != "cuda":
        raise ValueError("Training geometry admission requires actual GPU execution")
    specification = smplx_specification(teacher, corpus.smpl_options["model"])
    if specification["pose_correctives"] != corpus.smpl_options["pose_blend_shapes"]:
        raise ValueError("Shared SMPL-X pose-corrective convention differs")
    camera = np.eye(4)
    camera[2, 3] = 3.5
    calibration = np.array([[512.0, 0, 256], [0, 512.0, 256], [0, 0, 1]])
    synthetic = np.zeros(165, dtype=np.float32)
    synthetic[:6] = [0.2, -0.1, 0.15, 0.15, 0.03, -0.12]
    synthetic[75:81] = [0.1, -0.1, 0.2, -0.12, 0.08, -0.2]
    synthetic[66:75] = [0.1, -0.1, 0.1, 0.05, 0.02, -0.04, -0.02, 0.03, 0.01]
    synthetic[120:126] = [-0.1, 0.03, 0.15, 0.07, -0.11, 0.08]
    cases = [
        ("zero", np.zeros(165), np.zeros(10), np.zeros(10), camera, calibration),
        (
            "root_body_hands_face_shape_expression",
            synthetic,
            np.linspace(-0.8, 0.8, 10),
            np.linspace(-0.4, 0.4, 10),
            camera,
            calibration,
        ),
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
                        annotation["expression"],
                        annotation["body_to_camera"],
                        K,
                    )
                )
    report = dict(
        schema_version=1,
        scope="Zero, articulated root/body/hands/face/shape/expression and nine real motions per dataset; all queries; independent FP64 SMPL-X FK and projection",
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
        for observation, pose, betas, expression, body_to_camera, K in cases:
            reference = independent_smplx_surface(teacher, pose, betas, expression)
            pose = torch.as_tensor(pose, device=device, dtype=torch.float32)[None]
            betas = torch.as_tensor(betas, device=device, dtype=torch.float32)[None]
            expression = torch.as_tensor(expression, device=device, dtype=torch.float32)[None]
            displacement = torch.as_tensor(offsets, device=device, dtype=torch.float32)[None]
            if native:
                motion = smplx_motion(
                    dict(pose=pose[0], betas=betas[0], expression=expression[0]), device
                )
                _, _, bind = adapter.get_query_points(motion, device)
                flat = {key: value[0] if key != "betas" else value for key, value in motion.items()}
                shaped = teacher.shaped_anchors(betas)
                actual, transforms = adapter.transform_to_posed_verts_from_neutral_pose(
                    shaped + displacement, flat, teacher.anchors[None], bind, device
                )
                linear = transforms[0, :, :3, :3].cpu().numpy()
            else:
                surface, linear_tensor = teacher.deformation(pose, betas, expression)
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
                        "Shared SMPL-X audit points must be finite and in front of the camera"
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
                    f"Shared SMPL-X geometry differs: {observation}, coordinate={maximum}, linear={linear_error}, projection={projection_error}"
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
