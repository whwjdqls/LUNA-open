"""Numerical conversions for native MVHumanNet++ SMPL-X labels.

The release uses six PCA coefficients per flat-mean hand and ten standard
SMPL-X expressions. Pinned LHM uses absolute hand axis angles and a 100-column
expression basis with FLAME face directions. Expression coefficients therefore
require an audited basis mapping; padding alone is not evidence of agreement.
This module supplies numerical operations, not training admission.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from .data.smplx_records import mvhuman_individual, numeric_npz
from .native_motion import MOTION_SHAPES
from .provenance import file_sha256

SOURCE_PROTOCOL = "mvh_native_source_identity_v1"
SMPL_IDENTITY_PROTOCOL = "mvh_smpl_identity_v1"
SHARED_SMPL_PROTOCOL = "mvh_shared_smpl_identity_v1"
SHARED_SMPLX_PROTOCOL = "mvh_shared_smplx_identity_v1"
SOURCE_THRESHOLDS = dict(mean_mm=10.0, p95_mm=30.0, mean_pixels=3.0, p95_pixels=10.0)


def array_evidence(array):
    array = np.ascontiguousarray(array, dtype="<f4")
    return dict(
        shape=list(array.shape),
        dtype=array.dtype.str,
        sha256=hashlib.sha256(array.tobytes()).hexdigest(),
    )


def source_protocol(configuration, contract, method, phase):
    selected = configuration.get("protocol") == SOURCE_PROTOCOL
    if selected:
        if (
            method != "lhm"
            or phase != "reconstruction"
            or contract["objective"] != "shared_photometric"
        ):
            raise ValueError("Native-source identity admission is limited to LHM reconstruction")
        if any(
            entry.get("admission") != SOURCE_PROTOCOL
            for entry in configuration["datasets"].values()
        ):
            raise ValueError("Every native-source identity member needs explicit admission")
    elif any(
        entry.get("admission") == SOURCE_PROTOCOL for entry in configuration["datasets"].values()
    ):
        raise ValueError("Native-source admission requires its separately declared corpus protocol")
    return selected


def smpl_identity_protocol(configuration, contract, method, phase):
    selected = configuration.get("protocol") == SMPL_IDENTITY_PROTOCOL
    if selected:
        if (
            method != "luna"
            or phase != "reconstruction"
            or contract["objective"] != "luna_supervised"
        ):
            raise ValueError("SMPL identity admission is limited to supervised LUNA reconstruction")
        if any(
            entry.get("admission") != SMPL_IDENTITY_PROTOCOL
            for entry in configuration["datasets"].values()
        ):
            raise ValueError("Every SMPL identity member needs explicit admission")
    elif any(
        entry.get("admission") == SMPL_IDENTITY_PROTOCOL
        for entry in configuration["datasets"].values()
    ):
        raise ValueError("SMPL identity admission requires its separately declared protocol")
    return selected


def shared_smpl_identity_protocol(configuration, contract, method, phase):
    selected = configuration.get("protocol") == SHARED_SMPL_PROTOCOL
    if selected:
        objectives = dict(lhm="shared_photometric", luna="luna_supervised")
        if phase != "reconstruction" or contract["objective"] != objectives.get(method):
            raise ValueError("Shared SMPL admission requires LHM/LUNA identity reconstruction")
        if any(
            entry.get("admission") != SHARED_SMPL_PROTOCOL
            for entry in configuration["datasets"].values()
        ):
            raise ValueError("Every shared SMPL identity member needs explicit admission")
    elif any(
        entry.get("admission") == SHARED_SMPL_PROTOCOL
        for entry in configuration["datasets"].values()
    ):
        raise ValueError("Shared SMPL admission requires its declared corpus protocol")
    return selected


def validate_smpl_identity(data, root):
    """Check metric evidence, source provenance and every SMPL fit residual."""
    root, manifest = Path(root).resolve(), data.document
    geometry_path = Path(manifest.get("world_unit_evidence", "")).resolve()
    if (
        manifest.get("dataset") != "mvhumannet_plusplus"
        or manifest.get("source_split") != "train"
        or manifest.get("world_unit_to_meter") != 1.0
        or manifest.get("body_supervision") != "validated_smpl_conversion"
        or not data.require_smpl
        or not geometry_path.is_relative_to(root)
    ):
        raise ValueError("SMPL identity requires validated metric MVHumanNet++ conversion")
    geometry = json.loads(geometry_path.read_text())
    if (
        geometry.get("metric_units_verified") is not True
        or geometry.get("diagnostic_only") is not False
        or geometry.get("failed_checks") != []
        or geometry.get("source_receipt_sha256") != manifest["source_sha256"]["scan.json"]
        or set(geometry.get("scenes", {})) != set(manifest["scenes"])
    ):
        raise ValueError("SMPL identity lacks passing source image/geometry evidence")
    thresholds = dict(mean_vertex_m=0.01, p95_vertex_m=0.03, mean_projection_pixels=3.0)
    for scene, info in manifest["scenes"].items():
        receipt = data._fit_receipts[scene]
        validation = receipt.get("validation", {})
        frame_ids = sorted({row["frame_id"] for row in info["frames"]})
        if (
            receipt.get("source_manifest_sha256") != manifest.get("source_manifest_sha256")
            or receipt.get("frame_ids") != frame_ids
            or validation.get("passed") is not True
            or validation.get("thresholds") != thresholds
            or set(validation.get("observations", [])) != {row["name"] for row in info["frames"]}
            or not receipt.get("source_records_sha256")
            or any(
                manifest["source_sha256"].get(name) != digest
                for name, digest in receipt["source_records_sha256"].items()
            )
        ):
            raise ValueError("SMPL identity fit provenance or coverage differs")
        for key, limit in thresholds.items():
            values = np.asarray(validation.get(key))
            expected_count = (
                len(info["frames"]) if key == "mean_projection_pixels" else len(frame_ids)
            )
            if (
                values.dtype.kind not in "iuf"
                or values.shape != (expected_count,)
                or not np.isfinite(values).all()
                or np.any(values < 0)
                or np.any(values > limit)
            ):
                raise ValueError("SMPL identity fit lacks passing per-frame/per-view residuals")


def shared_smplx_identity_protocol(configuration, contract, method, phase):
    selected = configuration.get("protocol") == SHARED_SMPLX_PROTOCOL
    if selected:
        objectives = dict(lhm="shared_photometric", luna="luna_supervised")
        if phase != "reconstruction" or contract["objective"] != objectives.get(method):
            raise ValueError("Shared SMPL-X admission requires LHM/LUNA identity reconstruction")
        if any(
            entry.get("admission") != SHARED_SMPLX_PROTOCOL
            for entry in configuration["datasets"].values()
        ):
            raise ValueError("Every shared SMPL-X identity member needs explicit admission")
    elif any(
        entry.get("admission") == SHARED_SMPLX_PROTOCOL
        for entry in configuration["datasets"].values()
    ):
        raise ValueError("Shared SMPL-X admission requires its declared corpus protocol")
    return selected


def validate_smplx_identity(data, root):
    """Check metric evidence, source provenance and every SMPL-X fit residual."""
    root, manifest = Path(root).resolve(), data.document
    geometry_path = Path(manifest.get("world_unit_evidence", "")).resolve()
    if (
        manifest.get("dataset") != "mvhumannet_plusplus"
        or manifest.get("source_split") != "train"
        or manifest.get("world_unit_to_meter") != 1.0
        or manifest.get("body_supervision") != "validated_smplx_source"
        or not data.require_smpl
        or not geometry_path.is_relative_to(root)
    ):
        raise ValueError("SMPL-X identity requires validated metric MVHumanNet++ decoding")
    geometry = json.loads(geometry_path.read_text())
    if (
        geometry.get("metric_units_verified") is not True
        or geometry.get("diagnostic_only") is not False
        or geometry.get("failed_checks") != []
        or geometry.get("source_receipt_sha256") != manifest["source_sha256"]["scan.json"]
        or set(geometry.get("scenes", {})) != set(manifest["scenes"])
    ):
        raise ValueError("SMPL-X identity lacks passing source image/geometry evidence")
    thresholds = dict(mean_vertex_m=0.01, p95_vertex_m=0.03, mean_projection_pixels=3.0)
    for scene, info in manifest["scenes"].items():
        receipt = data._fit_receipts[scene]
        validation = receipt.get("validation", {})
        frame_ids = sorted({row["frame_id"] for row in info["frames"]})
        if (
            receipt.get("source_manifest_sha256") != manifest.get("source_manifest_sha256")
            or receipt.get("frame_ids") != frame_ids
            or receipt.get("canonical_pose") != "zero"
            or validation.get("positive_depth") is not True
            or validation.get("passed") is not True
            or validation.get("thresholds") != thresholds
            or set(validation.get("observations", [])) != {row["name"] for row in info["frames"]}
            or not receipt.get("source_records_sha256")
            or any(
                manifest["source_sha256"].get(name) != digest
                for name, digest in receipt["source_records_sha256"].items()
            )
        ):
            raise ValueError("SMPL-X identity fit provenance or coverage differs")
        for key, limit in thresholds.items():
            values = np.asarray(validation.get(key))
            expected_count = (
                len(info["frames"]) if key == "mean_projection_pixels" else len(frame_ids)
            )
            if (
                values.dtype.kind not in "iuf"
                or values.shape != (expected_count,)
                or not np.isfinite(values).all()
                or np.any(values < 0)
                or np.any(values > limit)
            ):
                raise ValueError("SMPL-X identity fit lacks passing per-frame/per-view residuals")


def source_motion(record, components, mapping):
    mvhuman_individual(record)
    # Match the FP32 input convention used by the numerical mapping audit and
    # native renderer, including PCA/expression multiplication rounding.
    record = {key: np.asarray(value, dtype=np.float32) for key, value in record.items()}
    result = dict(
        root_pose=record["global_orient"][0],
        body_pose=record["body_pose"][0].reshape(21, 3),
        jaw_pose=record["jaw_pose"][0],
        leye_pose=record.get("leye_pose", np.zeros((1, 3)))[0],
        reye_pose=record.get("reye_pose", np.zeros((1, 3)))[0],
        lhand_pose=expand_pca_hand(record["left_hand_pose"], components["left"])[0].reshape(15, 3),
        rhand_pose=expand_pca_hand(record["right_hand_pose"], components["right"])[0].reshape(
            15, 3
        ),
        expr=(record["expression"] @ mapping.T)[0],
        trans=record["transl"][0],
        betas=record["betas"][0],
    )
    return {key: np.asarray(value, dtype=np.float32).tolist() for key, value in result.items()}


def passing_quality(quality):
    return all(
        type(quality.get(key)) in (int, float)
        and np.isfinite(quality[key])
        and 0 <= quality[key] <= limit
        for key, limit in SOURCE_THRESHOLDS.items()
    )


def validate_source_receipt(
    manifest, manifest_sha256, receipt, audit, audit_sha256, *, root, source_asset, expected_body
):
    """Bind native labels to actual source files, per-frame audits and geometry.

    This is a separate native-source protocol. Legacy common-comparison and
    LUNA SMPL admission remain unchanged. GPU construction additionally checks
    the expression buffers and the complete dense-point transform chain.
    """
    root, source_asset = Path(root).resolve(), Path(source_asset).resolve()
    if (
        receipt.get("schema_version") != 1
        or receipt.get("protocol") != SOURCE_PROTOCOL
        or receipt.get("all_passed") is not True
        or receipt.get("manifest_sha256") != manifest_sha256
        or receipt.get("audit_sha256") != audit_sha256
        or receipt.get("native_coordinate_frame") != "world"
        or receipt.get("thresholds") != SOURCE_THRESHOLDS
    ):
        raise ValueError("Native-source receipt does not bind this identity corpus")
    if (
        manifest.get("dataset") != "mvhumannet_plusplus"
        or manifest.get("source_split") != "train"
        or manifest.get("world_unit_to_meter") != 1.0
        or audit.get("schema_version") != 2
        or audit.get("status") != "diagnosed"
        or audit.get("source_receipt_sha256") != manifest.get("source_sha256", {}).get("scan.json")
        or audit.get("source_body") != expected_body
        or receipt.get("zero_expression_body_geometry") != expected_body
        or audit.get("source_asset_sha256") != file_sha256(source_asset)
        or receipt.get("native_expression_basis") != audit.get("native_expression_basis")
    ):
        raise ValueError("Native-source assets, basis or coordinate conventions differ")
    geometry_path = Path(manifest.get("world_unit_evidence", "")).resolve()
    if not geometry_path.is_relative_to(root):
        raise ValueError("Native-source geometry evidence must belong to this dataset")
    geometry = json.loads(geometry_path.read_text())
    if (
        receipt.get("geometry_sha256") != file_sha256(geometry_path)
        or geometry.get("metric_units_verified") is not True
        or geometry.get("diagnostic_only") is not False
        or geometry.get("failed_checks") != []
        or geometry.get("source_receipt_sha256") != audit["source_receipt_sha256"]
        or set(geometry.get("scenes", {})) != set(manifest["scenes"])
        or set(receipt.get("scenes", {})) != set(manifest["scenes"])
        or set(audit.get("scenes", {})) != set(manifest["scenes"])
    ):
        raise ValueError("Native-source corpus lacks passing metric/image evidence")
    mapping = np.asarray(audit.get("expression_map"), dtype=np.float32)
    if (
        mapping.shape != (100, 10)
        or not np.isfinite(mapping).all()
        or array_evidence(mapping) != audit.get("expression_map_evidence")
    ):
        raise ValueError("Native-source expression map changed")
    with np.load(source_asset, allow_pickle=False) as asset:
        components = {
            side: asset[key][:6].astype(np.float32)
            for side, key in (("left", "hands_componentsl"), ("right", "hands_componentsr"))
        }
    if any(
        array_evidence(value) != audit.get("pca_components", {}).get(side)
        for side, value in components.items()
    ):
        raise ValueError("Native-source hand component basis changed")
    for scene, info in manifest["scenes"].items():
        observed = {str(row["frame_id"]) for row in info["frames"]}
        supplied = receipt["scenes"][scene]
        if not observed <= supplied.keys():
            raise ValueError(f"Selected native-source motion missing: {scene}")
        for timestamp in sorted(observed):
            row = supplied[timestamp]
            source_file = row.get("source_file", "")
            source_path = (root / source_file).resolve()
            source_hash = manifest["source_sha256"].get(source_file)
            if (
                not source_path.is_relative_to(root)
                or not source_hash
                or source_file not in info["smplx_source_files"]
                or not Path(source_file).stem.isdecimal()
                or int(Path(source_file).stem) != int(timestamp)
                or file_sha256(source_path) != source_hash
                or audit["scenes"][scene]["source_records_sha256"].get(
                    source_file.removeprefix("data/")
                )
                != source_hash
            ):
                raise ValueError("Native-source motion source fingerprint differs")
            expected = source_motion(numeric_npz(source_path), components, mapping)
            for key, shape in MOTION_SHAPES.items():
                values = np.asarray(row.get(key))
                if (
                    values.dtype.kind not in "iuf"
                    or values.shape != shape
                    or not np.isfinite(values).all()
                    or not np.allclose(values, expected[key], atol=1e-7, rtol=0)
                ):
                    raise ValueError(
                        f"Native-source motion differs from original record: {scene}/{timestamp}/{key}"
                    )
            frame_audit = audit["scenes"][scene].get("frames", {}).get(timestamp)
            if not frame_audit:
                raise ValueError("Native-source mapping needs per-frame numerical evidence")
            quality = dict(
                mean_mm=frame_audit["matched_correctives_quality"]["mean_mm"],
                p95_mm=frame_audit["matched_correctives_quality"]["p95_mm"],
                mean_pixels=max(
                    v["mean_pixels"] for v in frame_audit["projection_quality"].values()
                ),
                p95_pixels=max(v["p95_pixels"] for v in frame_audit["projection_quality"].values()),
            )
            if row.get("quality") != quality or not passing_quality(quality):
                raise ValueError(
                    f"Native-source motion lacks passing per-frame numerical evidence: {scene}/{timestamp}"
                )


def independent_fk(buffers, motion):
    """Metric joint transforms using SciPy rotations and explicit composition."""
    from scipy.spatial.transform import Rotation

    shape = buffers["v_template"] + np.einsum("vci,i->vc", buffers["shapedirs"], motion["betas"])
    joints = buffers["J_regressor"] @ shape
    rotations = Rotation.from_rotvec(
        np.concatenate(
            [
                np.asarray(motion[key]).reshape(-1, 3)
                for key in (
                    "root_pose",
                    "body_pose",
                    "jaw_pose",
                    "leye_pose",
                    "reye_pose",
                    "lhand_pose",
                    "rhand_pose",
                )
            ]
        )
    ).as_matrix()
    if len(rotations) != len(joints):
        raise ValueError("Independent FK rotation and joint counts differ")
    global_transforms = np.tile(np.eye(4), (len(joints), 1, 1))
    for index, parent in enumerate(buffers["parents"]):
        local = np.eye(4)
        local[:3, :3] = rotations[index]
        local[:3, 3] = joints[index] if index == 0 else joints[index] - joints[parent]
        global_transforms[index] = local if index == 0 else global_transforms[parent] @ local
    transforms = global_transforms.copy()
    transforms[:, :3, 3] -= np.einsum("nij,nj->ni", global_transforms[:, :3, :3], joints)
    return transforms


def audit_native_renderer(model, corpus):
    """Check actual native expression buffers and sampled full dense skinning.

    Every admitted source row has already passed content and per-frame mesh/view
    checks. This adds nine real motions and a zero motion through the constructed
    40K-point native renderer, comparing all points with independent FP64 FK.
    The returned measurements are execution evidence, not checkpoint identity.
    """
    import torch

    from .native_baselines import blank_motion

    if model.method != "lhm" or not corpus.native_source:
        raise ValueError("Native-source renderer audit requires the explicit LHM protocol")
    body = model.model.renderer.smplx_model
    layer = body.smplx_layer
    basis = array_evidence(layer.expr_dirs.detach().cpu().numpy())
    for receipt in corpus.fit_documents.values():
        if receipt["native_expression_basis"] != basis:
            raise ValueError("Constructed native FLAME expression basis differs from source audit")
        if receipt["zero_expression_body_geometry"] != model.body_specification:
            raise ValueError("Constructed native body differs from source receipt")
    device = layer.v_template.device
    buffers = {
        key: getattr(layer, key)
        .detach()
        .cpu()
        .numpy()
        .astype(np.int64 if key == "parents" else np.float64)
        for key in ("v_template", "shapedirs", "J_regressor", "parents")
    }
    weights = body.skinning_weight.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(weights).all() or np.abs(weights.sum(axis=-1) - 1).max() > 2e-4:
        raise ValueError("Native dense skinning weights are not normalized")
    cases = [
        ("zero", {key: np.zeros(shape, dtype=np.float32) for key, shape in MOTION_SHAPES.items()})
    ]
    for dataset, document in corpus.fit_documents.items():
        scenes = sorted(document["scenes"])
        for index in sorted({0, len(scenes) // 2, len(scenes) - 1}):
            scene = scenes[index]
            timestamps = sorted(document["scenes"][scene], key=int)
            for position in sorted({0, len(timestamps) // 2, len(timestamps) - 1}):
                timestamp = timestamps[position]
                row = document["scenes"][scene][timestamp]
                cases.append(
                    (
                        f"{dataset}/{scene}/{timestamp}",
                        {key: np.asarray(row[key], dtype=np.float32) for key in MOTION_SHAPES},
                    )
                )
    report = dict(
        schema_version=1,
        scope="zero plus nine real motions; full dense points; independent FK; source inverse bind",
        basis_sha256=basis["sha256"],
        maximum_coordinate_error_m=2e-5,
        cases=[],
    )
    with torch.no_grad():
        zero = {
            key: value.reshape(1, *MOTION_SHAPES[key])
            for key, value in blank_motion(device).items()
        }
        query, _, bind = body.get_query_points(zero, device)
        query_np = query[0].detach().cpu().numpy().astype(np.float64)
        inverse_bind = (
            weights @ bind[0].detach().cpu().numpy().astype(np.float64).reshape(55, 16)
        ).reshape(-1, 4, 4)
        shape_dirs = body.shape_dirs.detach().cpu().numpy().astype(np.float64)
        expression_dirs = body.expr_dirs.detach().cpu().numpy().astype(np.float64)
        for observation, raw in cases:
            motion = {
                key: torch.as_tensor(value, dtype=torch.float32, device=device)[None]
                for key, value in raw.items()
            }
            actual, _ = body.transform_to_posed_verts_from_neutral_pose(
                query, motion, query, bind, device
            )
            expression_offset = np.einsum("vci,i->vc", expression_dirs, raw["expr"])
            rest = np.einsum("vij,vj->vi", inverse_bind[:, :3, :3], query_np + expression_offset)
            rest += inverse_bind[:, :3, 3] + np.einsum("vci,i->vc", shape_dirs, raw["betas"])
            transforms = (weights @ independent_fk(buffers, raw).reshape(55, 16)).reshape(-1, 4, 4)
            expected = np.einsum("vij,vj->vi", transforms[:, :3, :3], rest)
            expected += transforms[:, :3, 3] + raw["trans"]
            actual_np = actual[0].detach().cpu().numpy()
            maximum = float(np.abs(actual_np - expected).max())
            if not np.isfinite(actual_np).all() or maximum > report["maximum_coordinate_error_m"]:
                raise ValueError(
                    f"Native dense FK/expression transform differs: {observation}, error={maximum}"
                )
            report["cases"].append(
                dict(observation=observation, points=len(expected), maximum_error_m=maximum)
            )
    report["all_passed"] = True
    return report


def expand_pca_hand(coefficients, components):
    coefficients = np.asarray(coefficients)
    components = np.asarray(components)
    if (
        coefficients.ndim != 2
        or coefficients.shape[1] != 6
        or components.shape != (6, 45)
        or not np.isfinite(coefficients).all()
        or not np.isfinite(components).all()
    ):
        raise ValueError("Expected finite six-component PCA hands with a flat mean")
    return (coefficients @ components).astype(np.float32)


def expression_transfer(source_directions, native_directions):
    """Least-squares map from ten source to 100 native expression coefficients.

    Both directions must refer to the same vertices and metric axes. The caller
    must bind their actual model buffers and check residuals on source meshes
    and calibrated views before using the map for training.
    """
    source = np.asarray(source_directions, dtype=np.float64)
    native = np.asarray(native_directions, dtype=np.float64)
    if (
        source.ndim != 3
        or source.shape[1:] != (3, 10)
        or native.shape != (*source.shape[:2], 100)
        or not np.isfinite(source).all()
        or not np.isfinite(native).all()
    ):
        raise ValueError("Expression directions need matching finite 10/100-column bases")
    source = source.reshape(-1, 10)
    native = native.reshape(-1, 100)
    mapping, _, rank, singular_values = np.linalg.lstsq(native, source, rcond=None)
    if rank != 100:
        raise ValueError("Native expression directions are not full rank")
    residual = (native @ mapping - source).reshape(-1, 3, 10)
    padding = (native[:, :10] - source).reshape(-1, 3, 10)
    return mapping.astype(np.float32), dict(
        native_rank=int(rank),
        native_condition_number=float(singular_values[0] / singular_values[-1]),
        basis_vertex_max_error_m=float(np.linalg.norm(residual, axis=1).max()),
        padded_basis_vertex_max_error_m=float(np.linalg.norm(padding, axis=1).max()),
    )
