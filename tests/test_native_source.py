"""Refuse unsupported hand conventions and verify independent basis mapping."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from luna_open.native_source import (
    SMPL_IDENTITY_PROTOCOL,
    SOURCE_PROTOCOL,
    SOURCE_THRESHOLDS,
    array_evidence,
    expand_pca_hand,
    expression_transfer,
    independent_fk,
    smpl_identity_protocol,
    source_motion,
    source_protocol,
    validate_smpl_identity,
    validate_source_receipt,
)
from luna_open.provenance import file_sha256


def test_shared_standard_smplx_protocol_limits_methods_and_requires_explicit_members():
    from luna_open.native_source import SHARED_SMPLX_PROTOCOL, shared_smplx_identity_protocol

    config = dict(
        protocol=SHARED_SMPLX_PROTOCOL, datasets=dict(mvh=dict(admission=SHARED_SMPLX_PROTOCOL))
    )
    for method, objective in (("lhm", "shared_photometric"), ("luna", "luna_supervised")):
        assert shared_smplx_identity_protocol(
            config, dict(objective=objective), method, "reconstruction"
        )
        with pytest.raises(ValueError, match="identity reconstruction"):
            shared_smplx_identity_protocol(config, dict(objective=objective), method, "animation")
    with pytest.raises(ValueError, match="identity reconstruction"):
        shared_smplx_identity_protocol(
            config, dict(objective="shared_photometric"), "lhmpp", "reconstruction"
        )
    config["datasets"]["mvh"]["admission"] = "mvh_shared_smpl_identity_v1"
    with pytest.raises(ValueError, match="explicit admission"):
        shared_smplx_identity_protocol(
            config, dict(objective="shared_photometric"), "lhm", "reconstruction"
        )


def test_standard_decoder_keeps_fp32_pca_face_and_expression():
    from luna_open.data.smplx_records import mvhuman_standard_smplx

    widths = dict(
        betas=10,
        global_orient=3,
        transl=3,
        body_pose=63,
        left_hand_pose=6,
        right_hand_pose=6,
        jaw_pose=3,
        expression=10,
        leye_pose=3,
        reye_pose=3,
    )
    record = {key: np.linspace(-0.3, 0.3, width)[None] for key, width in widths.items()}
    record["scale"] = np.ones(1)
    components = {side: np.eye(45, dtype=np.float64)[:6] for side in ("left", "right")}
    actual = mvhuman_standard_smplx(record, components)
    for key, start, stop in (
        ("global_orient", 0, 3),
        ("body_pose", 3, 66),
        ("jaw_pose", 66, 69),
        ("leye_pose", 69, 72),
        ("reye_pose", 72, 75),
    ):
        np.testing.assert_array_equal(actual["pose"][start:stop], record[key][0].astype(np.float32))
    np.testing.assert_array_equal(
        actual["pose"][75:120],
        (record["left_hand_pose"].astype(np.float32) @ components["left"].astype(np.float32))[0],
    )
    np.testing.assert_array_equal(actual["expression"], record["expression"][0].astype(np.float32))
    np.testing.assert_array_equal(actual["transl"], record["transl"][0].astype(np.float32))


def test_pca_hands_expand_in_the_released_flat_mean_convention():
    components = np.zeros((6, 45), dtype=np.float32)
    components[0, :3] = [1, 2, 3]
    components[5, -3:] = [-2, 0, 4]
    coefficients = np.array([[2, 0, 0, 0, 0, -1]], dtype=np.float32)
    actual = expand_pca_hand(coefficients, components)
    np.testing.assert_array_equal(actual[0, :3], [2, 4, 6])
    np.testing.assert_array_equal(actual[0, -3:], [2, 0, -4])
    with pytest.raises(ValueError, match="six-component"):
        expand_pca_hand(np.zeros((1, 45)), components)
    coefficients[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        expand_pca_hand(coefficients, components)


def test_expression_mapping_recovers_known_coefficients_when_padding_is_wrong():
    # Independent full-rank native basis, with source directions in columns
    # 20--29. Simple coefficient padding would place them in the wrong columns.
    native = np.eye(102, 100).reshape(34, 3, 100)
    source = native[:, :, 20:30].copy()
    mapping, evidence = expression_transfer(source, native)
    expressions = np.arange(1, 11, dtype=np.float32)
    predicted = np.einsum("vdc,c->vd", native, mapping @ expressions)
    expected = np.einsum("vdc,c->vd", source, expressions)
    np.testing.assert_allclose(predicted, expected, atol=1e-7)
    assert evidence["basis_vertex_max_error_m"] < 1e-10
    assert evidence["padded_basis_vertex_max_error_m"] >= 1.0


def test_expression_mapping_refuses_changed_topology_and_rank_deficiency():
    native = np.eye(102, 100).reshape(34, 3, 100)
    source = native[:, :, :10].copy()
    with pytest.raises(ValueError, match="matching"):
        expression_transfer(source[:-1], native)
    native[:, :, 99] = native[:, :, 98]
    with pytest.raises(ValueError, match="full rank"):
        expression_transfer(source, native)


@pytest.fixture
def source_receipt(tmp_path):
    components = np.eye(45, dtype=np.float32)
    asset = tmp_path / "source.npz"
    np.savez(asset, hands_componentsl=components, hands_componentsr=components)
    values = {
        key: np.zeros((1, width), dtype=np.float32)
        for key, width in dict(
            betas=10,
            global_orient=3,
            transl=3,
            body_pose=63,
            left_hand_pose=6,
            right_hand_pose=6,
            jaw_pose=3,
            expression=10,
        ).items()
    }
    values["scale"] = np.ones(1, dtype=np.float32)
    values["expression"][0, 0] = 0.5
    values["left_hand_pose"][0, 2] = 0.25
    name = "data/train/100001/smplx_params_new/0025.npz"
    p = tmp_path / name
    p.parent.mkdir(parents=True)
    np.savez(p, **values)
    mapping = np.zeros((100, 10), dtype=np.float32)
    mapping[20:30] = np.eye(10)
    motion = source_motion(values, {side: components[:6] for side in ("left", "right")}, mapping)
    geometry = tmp_path / "geometry.json"
    geometry.write_text(
        json.dumps(
            dict(
                metric_units_verified=True,
                diagnostic_only=False,
                failed_checks=[],
                source_receipt_sha256="scan",
                scenes={"100001": {}},
            )
        )
    )
    manifest = dict(
        dataset="mvhumannet_plusplus",
        source_split="train",
        world_unit_to_meter=1.0,
        world_unit_evidence=str(geometry),
        source_sha256={"scan.json": "scan", name: file_sha256(p)},
        scenes={"100001": dict(frames=[dict(frame_id=25)], smplx_source_files=[name])},
    )
    body, basis = {"fixture_body": True}, {"fixture_basis": True}
    quality = dict(mean_mm=0.1, p95_mm=0.2, mean_pixels=0.1, p95_pixels=0.2)
    frame = dict(
        matched_correctives_quality={k: quality[k] for k in ("mean_mm", "p95_mm")},
        projection_quality={"0": {k: quality[k] for k in ("mean_pixels", "p95_pixels")}},
    )
    audit = dict(
        schema_version=2,
        status="diagnosed",
        source_receipt_sha256="scan",
        source_body=body,
        source_asset_sha256=file_sha256(asset),
        native_expression_basis=basis,
        expression_map=mapping.tolist(),
        expression_map_evidence=array_evidence(mapping),
        pca_components={side: array_evidence(components[:6]) for side in ("left", "right")},
        scenes={
            "100001": dict(
                source_records_sha256={name.removeprefix("data/"): file_sha256(p)},
                frames={"25": frame},
            )
        },
    )
    receipt = dict(
        schema_version=1,
        protocol=SOURCE_PROTOCOL,
        all_passed=True,
        manifest_sha256="manifest",
        audit_sha256="audit",
        native_coordinate_frame="world",
        thresholds=SOURCE_THRESHOLDS,
        zero_expression_body_geometry=body,
        native_expression_basis=basis,
        geometry_sha256=file_sha256(geometry),
        scenes={"100001": {"25": dict(source_file=name, quality=quality, **motion)}},
    )

    def validate(candidate):
        validate_source_receipt(
            manifest,
            "manifest",
            candidate,
            audit,
            "audit",
            root=tmp_path,
            source_asset=asset,
            expected_body=body,
        )

    return receipt, validate, geometry


def test_native_source_receipt_preserves_nonzero_face_and_pca_hands(source_receipt):
    receipt, validate, _ = source_receipt
    validate(receipt)
    row = receipt["scenes"]["100001"]["25"]
    assert row["expr"][20] == 0.5 and sum(row["expr"]) == 0.5
    assert row["lhand_pose"][0][2] == 0.25


def test_native_source_receipt_refuses_motion_tampering_and_stale_basis(source_receipt):
    receipt, validate, _ = source_receipt
    modified = copy.deepcopy(receipt)
    modified["scenes"]["100001"]["25"]["trans"][0] = 0.1
    with pytest.raises(ValueError, match="original record"):
        validate(modified)
    modified = copy.deepcopy(receipt)
    modified["native_expression_basis"] = {"changed": True}
    with pytest.raises(ValueError, match="basis"):
        validate(modified)


def test_diagnostic_geometry_cannot_admit_training_even_if_rehashed(source_receipt):
    receipt, validate, geometry = source_receipt
    document = json.loads(geometry.read_text())
    document["diagnostic_only"] = True
    geometry.write_text(json.dumps(document))
    receipt["geometry_sha256"] = file_sha256(geometry)
    with pytest.raises(ValueError, match="metric/image evidence"):
        validate(receipt)


def test_native_source_protocol_cannot_bypass_luna_smpl_or_legacy_gates():
    configuration = dict(
        protocol=SOURCE_PROTOCOL, datasets={"mvh": dict(admission=SOURCE_PROTOCOL)}
    )
    contract = dict(objective="shared_photometric")
    assert source_protocol(configuration, contract, "lhm", "reconstruction")
    with pytest.raises(ValueError, match="limited to LHM"):
        source_protocol(configuration, contract, "luna", "reconstruction")
    with pytest.raises(ValueError, match="limited to LHM"):
        source_protocol(configuration, contract, "lhm", "animation")
    configuration.pop("protocol")
    with pytest.raises(ValueError, match="separately declared"):
        source_protocol(configuration, contract, "lhm", "reconstruction")
    assert not source_protocol(dict(datasets={"mvh": {}}), contract, "lhm", "reconstruction")


def test_independent_fk_composes_parent_and_child_rotations_in_metric_space():
    from luna_open.native_motion import MOTION_SHAPES

    vertices = np.zeros((55, 3), dtype=np.float64)
    vertices[:, 0] = np.arange(55)
    parents = np.zeros(55, dtype=np.int64)
    parents[0], parents[2] = -1, 1
    buffers = dict(
        v_template=vertices,
        shapedirs=np.zeros((55, 3, 10)),
        J_regressor=np.eye(55),
        parents=parents,
    )
    motion = {key: np.zeros(shape) for key, shape in MOTION_SHAPES.items()}
    motion["root_pose"][2] = np.pi / 2
    motion["body_pose"][0, 2] = np.pi / 2
    transforms = independent_fk(buffers, motion)
    actual = transforms[2, :3, :3] @ vertices[2] + transforms[2, :3, 3]
    np.testing.assert_allclose(actual, [-1, 1, 0], atol=1e-12)


def test_smpl_identity_checks_numerical_residuals_after_conversion(tmp_path):
    geometry = tmp_path / "geometry.json"
    geometry.write_text(
        json.dumps(
            dict(
                metric_units_verified=True,
                diagnostic_only=False,
                failed_checks=[],
                source_receipt_sha256="scan",
                scenes={"scene": {}},
            )
        )
    )
    manifest = dict(
        dataset="mvhumannet_plusplus",
        source_split="train",
        world_unit_to_meter=1.0,
        body_supervision="validated_smpl_conversion",
        world_unit_evidence=str(geometry),
        source_manifest_sha256="original",
        source_sha256={"scan.json": "scan", "record": "recordhash"},
        scenes={"scene": dict(frames=[dict(frame_id=25, name="cam0-25.png")])},
    )
    validation = dict(
        passed=True,
        thresholds=dict(mean_vertex_m=0.01, p95_vertex_m=0.03, mean_projection_pixels=3.0),
        observations=["cam0-25.png"],
        mean_vertex_m=[0.001],
        p95_vertex_m=[0.002],
        mean_projection_pixels=[0.1],
    )
    receipt = dict(
        source_manifest_sha256="original",
        frame_ids=[25],
        validation=validation,
        source_records_sha256={"record": "recordhash"},
    )
    data = SimpleNamespace(document=manifest, require_smpl=True, _fit_receipts={"scene": receipt})
    validate_smpl_identity(data, tmp_path)
    validation["mean_vertex_m"] = [0.011]
    with pytest.raises(ValueError, match="residuals"):
        validate_smpl_identity(data, tmp_path)
    validation["mean_vertex_m"] = [0.001]
    receipt["source_records_sha256"]["record"] = "changed"
    with pytest.raises(ValueError, match="provenance"):
        validate_smpl_identity(data, tmp_path)


def test_smpl_identity_protocol_requires_luna_supervision_and_preserves_other_gates():
    configuration = dict(
        protocol=SMPL_IDENTITY_PROTOCOL, datasets={"mvh": dict(admission=SMPL_IDENTITY_PROTOCOL)}
    )
    assert smpl_identity_protocol(
        configuration, dict(objective="luna_supervised"), "luna", "reconstruction"
    )
    for method, phase, objective in (
        ("lhm", "reconstruction", "shared_photometric"),
        ("luna", "animation", "luna_supervised"),
        ("luna", "reconstruction", "shared_photometric"),
    ):
        with pytest.raises(ValueError, match="limited to supervised LUNA"):
            smpl_identity_protocol(configuration, dict(objective=objective), method, phase)
    assert not smpl_identity_protocol(
        dict(datasets={"mvh": {}}), dict(objective="luna_supervised"), "luna", "reconstruction"
    )


def test_source_motion_uses_the_audited_fp32_multiplication_without_changing_originals():
    generator = np.random.default_rng(97)
    record = {
        key: generator.normal(size=(1, width))
        for key, width in dict(
            betas=10,
            global_orient=3,
            transl=3,
            body_pose=63,
            left_hand_pose=6,
            right_hand_pose=6,
            jaw_pose=3,
            expression=10,
        ).items()
    }
    record["scale"] = np.ones(1)
    components = {
        side: generator.normal(size=(6, 45)).astype(np.float32) for side in ("left", "right")
    }
    mapping = generator.normal(size=(100, 10)).astype(np.float32)
    actual = source_motion(record, components, mapping)
    expected_hand = record["left_hand_pose"].astype(np.float32) @ components["left"]
    expected_expression = record["expression"].astype(np.float32) @ mapping.T
    np.testing.assert_array_equal(
        np.asarray(actual["lhand_pose"], dtype=np.float32).reshape(1, 45), expected_hand
    )
    np.testing.assert_array_equal(
        np.asarray(actual["expr"], dtype=np.float32)[None], expected_expression
    )
    assert record["expression"].dtype == np.float64
