"""Body geometry and motion conventions admitted by the native comparison.

The pinned LHM/LHM++ renderers use neutral SMPL-X, ten shape coefficients,
absolute axis-angle hands with a flat mean, and no target pose correctives.
NeuMan conversions have zero expressions. Nonzero DNA expressions require a
separate validation of the native FLAME bases before this gate can be extended.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

MOTION_SHAPES = dict(
    root_pose=(3,),
    body_pose=(21, 3),
    jaw_pose=(3,),
    leye_pose=(3,),
    reye_pose=(3,),
    lhand_pose=(15, 3),
    rhand_pose=(15, 3),
    expr=(100,),
    trans=(3,),
    betas=(10,),
)
OPTIONAL_ZERO_FIELDS = {"jaw_pose", "leye_pose", "reye_pose", "expr"}
CONVENTIONS = dict(
    model_type="smplx",
    gender="neutral",
    length_units="meters",
    rotation_format="axis_angle",
    rotation_units="radians",
    hand_pose="absolute_axis_angle_flat_mean",
    shape_coefficients=10,
    pose_correctives=False,
    expression="zero",
)
GEOMETRY_SHAPES = dict(
    v_template=(10475, 3),
    shapedirs=(10475, 3, 10),
    J_regressor=(55, 10475),
    lbs_weights=(10475, 55),
    parents=(55,),
    faces_tensor=(20908, 3),
    pose_mean=(165,),
)


def body_specification(layer, *, pose_correctives=False):
    """Hash the actual FP32 body buffers, independently of file serialization.

    Expression and pose directions are excluded because admitted motion uses
    zero expressions and disabled target pose correctives. The Gaussian query
    template and inverse bind remain native model provenance, not fit geometry.
    """
    if (
        layer.gender != "neutral"
        or layer.num_betas != 10
        or layer.use_pca
        or not layer.flat_hand_mean
        or pose_correctives is not False
    ):
        raise ValueError(
            "Native body requires neutral, ten-beta, flat-hand SMPL-X without pose correctives"
        )
    geometry = {}
    for name, shape in GEOMETRY_SHAPES.items():
        raw = getattr(layer, name).detach().cpu().numpy()
        if raw.shape != shape or not np.isfinite(raw).all():
            raise ValueError(f"Unexpected native body buffer: {name}")
        array = np.ascontiguousarray(
            raw, dtype="<i8" if name in {"parents", "faces_tensor"} else "<f4"
        )
        if name == "pose_mean" and np.any(array != 0):
            raise ValueError("Native hand rotations must use a flat pose mean")
        geometry[name] = dict(
            shape=list(shape),
            dtype=array.dtype.str,
            sha256=hashlib.sha256(array.tobytes()).hexdigest(),
        )
    digest = hashlib.sha256(
        json.dumps(geometry, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return dict(schema_version=1, **CONVENTIONS, geometry=geometry, geometry_sha256=digest)


def body_specification_from_asset(asset: Path, *, pose_correctives=False):
    import smplx

    layer = smplx.SMPLX(
        str(asset),
        gender="neutral",
        num_betas=10,
        use_pca=False,
        flat_hand_mean=True,
        use_face_contour=False,
        num_expression_coeffs=10,
    )
    return body_specification(layer, pose_correctives=pose_correctives)


def configured_body_specification(options, resolve_path):
    config = json.loads(resolve_path(options["architecture"]).read_text())
    if config["shape_param_dim"] != 10:
        raise ValueError("Native body shape dimension must be ten")
    directory = Path(config["human_model_path"])
    if not directory.is_absolute():
        directory = resolve_path(options["runtime"]) / directory
    return body_specification_from_asset(
        directory / "smplx/SMPLX_NEUTRAL.npz",
        pose_correctives=config.get("apply_pose_blendshape", False),
    )


def native_body_specifications(models, resolve_path):
    """Check both baseline asset templates even when the selected method is LUNA."""
    bodies = {}
    for method in ("lhm", "lhmpp"):
        if method not in models:
            raise ValueError(f"Common comparison lacks native body configuration: {method}")
        bodies[method] = configured_body_specification(models[method], resolve_path)
    return bodies


def validate_body_binding(fits, coordinate_frame, native_bodies):
    if fits.get("schema_version") != 2:
        raise ValueError("Native motion needs a version-2 receipt with body conventions")
    if (
        coordinate_frame not in {"body", "world"}
        or fits.get("native_coordinate_frame") != coordinate_frame
    ):
        raise ValueError("Native receipt and configured coordinate frame differ")
    if set(native_bodies) != {"lhm", "lhmpp"}:
        raise ValueError("Native body validation requires both LHM and LHM++ templates")
    body = fits.get("native_body", {})
    if any(body.get(key) != value for key, value in CONVENTIONS.items()):
        raise ValueError("Native motion has incompatible units or body/pose conventions")
    for method, expected in native_bodies.items():
        if body != expected:
            raise ValueError(f"Native motion body geometry differs from {method}")


def validate_motion_fields(row, observation):
    for name, shape in MOTION_SHAPES.items():
        if name not in row:
            if name in OPTIONAL_ZERO_FIELDS:
                continue
            raise ValueError(f"Native body field missing: {observation}/{name}")
        try:
            value = np.asarray(row[name])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Malformed native body field: {observation}/{name}") from error
        if (
            value.dtype.kind not in "iuf"
            or value.shape not in {shape, (1, *shape)}
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid native body field shape or values: {observation}/{name}")
        if name == "expr" and np.any(value != 0):
            raise ValueError(
                f"Nonzero native expressions require validated FLAME mapping: {observation}"
            )
