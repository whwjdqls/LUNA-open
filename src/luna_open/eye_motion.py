"""Versioned eye inputs for native LBS, independent of canonical identity.

Neutral eyes match LHM's video2motion exporter. This is an explicit dataset
adaptation, not a claim that LUNA requires neutral eyes. Original records and
all non-eye fields remain untouched.
"""
import numpy as np

SOURCE_EYES = "source-v1"
NEUTRAL_EYES = "neutral-eyes-v1"


def validate_eye_policy(policy):
    if policy not in (SOURCE_EYES, NEUTRAL_EYES):
        raise ValueError(f"Unknown eye motion policy: {policy!r}")
    return policy


def apply_eye_policy(record, policy):
    validate_eye_policy(policy)
    if policy == SOURCE_EYES:
        return record
    result = dict(record)
    for key in ("leye_pose", "reye_pose"):
        if key in record:
            value = np.asarray(record[key])
            if value.shape != (1, 3) or not np.isfinite(value).all():
                raise ValueError(f"Invalid source eye pose: {key}")
            result[key] = np.zeros_like(value)
        else:
            result[key] = np.zeros((1, 3), dtype=np.float32)
    return result
