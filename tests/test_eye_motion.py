import copy

import numpy as np
import pytest

from luna_open.eye_motion import NEUTRAL_EYES, SOURCE_EYES, apply_eye_policy


def test_neutral_policy_preserves_source_and_every_non_eye_field():
    record = {key: np.arange(width, dtype=np.float32)[None] for key, width in
              (("body_pose", 63), ("jaw_pose", 3), ("leye_pose", 3),
               ("reye_pose", 3), ("expression", 10), ("betas", 10),
               ("transl", 3), ("global_orient", 3), ("left_hand_pose", 6),
               ("right_hand_pose", 6))}
    before = copy.deepcopy(record)
    corrected = apply_eye_policy(record, NEUTRAL_EYES)
    assert corrected is not record
    for key, value in record.items():
        np.testing.assert_array_equal(value, before[key])
        if key in ("leye_pose", "reye_pose"):
            assert corrected[key].shape == value.shape
            assert corrected[key].dtype == value.dtype
            assert not corrected[key].any()
            assert not np.shares_memory(corrected[key], value)
        else:
            assert corrected[key] is value
    assert apply_eye_policy(record, SOURCE_EYES) is record


def test_absent_eyes_and_repeat_application_are_neutral():
    original = {"jaw_pose": np.ones((1, 3), dtype=np.float32)}
    result = apply_eye_policy(original, NEUTRAL_EYES)
    for key in ("leye_pose", "reye_pose"):
        assert result[key].shape == (1, 3)
        assert not result[key].any()
        np.testing.assert_array_equal(apply_eye_policy(result, NEUTRAL_EYES)[key], result[key])
    assert set(original) == {"jaw_pose"}


@pytest.mark.parametrize("value", [np.ones(3), np.full((1, 3), np.nan)])
def test_neutral_policy_does_not_hide_invalid_eye_records(value):
    with pytest.raises(ValueError, match="Invalid source eye"):
        apply_eye_policy({"leye_pose": value}, NEUTRAL_EYES)


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError, match="Unknown eye motion policy"):
        apply_eye_policy({}, "zero-everything")
