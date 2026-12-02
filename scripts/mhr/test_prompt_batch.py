"""Prompt grouping must preserve the released per-camera gate and input order."""

import pytest
import torch

pytest.importorskip("sam_3d_body")
from sam_views import _grouped_poses, _GroupedCameraPasses, _PromptRequest


class Decoder:
    def __init__(self):
        self.calls = []

    def _initialize_batch(self, batch):
        self.batch = batch

    def run_keypoint_prompt(self, batch, output, keypoints):
        base = output["mhr"]["shape"]
        self.calls.append((len(base), keypoints.shape[1]))
        # Each row must keep its own crop and its ordered valid keypoints.
        refined = base + batch["intrinsic"] + keypoints[..., -1].sum(1, keepdim=True)
        output.update(mhr={"shape": refined})
        return output, keypoints


def test_independent_prompt_groups_and_empty_camera():
    model = Decoder()
    prompts = [[4, 8], [], [3, 5, 6, 7], [5, 3], [7, 9]]
    originals = [
        {
            "mhr": {"shape": torch.tensor([[i]])},
            "image_embeddings": torch.ones(1, 1),
            "condition_info": None,
        }
        for i in range(len(prompts))
    ]

    def finish(i, refinement=None):
        if not prompts[i]:
            return originals[i]["mhr"]["shape"].item()
        keys = torch.tensor(prompts[i]).reshape(1, -1, 1)
        if refinement is None:
            raise _PromptRequest({"intrinsic": torch.tensor([[10 * i]])}, originals[i], keys)
        original_keys, pose = refinement
        torch.testing.assert_close(keys, original_keys)
        assert originals[i]["mhr"]["shape"].item() == i
        return pose["shape"].item()

    assert _grouped_poses(model, 5, finish) == [
        sum(p) + 11 * i if p else i for i, p in enumerate(prompts)
    ]
    assert model.calls == [(3, 2), (1, 4)]


def test_changed_replay_prompt_uses_single_camera_decoder():
    model = Decoder()
    keys = torch.tensor([[[4]]])
    replay = _GroupedCameraPasses(
        model, {}, {}, {}, (torch.zeros_like(keys), {"shape": torch.zeros(1, 1)})
    )
    out, _ = replay.run_keypoint_prompt(
        {"intrinsic": torch.tensor([[3]])}, {"mhr": {"shape": torch.tensor([[2]])}}, keys
    )
    assert int(out["mhr"]["shape"]) == 9
    assert model.calls == [(1, 1)] and model.body_batch_idx == [0] and model.hand_batch_idx == []
