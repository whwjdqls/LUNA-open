"""The CUDA replay path must decode the released rig's pose and shape for each row."""

from types import SimpleNamespace

import pytest
import torch


def test_graph_mode_packs_the_solver_output_for_each_timestamp(monkeypatch):
    import fit_framewise as fw

    capture = SimpleNamespace(frames={3: [0, 1], 11: [0, 1]})
    monkeypatch.setattr(
        fw,
        "prepare_frame",
        lambda cap, frame, *args: SimpleNamespace(metadata={"frame": frame}),
    )
    monkeypatch.setattr(
        fw,
        "finish_frame",
        lambda problem, state, model, layer, steps, size: (problem.metadata, state, steps, size),
    )

    def solve(problems, steps):
        return [problem.metadata["frame"] * 10 for problem in problems]

    assert fw.fit_frames(capture, [3, 11], None, None, None, None, 200, graph_solver=solve) == [
        ({"frame": 3, "cuda_graph_solver": True}, 30, 200, 2),
        ({"frame": 11, "cuda_graph_solver": True}, 110, 200, 2),
    ]


def test_graph_parameter_decoding_preserves_per_frame_values_and_gradients():
    mhr_utils = pytest.importorskip("sam_3d_body.models.modules.mhr_utils")
    torch3d = pytest.importorskip("pytorch3d.transforms")
    from graph_solver import GraphSolver
    from mhr_joint_tables import install_tables

    install_tables(mhr_utils)
    solver = object.__new__(GraphSolver)
    solver.nv = SimpleNamespace(mhr_utils=mhr_utils)
    solver.xyz = mhr_utils._BODY_3DOF_ROT_IDXS_FLAT
    solver.angle = mhr_utils._BODY_1DOF_ROT_IDXS
    solver.trans = mhr_utils._BODY_1DOF_TRANS_IDXS
    gen = torch.Generator().manual_seed(51)
    batch = {
        name: torch.randn(3, width, generator=gen, requires_grad=True)
        for name, width in {
            "global_rot_6d": 6,
            "global_trans": 3,
            "body_cont": 260,
            "hand_pose_params": 108,
            "shape_params": 45,
            "scale_params": 28,
        }.items()
    }
    actual = solver.parameters_for_rig(batch)
    expected = dict(
        global_rot=torch3d.matrix_to_euler_angles(
            torch3d.rotation_6d_to_matrix(batch["global_rot_6d"]), "ZYX"
        ),
        body_pose_params=mhr_utils.compact_cont_to_model_params_body(batch["body_cont"]),
        **{
            name: batch[name]
            for name in ("hand_pose_params", "shape_params", "scale_params", "global_trans")
        },
    )
    weights = {k: torch.randn(v.shape, generator=gen) for k, v in actual.items()}
    for k in actual:
        torch.testing.assert_close(actual[k], expected[k], rtol=0, atol=0)

    def gradient(x):
        return torch.autograd.grad(
            sum((v * weights[k]).sum() for k, v in x.items()), batch.values()
        )

    for old, new in zip(gradient(expected), gradient(actual), strict=True):
        torch.testing.assert_close(old, new)
