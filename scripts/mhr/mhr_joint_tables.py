"""Expose Meta's compact-body joint tables to the NVIDIA fit parameter conversion."""

import ast
import inspect

import torch


def install_tables(mhr_utils):
    names = {"all_param_3dof_rot_idxs", "all_param_1dof_rot_idxs", "all_param_1dof_trans_idxs"}
    function = ast.parse(inspect.getsource(mhr_utils.compact_cont_to_model_params_body)).body[0]
    for node in function.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        if name in names:
            table = torch.tensor(ast.literal_eval(node.value.args[0]), dtype=torch.long)
            setattr(mhr_utils, "_BODY_" + name.removeprefix("all_param_").upper(), table)
    mhr_utils._BODY_3DOF_ROT_IDXS_FLAT = mhr_utils._BODY_3DOF_ROT_IDXS.flatten()
