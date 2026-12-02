"""CUDA graph replay for independent framewise MHR optimization on the released rig."""

import torch
from pytorch3d.transforms import rotation_6d_to_matrix
from root_rotation import matrix_to_zyx
from torch.utils._python_dispatch import TorchDispatchMode


class _RigGraphOps(TorchDispatchMode):
    """Provide graph-safe equivalents of two operations inside the frozen TorchScript rig."""

    def __init__(self, head):
        super().__init__()
        first = getattr(head.mhr.pose_correctives_model.pose_dirs_predictor, "0")
        if first.sparse_weight.requires_grad:
            raise ValueError("CUDA graph fitting requires frozen pose-corrective weights")
        self.indices = first.sparse_indices
        self.values = first.sparse_weight
        self.weight = (
            torch.sparse_coo_tensor(self.indices, self.values, first.sparse_shape)
            .coalesce()
            .to_dense()
        )
        self.rotation_shape = (len(head.joint_rotation) - 2, 3, 3)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        # The rig fills all nine entries after copying an empty CPU rotation
        # workspace to the input device. Allocate that workspace on GPU.
        if (
            func == torch.ops.aten.empty.memory_format
            and tuple(args[0][1:]) == self.rotation_shape
            and kwargs.get("device", torch.device("cpu")).type == "cpu"
            and kwargs.get("dtype") == self.values.dtype
        ):
            return func(*args, **dict(kwargs, device=self.values.device))
        # Sparse COO matmul synchronizes during capture. Match the actual frozen
        # parameters before supplying their dense matrix to the same matmul.
        if (
            func == torch.ops.aten._sparse_coo_tensor_with_dims_and_tensors.default
            and tuple(args[2]) == tuple(self.weight.shape)
            and args[3].data_ptr() == self.indices.data_ptr()
            and args[4].data_ptr() == self.values.data_ptr()
        ):
            return self.weight
        return func(*args, **kwargs)


class GraphSolver:
    def __init__(self, nv, head):
        """head is the fitting-only NeutralFace wrapper with cached hand indices."""
        self.nv = nv
        self.head = head
        if head.hand_layout is None:
            raise ValueError("The graph solver needs the fitting rig's hand channel indices")
        device = head.head.hand_pose_mean.device
        self.rig_ops = _RigGraphOps(head.head)
        utils = nv.mhr_utils
        self.xyz = utils._BODY_3DOF_ROT_IDXS_FLAT.to(device)
        self.angle = utils._BODY_1DOF_ROT_IDXS.to(device)
        self.trans = utils._BODY_1DOF_TRANS_IDXS.to(device)
        self.flip = head.head.hand_pose_mean.new_tensor([1.0, -1.0, -1.0])

    def parameters_for_rig(self, variables):
        """Decode each row using Meta's released compact channel order."""
        compact = variables["body_cont"]
        i = 2 * self.xyz.numel()
        j = i + 2 * self.angle.numel()
        body = compact.new_zeros((*compact.shape[:-1], 133))
        axes = compact[..., :i].unflatten(-1, (-1, 6))
        body[..., self.xyz] = self.nv.mhr_utils.batchXYZfrom6D(axes).flatten(-2)
        angles = compact[..., i:j].unflatten(-1, (-1, 2))
        body[..., self.angle] = torch.atan2(angles[..., 0], angles[..., 1])
        body[..., self.trans] = compact[..., j:]
        return dict(
            global_trans=variables["global_trans"],
            global_rot=matrix_to_zyx(rotation_6d_to_matrix(variables["global_rot_6d"])),
            body_pose_params=body,
            hand_pose_params=variables["hand_pose_params"],
            scale_params=variables["scale_params"],
            shape_params=variables["shape_params"],
        )

    def __call__(self, problems, steps):
        """Capture this batch and run fresh Adam states for its independent timestamps."""
        from upstream.torch_fn import geman_mcclure_distance, reproject_multiview, se3_inv

        variables = {
            k: torch.cat([p.initial[k] for p in problems]).detach().requires_grad_(True)
            for k in problems[0].initial
        }
        # Preserve the same inverse and rigid inverse as the upstream reprojection.
        cameras = [se3_inv(p.world_to_camera.inverse()) for p in problems]
        optimizer = torch.optim.Adam(variables.values(), lr=0.003)
        joint_weights = self.nv.KEYPOINT_WEIGHTS[None, None, :]

        def backward():
            state = self.parameters_for_rig(variables)
            with self.rig_ops:
                _, raw = self.head.mhr_forward(**state, return_keypoints=True)
            joints = raw[:, :70] * self.flip
            losses = []
            for i, (p, camera) in enumerate(zip(problems, cameras, strict=True)):
                uv, depth = reproject_multiview(joints[i : i + 1], p.K, camera)
                finite = torch.isfinite(uv).all(dim=-1, keepdim=True)
                uv = torch.where(finite, uv, p.target + 1000)
                w = p.weight * depth.float() * finite.squeeze(-1).float()
                total = w.sum()
                error = geman_mcclure_distance(uv, p.target, 50) * joint_weights * w
                losses.append(error.sum() / torch.where(total == 0, torch.ones_like(total), total))
            torch.stack(losses).sum().backward()

        # Warm up on a side stream. Only the subsequent Adam loop changes parameters.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                backward()
        torch.cuda.current_stream().wait_stream(stream)
        optimizer.zero_grad(set_to_none=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            backward()
        for _ in range(steps):
            graph.replay()
            torch.nn.utils.clip_grad_norm_(
                variables.values(), float("inf"), error_if_nonfinite=True
            )
            optimizer.step()
        # Use the released fitter for final packing and verification on each frame.
        with torch.no_grad():
            return [
                self.nv.opt_params_to_mhr_inputs({k: v[i : i + 1] for k, v in variables.items()})
                for i in range(len(problems))
            ]
