"""Opt-in B200 comparison against monolithic backprop on real MVHumanNet++ poses."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(
    os.environ.get("LUNA_UV_RENDER_ADJOINT") != "1", reason="requires the capture assets and a GPU"
)
def test_real_multiview_gradients():
    from tempfile import TemporaryDirectory

    from uv_gaussian_avatar.flow_targets import setup
    from uv_gaussian_avatar.render_diffusion import accumulate_render_gradient
    from uv_gaussian_avatar.train_render_diffusion import pose_losses
    from uv_gaussian_avatar.train_uv_flow import select_batch
    from uv_gaussian_avatar.train_wan_mvh import CaptureProtocol
    from uv_gaussian_avatar.uv_flow import NativeFeatureDecoder

    root = Path(os.environ["LUNA_WORK"])
    with TemporaryDirectory() as tmp:
        args = SimpleNamespace(
            config=Path("configs/lunav2_identity.yaml"),
            cuda_extension=root / "cache/comparison-extensions-lhm-sm100/gsplat_cuda",
            output=Path(tmp),
            uv_representation="native-islands",
            adaptive_decoder=True,
            atlas_size=528,
            adaptive_body_scale=1.2,
            uv_patch_size=16,
            coarse_to_fine=True,
            coarse_range=0.135,
            fine_range=0.015,
            rgb_weight=0.8,
            lpips_weight=1.0,
            ssim_weight=0.2,
            mask_weight=0.5,
        )
        cfg = setup(args)
        torch.manual_seed(cfg["seed"])
        protocol = CaptureProtocol(args, cfg)
        protocol.build_perceptual()
        (record,) = select_batch(protocol, cfg["seed"], 1, 1, 0, 1)
        poses = pose_losses(protocol, record)
        model = NativeFeatureDecoder(protocol).cuda()
        latent = torch.randn(1253, 259, device="cuda", requires_grad=True)
        parameters = list(model.parameters()) + [latent]
        fields = model(latent)
        terms = list(poses(fields))
        direct_loss = sum(sum(protocol.weights[k] * v for k, v in row.items()) for row in terms) / len(terms)
        all_grads = torch.autograd.grad(direct_loss, [*fields.values(), *parameters], retain_graph=True)
        direct_values = all_grads[len(fields) :]
        # Isolate the chain rule using the identical cotangent from a single raster backward.
        fixed_vjp = torch.autograd.grad(
            tuple(fields.values()), parameters, all_grads[: len(fields)], retain_graph=True
        )
        # Reuse identical Gaussian tensors in both rasterizations. Re-decoding would
        # also exercise nondeterministic CUDA scatter-adds in the coarse mesh lift.
        observations = accumulate_render_gradient(fields, poses, protocol.weights, len(terms), 1)
        staged_loss = sum(protocol.weights[k] * v for k, v in observations.items())
        torch.testing.assert_close(direct_loss, staged_loss, rtol=2e-6, atol=1e-7)

        def relative_error(left, right):
            return float((left - right).norm() / right.norm().clamp_min(1e-12))

        left = torch.cat([p.grad.flatten() for p in parameters[:-1]])
        right = torch.cat([g.flatten() for g in direct_values[:-1]])
        errors = [relative_error(left, right), relative_error(latent.grad, direct_values[-1])]
        print(
            dict(
                outfit=record[0],
                poses=len(terms),
                views=len(record[3]),
                loss=float(staged_loss),
                decoder_relative_grad_error=errors[0],
                uv_relative_grad_error=errors[1],
            )
        )
        assert right.norm() > 0 and direct_values[-1].norm() > 0
        fixed_errors = [
            relative_error(torch.cat([g.flatten() for g in fixed_vjp[:-1]]), right),
            relative_error(fixed_vjp[-1], direct_values[-1]),
        ]
        print(dict(identical_gaussian_cotangent_relative_errors=fixed_errors))
        assert max(fixed_errors) < 1e-4
        assert max(errors) < 0.01
        protocol.pool.shutdown()
        protocol.detector.db.close()
