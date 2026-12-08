from types import SimpleNamespace

import torch
from torch.nn import functional as F

from uv_gaussian_avatar.arg_b4 import MHRDecoder, clean_euler
from uv_gaussian_avatar.arg_uv import ArgUVLayout, build_layout


def test_euler_exact_clean_predictor_reaches_target_on_rectified_path():
    clean, noise = torch.randn(3, 22), torch.randn(3, 22)
    state = noise
    for remaining in range(50, 0, -1):
        state = clean_euler(state, clean, remaining)
        sigma = (remaining - 1) / 50
        torch.testing.assert_close(state, (1-sigma)*clean + sigma*noise)
    assert torch.equal(state, clean)


def test_mhr_cnn_receives_both_branches_with_partial_nonsquare_charts():
    masks = [torch.ones(17, 9, dtype=torch.bool), torch.ones(8, 22, dtype=torch.bool)]
    masks[1][:, 3:18] = False
    count = sum(int(m.sum()) for m in masks)
    enc = SimpleNamespace(uv_size=64, components=[
        SimpleNamespace(pixel_mask=m, scale_factor=1, anchor_uv=(0, 0)) for m in masks])
    canonical = {"xyz": torch.randn(1, 1, count, 3), "opacity": torch.ones(1, 1, count, 1)}
    layout = ArgUVLayout(build_layout(enc, canonical, 16))
    tri = torch.randint(0, 8, (count, 3))
    bary = torch.softmax(torch.randn(count, 3), -1)
    decoder = MHRDecoder(layout, dict(vertices=torch.zeros(9,3), triangles=tri, barycentric=bary))
    compact = torch.randn(1, layout.num_tokens, 259, requires_grad=True)
    decoded = decoder(compact)
    assert decoded.shape == (1, count, 22)
    torch.testing.assert_close(decoded[..., 3:7].norm(dim=-1), torch.ones(1, count))
    decoded.square().mean().backward()
    assert all(p.grad.isfinite().all() for p in decoder.parameters())
    assert compact.grad[..., :256].abs().sum() > 0 and compact.grad[..., 256:].abs().sum() > 0


def test_physical_render_adjoint_matches_joint_autograd():
    rng = torch.Generator().manual_seed(2026)
    pred = torch.randn((3,22),generator=rng).requires_grad_()
    clean = torch.randn((3,22),generator=rng)
    scale = torch.rand(22,generator=rng) + .01
    bias = torch.rand(22,generator=rng)
    physical = pred*scale + bias
    direct, = torch.autograd.grad(physical.sin().mean() + F.mse_loss(pred, clean), pred)
    leaf = physical.detach().requires_grad_()
    leaf.sin().mean().backward()
    torch.testing.assert_close(direct, leaf.grad*scale + (2/pred.numel())*(pred.detach()-clean))
