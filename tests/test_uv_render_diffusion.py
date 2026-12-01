from contextlib import nullcontext
from copy import deepcopy

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from uv_gaussian_avatar.render_diffusion import (
    RenderDiffusion,
    accumulate_render_gradient,
    draw_noise,
)


class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(3, 3)
        self.times = []

    def forward(self, state, condition, t):
        self.times.append(t.tolist())
        return self.layer(state + condition).tanh() + t[:, None, None] / 1000


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(3, 2)
        self.calls = 0

    def forward(self, state):
        self.calls += 1
        color, alpha = self.layer(state).unbind(-1)
        return dict(color=color.sigmoid(), alpha=alpha.sigmoid())


def poses(fields):
    for y in (0.1, 0.6, 0.9):
        image = fields["color"] * fields["alpha"]
        yield {"rgb": (image - y).square().mean(), "alpha": (fields["alpha"] - y).abs().mean()}


weights = dict(rgb=0.8, alpha=0.5)


@pytest.mark.parametrize("steps", [1, 2, 4, 8])
def test_trajectory_and_staged_chain_rule(steps):
    torch.manual_seed(14)
    net = RenderDiffusion(Velocity(), Decoder(), steps).double()
    direct = deepcopy(net)
    noise = torch.randn(1, 6, 3, dtype=torch.double, requires_grad=True)
    cond = torch.randn_like(noise)
    fields, states, velocities = net(cond, noise, audit=True)
    assert net.transformer.times == [[(steps - i) * 1000 / steps] for i in range(steps)]
    assert net.decoder.calls == 1
    observations = accumulate_render_gradient(fields, poses, weights, 3, 2)
    assert all(
        s.grad is not None and s.grad.isfinite().all() and s.grad.norm() > 0 for s in states + velocities
    )
    independent = noise.detach().clone().requires_grad_()
    z = independent
    for i in range(steps):
        z = z - direct.transformer(z, cond, z.new_tensor([1000 * (1 - i / steps)])) / steps
    rendered = direct.decoder(z[0])
    loss = sum(sum(weights[k] * v for k, v in row.items()) for row in poses(rendered)) / 6
    loss.backward()
    torch.testing.assert_close(sum(weights[k] * v for k, v in observations.items()), loss)
    torch.testing.assert_close(noise.grad, independent.grad)
    for p, q in zip(net.parameters(), direct.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)
    with torch.no_grad():
        again, _, _ = net.eval()(cond, noise)
    for k in fields:
        torch.testing.assert_close(fields[k], again[k], rtol=0, atol=0)


def test_resume_and_fresh_noise(tmp_path):
    from uv_gaussian_avatar.train_render_diffusion import restore, save

    model = RenderDiffusion(Velocity(), Decoder(), 4)
    opt = torch.optim.AdamW(
        [dict(params=model.transformer.parameters()), dict(params=model.decoder.parameters())]
    )
    sample = torch.ones(1, 3, 3)

    def update(m, o):
        o.zero_grad(set_to_none=True)
        fields, _, _ = m(sample, sample)
        accumulate_render_gradient(fields, poses, weights, 3, 1)
        o.step()

    update(model, opt)
    save(tmp_path, tmp_path / "latest.json", 1, model, opt, {"steps": 4}, 2)
    other = RenderDiffusion(Velocity(), Decoder(), 4)
    other_opt = torch.optim.AdamW(
        [dict(params=other.transformer.parameters()), dict(params=other.decoder.parameters())]
    )
    assert restore(tmp_path / "step-000001.pt", other, other_opt, {"steps": 4}) == 1
    with pytest.raises(ValueError, match="steps"):
        restore(tmp_path / "step-000001.pt", other, other_opt, {"steps": 1})
    for m, o in [(model, opt), (other, other_opt)]:
        update(m, o)
    for a, b in zip(model.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    generator = torch.Generator().manual_seed(31)
    first = draw_noise(sample, 1253, generator)
    assert first.shape == (1, 1253, 259)
    assert not torch.equal(first, draw_noise(sample, 1253, generator))
    torch.testing.assert_close(first, draw_noise(sample, 1253, torch.Generator().manual_seed(31)))


def ddp_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=2)
    try:
        torch.manual_seed(14)
        distributed = DistributedDataParallel(RenderDiffusion(Velocity(), Decoder(), 4))
        reference = deepcopy(distributed.module)
        samples = torch.randn(4, 1, 3, 3)
        for i, item in enumerate(samples[rank * 2 : rank * 2 + 2]):
            with distributed.no_sync() if i == 0 else nullcontext():
                fields, _, _ = distributed(item, item)
                accumulate_render_gradient(fields, poses, weights, 3, 2)
        for item in samples:
            fields, _, _ = reference(item, item)
            accumulate_render_gradient(fields, poses, weights, 3, 4)
        for p, q in zip(distributed.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad)
    finally:
        dist.destroy_process_group()


def test_distributed_equal_outfit_weighting(tmp_path):
    torch.multiprocessing.spawn(ddp_worker, args=(str(tmp_path / "group"),), nprocs=2, join=True)


def test_resume_discards_uncommitted_log_tail(tmp_path):
    from uv_gaussian_avatar.train_render_diffusion import reconcile_history

    path = tmp_path / "training.jsonl"
    path.write_text('{"step": 1}\n{"step": 2}\n{"step":')
    reconcile_history(path, 1)
    assert path.read_text() == '{"step": 1}\n'
    reconcile_history(path, 0)
    assert path.read_text() == ""
