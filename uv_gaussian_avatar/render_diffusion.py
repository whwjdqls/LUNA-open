"""Differentiable Euler generation and streamed rendering adjoints."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def draw_noise(reference, tokens, generator):
    return torch.randn(
        (len(reference), tokens, 259), device=reference.device, dtype=torch.float32, generator=generator
    )


def rollout(velocity_model, condition, noise, steps, *, audit=False):
    """Return the full path (small UV tensors); checkpoint the heavy velocity evaluations."""
    if steps < 1:
        raise ValueError("Euler rollout requires at least one step")
    state = noise
    states, velocities = [state], []
    for index in range(steps):
        # Wan's flow schedulers embed sigma * num_train_timesteps, before the update.
        time = state.new_full((len(state),), (steps - index) * (1000.0 / steps))
        if torch.is_grad_enabled():
            velocity = checkpoint(
                velocity_model, state, condition, time, use_reentrant=False, preserve_rng_state=False
            )
        else:
            velocity = velocity_model(state, condition, time)
        state = state - velocity / steps
        if audit:
            velocity.retain_grad()
            state.retain_grad()
            velocities.append(velocity)
        states.append(state)
    return states, velocities


class RenderDiffusion(nn.Module):
    def __init__(self, transformer, decoder, steps):
        super().__init__()
        self.transformer = transformer
        self.decoder = decoder
        self.steps = steps

    def forward(self, condition, noise, audit=False):
        # Each outfit has an independent canonical avatar and a complete rendering adjoint.
        if len(condition) != 1 or len(noise) != 1:
            raise ValueError("Stream one outfit per forward; accumulate outfits before updating")
        states, velocities = rollout(self.transformer, condition, noise, self.steps, audit=audit)
        return self.decoder(states[-1][0]), states, velocities


def accumulate_render_gradient(
    fields, pose_terms, weights, pose_count, outfit_count, before_model_backward=None
):
    """Accumulate dL/dGaussian pose by pose, then one VJP through decoder and trajectory."""
    leaves = {key: value.detach().requires_grad_() for key, value in fields.items()}
    totals = {key: 0.0 for key in weights}
    count = 0
    for terms in pose_terms(leaves):
        loss = sum(weights[key] * terms[key] for key in weights) / (pose_count * outfit_count)
        loss.backward()
        for key in weights:
            totals[key] += terms[key].detach() / (pose_count * outfit_count)
        count += 1
    if count != pose_count:
        raise ValueError("Submitted pose count differs from the loss denominator")
    if before_model_backward is not None:
        before_model_backward()
    torch.autograd.backward(tuple(fields.values()), tuple(v.grad for v in leaves.values()))
    return totals
