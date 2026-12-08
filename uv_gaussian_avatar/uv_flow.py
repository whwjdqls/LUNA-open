"""Image-conditioned rectified flow over fixed native-island Gaussian features."""
import importlib
import importlib.util
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .canonical_geometry import activate
from .wan_avatar import NativeUVHead, WanUVAvatar, attach_lora, load_wan, wan_modules
from .wan_rope import ExplicitWanRoPE, native_wan_rope


def wan_schedule(source, steps):
    spec = importlib.util.spec_from_file_location('uv_flow_unipc', source / 'wan/utils/fm_solvers_unipc.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scheduler = module.FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
    scheduler.set_timesteps(steps, device='cuda', shift=5.)
    return scheduler


class NativeFeatureDecoder(nn.Module):
    """Decode one unstandardized native UV state using the original Gaussian priors."""

    def __init__(self, protocol, coarse_range=.135, fine_range=.015):
        super().__init__()
        self.layout = protocol.layout
        self.geometry = protocol.geometry
        self.register_buffer('base', protocol.base_log_scale)
        self.coarse_range, self.fine_range = coarse_range, fine_range
        self.cnn = NativeUVHead(1, self.layout.patch_size).cnn

    def forward(self, features):
        charts = []
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=features.is_cuda):
            for i, chart in enumerate(self.layout.islands):
                lo, hi = self.layout.token_offsets[i:i+2]
                grid = chart.scatter(features[None, lo:hi, :256])
                charts.append(chart.gather(self.cnn(grid)))
        raw = torch.cat(charts, dim=1)[0].float()
        return activate(raw, self.base, token_offsets=self.coarse_range * features[:, 256:].tanh(),
                        geometry=self.geometry, fine_range=self.fine_range)[0]


class FeatureCodec(NativeFeatureDecoder):
    def __init__(self, protocol, cache):
        super().__init__(protocol)
        stats = torch.load(cache / 'normalization.pt', weights_only=True)
        if stats['count'] != len(protocol.data['train'].ids) or stats['source']['protocol_sha256'] != protocol.protocol_hash:
            raise ValueError('UV target normalization does not cover the training protocol')
        self.source = stats['source']['teacher_sha256']
        for name in ('mean', 'std'):
            self.register_buffer(name, stats[name])
        self.cnn.load_state_dict(torch.load(cache / 'decoder.pt', weights_only=True))
        self.requires_grad_(False)

    def forward(self, clean):
        return super().forward(clean.float() * self.std + self.mean)


class WanImageEncoder:
    image_side = 16
    encode_image = WanUVAvatar.encode_image

    def __init__(self, vae):
        self.vae = vae
        self.vae.model.requires_grad_(False).eval()


class LHMImageEncoder:
    def __init__(self, source, checkpoint_path, dependencies):
        sys.path.append(str(dependencies))
        sys.path.insert(0, str(source))
        from xformers.ops import fmha
        # The official LHM stack selects a nonfinite FA3 kernel on this cluster's B200s.
        # Use the same attention dispatch as the project's verified LHM inference.
        fmha._set_use_fa3(False)
        from accelerate.state import PartialState
        PartialState()
        module = importlib.import_module('LHM.models.encoders.dinov2_fusion_wrapper')
        class LocalFusion(module.Dinov2FusionWrapper):
            @staticmethod
            def _build_dinov2(model_name, modulation_dim=None):
                return module.Dinov2FusionWrapper._build_dinov2(model_name, modulation_dim, pretrained=False)
        encoder = LocalFusion('dinov2_vitl14_reg', freeze=False, encoder_feat_dim=1024)
        with safe_open(checkpoint_path / 'model.safetensors', framework='pt') as weights:
            encoder.load_state_dict({k.removeprefix('encoder.'): weights.get_tensor(k) for k in weights.keys()
                                     if k.startswith('encoder.')}, strict=True)
        self.encoder = encoder.requires_grad_(False).eval().cuda()
        self.eager = module.Dinov2FusionWrapper.forward.__wrapped__

    @torch.no_grad()
    def encode_image(self, image):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return self.eager(self.encoder, image[None])[0]


class FlowNetwork(nn.Module):
    def __init__(self, args, layout, channels=259, output_channels=None):
        super().__init__()
        output_channels = channels if output_channels is None else output_channels
        module, _ = wan_modules(args.wan_source, args.wan_deps)
        self.sinusoid = module.sinusoidal_embedding_1d
        self.scratch = args.variant == 'scratch'
        if self.scratch:
            dim = 1024
            self.encoder = LHMImageEncoder(args.lhm_source, args.lhm_checkpoint, args.lhm_deps)
            self.input = nn.Linear(channels, dim)
            self.blocks = nn.ModuleList(module.WanAttentionBlock(dim, 4096, 16, cross_attn_norm=True)
                                        for _ in range(20))
            self.time = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
            self.modulate = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
            self.output = module.Head(dim, output_channels, (1, 1, 1))
            freqs = torch.cat([module.rope_params(1024, d) for d in (24, 20, 20)], -1).cuda()
            nn.init.normal_(self.output.head.weight, std=.002)
            nn.init.zeros_(self.output.head.bias)
        else:
            self.wan, vae, _ = load_wan(args.wan_source, args.wan_checkpoint, args.wan_deps)
            dim = self.wan.dim
            self.encoder = WanImageEncoder(vae)
            if args.variant == 'full':
                self.wan.float().requires_grad_(True)
            else:
                attach_lora(self.wan, args.rank)
                self.wan.head.head.float()
            # Use Wan's pretrained patch projection for 192 channels and extend it for native UV features.
            if min(channels, output_channels) <= 192:
                raise ValueError("Wan UV flow needs more than 192 input channels")
            self.extra_in = nn.Linear(channels - 192, dim, bias=False)
            self.extra_out = nn.Linear(dim, output_channels - 192)
            nn.init.normal_(self.extra_out.weight, std=.002)
            nn.init.zeros_(self.extra_out.bias)
            freqs = self.wan.freqs
        self.island = nn.Embedding(len(layout.islands), dim)
        self.uv = nn.Linear(4, dim, bias=False)
        nn.init.normal_(self.island.weight, std=.02)
        nn.init.normal_(self.uv.weight, std=.02)
        self.register_buffer('uv_positions', torch.cat((layout.global_uv, layout.local_uv), -1) * 2 - 1, persistent=False)
        self.register_buffer('island_ids', layout.island_ids, persistent=False)
        _, phases = native_wan_rope(freqs, 16, layout.global_uv)
        self.register_buffer('phases', phases[256:] if self.scratch else phases, persistent=False)
        self.register_buffer('freqs', freqs, persistent=False)

    def forward(self, noisy, images, timestep):
        batch, n, _ = noisy.shape
        if self.scratch:
            e = self.time(self.sinusoid(256, timestep).float())[:, None]
            modulation = self.modulate(e).unflatten(-1, (6, 1024))
        else:
            b = self.wan
            times = torch.stack((torch.zeros_like(timestep), timestep), dim=1)
            e = b.time_embedding(self.sinusoid(b.freq_dim, times.flatten()).float().reshape(batch, 2, -1))
            t = b.time_projection(e).unflatten(-1, (6, b.dim))
            modulation = torch.cat((t[:, :1].expand(-1, 256, -1, -1), t[:, 1:].expand(-1, n, -1, -1)), 1)
            e = e[:, 1:]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pos = self.island(self.island_ids) + self.uv(self.uv_positions)
            if self.scratch:
                x = self.input(noisy) + pos
                context, blocks = images, self.blocks
            else:
                image = b.patch_embedding(images).flatten(2).transpose(1, 2)
                uv = F.linear(noisy[..., :192], b.patch_embedding.weight.flatten(1), b.patch_embedding.bias)
                uv = uv + self.extra_in(noisy[..., 192:]) + pos
                x = torch.cat((image, uv), dim=1)
                context = b.text_embedding(F.pad(image, (0, b.text_embedding[0].in_features - b.dim)))
                blocks = b.blocks
            rope = ExplicitWanRoPE(self.phases)
            lengths = torch.full((batch,), x.shape[1])
            for block in blocks:
                inputs = (x, modulation, lengths, rope, self.freqs, context, None)
                if torch.is_grad_enabled():
                    x = checkpoint(block, *inputs, use_reentrant=False, preserve_rng_state=False)
                else:
                    x = block(*inputs)
            if self.scratch:
                return self.output(x, e).float()
            x = x[:, 256:]
            return torch.cat((b.head(x, e), self.extra_out(b.head.norm(x))), -1).float()


@torch.no_grad()
def sample(network, source, encoded, token_count, seed, steps=50, *, channels=259, valid=None, velocity_skip=None):
    schedule = wan_schedule(source, steps)
    generator = torch.Generator(device=encoded.device).manual_seed(seed)
    state = torch.randn(len(encoded), token_count, channels, device=encoded.device, generator=generator)
    if valid is not None:
        state *= valid
    for index, time in enumerate(schedule.timesteps):
        velocity = network(state, encoded, time.expand(len(encoded)))
        if velocity_skip is not None:
            velocity += velocity_skip(state, schedule.sigmas[index].to(state.device))
        if valid is not None:
            velocity *= valid
        state = schedule.step(velocity, time, state, return_dict=False)[0]
    if not torch.isfinite(state).all():
        raise FloatingPointError('Nonfinite UV state in pure-noise generation')
    return state
