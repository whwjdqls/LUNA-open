"""Clean-map diffusion on the original ARG MHR texels, with a native island CNN."""

import torch
from torch import nn
from torch.nn import functional as F

from .arg_uv import ArgUVLayout, CHANNELS
from .native_islands import IslandPatches
from .uv_flow import FlowNetwork
from .wan_avatar import NativeUVHead


class MHRDecoder(nn.Module):
    def __init__(self, layout, topology):
        super().__init__()
        patch = layout.template["patch_size"]
        self.charts = nn.ModuleList()
        self.slices = []
        start = 0
        for chart in layout.islands:
            h, w = chart["size"]
            item = IslandPatches(chart["mask"], (0, 0, w, h), max(w, h),
                                 layout.template["anchors"][start:start + chart["samples"]], patch)
            self.charts.append(item)
            start += chart["samples"]
            self.slices.append(chart["tokens"])
        parents = torch.cat([chart.dense_to_patch + sum(self.slices[:i]) for i, chart in enumerate(self.charts)])
        if not torch.equal(parents, layout.indices // (patch * patch)):
            raise ValueError("Decoder and noising disagree on dense patch order")
        tri, bary = topology["triangles"], topology["barycentric"]
        mass = torch.zeros(len(topology["vertices"])).index_add_(0, tri.flatten(), bary.flatten())
        for name, value in dict(parent=parents, tri=tri, bary=bary, mass=mass).items():
            self.register_buffer(name, value, persistent=False)
        self.cnn = NativeUVHead(1, patch, output_channels=CHANNELS).cnn

    def forward(self, compact):
        charts = []
        with torch.autocast(compact.device.type, torch.bfloat16, enabled=compact.is_cuda):
            for chart, part in zip(self.charts, compact[..., :256].split(self.slices, dim=1), strict=True):
                charts.append(chart.gather(self.cnn(chart.scatter(part))))
        raw = torch.cat(charts, 1).float()
        # B4's bounded canonical displacement, lifted across seams on the MHR mesh.
        coarse = .135 * compact[..., 256:].float().tanh().index_select(1, self.parent)
        vertices = coarse.new_zeros(len(coarse), len(self.mass), 3)
        for index, weights in zip(self.tri.T, self.bary.T):
            vertices.index_add_(1, index, coarse * weights[:, None])
        vertices = vertices / self.mass.clamp_min(1e-8)[:, None]
        offsets = (vertices[:, self.tri] * self.bary[..., None]).sum(-2) + .015 * raw[..., :3].tanh()
        rotation = F.normalize(raw[..., 3:7] + raw.new_tensor([1., 0., 0., 0.]), dim=-1)
        rotation = torch.where(rotation[..., :1] < 0, -rotation, rotation)
        # Baseline has RGB and learned opacity. The ARG target has SH1 and fixed opacity.
        return torch.cat((offsets, rotation, raw[..., 7:]), -1)


class ARGMapDiffusion(nn.Module):
    def __init__(self, args, template, topology, mean, std):
        super().__init__()
        self.layout = ArgUVLayout(template)
        self.transformer = FlowNetwork(args, self.layout, channels=self.layout.width, output_channels=259)
        self.decoder = MHRDecoder(self.layout, topology)
        self.register_buffer("packed_index", self.layout.indices, persistent=False)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.steps = args.inference_steps

    def forward(self, state, condition, time):
        self.layout.indices = self.packed_index
        compact = self.transformer(self.layout.pack(state), condition, time)
        pred = self.decoder(compact)
        # CNN predicts physical offset/rotation, and normalized log scale and SH1.
        return torch.cat(((pred[..., :7] - self.mean[:7]) / self.std[:7], pred[..., 7:]), -1)

    @torch.no_grad()
    def generate(self, condition, seed):
        generator = torch.Generator(device=condition.device).manual_seed(seed)
        z = torch.randn(len(condition), len(self.packed_index), CHANNELS, generator=generator, device=condition.device)
        for index in range(self.steps, 0, -1):
            t = z.new_full((len(z),), 1000 * index / self.steps)
            clean = self(z, condition, t)
            z = clean_euler(z, clean, index)
        return z * self.std + self.mean


def clean_euler(noisy, predicted_clean, remaining):
    # v = (z - x0_hat) / sigma; delta_sigma / sigma = -1 / remaining.
    if remaining < 1:
        raise ValueError("Expected a positive number of remaining updates")
    return predicted_clean if remaining == 1 else noisy + (predicted_clean - noisy) / remaining
