"""Lossless patch correspondence and attributes for ARG-Avatar's canonical MHR atlas."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


CHANNELS = 22


def gaussian_flow_skip(state, sigma):
    """Linear velocity of standardized independent Gaussian data and noise."""
    return state * ((2 * sigma - 1) / (sigma.square() + (1 - sigma).square()))


def pack_attributes(gaussians):
    offset = gaussians["offset_xyz"][0, 0].float()
    quat = gaussians["rotation"][0, 0].float()
    # q and -q render identically. Use a common sign for regression.
    quat = torch.where(quat[:, :1] < 0, -quat, quat)
    scale = gaussians["scale"][0, 0].float()
    sh = gaussians["sh"][0, 0].float().flatten(-2)
    dense = torch.cat((offset, quat, scale.log(), sh), dim=-1)
    if dense.shape[-1] != CHANNELS or not torch.isfinite(dense).all():
        raise ValueError("Expected finite ARG canonical offset, quaternion, log-scale and SH1")
    return dense


def unpack_attributes(dense, template):
    """Recover the canonical renderer dictionary in the original Gaussian ordering."""
    offset, rotation, log_scale, sh = dense.float().split((3, 4, 3, 12), dim=-1)
    magnitude = rotation.norm(dim=-1, keepdim=True)
    identity = torch.zeros_like(rotation)
    identity[..., 0] = 1
    rotation = torch.where(magnitude > 1e-8, F.normalize(rotation, dim=-1), identity)
    return {
        "xyz": template["anchors"].to(offset)[None, None],
        "offset_xyz": offset[None, None],
        "rotation": rotation[None, None],
        "scale": log_scale.exp()[None, None],
        "opacity": template["opacity"].to(offset).expand(len(dense), 1)[None, None],
        "sh": sh.unflatten(-1, (4, 3))[None, None],
    }


def build_layout(encoding, gaussians, patch_size):
    """Patchify the native dense masks without resampling or changing Gaussian ordering."""
    indices, global_uv, local_uv, island_ids, charts = [], [], [], [], []
    offset = 0
    area = patch_size ** 2
    for component in encoding.components:
        mask = component.pixel_mask
        height, width = mask.shape
        n_columns = (width + patch_size - 1) // patch_size
        y, x = mask.nonzero(as_tuple=True)
        cells = (y // patch_size) * n_columns + x // patch_size
        distinct, inverse, count = torch.unique(cells, sorted=True, return_inverse=True, return_counts=True)
        positions = torch.stack((x, y), dim=-1).float() + .5
        centers = positions.new_zeros(len(distinct), 2).index_add_(0, inverse, positions) / count[:, None]
        atlas_size = encoding.uv_size * component.scale_factor
        origin_y, origin_x = component.anchor_uv
        uv = (centers + centers.new_tensor((origin_x, origin_y))) / atlas_size
        local = centers / centers.new_tensor((width, height))
        global_uv.append(torch.stack((uv[:, 0], 1 - uv[:, 1]), dim=-1))
        local_uv.append(torch.stack((local[:, 0], 1 - local[:, 1]), dim=-1))
        island_ids.append(torch.full_like(distinct, len(charts)))
        indices.append((inverse + offset) * area + (y % patch_size) * patch_size + x % patch_size)
        charts.append({"size": [height, width], "mask": mask.cpu(), "tokens": len(distinct), "samples": len(y)})
        offset += len(distinct)
    packed = torch.cat(indices)
    anchors = gaussians["xyz"].reshape(-1, 3).float()
    opacity = gaussians["opacity"].reshape(-1).float()
    if not len(anchors) == len(opacity) == len(packed) == packed.unique().numel():
        raise ValueError("UV patch indices must cover each canonical Gaussian exactly once")
    if not torch.equal(opacity, opacity[0].expand_as(opacity)):
        raise ValueError("The selected ARG checkpoint varies Gaussian opacity")
    return {
        "patch_size": patch_size, "patch_count": offset, "gaussian_count": len(packed),
        "indices": packed.cpu(), "global_uv": torch.cat(global_uv).cpu(),
        "local_uv": torch.cat(local_uv).cpu(), "island_ids": torch.cat(island_ids).cpu(),
        "charts": charts, "anchors": anchors.cpu(), "opacity": opacity[:1].cpu(),
    }


@dataclass
class ArgUVLayout:
    """The small shared positional fields expected by the Wan flow network."""

    template: dict

    def __post_init__(self):
        self.islands = self.template["charts"]
        self.global_uv = self.template["global_uv"]
        self.local_uv = self.template["local_uv"]
        self.island_ids = self.template["island_ids"]
        self.indices = self.template["indices"]
        self.num_tokens = self.template["patch_count"]
        self.area = self.template["patch_size"] ** 2
        self.width = self.area * CHANNELS

    def pack(self, dense):
        result = dense.new_zeros((*dense.shape[:-2], self.num_tokens * self.area, CHANNELS))
        result.index_copy_(-2, self.indices.to(dense.device), dense)
        return result.unflatten(-2, (self.num_tokens, self.area)).flatten(-2)

    def unpack(self, tokens):
        pixels = tokens.unflatten(-1, (self.area, CHANNELS)).flatten(-3, -2)
        return pixels.index_select(-2, self.indices.to(tokens.device))

    def validity(self, device):
        mask = torch.zeros(self.num_tokens * self.area, dtype=torch.bool, device=device)
        mask[self.indices.to(device)] = True
        return mask.view(self.num_tokens, self.area, 1).expand(-1, -1, CHANNELS).flatten(-2)
