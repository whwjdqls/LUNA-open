from types import SimpleNamespace

import torch

from uv_gaussian_avatar.arg_uv import ArgUVLayout, build_layout, gaussian_flow_skip, pack_attributes, unpack_attributes


def test_arg_uv_patches_preserve_order_and_mask_padding():
    masks = [
        torch.tensor([[1, 0, 1], [0, 0, 1]], dtype=torch.bool),
        torch.tensor([[1, 0], [0, 1], [1, 1]], dtype=torch.bool),
    ]
    encoding = SimpleNamespace(
        uv_size=16,
        components=[
            SimpleNamespace(pixel_mask=mask, scale_factor=1.0, anchor_uv=(i, i))
            for i, mask in enumerate(masks)
        ],
    )
    count = sum(int(mask.sum()) for mask in masks)
    teacher = {
        "xyz": torch.randn(1, 1, count, 3),
        "offset_xyz": torch.randn(1, 1, count, 3),
        "rotation": torch.nn.functional.normalize(torch.randn(1, 1, count, 4), dim=-1),
        "scale": torch.rand(1, 1, count, 3) + .001,
        "opacity": torch.ones(1, 1, count, 1),
        "sh": torch.randn(1, 1, count, 4, 3),
    }
    template = build_layout(encoding, teacher, 2)
    layout = ArgUVLayout(template)
    dense = pack_attributes(teacher)
    packed = layout.pack(dense)
    assert (layout.num_tokens, layout.width) == packed.shape == (4, 88)
    assert torch.equal(layout.unpack(packed), dense)
    assert not packed[~layout.validity("cpu")].any()
    assert int(layout.validity("cpu").sum()) == count * 22
    batch = torch.stack((dense, dense + 1))
    assert torch.equal(layout.unpack(layout.pack(batch)), batch)
    restored = unpack_attributes(layout.unpack(packed), template)
    for name in ("xyz", "offset_xyz", "scale", "opacity", "sh"):
        torch.testing.assert_close(restored[name], teacher[name])
    torch.testing.assert_close(restored["rotation"].abs(), teacher["rotation"].abs())


def test_gaussian_flow_skip_has_expected_boundary_and_midpoint_velocity():
    state = torch.randn(3, 2, 4)
    sigma = torch.tensor([0., .5, 1.])[:, None, None]
    torch.testing.assert_close(gaussian_flow_skip(state, sigma),
                               torch.stack((-state[0], torch.zeros_like(state[1]), state[2])))
