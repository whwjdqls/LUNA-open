"""Preserve the pinned dense LHM++ transformer's private token-graph RNG.

Its random_generator is a Python attribute, outside Torch's default RNG and
state_dict. Upstream source remains unmodified. Evaluation temporarily clears
the attribute: upstream then forks the fixed observation RNG on the token device.
The original training generator is restored even after an interrupted render.
"""

from contextlib import contextmanager

import torch


def generator_modules(model):
    result = {}
    for name, module in model.named_modules():
        if hasattr(module, "random_generator"):
            value = module.random_generator
            if value is not None and not isinstance(value, torch.Generator):
                raise ValueError("Unexpected native random_generator type")
            result[name] = module
    return result


def generator_state(model):
    return {
        name: None
        if module.random_generator is None
        else dict(
            device=str(module.random_generator.device),
            state=module.random_generator.get_state().cpu().clone(),
        )
        for name, module in generator_modules(model).items()
    }


def restore_generator_state(model, saved):
    modules = generator_modules(model)
    if not isinstance(saved, dict) or set(saved) != set(modules):
        raise ValueError("Checkpoint native generator membership differs")
    restored = {}
    for name, module in modules.items():
        value = saved[name]
        if value is None:
            restored[name] = None
            continue
        device = torch.device(value["device"])
        tensor = next(module.parameters(), None)
        if tensor is not None:
            if device.type != tensor.device.type:
                raise ValueError("Native generator checkpoint requires the same device type")
            device = tensor.device  # Current allocation's logical CUDA index.
        restored[name] = torch.Generator(device=device).set_state(value["state"].cpu())
    # Validate every entry before replacing any live generator.
    for name, value in restored.items():
        modules[name].random_generator = value


@contextmanager
def isolated_generators(model):
    originals = [(module, module.random_generator) for module in generator_modules(model).values()]
    try:
        for module, _ in originals:
            module.random_generator = None
        yield
    finally:
        for module, original in originals:
            module.random_generator = original
