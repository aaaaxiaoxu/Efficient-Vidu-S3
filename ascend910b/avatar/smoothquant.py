"""Optional conversion from the BF16 export using externally supplied calibration."""

import torch
from safetensors.torch import load_file
from torch import nn

from .npu_ops import native_w8a8_linear

# Match exactly the dense projections quantized in the published INT8 model.
PROJECTIONS = (
    "self_attention.x_qkv",
    "self_attention.x_proj",
    "self_attention.a_qkv",
    "self_attention.a_proj",
    "x_mlp.linear_fc1",
    "x_mlp.linear_fc2",
    "a_mlp.linear_fc1",
    "a_mlp.linear_fc2",
    "c_mlp.linear_fc1",
    "c_mlp.linear_fc2",
)


class DynamicLinear(nn.Module):
    def __init__(self, weight, smooth):
        super().__init__()
        values = weight.float()
        if smooth is not None:
            # Use the same rounded multiplier the NPU applies to activations.
            values = values / smooth.float()[None, :]
        scale = values.abs().amax(dim=1).clamp_min(1e-8) / 127.0
        quantized = (values / scale[:, None]).round().clamp_(-127, 127).to(torch.int8)
        self.register_buffer("weight", quantized)
        self.register_buffer("scale", scale)
        self.register_buffer("smooth", smooth)

    def forward(self, x):
        return native_w8a8_linear(x, self.weight, self.scale, self.smooth)


def collect_projections(model):
    targets = {}
    for name, layer in model.named_modules():
        if name.startswith("vidu_blocks.") and name.endswith(PROJECTIONS):
            assert isinstance(layer, nn.Linear) and layer.weight.dtype == torch.bfloat16
            assert layer.bias is None
            targets[name] = layer
    if len(targets) != 238:
        raise RuntimeError(f"Expected 238 Mini projections, found {len(targets)}")
    return targets


def convert(model, path):
    scales = load_file(str(path))
    targets = collect_projections(model)
    if len(scales) != 220 or not set(scales) <= set(targets):
        raise ValueError("Expected 220 calibrated Mini projection scales")
    for name in tuple(targets):
        layer = targets.pop(name)
        parent, attr = name.rsplit(".", 1)
        scale = scales.get(name)
        if scale is not None:
            if scale.shape != (layer.in_features,) or not torch.isfinite(scale).all() or (scale <= 0).any():
                raise ValueError(f"Invalid smoothing scale: {name}")
            scale = scale.to(layer.weight.device)
        setattr(model.get_submodule(parent), attr, DynamicLinear(layer.weight, scale))
