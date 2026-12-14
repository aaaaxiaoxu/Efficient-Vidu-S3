# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/modules/layers.py).
# Adapted for the single-NPU Avatar Mini pipeline (Ascend 910B3).
"""PyTorch layers and tensor operations shared by the transformer models."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import npu_ops
from .utils import ascend_fast_mode


def move_adaln_to_device(device: torch.device, timestep_embed: nn.Module, blocks: Iterable[nn.Module]) -> None:
    """Stage the modulation weights before computing their short timestep tables."""
    timestep_embed.to(device, non_blocking=True)
    for block in blocks:
        for name in ("x_adamod", "a_adamod", "c_adamod", "adaln_modulation"):
            modulation = getattr(block, name, None)
            if modulation is not None:
                modulation.to(device, non_blocking=True)


def vidu_attention(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
    """Unmasked, noncausal attention on [batch, head, token, channel] tensors."""
    if query.device.type == "npu":
        return npu_ops.fused_attention_bnsd(query, key, value, fast=ascend_fast_mode(query.device))
    return F.scaled_dot_product_attention(query, key, value)


class ViduS3BackboneBlock(nn.Module):
    def forward(self, operation, *args, **kwargs):
        return operation(*args, **kwargs)


class TimestepEmbedding(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        *,
        dtype: torch.dtype | None = None,
        fp32_silu: bool = False,
    ):
        super().__init__()
        self.linear1 = nn.Linear(256, hidden_size, dtype=dtype)
        self.linear2 = nn.Linear(hidden_size, hidden_size, dtype=dtype)
        self.fp32_silu = fp32_silu

    def forward(self, time: Tensor) -> Tensor:
        index = torch.arange(128, device=time.device, dtype=torch.float32)
        frequency = torch.exp(-math.log(10000) * index / 128)
        phase = (time * 1000).float()[:, None] * frequency
        features = torch.cat((phase.cos(), phase.sin()), dim=-1).to(self.linear1.weight)
        hidden = self.linear1(features)
        hidden = F.silu(hidden.float()).to(hidden.dtype) if self.fp32_silu else F.silu(hidden)
        return self.linear2(hidden)


class AdaLN(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        *,
        dtype: torch.dtype | None = None,
        fp32_silu: bool = False,
    ):
        super().__init__()
        self.modulate_proj = nn.Linear(hidden_size, 4 * hidden_size, dtype=dtype)
        self.fp32_silu = fp32_silu

    def forward(self, time: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        time = F.silu(time.float()).to(time.dtype) if self.fp32_silu else F.silu(time)
        attn_scale, attn_gate, mlp_scale, mlp_gate = self.modulate_proj(time).chunk(4, dim=-1)
        return 1 + attn_scale, attn_gate.tanh(), 1 + mlp_scale, mlp_gate.tanh()


class GatedMLP(nn.Module):
    """Two-layer MLP with a SwiGLU gate."""

    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        *,
        quantized: bool = False,
        tp_group=None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.tp_group = tp_group
        if tp_group is not None:
            import torch.distributed as dist

            full_width = ffn_hidden_size
            alignment = 64 if quantized else 1
            groups, tail = divmod(full_width, alignment)
            tp_world = dist.get_world_size(tp_group)
            if tail or groups < tp_world:
                raise ValueError("Cannot split the Vidu FFN into whole quantization groups")
            rank = dist.get_rank(tp_group)
            base, extra = divmod(groups, tp_world)
            start = (base * rank + min(rank, extra)) * alignment
            ffn_hidden_size = (base + int(rank < extra)) * alignment
        if quantized:
            self.linear_fc1 = Int8Linear(hidden_size, 2 * ffn_hidden_size, group_size=128)
            self.linear_fc2 = Int8Linear(ffn_hidden_size, hidden_size, group_size=64)
        else:
            self.linear_fc1 = nn.Linear(hidden_size, 2 * ffn_hidden_size, bias=False, dtype=dtype)
            self.linear_fc2 = nn.Linear(ffn_hidden_size, hidden_size, bias=False, dtype=dtype)
        if tp_group is not None:
            self.linear_fc1.checkpoint_slices = {"weight": (0, 2, full_width, start)}
            self.linear_fc2.checkpoint_slices = {"weight": (1, 1, full_width, start)}
            if quantized:
                self.linear_fc1.checkpoint_slices["weight_scale"] = (
                    0,
                    2,
                    full_width,
                    start,
                )
                self.linear_fc2.checkpoint_slices["weight_scale"] = (
                    1,
                    1,
                    full_width // alignment,
                    start // alignment,
                )

    def forward(self, x: Tensor) -> Tensor:
        projected = self.linear_fc1(x)
        if ascend_fast_mode(projected.device):
            hidden = npu_ops.fused_swiglu(projected).to(x.dtype)
        else:
            gate, up = projected.chunk(2, dim=-1)
            hidden = (F.silu(gate.float()) * up.float()).to(x.dtype)
        if self.tp_group is None:
            return self.linear_fc2(hidden)
        if isinstance(self.linear_fc2, Int8Linear):
            hidden = hidden.float()
        import torch.distributed as dist

        result = self.linear_fc2(hidden).to(x.dtype)
        dist.all_reduce(result, group=self.tp_group)
        return result


class CaptionEmbedding(nn.Module):
    def __init__(
        self,
        text_dim: int,
        hidden_size: int,
        caption_length: int,
        *,
        dtype: torch.dtype | None = None,
        buffer_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.register_buffer("y_embedding", torch.empty(caption_length, text_dim, dtype=buffer_dtype))
        self.y_proj = nn.Linear(text_dim, hidden_size, dtype=dtype)

    def forward(self, prompt: Tensor) -> Tensor:
        return self.y_proj(prompt)


class RMSNorm(nn.Module):
    def __init__(self, width: int, *, affine: bool = True, dtype: torch.dtype | None = None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=dtype)) if affine else None
        self.register_buffer("unit", None, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        if x.device.type == "npu" and x.dtype in (torch.bfloat16, torch.float32):
            import torch_npu

            gamma = self.weight
            if gamma is None:
                if self.unit is None or self.unit.dtype != x.dtype or self.unit.device != x.device:
                    self.unit = x.new_ones(x.shape[-1])
                gamma = self.unit
            return torch_npu.npu_rms_norm(x.contiguous(), gamma.to(x.dtype), epsilon=1e-6)[0]
        weight = self.weight.float() if self.weight is not None else None
        return F.rms_norm(x.float(), (x.shape[-1],), weight, eps=1e-6).to(x.dtype)


class Int8Linear(nn.Module):
    """Groupwise checkpoint with per-channel W8A8 inference on Ascend."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: int = 64,
        bias: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0 or group_size <= 0 or in_features % group_size:
            raise ValueError("INT8 dimensions must be positive and in_features divisible by group_size")
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer(
            "weight_scale",
            torch.empty(out_features, in_features // group_size, dtype=torch.float32),
        )
        self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype)) if bias else None
        self.group_size = group_size
        self.packed = False
        self.grouped = False

    @torch.no_grad()
    def prepare_w8a8(self):
        # Discard the grouped copy once converted: keeping both costs ~14 GiB.
        if self.packed:
            return
        n, k = self.weight.shape
        grouped = self.weight.float().view(n, -1, self.group_size)
        values = (grouped * self.weight_scale[..., None]).reshape(n, k)
        scale = values.abs().amax(dim=1).clamp_min(1e-8) / 127.0
        self.weight = (values / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        self.weight_scale = scale
        self.packed = True

    def forward(self, x: Tensor) -> Tensor:
        if self.packed:
            out = npu_ops.native_w8a8_linear(x, self.weight, self.weight_scale)
        else:
            # The Refiner uses the checkpoint's G64/G128 scales with BF16 inputs.
            if not self.grouped:
                self.weight = self.weight.T.contiguous()
                self.weight_scale = self.weight_scale.T.contiguous().bfloat16()
                self.grouped = True
            out = npu_ops.native_int8_linear(x, self.weight, self.weight_scale, self.group_size)
        return out if self.bias is None else out + self.bias
