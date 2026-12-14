# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted for the single-NPU Avatar Mini pipeline (Ascend 910B3).
"""Ascend kernel and layout adapters for Vidu S3."""

from __future__ import annotations

import torch
from torch import Tensor


def fused_swiglu(projected: Tensor) -> Tensor:
    import torch_npu

    return torch_npu.npu_swiglu(projected, dim=-1)


def refiner_rms_norm(values: Tensor) -> Tensor:
    import torch_npu

    return torch_npu.npu_rms_norm(values.contiguous(), values.new_ones(values.shape[-1]), epsilon=1e-6)[0]


def fused_attention_bnsd(query: Tensor, key: Tensor, value: Tensor, *, fast: bool = False) -> Tensor:
    """Run unmasked BNSD attention with the Ascend fused operator."""
    import torch_npu

    if fast and query.dtype == torch.bfloat16 and max(query.shape[-2], key.shape[-2]) <= 65535:
        return torch_npu.npu_fused_infer_attention_score(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            num_heads=query.shape[1],
            num_key_value_heads=key.shape[1],
            input_layout="BNSD",
            scale=query.shape[-1] ** -0.5,
            pre_tokens=65535,
            next_tokens=65535,
        )[0]

    return torch_npu.npu_fusion_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        query.shape[1],
        "BNSD",
        scale=query.shape[-1] ** -0.5,
        pre_tockens=2147483647,
        next_tockens=2147483647,
        sparse_mode=0,
        atten_mask=None,
    )[0]


def _fused_multiply_add(left: Tensor, right: Tensor, addend: Tensor) -> Tensor:
    """Recover FP32 product and sum rounding errors before rounding the result.

    The Ascend addcmul path rounds the product before adding. Splitting each
    input into high and low significand parts preserves the missing residual.
    """
    left_high = left.view(torch.int32).bitwise_and(~0xFFF).view(torch.float32)
    right_high = right.view(torch.int32).bitwise_and(~0xFFF).view(torch.float32)
    left_low, right_low = left - left_high, right - right_high
    product = left * right
    product_error = (((left_high * right_high - product) + left_high * right_low) + left_low * right_high) + (
        left_low * right_low
    )
    total = product + addend
    recovered_addend = total - product
    sum_error = (product - (total - recovered_addend)) + (addend - recovered_addend)
    return total + (product_error + sum_error)


def apply_grouped_rotary(
    x: Tensor,
    cosine: Tensor,
    sine: Tensor,
    widths: tuple[int, ...],
    *,
    fused: bool,
    low_precision: bool,
    dtype: torch.dtype,
) -> Tensor:
    """Apply split-half rotations with a separate phase table for each channel group."""
    if x.ndim == 3:
        cosine, sine = cosine[:, None, :], sine[:, None, :]
    rotated: list[Tensor] = []
    channel = 0
    for width in widths:
        half = width // 2
        left, right = x[..., channel : channel + width].float().split(half, dim=-1)
        cos = cosine[..., channel // 2 : channel // 2 + half].float()
        sin = sine[..., channel // 2 : channel // 2 + half].float()
        if low_precision:
            rotated.extend(
                (
                    (left * cos).to(x.dtype) - (right * sin).to(x.dtype),
                    (right * cos).to(x.dtype) + (left * sin).to(x.dtype),
                )
            )
        elif fused:
            rotated.extend(
                (_fused_multiply_add(left, cos, -right * sin), _fused_multiply_add(right, cos, left * sin))
            )
        else:
            rotated.extend((left * cos - right * sin, right * cos + left * sin))
        channel += width
    rotated.append(x[..., channel:])
    return torch.cat([part.to(dtype) for part in rotated], dim=-1)


def native_w8a8_linear(x: Tensor, weight: Tensor, scale: Tensor, smooth: Tensor | None = None) -> Tensor:
    """Quantize each token and apply the per-output-channel INT8 matrix."""
    import torch_npu

    flat = x.reshape(-1, x.shape[-1]).bfloat16().contiguous()
    qx, token_scale = torch_npu.npu_dynamic_quant(flat, smooth_scales=smooth)
    output = torch_npu.npu_quant_matmul(
        qx, weight.T, scale, pertoken_scale=token_scale, output_dtype=torch.bfloat16
    )
    return output.reshape(*x.shape[:-1], weight.shape[0]).to(x.dtype)


def native_int8_linear(x: Tensor, weight: Tensor, scale: Tensor, group_size: int) -> Tensor:
    """Use BF16 activations with pretransposed groupwise INT8 weights."""
    import torch_npu

    flat = x.reshape(-1, x.shape[-1]).bfloat16().contiguous()
    output = torch_npu.npu_weight_quant_batchmatmul(flat, weight, scale, antiquant_group_size=group_size)
    return output.reshape(*x.shape[:-1], weight.shape[-1]).to(x.dtype)
