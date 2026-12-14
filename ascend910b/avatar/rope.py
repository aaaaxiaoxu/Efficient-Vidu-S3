# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/triton_ops/rope.py).
# Adapted for the single-NPU Avatar Mini pipeline (Ascend 910B3).
"""GPU RoPE tables and split-half rotations for video, audio and segment IDs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor

from . import npu_ops


class RotaryPhases(NamedTuple):
    cos: Tensor
    sin: Tensor
    widths: tuple[int, ...]


def video_rotary(
    grids: Sequence[tuple[int, int, int]],
    start: int,
    head_dim: int,
    device: torch.device,
    *,
    mode: str,
    pinned: bool = False,
) -> RotaryPhases:
    """Build all T/H/W tables in one launch, in frame/row/column raster order."""
    if device.type != "npu":
        raise ValueError("RoPE requires an Ascend NPU")
    if head_dim <= 0 or head_dim % 16:
        raise ValueError("Video RoPE requires a positive head dimension divisible by 16")
    grids = tuple(tuple(g) for g in grids)
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    cosine, sine = _video_rotary_torch(grids, start, widths, device, mode=mode, pinned=pinned)
    return RotaryPhases(cosine, sine, widths)


def temporal_rotary(
    start: int,
    length: int,
    dim: int,
    device: torch.device,
    *,
    mode: str,
    interpolation: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> RotaryPhases:
    """Build an audio interval or a one-row full-head segment table."""
    if device.type != "npu":
        raise ValueError("RoPE requires an Ascend NPU")
    if dim <= 0 or dim % 2:
        raise ValueError("Temporal RoPE requires a positive even width")
    position = torch.arange(start, start + length, device=device, dtype=torch.float32) / interpolation
    angle = position[:, None] * _rotary_frequency(dim, device, mode)[None, :]
    return RotaryPhases(angle.cos().to(dtype), angle.sin().to(dtype), (dim,))


def apply_rotary(
    x: Tensor,
    phases: RotaryPhases,
    *,
    fused: bool = False,
    low_precision: bool = False,
    output_dtype: torch.dtype | None = None,
) -> Tensor:
    """Rotate [T,H,D] or [B,H,T,D], retaining arbitrary input strides and tail channels."""
    if (x.device.type != "npu") or x.ndim not in (3, 4):
        raise ValueError("RoPE requires an accelerator tensor shaped [T,H,D] or [B,H,T,D]")
    tokens = x.shape[0] if x.ndim == 3 else x.shape[2]
    cosine, sine, widths = phases
    if (
        cosine.ndim != 2
        or cosine.shape != sine.shape
        or cosine.shape[0] not in (1, tokens)
        or cosine.shape[1] != sum(widths) // 2
        or sum(widths) > x.shape[-1]
    ):
        raise ValueError("RoPE table shape does not match the token and head dimensions")
    if cosine.device != x.device or sine.device != x.device:
        raise ValueError("RoPE tables and input must share a device")
    return npu_ops.apply_grouped_rotary(
        x, cosine, sine, widths, fused=fused, low_precision=low_precision, dtype=output_dtype or x.dtype
    )


def _rotary_frequency(width: int, device: torch.device, mode: str) -> Tensor:
    exponent = torch.arange(width // 2, device=device, dtype=torch.float32) * (-2.0 / width)
    if mode == "exp2":
        return torch.exp2(exponent * 8.0)
    if mode == "pow":
        return torch.pow(256.0, -exponent).reciprocal()
    if mode == "exp":
        return torch.exp(exponent * math.log(256.0))
    raise ValueError(f"Unknown rotary frequency mode: {mode}")


def _video_rotary_torch(
    grids: Sequence[tuple[int, int, int]],
    start: int,
    widths: tuple[int, ...],
    device: torch.device,
    *,
    mode: str,
    pinned: bool,
) -> tuple[Tensor, Tensor]:
    tables = []
    frequencies = [_rotary_frequency(width, device, mode) for width in widths]
    for frames, height, width in grids:
        time = torch.arange(start, start + frames, dtype=torch.float32, device=device)
        if pinned:
            time.zero_()
        y = torch.arange(height, dtype=torch.float32, device=device)
        x = torch.arange(width, dtype=torch.float32, device=device)
        time_angle = (time[:, None] * frequencies[0])[..., None, None, :]
        y_angle = (y[:, None] * frequencies[1])[None, :, None, :]
        x_angle = (x[:, None] * frequencies[2])[None, None, :, :]
        axes = (time_angle, y_angle, x_angle)
        tables.append(torch.cat([axis.expand(frames, height, width, -1) for axis in axes], dim=-1).flatten(0, 2))
        start += frames
    angle = torch.cat(tables) if tables else torch.empty((0, sum(widths) // 2), device=device)
    return angle.cos(), angle.sin()
