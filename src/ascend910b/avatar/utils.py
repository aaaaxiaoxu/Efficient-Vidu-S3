# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted for the single-NPU Avatar Mini pipeline (Ascend 910B3).
"""Vidu request types, device context and model tensor layouts."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal

import torch
import torch.distributed as dist
from torch import Tensor
from vllm_omni.platforms import current_omni_platform

_GPU_DEVICE_TYPES = frozenset({"cuda", "musa"})
_ASCEND_AVATAR_ACCELERATION = ContextVar("vidu_ascend_avatar_acceleration", default=False)


def resolve_gpu_device(
    device: str | int | torch.device | None = None,
    *,
    default: str | None = None,
) -> torch.device:
    """Resolve *device* to a ``torch.device``, honoring the active Omni platform."""
    if isinstance(device, torch.device):
        return device
    if isinstance(device, int):
        if current_omni_platform is not None:
            return current_omni_platform.get_torch_device(device)
        return torch.device("cuda", device)
    if device is None:
        if default is not None:
            return torch.device(default)
        if current_omni_platform is not None:
            return current_omni_platform.get_torch_device()
        return torch.device("cuda")
    return torch.device(device)


@contextmanager
def ascend_avatar_acceleration() -> Iterator[None]:
    """Select the accelerated Ascend kernels for the current Avatar request."""
    token = _ASCEND_AVATAR_ACCELERATION.set(True)
    try:
        yield
    finally:
        _ASCEND_AVATAR_ACCELERATION.reset(token)


def ascend_fast_mode(device: torch.device) -> bool:
    return device.type == "npu" and _ASCEND_AVATAR_ACCELERATION.get()


def is_gpu_device(device: torch.device) -> bool:
    """Return True for supported Triton GPU accelerator devices (CUDA/ROCm and MUSA)."""
    return device.type in _GPU_DEVICE_TYPES


def is_gpu_collective_backend(backend: str) -> bool:
    """Return True for supported GPU distributed collective backends (NCCL/RCCL and MCCL)."""
    allowed = {str(dist.Backend.NCCL)}
    mccl = getattr(dist.Backend, "MCCL", None)
    if mccl is not None:
        allowed.add(str(mccl))
    else:
        allowed.add("mccl")
    return str(backend).lower() in {b.lower() for b in allowed}


# ===========================================================================
# Collectives
# ===========================================================================


def sequence_counts(total: int, group: dist.ProcessGroup | None) -> tuple[int, ...]:
    """Per-rank token counts, distributing the remainder to the leading ranks."""
    size = dist.get_world_size(group) if group is not None else 1
    return tuple((total + size - 1 - rank) // size for rank in range(size))


def split_sequence(value: Tensor, group: dist.ProcessGroup | None) -> Tensor:
    if group is None:
        return value
    counts = sequence_counts(value.shape[0], group)
    rank = dist.get_rank(group)
    return value.narrow(0, sum(counts[:rank]), counts[rank]).contiguous()


def gather_sequence(value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None) -> Tensor:
    if group is None or sum(counts) == 0:
        return value
    width = max(counts)
    if min(counts) == width:
        gathered = value.new_empty((len(counts) * width, *value.shape[1:]))
        dist.all_gather_into_tensor(gathered, value.contiguous(), group=group)
        return gathered
    padded = value.new_zeros((width, *value.shape[1:]))
    padded[: value.shape[0]] = value
    gathered = value.new_empty((len(counts) * width, *value.shape[1:]))
    dist.all_gather_into_tensor(gathered, padded, group=group)
    return torch.cat([gathered[rank * width : rank * width + count] for rank, count in enumerate(counts)])


def sequence_to_heads(value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None) -> Tensor:
    """[local tokens, all heads, ...] -> [all tokens, local heads, ...]."""
    if group is None:
        return value
    size = len(counts)
    local = counts[dist.get_rank(group)]
    heads = value.shape[1] // size
    tail = value.shape[2:]
    if sum(counts) == 0:
        return value.new_empty((0, heads, *tail))
    send = value.reshape(local, size, heads, *tail).movedim(1, 0).contiguous()
    send = send.reshape(size * local, heads, *tail)
    output = value.new_empty((sum(counts), heads, *tail))
    dist.all_to_all_single(
        output,
        send,
        output_split_sizes=list(counts),
        input_split_sizes=[local] * size,
        group=group,
    )
    return output


def heads_to_sequence(value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None) -> Tensor:
    """[all tokens, local heads, ...] -> [local tokens, all heads, ...]."""
    if group is None:
        return value
    size = len(counts)
    if sum(counts) == 0:
        return value.new_empty((0, size * value.shape[1], *value.shape[2:]))
    local = counts[dist.get_rank(group)]
    output = value.new_empty((size * local, *value.shape[1:]))
    dist.all_to_all_single(
        output,
        value.contiguous(),
        output_split_sizes=[local] * size,
        input_split_sizes=list(counts),
        group=group,
    )
    output = output.reshape(size, local, *value.shape[1:]).movedim(0, 1)
    return output.flatten(1, 2).contiguous()


Mode = Literal["prefill", "decode"]


@dataclass
class ViduS3AvatarBackboneRequest:
    prompt: Tensor | None = None
    prompt_mask: Tensor | None = None
    audio_ref: Tensor | None = None
    speech_cond: Tensor | None = None
    resolution: tuple[int, int] = (720, 1280)
    duration: float = 0.0
    seed: int = 0
    cond_video_latent: Tensor | None = None
    references: tuple[Tensor, ...] = ()
    mode: Mode = "decode"
    cache_references: bool = False


@dataclass
class ViduS3AvatarRefinerRequest:
    video_latent: Tensor
    audio_ref: Tensor | None = None
    reference_latent: Tensor | None = None
    latent_start: int = 0
    seed: int = 0


@dataclass
class ViduS3EditingRefinerRequest:
    video_latent: Tensor
    reference_latent: Tensor | None = None
    latent_start: int = 0
    seed: int = 0
