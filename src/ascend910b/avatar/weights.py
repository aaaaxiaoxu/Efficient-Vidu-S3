# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/models/weights.py).
# Adapted for the single-NPU Avatar Mini pipeline (Ascend 910B3).
"""Load Vidu S3 transformer and video VAE checkpoints from a local snapshot."""

from __future__ import annotations

import json
from collections.abc import Collection
from pathlib import Path

import regex as re
import torch
from safetensors import safe_open
from torch import nn


def compile_parameter_name_mapping(rules: dict[str, str]):
    """Compile regex rename rules into a single ``re.sub`` chain."""

    compiled = [(re.compile(pattern), replacement) for pattern, replacement in rules.items()]

    def map_key(key: str) -> str:
        for pattern, replacement in compiled:
            if pattern.search(key):
                key = pattern.sub(replacement, key, count=1)
        return key

    return map_key


def load_vidu_s3_vae_weights(teacher: Path, student: Path) -> dict[str, torch.Tensor]:
    """Map the released Wan2.2 encoder and LightVAE EMA decoder onto AutoencoderKLWan."""
    map_key = compile_parameter_name_mapping(
        {
            r"^conv1\.": "quant_conv.",
            r"^conv2\.": "post_quant_conv.",
            r"^(encoder|decoder)\.conv1\.": r"\1.conv_in.",
            r"^(encoder|decoder)\.head\.0\.": r"\1.norm_out.",
            r"^(encoder|decoder)\.head\.2\.": r"\1.conv_out.",
            r"^(encoder|decoder)\.middle\.0\.": r"\1.mid_block.resnets.0.",
            r"^(encoder|decoder)\.middle\.1\.": r"\1.mid_block.attentions.0.",
            r"^(encoder|decoder)\.middle\.2\.": r"\1.mid_block.resnets.1.",
            r"^encoder\.downsamples\.(\d+)\.downsamples\.\d+\.(resample|time_conv)\.": r"encoder.down_blocks.\1.downsampler.\2.",  # noqa: E501
            r"^decoder\.upsamples\.(\d+)\.upsamples\.\d+\.(resample|time_conv)\.": r"decoder.up_blocks.\1.upsampler.\2.",  # noqa: E501
            r"^encoder\.downsamples\.(\d+)\.downsamples\.(\d+)\.": r"encoder.down_blocks.\1.resnets.\2.",
            r"^decoder\.upsamples\.(\d+)\.upsamples\.(\d+)\.": r"decoder.up_blocks.\1.resnets.\2.",
            r"^(.*\.resnets\.\d+)\.shortcut\.": r"\1.conv_shortcut.",
            r"^(.*\.resnets\.\d+)\.residual\.0\.": r"\1.norm1.",
            r"^(.*\.resnets\.\d+)\.residual\.2\.": r"\1.conv1.",
            r"^(.*\.resnets\.\d+)\.residual\.3\.": r"\1.norm2.",
            r"^(.*\.resnets\.\d+)\.residual\.6\.": r"\1.conv2.",
        }
    )
    state = torch.load(teacher, weights_only=True, map_location="cpu", mmap=True)
    weights = {}
    with safe_open(student, framework="pt") as checkpoint:
        for key, tensor in state.items():
            name = map_key(key)
            if name == key or name in weights:
                raise ValueError(f"Unexpected or duplicate Vidu S3 VAE key: {key}")
            if key.startswith(("decoder.", "conv2.")):
                tensor = checkpoint.get_tensor("model_ema." + ("ae.student." + key).replace(".", ""))
            weights[name] = tensor
    return weights


def resolve_checkpoint(path, subfolder=None):
    root = Path(path) / (subfolder or "")
    index = root / "model.safetensors.index.json"
    return (
        json.loads((root / "config.json").read_text()),
        index if index.is_file() else root / "model.safetensors",
    )


def load_weights(
    model: nn.Module,
    path: Path,
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    unused_checkpoint_keys: Collection[str] = (),
) -> None:
    """Read shared tensors or this rank's leading-axis slice; never quantize or repack."""
    expected = model.state_dict()
    rank_keys = set()
    dense_slices = {}
    for prefix, module in model.named_modules():
        for key, layout in getattr(module, "checkpoint_slices", {}).items():
            dense_slices[f"{prefix}.{key}"] = layout
        partition = getattr(module, "tp_partition", None)
        if partition is not None:
            rank_keys.update(
                f"{prefix}.{name}"
                for name in module.state_dict()
                if not (partition == "column" and name == "inv_smooth")
            )
    if path.name.endswith(".safetensors.index.json"):
        weight_map = json.loads(path.read_text(encoding="utf-8"))["weight_map"]
        shards = {}
        for name, filename in weight_map.items():
            if Path(filename).name != filename:
                raise ValueError(f"Invalid shard filename: {filename!r}")
            shards.setdefault(path.parent / filename, []).append(name)
    else:
        shards = {path: None}
    state = {}
    for filename, names in shards.items():
        with safe_open(str(filename), framework="pt", device="cpu") as source:
            if names is not None and set(source.keys()) != set(names):
                raise ValueError(f"{filename}: shard keys do not match the HF index")
            for name in source.keys() if names is None else names:
                if name not in expected:
                    if name in unused_checkpoint_keys:
                        continue
                    raise ValueError(f"Unexpected weight: {name}")
                target = expected[name]
                view = source.get_slice(name)
                shape = tuple(view.get_shape())
                stored_shape = (tp_size, *target.shape) if name in rank_keys else tuple(target.shape)
                if name in dense_slices:
                    axis, segments, full_width, start = dense_slices[name]
                    stored_shape = list(target.shape)
                    stored_shape[axis] = full_width * segments
                    stored_shape = tuple(stored_shape)
                if shape != stored_shape:
                    raise ValueError(f"{name}: expected stored shape {stored_shape}, got {shape}")
                if name in rank_keys:
                    value = view[tp_rank]
                elif name in dense_slices:
                    axis, segments, full_width, start = dense_slices[name]
                    local = target.shape[axis] // segments
                    pieces = []
                    for segment in range(segments):
                        offset = segment * full_width + start
                        selection = [slice(None)] * len(shape)
                        selection[axis] = slice(offset, offset + local)
                        pieces.append(view[tuple(selection)])
                    value = torch.cat(pieces, dim=axis) if segments > 1 else pieces[0].contiguous()
                else:
                    value = source.get_tensor(name)
                if value.dtype != target.dtype:
                    raise ValueError(f"{name}: expected {target.dtype}, got {value.dtype}")
                state[name] = value
    model.load_state_dict(state, strict=True, assign=True)
