# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from SGLang's runtime/models/vaes/vidu_s3.py.
# Adapted for the single-NPU Avatar Mini pipeline (Ascend 910B3).
"""Wan2.2 encoding for the fixed low and high resolution portrait references."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
    OmniAutoencoderKLWan,
)

from .utils import resolve_gpu_device

# ---------------------------------------------------------------------------
# Architecture constants
# ---------------------------------------------------------------------------

# Latent-space statistics from Wan2.2 (used to normalise/denormalise latents).
LATENTS_MEAN: tuple[float, ...] = (
    -0.2289,
    -0.0052,
    -0.1323,
    -0.2339,
    -0.2799,
    0.0174,
    0.1838,
    0.1557,
    -0.1382,
    0.0542,
    0.2813,
    0.0891,
    0.157,
    -0.0098,
    0.0375,
    -0.1825,
    -0.2246,
    -0.1207,
    -0.0698,
    0.5109,
    0.2665,
    -0.2108,
    -0.2158,
    0.2502,
    -0.2055,
    -0.0322,
    0.1109,
    0.1567,
    -0.0729,
    0.0899,
    -0.2799,
    -0.123,
    -0.0313,
    -0.1649,
    0.0117,
    0.0723,
    -0.2839,
    -0.2083,
    -0.052,
    0.3748,
    0.0152,
    0.1957,
    0.1433,
    -0.2944,
    0.3573,
    -0.0548,
    -0.1681,
    -0.0667,
)
LATENTS_STD: tuple[float, ...] = (
    0.4765,
    1.0364,
    0.4514,
    1.1677,
    0.5313,
    0.499,
    0.4818,
    0.5013,
    0.8158,
    1.0344,
    0.5894,
    1.0901,
    0.6885,
    0.6165,
    0.8454,
    0.4978,
    0.5759,
    0.3523,
    0.7135,
    0.6804,
    0.5833,
    1.4146,
    0.8986,
    0.5659,
    0.7069,
    0.5338,
    0.4889,
    0.4917,
    0.4069,
    0.4999,
    0.6866,
    0.4093,
    0.5709,
    0.6065,
    0.6415,
    0.4944,
    0.5726,
    1.2042,
    0.5458,
    1.6887,
    0.3971,
    1.06,
    0.3943,
    0.5537,
    0.5444,
    0.4089,
    0.7468,
    0.7744,
)

# Shared autoencoder structure (Wan2.2 / Vidu S3 compatible).
VAE_BASE_CONFIG: dict = {
    "_class_name": "AutoencoderKLWan",
    "base_dim": 160,
    "z_dim": 48,
    "dim_mult": [1, 2, 4, 4],
    "num_res_blocks": 2,
    "attn_scales": [],
    "temperal_downsample": [False, True, True],
    "dropout": 0.0,
    "in_channels": 12,
    "out_channels": 12,
    "patch_size": 2,
    "scale_factor_temporal": 4,
    "scale_factor_spatial": 16,
    "is_residual": True,
    "latents_mean": list(LATENTS_MEAN),
    "latents_std": list(LATENTS_STD),
}

# Wan2.2 encoder uses base_dim=256 decoder; LightVAE decoder is pruned to 64.
UNIFIED_CONFIG = {**VAE_BASE_CONFIG, "decoder_base_dim": 64}


class PortraitEncoder(nn.Module):
    def __init__(
        self,
        teacher: Path,
        student: Path,
        group: dist.ProcessGroup | None = None,
        device: torch.device | str | int | None = None,
    ) -> None:
        super().__init__()
        self.group = group
        self.vae: OmniAutoencoderKLWan = self.load_vae(teacher, student)
        # create _feat_map now so encode() always has decoder state to restore
        self.vae.clear_cache()

        mean = torch.tensor(LATENTS_MEAN, dtype=torch.bfloat16).view(1, 48, 1, 1, 1)
        std = torch.tensor(LATENTS_STD, dtype=torch.bfloat16).view_as(mean)
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("inv_std", 1 / std, persistent=False)
        device = resolve_gpu_device(device, default="cpu")
        self.to(device).eval().requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return self.mean.device

    def load_vae(self, teacher: Path, student: Path) -> OmniAutoencoderKLWan:
        """Build one ``OmniAutoencoderKLWan`` with Wan2.2 encoder + LightVAE decoder."""
        from .weights import load_vidu_s3_vae_weights

        state = load_vidu_s3_vae_weights(teacher, student)

        with torch.device("meta"):
            vae = OmniAutoencoderKLWan.from_config(UNIFIED_CONFIG)

        # We load keys that exist in this unified config's state_dict.
        # The encoder weights come from teacher (decoder_base_dim=256 portion
        # shares keys with our decoder_base_dim=64 build for the encoder side).
        vae_state: dict[str, torch.Tensor] = {}
        for name, target in vae.state_dict().items():
            source = state.get(name)
            if source is None:
                raise ValueError(f"Missing Vidu S3 VAE weight: {name}")
            if tuple(source.shape) != tuple(target.shape):
                raise ValueError(f"{name}: expected {tuple(target.shape)}, got {tuple(source.shape)}")
            vae_state[name] = source.to(torch.bfloat16)

        unused = set(state) - set(vae_state)
        if unused:
            raise ValueError(f"Unused Vidu S3 VAE weights: {sorted(unused)[:5]}…")

        vae.load_state_dict(vae_state, strict=True, assign=True)
        return vae.eval().requires_grad_(False)

    # ── normalisation helpers ────────────────────────────────────────────────

    def to_latent(self, z: torch.Tensor) -> torch.Tensor:
        return (z.to(self.mean) - self.mean) * self.inv_std

    @torch.inference_mode()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        posterior = self.vae.encode(pixels.to(self.mean).contiguous()).latent_dist
        return self.to_latent(posterior.mode()).float()
