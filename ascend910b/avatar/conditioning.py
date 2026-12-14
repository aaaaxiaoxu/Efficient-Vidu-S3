# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (pipeline.py, stages/audio.py, encoders/speech.py,
# audio_vae/dac.py). The DAC audio VAE includes MIT-licensed code.
# Adapted for the single-NPU Avatar Mini pipeline (Ascend 910B3).
"""Avatar portrait, DAC and wav2vec2 conditioning."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors import safe_open
from torch import nn
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from .utils import resolve_gpu_device


# ===========================================================================
def load_image(
    path: str | Path,
    size: tuple[int, int] | None = None,
    *,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> torch.Tensor:
    """Load an RGB image as ``[1, 3, 1, H, W]`` in ``[-1, 1]``.

    ``size`` is ``(width, height)``. When omitted the image keeps its own pixel
    dimensions; callers that need the model canvas pass it explicitly.
    """
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        rgb = np.asarray(
            image.convert("RGB").resize(size or image.size, resample),
            dtype=np.float32,
        )
    return torch.from_numpy(rgb / 127.5 - 1).permute(2, 0, 1)[None, :, None]


# ===========================================================================
# Avatar audio conditioning
# ===========================================================================

HEAD_SECONDS = 1 / 6  # 1/6 s silent head window
AUDIO_SAMPLE_RATE = 48_000  # DAC operates at 48 kHz
CHUNK_SAMPLES = 24_000  # 0.5 s = 24 000 samples per body chunk
CHUNK_TOKENS = 25  # 24000 / 960 = 25 tokens per chunk
HEAD_TOKENS = 8  # 8000 samples / 960 ≈ 8 tokens for the head window


def fit_audio(audio: torch.Tensor, duration: float) -> torch.Tensor:
    """Trim/pad ``[1, C, T]`` 48 kHz audio to whole 0.5 s chunks covering *duration*."""
    if audio.ndim != 3 or audio.shape[0] != 1:
        raise ValueError(f"audio must be [1, C, T], got {tuple(audio.shape)}")
    if audio.shape[1] == 1:
        audio = audio.expand(-1, 2, -1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    n_chunks = max(1, math.ceil(duration * 2))
    target = n_chunks * CHUNK_SAMPLES
    audio = audio.clamp(-1.0, 1.0)[..., :target]
    return F.pad(audio, (0, max(0, target - audio.shape[-1])))


# Wav2Vec2 speech encoder
# ===========================================================================

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
W2V_SAMPLE_RATE = 16_000
W2V_TOKEN_RATE = 50


def sinc_resample(
    waveform: torch.Tensor,
    orig_freq: int,
    new_freq: int,
    lowpass_filter_width: int = 6,
    rolloff: float = 0.99,
) -> torch.Tensor:
    """Windowed-sinc resampler, torch-only (no torchaudio)."""
    if orig_freq == new_freq:
        return waveform
    orig_freq, new_freq = int(orig_freq), int(new_freq)
    gcd = math.gcd(orig_freq, new_freq)
    orig_freq //= gcd
    new_freq //= gcd
    in_shape = waveform.shape
    length = in_shape[-1]
    work = waveform.reshape(-1, 1, length).float()
    device = work.device
    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)
    idx = torch.arange(-width, width + orig_freq, device=device, dtype=torch.float32)
    t = (
        torch.arange(0, -new_freq, -1, device=device, dtype=torch.float32)[:, None, None] / new_freq
        + idx[None, None, :] / orig_freq
    )
    t = t * base_freq
    t = t.clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    scale = base_freq / orig_freq
    kernels = torch.where(t == 0, torch.tensor(1.0, device=device), torch.sin(t) / t)
    kernels = kernels * window * scale
    work = F.pad(work, (width, width + orig_freq))
    resampled = F.conv1d(work, kernels, stride=orig_freq)
    resampled = resampled.transpose(1, 2).reshape(work.shape[0], -1)
    target_length = math.ceil(new_freq * length / orig_freq)
    resampled = resampled[..., :target_length]
    return resampled.reshape(*in_shape[:-1], -1).to(waveform.dtype)


def feature_output_length(num_samples: int, conv_kernel, conv_stride) -> int:
    length = num_samples
    for kernel, stride in zip(conv_kernel, conv_stride):
        length = (length - kernel) // stride + 1
    return max(length, 0)


def pad_audio_to_feature_length(audio: torch.Tensor, target_len: int, conv_kernel, conv_stride) -> torch.Tensor:
    cur_len = feature_output_length(audio.shape[-1], conv_kernel, conv_stride)
    if cur_len >= target_len:
        return audio
    lo = audio.shape[-1]
    stride0 = conv_stride[0]
    hi = lo + (target_len - cur_len) * stride0
    while feature_output_length(hi, conv_kernel, conv_stride) < target_len:
        hi += stride0
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if feature_output_length(mid, conv_kernel, conv_stride) >= target_len:
            hi = mid
        else:
            lo = mid
    return F.pad(audio, (0, hi - audio.shape[-1]))


class Wav2Vec2Encoder(torch.nn.Module):
    """Wav2Vec2 wrapper for avatar speech conditioning.

    Accepts ``[T]``, ``[C, T]`` or ``[B, C, T]`` at ``sample_rate`` (48 kHz by
    default); channels are averaged to mono and resampled to 16 kHz.  Returns
    ``[B, T_audio, 768]`` at 50 tokens/s, aligned to the audio VAE grid.
    """

    def __init__(
        self,
        path: str,
        device: str | int | list[int] = "cpu",
        dtype: str | torch.dtype = "bf16",
    ) -> None:
        super().__init__()
        if isinstance(device, (list, tuple)):
            device = device[0]
        self.device = resolve_gpu_device(device)
        self.dtype = DTYPES[dtype.lower()] if isinstance(dtype, str) else dtype
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(path)
        self.model = Wav2Vec2Model.from_pretrained(path, torch_dtype=self.dtype)
        self.model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, waveform: torch.Tensor, sample_rate: int = 48_000) -> torch.Tensor:
        if waveform.ndim == 3:
            mono = waveform.detach().float().mean(dim=1)
        elif waveform.ndim == 2:
            mono = waveform.detach().float().mean(dim=0, keepdim=True)
        elif waveform.ndim == 1:
            mono = waveform.detach().float().unsqueeze(0)
        else:
            raise ValueError(f"unexpected waveform shape: {tuple(waveform.shape)}")
        if mono.shape[-1] == 0:
            raise ValueError("waveform is empty")
        target_len = max(1, round(mono.shape[-1] / float(sample_rate) * W2V_TOKEN_RATE))
        conv_kernel = self.model.config.conv_kernel
        conv_stride = self.model.config.conv_stride
        audio = sinc_resample(mono, sample_rate, W2V_SAMPLE_RATE)
        audio = pad_audio_to_feature_length(audio, target_len, conv_kernel, conv_stride)
        input_values = self.feature_extractor(
            [row.cpu().numpy() for row in audio],
            sampling_rate=W2V_SAMPLE_RATE,
            return_tensors="pt",
        ).input_values.to(self.model.feature_projection.projection.weight)
        hidden = self.model(input_values).last_hidden_state
        if hidden.shape[1] < target_len:
            raise ValueError(f"wav2vec produced {hidden.shape[1]} frames < target_len={target_len}")
        return hidden[:, :target_len].contiguous()


# The audio VAE below adapts engine/audio_vae/dac.py. Portions of that
# implementation are adapted from Descript Audio Codec (DAC), Copyright (c)
# 2023-present, Descript, MIT; the 48 kHz stereo adaptation is Copyright (c)
# 2026 Shengshu Vidu S team, MIT. Both licenses ship in the snapshot as
# audio_vae/LICENSE.DAC-MIT and audio_vae/LICENSE.
class Snake1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(shape[0], shape[1], -1)
        x = x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)
        return x.reshape(shape)


def conv(*args, **kwargs) -> nn.Conv1d:
    return nn.utils.weight_norm(nn.Conv1d(*args, **kwargs))


class ResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int = 1):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            conv(dim, dim, kernel_size=7, dilation=dilation, padding=pad),
            Snake1d(dim),
            conv(dim, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return x + y


class EncoderBlock(nn.Module):
    def __init__(self, dim: int, stride: int):
        super().__init__()
        self.block = nn.Sequential(
            ResidualUnit(dim // 2, dilation=1),
            ResidualUnit(dim // 2, dilation=3),
            ResidualUnit(dim // 2, dilation=9),
            Snake1d(dim // 2),
            conv(
                dim // 2,
                dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, d_model: int, strides: list[int], d_latent: int):
        super().__init__()
        block = [conv(1, d_model, kernel_size=7, padding=3)]
        for stride in strides:
            d_model *= 2
            block.append(EncoderBlock(d_model, stride))
        block += [Snake1d(d_model), conv(d_model, d_latent, kernel_size=3, padding=1)]
        self.block = nn.Sequential(*block)
        self.enc_dim = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DACEncoderWrapper(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        latent_dim: int = 128,
        d_model: int = 128,
        strides: list[int] = (4, 5, 6, 8),
    ):
        super().__init__()
        encoder_out_dim = d_model * 2 ** len(strides)
        self.encoder = Encoder(d_model=d_model, strides=list(strides), d_latent=encoder_out_dim)
        if in_channels != 1:
            self.encoder.block[0] = nn.utils.parametrizations.weight_norm(
                nn.Conv1d(in_channels, d_model, kernel_size=7, padding=3)
            )
        self.proj_out = nn.Conv1d(self.encoder.enc_dim, latent_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_out(self.encoder(x))


class DacAudioVAE(nn.Module):
    """48 kHz DAC audio VAE encoder for Vidu S3 Avatar conditioning."""

    layer_names = ["encoder.encoder.block"]

    def __init__(
        self,
        path: str,
        device: str | int | list[int] = "cpu",
        dtype: str | torch.dtype = "fp32",
    ) -> None:
        super().__init__()
        if isinstance(device, (list, tuple)):
            device = device[0]
        self.device = resolve_gpu_device(device)
        self.dtype = DTYPES[dtype.lower()] if isinstance(dtype, str) else dtype

        config_path = Path(path) / "config.json"
        weights_path = Path(path) / "model.safetensors"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.sample_rate = int(config.get("sample_rate", 48000))
        self.downsampling_ratio = int(config.get("downsampling_ratio", 960))
        self.io_channels = int(config.get("io_channels", 2))
        self.latent_dim = int(config.get("latent_dim", 64))
        self.norm_latents = bool(config.get("norm_latents", False))

        self.encoder = DACEncoderWrapper(**config["encoder"])
        with safe_open(str(weights_path), framework="pt", device="cpu") as weights:
            encoder_weights = {
                k.removeprefix("encoder."): weights.get_tensor(k)
                for k in weights.keys()  # noqa: SIM118
                if k.startswith("encoder.")
            }
        self.encoder.load_state_dict(encoder_weights, strict=True)

        if self.norm_latents:
            mean, var = config.get("latents_mean"), config.get("latents_var")
            if not mean or not var:
                raise ValueError("norm_latents requires latents_mean and latents_var")
            self.register_buffer(
                "latents_mean",
                torch.tensor(mean, dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "latents_std",
                torch.tensor(var, dtype=torch.float32).sqrt(),
                persistent=False,
            )

        self.to(self.device, self.dtype)
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 2:
            audio = audio.unsqueeze(0)
        if audio.ndim != 3:
            raise ValueError(f"audio must be [C, L] or [B, C, L], got {tuple(audio.shape)}")
        if audio.shape[1] != self.io_channels:
            raise ValueError(f"audio must have {self.io_channels} channels, got {audio.shape[1]}")
        latents = self.encoder(audio.to(self.encoder.proj_out.weight)).chunk(2, dim=1)[0]
        if self.norm_latents:
            latents = (latents - self.latents_mean.view(1, -1, 1)) / self.latents_std.view(1, -1, 1)
        return latents
