"""Framewise native ×4 super-resolution for Vidu RGB output."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F


class TinySR4x(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.Conv2d(3, 64, 3, padding=1), nn.PReLU(64)]
        for _ in range(32):
            layers += [nn.Conv2d(64, 64, 3, padding=1), nn.PReLU(64)]
        self.body = nn.Sequential(*layers, nn.Conv2d(64, 48, 3, padding=1))

    def forward(self, rgb):
        residual = F.pixel_shuffle(self.body(rgb), 4)
        return residual + F.interpolate(rgb, scale_factor=4, mode="nearest")


class TinySR4xUpscaler:
    """Take NCHW RGB uint8 tensors and return contiguous NHWC RGB uint8 arrays."""

    scale = 4

    def __init__(self, weights: Path, device="cuda:0"):
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = TinySR4x()
        self.model.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
        self.model.eval().requires_grad_(False).to(
            device=self.device, dtype=self.dtype, memory_format=torch.channels_last
        )

    @torch.inference_mode()
    def upscale(self, frames):
        if frames.ndim != 4 or frames.shape[1] != 3 or frames.dtype != torch.uint8:
            raise ValueError("TinySR4x expects NCHW uint8 RGB frames")
        rgb = frames.to(device=self.device, dtype=self.dtype, memory_format=torch.channels_last).div_(255)
        output = self.model(rgb).clamp_(0, 1).mul_(255).round_().to(torch.uint8)
        return output.permute(0, 2, 3, 1).contiguous().cpu().numpy()
