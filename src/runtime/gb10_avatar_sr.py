"""Run the original 15-frame NanoVSR windows without a CPU RGB round-trip."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from run_gb10 import WINDOW


@triton.jit
def _u8(value):
    return libdevice.rint(tl.minimum(tl.maximum(value, 0.0), 1.0) * 255.0)


@triton.jit
def _pack_rgb(src, dst, invalid, n, width: tl.constexpr, height: tl.constexpr,
              st: tl.constexpr, sc: tl.constexpr, sh: tl.constexpr, sw: tl.constexpr,
              down: tl.constexpr, block: tl.constexpr):
    pos = tl.program_id(0) * block + tl.arange(0, block)
    channel = pos % 3
    x = pos // 3 % width
    y = pos // (3 * width) % height
    frame = pos // (3 * width * height)
    offset = frame * st + channel * sc + y * (down * sh) + x * (down * sw)
    a = tl.load(src + offset, pos < n, 0).to(tl.float32)
    bad = ~(tl.abs(a) < float("inf"))
    pixel = _u8(a)
    if down == 2:
        b = tl.load(src + offset + sw, pos < n, 0).to(tl.float32)
        c = tl.load(src + offset + sh, pos < n, 0).to(tl.float32)
        d = tl.load(src + offset + sh + sw, pos < n, 0).to(tl.float32)
        bad |= ~((tl.abs(b) < float("inf")) & (tl.abs(c) < float("inf")) & (tl.abs(d) < float("inf")))
        pixel = libdevice.rint((pixel + _u8(b) + _u8(c) + _u8(d)) * 0.25)
    tl.store(dst + pos, pixel.to(tl.uint8), pos < n)
    if tl.sum((bad & (pos < n)).to(tl.int32), axis=0) > 0:
        tl.atomic_max(invalid, 1, sem="relaxed")


class AvatarSuperResolution:
    def __init__(self, checkpoint):
        from models.nanovsr import NanoVSR
        from utils import detect_model_config, load_checkpoint_state_dict

        state = load_checkpoint_state_dict(checkpoint)
        features, blocks = detect_model_config(state)
        model = NanoVSR(num_feat=features, num_blocks=blocks)
        model.load_state_dict(state, strict=True)
        model.switch_to_deploy()
        self.model = model.eval().requires_grad_(False).to("cuda")
        self.info = dict(checkpoint=checkpoint.name, features=features, blocks=blocks, native_scale=4,
                         window=WINDOW, autocast="fp16")
        self.host = None

    def forward(self, low_rgb8):
        inputs = low_rgb8[None].float().div_(255)
        with torch.autocast("cuda", dtype=torch.float16):
            return self.model(inputs)[0]

    @staticmethod
    def pack_rgb8(frames, scale):
        down = 4 // scale
        timesteps, channels, h, w = frames.shape
        shape = timesteps, h // down, w // down, channels
        device = torch.empty(shape, dtype=torch.uint8, device=frames.device)
        invalid = torch.zeros((), dtype=torch.int32, device=frames.device)
        _pack_rgb[(triton.cdiv(device.numel(), 256),)](
            frames, device, invalid, device.numel(), shape[2], shape[1], *frames.stride(), down, 256,
        )
        return device, invalid

    def download_rgb8(self, device):
        if self.host is None or self.host.shape[1:] != device.shape[1:]:
            self.host = torch.empty((WINDOW, *device.shape[1:]), dtype=torch.uint8, pin_memory=True)
        pixels = self.host[:len(device)]
        pixels.copy_(device, non_blocking=True)
        return pixels
