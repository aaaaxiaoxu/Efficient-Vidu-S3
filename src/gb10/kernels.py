"""GB10-only Vidu fusions and a one-frame, native 4x TinySR CUDA graph."""

from collections import Counter
from copy import deepcopy
import ctypes as C
from statistics import median

import cudnn
import torch
from torch import nn
from torch.nn import functional as F

from gb10_avatar_sr import AvatarSuperResolution


class ViduOps:
    def __init__(self, library):
        self.lib = C.CDLL(str(library.resolve()))
        ptr, num = C.c_void_p, C.c_int
        self.lib.live_norm_scale.argtypes = [ptr, ptr, ptr, num, ptr]
        self.lib.live_gate_max.argtypes = [ptr, num, num, ptr, ptr]
        self.calls = Counter()

    def norm_scale(self, x, scale):
        if not (x.is_cuda and x.dtype == scale.dtype == torch.bfloat16 and scale.device == x.device
                and x.is_contiguous() and scale.is_contiguous() and x.shape[-1] == scale.numel() == 4096
                and x.data_ptr() % 8 == 0 and scale.data_ptr() % 8 == 0):
            raise ValueError("Expected contiguous BF16 rows and a 4096-wide scale")
        out = torch.empty_like(x)
        status = self.lib.live_norm_scale(x.data_ptr(), scale.data_ptr(), out.data_ptr(),
                                          x.numel() // 4096, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"norm_scale CUDA launch: {status}")
        self.calls["rms_scale"] += 1
        return out

    def gate_pack(self, x, fc2):
        rows, width = x.shape
        n = fc2.in_features
        if not (x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16 and
                width == 2 * n and n % 64 == 0 and x.data_ptr() % 16 == 0):
            raise ValueError("Unexpected SwiGLU input layout")
        partials = torch.empty((rows, (n + 2047) // 2048), device=x.device, dtype=torch.float32)
        status = self.lib.live_gate_max(x.data_ptr(), rows, n, partials.data_ptr(),
                                        torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"gate_max CUDA launch: {status}")
        # Same global scaling as NVFP4Linear, without materializing the BF16 gated tensor.
        alpha = 2688 / partials.amax().clamp_min_(1e-12)
        data, scales = fc2.ops.create_fp4_output_tensors(rows, n, x.device, True)
        torch.ops._C.silu_and_mul_nvfp4_quant(data, scales, x, alpha)
        self.calls["swiglu_nvfp4"] += 1
        return data, scales.view(torch.float8_e4m3fn), alpha


class ConvPReLU:
    """Autotune a cuDNN conv + bias + PReLU plan once per input shape."""

    def __init__(self, handle, example, conv, slope):
        self.handle = handle
        half = cudnn.data_type.HALF
        self.zero = torch.zeros((1, 64, 1, 1), device="cuda", dtype=torch.half)
        self.graph = g = cudnn.pygraph(handle=handle, io_data_type=half,
                                      intermediate_data_type=half, compute_data_type=cudnn.data_type.FLOAT)
        self.x = g.tensor_like(example)
        self.w = g.tensor_like(conv.weight)
        self.bias, self.slope, self.z = (g.tensor_like(self.zero) for _ in range(3))
        y = g.conv_fprop(image=self.x, weight=self.w, padding=[1, 1], stride=[1, 1], dilation=[1, 1])
        y.set_data_type(half)
        y = g.add(y, self.bias)
        y.set_data_type(half)
        positive = g.cmp_gt(y, self.z)
        positive.set_data_type(cudnn.data_type.BOOLEAN)
        self.y = g.binary_select(y, g.mul(y, self.slope), positive)
        self.shape = (1, 64, *example.shape[2:])
        out = self.output()
        self.y.set_output(True).set_data_type(half).set_dim(list(out.shape)).set_stride(list(out.stride()))
        g.build([cudnn.heur_mode.A, cudnn.heur_mode.B])

        expected = F.prelu(conv(example), slope)
        candidates = []
        for idx in range(g.get_execution_plan_count()):
            try:
                g.build_plan_at_index(idx)
                size = g.get_workspace_size_plan_at_index(idx)
                if size > 128 * 1024**2:
                    continue
                self.workspace = torch.empty(size, device="cuda", dtype=torch.uint8)
                self.idx = idx
                test = self(example, conv, slope)
                if not torch.isfinite(test).all() or (test - expected).abs().mean().item() > .001:
                    continue
                times = []
                for _ in range(3):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    for _ in range(16):
                        self(example, conv, slope)
                    b.record()
                    b.synchronize()
                    times.append(a.elapsed_time(b) / 16)
                candidates.append((median(times), idx, size))
            except RuntimeError as error:
                print(f"Skipping cuDNN plan {idx}: {error}")
        if not candidates:
            raise RuntimeError("No valid TinySR conv/bias/PReLU plan for this cuDNN build")
        _, self.idx, size = min(candidates)
        self.plan = g.get_plan_name_at_index(self.idx)
        self.workspace = torch.empty(size, dtype=torch.uint8, device="cuda")

    def output(self):
        return torch.empty(self.shape, device="cuda", dtype=torch.half, memory_format=torch.channels_last)

    def __call__(self, x, conv, slope):
        out = self.output()
        self.graph.execute_plan_at_index({
            self.x: x, self.w: conv.weight, self.bias: conv.bias, self.slope: slope,
            self.z: self.zero, self.y: out,
        }, workspace=self.workspace, index=self.idx, handle=self.handle)
        return out


class FusedBody(nn.Module):
    def __init__(self, layers, size, handle):
        super().__init__()
        self.layers = layers
        width, height = size
        # Zero-extend both RGB and its weights to eight channels for tensor-core alignment.
        old = layers[0]
        front = nn.Conv2d(8, 64, 3, padding=1, dtype=torch.half, device="cuda")
        front.weight.zero_()
        front.weight[:, :3].copy_(old.weight)
        front.bias.copy_(old.bias)
        layers[0] = front.to(memory_format=torch.channels_last)
        self.plans = []
        for i, channels in enumerate((8, 64)):
            example = torch.randn((1, channels, height, width), device="cuda", dtype=torch.half)
            example = example.contiguous(memory_format=torch.channels_last)
            self.plans.append(ConvPReLU(handle, example, layers[2*i], layers[2*i+1].weight))

    def forward(self, x):
        x = F.pad(x, (0, 0, 0, 0, 0, 5)).contiguous(memory_format=torch.channels_last)
        for i in range(0, len(self.layers) - 1, 2):
            x = self.plans[int(i != 0)](x, self.layers[i], self.layers[i + 1].weight)
        return self.layers[-1](x)


class FusedTinySR:
    """Capture on the engine's restore stream. Input and result live as long as the graph."""

    def __init__(self, original, size, stream):
        width, height = size
        self.model = deepcopy(original.model)
        self.image = torch.arange(3 * height * width, device="cuda").byte().view(1, 3, height, width)
        reference = original.upscale(self.image)
        handle = cudnn.create_handle()
        try:
            cudnn.set_stream(handle, stream.cuda_stream)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.model.body = FusedBody(self.model.body, size, handle)
                self.plans = [p.plan for p in self.model.body.plans]
                for _ in range(3):
                    self._forward()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.result = self._forward()
                rgb, invalid = self.upscale(self.image)
                if invalid.item() or tuple(rgb.shape) != reference.shape:
                    raise RuntimeError("Invalid native 4x CUDA graph result")
                delta = (rgb.cpu().float() - torch.from_numpy(reference)).abs()
                self.mae = delta.mean().item()
                if self.mae > 1.0:
                    raise RuntimeError(f"TinySR graph disagrees with eager inference: {self.mae:.4f}/255")
        finally:
            # Replays launch the captured kernels, not the cuDNN host-side plan builder.
            stream.synchronize()
            cudnn.destroy_handle(handle)

    def _forward(self):
        x = self.image.to(dtype=torch.half, memory_format=torch.channels_last)
        return self.model(x.div_(255))

    def upscale(self, frame):
        self.image.copy_(frame)
        self.graph.replay()
        return AvatarSuperResolution.pack_rgb8(self.result, 4)
