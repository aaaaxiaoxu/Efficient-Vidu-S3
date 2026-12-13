"""GB10-only Vidu fusions and a one-frame, native 4x TinySR CUDA graph."""

from collections import Counter
import ctypes as C

import torch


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
