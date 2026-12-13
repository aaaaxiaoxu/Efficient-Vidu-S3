"""Select native CUDA C++ activation paths under the resident GPU worker."""

from collections import Counter

import torch
from torch.nn import functional as F


class CppActivation:
    def __init__(self, library):
        from engine.transformer.modules.layers import GatedMLP
        from engine.transformer.modules.quantized import Int8Linear
        from engine.transformer.triton_ops import int8

        torch.ops.load_library(str(library))
        self.enabled = False
        self.calls = Counter()
        native = torch.ops.gb10_w8a8
        original_quant = int8.quantize_rows
        original_ffn = GatedMLP.forward

        # These checks gate the native paths; they are not separate speed measurements.
        with torch.inference_mode():
            torch.manual_seed(42)
            for group, width in ((64, 10880), (128, 4096)):
                x = torch.randn(128, width, device="cuda", dtype=torch.bfloat16)
                if not all(torch.equal(a, b) for a, b in zip(native.quantize(x, group), original_quant(x, group))):
                    raise RuntimeError(f"Native quantization differs from the G{group} reference")
            x = torch.randn(128, 21760, device="cuda", dtype=torch.bfloat16)
            gate, up = x.chunk(2, dim=-1)
            old = original_quant((F.silu(gate.float()) * up.float()).to(x.dtype), 64)
            self.gated_exact = all(torch.equal(a, b) for a, b in zip(native.swiglu_quantize(x, 64), old))

        def quantize(x, groups):
            if self.enabled and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous() and groups in (64, 128):
                self.calls[f"quant_g{groups}"] += 1
                return native.quantize(x, groups)
            return original_quant(x, groups)

        def ffn(block, x):
            if not (self.enabled and self.gated_exact and x.is_cuda and x.dtype == torch.bfloat16
                    and isinstance(block.linear_fc2, Int8Linear)):
                return original_ffn(block, x)
            fc2 = block.linear_fc2
            group = fc2.weight.shape[1] // fc2.weight_scale.shape[1]
            if group != 64:
                return original_ffn(block, x)
            projected = block.linear_fc1(x)
            q, scales = native.swiglu_quantize(projected.reshape(-1, projected.shape[-1]).contiguous(), group)
            self.calls["swiglu_quant_g64"] += 1
            out = int8.int8_linear_prequantized(q, scales, fc2.weight, fc2.weight_scale, dtype=x.dtype)
            out = out.reshape(*x.shape[:-1], out.shape[-1])
            return out if fc2.bias is None else out + fc2.bias

        int8.quantize_rows = quantize
        GatedMLP.forward = ffn
