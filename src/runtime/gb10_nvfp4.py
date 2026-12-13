"""Native Blackwell NVFP4 (E2M1 inputs, E4M3 block scales) for the Avatar backbone."""

from collections import Counter
import time

import torch
from torch import nn
from torch.nn import functional as F


def global_multiplier(x):
    lo, hi = torch.aminmax(x)
    return 2688 / torch.maximum(-lo, hi).float().clamp_min(1e-12)


class NVFP4Linear(nn.Module):
    def __init__(self, source, ops, calls):
        super().__init__()
        self.ops, self.calls = ops, calls
        w = source.weight.detach()
        self.out_features, self.in_features = w.shape
        self.k_pad = -self.in_features % 64
        n_pad = -self.out_features % 64
        self.source_format = "int8" if w.dtype == torch.int8 else "bf16"
        self.hits = 0
        self.source_bytes = w.nbytes
        if w.dtype == torch.int8:
            scales = source.weight_scale
            self.source_bytes += scales.nbytes
            w = w.float().view(*scales.shape, -1).mul_(scales.unsqueeze(-1)).view(w.shape)
        w = w.to(torch.bfloat16).contiguous()
        if self.k_pad or n_pad:
            w = F.pad(w, (0, self.k_pad, 0, n_pad))
        alpha = global_multiplier(w)
        packed, blocks = ops.scaled_fp4_quant(w, alpha)
        self.register_buffer("packed", packed, persistent=False)
        self.register_buffer("scales", blocks, persistent=False)
        self.register_buffer("weight_inverse", alpha.reciprocal().reshape(1), persistent=False)
        self.register_buffer("bias", source.bias, persistent=False)
        self.packed_bytes = packed.nbytes + blocks.nbytes + self.weight_inverse.nbytes

    def forward(self, x):
        rows = x.reshape(-1, self.in_features).to(torch.bfloat16).contiguous()
        if not rows.shape[0]:
            return x.new_empty((*x.shape[:-1], self.out_features))
        if self.k_pad:
            rows = F.pad(rows, (0, self.k_pad))
        alpha = global_multiplier(rows)
        data, scales = self.ops.scaled_fp4_quant(rows, alpha)
        return self.packed_forward(data, scales, alpha, x.shape[:-1], x.dtype)

    def packed_forward(self, data, scales, alpha, leading, dtype):
        out = self.ops.cutlass_scaled_fp4_mm(
            data, self.packed, scales, self.scales,
            self.weight_inverse / alpha, torch.bfloat16,
        )[:, :self.out_features].to(dtype)
        self.calls[self.source_format] += 1
        self.hits += 1
        out = out if self.bias is None else out + self.bias
        return out.reshape(*leading, self.out_features)


class NVFP4Backbone:
    def __init__(self):
        from engine.transformer.modules.layers import GatedMLP

        self.entries = {}
        self.active = ()
        self.preserved = Counter()
        self.calls = Counter()
        self.pack_s = 0.0
        self.fused_swiglu = False
        self.silu_probe = None
        self.silu_calls = 0
        self.gate_pack = None
        original_ffn = GatedMLP.forward

        def forward(block, x):
            if self.fused_swiglu and isinstance(block.linear_fc2, NVFP4Linear):
                proj = block.linear_fc1(x)
                flat = proj.reshape(-1, proj.shape[-1]).contiguous()
                self.silu_calls += 1
                if self.gate_pack is not None:
                    fc2 = block.linear_fc2
                    packed, scales, alpha = self.gate_pack(flat, fc2)
                    return fc2.packed_forward(packed, scales, alpha, proj.shape[:-1], proj.dtype)
                gated = torch.ops.gb10_w8a8.swiglu_bf16(flat)
                return block.linear_fc2(gated.reshape(*proj.shape[:-1], gated.shape[-1]))
            return original_ffn(block, x)

        GatedMLP.forward = forward

    def restore(self):
        for parent, name, old, _ in self.active:
            setattr(parent, name, old)
        self.active = ()
        self.fused_swiglu = False

    def enable(self, model, dropped, fused_swiglu, keep_bf16=False):
        from engine.transformer.modules.quantized import Int8Linear

        cache = self.entries.setdefault((dropped, keep_bf16), {})
        try:
            from vllm import _custom_ops as ops

            if not cache:
                major, minor = torch.cuda.get_device_capability()
                capability = 10 * major + minor
                if not ops.cutlass_scaled_mm_supports_fp4(capability):
                    raise RuntimeError(f"The installed vLLM build has no native CUTLASS NVFP4 GEMM for SM{capability}")
        except (ImportError, AttributeError) as error:
            raise RuntimeError("NVFP4 requires vLLM with CUDA CUTLASS ops. See the README installation command.") from error
        started = time.perf_counter()
        converted = []
        packed_now = 0
        self.preserved.clear()
        for path, module in model.named_modules():
            if not isinstance(module, (Int8Linear, nn.Linear)):
                continue
            if keep_bf16 and isinstance(module, nn.Linear) and module.weight.dtype == torch.bfloat16:
                self.preserved["bf16"] += 1
                continue
            if path not in cache:
                prefix, _, name = path.rpartition(".")
                parent = model.get_submodule(prefix)
                cache[path] = (parent, name, module, NVFP4Linear(module, ops, self.calls))
                packed_now += 1
            converted.append(cache[path])
        if packed_now:
            torch.cuda.synchronize()
            self.pack_s = time.perf_counter() - started
            print(f"NVFP4 packed {packed_now} backbone linear modules in {self.pack_s:.3f} s", flush=True)
        self.calls.clear()
        self.silu_calls = 0
        if fused_swiglu and self.silu_probe is None:
            rng = torch.Generator(device="cuda").manual_seed(8383)
            x = torch.randn(128, 21760, generator=rng, device="cuda", dtype=torch.bfloat16)
            g, v = x.float().chunk(2, dim=-1)
            reference = (F.silu(g) * v).to(x.dtype)
            test = torch.ops.gb10_w8a8.swiglu_bf16(x)
            self.silu_probe = {
                "exact": bool(torch.equal(test, reference)),
                "relative_l2": float((test.float() - reference.float()).norm() / reference.float().norm()),
            }
            if self.silu_probe["relative_l2"] > 1e-4:
                raise RuntimeError(f"SwiGLU CUDA accuracy gate failed: {self.silu_probe}")
        self.fused_swiglu = fused_swiglu
        self.active = converted
        for parent, name, _, replacement in self.active:
            replacement.hits = 0
            setattr(parent, name, replacement)

    def report(self):
        modules = [row[3] for row in self.active]
        if not modules or set(self.calls) != {x.source_format for x in modules}:
            raise RuntimeError("Missing NVFP4 execution in the measured request")
        return {
            "backend": "vLLM CUTLASS scaled_fp4_mm",
            "linear_modules": dict(Counter(x.source_format for x in modules)),
            "preserved_linear_modules": dict(self.preserved),
            "executed_linear_modules": sum(x.hits > 0 for x in modules),
            "linear_calls": dict(self.calls),
            "fused_swiglu_calls": self.silu_calls,
            "silu_probe": self.silu_probe if self.fused_swiglu else None,
            "source_weight_bytes": sum(x.source_bytes for x in modules),
            "packed_weight_bytes": sum(x.packed_bytes for x in modules),
            "one_time_pack_s": self.pack_s,
        }
