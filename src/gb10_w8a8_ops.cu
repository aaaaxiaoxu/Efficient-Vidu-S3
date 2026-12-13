// BF16 G64/G128 activation quantization for the existing groupwise INT8 GEMM.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <optional>
#include <tuple>

namespace {

template <int G, bool Gated>
__global__ void quant_kernel(const __nv_bfloat16* x, int8_t* q, float* scales,
                             int groups, int n_groups, int k) {
    constexpr int warps = 4;
    const int id = blockIdx.x * warps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (id >= n_groups) return;
    const int row = id / groups;
    const int base = row * (Gated ? 2 * k : k) + (id % groups) * G;
    float values[G / 32];
    float peak = 0.0f;
    #pragma unroll
    for (int j = 0; j < G / 32; ++j) {
        const int i = base + lane + j * 32;
        float value = __bfloat162float(x[i]);
        if constexpr (Gated) {
            value = __bfloat162float(__float2bfloat16_rn(
                (value / (1.0f + expf(-value))) * __bfloat162float(x[i + k])));
        }
        values[j] = value;
        peak = fmaxf(peak, fabsf(value));
    }
    for (int delta = 16; delta > 0; delta /= 2) {
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, delta));
    }
    const float scale = fmaxf(peak, 1.0e-6f) * (1.0f / 127.0f);
    if (lane == 0) scales[id] = scale;
    #pragma unroll
    for (int j = 0; j < G / 32; ++j) {
        const int v = __float2int_rn(__fdiv_rn(values[j], scale));
        q[id * G + lane + j * 32] = static_cast<int8_t>(min(127, max(-127, v)));
    }
}

template <bool Gated>
std::tuple<at::Tensor, at::Tensor> pack(const at::Tensor& x, int64_t g) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2,
                "expected contiguous CUDA BF16 rows");
    TORCH_CHECK(g == 64 || g == 128, "expected G64 or G128");
    TORCH_CHECK(x.size(1) > 0 && x.size(1) % (g * (Gated ? 2 : 1)) == 0 && x.numel() <= INT32_MAX,
                "unsupported projection size");
    c10::cuda::CUDAGuard guard(x.device());
    const int k = x.size(1) / (Gated ? 2 : 1);
    const int groups = k / g;
    const int total = x.size(0) * groups;
    auto q = at::empty({x.size(0), k}, x.options().dtype(at::kChar));
    auto scale = at::empty({x.size(0), groups}, x.options().dtype(at::kFloat));
    if (total) {
        const auto* input = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
        const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
        if (g == 64) {
            quant_kernel<64, Gated><<<(total + 3) / 4, 128, 0, stream>>>(
                input, q.data_ptr<int8_t>(), scale.data_ptr<float>(), groups, total, k);
        } else {
            quant_kernel<128, Gated><<<(total + 3) / 4, 128, 0, stream>>>(
                input, q.data_ptr<int8_t>(), scale.data_ptr<float>(), groups, total, k);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q, scale};
}

struct History {
    const __nv_bfloat16* k[8];
    const __nv_bfloat16* v[8];
    int end[8];
};

__device__ __nv_bfloat16 rotate_bf16(const __nv_bfloat16* input, int local, int channel,
                                     int token, const float* cos, const float* sin,
                                     const __nv_bfloat16* identity) {
    const int start = channel < 32 ? 0 : channel < 80 ? 32 : 80;
    const int half = start == 0 ? 16 : 24;
    const bool first = channel - start < half;
    const int phase = token * 64 + start / 2 + (channel - start) % half;
    const float own = __bfloat162float(input[local]);
    const float other = __bfloat162float(input[local + (first ? half : -half)]);
    // RoPE rounds to BF16 before the separate identity add.
    auto rounded = __float2bfloat16_rn(own * cos[phase] + (first ? -other : other) * sin[phase]);
    return identity ? __float2bfloat16_rn(__bfloat162float(rounded) + __bfloat162float(identity[channel]))
                    : rounded;
}

// One pass over the existing causal cache: raster-ordered T/H/W RoPE and K/V packing.
__global__ void pack_video_kernel(History history, __nv_bfloat16* keys, __nv_bfloat16* values,
                                  const float* cos, const float* sin, const __nv_bfloat16* identity,
                                  int n, int stride, int output_offset) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;
    const int token = index / stride;
    int segment = 0;
    while (token >= history.end[segment]) ++segment;
    const int local = index - (segment == 0 ? 0 : history.end[segment - 1] * stride);
    keys[output_offset + index] = rotate_bf16(history.k[segment], local, index % 128, token, cos, sin, identity);
    values[output_offset + index] = history.v[segment][local];
}

void pack_video_kv(at::Tensor& out_k, at::Tensor& out_v, at::TensorList keys, at::TensorList values,
                   const at::Tensor& cos, const at::Tensor& sin, int64_t offset,
                   const std::optional<at::Tensor>& identity) {
    TORCH_CHECK(keys.size() > 0 && keys.size() <= 8 && keys.size() == values.size(), "unsupported history window");
    TORCH_CHECK(out_k.is_cuda() && out_v.device() == out_k.device() && out_k.dim() == 3 && out_k.size(2) == 128
                && out_v.sizes() == out_k.sizes() && out_k.is_contiguous() && out_v.is_contiguous()
                && out_k.scalar_type() == at::kBFloat16 && out_v.scalar_type() == at::kBFloat16,
                "expected contiguous CUDA BF16 K/V bounds");
    c10::cuda::CUDAGuard guard(out_k.device());
    History history{};
    int tokens = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto& k = keys[i];
        const auto& v = values[i];
        TORCH_CHECK(k.device() == out_k.device() && v.device() == out_k.device()
                    && k.dim() == 3 && k.size(1) == out_k.size(1) && k.size(2) == 128 && k.sizes() == v.sizes()
                    && k.is_contiguous() && v.is_contiguous()
                    && k.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16,
                    "invalid cache segment for native history packing");
        history.k[i] = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>());
        history.v[i] = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>());
        tokens += k.size(0);
        history.end[i] = tokens;
    }
    TORCH_CHECK(cos.device() == out_k.device() && sin.device() == out_k.device() && cos.dim() == 2
                && cos.sizes() == sin.sizes() && cos.size(0) == tokens && cos.size(1) == 64
                && cos.is_contiguous() && sin.is_contiguous()
                && cos.scalar_type() == at::kFloat && sin.scalar_type() == at::kFloat,
                "invalid T/H/W rotary tables");
    TORCH_CHECK(offset >= 0 && offset + tokens <= out_k.size(0) && out_k.numel() <= INT32_MAX,
                "invalid packed attention range");
    const __nv_bfloat16* bias = nullptr;
    if (identity) {
        TORCH_CHECK(identity->device() == out_k.device() && identity->is_contiguous()
                    && identity->numel() == 128 && identity->scalar_type() == at::kBFloat16,
                    "invalid reference identity vector");
        bias = reinterpret_cast<const __nv_bfloat16*>(identity->data_ptr<at::BFloat16>());
    }
    const int stride = 128 * out_k.size(1);
    const int n = tokens * stride;
    if (n) {
        const auto stream = c10::cuda::getCurrentCUDAStream(out_k.get_device());
        pack_video_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
            history, reinterpret_cast<__nv_bfloat16*>(out_k.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out_v.data_ptr<at::BFloat16>()),
            cos.data_ptr<float>(), sin.data_ptr<float>(), bias, n, stride, offset * stride);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

__global__ void query_rope_kernel(const __nv_bfloat16* q, __nv_bfloat16* output, int n, int stride,
                                  const float* cos, const float* sin, const __nv_bfloat16* identity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = rotate_bf16(q, i, i % 128, i / stride, cos, sin, identity);
}

at::Tensor query_rope(const at::Tensor& q, const at::Tensor& cos, const at::Tensor& sin,
                     const std::optional<at::Tensor>& identity) {
    TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.dim() == 3 && q.size(2) == 128
                && q.scalar_type() == at::kBFloat16 && q.numel() <= INT32_MAX
                && cos.device() == q.device() && sin.device() == q.device()
                && cos.is_contiguous() && sin.is_contiguous() && cos.sizes() == sin.sizes()
                && cos.dim() == 2 && cos.size(0) == q.size(0) && cos.size(1) == 64
                && cos.scalar_type() == at::kFloat && sin.scalar_type() == at::kFloat,
                "invalid BF16 query or rotary table");
    c10::cuda::CUDAGuard guard(q.device());
    const __nv_bfloat16* bias = nullptr;
    if (identity) {
        TORCH_CHECK(identity->device() == q.device() && identity->is_contiguous()
                    && identity->numel() == 128 && identity->scalar_type() == at::kBFloat16,
                    "invalid query identity vector");
        bias = reinterpret_cast<const __nv_bfloat16*>(identity->data_ptr<at::BFloat16>());
    }
    auto out = at::empty_like(q);
    if (q.numel()) {
        auto stream = c10::cuda::getCurrentCUDAStream(q.get_device());
        query_rope_kernel<<<(q.numel()+255)/256,256,0,stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            q.numel(), 128*q.size(1), cos.data_ptr<float>(), sin.data_ptr<float>(), bias);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

__global__ void residual_kernel(const __nv_bfloat16* x, const __nv_bfloat16* y,
                                const __nv_bfloat16* scale, __nv_bfloat16* out, int n, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const auto scaled = __float2bfloat16_rn(__bfloat162float(y[i]) * __bfloat162float(scale[i % width]));
        out[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(scaled));
    }
}

at::Tensor residual(const at::Tensor& x, const at::Tensor& y, const at::Tensor& scale) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && y.is_contiguous() && scale.is_contiguous()
                && x.sizes() == y.sizes() && scale.numel() == x.size(1) && x.numel() <= INT32_MAX
                && y.device() == x.device() && scale.device() == x.device()
                && x.scalar_type() == at::kBFloat16 && y.scalar_type() == x.scalar_type()
                && scale.scalar_type() == x.scalar_type(), "invalid gated BF16 residual");
    c10::cuda::CUDAGuard guard(x.device());
    auto out = at::empty_like(x);
    if (x.numel()) {
        auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
        residual_kernel<<<(x.numel()+255)/256,256,0,stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(scale.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), x.numel(), x.size(1));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

__global__ void swiglu_bf16_kernel(const __nv_bfloat16* input, __nv_bfloat16* out, int n, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const int a = i + (i / width) * width;
        const float gate = __bfloat162float(input[a]);
        const float up = __bfloat162float(input[a + width]);
        out[i] = __float2bfloat16_rn((gate / (1.0f + expf(-gate))) * up);
    }
}

at::Tensor swiglu_bf16(const at::Tensor& input) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.dim() == 2 && input.size(1) % 2 == 0
                && input.size(1) > 0 && input.scalar_type() == at::kBFloat16 && input.numel() <= INT32_MAX,
                "expected packed CUDA BF16 gate/up projections");
    c10::cuda::CUDAGuard guard(input.device());
    const int width = input.size(1) / 2, n = input.numel() / 2;
    auto out = at::empty({input.size(0), width}, input.options());
    if (n) {
        const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
        swiglu_bf16_kernel<<<(n+255)/256,256,0,stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), n, width);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

} // namespace

#include "gb10_grouped_gemm.cuh"

static at::Tensor borrow_bf16(int64_t address, int64_t rows, int64_t heads, const at::Tensor& hint) {
    TORCH_CHECK(address > 0 && rows > 0 && heads > 0 && hint.is_cuda(), "invalid Rust-owned KV view");
    return at::from_blob(reinterpret_cast<void*>(address), {rows, heads, 128}, hint.options().dtype(at::kBFloat16));
}

TORCH_LIBRARY(gb10_w8a8, m) {
    m.def("quantize(Tensor x, int group_size) -> (Tensor, Tensor)");
    m.def("swiglu_quantize(Tensor x, int group_size) -> (Tensor, Tensor)");
    m.def("pack_video_kv(Tensor(a!) out_k, Tensor(b!) out_v, Tensor[] keys, Tensor[] values, "
          "Tensor cos, Tensor sin, int offset, Tensor? identity) -> ()");
    m.def("borrow_bf16(int address, int rows, int heads, Tensor hint) -> Tensor");
    m.def("query_rope(Tensor q, Tensor cos, Tensor sin, Tensor? identity) -> Tensor");
    m.def("residual(Tensor x, Tensor y, Tensor scale) -> Tensor");
    m.def("swiglu_bf16(Tensor gate_up) -> Tensor");
}

TORCH_LIBRARY_IMPL(gb10_w8a8, CUDA, m) {
    m.impl("quantize", &pack<false>);
    m.impl("swiglu_quantize", &pack<true>);
    m.impl("pack_video_kv", &pack_video_kv);
    m.impl("borrow_bf16", &borrow_bf16);
    m.impl("query_rope", &query_rope);
    m.impl("residual", &residual);
    m.impl("swiglu_bf16", &swiglu_bf16);
}
