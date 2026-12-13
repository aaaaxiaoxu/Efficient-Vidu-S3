// Batch-1 Vidu video activations. Keep the BF16 rounding point before modulation.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

using bf = __nv_bfloat16;
struct alignas(8) Four { bf a[4]; };
struct alignas(16) Eight { bf a[8]; };

template<bool Max>
__device__ float reduce(float value) {
    __shared__ float sums[8];
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int n = 16; n; n >>= 1) {
        float v = __shfl_down_sync(0xffffffff, value, n);
        value = Max ? fmaxf(value, v) : value + v;
    }
    if (!lane) sums[threadIdx.x / 32] = value;
    __syncthreads();
    if (threadIdx.x < 32) {
        value = lane < 8 ? sums[lane] : 0.f;
        #pragma unroll
        for (int n = 4; n; n >>= 1) {
            float v = __shfl_down_sync(0xffffffff, value, n);
            value = Max ? fmaxf(value, v) : value + v;
        }
        if (!lane) sums[0] = value;
    }
    __syncthreads();
    return sums[0];
}

__global__ void norm_mod(const Four *x, const Four *scale, Four *out) {
    const int row = blockIdx.x * 1024;
    float val[4][4];
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const auto t = x[row + j * 256 + threadIdx.x];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            val[j][k] = float(t.a[k]);
            sum += val[j][k] * val[j][k];
        }
    }
    const float inv = rsqrtf(reduce<false>(sum) * (1.f/4096) + 1.e-6f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int col = j * 256 + threadIdx.x;
        Four s = scale[col], y;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            bf norm = bf(val[j][k] * inv);
            y.a[k] = bf(float(norm) * float(s.a[k]));
        }
        out[row + col] = y;
    }
}

// Recompute the gate in the subsequent NVFP4 packer instead of spilling the
// whole BF16 intermediate. The first pass only writes a per-block maximum.
__global__ void gate_max(const Eight *x, int cols, float *partials) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    float peak = 0.f;
    if (col < cols) {
        const int i = 2 * blockIdx.y * cols + col;
        auto g = x[i], up = x[i + cols];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float gate = float(g.a[k]);
            bf value = bf((gate / (1.f + expf(-gate))) * float(up.a[k]));
            peak = fmaxf(peak, fabsf(float(value)));
        }
    }
    peak = reduce<true>(peak);
    if (!threadIdx.x) partials[blockIdx.y * gridDim.x + blockIdx.x] = peak;
}

extern "C" int live_norm_scale(const Four *x, const Four *scale, Four *out,
                                int rows, cudaStream_t stream) {
    if (rows < 1) return cudaErrorInvalidValue;
    norm_mod<<<rows, 256, 0, stream>>>(x, scale, out);
    return cudaGetLastError();
}

extern "C" int live_gate_max(const Eight *x, int rows, int cols, float *partials,
                             cudaStream_t stream) {
    if (cols <= 0 || cols % 64 || rows <= 0 || rows > 65535) return cudaErrorInvalidValue;
    gate_max<<<dim3((cols+2047)/2048, rows), 256, 0, stream>>>(x, cols/8, partials);
    return cudaGetLastError();
}
