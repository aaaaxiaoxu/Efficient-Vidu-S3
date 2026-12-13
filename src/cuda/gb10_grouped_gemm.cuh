#pragma once

namespace gb10_gemm {

__device__ inline void mma(int (&d)[4], const int (&a)[4], const int (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template<int G>
__device__ inline int offset(int row, int word) {
    const int sector = G == 64 ? ((row >> 1) & 3) : (row & 7);
    return row * (G / 4) + (word ^ (sector << 2));
}

template<int G, int Rows, int Threads, bool Cached>
__device__ void stage(int* s, const int8_t* input, int base, int rows, int width, int group) {
    for (int i = threadIdx.x; i < Rows * (G / 16); i += Threads) {
        int row = i / (G / 16), sector = i % (G / 16), src_row = base + row;
        const bool valid = src_row < rows;
        const auto* src = input + (valid ? src_row : 0) * width + group * G + sector * 16;
        const unsigned dst = __cvta_generic_to_shared(s + offset<G>(row, sector * 4));
        if constexpr (Cached) {
            asm volatile("cp.async.ca.shared.global [%0],[%1],16,%2;"
                         :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
        } else {
            asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
                         :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
        }
    }
}

template<int G, int PM, int PN, int FM, int FN, int Stages, bool Cached>
__global__ void grouped(const int8_t* q, const float* qs, const int8_t* w, const float* ws,
                        __nv_bfloat16* out, int m, int n, int k) {
    constexpr int M = PM * FM * 16, N = PN * FN * 8, T = PM * PN * 32;
    constexpr int a_words = M * G / 4, b_words = N * G / 4;
    extern __shared__ __align__(16) int shared[];
    auto* a_s = shared;
    auto* b_s = shared + Stages * a_words;
    // Consecutive CTAs work on different rows of the same weight tile.
    const int row0 = blockIdx.x * M, col0 = blockIdx.y * N;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int ar = (warp / PN) * (FM * 16) + (lane >> 2);
    const int dr = ar, dc = (warp % PN) * (FN * 8) + (lane & 3) * 2;
    const int groups = k / G;
    float accum[FM][FN][4] = {};
    #pragma unroll
    for (int init = 0; init < Stages - 1; ++init) {
        if (init < groups) {
            stage<G,M,T,Cached>(a_s + init*a_words, q, row0, m, k, init);
            stage<G,N,T,Cached>(b_s + init*b_words, w, col0, n, k, init);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    for (int g = 0; g < groups; ++g) {
        const int p = g % Stages, next = g + Stages - 1;
        if (next < groups) {
            const int dest = next % Stages;
            stage<G,M,T,Cached>(a_s + dest*a_words, q, row0, m, k, next);
            stage<G,N,T,Cached>(b_s + dest*b_words, w, col0, n, k, next);
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group %0;" :: "n"(Stages - 1) : "memory");
        __syncthreads();
        int dot[FM][FN][4] = {};
        #pragma unroll
        for (int sub = 0; sub < G / 32; ++sub) {
            const int x = sub * 8;
            int aa[FM][4], bb[FN][2];
            #pragma unroll
            for (int i = 0; i < FM; ++i) {
                const int r = (warp / PN) * (FM * 16) + i * 16 + (lane & 15);
                const unsigned addr = __cvta_generic_to_shared(a_s + p*a_words + offset<G>(r, x + (lane >> 4) * 4));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                             : "=r"(aa[i][0]), "=r"(aa[i][1]), "=r"(aa[i][2]), "=r"(aa[i][3]) : "r"(addr));
            }
            #pragma unroll
            for (int j = 0; j < FN; ++j) {
                const int c = (warp % PN) * (FN * 8) + j * 8 + (lane & 7);
                const unsigned addr = __cvta_generic_to_shared(b_s + p*b_words + offset<G>(c, x + ((lane >> 3) & 1) * 4));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                             : "=r"(bb[j][0]), "=r"(bb[j][1]) : "r"(addr));
            }
            #pragma unroll
            for (int i = 0; i < FM; ++i)
                #pragma unroll
                for (int j = 0; j < FN; ++j)
                    mma(dot[i][j], aa[i], bb[j]);
        }
        // Scale once per integer group and keep the reference FP32 reduction order.
        #pragma unroll
        for (int i = 0; i < FM; ++i) {
            const int r = row0 + dr + i * 16;
            const float a0 = r < m ? qs[r * groups + g] : 0.f;
            const float a1 = r + 8 < m ? qs[(r + 8) * groups + g] : 0.f;
            #pragma unroll
            for (int j = 0; j < FN; ++j) {
                const int c = col0 + dc + j * 8;
                const float b0 = c < n ? ws[c * groups + g] : 0.f;
                const float b1 = c + 1 < n ? ws[(c + 1) * groups + g] : 0.f;
                accum[i][j][0] = __fmaf_rn(float(dot[i][j][0]), __fmul_rn(a0,b0), accum[i][j][0]);
                accum[i][j][1] = __fmaf_rn(float(dot[i][j][1]), __fmul_rn(a0,b1), accum[i][j][1]);
                accum[i][j][2] = __fmaf_rn(float(dot[i][j][2]), __fmul_rn(a1,b0), accum[i][j][2]);
                accum[i][j][3] = __fmaf_rn(float(dot[i][j][3]), __fmul_rn(a1,b1), accum[i][j][3]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < FM; ++i)
        #pragma unroll
        for (int j = 0; j < FN; ++j)
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = row0 + dr + i * 16 + (p / 2) * 8;
                const int c = col0 + dc + j * 8 + (p & 1);
                if (r < m && c < n) out[r * n + c] = __float2bfloat16_rn(accum[i][j][p]);
            }
}

template<int G, int PM, int PN, int FM, int FN, int Stages = 2, bool Cached = false>
int launch(const int8_t* q, const float* qs, const int8_t* w, const float* ws, __nv_bfloat16* out,
           int m, int n, int k, cudaStream_t stream) {
    constexpr int M = PM * FM * 16, N = PN * FN * 8;
    constexpr int bytes = Stages * (M + N) * G;
    if constexpr (bytes > 48*1024) {
        static const cudaError_t config = cudaFuncSetAttribute(
            grouped<G,PM,PN,FM,FN,Stages,Cached>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (config != cudaSuccess) return config;
    }
    grouped<G,PM,PN,FM,FN,Stages,Cached><<<dim3((m + M - 1)/M, (n + N - 1)/N), PM*PN*32, bytes, stream>>>(
        q, qs, w, ws, out, m, n, k);
    return cudaGetLastError();
}

} // namespace gb10_gemm

extern "C" int gb10_grouped_bf16(
    const int8_t* q, const float* qs, const int8_t* w, const float* ws, __nv_bfloat16* out,
    int m, int n, int k, int g, int variant, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0 || (g != 64 && g != 128) || k % g)
        return cudaErrorInvalidValue;
    using gb10_gemm::launch;
    #define PIPE(PM,PN,FM,FN,S,C) \
        if (g == 64) return launch<64,PM,PN,FM,FN,S,C>(q,qs,w,ws,out,m,n,k,stream); \
        else return launch<128,PM,PN,FM,FN,S,C>(q,qs,w,ws,out,m,n,k,stream)
    #define RUN(PM,PN,FM,FN) PIPE(PM,PN,FM,FN,2,false)
    switch (variant) {
        case 0: RUN(2,2,2,4);
        case 1: RUN(2,4,2,4);
        case 2: RUN(4,2,1,8);
        case 3: RUN(2,2,2,8);
        case 4: RUN(1,4,2,4);
        case 5: RUN(4,2,2,4);
        case 6: RUN(4,4,1,4);
        case 7: RUN(2,4,1,5);
        case 8: PIPE(4,2,2,8,3,false);
        case 9: PIPE(2,4,4,4,3,false);
        case 10: PIPE(2,4,2,4,3,false);
        case 11: PIPE(4,2,2,4,3,false);
        case 12: PIPE(2,4,2,4,4,false);
        case 13: PIPE(2,4,2,4,3,true);
        case 14: PIPE(4,2,2,4,3,true);
        case 15: PIPE(2,2,2,4,4,true);
        case 16: PIPE(4,2,1,8,3,true);
        default: return cudaErrorInvalidValue;
    }
    #undef RUN
    #undef PIPE
}
