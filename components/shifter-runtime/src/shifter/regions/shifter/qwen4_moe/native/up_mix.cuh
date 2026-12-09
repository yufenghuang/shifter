/* Adapted from Basalt src/prefill/kernels.cu.
MIT License

Copyright (c) 2026 Jesús Gulfo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
constexpr int HC = 4, N = 2048, D = HC*N, LR = 256;
constexpr int UM_BM = 128, UM_BD = 32, UM_BN = HC * UM_BD, UM_BK = 32, UM_ST = 2, UM_KT = LR / UM_BK;
constexpr int UM_SMEM = UM_ST * (UM_BM + UM_BN) * UM_BK * 2;
static_assert(LR % UM_BK == 0 && N % UM_BD == 0 && UM_KT >= UM_ST - 1, "gr_up_mix tiles");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void um_cp16(void* smem, const void* gmem, bool valid) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void um_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void um_ldsm4(uint32_t (&r)[4], const void* smem) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
}
__device__ __forceinline__ void um_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// a tile row (UM_BK bf16) is four 16-byte chunks, the chunk index XORed with the row's bits 1-2 so that the eight rows
// of an ldmatrix read sit in distinct banks
__device__ __forceinline__ int um_at(int row, int chunk) { return row * UM_BK + ((chunk ^ ((row >> 1) & 3)) << 3); }

// The input and the published gate are both rounded to BF16. Preserve
// gradual underflow for negative gates near the FP32 exponential limit.
__device__ __forceinline__ float rounded_gate(float accumulator) {
    const float x=f(b(accumulator));
    return f(b(x < -86.f ? sigmoid(x) : __fdividef(1.f,1.f+__expf(-x))));
}

// With Rebuild the stream rows R are the unnormalized residual: each normalized value is recomputed from its
// per-(token, stream) inverse RMS and the stream gain with the same operations as the normalization kernel.
template<bool Rebuild>
__device__ void gr_up_mix_block(const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ w_up,
                                const B* __restrict__ R, B* mixed, int64_t T, int bd,
                                int64_t bm, uint16_t* smem, const float* __restrict__ inverse = nullptr,
                                const float* __restrict__ gain = nullptr) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 3, wn = warp >> 2;          // a warp: 32 tokens x 16 columns d, all HC streams
    const int64_t t0 = bm * UM_BM;
    const int d0 = bd * UM_BD;
    uint16_t* As = smem;                              // [UM_ST][UM_BM][UM_BK]: lo16 rows
    uint16_t* Bs = smem + UM_ST * UM_BM * UM_BK;      // [UM_ST][UM_BN][UM_BK]: row c * UM_BD + j = w_up row c * N + d0 + j
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < UM_BM/64; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            const bool ok = t0 + row < T;
            um_cp16(As + st * UM_BM * UM_BK + um_at(row, ch), lo16 + (ok ? (t0 + row) * LR : 0) + kt * UM_BK + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            const int64_t wr = (int64_t) (row / UM_BD) * N + d0 + row % UM_BD;
            um_cp16(Bs + st * UM_BN * UM_BK + um_at(row, ch), w_up + wr * LR + kt * UM_BK + ch * 8, true);
        }
        um_commit();
    };
    // the residual rows the mix reads, into L2 while the product runs
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int id = tid + i * 256;
        if (id/4>=UM_BM) break;
        const int64_t t = t0 + (id >> 2);
        if (t < T) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(R + t * D + (id & 3) * N + d0));
    }
    float acc[UM_BM/64][HC][2][4];
#pragma unroll
    for (int mt = 0; mt < UM_BM/64; ++mt)
#pragma unroll
        for (int c = 0; c < HC; ++c)
#pragma unroll
            for (int db = 0; db < 2; ++db)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][c][db][e] = 0.0f;
#pragma unroll
    for (int s = 0; s < UM_ST - 1; ++s) load(s, s);
#pragma unroll 1
    for (int kt = 0; kt < UM_KT; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(UM_ST - 2));
        __syncthreads();
        if (kt + UM_ST - 1 < UM_KT) load((kt + UM_ST - 1) % UM_ST, kt + UM_ST - 1);
        else um_commit();
        const uint16_t* a_s = As + (kt % UM_ST) * UM_BM * UM_BK;
        const uint16_t* b_s = Bs + (kt % UM_ST) * UM_BN * UM_BK;
#pragma unroll
        for (int kk = 0; kk < UM_BK / 16; ++kk) {
            uint32_t a[UM_BM/64][4], b[HC][4];
#pragma unroll
            for (int mt = 0; mt < UM_BM/64; ++mt) um_ldsm4(a[mt], a_s + um_at(wm * (UM_BM/4) + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int c = 0; c < HC; ++c)
                um_ldsm4(b[c], b_s + um_at(c * UM_BD + wn * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < UM_BM/64; ++mt)
#pragma unroll
                for (int c = 0; c < HC; ++c)
#pragma unroll
                    for (int db = 0; db < 2; ++db) um_mma(acc[mt][c][db], a[mt], b[c][db * 2], b[c][db * 2 + 1]);
        }
    }
    // the mix: a thread holds tokens g and g + 8 of each 16-token tile and columns 2q, 2q + 1 of each 8-column tile,
    // for every stream
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int mt = 0; mt < UM_BM/64; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm * (UM_BM/4) + mt * 16 + rh * 8 + g;
            if (t >= T) continue;
#pragma unroll
            for (int db = 0; db < 2; ++db) {
                const int d = d0 + wn * 16 + db * 8 + 2 * q;
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    auto r = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(R + t * D + c * N + d));
                    if constexpr (Rebuild) {
                        const float inv = inverse[t * HC + c];
                        const float2 g = *reinterpret_cast<const float2*>(gain + c * N + d);
                        r.x = f(b(r.x * inv * (1.f + g.x)));
                        r.y = f(b(r.y * inv * (1.f + g.y)));
                    }
                    s0 += f(b(r.x * rounded_gate(acc[mt][c][db][rh * 2])));
                    s1 += f(b(r.y * rounded_gate(acc[mt][c][db][rh * 2 + 1])));
                }
                s0 /= (float) HC;
                s1 /= (float) HC;
                const int64_t i = t * N + d;
                *reinterpret_cast<__nv_bfloat162*>(mixed+i) = __floats2bfloat162_rn(s0,s1);
            }
        }
}
#endif

__global__ __launch_bounds__(256, 2) void hc_batch_mix(const uint16_t* low, const uint16_t* weights,
                                                       const B* normalized, B* out, int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint16_t buffer[];
    gr_up_mix_block<false>(low, weights, normalized, out, tokens, blockIdx.x, blockIdx.y, buffer);
#endif
}

__global__ __launch_bounds__(256, 2) void hc_batch_mix_rebuilt(const uint16_t* low, const uint16_t* weights,
                                                               const B* residual, const float* inverse,
                                                               const float* gain, B* out, int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint16_t buffer[];
    gr_up_mix_block<true>(low, weights, residual, out, tokens, blockIdx.x, blockIdx.y, buffer, inverse, gain);
#endif
}

// ---------------------------------------------------------------------------------------------
// INT8 two-slice up-mix for large windows. The low-rank input x (per token, 256 channels) is split as
// x ~= unit * (254 * hi + lo) with int8 hi/lo slices (unit = max|x| / (127 * 254)), and the SQ8 up weights are
// used as their int8 codes with the per-row scale applied in the epilogue. The hi slice accumulates first; the
// INT32 accumulator is then multiplied by 254 and the lo slice accumulates into it, so pre-activations are
// unit * scale * acc. Everything after the gate pre-activation matches hc_batch_mix_rebuilt.
constexpr int UMI_BM = 64, UMI_BD = 64, UMI_BN = HC * UMI_BD, UMI_BK = 64, UMI_KT = 2 * LR / UMI_BK, UMI_ST = 2;
static_assert(UMI_BK == UM_BK * 2, "int8 tile rows are 64 bytes, the bf16 tile geometry of um_at");

__global__ void hc_low_slices(const B* __restrict__ low, std::int8_t* __restrict__ slices, float* __restrict__ unit,
                              int tokens) {
    const int token = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (token >= tokens) return;
    struct alignas(16) Pack { B v[8]; };
    const Pack p = reinterpret_cast<const Pack*>(low + std::int64_t(token) * LR)[lane];
    float x[8], peak = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { x[i] = f(p.v[i]); peak = fmaxf(peak, fabsf(x[i])); }
    peak = __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(peak)));
    const float s = fmaxf(peak / 127.f, 1.e-30f), u = s / 254.f;
    unsigned hi[2] = {}, lo[2] = {};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = max(-127, min(127, __float2int_rn(x[i] / s)));
        const int l = max(-127, min(127, __float2int_rn((x[i] - float(h) * s) / u)));
        hi[i / 4] |= unsigned(h & 255) << (8 * (i % 4));
        lo[i / 4] |= unsigned(l & 255) << (8 * (i % 4));
    }
    auto* row = slices + std::int64_t(token) * 2 * LR;
    reinterpret_cast<uint2*>(row)[lane] = make_uint2(hi[0], hi[1]);
    reinterpret_cast<uint2*>(row + LR)[lane] = make_uint2(lo[0], lo[1]);
    if (!lane) unit[token] = u;
}

__global__ __launch_bounds__(256, 2) void hc_batch_mix_int8(const std::int8_t* __restrict__ slices,
                                                            const float* __restrict__ unit,
                                                            const std::int8_t* __restrict__ codes,
                                                            const B* __restrict__ code_scales,
                                                            const B* __restrict__ R, const float* __restrict__ inverse,
                                                            const float* __restrict__ gain, B* mixed, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint16_t smem[UMI_ST * (UMI_BM + UMI_BN) * UM_BK];   // [stage][A 64 | B 256 rows][64 bytes]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 1, wn = warp >> 1;          // a warp: 32 tokens x 16 columns d, all HC streams
    const int64_t t0 = int64_t(blockIdx.y) * UMI_BM;
    const int d0 = blockIdx.x * UMI_BD;
    const auto A = [&](int st) { return smem + st * (UMI_BM + UMI_BN) * UM_BK; };
    const auto Bt = [&](int st) { return smem + st * (UMI_BM + UMI_BN) * UM_BK + UMI_BM * UM_BK; };
    auto load = [&](int st, int kt) {
        {
            const int row = tid >> 2, ch = tid & 3;
            const bool ok = t0 + row < T;
            um_cp16(A(st) + um_at(row, ch), slices + (ok ? (t0 + row) * 2 * LR : 0) + kt * UMI_BK + ch * 16, ok);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            const int64_t wr = int64_t(row / UMI_BD) * N + d0 + row % UMI_BD;
            um_cp16(Bt(st) + um_at(row, ch), codes + wr * LR + (kt % (UMI_KT / 2)) * UMI_BK + ch * 16, true);
        }
        um_commit();
    };
    {
        const int64_t t = t0 + (tid >> 2);
        if (t < T) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(R + t * D + (tid & 3) * N + d0));
    }
    int acc[2][HC][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int c = 0; c < HC; ++c)
            #pragma unroll
            for (int db = 0; db < 2; ++db)
                #pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][c][db][e] = 0;
    load(0, 0);
    #pragma unroll 1
    for (int kt = 0; kt < UMI_KT; ++kt) {
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (kt + 1 < UMI_KT) load((kt + 1) % UMI_ST, kt + 1);
        if (kt == UMI_KT / 2) {   // hi slice done: acc = 254 * sum(hi * w), then the lo slice accumulates
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                #pragma unroll
                for (int c = 0; c < HC; ++c)
                    #pragma unroll
                    for (int db = 0; db < 2; ++db)
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) acc[mt][c][db][e] *= 254;
        }
        const uint16_t* a_s = A(kt % UMI_ST);
        const uint16_t* b_s = Bt(kt % UMI_ST);
        #pragma unroll
        for (int kk = 0; kk < UMI_BK / 32; ++kk) {
            uint32_t a[2][4], b[HC][4];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) um_ldsm4(a[mt], a_s + um_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
            #pragma unroll
            for (int c = 0; c < HC; ++c)
                um_ldsm4(b[c], b_s + um_at(c * UMI_BD + wn * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                #pragma unroll
                for (int c = 0; c < HC; ++c)
                    #pragma unroll
                    for (int db = 0; db < 2; ++db)
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                                     "{%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+r"(acc[mt][c][db][0]), "+r"(acc[mt][c][db][1]), "+r"(acc[mt][c][db][2]),
                                       "+r"(acc[mt][c][db][3])
                                     : "r"(a[mt][0]), "r"(a[mt][1]), "r"(a[mt][2]), "r"(a[mt][3]),
                                       "r"(b[c][db * 2]), "r"(b[c][db * 2 + 1]));
        }
    }
    const int g = lane >> 2, q = lane & 3;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= T) continue;
            const float u = unit[t];
            #pragma unroll
            for (int db = 0; db < 2; ++db) {
                const int d = d0 + wn * 16 + db * 8 + 2 * q;
                float s0 = 0.0f, s1 = 0.0f;
                #pragma unroll
                for (int c = 0; c < HC; ++c) {
                    auto r = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(R + t * D + c * N + d));
                    const float inv = inverse[t * HC + c];
                    const float2 gg = *reinterpret_cast<const float2*>(gain + c * N + d);
                    r.x = f(b(r.x * inv * (1.f + gg.x)));
                    r.y = f(b(r.y * inv * (1.f + gg.y)));
                    const float2 ws = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(code_scales + c * N + d));
                    const float p0 = float(acc[mt][c][db][rh * 2]) * u * ws.x;
                    const float p1 = float(acc[mt][c][db][rh * 2 + 1]) * u * ws.y;
                    s0 += f(b(r.x * rounded_gate(p0)));
                    s1 += f(b(r.y * rounded_gate(p1)));
                }
                s0 /= (float) HC;
                s1 /= (float) HC;
                *reinterpret_cast<__nv_bfloat162*>(mixed + t * N + d) = __floats2bfloat162_rn(s0, s1);
            }
        }
#endif
}
