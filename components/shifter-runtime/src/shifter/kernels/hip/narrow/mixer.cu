// Copyright 2026 Deadcode and the radiance contributors. Licensed under the Apache License, Version 2.0.
// From Radiance 2.13.0 (libr4d), modified for Shifter: SQ8 mixing matrices with the signed H512, constants read before the wait on the launch in front, rows not unrolled.
//
// The hyper-connection of a window of one to eight rows in two launches: the residual write of the block before, and the read.
//
//     h[s] += bf16(2 bf16(sigmoid(g[s] / 4)) * y)                     the write
//     N   = bf16(h * rsqrt(mean(h^2) + eps) * (1 + w))               one scale a stream
//     d   = bf16(silu(W_down @ N / 4))                             kernel A: 64 blocks, a 512-column group by 64 rows each
//     g   = bf16(W_inject @ N)                                     kernel A
//     x   = bf16(mean_s(bf16(sigmoid(W_up @ d))[s] * N[s]))        kernel B: 64 blocks of 32 channels
//
// The rows share every weight read. A row's value does not depend on the number of rows in the launch.
#include "shifter/kernels/hip/common/wait_limit.cuh"
#include "shifter/kernels/hip/narrow/narrow.h"
#include "shifter/kernels/hip/narrow/wave.cuh"

namespace shifter_native::ops::narrow {
namespace {

constexpr int kThreads = 256, kHC = 4, kN = 2048, kLR = 256, kHN = kHC * kN;

__device__ __forceinline__ float sigmoidf_(float v) { return 1.0f / (1.0f + __expf(-v)); }
__device__ __forceinline__ float siluf_(float v) { return v * sigmoidf_(v); }
__device__ __forceinline__ float nbf(float v) { return bf2f(f2bf(v)); }

struct HcArgs {
    const unsigned short* h;
    const float* w;
    const int8_t* dcodes;
    const unsigned short* dscale;
    const int8_t* dsigns;
    const int8_t* icodes;
    const unsigned short* iscale;
    const int8_t* isigns;
    const int8_t* ucodes;
    const unsigned short* uscale;
    float* partial;            // [16][rows][256] sums of W_down, then [16][rows][4] of W_inject
    float* scale;              // [rows][4]
    unsigned short* inj;
    unsigned short* x;
    unsigned int* sync;
    int rows;
    float eps;
};

// B blocks hold here until every A block has published its sums and scales. The last of them puts the counters back.
__device__ __forceinline__ void hc_role_wait(unsigned int* __restrict__ sync, unsigned na,
                                             unsigned nb_all) {
    if (threadIdx.x == 0) {
        common::WaitLimit limit;
        while (__hip_atomic_load(&sync[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < na) {
            __builtin_amdgcn_s_sleep(1);
            if (limit.over(50000000ull)) __builtin_trap();
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (__hip_atomic_fetch_add(&sync[2], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u ==
            nb_all) {
            __hip_atomic_store(&sync[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&sync[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&sync[2], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

typedef short hc_s16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float hc_dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(hc_s16x2, a), __builtin_bit_cast(hc_s16x2, b), c, false);
}
// Four int8 codes of a word as two bf16 pairs (every int8 is exact in bf16).
__device__ __forceinline__ void hc_i8_pairs(uint32_t w, uint32_t& p0, uint32_t& p1) {
    const uint32_t f0 = __float_as_uint((float)((int32_t)(w << 24) >> 24));
    const uint32_t f1 = __float_as_uint((float)((int32_t)(w << 16) >> 24));
    const uint32_t f2 = __float_as_uint((float)((int32_t)(w << 8) >> 24));
    const uint32_t f3 = __float_as_uint((float)((int32_t)w >> 24));
    p0 = __builtin_amdgcn_perm(f1, f0, 0x07060302u);
    p1 = __builtin_amdgcn_perm(f3, f2, 0x07060302u);
}
// Shifter's signed_h512_warp after the signs, with DPP in place of the LDS crossbar (same pairs, same order).
__device__ __forceinline__ void hc_h512(float (&v)[16], int lane) {
#define HC_STAGE(S)                                                                       \
    {                                                                                     \
        const float sg_ = (lane & (S)) ? -1.0f : 1.0f;                                    \
        _Pragma("unroll") for (int i = 0; i < 16; ++i) v[i] = fmaf(v[i], sg_, r4d_xor_lane<S>(v[i])); \
    }
    HC_STAGE(1) HC_STAGE(2) HC_STAGE(4) HC_STAGE(8) HC_STAGE(16)
#undef HC_STAGE
#pragma unroll
    for (int stride = 1; stride < 16; stride *= 2) {
#pragma unroll
        for (int i = 0; i < 16; ++i)
            if (!(i & stride)) { const float a = v[i], b = v[i + stride]; v[i] = a + b; v[i + stride] = a - b; }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] *= 0.04419417382415922f;
}
// The V per-lane values summed over the lanes (W = 32 or 16): at each distance 1, 2, 4, .. every value is added to
// its partner's, then each lane keeps the half its bit selects. Lane l ends with the sum of value bitrev(l) (over
// log2 V bits); the lanes above V hold copies.
template <int Count, int D, int W, int V>
__device__ __forceinline__ void hc_rs(float (&a)[V], int lane) {
    if constexpr (D < W) {
#pragma unroll
        for (int i = 0; i < Count; ++i) a[i] = a[i] + r4d_xor_lane<D>(a[i]);
        if constexpr (Count > 1) {
            constexpr int half = Count / 2;
            const bool up = (lane & D) != 0;
#pragma unroll
            for (int i = 0; i < half; ++i) a[i] = r4d_pick(up, a[i + half], a[i]);   // by value: an array lvalue here is an indexed scratch read
            hc_rs<half, D * 2, W, V>(a, lane);
        } else {
            hc_rs<1, D * 2, W, V>(a, lane);
        }
    }
}
template <int V>
__device__ __forceinline__ int hc_bitrev(int lane) {
    int r = 0;
#pragma unroll
    for (int k = 0; k < (V == 2 ? 1 : V == 4 ? 2 : 3); ++k) r |= ((lane >> k) & 1) << ((V == 2 ? 1 : V == 4 ? 2 : 3) - 1 - k);
    return r;
}

template <int MR>
struct HcMulti {
    static constexpr int kGroups = 1, KS = 16 / kGroups, RPW = 8 / kGroups, RPB = 8 * RPW, NRB = kLR / RPB, NA = KS * NRB, NB = kN / 32;
    static constexpr int kSmemBytes = (kGroups * MR * 1024) > (MR * 768) ? (kGroups * MR * 1024) : (MR * 768);
    static_assert(NA == 64 && NB == 64, "one block a CU for each role");

    // Roles are the block index: A blocks come first in a grid, which the hardware starts in order, so every A block
    // is resident before a B block waits on them (and an A block waits on nothing but the launch in front).
    static __device__ __forceinline__ void a_role(const HcArgs& p, const ChainToken& chain, unsigned tk, unsigned short* smem) {
        unsigned short (*s_rot)[MR][512] = reinterpret_cast<unsigned short (*)[MR][512]>(smem);
        const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
        const unsigned ks = tk / NRB, rb = tk % NRB;
        const unsigned g0 = ks * kGroups, c = g0 / 4;
        const int rows = (int)p.rows;
        const bool tok = wave < rows;
        const bool inj_blk = p.icodes != nullptr && p.inj != nullptr && rb < (unsigned)kHC;
        float* const dpart = p.partial;
        float* const ipart = dpart + (size_t)KS * rows * kLR;

        // The constants of the model, before the wait on the launch in front: the weight strips (the big ones first),
        // the norm weights and signs; the strips go to exact bf16 pairs while the wait runs.
        uint4 wq[kGroups][RPW], wi[kGroups];
#pragma unroll
        for (int jj = 0; jj < kGroups; ++jj)
#pragma unroll
            for (int s2 = 0; s2 < RPW; ++s2)
                wq[jj][s2] = *(const uint4*)(p.dcodes + (long)(rb * RPB + wave * RPW + s2) * kHN + (long)(g0 + jj) * 512 + lane * 16);
#pragma unroll
        for (int jj = 0; jj < kGroups; ++jj) {
            wi[jj] = make_uint4(0u, 0u, 0u, 0u);
            if (inj_blk) wi[jj] = *(const uint4*)(p.icodes + (long)rb * kHN + (long)(g0 + jj) * 512 + lane * 16);
        }
        float wv[kGroups][16];
        int sgn[kGroups][16];
        uint4 du[kGroups], iu[kGroups];
#pragma unroll
        for (int jj = 0; jj < kGroups; ++jj) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                wv[jj][i] = p.w[(long)(g0 + jj) * 512 + i * 32 + lane];
                sgn[jj][i] = (int)p.dsigns[(long)(g0 + jj) * 512 + i * 32 + lane];
            }
            du[jj] = *(const uint4*)(p.dsigns + (long)(g0 + jj) * 512 + lane * 16);
            iu[jj] = inj_blk ? *(const uint4*)(p.isigns + (long)(g0 + jj) * 512 + lane * 16) : du[jj];
        }
        uint32_t wp[kGroups][RPW][8];
#pragma unroll
        for (int jj = 0; jj < kGroups; ++jj)
#pragma unroll
            for (int s2 = 0; s2 < RPW; ++s2) {
                hc_i8_pairs(wq[jj][s2].x, wp[jj][s2][0], wp[jj][s2][1]);
                hc_i8_pairs(wq[jj][s2].y, wp[jj][s2][2], wp[jj][s2][3]);
                hc_i8_pairs(wq[jj][s2].z, wp[jj][s2][4], wp[jj][s2][5]);
                hc_i8_pairs(wq[jj][s2].w, wp[jj][s2][6], wp[jj][s2][7]);
            }
        bool same = true;
#pragma unroll
        for (int jj = 0; jj < kGroups; ++jj)
            same = same && du[jj].x == iu[jj].x && du[jj].y == iu[jj].y && du[jj].z == iu[jj].z && du[jj].w == iu[jj].w;
        same = __all(same);   // the whole wave compares the same 512 signs; the block agrees
        link_wait(chain);

        // This wave's row: the stream (64 values a lane) for the norm, the block's groups for N.
        const unsigned short* const hp = p.h + (long)(tok ? wave : 0) * kHN + (long)c * kN;
        uint4 hn[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) hn[j] = *(const uint4*)(hp + (j * 32 + lane) * 8);
        unsigned short gv[kGroups][16];
#pragma unroll
        for (int jj = 0; jj < kGroups; ++jj)
#pragma unroll
            for (int i = 0; i < 16; ++i) gv[jj][i] = *(hp + (long)((g0 + jj) & 3) * 512 + i * 32 + lane);
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t u[4] = {hn[j].x, hn[j].y, hn[j].z, hn[j].w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float lo = __uint_as_float(u[e] << 16), hi = __uint_as_float(u[e] & 0xffff0000u);
                ss = fmaf(lo, lo, ss);
                ss = fmaf(hi, hi, ss);
            }
        }
        ss = r4d_wave_sum(ss);
        const float sc = __frsqrt_rn(ss / (float)kN + p.eps);
        if (tok && lane == 0 && rb == 0 && (g0 & 3) == 0 && p.scale) p.scale[(long)wave * kHC + c] = sc;
        float nv[kGroups][16];
#pragma unroll
        for (int jj = 0; jj < kGroups; ++jj)
#pragma unroll
            for (int i = 0; i < 16; ++i) nv[jj][i] = bf2f(f2bf(bf2f(gv[jj][i]) * sc * (1.f + wv[jj][i])));

        // The inject row's own rotation first, where its signs differ from the down signs (not in the checkpoint).
        if (inj_blk && !same) {
#pragma unroll
            for (int jj = 0; jj < kGroups; ++jj) {
                float v[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) v[i] = nv[jj][i] * (float)p.isigns[(long)(g0 + jj) * 512 + i * 32 + lane];
                hc_h512(v, lane);
                if (tok)
#pragma unroll
                    for (int i = 0; i < 16; ++i) s_rot[jj][wave][i * 32 + lane] = f2bf(v[i]);
            }
            __syncthreads();
            if (tok) hc_inject_dot(p, ipart, s_rot, wi, ks, rb, rows, wave, lane);
            __syncthreads();
        }
        // The down rotation.
#pragma unroll
        for (int jj = 0; jj < kGroups; ++jj) {
            float v[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = nv[jj][i] * (float)sgn[jj][i];
            hc_h512(v, lane);
            if (tok)
#pragma unroll
                for (int i = 0; i < 16; ++i) s_rot[jj][wave][i * 32 + lane] = f2bf(v[i]);
        }
        __syncthreads();
        if (inj_blk && same && tok) hc_inject_dot(p, ipart, s_rot, wi, ks, rb, rows, wave, lane);

        // Every row's rotated groups against the wave's rows. A real loop: unrolled eight times, the kernel's code (34 KB) is larger
        // than the instruction cache two compute units share, and its waves wait for instructions from the card's memory.
#pragma unroll 1
        for (int m = 0; m < rows; ++m) {
            float a[RPW];
#pragma unroll
            for (int s2 = 0; s2 < RPW; ++s2) a[s2] = 0.0f;
#pragma unroll
            for (int jj = 0; jj < kGroups; ++jj) {
                const uint4 n0 = *(const uint4*)&s_rot[jj][m][lane * 16];
                const uint4 n1 = *(const uint4*)&s_rot[jj][m][lane * 16 + 8];
                const uint32_t np[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
#pragma unroll
                for (int pp = 0; pp < 8; ++pp)
#pragma unroll
                    for (int s2 = 0; s2 < RPW; ++s2) a[s2] = hc_dot2(wp[jj][s2][pp], np[pp], a[s2]);
            }
            hc_rs<RPW, 1, 32, RPW>(a, lane);
            if (lane < RPW) dpart[((size_t)ks * rows + m) * kLR + rb * RPB + wave * RPW + hc_bitrev<RPW>(lane)] = a[0];
        }
    }

    // The inject row (this block's rb) against token `wave`'s rotated groups: one value, the wave's sum.
    static __device__ __forceinline__ void hc_inject_dot(const HcArgs& p, float* ipart, unsigned short (*s_rot)[MR][512],
                                                         const uint4 (&wi)[kGroups], unsigned ks, unsigned rb, int rows,
                                                         int wave, int lane) {
        float a = 0.0f;
#pragma unroll
        for (int jj = 0; jj < kGroups; ++jj) {
            uint32_t wp[8];
            hc_i8_pairs(wi[jj].x, wp[0], wp[1]);
            hc_i8_pairs(wi[jj].y, wp[2], wp[3]);
            hc_i8_pairs(wi[jj].z, wp[4], wp[5]);
            hc_i8_pairs(wi[jj].w, wp[6], wp[7]);
            const uint4 n0 = *(const uint4*)&s_rot[jj][wave][lane * 16];
            const uint4 n1 = *(const uint4*)&s_rot[jj][wave][lane * 16 + 8];
            const uint32_t np[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
#pragma unroll
            for (int pp = 0; pp < 8; ++pp) a = hc_dot2(wp[pp], np[pp], a);
        }
        a = r4d_wave_sum(a);
        if (lane == 0) ipart[((size_t)ks * rows + wave) * kHC + rb] = a;
    }

    static __device__ __forceinline__ void b_role(const HcArgs& p, const ChainToken& chain, unsigned b, unsigned short* smem) {
        unsigned short (*s_d)[256] = reinterpret_cast<unsigned short (*)[256]>(smem);
        unsigned short (*s_u)[128] = reinterpret_cast<unsigned short (*)[128]>(smem + MR * 256);
        const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
        const int rows = (int)p.rows;
        const long i0 = (long)b * 32;
        const float* const dpart = p.partial;
        const float* const ipart = dpart + (size_t)KS * rows * kLR;

        // The constants, before the wait on the launch in front: this lane's W_up strips (half-wave h: rows
        // w*16 + h*8 + s2; lane&15: 16 of the 256 codes), the owner's row scale, the row scales of d, the norm weights.
        const int half = lane >> 4, k16 = lane & 15;
        uint4 wq[8];
#pragma unroll
        for (int s2 = 0; s2 < 8; ++s2) {
            const int rr = wave * 16 + half * 8 + s2;
            const long j = (long)(rr >> 5) * kN + i0 + (rr & 31);
            wq[s2] = *(const uint4*)(p.ucodes + j * kLR + k16 * 16);
        }
        const int own = hc_bitrev<8>(lane & 7);
        const int orr = wave * 16 + half * 8 + own;
        const float uscl = bf2f(p.uscale[(long)(orr >> 5) * kN + i0 + (orr & 31)]);
        const int em = tid >> 5, ei = tid & 31;     // epilogue: token, channel
        float wv[kHC];
#pragma unroll
        for (int c = 0; c < kHC; ++c) wv[c] = p.w[(long)c * kN + i0 + ei];
        const int k4 = (tid & 63) * 4;
        float ds[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) ds[e] = bf2f(p.dscale[k4 + e]);
        link_wait(chain);
        float hv[kHC];
#pragma unroll
        for (int c = 0; c < kHC; ++c) hv[c] = bf2f(p.h[(long)(em < rows ? em : 0) * kHN + (long)c * kN + i0 + ei]);
        uint32_t wp[8][8];
#pragma unroll
        for (int s2 = 0; s2 < 8; ++s2) {
            hc_i8_pairs(wq[s2].x, wp[s2][0], wp[s2][1]);
            hc_i8_pairs(wq[s2].y, wp[s2][2], wp[s2][3]);
            hc_i8_pairs(wq[s2].z, wp[s2][4], wp[s2][5]);
            hc_i8_pairs(wq[s2].w, wp[s2][6], wp[s2][7]);
        }
        hc_role_wait(p.sync, NA, NB);

        // d of every row: the K-split partials added in order, the row scale, the SiLU, to bf16.
        for (int m = tid >> 6; m < rows; m += 4) {
            float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                const float4 v = *(const float4*)(dpart + ((size_t)ks * rows + m) * kLR + k4);
                a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
            }
            const uint32_t d0 = f2bf(siluf_(a.x * ds[0] * 0.25f)), d1 = f2bf(siluf_(a.y * ds[1] * 0.25f));
            const uint32_t d2 = f2bf(siluf_(a.z * ds[2] * 0.25f)), d3 = f2bf(siluf_(a.w * ds[3] * 0.25f));
            *(uint2*)&s_d[m][k4] = make_uint2(d0 | (d1 << 16), d2 | (d3 << 16));
        }
        // The inject gains of row b (blocks 0 .. rows-1, one row each).
        if (p.inj != nullptr && p.icodes != nullptr && (int)b < rows && tid < kHC) {
            float a = 0.0f;
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) a += ipart[((size_t)ks * rows + b) * kHC + tid];
            p.inj[(long)b * kHC + tid] = f2bf_even(a * bf2f(p.iscale[tid]));
        }
        float scl[kHC];
#pragma unroll
        for (int c = 0; c < kHC; ++c) scl[c] = p.scale[(long)(em < rows ? em : 0) * kHC + c];
        __syncthreads();

        // W_up rows against d.
#pragma unroll 1
        for (int m = 0; m < rows; ++m) {
            const uint4 n0 = *(const uint4*)&s_d[m][k16 * 16];
            const uint4 n1 = *(const uint4*)&s_d[m][k16 * 16 + 8];
            const uint32_t np[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
            float a[8];
#pragma unroll
            for (int s2 = 0; s2 < 8; ++s2) a[s2] = 0.0f;
#pragma unroll
            for (int pp = 0; pp < 8; ++pp)
#pragma unroll
                for (int s2 = 0; s2 < 8; ++s2) a[s2] = hc_dot2(wp[s2][pp], np[pp], a[s2]);
            hc_rs<8, 1, 16, 8>(a, lane);
            if ((lane & 15) < 8) s_u[m][orr] = (unsigned short)f2bf(sigmoidf_(a[0] * uscl));
        }
        __syncthreads();

        // The stream mean of the gains times the normalised input.
        if (em < rows) {
            float a = 0.0f;
#pragma unroll
            for (int c = 0; c < kHC; ++c) {
                const float npre = nbf(hv[c] * scl[c] * (1.f + wv[c]));
                a += bf2f(s_u[em][c * 32 + ei]) * npre;
            }
            a *= 0.25f;
            p.x[(long)em * kN + i0 + ei] = f2bf(a);
        }
    }
};


template <int MR>
__global__ __launch_bounds__(kThreads) void mixer_read(HcArgs p, ChainToken chain) {
    using T = HcMulti<MR>;
    __shared__ __attribute__((aligned(16))) unsigned short smem[T::kSmemBytes / 2];
    const unsigned bx = blockIdx.x;
    if (bx < T::NA) {
        T::a_role(p, chain, bx, smem);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) __hip_atomic_fetch_add(&p.sync[1], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        T::b_role(p, chain, bx - T::NA, smem);
    }
    chain_signal(chain);
}

__global__ __launch_bounds__(32) void residual_write(const unsigned short* y, const unsigned short* gates, unsigned short* residual,
                                                     ChainToken chain) {
    link_wait(chain);
    const int row = blockIdx.y, col = (blockIdx.x * 32 + threadIdx.x) * 8;
    const int4 word = *reinterpret_cast<const int4*>(y + (long)row * kN + col);
    add_gated_word(gates + row * kHC, residual + (long)row * kHN + col, kN, kHC, word);
    chain_signal(chain);
}

} // namespace

hipError_t write_residual(const void* value, const void* gates, void* residual, int rows, hipStream_t stream) {
    return pdl::launch_dependent({dim3(kN / 256, rows), 32, 0, stream}, residual_write, static_cast<const unsigned short*>(value),
                                 static_cast<const unsigned short*>(gates), static_cast<unsigned short*>(residual));
}

hipError_t read_mixer(const PackedHcRead& a, MixerScratch scratch, int rows, hipStream_t stream) {
    if (rows < 1 || rows > kRows) return hipErrorInvalidValue;
    const auto codes = [](const PackedRows& w) { return reinterpret_cast<const int8_t*>(w.codes); };
    const auto scales = [](const PackedRows& w) { return reinterpret_cast<const unsigned short*>(w.scales); };
    const auto signs = [](const PackedRows& w) { return reinterpret_cast<const int8_t*>(w.signs); };
    const HcArgs args{static_cast<const unsigned short*>(a.residual), a.norm, codes(a.down), scales(a.down), signs(a.down),
        a.injection ? codes(a.inject) : nullptr, scales(a.inject), signs(a.inject), codes(a.up), scales(a.up),
        scratch.partial, scratch.scale, static_cast<unsigned short*>(a.injection), static_cast<unsigned short*>(a.output),
        scratch.counters, rows, a.epsilon};
    const pdl::LaunchConfig launch{dim3(128), kThreads, 0, stream};
    return rows <= 2 ? pdl::launch_dependent(launch, mixer_read<2>, args)
         : rows <= 4 ? pdl::launch_dependent(launch, mixer_read<4>, args) : pdl::launch_dependent(launch, mixer_read<8>, args);
}

} // namespace shifter_native::ops::narrow
