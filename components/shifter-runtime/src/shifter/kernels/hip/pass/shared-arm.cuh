// Shifter: the experiment's form, an activation scale per 128 columns. row-scale/ holds the production one (row-scale/README.md).
#if SHIFTER_HIP_ROW_SCALES
#include "row-scale/shared-arm.cuh"
#else
// The shared expert's SwiGLU and down projection (SQ8 signed H512, K = 512, N = 2048) for 1..8 tokens, as extra blocks of the
// routed gate/up launch.
//
// After the routed gate/up, the launches in the chain were the shared expert's gated quantiser and its SQ8 down projection
// (dense_a8), and the routed down projection waited behind both (a chained launch waits for every block issued before it):
// about 9 us a layer with the card's memory idle. Neither depends on the routed gate, their input is the shared gate/up the
// launch before the router wrote. So kArmBlocks extra blocks, the first of the gate launch's grid, do both while the gate
// streams the experts, and the routed down is released the moment the gate ends:
//   - the shared product h = bf16(silu(gate) * up) of the bf16 gate/up rows, with the gated quantiser's arithmetic
//     (r4dchain_gated_quant: g / (1 + expf(-g)) * up, round to nearest even), taken straight into the dense A8 projection's
//     prepare_group_v (signed H512, int8 per 128 columns, one fp32 scale each) in LDS;
//   - eight waves a block, each eight weight rows (requested before the chain wait: they are constants), dp4a against the
//     codes of every token, one fp32 scale per 128 columns, the butterfly reduce-scatter and the row scale, exactly dense_a8's
//     K = 512, R = 8, MR = 8 (so each output is bit-identical to the unfused gated quantiser plus dense_a8 launches).
// Residency matters more than speed here: the gate launch is 128 blocks of eight waves at 64 routes, one wave a SIMD short of
// filling the card at the SIQ4.25 kernel's nine waves a SIMD, so extra blocks of eight waves would hold back a quarter of the
// gate's blocks until they ended. The arm is therefore kArmBlocks = 16 blocks of which only kArmWaves = 4 waves work (the other
// four leave at once, which the barriers allow: a barrier waits for the waves that are still running), each wave 32 rows in
// passes of four, the next pass's weights in flight. Tokens are rows of `gate_up` (<= 8).
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_fwht.h"
#include "prepare-v.cuh"
#include "dbg-stamp.cuh"

namespace routed_persist {

constexpr int kArmBlocks = 16, kArmWaves = 4, kArmRowsPerWave = 32, kArmPass = 4, kArmN = 2048, kArmK = 512, kArmTokens = 8;
static_assert(kArmBlocks * kArmWaves * kArmRowsPerWave == kArmN, "the extra blocks cover the shared down's rows");

struct SharedArm {
    const uint16_t* gate_up = nullptr;    // [rows][1024] bf16: the gate columns 0..511, then the up columns
    const int8_t* signs = nullptr;        // [512]: the down projection's signed-H512 signs
    const int8_t* weights = nullptr;      // [2048][512] int8
    const uint16_t* row_scale = nullptr;  // [2048] bf16
    uint16_t* out = nullptr;              // [rows][2048] bf16
    int rows = 0, pad = 0;               // the engine compares launch arguments byte by byte: no padding
};

// dense_a8::scatter_steps, verbatim: the sum over the 32 lanes of V values a lane, halving steps leaving each lane its V / 32.
template <int V, int Count, int D>
__device__ __forceinline__ void arm_scatter_steps(float (&cur)[V], int lane) {
    if constexpr (Count > 1 && D >= 1) {
        constexpr int half = Count / 2;
        const bool upper = (lane & D) != 0;
        #pragma unroll
        for (int i = 0; i < half; ++i) {
            const float send = upper ? cur[i] : cur[i + half];
            const float keep = upper ? cur[i + half] : cur[i];
            cur[i] = keep + __shfl_xor(send, D);
        }
        arm_scatter_steps<V, half, D / 2>(cur, lane);
    } else if constexpr (Count == 1 && D >= 1) {
        cur[0] += __shfl_xor(cur[0], D);
        arm_scatter_steps<V, 1, D / 2>(cur, lane);
    }
}

// r4d_fused_quant.hip's f2bf: round to nearest even.
__device__ __forceinline__ unsigned arm_f2bf(float f) {
    const unsigned u = __float_as_uint(f);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

// shifter_gdn_out_a8::prepare_group_v for one 512-column row held as bf16 pairs (xw) and sign bytes (sw): the lane holds sixteen
// consecutive columns (lane * 16 + register), the first four butterfly stages in registers, the last five on DPP.
__device__ __forceinline__ void arm_prepare_words(const unsigned (&xw)[8], const unsigned (&sw)[4], std::int8_t* codes,
                                                  float* scales, int lane) {
    const int base = lane * 16;
    float v[16];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const unsigned s = sw[w / 2] >> ((w % 2) * 16);
        v[2 * w] = __uint_as_float(xw[w] << 16) * static_cast<float>(static_cast<std::int8_t>(s));
        v[2 * w + 1] = __uint_as_float(xw[w] & 0xffff0000u) * static_cast<float>(static_cast<std::int8_t>(s >> 8));
    }
    #pragma unroll
    for (int h = 1; h < 16; h <<= 1) {
        #pragma unroll
        for (int i = 0; i < 16; ++i)
            if (!(i & h)) {
                const float a = v[i], b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
    }
    r4d_fwht_xstage<16, 1>(v, lane);
    r4d_fwht_xstage<16, 2>(v, lane);
    r4d_fwht_xstage<16, 4>(v, lane);
    r4d_fwht_xstage<16, 8>(v, lane);
    r4d_fwht_xstage<16, 16>(v, lane);
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] *= 0.04419417382415922f;
    float peak = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) peak = fmaxf(peak, fabsf(v[i]));
    peak = fmaxf(peak, r4d_xor_lane<4>(peak));
    peak = fmaxf(peak, r4d_xor_lane<2>(peak));
    peak = fmaxf(peak, r4d_xor_lane<1>(peak));
    const float scale = peak > 0.f ? peak * (1.f / 127.f) : 1.f;
    const float inverse = 1.f / scale;
    if ((lane & 7) == 0) scales[base / 128] = scale;
    unsigned word[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        unsigned packed = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float scaled = v[q * 4 + b] * inverse;
            const int code = __float2int_rn(fminf(127.f, fmaxf(-127.f, scaled)));
            packed |= (static_cast<unsigned>(code) & 0xffu) << (8 * b);
        }
        word[q] = packed;
    }
    *reinterpret_cast<uint4*>(codes + base) = make_uint4(word[0], word[1], word[2], word[3]);
}

// One token's shared product (the gated quantiser's) rotated and quantised: `gate_up_row` is [1024] bf16.
__device__ __forceinline__ void arm_prepare_swiglu(const std::uint16_t* gate_up_row, const std::int8_t* signs,
                                                   std::int8_t* codes, float* scales) {
    const int lane = threadIdx.x % 32, base = lane * 16;
    const uint4 g0 = *reinterpret_cast<const uint4*>(gate_up_row + base);
    const uint4 g1 = *reinterpret_cast<const uint4*>(gate_up_row + base + 8);
    const uint4 u0 = *reinterpret_cast<const uint4*>(gate_up_row + 512 + base);
    const uint4 u1 = *reinterpret_cast<const uint4*>(gate_up_row + 512 + base + 8);
    const uint4 sg = *reinterpret_cast<const uint4*>(signs + base);
    const unsigned gw[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    const unsigned uw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    const unsigned sw[4] = {sg.x, sg.y, sg.z, sg.w};
    unsigned xw[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float glo = __uint_as_float(gw[w] << 16), ghi = __uint_as_float(gw[w] & 0xffff0000u);
        const float ulo = __uint_as_float(uw[w] << 16), uhi = __uint_as_float(uw[w] & 0xffff0000u);
        const unsigned lo = arm_f2bf((glo / (1.0f + expf(-glo))) * ulo);
        const unsigned hi = arm_f2bf((ghi / (1.0f + expf(-ghi))) * uhi);
        xw[w] = lo | (hi << 16);
        // One pair at a time: sixteen expf chains in flight at once would need a hundred registers, and the arm is not on the
        // critical path (the routed gate's own kernel sets the launch's register count, and with it the card's occupancy).
        __builtin_amdgcn_sched_barrier(0);
    }
    arm_prepare_words(xw, sw, codes, scales, lane);
}

// Block `block` of the arm (rows 128 block .. 128 block + 127): four working waves of 32 rows each. Waits for and signals the
// chain exactly once, like every block of the launch.
template <class Chain>
__device__ __forceinline__ void shared_arm_block(const SharedArm& a, int block DBG_PARAM_REQ) {
    typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    if (wave >= kArmWaves) return;
    DBG_BEGIN
    __shared__ __attribute__((aligned(16))) std::int8_t s_codes[kArmTokens][kArmK];
    __shared__ float s_scales[kArmTokens][kArmK / 128];
    const std::size_t row0 = static_cast<std::size_t>(block * kArmWaves + wave) * kArmRowsPerWave;
    constexpr int kPasses = kArmRowsPerWave / kArmPass;
    // A pass's four weight rows, and the scale of the row this lane ends up holding (row lane / 8 of the pass):
    // constants of the model, so the first pass is requested before the wait.
    u32x4 cur[kArmPass], nxt[kArmPass];
    float cur_scale, nxt_scale;
    const auto load = [&](u32x4 (&dst)[kArmPass], float& scale, int pass) {
        #pragma unroll
        for (int r = 0; r < kArmPass; ++r)
            dst[r] = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(
                a.weights + (row0 + pass * kArmPass + r) * kArmK) + lane);
        scale = __uint_as_float(static_cast<unsigned>(a.row_scale[row0 + pass * kArmPass + (lane >> 3)]) << 16);
    };
    load(cur, cur_scale, 0);
    if constexpr (Chain::on) r4d_chain_wait();
    DBG_WAITED
    for (int m = wave; m < a.rows; m += kArmWaves)
        arm_prepare_swiglu(a.gate_up + static_cast<std::size_t>(m) * 1024, a.signs, s_codes[m], s_scales[m]);
    __syncthreads();
    #pragma unroll 1
    for (int pass = 0; pass < kPasses; ++pass) {
        if (pass + 1 < kPasses) load(nxt, nxt_scale, pass + 1);
        float acc[kArmPass * kArmTokens];
        #pragma unroll
        for (int i = 0; i < kArmPass * kArmTokens; ++i) acc[i] = 0.f;
        #pragma unroll
        for (int m = 0; m < kArmTokens; ++m) {
            asm volatile("" ::: "memory");
            const u32x4 act = *reinterpret_cast<const u32x4*>(&s_codes[m][lane * 16]);
            const float scale = s_scales[m][lane >> 3];
            #pragma unroll
            for (int r = 0; r < kArmPass; ++r) {
                int p = __dp4a(static_cast<int>(cur[r].x), static_cast<int>(act.x), 0);
                p = __dp4a(static_cast<int>(cur[r].y), static_cast<int>(act.y), p);
                p = __dp4a(static_cast<int>(cur[r].z), static_cast<int>(act.z), p);
                p = __dp4a(static_cast<int>(cur[r].w), static_cast<int>(act.w), p);
                acc[r * kArmTokens + m] = fmaf(static_cast<float>(p), scale, acc[r * kArmTokens + m]);
            }
        }
        arm_scatter_steps<kArmPass * kArmTokens, kArmPass * kArmTokens, 16>(acc, lane);
        // One value a lane after the reduce-scatter: value index lane = row (lane >> 3) of the pass, token lane & 7.
        const int m = lane & 7;
        if (m < a.rows)
            a.out[static_cast<std::size_t>(m) * kArmN + row0 + pass * kArmPass + (lane >> 3)] =
                __bfloat16_as_ushort(__float2bfloat16(acc[0] * cur_scale));
        #pragma unroll
        for (int r = 0; r < kArmPass; ++r) cur[r] = nxt[r];
        cur_scale = nxt_scale;
    }
    if constexpr (Chain::on) r4d_chain_done();
    DBG_END(0, 4, block)
}

}  // namespace routed_persist
#endif  // SHIFTER_HIP_ROW_SCALES
