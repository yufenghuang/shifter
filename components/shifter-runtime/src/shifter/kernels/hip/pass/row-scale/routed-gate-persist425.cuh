// Routed gate/up for SIQ4.25 at 2..15 tokens (16..120 routes): int8 prepared activations, a persistent grid.
//
// The generic launch (routed_gate_a16 / routed_gate_a8_octet: a block per four rows and route, 4-byte loads a lane, a
// separate rotation launch in front and a gated quantiser plus a second rotation behind) takes 150 us at 64 routes for
// 71 MB. Here the structure is routed-gate-persist.cuh's: a block is eight waves that serve one route and 1/Bpr of its
// row tiles, the two codebooks go to LDS once before the chain wait (they are constants), the block prepares its token's
// row into LDS itself (signed H512, INT8 under one scale a row, row-int8.cuh), and the last block of a route to
// arrive rotates the route's 512 SwiGLU products with the down projection's signs, so the down reads prepared rows.
//
//   weights  : the payload as fitted (no relayout): a row is 1024 bytes of 16-bit fields, one a quad of four columns
//              (low byte the first book's pair, high byte the second book's pair's low 8 bits), and 64 bytes of group
//              bits (bit quad % 8 of byte quad / 8 is the ninth bit of the second book's index)
//   lanes    : a wave reads one row as two coalesced 512 B loads (lane l takes 16 bytes: quads 8l..8l+7, then quads
//              256+8l..256+8l+7, i.e. columns 32l.. and 1024+32l..), plus the one byte of group bits of each: 34 bytes
//              a lane a row, 16 rows a tile, so a tile of 16 rows is 8 gate rows (8T..8T+7) and the 8 up rows (512+8T..)
//   dot      : per quad two LDS gathers build the four int8 weights, one dp4a against the lane's activation word
//              (all of a row's in one INT32 sum. Changed for Shifter: the experiment had a scale per 128 columns and FP32 sums)
//   output   : Fuse = false: bf16 [route][1024] planes (gate rows 0..511, up rows 512..1023), the generic layout
//              Fuse = true : rotated SwiGLU products [route][512], as routed-gate-persist.cuh
//
// The expert is found and the first rows' weights are requested BEFORE the token row is prepared (the weights depend on the
// expert alone), so the stream is under way while four waves rotate and quantise the activation.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include "r4d_chain.h"
#include "r4d_common.h"
#include "prepare-v.cuh"
#include "routed-gate-persist.cuh"
#include "shifter_quant/hip/hadamard.cuh"

namespace routed_persist {
namespace row_scale {}
using namespace row_scale;
namespace row_scale {
using v4u = unsigned __attribute__((ext_vector_type(4)));

struct Row425 { v4u lo, hi; unsigned top0, top1; };
#ifndef GATE425_D16
#define GATE425_D16 1
#endif
typedef short short2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ Row425 load_row425(const uint8_t* code_row, const uint8_t* group_row, int lane) {
    Row425 r;
    const v4u* c = reinterpret_cast<const v4u*>(code_row) + lane;
    r.lo = __builtin_nontemporal_load(c);
    r.hi = __builtin_nontemporal_load(c + 32);
    r.top0 = __builtin_nontemporal_load(group_row + lane);
    r.top1 = __builtin_nontemporal_load(group_row + 32 + lane);
    return r;
}

// Eight quads of one row against the lane's eight activation words.
__device__ __forceinline__ int dot_quads425(const v4u v, unsigned top, const unsigned (&act)[8],
                                            const unsigned short* first, const unsigned short* second) {
    int acc = 0;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        const unsigned word = v[q >> 1];
        const unsigned field = (q & 1) ? word >> 16 : word & 0xffffu;
#if GATE425_D16
        // Two 16-bit LDS loads into the halves of one register (ds_load_u16 and ds_load_u16_d16_hi): no combining instruction.
        const short low = static_cast<short>(first[field & 255u]);
        const short high = static_cast<short>(second[((field >> 8) & 255u) | (((top >> q) & 1u) << 8)]);
        const short2_t pair = {low, high};
        acc = __dp4a(__builtin_bit_cast(int, pair), static_cast<int>(act[q]), acc);
#else
        const unsigned low = first[field & 255u];
        const unsigned high = second[((field >> 8) & 255u) | (((top >> q) & 1u) << 8)];
        acc = __dp4a(static_cast<int>(low | (high << 16)), static_cast<int>(act[q]), acc);
#endif
    }
    return acc;
}

#ifndef GATE425_BATCH
#define GATE425_BATCH 4
#endif
constexpr int kBatch425 = GATE425_BATCH;

template <class Chain, int Bpr, bool Fuse, bool Shared = false>
__global__ __launch_bounds__(256) void gate_siq425(
    const Bf* __restrict__ input, const int8_t* __restrict__ gate_signs, const uint8_t* const* codes,
    const uint8_t* const* groups, const Bf* const* scales, const int8_t* book0, const int8_t* book1,
    const int* sorted, const int* offsets, Bf* output, int routes, int topk, const int8_t* signs,
    SharedArm arm DBG_PARAM, R4dTail) {
    DBG_BEGIN
    constexpr int kOut = Fuse ? kRows / 2 : kRows;
    constexpr int tiles_per_block = kTiles / Bpr, tiles_per_wave = tiles_per_block / 8;
    constexpr int kBatches = kTileRows / kBatch425, kSteps = tiles_per_wave * kBatches;
    static_assert(kTiles % Bpr == 0 && tiles_per_block % 8 == 0 && tiles_per_wave >= 1, "tiles divide over the waves");
    // The first kArmBlocks blocks of a launch with the shared expert (shared-arm.cuh) are its SwiGLU and down projection.
    if constexpr (Shared) {
        if (blockIdx.x < kArmBlocks) {
            shared_arm_block<Chain>(arm, blockIdx.x DBG_FWD);
            return;
        }
    }
    constexpr int kLead = Shared ? kArmBlocks : 0;
    __shared__ alignas(16) unsigned short book[768];      // the first book's 256 pairs, then the second's 512
    __shared__ alignas(16) int8_t s_act[kWidth];
    __shared__ float s_act_scale[1], s_peaks[1][kWidth / 512];
    __shared__ int s_expert;
    // Constants of the model: staged before the wait on the launch in front.
    for (int i = threadIdx.x; i < 384; i += 256)
        reinterpret_cast<unsigned*>(book)[i] = i < 128 ? reinterpret_cast<const unsigned*>(book0)[i]
                                                       : reinterpret_cast<const unsigned*>(book1)[i - 128];
    if (threadIdx.x == 0) s_expert = -1;
    if constexpr (Chain::on) r4d_chain_wait();
    DBG_WAITED
    __syncthreads();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int route = (blockIdx.x - kLead) / Bpr, part = (blockIdx.x - kLead) % Bpr;
    // The expert in one round of loads (thread t tests offsets[t] <= route < offsets[t + 1]).
    {
        const int lo = offsets[threadIdx.x], hi = offsets[threadIdx.x + 1];
        if (lo <= route && route < hi) s_expert = threadIdx.x;
    }
    const int slot = sorted[route], total = offsets[kExperts];
    __syncthreads();
    const int expert = s_expert;
    const bool live = slot >= 0 && slot < routes && route < total && expert >= 0;
    const int first_tile = part * tiles_per_block + wave * tiles_per_wave;
    if (!live) {
        if constexpr (Fuse) {
            if (lane < 8)
                for (int t = 0; t < tiles_per_wave; ++t)
                    output[route * kOut + (first_tile + t) * 8 + lane] = __float2bfloat16_rn(0.f);
        } else if (lane < kTileRows) {
            for (int t = 0; t < tiles_per_wave; ++t) {
                const int j = lane;
                output[route * kRows + (first_tile + t) * 8 + (j & 7) + (j >> 3) * (kRows / 2)] = __float2bfloat16_rn(0.f);
            }
        }
    } else {
        const uint8_t* code_plane = codes[expert];
        const uint8_t* group_plane = groups[expert];
        const Bf* row_scale = scales[expert];
        // Row r of a tile: gate rows first, then the up rows.
        const auto row_of = [](int tile, int r) { return r < 8 ? tile * 8 + r : kRows / 2 + tile * 8 + (r - 8); };
        const auto issue = [&](int step, Row425 (&buffer)[kBatch425]) {
            const int tile = first_tile + step / kBatches, base = (step % kBatches) * kBatch425;
            #pragma unroll
            for (int i = 0; i < kBatch425; ++i) {
                const int row = row_of(tile, base + i);
                buffer[i] = load_row425(code_plane + static_cast<size_t>(row) * 1024,
                                        group_plane + static_cast<size_t>(row) * 64, lane);
            }
        };
        Row425 buffer[2][kBatch425];
        issue(0, buffer[0]);
        // This block's token row, rotated and quantised into LDS by four waves (block-uniform branch).
        shifter_gdn_out_a8::prepare_row<kWidth>(reinterpret_cast<const uint16_t*>(input + static_cast<size_t>(slot / topk) * kWidth),
                                                   gate_signs, s_act, s_act_scale, s_peaks[0], wave, true);
        __syncthreads();
        // The lane's 64 columns of the activation (two runs of 32).
        unsigned act0[8], act1[8];
        {
            const uint4* a0 = reinterpret_cast<const uint4*>(s_act + 32 * lane);
            const uint4* a1 = reinterpret_cast<const uint4*>(s_act + 1024 + 32 * lane);
            const uint4 p = a0[0], q = a0[1], r = a1[0], s = a1[1];
            act0[0] = p.x; act0[1] = p.y; act0[2] = p.z; act0[3] = p.w; act0[4] = q.x; act0[5] = q.y; act0[6] = q.z; act0[7] = q.w;
            act1[0] = r.x; act1[1] = r.y; act1[2] = r.z; act1[3] = r.w; act1[4] = s.x; act1[5] = s.y; act1[6] = s.z; act1[7] = s.w;
        }
        const float act_scale = s_act_scale[0];
        const unsigned short* first = book;
        const unsigned short* second = book + 256;
        #pragma unroll 1
        for (int t = 0; t < tiles_per_wave; ++t) {
            const int tile = first_tile + t;
            // The row scale of the row this lane ends up holding: requested with the tile's first batch, not behind its sums.
            const int final_j = red16_row(lane);
            const float final_scale = lane < kTileRows
                ? __bfloat162float(row_scale[tile * 8 + (final_j & 7) + (final_j >> 3) * (kRows / 2)]) : 0.f;
            int sum[16] = {};
            #pragma unroll
            for (int b = 0; b < kBatches; ++b) {
                const int step = t * kBatches + b;
                // The next batch is requested before this one is consumed.
                if (b + 1 < kBatches || t + 1 < tiles_per_wave) issue(step + 1, buffer[(b + 1) & 1]);
                #pragma unroll
                for (int i = 0; i < kBatch425; ++i) {
                    // The row's words are taken here and not before: hoisted, the field arithmetic of 16 rows needs 256 registers.
                    Row425 row = buffer[b & 1][i];
                    asm volatile("" : "+v"(row.lo), "+v"(row.hi), "+v"(row.top0), "+v"(row.top1) :: "memory");
                    int& s = sum[b * kBatch425 + i];
                    s = dot_quads425(row.lo, row.top0, act0, first, second) + dot_quads425(row.hi, row.top1, act1, first, second);
                    // One row's gathers at a time: a scheduler that hoists the next rows' lookups keeps all their
                    // results live and spills.
                    asm volatile("" : "+v"(s) :: "memory");
                }
            }
            const int total = shifter_row_int8::red16_wave(sum, lane);
            if (lane < kTileRows) {
                const int j = red16_row(lane);
                const int row = tile * 8 + (j & 7) + (j >> 3) * (kRows / 2);
                const Bf value = __float2bfloat16_rn(shifter_row_int8::scaled_dot(total, act_scale, final_scale));
                if constexpr (Fuse) {
                    // red16_row maps lane bit zero to row bit three, which selects gate vs up.
                    const float other = __shfl_xor_sync(0x0000ffffu, __bfloat162float(value), 1);
                    if (!(lane & 1))
                        output[route * kOut + tile * 8 + (j & 7)] = rounded_swiglu(value, __float2bfloat16_rn(other));
                } else {
                    output[route * kRows + row] = value;
                }
            }
        }
    }
    if constexpr (Fuse) {
        // Count the block in once all its products are stored; the route's last block rotates the 512 products.
        __shared__ int last;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned before = __hip_atomic_fetch_add(&g_route_arrivals[route], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            last = before == Bpr - 1;
            if (last) __hip_atomic_store(&g_route_arrivals[route], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (last && wave == 0) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            Bf* row = output + static_cast<size_t>(route) * kOut;
            float values[16];
            shifter_native::ops::detail::signed_h512_warp<512>(
                [&](int col) { return __bfloat162float(row[col]); }, signs, values);
            #pragma unroll
            for (int i = 0; i < 16; ++i) row[i * 32 + lane] = __float2bfloat16_rn(values[i]);
        }
    }
    if constexpr (Chain::on) r4d_chain_done();
    DBG_END(0, 5, blockIdx.x)
}
// The fused gate/up in blocks of 32 waves, two routes a block (gate_siq350_wide): one block a workgroup processor.
template <class Chain>
__global__ __launch_bounds__(32 * kWideWaves) void gate_siq425_wide(
    const Bf* __restrict__ input, const int8_t* __restrict__ gate_signs, const uint8_t* const* codes,
    const uint8_t* const* groups, const Bf* const* scales, const int8_t* book0, const int8_t* book1,
    const int* sorted, const int* offsets, Bf* output, int routes, int topk, const int8_t* signs, R4dTail) {
    constexpr int kOut = kRows / 2, kRouteWaves = kWideWaves / kWideRoutes;
    constexpr int kBatches = kTileRows / kBatch425;
    __shared__ alignas(16) unsigned short book[768];      // the first book's 256 pairs, then the second's 512
    __shared__ alignas(16) int8_t s_acts[kWideRoutes][kWidth];
    __shared__ float s_act_scales[kWideRoutes], s_peaks[kWideRoutes][kWidth / 512];
    __shared__ int s_experts[kWideRoutes], s_total;
    // Constants of the model: staged before the wait on the launch in front.
    if (threadIdx.x < 384)
        reinterpret_cast<unsigned*>(book)[threadIdx.x] = threadIdx.x < 128 ? reinterpret_cast<const unsigned*>(book0)[threadIdx.x]
                                                                           : reinterpret_cast<const unsigned*>(book1)[threadIdx.x - 128];
    if (threadIdx.x < kWideRoutes) s_experts[threadIdx.x] = -1;
    if constexpr (Chain::on) r4d_chain_wait();
    __syncthreads();
    const int lane = threadIdx.x & 31, half = threadIdx.x / (32 * kRouteWaves), wave = (threadIdx.x >> 5) % kRouteWaves;
    // The experts in one round of loads (thread t tests offsets[t] <= route < offsets[t + 1]).
    const int own = threadIdx.x;
    int lo = 0, hi = 0;
    if (own < kExperts) { lo = offsets[own]; hi = offsets[own + 1]; }
    if (own == kExperts - 1) s_total = hi;
    __syncthreads();
    const int total = s_total;
    const WideShare share(blockIdx.x, gridDim.x, total);
    const int route = half ? share.second : share.first;
    const bool whole = share.first == share.second;       // the block has one route
    if (own < kExperts) {
        if (lo <= share.first && share.first < hi) s_experts[0] = own;
        if (lo <= share.second && share.second < hi) s_experts[1] = own;
    }
    const int slot = route < routes ? sorted[route] : -1;
    __syncthreads();
    const int expert = s_experts[half];
    int8_t* const s_act = s_acts[half];
    float* const s_act_scale = &s_act_scales[half];
    const bool live = slot >= 0 && slot < routes && route < total && expert >= 0;
    const int tiles_per_wave = kTiles / kRouteWaves / (whole ? 2 : 1), first_tile = (whole ? half * kRouteWaves + wave : wave) * tiles_per_wave;
    // Row r of a tile: gate rows first, then the up rows.
    const auto row_of = [](int tile, int r) { return r < 8 ? tile * 8 + r : kRows / 2 + tile * 8 + (r - 8); };
    const uint8_t* code_plane = live ? codes[expert] : nullptr;
    const uint8_t* group_plane = live ? groups[expert] : nullptr;
    const auto issue = [&](int step, Row425 (&buffer)[kBatch425]) {
        const int tile = first_tile + step / kBatches, base = (step % kBatches) * kBatch425;
        #pragma unroll
        for (int i = 0; i < kBatch425; ++i) {
            const int row = row_of(tile, base + i);
            buffer[i] = load_row425(code_plane + static_cast<size_t>(row) * 1024, group_plane + static_cast<size_t>(row) * 64, lane);
        }
    };
    Row425 buffer[2][kBatch425];
    if (live) {
        issue(0, buffer[0]);
    } else {
        if (route < routes && lane < 8)
            for (int t = 0; t < tiles_per_wave; ++t) output[route * kOut + (first_tile + t) * 8 + lane] = __float2bfloat16_rn(0.f);
    }
    // The route's token row, rotated and quantised in LDS by four of its waves.
    shifter_gdn_out_a8::prepare_row<kWidth>(reinterpret_cast<const uint16_t*>(input + static_cast<size_t>((live ? slot : 0) / topk) * kWidth),
                                                   gate_signs, s_act, s_act_scale, s_peaks[half], wave, live);
    __syncthreads();   // every wave passes every barrier, whether its route is live or not
    if (live) {
        const Bf* row_scale = scales[expert];
        // The lane's 64 columns of the activation (two runs of 32).
        unsigned act0[8], act1[8];
        {
            const uint4* a0 = reinterpret_cast<const uint4*>(s_act + 32 * lane);
            const uint4* a1 = reinterpret_cast<const uint4*>(s_act + 1024 + 32 * lane);
            const uint4 p = a0[0], q = a0[1], r = a1[0], s = a1[1];
            act0[0] = p.x; act0[1] = p.y; act0[2] = p.z; act0[3] = p.w; act0[4] = q.x; act0[5] = q.y; act0[6] = q.z; act0[7] = q.w;
            act1[0] = r.x; act1[1] = r.y; act1[2] = r.z; act1[3] = r.w; act1[4] = s.x; act1[5] = s.y; act1[6] = s.z; act1[7] = s.w;
        }
        const float act_scale = s_act_scale[0];
        const unsigned short* first = book;
        const unsigned short* second = book + 256;
        #pragma unroll 1
        for (int t = 0; t < tiles_per_wave; ++t) {
            const int tile = first_tile + t;
            // The row scale of the row this lane ends up holding: requested with the tile's first batch, not behind its sums.
            const int final_j = red16_row(lane);
            const float final_scale = lane < kTileRows
                ? __bfloat162float(row_scale[tile * 8 + (final_j & 7) + (final_j >> 3) * (kRows / 2)]) : 0.f;
            int sum[16] = {};
            #pragma unroll
            for (int b = 0; b < kBatches; ++b) {
                const int step = t * kBatches + b;
                // The next batch is requested before this one is consumed.
                if (b + 1 < kBatches || t + 1 < tiles_per_wave) issue(step + 1, buffer[(b + 1) & 1]);
                #pragma unroll
                for (int i = 0; i < kBatch425; ++i) {
                    // The row's words are taken here and not before: hoisted, the field arithmetic of 16 rows needs 256 registers.
                    Row425 row = buffer[b & 1][i];
                    asm volatile("" : "+v"(row.lo), "+v"(row.hi), "+v"(row.top0), "+v"(row.top1) :: "memory");
                    int& s = sum[b * kBatch425 + i];
                    s = dot_quads425(row.lo, row.top0, act0, first, second) + dot_quads425(row.hi, row.top1, act1, first, second);
                    // One row's gathers at a time: a scheduler that hoists the next rows' lookups keeps all their
                    // results live and spills.
                    asm volatile("" : "+v"(s) :: "memory");
                }
            }
            const int total = shifter_row_int8::red16_wave(sum, lane);
            if (lane < kTileRows) {
                const int j = red16_row(lane);
                const Bf value = __float2bfloat16_rn(shifter_row_int8::scaled_dot(total, act_scale, final_scale));
                // red16_row maps lane bit zero to row bit three, which selects gate vs up.
                const float other = r4d_xor_lane<1>(__bfloat162float(value));
                if (!(lane & 1)) output[route * kOut + tile * 8 + (j & 7)] = rounded_swiglu(value, __float2bfloat16_rn(other));
            }
        }
    }
    // The block's products are stored; one wave a route rotates its 512.
    __threadfence();
    __syncthreads();
    if (live && wave == 0 && !(whole && half)) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        Bf* row = output + static_cast<size_t>(route) * kOut;
        float values[16];
        shifter_native::ops::detail::signed_h512_warp<512>([&](int col) { return __bfloat162float(row[col]); }, signs, values);
        #pragma unroll
        for (int i = 0; i < 16; ++i) row[i * 32 + lane] = __float2bfloat16_rn(values[i]);
    }
    if constexpr (Chain::on) r4d_chain_done();
}
}  // namespace row_scale
}  // namespace routed_persist
