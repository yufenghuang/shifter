// Shifter: the experiment's form, an activation scale per 128 columns. row-scale/ holds the production one (row-scale/README.md).
#if SHIFTER_HIP_ROW_SCALES
#include "row-scale/routed-down-persist.cuh"
#else
// Routed expert down projection (SQ4, K = 512, N = 2048) for 2..15 tokens: a persistent grid and int8 activations.
//
// The generic launch (routed_down_a16: a block per 32 rows and route) runs 4096 four-wave blocks at 64 routes. Each
// block finds its expert with a binary search over the 257 routing offsets (eight dependent loads), then the
// expert's three bank pointers, and only then requests weights, four bytes a lane and a byte of group states; at about
// 500 blocks resident that is eight rounds of a serial latency chain with little in flight. Here a block is eight
// waves serving one route and 1/Bpr of its 2048 rows:
//   - the expert is found by the 256 threads at once (thread t tests offsets[t] <= route < offsets[t + 1]): one round;
//   - the block's row of 512 rotated bf16 products is quantised into LDS (int8 per 128 columns, the width-one
//     quantiser's arithmetic), the same activation the dense A8 projections use;
//   - a wave takes 32 rows at a time, two a load instruction: lane l reads row (l >> 4)'s columns 32 (l & 15) ... +31, which
//     is 16 contiguous weight bytes (one dwordx4) and the two bytes of group states covering them, so a wave's load is
//     512 contiguous bytes (two rows) and 64 of states. All 16 loads of a 32-row batch are issued before any is used;
//   - a quad's four weights are decoded as packed_group<4> does and dotted with dp4a, the integer sum of the lane's 32
//     columns (one 128-column group) scaled once; the 16 lanes of a row are summed by DPP, 16 rows at a time (red16).
// Output: bf16 [route][2048], the generic kernel's layout; a route that is not live writes zeros.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include "r4d_chain.h"
#include "r4d_common.h"
#include "dbg-stamp.cuh"
#include "shifter/kernels/hip/linear/pquant/packed_codes.cuh"

namespace routed_down_persist {
using Bf = __hip_bfloat16;
constexpr int kK = 512, kN = 2048, kExperts = 256, kRowBytes = kK / 2, kStateBytes = kK / 16, kBatchRows = 32;
constexpr int kMaxRoutes = 128;
typedef unsigned v4u __attribute__((ext_vector_type(4)));

// red16 without its last step: the sum over the 16 lanes of a half-wave of sixteen values a lane. Lane l (0..15 of its half)
// ends with the sum of value red16_row(l).
__device__ __forceinline__ float red16_half(float (&a)[16], uint32_t lane) {
    const bool l1 = lane & 1u, l2 = lane & 2u, l4 = lane & 4u, l8 = lane & 8u;
    float b[8], c[4], d[2];
    #pragma unroll
    for (uint32_t q = 0; q < 16; ++q) a[q] = r4d_dpp_xor_add<0x161>(a[q]);
    #pragma unroll
    for (uint32_t j = 0; j < 8; ++j) b[j] = r4d_dpp_xor_add<0x162>(r4d_pick(l1, a[8 + j], a[j]));
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) c[j] = r4d_dpp_xor_add<0x164>(r4d_pick(l2, b[4 + j], b[j]));
    #pragma unroll
    for (uint32_t j = 0; j < 2; ++j) d[j] = r4d_dpp_xor_add<0x168>(r4d_pick(l4, c[2 + j], c[j]));
    return r4d_pick(l8, d[1], d[0]);
}

template <class Chain, int Bpr>
__global__ __launch_bounds__(256) void down_sq4(
    const Bf* __restrict__ input, const uint8_t* const* codes, const uint8_t* const* groups, const Bf* const* scales,
    const int* sorted, const int* offsets, Bf* output, int routes DBG_PARAM, R4dTail) {
    DBG_BEGIN
    constexpr int rows_per_block = kN / Bpr, rows_per_wave = rows_per_block / 8, batches = rows_per_wave / kBatchRows;
    static_assert(kN % (Bpr * 8 * kBatchRows) == 0 && batches >= 1, "whole 32-row batches a wave");
    __shared__ alignas(16) int8_t s_act[kK];
    __shared__ float s_scale[kK / 128];
    __shared__ int s_expert;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    if (tid == 0) s_expert = -1;
    __syncthreads();
    if constexpr (Chain::on) r4d_chain_wait();
    DBG_WAITED
    const int route = blockIdx.x / Bpr, part = blockIdx.x % Bpr;
    {
        // One round of loads: thread t tests expert t; the total and the route's slot ride along.
        const int lo = offsets[tid], hi = offsets[tid + 1];
        if (lo <= route && route < hi) s_expert = tid;
    }
    const int slot = sorted[route], total = offsets[kExperts];
    const bool valid = slot >= 0 && slot < routes && route < total;
    // The quantised activation row: wave g < 4 takes columns 128 g .. +127, four a lane.
    if (wave < kK / 128 && valid) {
        const uint2 raw = *reinterpret_cast<const uint2*>(input + static_cast<size_t>(route) * kK + wave * 128 + lane * 4);
        const float v0 = __uint_as_float(raw.x << 16), v1 = __uint_as_float(raw.x & 0xffff0000u);
        const float v2 = __uint_as_float(raw.y << 16), v3 = __uint_as_float(raw.y & 0xffff0000u);
        float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        peak = fmaxf(peak, r4d_xor_lane<16>(peak));
        peak = fmaxf(peak, r4d_xor_lane<8>(peak));
        peak = fmaxf(peak, r4d_xor_lane<4>(peak));
        peak = fmaxf(peak, r4d_xor_lane<2>(peak));
        peak = fmaxf(peak, r4d_xor_lane<1>(peak));
        const float scale = peak > 0.f ? peak * (1.f / 127.f) : 1.f;
        const float inverse = 1.f / scale;
        unsigned packed = 0;
        const float vs[4] = {v0, v1, v2, v3};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int code = __float2int_rn(fminf(127.f, fmaxf(-127.f, vs[i] * inverse)));
            packed |= (static_cast<unsigned>(code) & 0xffu) << (8 * i);
        }
        *reinterpret_cast<unsigned*>(s_act + wave * 128 + lane * 4) = packed;
        if (lane == 0) s_scale[wave] = scale;
    }
    __syncthreads();
    const int expert = s_expert;
    const int row0 = part * rows_per_block + wave * rows_per_wave;
    if (!valid || expert < 0) {
        for (int i = lane; i < rows_per_wave; i += 32)
            output[static_cast<size_t>(route) * kN + row0 + i] = __float2bfloat16_rn(0.f);
    } else {
        const uint8_t* weights = codes[expert];
        const uint8_t* states = groups[expert];
        const Bf* row_scale = scales[expert];
        const int slice = lane & 15, half = lane >> 4;
        // This lane's 32 activation columns (eight int8 quads) and their group's scale, reused by every row.
        const uint4* act_words = reinterpret_cast<const uint4*>(s_act + slice * 32);
        const uint4 a0 = act_words[0], a1 = act_words[1];
        const unsigned act[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float act_scale = s_scale[slice >> 2];
        #pragma unroll 1
        for (int b = 0; b < batches; ++b) {
            const int base = row0 + b * kBatchRows;
            v4u w[16];
            unsigned short st[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int row = base + 2 * i + half;
                w[i] = __builtin_nontemporal_load(reinterpret_cast<const v4u*>(weights + static_cast<size_t>(row) * kRowBytes + slice * 16));
                st[i] = *reinterpret_cast<const unsigned short*>(states + static_cast<size_t>(row) * kStateBytes + slice * 2);
            }
            // The row this lane ends up holding (after the half-wave reduce-scatter) and its scale, requested early.
            const int mine = base + 2 * static_cast<int>(red16_row(lane & 15)) + half;
            const float scale = __bfloat162float(row_scale[mine]);
            float c[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const unsigned word[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
                const unsigned s = st[i];
                int sum = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned even = shifter_native::ops::packed::packed_group<4>(word[j], (s >> (4 * j)) & 3);
                    const unsigned odd = shifter_native::ops::packed::packed_group<4>(word[j] >> 16, (s >> (4 * j + 2)) & 3);
                    sum = __dp4a(static_cast<int>(even), static_cast<int>(act[2 * j]), sum);
                    sum = __dp4a(static_cast<int>(odd), static_cast<int>(act[2 * j + 1]), sum);
                }
                c[i] = static_cast<float>(sum) * act_scale;
            }
            const float total_row = red16_half(c, lane);
            output[static_cast<size_t>(route) * kN + mine] = __float2bfloat16_rn(total_row * scale);
        }
    }
    if constexpr (Chain::on) r4d_chain_done();
    DBG_END(1u << 18, 2, blockIdx.x)
}

// ---- The same projection with the rows handed out as the waves become free.
//
// The static kernel above gives a block a route and 1/Bpr of its rows for the whole launch. The blocks do not see the same
// memory service: at 64 routes the block durations run from 35 to 65 us with a median of 52, and the launch ends with the
// slowest. Here a grid of kDynBlocks blocks (one a compute unit) takes a unit of kBatchRows rows of one route at a time
// from a counter: the first unit of a wave is its index in the grid, every later one comes from an atomic add that was
// issued with the unit before, so a wave that is served faster takes more of them and all of them end together.
//   - the route -> expert table is built once a block, in LDS, from the offsets (thread t is expert t), and the units
//     run in batch-major order (all routes' rows 0..31, then 32..63, ...), so routes of one expert, which are adjacent in
//     the sorted order, read the same rows at the same time;
//   - the quantised activation of a unit's route is made in the wave (four loads of the lane's 64 bytes, the peak over
//     its 32 columns and its three neighbours' by two DPP steps, the width-one quantiser's arithmetic), no LDS round and
//     no barrier between the first unit and its loads;
//   - the arithmetic after that is the static kernel's, operation for operation, so the outputs are bit-identical.
// The counters are zero between launches: the last block to finish puts them back.
constexpr int kDynWaves = 8;
// 96 blocks: the measured optimum at 5..8 rows (64 blocks +60 us, 128 blocks +80 us a step at width 8; step3-tracker.md).
#ifndef ROUTED_DOWN_DYN_BLOCKS
#define ROUTED_DOWN_DYN_BLOCKS 96
#endif
constexpr int kDynBlocks = ROUTED_DOWN_DYN_BLOCKS;
__device__ unsigned g_dyn_ticket;
__device__ unsigned g_dyn_blocks_done;

// The kernel's body. down_sq4_dyn is the launch with the compiler's own register budget (154 VGPRs); down_sq4_dyn_w<WPE> caps
// it by the waves a SIMD must be able to hold (9: 147, 10: 138, 12 spills). Measured at width 8, 9 was 31 us a step slower than
// none, 10 slower still (+280 us): the sixteen weight loads a unit issues together want the registers.
template <class Chain>
__device__ __forceinline__ void down_sq4_dyn_body(
    const Bf* __restrict__ input, const uint8_t* const* codes, const uint8_t* const* groups, const Bf* const* scales,
    const int* sorted, const int* offsets, Bf* output, int routes DBG_PARAM) {
    DBG_BEGIN
    constexpr int kUnitsPerRoute = kN / kBatchRows;
    __shared__ int s_expert[kMaxRoutes];
    __shared__ unsigned char s_ok[kMaxRoutes];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    if (tid < kMaxRoutes) { s_expert[tid] = -1; s_ok[tid] = 0; }
    __syncthreads();
    if constexpr (Chain::on) r4d_chain_wait();
    DBG_WAITED
    {
        // One round of loads: thread t is expert t; thread r < routes also checks route r's slot.
        const int lo = offsets[tid], hi = offsets[tid + 1];
        for (int r = max(lo, 0); r < min(hi, routes); ++r) s_expert[r] = tid;
        if (tid < routes) {
            const int slot = sorted[tid];
            s_ok[tid] = slot >= 0 && slot < routes;
        }
    }
    __syncthreads();
    const int slice = lane & 15, half = lane >> 4;
    const int waves_total = gridDim.x * kDynWaves, total_units = routes * kUnitsPerRoute;
    int unit = blockIdx.x * kDynWaves + wave;
    while (unit < total_units) {
        const int b = unit / routes, r = unit - b * routes;
        // The ticket of the next unit is asked for now; its answer is read after this unit's rows are stored.
        unsigned ticket = 0;
        if (lane == 0) ticket = __hip_atomic_fetch_add(&g_dyn_ticket, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const int expert = s_expert[r];
        const int base = b * kBatchRows;
        if (expert < 0 || !s_ok[r]) {
            output[static_cast<size_t>(r) * kN + base + lane] = __float2bfloat16_rn(0.f);
        } else {
            const uint8_t* weights = codes[expert];
            const uint8_t* states = groups[expert];
            const Bf* row_scale = scales[expert];
            v4u w[16];
            unsigned short st[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int row = base + 2 * i + half;
                w[i] = __builtin_nontemporal_load(reinterpret_cast<const v4u*>(weights + static_cast<size_t>(row) * kRowBytes + slice * 16));
                st[i] = *reinterpret_cast<const unsigned short*>(states + static_cast<size_t>(row) * kStateBytes + slice * 2);
            }
            // The row this lane ends up holding (after the half-wave reduce-scatter) and its scale, requested early.
            const int mine = base + 2 * static_cast<int>(red16_row(lane & 15)) + half;
            const float scale = __bfloat162float(row_scale[mine]);
            // The route's activation: this lane's 32 columns, int8 per 128 columns (four lanes), scale = peak / 127.
            const v4u* x = reinterpret_cast<const v4u*>(input + static_cast<size_t>(r) * kK + slice * 32);
            const v4u x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
            const unsigned raw[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w, x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
            float peak = 0.f;
            #pragma unroll
            for (int k = 0; k < 16; ++k)
                peak = fmaxf(peak, fmaxf(fabsf(__uint_as_float(raw[k] << 16)), fabsf(__uint_as_float(raw[k] & 0xffff0000u))));
            peak = fmaxf(peak, r4d_xor_lane<1>(peak));
            peak = fmaxf(peak, r4d_xor_lane<2>(peak));
            const float act_scale = peak > 0.f ? peak * (1.f / 127.f) : 1.f;
            const float inverse = 1.f / act_scale;
            unsigned act[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v[4] = {__uint_as_float(raw[2 * j] << 16), __uint_as_float(raw[2 * j] & 0xffff0000u),
                                    __uint_as_float(raw[2 * j + 1] << 16), __uint_as_float(raw[2 * j + 1] & 0xffff0000u)};
                unsigned packed = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int code = __float2int_rn(fminf(127.f, fmaxf(-127.f, v[i] * inverse)));
                    packed |= (static_cast<unsigned>(code) & 0xffu) << (8 * i);
                }
                act[j] = packed;
            }
            float c[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const unsigned word[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
                const unsigned s = st[i];
                int sum = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned even = shifter_native::ops::packed::packed_group<4>(word[j], (s >> (4 * j)) & 3);
                    const unsigned odd = shifter_native::ops::packed::packed_group<4>(word[j] >> 16, (s >> (4 * j + 2)) & 3);
                    sum = __dp4a(static_cast<int>(even), static_cast<int>(act[2 * j]), sum);
                    sum = __dp4a(static_cast<int>(odd), static_cast<int>(act[2 * j + 1]), sum);
                }
                c[i] = static_cast<float>(sum) * act_scale;
            }
            const float total_row = red16_half(c, lane);
            output[static_cast<size_t>(r) * kN + mine] = __float2bfloat16_rn(total_row * scale);
        }
        unit = waves_total + static_cast<int>(__builtin_amdgcn_readfirstlane(ticket));
    }
    __syncthreads();
    if (tid == 0) {
        const unsigned done = __hip_atomic_fetch_add(&g_dyn_blocks_done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (done == gridDim.x - 1) {
            __hip_atomic_store(&g_dyn_ticket, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_dyn_blocks_done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    if constexpr (Chain::on) r4d_chain_done();
    DBG_END(1u << 18, 2, blockIdx.x)
}

template <class Chain>
__global__ __launch_bounds__(32 * kDynWaves) void down_sq4_dyn(
    const Bf* __restrict__ input, const uint8_t* const* codes, const uint8_t* const* groups, const Bf* const* scales,
    const int* sorted, const int* offsets, Bf* output, int routes DBG_PARAM, R4dTail) {
    down_sq4_dyn_body<Chain>(input, codes, groups, scales, sorted, offsets, output, routes DBG_FWD);
}

template <class Chain, int WPE>
__global__ __launch_bounds__(32 * kDynWaves) __attribute__((amdgpu_waves_per_eu(WPE))) void down_sq4_dyn_w(
    const Bf* __restrict__ input, const uint8_t* const* codes, const uint8_t* const* groups, const Bf* const* scales,
    const int* sorted, const int* offsets, Bf* output, int routes DBG_PARAM, R4dTail) {
    down_sq4_dyn_body<Chain>(input, codes, groups, scales, sorted, offsets, output, routes DBG_FWD);
}

// ---- The dynamic launch above with the routes of one expert served together (down_sq4_xm).
//
// The static kernel above gives a block a route and 1/Bpr of its rows for the whole launch. The blocks do not see the same
// memory service: at 64 routes the block durations run from 35 to 65 us with a median of 52, and the launch ends with the
// slowest. Here a grid of kDynBlocks blocks (one a compute unit) takes a unit of kBatchRows rows of one expert at a time
// from a counter: the first unit of a wave is its index in the grid, every later one comes from an atomic add that was
// issued with the unit before, so a wave that is served faster takes more of them and all of them end together.
//   - the routes are sorted by expert, so the routes of one expert are adjacent: a run of equal experts is a group, and a
//     unit is (group, 32 rows). The unit reads the expert's 32 rows of weights and states once and applies them to every
//     route of the group, one after the other, from registers. When the routes of a step share experts (the eight rows
//     of one sequence verified together share about a third of them) the weights are streamed once for all of their
//     routes instead of once a route; with all experts distinct a group is one route and this is the route-at-a-time
//     launch it replaces;
//   - the route -> expert table and the group starts are built once a block, in LDS, from the offsets (thread t is
//     expert t, one wave numbers the group starts with a ballot), and the units run in batch-major order (every group's
//     rows 0..31, then 32..63, ...);
//   - the quantised activation of a route is made in the wave (four loads of the lane's 64 bytes, the peak over its 32
//     columns and its three neighbours' by two DPP steps, the width-one quantiser's arithmetic), no LDS round and no
//     barrier between the first unit and its loads;
//   - the arithmetic of a route is the static kernel's, operation for operation, so the outputs are bit-identical.
// The counters are zero between launches: the last block to finish puts them back.
// It is the launch for a step in which a sequence verifies several rows (a speculative step: 1 x 8 rows share about a third of
// their experts, and the weights are then read once for all of a group's routes: a speculative round is 404 us shorter than
// with down_sq4_dyn, 11,861 against 12,265 us). With all experts distinct (the steps of concurrent sequences, one row each) a
// group is one route and the loop over a group's routes costs 3 us a launch: the compiler issues the loop's activation loads
// after the unit's weight loads (199 VGPRs against 141), where the route-at-a-time kernel issues them first and quantises while
// the weights stream. So steps of concurrent sequences keep down_sq4_dyn (the architecture selects: shifter_moe_sq4 at
// sorted_input 4 against 3).

template <class Chain>
__device__ __forceinline__ void down_sq4_xm_body(
    const Bf* __restrict__ input, const uint8_t* const* codes, const uint8_t* const* groups, const Bf* const* scales,
    const int* sorted, const int* offsets, Bf* output, int routes DBG_PARAM) {
    DBG_BEGIN
    constexpr int kUnitsPerExpert = kN / kBatchRows;
    __shared__ int s_expert[kMaxRoutes];
    __shared__ int s_group_start[kMaxRoutes + 1];
    __shared__ int s_groups;
    __shared__ unsigned char s_ok[kMaxRoutes];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    if (tid < kMaxRoutes) { s_expert[tid] = -1; s_ok[tid] = 0; }
    __syncthreads();
    if constexpr (Chain::on) r4d_chain_wait();
    DBG_WAITED
    {
        // One round of loads: thread t is expert t; thread r < routes also checks route r's slot.
        const int lo = offsets[tid], hi = offsets[tid + 1];
        for (int r = max(lo, 0); r < min(hi, routes); ++r) s_expert[r] = tid;
        if (tid < routes) {
            const int slot = sorted[tid];
            s_ok[tid] = slot >= 0 && slot < routes;
        }
    }
    __syncthreads();
    // The groups: runs of routes with one expert (routes without an expert are a run of -1). Wave 0 numbers the routes
    // that start a run, 32 at a time.
    if (wave == 0) {
        int count = 0;
        #pragma unroll
        for (int chunk = 0; chunk < kMaxRoutes / 32; ++chunk) {
            const int r = chunk * 32 + lane;
            const bool start = r < routes && (r == 0 || s_expert[r] != s_expert[r - 1]);
            const unsigned mask = __builtin_amdgcn_ballot_w32(start);
            if (start) s_group_start[count + __builtin_popcount(mask & ((1u << lane) - 1u))] = r;
            count += __builtin_popcount(mask);
        }
        if (lane == 0) { s_group_start[count] = routes; s_groups = count; }
    }
    __syncthreads();
    const int slice = lane & 15, half = lane >> 4;
    const int groups_total = __builtin_amdgcn_readfirstlane(s_groups);
    const int waves_total = gridDim.x * kDynWaves, total_units = groups_total * kUnitsPerExpert;
    int unit = blockIdx.x * kDynWaves + wave;
    while (unit < total_units) {
        const int b = unit / groups_total, g = unit - b * groups_total;
        // The ticket of the next unit is asked for now; its answer is read after this unit's rows are stored.
        unsigned ticket = 0;
        if (lane == 0) ticket = __hip_atomic_fetch_add(&g_dyn_ticket, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const int first = __builtin_amdgcn_readfirstlane(s_group_start[g]);
        const int end = __builtin_amdgcn_readfirstlane(s_group_start[g + 1]);
        const int expert = __builtin_amdgcn_readfirstlane(s_expert[first]);
        const int base = b * kBatchRows;
        if (expert < 0) {
            for (int r = first; r < end; ++r) output[static_cast<size_t>(r) * kN + base + lane] = __float2bfloat16_rn(0.f);
        } else {
            const uint8_t* weights = codes[expert];
            const uint8_t* states = groups[expert];
            const Bf* row_scale = scales[expert];
            v4u w[16];
            unsigned short st[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int row = base + 2 * i + half;
                w[i] = __builtin_nontemporal_load(reinterpret_cast<const v4u*>(weights + static_cast<size_t>(row) * kRowBytes + slice * 16));
                st[i] = *reinterpret_cast<const unsigned short*>(states + static_cast<size_t>(row) * kStateBytes + slice * 2);
            }
            // The row this lane ends up holding (after the half-wave reduce-scatter) and its scale, requested early.
            const int mine = base + 2 * static_cast<int>(red16_row(lane & 15)) + half;
            const float scale = __bfloat162float(row_scale[mine]);
            #pragma unroll 1
            for (int r = first; r < end; ++r) {
                if (!s_ok[r]) {
                    output[static_cast<size_t>(r) * kN + base + lane] = __float2bfloat16_rn(0.f);
                    continue;
                }
                // The route's activation: this lane's 32 columns, int8 per 128 columns (four lanes), scale = peak / 127.
                const v4u* x = reinterpret_cast<const v4u*>(input + static_cast<size_t>(r) * kK + slice * 32);
                const v4u x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
                const unsigned raw[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w, x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
                float peak = 0.f;
                #pragma unroll
                for (int k = 0; k < 16; ++k)
                    peak = fmaxf(peak, fmaxf(fabsf(__uint_as_float(raw[k] << 16)), fabsf(__uint_as_float(raw[k] & 0xffff0000u))));
                peak = fmaxf(peak, r4d_xor_lane<1>(peak));
                peak = fmaxf(peak, r4d_xor_lane<2>(peak));
                const float act_scale = peak > 0.f ? peak * (1.f / 127.f) : 1.f;
                const float inverse = 1.f / act_scale;
                unsigned act[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v[4] = {__uint_as_float(raw[2 * j] << 16), __uint_as_float(raw[2 * j] & 0xffff0000u),
                                        __uint_as_float(raw[2 * j + 1] << 16), __uint_as_float(raw[2 * j + 1] & 0xffff0000u)};
                    unsigned packed = 0;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int code = __float2int_rn(fminf(127.f, fmaxf(-127.f, v[i] * inverse)));
                        packed |= (static_cast<unsigned>(code) & 0xffu) << (8 * i);
                    }
                    act[j] = packed;
                }
                float c[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const unsigned word[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
                    const unsigned s = st[i];
                    int sum = 0;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const unsigned even = shifter_native::ops::packed::packed_group<4>(word[j], (s >> (4 * j)) & 3);
                        const unsigned odd = shifter_native::ops::packed::packed_group<4>(word[j] >> 16, (s >> (4 * j + 2)) & 3);
                        sum = __dp4a(static_cast<int>(even), static_cast<int>(act[2 * j]), sum);
                        sum = __dp4a(static_cast<int>(odd), static_cast<int>(act[2 * j + 1]), sum);
                    }
                    c[i] = static_cast<float>(sum) * act_scale;
                }
                const float total_row = red16_half(c, lane);
                output[static_cast<size_t>(r) * kN + mine] = __float2bfloat16_rn(total_row * scale);
            }
        }
        unit = waves_total + static_cast<int>(__builtin_amdgcn_readfirstlane(ticket));
    }
    __syncthreads();
    if (tid == 0) {
        const unsigned done = __hip_atomic_fetch_add(&g_dyn_blocks_done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (done == gridDim.x - 1) {
            __hip_atomic_store(&g_dyn_ticket, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_dyn_blocks_done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    if constexpr (Chain::on) r4d_chain_done();
    DBG_END(1u << 18, 2, blockIdx.x)
}

template <class Chain>
__global__ __launch_bounds__(32 * kDynWaves) void down_sq4_xm(
    const Bf* __restrict__ input, const uint8_t* const* codes, const uint8_t* const* groups, const Bf* const* scales,
    const int* sorted, const int* offsets, Bf* output, int routes DBG_PARAM, R4dTail) {
    down_sq4_xm_body<Chain>(input, codes, groups, scales, sorted, offsets, output, routes DBG_FWD);
}

// down_sq4_xm with a wave's first unit requested as soon as the routing is known. The gate/up kernel's blocks do not end together, and
// the card reads less and less while the last ones finish; the weights this launch reads first depend on the routing alone, so a block
// that has a place on the card asks for them there. It waits twice: until no more blocks are unfinished than the gate/up launch has
// (kEarlyBlocks <= its blocks, none of which can end before the router has), then, with the weights on their way, for all of them.
constexpr int kEarlyBlocks = 64;
template <class Chain>
__device__ __forceinline__ void down_wait_routing(int slack) {
    const R4dChainRec* r = r4d_chain_rec();
    if (!r) return;
    if (threadIdx.x == 0) {
        const unsigned long long target = r->target;
        unsigned long long* ctr = r->ctr;
        while (__hip_atomic_load(ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + slack < target) __builtin_amdgcn_s_sleep(2);
    }
    __syncthreads();
    r4d_chain_acquire(true);
}

template <class Chain>
__device__ __forceinline__ void down_sq4_xm_early_body(
    const Bf* __restrict__ input, const uint8_t* const* codes, const uint8_t* const* groups, const Bf* const* scales,
    const int* sorted, const int* offsets, Bf* output, int routes DBG_PARAM) {
    DBG_BEGIN
    constexpr int kUnitsPerExpert = kN / kBatchRows;
    __shared__ int s_expert[kMaxRoutes];
    __shared__ int s_group_start[kMaxRoutes + 1];
    __shared__ int s_groups;
    __shared__ unsigned char s_ok[kMaxRoutes];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    if (tid < kMaxRoutes) { s_expert[tid] = -1; s_ok[tid] = 0; }
    __syncthreads();
    if constexpr (Chain::on) down_wait_routing<Chain>(min(routes, kEarlyBlocks));
    {
        // One round of loads: thread t is expert t; thread r < routes also checks route r's slot.
        const int lo = offsets[tid], hi = offsets[tid + 1];
        for (int r = max(lo, 0); r < min(hi, routes); ++r) s_expert[r] = tid;
        if (tid < routes) {
            const int slot = sorted[tid];
            s_ok[tid] = slot >= 0 && slot < routes;
        }
    }
    __syncthreads();
    // The groups: runs of routes with one expert (routes without an expert are a run of -1). Wave 0 numbers the routes
    // that start a run, 32 at a time.
    if (wave == 0) {
        int count = 0;
        #pragma unroll
        for (int chunk = 0; chunk < kMaxRoutes / 32; ++chunk) {
            const int r = chunk * 32 + lane;
            const bool start = r < routes && (r == 0 || s_expert[r] != s_expert[r - 1]);
            const unsigned mask = __builtin_amdgcn_ballot_w32(start);
            if (start) s_group_start[count + __builtin_popcount(mask & ((1u << lane) - 1u))] = r;
            count += __builtin_popcount(mask);
        }
        if (lane == 0) { s_group_start[count] = routes; s_groups = count; }
    }
    __syncthreads();
    const int slice = lane & 15, half = lane >> 4;
    const int groups_total = __builtin_amdgcn_readfirstlane(s_groups);
    const int waves_total = gridDim.x * kDynWaves, total_units = groups_total * kUnitsPerExpert;
    int unit = blockIdx.x * kDynWaves + wave;
    int first = 0, end = 0, expert = -1, base = 0, mine = 0;
    float scale = 0.f;
    v4u w[16];
    unsigned short st[16];
    const auto request = [&](int u) {
        const int b = u / groups_total, g = u - b * groups_total;
        first = __builtin_amdgcn_readfirstlane(s_group_start[g]);
        end = __builtin_amdgcn_readfirstlane(s_group_start[g + 1]);
        expert = __builtin_amdgcn_readfirstlane(s_expert[first]);
        base = b * kBatchRows;
        // The row this lane ends up holding (after the half-wave reduce-scatter) and its scale.
        mine = base + 2 * static_cast<int>(red16_row(lane & 15)) + half;
        if (expert < 0) return;
        const uint8_t* weights = codes[expert];
        const uint8_t* states = groups[expert];
        const Bf* row_scale = scales[expert];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int row = base + 2 * i + half;
            w[i] = __builtin_nontemporal_load(reinterpret_cast<const v4u*>(weights + static_cast<size_t>(row) * kRowBytes + slice * 16));
            st[i] = *reinterpret_cast<const unsigned short*>(states + static_cast<size_t>(row) * kStateBytes + slice * 2);
        }
        scale = __bfloat162float(row_scale[mine]);
    };
    if (unit < total_units) request(unit);
    if constexpr (Chain::on) r4d_chain_wait();
    DBG_WAITED
    while (unit < total_units) {
        // The ticket of the next unit is asked for now; its answer is read after this unit's rows are stored.
        unsigned ticket = 0;
        if (lane == 0) ticket = __hip_atomic_fetch_add(&g_dyn_ticket, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (expert < 0) {
            for (int r = first; r < end; ++r) output[static_cast<size_t>(r) * kN + base + lane] = __float2bfloat16_rn(0.f);
        } else {
            #pragma unroll 1
            for (int r = first; r < end; ++r) {
                if (!s_ok[r]) {
                    output[static_cast<size_t>(r) * kN + base + lane] = __float2bfloat16_rn(0.f);
                    continue;
                }
                // The route's activation: this lane's 32 columns, int8 per 128 columns (four lanes), scale = peak / 127.
                const v4u* x = reinterpret_cast<const v4u*>(input + static_cast<size_t>(r) * kK + slice * 32);
                const v4u x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
                const unsigned raw[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w, x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
                float peak = 0.f;
                #pragma unroll
                for (int k = 0; k < 16; ++k)
                    peak = fmaxf(peak, fmaxf(fabsf(__uint_as_float(raw[k] << 16)), fabsf(__uint_as_float(raw[k] & 0xffff0000u))));
                peak = fmaxf(peak, r4d_xor_lane<1>(peak));
                peak = fmaxf(peak, r4d_xor_lane<2>(peak));
                const float act_scale = peak > 0.f ? peak * (1.f / 127.f) : 1.f;
                const float inverse = 1.f / act_scale;
                unsigned act[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v[4] = {__uint_as_float(raw[2 * j] << 16), __uint_as_float(raw[2 * j] & 0xffff0000u),
                                        __uint_as_float(raw[2 * j + 1] << 16), __uint_as_float(raw[2 * j + 1] & 0xffff0000u)};
                    unsigned packed = 0;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int code = __float2int_rn(fminf(127.f, fmaxf(-127.f, v[i] * inverse)));
                        packed |= (static_cast<unsigned>(code) & 0xffu) << (8 * i);
                    }
                    act[j] = packed;
                }
                float c[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const unsigned word[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
                    const unsigned s = st[i];
                    int sum = 0;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const unsigned even = shifter_native::ops::packed::packed_group<4>(word[j], (s >> (4 * j)) & 3);
                        const unsigned odd = shifter_native::ops::packed::packed_group<4>(word[j] >> 16, (s >> (4 * j + 2)) & 3);
                        sum = __dp4a(static_cast<int>(even), static_cast<int>(act[2 * j]), sum);
                        sum = __dp4a(static_cast<int>(odd), static_cast<int>(act[2 * j + 1]), sum);
                    }
                    c[i] = static_cast<float>(sum) * act_scale;
                }
                const float total_row = red16_half(c, lane);
                output[static_cast<size_t>(r) * kN + mine] = __float2bfloat16_rn(total_row * scale);
            }
        }
        unit = waves_total + static_cast<int>(__builtin_amdgcn_readfirstlane(ticket));
        if (unit < total_units) request(unit);
    }
    __syncthreads();
    if (tid == 0) {
        const unsigned done = __hip_atomic_fetch_add(&g_dyn_blocks_done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (done == gridDim.x - 1) {
            __hip_atomic_store(&g_dyn_ticket, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_dyn_blocks_done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    if constexpr (Chain::on) r4d_chain_done();
    DBG_END(1u << 18, 2, blockIdx.x)
}

template <class Chain>
__global__ __launch_bounds__(32 * kDynWaves) void down_sq4_xm_early(
    const Bf* __restrict__ input, const uint8_t* const* codes, const uint8_t* const* groups, const Bf* const* scales,
    const int* sorted, const int* offsets, Bf* output, int routes DBG_PARAM, R4dTail) {
    down_sq4_xm_early_body<Chain>(input, codes, groups, scales, sorted, offsets, output, routes DBG_FWD);
}

// The same within 192 registers a lane: with the shared expert's down projection beside it (two waves of 168 registers a SIMD), all six
// waves a SIMD of this launch then have a place at once; at 201 (216 allocated) the last blocks wait until the other launch is done.
template <class Chain, int WPE>
__global__ __launch_bounds__(32 * kDynWaves) __attribute__((amdgpu_waves_per_eu(WPE))) void down_sq4_xm_early_w(
    const Bf* __restrict__ input, const uint8_t* const* codes, const uint8_t* const* groups, const Bf* const* scales,
    const int* sorted, const int* offsets, Bf* output, int routes DBG_PARAM, R4dTail) {
    down_sq4_xm_early_body<Chain>(input, codes, groups, scales, sorted, offsets, output, routes DBG_FWD);
}
}  // namespace routed_down_persist
#endif  // SHIFTER_HIP_ROW_SCALES
