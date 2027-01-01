// Shifter: the experiment's form, an activation scale per 128 columns. row-scale/ holds the production one (row-scale/README.md).
#if SHIFTER_HIP_ROW_SCALES
#include "row-scale/routed-gate-persist.cuh"
#else
// Routed gate/up for SIQ3.50 at 2..15 tokens (16..120 routes): int8 prepared activations, a persistent grid.
//
// The generic launch (routed_gate_a16, block per row tile and route) runs 8192 blocks of 7 KB at 64 routes. Each
// block of a chained launch pays an acquire (vector-cache invalidate plus s_dcache_inv) and a release with an atomic,
// the invalidate throws away the codebook lines every other resident block is gathering from, and the 4 KB codebook
// is a gather of up to 32 cache lines a wave instruction. Here a block is eight waves that serve one route and 1/Bpr
// of its row tiles: the codebook goes to LDS once (before the chain wait: it is a constant), the expert is found once,
// each wave streams whole 16-row tiles (14 KB contiguous in the lane-tile layout) with the next group's strip already
// requested, and the activation is the width-one kernel's own (signed-H512, int8 per 128 columns, dp4a): each block
// prepares its token's row into LDS itself (four waves, 2 KB), so there is no separate preparation launch to chain.
//
//   weights  : siq350_lane_tiles paired layout, tile = 16 rows x 128 columns = 7 words a lane, 16 groups a row tile
//   sign     : the quad's four sign bits negate bytes of the codebook entry. dot(sign o m, a) = dp4a(m, a) - 2 dp4a(m & neg, a)
//   output   : bf16 [route][1024] planes (gate rows 0..511, up rows 512..1023), the generic kernel's layout
//
// Fuse = true is the gate/up behind the down projection of the 2..15-row path. A tile's gate and up rows are on lanes l
// and l^1 after red16 (lane bit 0 is row bit 3), so the rounded SwiGLU product is one shuffle away; the block writes
// product[route][512], and the last block of a route to arrive (a device counter, reset by that block) rotates the
// route's 512 products with the signed H512 in place. The down kernel then reads prepared rows: no gated quantiser, no
// rotate launch.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <utility>
#include "r4d_chain.h"
#include "r4d_common.h"
#include "gdn-out-a8-width1-epilogue.cuh"
#include "prepare-v.cuh"
#include "shared-arm.cuh"
#include "dbg-stamp.cuh"
#include "shifter_quant/hip/hadamard.cuh"

namespace routed_persist {
using Bf = __hip_bfloat16;
constexpr int kWidth = 2048, kRows = 1024, kExperts = 256, kTileRows = 16, kTiles = kRows / kTileRows;
constexpr int kGroups = kWidth / 128, kGroupWords = 224, kTileWords = kGroups * kGroupWords;
// Waves a block runs and groups of a tile's strip the stream keeps ahead (the ring holds kRing groups: the one being
// consumed and kRing - 1 requested). The next tile's first groups are requested behind the current tile's last ones.
#ifndef GATE_WAVES
#define GATE_WAVES 8
#endif
#ifndef GATE_RING
#define GATE_RING 2
#endif
constexpr int kGateWaves = GATE_WAVES, kGateThreads = 32 * GATE_WAVES, kRing = GATE_RING;
static_assert(kGroups % kRing == 0, "the ring's slots repeat from tile to tile");

#ifdef ROUTED_EMULATE_CHAIN
__device__ unsigned long long g_emulated_chain_counter;
#endif

// Blocks of a route that have finished (Fuse): zero between launches, a route's last block puts it back.
constexpr int kMaxRoutes = 128;
__device__ unsigned g_route_arrivals[kMaxRoutes];

// The original rounding of the gate/up pair: bf16(silu(gate) * up) from the bf16 gate and up.
__device__ __forceinline__ Bf rounded_swiglu(Bf gate, Bf up) {
    const float g = __bfloat162float(gate);
    return __float2bfloat16_rn((g / (1.f + expf(-g))) * __bfloat162float(up));
}

// GATE_SIGN_TABLE=1: the sign mask of a field's four sign bits is a lookup in sixteen words of LDS behind the codebook
// (table[1024 + sign bits]) instead of a multiply, a mask and a second multiply (the 32-bit multiply is a quarter-rate
// instruction); GATE_MAD24=1: plain - 2 * minus is one 24-bit multiply-add (|minus| <= 4 * 255 * 127). The masks and the sums
// are the same integers either way.
#ifndef GATE_SIGN_TABLE
#define GATE_SIGN_TABLE 1
#endif
#ifndef GATE_MAD24
#define GATE_MAD24 1
#endif
__device__ __forceinline__ unsigned sign_mask_of(unsigned sign_bits) { return ((sign_bits * 0x00204081u) & 0x01010101u) * 0xffu; }

// Row r of a lane's 16-row strip: the 14-bit field, its codebook entry, its sign mask, the two dot products.
template <int R>
__device__ __forceinline__ void accumulate_row(const unsigned (&strip)[7], const unsigned* table, int activation,
                                               float scale, float& sum) {
    constexpr int bit = R * 14, word = bit / 32, shift = bit % 32;
    unsigned field;
    if constexpr (shift + 14 <= 32) field = (strip[word] >> shift) & 0x3fffu;
    else field = __funnelshift_r(strip[word], strip[word + 1], shift) & 0x3fffu;
    const unsigned magnitudes = table[field & 1023u];
#if GATE_SIGN_TABLE
    const unsigned negative = table[1024u + (field >> 10)];
#else
    const unsigned negative = sign_mask_of(field >> 10);
#endif
    const int plain = __dp4a(static_cast<int>(magnitudes), activation, 0);
    const int minus = __dp4a(static_cast<int>(magnitudes & negative), activation, 0);
#if GATE_MAD24
    sum = fmaf(static_cast<float>(__mul24(minus, -2) + plain), scale, sum);
#else
    sum = fmaf(static_cast<float>(plain - 2 * minus), scale, sum);
#endif
}

template <int... Rs>
__device__ __forceinline__ void accumulate_rows(std::integer_sequence<int, Rs...>, const unsigned (&strip)[7],
                                                const unsigned* table, int activation, float scale, float (&sum)[16]) {
    (accumulate_row<Rs>(strip, table, activation, scale, sum[Rs]), ...);
}

template <class Chain, int Bpr, bool Fuse = false, bool Shared = false>
__global__ __launch_bounds__(kGateThreads) void gate_siq350(
    const Bf* __restrict__ input, const int8_t* __restrict__ gate_signs, const uint8_t* const* codes,
    const Bf* const* scales, const int8_t* book0, const int* sorted, const int* offsets, Bf* output, int routes,
    int topk, const int8_t* signs, SharedArm arm DBG_PARAM, R4dTail) {
    DBG_BEGIN
    constexpr int kOut = Fuse ? kRows / 2 : kRows;
    constexpr int tiles_per_block = kTiles / Bpr, tiles_per_wave = tiles_per_block / kGateWaves;
    static_assert(kTiles % Bpr == 0 && tiles_per_block % kGateWaves == 0 && tiles_per_wave >= 1, "tiles divide over the waves");
    // The first kArmBlocks blocks of a launch with the shared expert (shared-arm.cuh) are its SwiGLU and down projection.
    if constexpr (Shared) {
        if (blockIdx.x < kArmBlocks) {
            shared_arm_block<Chain>(arm, blockIdx.x DBG_FWD);
            return;
        }
    }
    constexpr int kLead = Shared ? kArmBlocks : 0;
    __shared__ alignas(16) unsigned table[1024 + 16];
    __shared__ alignas(16) int8_t s_act[kWidth];
    __shared__ float s_act_scale[kGroups];
    __shared__ int s_expert;
    // The codebook is a constant of the model, so it is staged before the wait on the launch in front.
    for (int i = threadIdx.x; i < 1024; i += kGateThreads) table[i] = reinterpret_cast<const unsigned*>(book0)[i];
    if (threadIdx.x < 16) table[1024 + threadIdx.x] = sign_mask_of(threadIdx.x);
    if (threadIdx.x == 0) s_expert = -1;
    if constexpr (Chain::on) r4d_chain_wait();
    DBG_WAITED
#ifdef ROUTED_EMULATE_CHAIN
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    asm volatile("s_dcache_inv" ::: "memory");
#endif
    __syncthreads();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int route = (blockIdx.x - kLead) / Bpr, part = (blockIdx.x - kLead) % Bpr;
    // The expert in one round of loads: thread t tests offsets[t] <= route < offsets[t + 1] (a binary search is eight
    // dependent loads), while the route's slot and the total ride along.
    #pragma unroll
    for (int t = threadIdx.x; t < kExperts; t += kGateThreads) {
        const int lo = offsets[t], hi = offsets[t + 1];
        if (lo <= route && route < hi) s_expert = t;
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
        const int* quads = reinterpret_cast<const int*>(s_act);
        const float* group_scale = s_act_scale;
        const unsigned* weights = reinterpret_cast<const unsigned*>(codes[expert]);
        const Bf* row_scale = scales[expert];
        const auto load = [](const unsigned* p) { return __builtin_nontemporal_load(p); };
        // The stream is under way before the token row is prepared: the weights depend on the expert alone.
        unsigned strip[kRing][7];
        {
            const unsigned* first_words = weights + static_cast<size_t>(first_tile) * kTileWords + lane;
            #pragma unroll
            for (int d = 0; d < kRing - 1; ++d)
                #pragma unroll
                for (int i = 0; i < 7; ++i) strip[d][i] = load(first_words + d * kGroupWords + i * 32);
        }
        // This block's token row, rotated and quantised in LDS (block-uniform branch).
        if (wave < kWidth / 512)
            shifter_gdn_out_a8::prepare_group_v(reinterpret_cast<const uint16_t*>(input + static_cast<size_t>(slot / topk) * kWidth),
                                                gate_signs, s_act, s_act_scale, wave);
        __syncthreads();
        #pragma unroll 1
        for (int t = 0; t < tiles_per_wave; ++t) {
            const int tile = first_tile + t;
            const unsigned* tile_words = weights + static_cast<size_t>(tile) * kTileWords + lane;
            // The next tile's first groups are requested behind this tile's last; the last tile of a wave asks for its own
            // first groups again (a few KB, still in the cache) so that the unrolled body has no branch.
            const unsigned* next_words = weights + static_cast<size_t>(t + 1 < tiles_per_wave ? tile + 1 : tile) * kTileWords + lane;
            // The row scale of the row this lane ends up holding, requested with the tile's first group.
            const int final_j = red16_row(lane);
            const float final_scale = lane < kTileRows
                ? __bfloat162float(row_scale[tile * 8 + (final_j & 7) + (final_j >> 3) * (kRows / 2)]) : 0.f;
            float sum[16] = {};
            #pragma unroll
            for (int g = 0; g < kGroups; ++g) {
                // Group g + kRing - 1 is requested before group g is consumed: this tile's, or the next tile's first.
                constexpr int ahead = kRing - 1;
                const bool in_tile = g + ahead < kGroups;
                const unsigned* from = (in_tile ? tile_words : next_words) + (in_tile ? g + ahead : g + ahead - kGroups) * kGroupWords;
                #pragma unroll
                for (int i = 0; i < 7; ++i) strip[(g + ahead) % kRing][i] = load(from + i * 32);
                accumulate_rows(std::make_integer_sequence<int, 16>{}, strip[g % kRing], table, quads[g * 32 + lane],
                                group_scale[g], sum);
            }
            const float total_row = red16(sum, lane);
            if (lane < kTileRows) {
                const int j = red16_row(lane);
                const int row = tile * 8 + (j & 7) + (j >> 3) * (kRows / 2);
                const Bf value = __float2bfloat16_rn(total_row * final_scale);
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
#ifdef ROUTED_EMULATE_CHAIN
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0)
        __hip_atomic_fetch_add(&g_emulated_chain_counter, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#endif
    if constexpr (Chain::on) r4d_chain_done();
    DBG_END(0, 1, blockIdx.x)
}
// The fused gate/up in blocks of 32 waves, two routes a block and sixteen waves a route. A block takes more than half of the registers of a
// workgroup processor, so no processor ever holds two of them: with eight-wave blocks, which go wherever the launches in front have left
// room, some processors get six blocks and others two, and the crowded ones end 25 us after the rest (blocks.py, 128 blocks, 64 routes:
// half of them done after 52.6 us, the last after 76.8).
constexpr int kWideWaves = 32, kWideRoutes = 2, kWideBlocks = 32;
// Which routes a block's halves take. The first blocks take two as long as there are more routes than blocks; in the others both halves
// share one, half of its tiles each, so that no processor stands idle beside a full one when the launch has fewer than 64 live routes.
struct WideShare {
    int first, second;                  // equal: one route for the block
    __device__ __forceinline__ WideShare(int block, int blocks, int total) {
        const int doubled = total > blocks ? total - blocks : 0;
        first = block < doubled ? 2 * block : doubled + block;
        second = block < doubled ? first + 1 : first;
    }
};
template <class Chain>
__global__ __launch_bounds__(32 * kWideWaves) void gate_siq350_wide(
    const Bf* __restrict__ input, const int8_t* __restrict__ gate_signs, const uint8_t* const* codes,
    const Bf* const* scales, const int8_t* book0, const int* sorted, const int* offsets, Bf* output, int routes,
    int topk, const int8_t* signs, R4dTail) {
    constexpr bool Fuse = true;
    constexpr int kOut = kRows / 2, kRouteWaves = kWideWaves / kWideRoutes;
    constexpr int kGateThreads = 32 * kWideWaves;
    __shared__ alignas(16) unsigned table[1024 + 16];
    __shared__ alignas(16) int8_t s_acts[kWideRoutes][kWidth];
    __shared__ float s_act_scales[kWideRoutes][kGroups];
    __shared__ int s_experts[kWideRoutes], s_total;
    // The codebook is a constant of the model, so it is staged before the wait on the launch in front.
    for (int i = threadIdx.x; i < 1024; i += kGateThreads) table[i] = reinterpret_cast<const unsigned*>(book0)[i];
    if (threadIdx.x < 16) table[1024 + threadIdx.x] = sign_mask_of(threadIdx.x);
    if (threadIdx.x < kWideRoutes) s_experts[threadIdx.x] = -1;
    if constexpr (Chain::on) r4d_chain_wait();
    __syncthreads();
    const int lane = threadIdx.x & 31, half = threadIdx.x / (32 * kRouteWaves), wave = (threadIdx.x >> 5) % kRouteWaves;
    // The expert in one round of loads: thread t tests offsets[t] <= route < offsets[t + 1] (a binary search is eight
    // dependent loads), while the route's slot and the total ride along.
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
    float* const s_act_scale = s_act_scales[half];
    const bool live = slot >= 0 && slot < routes && route < total && expert >= 0;
    const int tiles_per_wave = kTiles / kRouteWaves / (whole ? 2 : 1), first_tile = (whole ? half * kRouteWaves + wave : wave) * tiles_per_wave;
    const auto load = [](const unsigned* p) { return __builtin_nontemporal_load(p); };
    unsigned strip[kRing][7];
    if (live) {
        // The stream is under way before the token row is prepared: the weights depend on the expert alone.
        const unsigned* first_words = reinterpret_cast<const unsigned*>(codes[expert]) + static_cast<size_t>(first_tile) * kTileWords + lane;
        #pragma unroll
        for (int d = 0; d < kRing - 1; ++d)
            #pragma unroll
            for (int i = 0; i < 7; ++i) strip[d][i] = load(first_words + d * kGroupWords + i * 32);
        // The route's token row, rotated and quantised in LDS by four of its waves.
        if (wave < kWidth / 512)
            shifter_gdn_out_a8::prepare_group_v(reinterpret_cast<const uint16_t*>(input + static_cast<size_t>(slot / topk) * kWidth),
                                                gate_signs, s_act, s_act_scale, wave);
    } else if (route < routes && lane < 8) {
        for (int t = 0; t < tiles_per_wave; ++t) output[route * kOut + (first_tile + t) * 8 + lane] = __float2bfloat16_rn(0.f);
    }
    __syncthreads();   // every wave passes every barrier, whether its route is live or not
    if (live) {
        const int* quads = reinterpret_cast<const int*>(s_act);
        const float* group_scale = s_act_scale;
        const unsigned* weights = reinterpret_cast<const unsigned*>(codes[expert]);
        const Bf* row_scale = scales[expert];
        #pragma unroll 1
        for (int t = 0; t < tiles_per_wave; ++t) {
            const int tile = first_tile + t;
            const unsigned* tile_words = weights + static_cast<size_t>(tile) * kTileWords + lane;
            // The next tile's first groups are requested behind this tile's last; the last tile of a wave asks for its own
            // first groups again (a few KB, still in the cache) so that the unrolled body has no branch.
            const unsigned* next_words = weights + static_cast<size_t>(t + 1 < tiles_per_wave ? tile + 1 : tile) * kTileWords + lane;
            // The row scale of the row this lane ends up holding, requested with the tile's first group.
            const int final_j = red16_row(lane);
            const float final_scale = lane < kTileRows
                ? __bfloat162float(row_scale[tile * 8 + (final_j & 7) + (final_j >> 3) * (kRows / 2)]) : 0.f;
            float sum[16] = {};
            #pragma unroll
            for (int g = 0; g < kGroups; ++g) {
                // Group g + kRing - 1 is requested before group g is consumed: this tile's, or the next tile's first.
                constexpr int ahead = kRing - 1;
                const bool in_tile = g + ahead < kGroups;
                const unsigned* from = (in_tile ? tile_words : next_words) + (in_tile ? g + ahead : g + ahead - kGroups) * kGroupWords;
                #pragma unroll
                for (int i = 0; i < 7; ++i) strip[(g + ahead) % kRing][i] = load(from + i * 32);
                accumulate_rows(std::make_integer_sequence<int, 16>{}, strip[g % kRing], table, quads[g * 32 + lane],
                                group_scale[g], sum);
            }
            const float total_row = red16(sum, lane);
            if (lane < kTileRows) {
                const int j = red16_row(lane);
                const Bf value = __float2bfloat16_rn(total_row * final_scale);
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
}  // namespace routed_persist
#endif  // SHIFTER_HIP_ROW_SCALES
