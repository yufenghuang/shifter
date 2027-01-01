#include "hip/hip_runtime.h"
#include "shifter/regions/shared/hip/gdn_input/window_chain.h"
#include "shifter/kernels/hip/common/cuda/mma.cuh"
#include "shifter/kernels/hip/common/host/operands.h"
#include "shifter/kernels/hip/linear/pquant/a16_gemv.cuh"
#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/kernels/hip/linear/pquant/window_stream.cuh"
#include "shifter/kernels/hip/linear_attention/gated_delta_net/kernels/transition.cuh"
#include "shifter/kernels/hip/linear_attention/kernels/causal_conv.cuh"
#include "shifter/kernels/hip/normalization/rmsnorm/kernel/epilogue.cuh"
#include "shifter/recipes/types/hip/native/core/pdl.cuh"
#include "shifter/recipes/types/hip/native/core/platform.h"
#include "shifter_quant/hip/hadamard.cuh"
#include "shifter_quant/hip/pipeline.cuh"
#include <algorithm>
#include <stdexcept>

#ifndef GDN_CHAIN_STAMP
#define GDN_CHAIN_STAMP(point)       // a bench that includes this file records phase times here
#endif

namespace shifter_native::ops::detail {
namespace {
using B = __hip_bfloat16;
namespace gdn = gated_delta_net;
constexpr int kWidth = 2048, kInner = 4096, kChannels = 8192, kHeads = 32, kState = gdn::kStateDim;
constexpr int kTileRows = kWindowTileRows, kThreads = 512, kWarps = kThreads / 32, kSlots = 2;
constexpr int kInputTiles = kChannels / kTileRows, kGateTiles = kInner / kTileRows, kOutputTiles = kWidth / kTileRows;
constexpr int kControlTiles = 2 * kHeads / kTileRows, kParts = 4, kPartRows = kState / kParts, kReads = kParts * kHeads, kGroups = kInner / 512;
constexpr int kTileBytes = kTileRows * kWidth, kOutputBytes = kTileRows * kInner;
// Hand-off flags of one launch: a word a tile, then counters.
constexpr int kGateFlag = kInputTiles, kControlFlag = kGateFlag + kGateTiles, kReadFlag = kControlFlag + kControlTiles;
constexpr int kNormFlag = kReadFlag + kGroups, kNextTile = kNormFlag + 1, kFlags = kNextTile + 1;

struct ChainOperands {
    const B *x, *input_signs, *controls, *conv, *history, *gain, *output_signs, *input_scales, *output_scales;
    const unsigned char *input_codes, *output_codes;
    const float *log_a, *bias, *states;
    const std::int64_t* offsets;
    B *projected, *key_record, *value_record, *z, *y, *rotated, *out;
    uint2* gate_record;
    float *decay, *beta;
    unsigned* flags;                 // two sets of kFlags, then the arrival counter
    float eps, scale;
    int tokens, set;
};

// What the phases after the input projection keep, in the space of its activations. N: columns there is room for, 8 or 16.
template<int N>
struct ChainTail {
    union {
        struct {
            float q[N][kState], k[N][kState];   // unit length
            B v[N][kPartRows];
            float2 gates[N];
            float2 exchange[4][2][128];
        };
        WindowPartial<N> partial[kWarps];       // of the output projection, the last phase
    };
};
template<int N>
struct ChainShared {
    union {
        B x[kWindowColumns][kWidth];            // the first eight columns; more are read from global memory
        ChainTail<N> tail;
    };
    // One slot of input codes for each half of the warps, later one output tile. A slot whose codes are spent holds
    // the partial sums until its next request.
    unsigned char ring[kSlots][kTileBytes];
    std::uint64_t full[kSlots], output_full;
    int block, next[kSlots];
};
static_assert(sizeof(ChainTail<kGdnChainColumns>) <= sizeof(B) * kWindowColumns * kWidth);
static_assert(sizeof(ChainShared<kGdnChainColumns>) <= 101376, "the smallest shared memory of a card with grid dependencies");

#if SHIFTER_NATIVE_HAS_TMA && defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 900
__device__ __forceinline__ void prefetch(const void* source, int bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(source), "r"(bytes));
}
__device__ __forceinline__ unsigned acquire(const unsigned* word) {
    unsigned value;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(word) : "memory");
    return value;
}
__device__ __forceinline__ void release(unsigned* word) {
    __threadfence();
    atomicAdd(word, 1u);
}
__device__ __forceinline__ unsigned long long now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
// A whole warp waits until each lane's word reached its count. A hand-off that never comes is a fault, not a hang.
template<class Word>
__device__ __forceinline__ void await(Word word, unsigned mask_lanes) {
    const int lane = threadIdx.x % 32;
    const bool active = lane < int(mask_lanes);
    const auto ready = [&] {
        bool ok = true;
        if (active) { unsigned need; const unsigned* p = word(lane, need); ok = acquire(p) >= need; }
        return __all_sync(0xffffffffu, ok) != 0;
    };
    if (ready()) return;
    const auto start = now();
    while (!ready()) if (now() - start > 4000000000ull) __trap();
}
// The control MMA's sixteen K splits and its increasing FP32 merge, for one group of eight warps.
template<int N>
__device__ void control_tile(const ChainOperands& p, ChainShared<N>& s, int tile, int group) {
    const int id = threadIdx.x % 256, lane = id % 32, warp = id / 32, g = lane / 4, col = 2 * (lane % 4), first = tile * kTileRows;
    const auto load = [](const B* ptr) { return *reinterpret_cast<const unsigned*>(ptr); };
    auto* partial = reinterpret_cast<WindowPartial<>*>(s.ring[group]);
    #pragma unroll 1
    for (int base = 0; base < p.tokens; base += kWindowColumns) {
    float sums[kWindowColumns] = {};
    #pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        const int split = warp + 8 * half;
        float c[4]{};
        #pragma unroll
        for (int t = 0; t < 128; t += 16) {
            const int offset = split * 128 + t + col;
            const B* w = p.controls + (first + g) * kWidth + offset;
            unsigned x0 = 0, x1 = 0;
            if (base + g < p.tokens) {
                const B* x = base ? p.x + std::int64_t(base + g) * kWidth : s.x[g];
                x0 = load(x + offset); x1 = load(x + offset + 8);
            }
            common::mma_bf16(c[0], c[1], c[2], c[3], load(w), load(w + 8 * kWidth), load(w + 8), load(w + 8 * kWidth + 8), x0, x1);
        }
        keep(partial[warp], c);
        group_barrier(1 + group, 256);
        if (id < 16)
            #pragma unroll
            for (int t = 0; t < kWindowColumns; ++t)
                #pragma unroll
                for (int w = 0; w < 8; ++w) sums[t] += partial[w][id][t];
        group_barrier(1 + group, 256);
    }
    if (id < 16) {
        const int h = (first + id) % kHeads;
        for (int t = 0; t < min(kWindowColumns, p.tokens - base); ++t) {
            if (first < kHeads) p.decay[(base + t) * kHeads + h] = -expf(p.log_a[h]) * common::softplus(sums[t] + p.bias[h]);
            else p.beta[(base + t) * kHeads + h] = common::sigmoid(sums[t]);
        }
    }
    group_barrier(1 + group, 256);
    }
    if (!id) release(p.flags + p.set * kFlags + kControlFlag + tile);
}

template<rmsnorm::Epilogue Gate, int N>
__device__ void norm_rotate(const ChainOperands& p, ChainShared<N>& s, int group, int token, int rank) {
    // gdn_norm_rotate, one H512 group of one token on four warps.
    using Pair = __hip_bfloat162;
    const auto* y = reinterpret_cast<const Pair*>(p.y) + token * kWidth;
    const auto* z = reinterpret_cast<const Pair*>(p.z) + token * kWidth;
    const auto* gain = reinterpret_cast<const Pair*>(p.gain);
    const auto* signs = reinterpret_cast<const Pair*>(p.output_signs);
    auto* out = reinterpret_cast<Pair*>(p.rotated) + token * kWidth;
    const int id = threadIdx.x % 128, lane = id % 32, warp = id / 32, pair = group * 256 + warp * 64 + lane;
    const Pair ys[2] = {y[pair], y[pair + 32]}, zs[2] = {z[pair], z[pair + 32]};
    const Pair gains[2] = {gain[lane], gain[lane + 32]}, sign_pairs[2] = {signs[pair], signs[pair + 32]};
    const float2 a = __bfloat1622float2(ys[0]), b = __bfloat1622float2(ys[1]);
    const float sum = common::warp_reduce_sum(a.x*a.x + a.y*a.y + b.x*b.x + b.y*b.y);
    float inv = lane == 0 ? rsqrtf(sum * (1.f/128.f) + p.eps) : 0.f;
    inv = __shfl_sync(0xffffffffu, inv, 0);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float2 x = i ? b : a, w = __bfloat1622float2(gains[i]);
        const float2 g = __bfloat1622float2(zs[i]), sign = __bfloat1622float2(sign_pairs[i]);
        const float lo = float(__float2bfloat16_rn(rmsnorm::apply_epilogue<Gate>(x.x,inv,w.x,g.x))) * sign.x;
        const float hi = float(__float2bfloat16_rn(rmsnorm::apply_epilogue<Gate>(x.y,inv,w.y,g.y))) * sign.y;
        float2 h = {lo + hi, lo - hi};
        #pragma unroll
        for (int stride = 1; stride < 32; stride *= 2) {
            const float2 other = {__shfl_xor_sync(0xffffffffu,h.x,stride), __shfl_xor_sync(0xffffffffu,h.y,stride)};
            h = (lane & stride) ? make_float2(other.x-h.x,other.y-h.y) : make_float2(h.x+other.x,h.y+other.y);
        }
        s.tail.exchange[rank][i][id] = h;
    }
    group_barrier(1 + rank, 128);
    // H64 over a warp's two vectors, then H128 and H256 over the four warps.
    const auto h64 = [&](int i, int w) {
        const auto lo = s.tail.exchange[rank][0][w * 32 + lane], hi = s.tail.exchange[rank][1][w * 32 + lane];
        return i ? make_float2(lo.x-hi.x,lo.y-hi.y) : make_float2(lo.x+hi.x,lo.y+hi.y);
    };
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const auto a = h64(i,0), b = h64(i,1), c = h64(i,2), d = h64(i,3);
        const float2 low = (warp & 1) ? make_float2(a.x-b.x,a.y-b.y) : make_float2(a.x+b.x,a.y+b.y);
        const float2 high = (warp & 1) ? make_float2(c.x-d.x,c.y-d.y) : make_float2(c.x+d.x,c.y+d.y);
        const float2 h = (warp & 2) ? make_float2(low.x-high.x,low.y-high.y) : make_float2(low.x+high.x,low.y+high.y);
        out[pair + i*32] = __floats2bfloat162_rn(h.x*0.04419417382415922f, h.y*0.04419417382415922f);
    }
    group_barrier(1 + rank, 128);
}

// A quarter of one value head: convolution of its projected rows, the recurrence over the window and the read-out.
template<int N>
__device__ void recurrence(const ChainOperands& p, ChainShared<N>& s, int job, unsigned* flags) {
    const int head = job / kParts, quarter = job % kParts, key_head = head / 2, id = threadIdx.x, warp = id / 32, lane = id % 32;
    const int row0 = quarter * kPartRows, T = p.tokens;
    const std::int64_t offset = p.offsets[0];
    const B* history = p.history + offset / 2;
    const float* states = p.states + offset / 4 + std::int64_t(head) * kState * kState;
    constexpr int kRows = kPartRows / kWarps;           // state rows a warp owns
    __align__(16) float state[kRows][gdn::kQkPerLane];
    const int dv = row0 + warp * kRows, dqk = lane * gdn::kQkPerLane;
    #pragma unroll
    for (int r = 0; r < kRows; ++r) gdn::load_qk_lane(state[r], states + std::int64_t(dv + r) * kState, dqk);
    const bool channel = id < 2 * kState + kPartRows;
    const int part = id < kState ? 0 : id < 2 * kState ? 1 : 2, at = part == 2 ? id - 2 * kState : id % kState;
    const int row = part == 2 ? 4096 + head * kState + row0 + at : part * 2048 + key_head * kState + at;
    float past[3] = {}, w[4] = {};
    if (channel) {
        #pragma unroll
        for (int i = 0; i < 3; ++i) past[i] = float(history[i * kChannels + row]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = float(p.conv[i * kChannels + row]);
    }
    if (!warp)
        await([&](int l, unsigned& need) -> const unsigned* {
            need = 1;
            if (l < 8) return flags + key_head * 8 + l;
            if (l < 16) return flags + (2048 / kTileRows) + key_head * 8 + l - 8;
            if (l < 16 + kPartRows / kTileRows) return flags + (4096 / kTileRows) + (head * kState + row0) / kTileRows + l - 16;
            return flags + kControlFlag + (l == 16 + kPartRows / kTileRows ? 0 : 2) + head / kTileRows;
        }, 18 + kPartRows / kTileRows);
    __syncthreads();
    GDN_CHAIN_STAMP(4);
    // One round trip to memory for the whole window: every column's operands are requested before any is used.
    float input[N] = {}, gate = 0.f, forget = 0.f;
    const int gate_token = id - (2 * kState + kPartRows);
    const bool gates = gate_token >= 0 && gate_token < T;
    #pragma unroll
    for (int t = 0; t < N; ++t) if (channel && t < T) input[t] = float(p.projected[t * kChannels + row]);
    if (gates) { forget = p.decay[gate_token * kHeads + head]; gate = p.beta[gate_token * kHeads + head]; }
    if (channel) {
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            if (t >= T) break;
            const B value = causal_conv4_silu(w[0], w[1], w[2], w[3], past[0], past[1], past[2], input[t]);
            past[0] = past[1]; past[1] = past[2]; past[2] = input[t];
            if (part == 0) s.tail.q[t][at] = float(value);
            else if (part == 1) {
                s.tail.k[t][at] = float(value);
                if (!quarter && !(head & 1)) p.key_record[t * 2048 + key_head * kState + at] = value;
            } else {
                s.tail.v[t][at] = value;
                p.value_record[t * 4096 + head * kState + row0 + at] = value;
            }
        }
    } else if (gates) {
        s.tail.gates[gate_token] = make_float2(forget, gate);
        if (!quarter) p.gate_record[gate_token * kHeads + head] = make_uint2(__float_as_uint(forget), __float_as_uint(gate));
    }
    __syncthreads();
    // Each query and key is scaled to unit length once, by one warp.
    #pragma unroll 1
    for (int i = warp; i < 2 * N; i += kWarps) {
        if (i % N >= T) continue;
        auto* vector = i < N ? s.tail.q[i] : s.tail.k[i - N];
        __align__(16) float unit[gdn::kQkPerLane];
        gdn::load_qk_lane(unit, vector, dqk);
        gdn::normalize_qk_lane<true>(unit, lane);
        gdn::store_qk_lane(unit, vector, dqk);
    }
    __syncthreads();
    // apply_gdn_transition and readout_normalized_query, for the rows of this warp.
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        __align__(16) float key[gdn::kQkPerLane], query[gdn::kQkPerLane];
        gdn::load_qk_lane(key, s.tail.k[t], dqk);
        gdn::load_qk_lane(query, s.tail.q[t], dqk);
        const float alpha = expf(s.tail.gates[t].x), beta = s.tail.gates[t].y;
        float read = 0.f;
        #pragma unroll
        for (int r = 0; r < kRows; ++r) {
            float sum = 0.f;
            #pragma unroll
            for (int c = 0; c < gdn::kQkPerLane; ++c) sum += state[r][c] * key[c];
            sum = common::warp_sum<32>(sum);
            const float delta = beta * (float(s.tail.v[t][warp * kRows + r]) - alpha * sum);
            float out = 0.f;
            #pragma unroll
            for (int c = 0; c < gdn::kQkPerLane; ++c) {
                state[r][c] = alpha * state[r][c] + delta * key[c];
                out += state[r][c] * query[c];
            }
            out = common::warp_sum<32>(out);
            if (lane == r) read = out;
        }
        if (lane < kRows) p.y[t * kInner + head * kState + dv + lane] = __float2bfloat16(read * p.scale);
    }
    __syncthreads();
    GDN_CHAIN_STAMP(5);
    if (!id) release(flags + kReadFlag + head / 4);
}
#endif

template<rmsnorm::Epilogue Gate, int N>
__global__ __launch_bounds__(kThreads, 1) void gdn_window_chain(const __grid_constant__ ChainOperands p) {
#if SHIFTER_NATIVE_HAS_TMA && defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 900
    extern __shared__ __align__(128) unsigned char storage[];
    auto& s = *reinterpret_cast<ChainShared<N>*>(storage);
    const int id = threadIdx.x, warp = id >> 5, lane = id & 31, G = gridDim.x, T = p.tokens;
    if (!id) {
        #pragma unroll
        for (int i = 0; i < kSlots; ++i) common::cta_mbarrier_init(&s.full[i], 1);
        common::cta_mbarrier_init(&s.output_full, 1);
        common::cta_mbarrier_fence_init();
        // The first blocks to arrive take the rows the recurrence waits for.
        s.block = atomicInc(p.flags + 2 * kFlags, unsigned(G - 1));
    }
    __syncthreads();
    const int b = s.block;
    GDN_CHAIN_STAMP(0);
    auto* const flags = p.flags + p.set * kFlags;
    // Blocks take input tiles as they finish others, the recurrence's rows first.
    const int readers = min(kReads, G - 2 * N), others = G - readers;
    constexpr int kTiles = kInputTiles + kGateTiles;
    const auto fetch = [&](int slot, int tile) {
        request(s.ring[slot], p.input_codes + std::int64_t(tile) * kTileBytes, kTileBytes, &s.full[slot]);
    };
    // Weights and state do not depend on the kernel before this one.
    const bool controls = b < kControlTiles;          // the second half of these blocks projects controls first
    if (!id) for (int k = 0; k < (controls ? 1 : kSlots); ++k) fetch(k, 2 * b + k);
    // The tiles after those wait in L2: memory is idle until the kernel ahead ends.
    if (warp == 2 && lane < kSlots) {
        const int later = 2 * (G + b) + lane;
        if (later < kTiles) prefetch(p.input_codes + std::int64_t(later) * kTileBytes, kTileBytes);
    }
    pdl::wait_for_dependencies();
    if (!id) pdl::trigger_dependents();
    GDN_CHAIN_STAMP(1);
    if (!b) for (int i = id; i < kFlags; i += kThreads) p.flags[(1 - p.set) * kFlags + i] = 0;   // the next launch's set
    if (id == 32 && b >= others) {
        const auto* states = p.states + p.offsets[0] / 4;
        for (int j = b - others; j < kReads; j += readers)
            prefetch(states + std::int64_t(j) * kState * kPartRows, kState * kPartRows * 4);
    }
    for (int job = warp; job < min(T, kWindowColumns) * (kWidth / 512); job += kWarps) {
        const int token = job / (kWidth / 512), base = job % (kWidth / 512) * 512;
        float v[16];
        if (p.input_signs) {
            signed_h512_warp<512>([&](int c) { return __bfloat162float(p.x[std::int64_t(token) * kWidth + base + c]); },
                                  p.input_signs + base, v);
            #pragma unroll
            for (int i = 0; i < 16; ++i) s.x[token][base + i * 32 + lane] = __float2bfloat16_rn(v[i]);
        } else
            #pragma unroll
            for (int i = 0; i < 16; ++i) s.x[token][base + i * 32 + lane] = p.x[std::int64_t(token) * kWidth + base + i * 32 + lane];
    }
    __syncthreads();
    GDN_CHAIN_STAMP(2);
    // ---- input rows and controls
    const int group = warp >> 3, gid = id & 255, gwarp = warp & 7;
    if (group && controls) {
        for (int tile = b; tile < kControlTiles; tile += G) control_tile(p, s, tile, group);
        if (!gid) fetch(1, 2 * b + 1);
    }
    int tile = 2 * b + group;
    #pragma unroll 1
    for (unsigned round = 0; tile < kTiles; ++round) {
        const int slot = group;
        // Asked for early: the number is back before this tile is done.
        const int next = gid ? 0 : 2 * G + int(atomicAdd(flags + kNextTile, 1u));
        common::cta_mbarrier_wait(&s.full[slot], round & 1u);
        float c[2][4] = {};
        window_product<kWidth>(s.ring[slot], [&](int t) { return s.x[t]; }, gwarp, T, c[0]);
        if constexpr (N > kWindowColumns)
            window_product<kWidth>(s.ring[slot], [&](int t) { return p.x + std::int64_t(kWindowColumns + t) * kWidth; }, gwarp,
                                   T - kWindowColumns, c[1]);
        auto* partial = reinterpret_cast<WindowPartial<N>*>(s.ring[slot]);
        group_barrier(1 + group, 256);
        keep(partial[gwarp], c[0]);
        if constexpr (N > kWindowColumns) keep(partial[gwarp], c[1], kWindowColumns);
        group_barrier(1 + group, 256);
        if (gid < kTileRows * N) {
            const int r = gid / N, t = gid % N, row = tile * kTileRows + r;
            if (t < T) {
                float sum = 0.f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) sum += partial[w][r][t];
                const B value = __float2bfloat16_rn(sum * output_scale<kWidth>(p.input_scales, row));
                if (row < kChannels) p.projected[std::int64_t(t) * kChannels + row] = value;
                else p.z[std::int64_t(t) * kInner + row - kChannels] = value;
            }
        }
        if (!gid) s.next[group] = next;
        group_barrier(1 + group, 256);
        if (!gid) {
            if (next < kTiles) fetch(slot, next);
            release(flags + tile);
        }
        tile = s.next[group];
        group_barrier(1 + group, 256);
    }
    __syncthreads();
    GDN_CHAIN_STAMP(3);
    // ---- the output rows load behind the recurrence
    const auto fetch_output = [&](int tile) {
        request(s.ring[0], p.output_codes + std::int64_t(tile) * kOutputBytes, kOutputBytes, &s.output_full);
    };
    if (!id && b < kOutputTiles) fetch_output(b);
    if (b >= others) for (int job = b - others; job < kReads; job += readers) recurrence(p, s, job, flags);
    // ---- norm and rotation: four H512 groups of one token at a time
    for (int job = b; job < 2 * T; job += others) {
        if (b >= others) break;
        const int rank = warp >> 2, h512 = 4 * (job & 1) + rank;
        if (!(warp & 3))
            await([&](int l, unsigned& need) -> const unsigned* {
                need = 1;
                return flags + kGateFlag + h512 * 32 + l;
            }, 32);
        if (!(warp & 3)) await([&](int, unsigned& need) -> const unsigned* { need = 4 * kParts; return flags + kReadFlag + h512; }, 1);
        group_barrier(1 + rank, 128);
        GDN_CHAIN_STAMP(6);
        norm_rotate<Gate>(p, s, h512, job >> 1, rank);
        __syncthreads();
        GDN_CHAIN_STAMP(7);
        if (!id) release(flags + kNormFlag);
    }
    // ---- output projection
    unsigned phase = 0;
    for (int tile = b; tile < kOutputTiles; tile += G) {
        if (!warp && !phase) await([&](int, unsigned& need) -> const unsigned* { need = 2 * T; return flags + kNormFlag; }, 1);
        __syncthreads();
        GDN_CHAIN_STAMP(8);
        common::cta_mbarrier_wait(&s.output_full, phase & 1u);
        __syncthreads();
        GDN_CHAIN_STAMP(9);
        #pragma unroll
        for (int base = 0; base < N; base += kWindowColumns) {
            float c[4] = {};
            window_product<kInner>(s.ring[0], [&](int t) { return p.rotated + std::int64_t(base + t) * kInner; }, warp, T - base, c);
            keep(s.tail.partial[warp], c, base);
        }
        __syncthreads();
        if (!id && tile + G < kOutputTiles) fetch_output(tile + G);
        if (id < kTileRows * N) {
            const int r = id / N, t = id % N, row = tile * kTileRows + r;
            if (t < T) {
                float sum = 0.f;
                #pragma unroll
                for (int w = 0; w < kWarps; ++w) sum += s.tail.partial[w][r][t];
                p.out[std::int64_t(t) * kWidth + row] = __float2bfloat16_rn(sum * output_scale<kInner>(p.output_scales, row));
            }
        }
        ++phase;
        __syncthreads();
        GDN_CHAIN_STAMP(10);
    }
#endif
}
} // namespace

std::size_t gdn_window_chain_flag_bytes() { return (2 * kFlags + 1) * sizeof(unsigned); }

bool gdn_window_chain_supported(const GdnWindowChain& c, const DeviceCapabilities& device) {
    const auto rows = [](const Weight* w, int n, int k) {
        return w && w->qtype == QType::PQ_INT8_CHANNEL_BF16 && w->n == n && w->k == k && w->unit_pquant_input_scales &&
               w->narrow_window_mma && !w->pre_rotation_scales && !w->a4_offsets && w->qdata &&
               reinterpret_cast<std::uintptr_t>(w->qdata) % 16 == 0;
    };
#if SHIFTER_NATIVE_HAS_TMA
    return pdl::supported(device.capability) && device.multiprocessors >= 32 && c.x.ne[0] == kWidth && c.x.is_contiguous() &&
           c.x.ne[1] >= 1 && c.x.ne[1] <= kGdnChainColumns && rows(c.input, kChannels + kInner, kWidth) &&
           rows(c.output, kWidth, kInner) && c.output->rotation_signs && c.out.is_contiguous();
#else
    return false;
#endif
}

void launch_gdn_window_chain(const GdnWindowChain& c, void* flags, int ordinal, CudaExecutionView execution) {
    const auto stream = execution.stream();
    const auto in = pquant_operands(c.x, *c.input), out = pquant_operands(c.rotated, *c.output);
    const auto bf = [](const Tensor& t) { return static_cast<B*>(t.data); };
    const ConstStateFieldView conv = c.state.conv, recurrent = c.state.recurrent;
    ChainOperands p{};
    p.x = bf(c.x);
    p.input_signs = static_cast<const B*>(c.input->rotation_signs);
    p.controls = static_cast<const B*>(c.controls);
    p.conv = bf(c.conv);
    p.history = common::operand::state_field_base<const B>(conv);
    p.gain = bf(c.gain);
    p.output_signs = static_cast<const B*>(c.output->rotation_signs);
    p.input_scales = in.scales;
    p.output_scales = out.scales;
    p.input_codes = in.codes;
    p.output_codes = out.codes;
    p.log_a = static_cast<const float*>(c.log_a.data);
    p.bias = static_cast<const float*>(c.bias.data);
    p.states = common::operand::state_field_base<const float>(recurrent);
    p.offsets = static_cast<const std::int64_t*>(recurrent.records.byte_offsets.data);
    p.projected = bf(c.record.conv);
    p.key_record = bf(c.record.key);
    p.value_record = bf(c.record.value);
    p.gate_record = static_cast<uint2*>(c.record.gate.data);
    p.z = bf(c.z);
    p.y = bf(c.y);
    p.rotated = bf(c.rotated);
    p.out = bf(c.out);
    p.decay = static_cast<float*>(c.decay.data);
    p.beta = static_cast<float*>(c.beta.data);
    p.flags = static_cast<unsigned*>(flags);
    p.eps = c.eps;
    p.scale = c.scale;
    p.tokens = c.x.ne[1];
    p.set = ordinal & 1;
    // Consecutive chains alternate between two flag sets, and each clears the other's. The first starts from clean ones.
    if (!ordinal) CUDA_CHECK(hipMemsetAsync(flags, 0, gdn_window_chain_flag_bytes(), stream));
    if (p.tokens > kWindowColumns && p.input_signs) {          // too wide for shared memory: every block reads the rotated rows
        Tensor rotated = c.rotated_x;
        rotate_pquant_bf16_input(c.x, *c.input, rotated, stream);
        p.x = bf(rotated);
        p.input_signs = nullptr;
    }
    const auto launch = [&]<rmsnorm::Epilogue Gate>() {
        constexpr int bytes = sizeof(ChainShared<kGdnChainColumns>);
        const auto kernel = p.tokens <= kWindowColumns ? gdn_window_chain<Gate, kWindowColumns> : gdn_window_chain<Gate, kGdnChainColumns>;
        CUDA_CHECK(hipFuncSetAttribute(reinterpret_cast<const void*>(kernel), hipFuncAttributeMaxDynamicSharedMemorySize, bytes));
        CUDA_CHECK(pdl::launch_dependent({dim3(execution.multiprocessor_count()), dim3(kThreads), bytes, stream}, kernel, p));
    };
    if (c.sigmoid) launch.template operator()<rmsnorm::Epilogue::SigmoidGated>();
    else launch.template operator()<rmsnorm::Epilogue::SiluGated>();
}
} // namespace shifter_native::ops::detail
