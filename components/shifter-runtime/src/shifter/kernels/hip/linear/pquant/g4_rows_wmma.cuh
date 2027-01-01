#pragma once
// gfx12 decode-window projection of untiled G4 rows (4/5/6-bit codes, one 2-bit append state per four
// weights, one BF16 scale per row) by up to sixteen BF16 activation columns, on native WMMA tiles.
//
// A block owns R x 16 rows; its K / 256 warps split K, warp w taking columns [256w, 256w + 256).
// WMMA lane (r = l & 15, h = l >> 4) holds row r's 128 consecutive weights [256w + 128h, +128) for
// every row tile, loaded straight into registers before any product, and decodes eight of them per
// WMMA step into the B operand (the exact integer values pquant_a16_sliced_body widens to BF16). The
// A operand lane holds activation column r over the same eight K positions, so the 16 x 16 result
// gives lane l rows l & 15 and columns 8h..8h+7, with no cross-lane exchange. Warps reduce through
// LDS in a fixed order. The products are exact; FP32 sums run in a different order than the
// emulated m16n8k16 path this replaces (validated by the A16 KL gate, D37).
//
#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/linear/pquant/head_planes.cuh"
#include "shifter/recipes/types/hip/native/core/pdl.cuh"
#include "shifter_quant/hip/packed_a16_sliced.cuh"
#include "shifter_quant/hip/linear_output.cuh"

#include <hip/hip_bf16.h>
#include <cstdint>
#include <utility>

namespace shifter_native::ops::detail::g4w {

typedef short v8s __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef unsigned v4u __attribute__((ext_vector_type(4)));

constexpr int kLaneWeights = 128;
// Waves per SIMD the register budget must allow (amdgpu_waves_per_eu): without a bound the
// scheduler hoists every activation load and decoded operand of the K loop (205 VGPRs at R = 1).
#ifndef G4W_WAVES
#define G4W_WAVES(Bits, R) ((Bits) == 16 || (Bits) == 108 || (R) == 2 ? 8 : 12)
#endif
constexpr int kWarpColumns = 2 * kLaneWeights;
// Bits == 106, 108: the output head's SQ6 or SQ8 rows in bit planes (head_planes.cuh).
template<int Bits> constexpr bool kPlanes = Bits > 100;
template<int Bits> constexpr int kCodeBits = kPlanes<Bits> ? Bits - 100 : Bits;

template<int Bits>
struct LaneRow {
    static constexpr int kWords = kLaneWeights * kCodeBits<Bits> / 32;
    unsigned words[kWords];
    unsigned states[2];
};

// Bits == 16: plain BF16 rows (no states).
template<int Bits, bool Streaming>
__device__ __forceinline__ void load_lane_row(LaneRow<Bits>& lane_row, const unsigned char* codes,
                                              const unsigned char* states, std::int64_t row, int k, int col) {
    const auto source = [&](int i) {
        if constexpr (kPlanes<Bits>)
            return reinterpret_cast<const v4u*>(head_planes::block_of<kCodeBits<Bits>>(codes, row / 16, col / kWarpColumns,
                int(row % 16) + col % kWarpColumns / kLaneWeights * 16, i));
        else return reinterpret_cast<const v4u*>(codes + (row * k + col) * Bits / 8) + i;
    };
#pragma unroll
    for (int i = 0; i < LaneRow<Bits>::kWords / 4; ++i) {
        const v4u v = Streaming ? __builtin_nontemporal_load(source(i)) : *source(i);
        lane_row.words[4 * i] = v.x;
        lane_row.words[4 * i + 1] = v.y;
        lane_row.words[4 * i + 2] = v.z;
        lane_row.words[4 * i + 3] = v.w;
    }
    if constexpr (Bits < 16 || Bits == 106) {
        const auto state = *reinterpret_cast<const uint2*>(states + (row * k + col) / 16);
        lane_row.states[0] = state.x;
        lane_row.states[1] = state.y;
    }
}

// Four codes starting at bit Bit of the lane's chunk, in the low 4 * Bits bits.
template<int Bits, int Bit>
__device__ __forceinline__ unsigned four_codes(const LaneRow<Bits>& lane_row) {
    constexpr int word = Bit / 32, shift = Bit % 32;
    if constexpr (shift + 4 * Bits <= 32) return lane_row.words[word] >> shift;
    else return __funnelshift_r(lane_row.words[word], lane_row.words[word + 1], shift);
}

// The BF16 bits of two exact small-integer floats: their high halves.
__device__ __forceinline__ unsigned bf16_pair(float lo, float hi) {
    return __builtin_amdgcn_perm(__float_as_uint(hi), __float_as_uint(lo), 0x07060302u);
}

// Four weights of one G4 group: value = 2^shift (2 sext(code) + (state & 1)), shift = state >> 1, the
// A1S1 append rule of channel_append_four without its byte bias. Every value is an integer of at most
// eight significant bits, so the FP32 form is exact and its high half is the exact BF16.
template<int Bits>
__device__ __forceinline__ void four_values(unsigned packed, unsigned state, unsigned& p01, unsigned& p23) {
    const unsigned shift = (state >> 1) & 1;
    const float gain = __uint_as_float(0x40000000u + (shift << 23));      // 2^(1 + shift)
    const float offset = float((state & 1) << shift);
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = fmaf(float(int(packed << (32 - (i + 1) * Bits)) >> (32 - Bits)), gain, offset);
    p01 = bf16_pair(v[0], v[1]);
    p23 = bf16_pair(v[2], v[3]);
}

// Eight weights [8s, 8s + 8) of the lane's chunk as BF16 pairs.
template<int Bits, int S>
__device__ __forceinline__ v4u decode_step(const LaneRow<Bits>& lane_row) {
    constexpr int g0 = 2 * S, g1 = 2 * S + 1;
    if constexpr (Bits == 16) {
        return v4u{lane_row.words[4 * S], lane_row.words[4 * S + 1], lane_row.words[4 * S + 2],
                   lane_row.words[4 * S + 3]};
    } else if constexpr (kPlanes<Bits>) {
        constexpr int Code = kCodeBits<Bits>;
        unsigned low, high;
        float a[4], b[4];
        head_planes::eight_codes<Code>(lane_row.words, S, low, high);
        const unsigned states = Code == 6 ? lane_row.states[g0 / 16] >> (2 * (g0 % 16)) : 0u;
        head_planes::four_floats<Code>(low, states & 3, a);
        head_planes::four_floats<Code>(high, states >> 2 & 3, b);
        return v4u{bf16_pair(a[0], a[1]), bf16_pair(a[2], a[3]), bf16_pair(b[0], b[1]), bf16_pair(b[2], b[3])};
    } else {
        unsigned p0, p1, p2, p3;
        four_values<Bits>(four_codes<Bits, 8 * S * Bits>(lane_row), lane_row.states[g0 / 16] >> (2 * (g0 % 16)),
                          p0, p1);
        four_values<Bits>(four_codes<Bits, (8 * S + 4) * Bits>(lane_row), lane_row.states[g1 / 16] >> (2 * (g1 % 16)),
                          p2, p3);
        return v4u{p0, p1, p2, p3};
    }
}

template<int Tokens>
constexpr int padded_tokens() { return Tokens <= 8 ? 8 : 16; }

template<int K, int Tokens, int R>
struct Shape {
    static_assert(K % kWarpColumns == 0 && Tokens >= 1 && Tokens <= 16 && (R == 1 || R == 2));
    static constexpr int kWarps = K / kWarpColumns;
    static_assert(kWarps >= 1 && kWarps <= 16);
    static constexpr int kThreads = kWarps * 32;
    static constexpr int kRows = R * 16;
    static constexpr int kPadded = padded_tokens<Tokens>();
    // Reserve the whole accumulator tile so each lane owns its stores, including unused columns.
    static constexpr int kTileColumns = 16;
    static constexpr int kSharedBytes = kWarps * kRows * kTileColumns * sizeof(float);
};

struct NoWait { __device__ __forceinline__ void operator()() const {} };
struct OwnRow { __device__ __forceinline__ int operator()(int place) const { return place; } };

// Row sums of one block: finish(local_row, sums) runs on threads [0, R * 16) with the FP32 dot of
// that row with each of the first Tokens columns, before any row scale.
// `row_at` names the stored row of a place. Rows past `rows` (a partial last tile) load row rows - 1 and are not finished.
template<int Bits, int K, int Tokens, int R, bool Streaming, class Finish, class Wait = NoWait, class Row = OwnRow>
__device__ __forceinline__ void rows_body(const __hip_bfloat16* x, int columns, const unsigned char* codes,
                                          const unsigned char* states, int row0, int rows, float* reduction,
                                          Finish finish, Wait wait = {}, Row row_at = {}) {
    using S = Shape<K, Tokens, R>;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = lane & 15, h = lane >> 4;
    const int col = warp * kWarpColumns + h * kLaneWeights;
    LaneRow<Bits> weights[R];
#pragma unroll
    for (int t = 0; t < R; ++t)
        load_lane_row<Bits, Streaming>(weights[t], codes, states, row_at(min(row0 + t * 16 + r, rows - 1)), K, col);
    // A link of a chain reads its weights while its predecessors run, and waits before the activations.
    wait();
    const bool live = r < columns && r < S::kPadded;
    const auto* activations = reinterpret_cast<const v4u*>(x + std::int64_t(live ? r : 0) * K + col);
    constexpr int kSteps = kLaneWeights / 8;
    // Every lane loads (dead lanes read column 0) and masks: WMMA needs all lanes active, and a
    // per-load branch around 16 loads costs more than the masking.
    const unsigned keep = live ? ~0u : 0u;
    v4u a[kSteps];
#pragma unroll
    for (int i = 0; i < kSteps; ++i) a[i] = activations[i] & keep;
    v8f acc[R];
#pragma unroll
    for (int t = 0; t < R; ++t) acc[t] = v8f{};
    // One step's decode and products at a time: left alone the scheduler decodes every step first.
    const auto step = [&]<int Step>() {
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int t = 0; t < R; ++t) {
            const v4u b = decode_step<Bits, Step>(weights[t]);
            acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                __builtin_bit_cast(v8s, a[Step]), __builtin_bit_cast(v8s, b), acc[t]);
        }
    };
    [&]<int... Steps>(std::integer_sequence<int, Steps...>) {
        (step.template operator()<Steps>(), ...);
    }(std::make_integer_sequence<int, kLaneWeights / 8>{});

    // Lane l holds row l & 15 of each tile for columns 8h + e. Store all columns:
    // guarding these stores lets the compiler sink WMMA into a lane-divergent branch.
#pragma unroll
    for (int t = 0; t < R; ++t) {
        auto* out = reduction + (warp * S::kRows + t * 16 + r) * S::kTileColumns + 8 * h;
        *reinterpret_cast<float4*>(out) = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        *reinterpret_cast<float4*>(out + 4) = make_float4(acc[t][4], acc[t][5], acc[t][6], acc[t][7]);
    }
    __syncthreads();
    if (threadIdx.x >= S::kRows || row0 + int(threadIdx.x) >= rows) return;
    float sums[Tokens] = {};
#pragma unroll
    for (int w = 0; w < S::kWarps; ++w) {
        const float* in = reduction + (w * S::kRows + threadIdx.x) * S::kTileColumns;
#pragma unroll
        for (int c = 0; c < Tokens; ++c) sums[c] += in[c];
    }
    finish(int(threadIdx.x), sums);
}

template<int Bits, int K, int Tokens, int R, bool Streaming>
__global__ __launch_bounds__(K / kWarpColumns * 32, G4W_WAVES(Bits, R))
void linear(PquantOperands p, LinearBf16Output out) {
    __shared__ float reduction[Shape<K, Tokens, R>::kSharedBytes / 4];
    const int row0 = blockIdx.x * Shape<K, Tokens, R>::kRows;
    rows_body<Bits, K, Tokens, R, Streaming>(p.x, p.tokens, p.codes, p.high, row0, p.rows, reduction,
        [&](int local, const float (&sums)[Tokens]) {
            const int row = row0 + local;
            const float scale = __bfloat162float(p.scales[row]);
#pragma unroll
            for (int c = 0; c < Tokens; ++c)
                if (c < p.tokens) out.store(row, c, sums[c] * scale);
        });
}

// Vocabulary head: columns 2c and 2c + 1 are the high and low BF16 parts of input column c.
template<int Bits, int K, int Tokens, int R, bool Streaming>
__global__ __launch_bounds__(K / kWarpColumns * 32, G4W_WAVES(Bits, R))
void head_parts(PquantOperands p, LinearBf16Output out) {
    __shared__ float reduction[Shape<K, Tokens, R>::kSharedBytes / 4];
    const int row0 = blockIdx.x * Shape<K, Tokens, R>::kRows;
    rows_body<Bits, K, Tokens, R, Streaming>(p.x, p.tokens, p.codes, p.high, row0, p.rows, reduction,
        [&](int local, const float (&sums)[Tokens]) {
            const int row = row0 + local;
            const float scale = __bfloat162float(p.scales[row]);
#pragma unroll
            for (int c = 0; 2 * c + 1 < Tokens; ++c)
                if (2 * c < p.tokens) out.store(row, c, (sums[2 * c] + sums[2 * c + 1]) * scale);
        });
}

// Two to four sibling banks of the same width and bit width, one block per R x 16 rows of a bank.
template<class Set, int Bits, int K, int Tokens, int R, bool Streaming>
__global__ __launch_bounds__(K / kWarpColumns * 32, G4W_WAVES(Bits, R))
void siblings(Set set, const __hip_bfloat16* x, int columns) {
    __shared__ float reduction[Shape<K, Tokens, R>::kSharedBytes / 4];
    constexpr int kRows = Shape<K, Tokens, R>::kRows;
    int block = blockIdx.x, bank = 0;
    while (block >= set.rows[bank] / kRows) {
        block -= set.rows[bank] / kRows;
        ++bank;
    }
    const auto packed = set.bank[bank];
    const int rows = set.rows[bank], row0 = block * kRows;
    const auto* scales = static_cast<const __hip_bfloat16*>(packed.scales);
    LinearBf16Output out{static_cast<__hip_bfloat16*>(set.outputs[bank]), rows};
    rows_body<Bits, K, Tokens, R, Streaming>(x, columns, packed.codes, packed.groups, row0, rows, reduction,
        [&](int local, const float (&sums)[Tokens]) {
            const int row = row0 + local;
            const float scale = __bfloat162float(scales[row]);
#pragma unroll
            for (int c = 0; c < Tokens; ++c)
                if (c < columns) out.store(row, c, sums[c] * scale);
        });
}

// BF16 rows [rows x K] by up to sixteen columns: out(row, c) = BF16(sum_k w[row][k] x[c][k]). Each
// column's sums are formed alike whatever the window width, so one-column and window projections
// of the same column agree bitwise.
template<int K, int Tokens>
__global__ __launch_bounds__(K / kWarpColumns * 32, G4W_WAVES(16, 1))
void bf16_window(const __hip_bfloat16* weight, const __hip_bfloat16* x, int columns, int rows,
                 LinearBf16Output out, shifter_native::pdl::ChainToken chain) {
    constexpr int Bits = 16;
    __shared__ float reduction[Shape<K, Tokens, 1>::kSharedBytes / 4];
    const int row0 = blockIdx.x * 16;
    rows_body<Bits, K, Tokens, 1, false>(x, columns, reinterpret_cast<const unsigned char*>(weight), nullptr,
        row0, rows, reduction, [&](int local, const float (&sums)[Tokens]) {
#pragma unroll
            for (int c = 0; c < Tokens; ++c)
                if (c < columns) out.store(row0 + local, c, sums[c]);
        }, [&] { shifter_native::pdl::chain_wait(chain); });
    shifter_native::pdl::chain_signal(chain);
}

} // namespace shifter_native::ops::detail::g4w
