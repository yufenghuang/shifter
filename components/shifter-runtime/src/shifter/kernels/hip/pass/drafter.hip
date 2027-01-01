// The DFlash2 drafter's kernels. Taken from Radiance (Apache License 2.0; see LICENSE and NOTICE) and changed for Shifter:
//   product          r4d_gemm_i8a8.hip, gemm_i8_kpar_accum / _body / _gated_kernel: a block is one 16-row weight tile, its waves split K, the
//                    first weights are in flight before the wait. Changed: the weight decode (SQ4 groups, SQ8 or BF16 instead of INT8 with
//                    a scale for every 128 columns), one activation scale a row, so the whole sum is INT32; at most eight tokens; the
//                    gated form leaves the quantiser to `quantise_rows`, whose one scale needs the whole row.
//   prepare, finish  r4d_dflash_conv_fused.hip: convolution + rotation + quantiser, and convolution + residual + norm. Changed: H512 with the
//                    file's signs, one scale a row, sixteen columns a lane so that nothing crosses LDS, `finish` also quantises for the
//                    product behind it.
//   head_norms, store_context  gen_qkv_norm_rope.hip with its INT8 cache (`kv_put`), a wave a head.
//   attention        r4d/r4d_attn_decode.h: the windowed decode kernel and its merge, launched as r4d_attn_paged_h128_gqa8w.hip does. The
//                    pages are a ring of 256 blocks behind a constant block table.
//   top-32           r4d/gen_rowtopk.h, launched as gen_rowtopk_bf16.hip does for a plane wider than 32768 columns.
//   rerank           gen_rowtopk_bf16.hip, gen_logit_rerank. Changed: the weight decode (Shifter's packed head rows, in their H512 basis).
//   select_path      gen_dflash_select_bf16.hip. Changed: it also returns the share and the lead of every choice.
//   the draft head   propose: the scores of the base vocabulary and of a sequence's context rows from their 2-bit proxy (draft_head.cuh), INT8
//                    rows with one scale, sums in INT32. The control scores every token from the top two bits of the target's own head
//                    (linear/pquant/head_planes.cuh). Only the experiment's container (`grouped`) brings a 2-bit head of its own, which
//                    r4d/gen_quant_act_i8.h and r4d/r4d_gemm_w2a8.h multiply.
#include "drafter.h"
#include "drafter-i8.h"
#include "shifter/native/host/draft_tree.h"
#include "shifter/kernels/hip/linear/pquant/packed_codes.cuh"
#include "shifter/kernels/hip/linear/pquant/head_planes.cuh"
#include "shifter_quant/hip/mma.cuh"
#include "shifter/recipes/types/hip/native/core/chain.h"

#include <hip/hip_runtime.h>
#include <algorithm>

#include "gen_quant_act_i8.h"
#include "gen_rowtopk.h"
#include "r4d_attn_decode.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "r4d_gemm_w2a8.h"

namespace shifter_native::ops::pass {
namespace drafter {

using Half = std::uint16_t;
using Codes = r4d_u32x4;
typedef int Frag8 __attribute__((ext_vector_type(2)));
typedef int Sum8 __attribute__((ext_vector_type(8)));
typedef __bf16 Frag16 __attribute__((ext_vector_type(8)));

constexpr int H = 2048, FF = 6144, Heads = 16, KvHeads = 2, HD = 128, Rows = kDraftRows, Layers = kDraftLayers, Qkv = 2560, Taps = Layers * H;
constexpr int Ring = kDraftRing, Page = 16, Pages = Ring / Page, Window = 2048, TopK = kDraftTopK, Wide = kDraftWide, Rank = 256, Steps = kDraftSteps;
constexpr float Eps = 1e-6f, Low = -3.0e38f, H512Scale = 0.04419417382415922f;

__device__ __forceinline__ float bf(Half v) { return bf16_to_f32(v); }
__device__ __forceinline__ Half rb(float v) { return f32_to_bf16(v); }
__device__ __forceinline__ int lane_of() { return threadIdx.x & 31; }
__device__ __forceinline__ int wave_of() { return threadIdx.x >> 5; }
__device__ __forceinline__ int wave_sum_int(int v) {
    v += int(r4d_xor_lane_u32<16>(unsigned(v))); v += int(r4d_xor_lane_u32<8>(unsigned(v))); v += int(r4d_xor_lane_u32<4>(unsigned(v)));
    v += int(r4d_xor_lane_u32<2>(unsigned(v))); v += int(r4d_xor_lane_u32<1>(unsigned(v)));
    return v;
}

__device__ __forceinline__ int history(const DraftStep& s) { return s.record ? s.record->end : s.hist; }

// ---- the input of a product ----

struct Operand {
    void* values;                  // INT8 or bf16 [rows][width]
    float* scales;                 // INT8: one a row
    const std::int8_t* signs;      // of the H512 basis, or null
    bool int8;
};

__device__ __forceinline__ void load16(const Half* p, float (&v)[16]) {
    const Codes a = *reinterpret_cast<const Codes*>(p), b = *reinterpret_cast<const Codes*>(p + 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) { v[2 * i] = bf16w_lo(a[i]); v[2 * i + 1] = bf16w_hi(a[i]); v[8 + 2 * i] = bf16w_lo(b[i]); v[9 + 2 * i] = bf16w_hi(b[i]); }
}
__device__ __forceinline__ void store16(Half* p, const float (&v)[16]) {
    Codes a, b;
#pragma unroll
    for (int i = 0; i < 4; ++i) { a[i] = bf16x2_rne(v[2 * i], v[2 * i + 1]); b[i] = bf16x2_rne(v[8 + 2 * i], v[9 + 2 * i]); }
    *reinterpret_cast<Codes*>(p) = a;
    *reinterpret_cast<Codes*>(p + 8) = b;
}
// A wave holds 512 columns of the row, sixteen a lane; the `W` waves of the block hold all of it.
template <int W>
__device__ __forceinline__ void write_operand(const Operand& to, int row, int at, float (&v)[16], float* peaks) {
    if (to.signs) {
        const Codes s = *reinterpret_cast<const Codes*>(to.signs + at);
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = __uint_as_float(__float_as_uint(v[i]) ^ (s[i / 4] >> (i % 4 * 8) << 24 & 0x80000000u));
        r4d_fwht_wave<512>(v, lane_of());
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] *= H512Scale;
    }
    if (!to.int8) return store16(static_cast<Half*>(to.values) + std::int64_t(row) * W * 512 + at, v);
    float peak = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) peak = fmaxf(peak, fabsf(v[i]));
    peak = r4d_wave_max(peak);
    if (!lane_of()) peaks[wave_of()] = peak;
    lds_barrier();
#pragma unroll
    for (int i = 0; i < W; ++i) peak = fmaxf(peak, peaks[i]);
    const float scale = peak > 0 ? peak * (1.0f / 127.0f) : 1.0f, inverse = 1.0f / scale;
    if (!threadIdx.x) to.scales[row] = scale;
    Codes q;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned word = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) word |= (unsigned(int(rintf(fminf(fmaxf(v[4 * i + b] * inverse, -127.0f), 127.0f)))) & 255u) << 8 * b;
        q[i] = word;
    }
    *reinterpret_cast<Codes*>(static_cast<std::int8_t*>(to.values) + std::int64_t(row) * W * 512 + at) = q;
}
template <int W>
__global__ __launch_bounds__(W * 32) void quantise_rows(const Half* x, Operand to, R4dTail) {
    __shared__ float peaks[W];
    r4d_chain_wait();
    const int at = wave_of() * 512 + lane_of() * 16;
    float v[16];
    load16(x + std::int64_t(blockIdx.x) * W * 512 + at, v);
    write_operand<W>(to, blockIdx.x, at, v, peaks);
    r4d_chain_done();
}

// Hidden rows in the head's basis, as bf16 for the exact scores and as INT8 with one scale for the screen.
__global__ __launch_bounds__(128) void hidden_rows(const Half* x, Operand exact, Operand coded, R4dTail) {
    __shared__ float peaks[4];
    r4d_chain_wait();
    const int at = wave_of() * 512 + lane_of() * 16;
    float v[16];
    load16(x + std::int64_t(blockIdx.x) * H + at, v);
    write_operand<4>(exact, blockIdx.x, at, v, peaks);          // leaves the rotated values in v
    write_operand<4>(coded, blockIdx.x, at, v, peaks);
    r4d_chain_done();
}

typedef std::uint32_t u32x4_a8 __attribute__((ext_vector_type(4), aligned(8)));

// ---- products ----

enum class Stored { Sq4, Int8, Bf16 };
template <Stored S> constexpr int kUnits = S == Stored::Sq4 ? kDraftUnitsSq4 : S == Stored::Int8 ? kDraftUnitsInt8 : kDraftUnitsBf16;
// Columns a wave has in flight at a time.
template <Stored S> constexpr int kStep = S == Stored::Sq4 ? 512 : S == Stored::Int8 ? 256 : 128;
template <Stored S> constexpr int kLoads = S == Stored::Sq4 ? 9 : 8;

__device__ __forceinline__ Sum8 multiply(Frag8 a, Frag8 b, Sum8 c) { return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false); }

// out[token][row] = sum_k w[row][k] x[token][k] for `Tokens` tokens a block: the eight of one sequence, or sixteen of two. Glu: the matrix
// holds `rows` gate rows, then `rows` up rows; the output is silu(gate) * up.
template <Stored S, int K, int KW, bool Glu, int Tokens = Rows>
__global__ __launch_bounds__(KW * (Glu ? 64 : 32)) void product(const std::uint8_t* weights, const float* scales, Operand in, Half* out,
                                                                int rows, R4dTail) {
    constexpr int Parts = Glu ? 2 * KW : KW, PerTile = 512 / kStep<S>, N = K / 512 / KW * PerTile;
    static_assert(K % (512 * KW) == 0);
    using Sum = std::conditional_t<S == Stored::Bf16, v8f, Sum8>;
    using Value = std::conditional_t<S == Stored::Bf16, float, int>;
    __shared__ __align__(16) Value sums[Parts][32][8];
    const int lane = lane_of(), wave = wave_of(), part = wave % KW, up = wave / KW, token = lane & 15, half = lane >> 4;
    const int tile = blockIdx.x + up * (rows / 16);
    const auto* tiles = weights + std::int64_t(tile) * (K / 512) * kUnits<S> * 512 + lane * 16;
    const auto column = [&](int n) { return (part + n / PerTile * KW) * 512 + n % PerTile * kStep<S>; };
    const auto load = [&](Codes (&w)[kLoads<S>], int n) {
        const auto* from = tiles + (std::int64_t(column(n) / 512) * kUnits<S> + (S == Stored::Sq4 ? 0 : n % PerTile * kLoads<S>)) * 512;
#pragma unroll
        for (int i = 0; i < kLoads<S>; ++i) w[i] = __builtin_nontemporal_load(reinterpret_cast<const Codes*>(from + i * 512));
    };
    // INT8: 16 bytes every 32 columns, of which the other half of the wave gets eight. BF16: this lane's eight of every 16 columns.
    constexpr int XLoads = S == Stored::Bf16 ? kStep<S> / 16 : kStep<S> / 32;
    const int first = Tokens > Rows ? int(blockIdx.y) * Tokens : 0, row = first + min(token, Tokens - 1);
    const auto load_x = [&](Codes (&x)[XLoads], int n) {
        const auto* from = static_cast<const std::uint8_t*>(in.values);
        from += S == Stored::Bf16 ? (std::int64_t(row) * K + column(n) + half * 8) * 2 : std::int64_t(row) * K + column(n) + half * 16;
#pragma unroll
        for (int i = 0; i < XLoads; ++i) x[i] = *reinterpret_cast<const Codes*>(from + i * 32);
    };
    Codes w[kLoads<S>], next_w[kLoads<S>], x[XLoads], next_x[XLoads];
    load(w, 0);
    r4d_u32x4 gains[2];
    if constexpr (S != Stored::Bf16) {
        const auto* from = reinterpret_cast<const Codes*>(scales + tile * 16 + half * 8);
        gains[0] = from[0]; gains[1] = from[1];
    }
    r4d_chain_wait();
    load_x(x, 0);
    float gain = 1;
    if constexpr (S != Stored::Bf16) gain = in.scales[row];
    Sum acc{};
#pragma unroll
    for (int n = 0; n < N; ++n) {
        if (n + 1 < N) { load(next_w, n + 1); load_x(next_x, n + 1); }
        if constexpr (S == Stored::Bf16) {
#pragma unroll
            for (int i = 0; i < kStep<S> / 16; ++i)
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(Frag16, w[i]), __builtin_bit_cast(Frag16, x[i]), acc);
        } else {
#pragma unroll
            for (int p = 0; p < XLoads; ++p) {
                const unsigned r0 = r4d_xor_lane_u32<16>(half ? x[p][0] : x[p][2]), r1 = r4d_xor_lane_u32<16>(half ? x[p][1] : x[p][3]);
                Frag8 b[2];
                b[0][0] = int(half ? r0 : x[p][0]); b[0][1] = int(half ? r1 : x[p][1]);
                b[1][0] = int(half ? x[p][2] : r0); b[1][1] = int(half ? x[p][3] : r1);
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int f = 2 * p + t;            // sixteen columns
                    Frag8 a;
                    if constexpr (S == Stored::Int8) { a[0] = int(w[f / 2][f % 2 * 2]); a[1] = int(w[f / 2][f % 2 * 2 + 1]); }
                    else {
                        const unsigned word = w[f / 4][f % 4], states = w[8][f / 8] >> (f % 8 * 4);
                        a[0] = int(packed::packed_group<4>(word, states & 3)); a[1] = int(packed::packed_group<4>(word >> 16, states >> 2 & 3));
                    }
                    acc = multiply(a, b[t], acc);
                }
            }
        }
        if (n + 1 < N) {
#pragma unroll
            for (int i = 0; i < kLoads<S>; ++i) w[i] = next_w[i];
#pragma unroll
            for (int i = 0; i < XLoads; ++i) x[i] = next_x[i];
        }
    }
    // acc[j]: output row half * 8 + j of token `token`
    // Every lane stores, whatever its token: a matrix instruction moved under a condition on the lane would lose rows of the weights.
    const int slot = lane;
#pragma unroll
    for (int j = 0; j < 8; ++j) sums[wave][slot][j] = acc[j];
    lds_barrier();
    // The first wave of either matrix adds its parts; for Glu the up wave leaves the result in LDS for the gate wave.
    __shared__ __align__(16) float ups[Glu ? 32 : 1][8];
    float y[8];
    if (part == 0 && token < Tokens) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            Value total = 0;
#pragma unroll
            for (int p = 0; p < KW; ++p) total += sums[up * KW + p][slot][j];
            y[j] = float(total) * gain;
            if constexpr (S != Stored::Bf16) y[j] *= __uint_as_float(gains[j / 4][j % 4]);
            if constexpr (Glu) { y[j] = bf(rb(y[j])); if (up) ups[slot][j] = y[j]; }
        }
    }
    if constexpr (Glu) lds_barrier();
    if (wave == 0 && token < Tokens) {
        if constexpr (Glu)
#pragma unroll
            for (int j = 0; j < 8; ++j) y[j] = y[j] / (1.0f + expf(-y[j])) * ups[slot][j];
        Codes packed;
#pragma unroll
        for (int i = 0; i < 4; ++i) packed[i] = bf16x2_rne(y[2 * i], y[2 * i + 1]);
        *reinterpret_cast<Codes*>(out + std::int64_t(first + token) * rows + blockIdx.x * 16 + half * 8) = packed;
    }
    r4d_chain_done();
}

// ---- pointwise: a wave holds 512 columns of a row, sixteen a lane ----

template <int W>
__device__ __forceinline__ float row_norm(const float (&v)[16], float* parts) {
    float sum = 0;
#pragma unroll
    for (float x : v) sum += x * x;
    sum = r4d_wave_sum(sum);
    if (!lane_of()) parts[wave_of()] = sum;
    lds_barrier();
    sum = 0;
#pragma unroll
    for (int i = 0; i < W; ++i) sum += parts[i];
    return rsqrtf(sum / (W * 512) + Eps);
}
__device__ __forceinline__ void write_normed(float (&v)[16], const Half* weight, Half* out, const Operand& to, int row, int at, float* parts) {
    const float scale = row_norm<4>(v, parts);
    float w[16];
    load16(weight + at, w);
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = bf(rb(v[i] * scale * w[i]));
    store16(out + row * H + at, v);
    lds_barrier();                       // `parts` is used again
    if (to.values) write_operand<4>(to, row, at, v, parts);
}
// One tap of the drafter's features: rows of the positions hist - 8 .. hist - 1.
__device__ __forceinline__ void gather_tap(const Half* ring, const DraftStep& step, int row, Half* out) {
    const int tap = blockIdx.x, position = history(step) - Rows + row;
    const bool live = position >= step.first && position >= 0;
    const auto* from = reinterpret_cast<const uint4*>(ring + (std::int64_t(tap) * Ring + (position & (Ring - 1))) * H) + threadIdx.x;
    reinterpret_cast<uint4*>(out + tap * H)[threadIdx.x] = live ? *from : make_uint4(0, 0, 0, 0);
}
// The context that the attention walks: only distances count, so a long one stays inside the block table.
__host__ __device__ __forceinline__ int walked(int hist) {
    const int end = hist + Rows;
    return end < 2 * kDraftRing ? end : end - (end / kDraftRing - 1) * kDraftRing;
}
// What the attention may walk of a sequence: its length, and the first position with a context, both as `walked` counts them.
__device__ __forceinline__ void tell_walk(int* used, int b, const DraftStep& step) {
    const int hist = history(step), end = walked(hist);
    used[b] = end;
    used[kDraftBatch + b] = max(step.first - (hist + Rows - end), 0);
}
__global__ __launch_bounds__(256) void gather_taps(const Half* ring, DraftStep step, int* used, Half* out, R4dTail) {
    r4d_chain_wait();
    if (!threadIdx.x && !blockIdx.x && !blockIdx.y) tell_walk(used, 0, step);
    gather_tap(ring, step, blockIdx.y, out + blockIdx.y * Taps);
    r4d_chain_done();
}
__global__ __launch_bounds__(256) void gather_taps_of(DraftLanes lanes, int* used, Half* out, R4dTail) {
    r4d_chain_wait();
    const int at = blockIdx.y, b = at / Rows;
    const auto& lane = lanes.of[b];
    if (!threadIdx.x && !blockIdx.x && at % Rows == 0) tell_walk(used, b, lane.step);
    gather_tap(lane.features, lane.step, at % Rows, out + at * Taps);
    r4d_chain_done();
}
__global__ __launch_bounds__(128) void normalise_rows(const Half* x, const Half* weight, Half* out, Operand to, R4dTail) {
    __shared__ float parts[4];
    r4d_chain_wait();
    const int at = threadIdx.x * 16;
    float v[16];
    load16(x + blockIdx.x * H + at, v);
    write_normed(v, weight, out, to, blockIdx.x, at, parts);
    r4d_chain_done();
}
// The pending token's packed embedding row (blocks of 32 columns: 32 bases, then 16 state bits below 8 bits a base; SQ8 and SQ9 have
// plain signed codes) or the mask row.
// Bits > 0: the row of the record's token, from the target's embedding planes.
// `row` of the sequence's eight is row `slot` of the buffers.
template <int Bits>
__device__ __forceinline__ void begin_row(const std::uint8_t* packed_row, const DraftTokens& tokens, const DraftStep& step, const Half* mask, const Half* weight,
                                          Half* stream, Half* normed, const Operand& to, int row, int slot, float* parts) {
    const int at = threadIdx.x * 16;
    float v[16];
    if (row) load16(mask + at, v);
    else if constexpr (Bits > 0) {
        const std::int64_t token = step.record->token[0];
        const float gain = bf(tokens.scales[token]);
        const std::uint8_t* from = tokens.codes + token * (H * Bits / 8) + at * Bits / 8;
        const unsigned states = Bits < 8 ? tokens.groups[token * (H / 16) + at / 16] : 0u;        // two bits for every four columns
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int bit = g * 4 * Bits, shift = bit % 8;
            unsigned field = 0, four;
#pragma unroll
            for (int b = 0; b < (shift + 4 * Bits + 7) / 8; ++b) field |= unsigned(from[bit / 8 + b]) << 8 * b;
            field >>= shift;
            if constexpr (Bits == 8) four = field;
            else if constexpr (Bits == 4) four = packed::packed_group<4>(field, states >> 2 * g & 3u);
            else four = packed::packed_group_spread<Bits>(field, states >> 2 * g & 3u);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[4 * g + i] = bf(rb(float(int(four << (24 - 8 * i)) >> 24) * gain));
        }
    } else {
        const auto* header = reinterpret_cast<const Half*>(packed_row);
        const float gain = bf(header[0]);
        const int bases = header[1], sign = 1 << (bases - 1);
        const bool grouped = bases < 8;
        const std::uint8_t* block = packed_row + 4 + at / 32 * (4 * bases + (grouped ? 2 : 0));
        const unsigned states = grouped ? block[4 * bases] | unsigned(block[4 * bases + 1]) << 8 : 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int bit = (at % 32 + i) * bases;
            const unsigned word = block[bit / 8] | unsigned(block[bit / 8 + 1]) << 8;
            const int base = int(word >> (bit % 8) & ((1u << bases) - 1u)), plain = (base ^ sign) - sign;
            const unsigned state = states >> ((at % 32 / 4 + i / 4) * 2) & 3u;
            v[i] = bf(rb(float(grouped ? (plain * 2 + int(state & 1u)) * (1 << (state >> 1)) : plain) * gain));
        }
    }
    store16(stream + slot * H + at, v);
    write_normed(v, weight, normed, to, slot, at, parts);
}
template <int Bits>
__global__ __launch_bounds__(128) void begin_stream(const std::uint8_t* packed_row, DraftTokens tokens, DraftStep step, const Half* mask, const Half* weight,
                                                    Half* stream, Half* normed, Operand to, R4dTail) {
    __shared__ float parts[4];
    r4d_chain_wait();
    begin_row<Bits>(packed_row, tokens, step, mask, weight, stream, normed, to, blockIdx.x, blockIdx.x, parts);
    r4d_chain_done();
}
__global__ __launch_bounds__(128) void begin_streams(DraftLanes lanes, const Half* mask, const Half* weight, Half* stream, Half* normed, Operand to, R4dTail) {
    __shared__ float parts[4];
    r4d_chain_wait();
    const auto& lane = lanes.of[blockIdx.x / Rows];
    begin_row<0>(lane.row, {}, lane.step, mask, weight, stream, normed, to, blockIdx.x % Rows, blockIdx.x, parts);
    r4d_chain_done();
}
// Two taps, a group of sixteen columns: a lane has one group. `dyn` holds the row's 128 values of either tap.
__device__ __forceinline__ void convolve(const Half* x, const Half* dyn, const Half* base, int row, int at, float (&y)[16]) {
    float v[16], b[16];
    load16(x + row * H + at, v);
    load16(base + at, b);
    const float d = bf(dyn[at / 16]);
#pragma unroll
    for (int i = 0; i < 16; ++i) y[i] = (b[i] + d) * v[i];
    if (!(row % Rows)) return;
    load16(x + (row - 1) * H + at, v);
    load16(base + H + at, b);
    const float e = bf(dyn[128 + at / 16]);
#pragma unroll
    for (int i = 0; i < 16; ++i) y[i] += (b[i] + e) * v[i];
}
__global__ __launch_bounds__(128) void prepare(const Half* normed, const Half* dyn, const Half* base, Operand to, R4dTail) {
    __shared__ float peaks[4];
    r4d_chain_wait();
    const int at = threadIdx.x * 16, row = blockIdx.x;
    float y[16];
    convolve(normed, dyn + row * 512, base, row, at, y);
#pragma unroll
    for (int i = 0; i < 16; ++i) y[i] = bf(rb(y[i]));
    write_operand<4>(to, row, at, y, peaks);
    r4d_chain_done();
}
__global__ __launch_bounds__(128) void finish(const Half* projected, const Half* dyn, const Half* base, Half* stream, const Half* weight, Half* normed,
                                              Operand to, R4dTail) {
    __shared__ float parts[4];
    r4d_chain_wait();
    const int at = threadIdx.x * 16, row = blockIdx.x;
    float y[16];
    convolve(projected, dyn + row * 512 + 256, base + 2 * H, row, at, y);
    float x[16];
    load16(stream + row * H + at, x);
#pragma unroll
    for (int i = 0; i < 16; ++i) y[i] = bf(rb(x[i] + bf(rb(y[i]))));
    store16(stream + row * H + at, y);
    write_normed(y, weight, normed, to, row, at, parts);
    r4d_chain_done();
}

// A token's row of a cache page: 128 INT8 keys, 128 INT8 values and the FP16 scale of each.
__device__ __forceinline__ std::uint8_t* cache_row(std::uint8_t* pages, int position, int head) {
    return pages + ((std::int64_t(position / Page % Pages) * KvHeads + head) * Page + position % Page) * kDraftCacheRow;
}
// Lane j of a wave holds columns 2j, 2j + 1, 64 + 2j and 65 + 2j of a head's keys (part 0) or values (part 1).
__device__ __forceinline__ void cache_put(std::uint8_t* row, int part, const Half (&x)[4]) {
    const int j = lane_of() * 2;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = bf(x[i]);
    const float peak = r4d_wave_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    const __fp16 stored = (__fp16)fminf(peak / 127.0f, 515.0f);
    const float scale = float(stored);
    unsigned code[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) code[i] = unsigned(int(fminf(fmaxf(scale > 0.0f ? rintf(v[i] / scale) : 0.0f, -127.0f), 127.0f))) & 255u;
    auto* codes = row + part * HD;
    *reinterpret_cast<Half*>(codes + j) = Half(code[0] | code[1] << 8);
    *reinterpret_cast<Half*>(codes + 64 + j) = Half(code[2] | code[3] << 8);
    if (!j) *reinterpret_cast<Half*>(row + 2 * HD + 2 * part) = __builtin_bit_cast(Half, stored);
}
// Head norm and rotary position of one 128-column head on one wave, in the columns of `cache_put`.
__device__ __forceinline__ void rope_head(const Half* in, const Half* weight, int position, Half (&out)[4]) {
    const int j = lane_of() * 2;
    float v[4] = {bf(in[j]), bf(in[j + 1]), bf(in[64 + j]), bf(in[65 + j])};
    const float scale = rsqrtf(r4d_wave_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) / HD + Eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = bf(rb(v[i] * scale * bf(weight[j + i % 2 + i / 2 * 64])));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float s, c;
        sincosf(float(position) * exp2f(-(float(j + i) / 64.0f) * 23.253496664211536f), &s, &c);
        out[i] = rb(v[i] * c - v[i + 2] * s);
        out[2 + i] = rb(v[i + 2] * c + v[i] * s);
    }
}
__device__ __forceinline__ void value_head(const Half* in, Half (&out)[4]) {
    const int j = lane_of() * 2;
    out[0] = in[j]; out[1] = in[j + 1]; out[2] = in[64 + j]; out[3] = in[65 + j];
}
__device__ __forceinline__ void norm_heads(const Half* qkv, const Half* q_norm, const Half* k_norm, int position, Half* q, std::uint8_t* pages) {
    const int row = blockIdx.x, head = wave_of(), j = lane_of() * 2;
    const Half* in = qkv + row * Qkv + head * HD;
    Half x[4];
    if (head < Heads) {
        rope_head(in, q_norm, position, x);
        Half* out = q + (row * Heads + head) * HD + j;
        out[0] = x[0]; out[1] = x[1]; out[64] = x[2]; out[65] = x[3];
    } else {
        const int kv = (head - Heads) % KvHeads, part = (head - Heads) / KvHeads;
        if (part) value_head(in, x); else rope_head(in, k_norm, position, x);
        cache_put(cache_row(pages, position, kv), part, x);
    }
}
__global__ __launch_bounds__(640) void head_norms(const Half* qkv, const Half* q_norm, const Half* k_norm, DraftStep step, Half* q, std::uint8_t* pages, R4dTail) {
    r4d_chain_wait();
    norm_heads(qkv, q_norm, k_norm, history(step) + blockIdx.x, q, pages);
    r4d_chain_done();
}
__global__ __launch_bounds__(640) void head_norms_of(const Half* qkv, const Half* q_norm, const Half* k_norm, DraftLanes lanes, int layer, Half* q, R4dTail) {
    r4d_chain_wait();
    const auto& lane = lanes.of[blockIdx.x / Rows];
    norm_heads(qkv, q_norm, k_norm, lane.step.hist + blockIdx.x % Rows, q, lane.pages + layer * kDraftCacheLayer);
    r4d_chain_done();
}
struct KeyNorms { const Half* layer[Layers]; };
// Context keys and values: raw rows [8][5 layers][K 256, V 256] into the pages.
__device__ __forceinline__ void store_row(const Half* raw, const KeyNorms& norms, const DraftStep& step, int row, std::uint8_t* pages) {
    const int layer = blockIdx.y, kv = wave_of() % KvHeads, part = wave_of() / KvHeads, position = history(step) - Rows + row;
    if (position >= step.first && position >= 0) {
        const Half* in = raw + (blockIdx.x * Layers + layer) * 512 + wave_of() * HD;
        Half x[4];
        if (part) value_head(in, x); else rope_head(in, norms.layer[layer], position, x);
        cache_put(cache_row(pages + layer * kDraftCacheLayer, position, kv), part, x);
    }
}
__global__ __launch_bounds__(128) void store_context(const Half* raw, KeyNorms norms, DraftStep step, std::uint8_t* pages, R4dTail) {
    r4d_chain_wait();
    store_row(raw, norms, step, blockIdx.x, pages);
    r4d_chain_done();
}
__global__ __launch_bounds__(128) void store_contexts(const Half* raw, KeyNorms norms, DraftLanes lanes, R4dTail) {
    r4d_chain_wait();
    const auto& lane = lanes.of[blockIdx.x / Rows];
    store_row(raw, norms, lane.step, blockIdx.x % Rows, lane.pages);
    r4d_chain_done();
}

// ---- the proposals' scores ----

// The top two bits of the head's codes, four in the bits 8 i + 6 of `codes`, as the middle of the values they stand for: 32 (2 c + 1).
__device__ __forceinline__ int middles(unsigned codes) { return int((codes & 0xC0C0C0C0u) | 0x20202020u); }

#include "draft_head.cuh"

// out[row][place] for the places of one tile: two bits of every code against INT8 rows of one scale, summed in INT32. The block's `KW` waves
// split the columns, and `Tokens` rows from `first_row`. Only the order of a row's scores counts, so its own scale is left out. `Gain`: bf16 of
// the target's head, or fp32 of a proxy, where a negative one marks a place without a token. `late`: a kernel in front may write the tile.
template <int KW, int Tokens, class Gain>
__device__ __forceinline__ void score_tile(bool late, const std::uint8_t* tile_at, const Gain* gains, const std::int8_t* values, int first_row, Half* out, int rows) {
    constexpr int Units = head_planes::kUnits / KW;
    __shared__ __align__(16) int sums[KW][32][8];
    const int lane = lane_of(), wave = wave_of(), token = lane & 15, half = lane >> 4;
    const int row = first_row + min(token, Tokens - 1);
    const auto* tile = reinterpret_cast<const Codes*>(tile_at) + lane;
    const auto* from = values + row * H + half * head_planes::kLaneColumns;
    const auto load = [&](Codes (&w)[2], int n) {
#pragma unroll
        for (int i = 0; i < 2; ++i) w[i] = __builtin_nontemporal_load(tile + ((wave * Units + n) * 2 + i) * 32);
    };
    const auto load_x = [&](Codes (&x)[8], int n) {
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = reinterpret_cast<const Codes*>(from + (wave * Units + n) * head_planes::kUnitColumns)[i];
    };
    Codes w[2], next_w[2], x[8], next_x[8];
    if (!late) load(w, 0);
    r4d_chain_wait_vec();
    if (late) load(w, 0);
    load_x(x, 0);
    Sum8 acc{};
#pragma unroll
    for (int n = 0; n < Units; ++n) {
        if (n + 1 < Units) { load(next_w, n + 1); load_x(next_x, n + 1); }
#pragma unroll
        for (int step = 0; step < 16; ++step) {
            const unsigned word = w[step / 8][step / 2 % 4], codes = step % 2 ? word : word << 4;
            Frag8 a, b;
            a[0] = middles(codes << 2); a[1] = middles(codes);
            b[0] = int(x[step / 2][step % 2 * 2]); b[1] = int(x[step / 2][step % 2 * 2 + 1]);
            acc = multiply(a, b, acc);
        }
        if (n + 1 < Units) {
#pragma unroll
            for (int i = 0; i < 2; ++i) w[i] = next_w[i];
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = next_x[i];
        }
    }
    // acc[j]: head row half * 8 + j against step `token`. Every lane stores, whatever its step, as in `product`.
#pragma unroll
    for (int j = 0; j < 8; ++j) sums[wave][lane][j] = acc[j];
    lds_barrier();
    if (wave == 0 && token < Tokens) {
        const auto value = [&](int j) {
            int total = 0;
#pragma unroll
            for (int p = 0; p < KW; ++p) total += sums[p][lane][j];
            if constexpr (sizeof(Gain) == 2) return float(total) * bf(gains[half * 8 + j]);
            else { const float gain = gains[half * 8 + j]; return gain < 0 ? -INFINITY : float(total) * gain; }
        };
        float y[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) y[j] = value(j);
        Codes packed;
#pragma unroll
        for (int i = 0; i < 4; ++i) packed[i] = bf16x2_rne(y[2 * i], y[2 * i + 1]);
        *reinterpret_cast<Codes*>(out + std::int64_t(row) * rows + half * 8) = packed;
    }
    r4d_chain_done();
}
// The scores of a whole head or of the base vocabulary: a block is one tile and the steps of one sequence, or sixteen rows of two.
template <int KW, int Tokens, class Gain>
__global__ __launch_bounds__(KW * 32) void propose(const std::uint8_t* planes, int tile_blocks, const Gain* gains, const std::int8_t* values, Half* out,
                                                   int rows, R4dTail) {
    const int at = blockIdx.x * 16;
    score_tile<KW, Tokens>(false, planes + std::int64_t(blockIdx.x) * tile_blocks * head_planes::kBlock, gains + at, values,
                                  Tokens > Steps ? int(blockIdx.y) * Tokens : 0, out + at, rows);
}
// The base vocabulary and the own rows of one sequence.
template <int KW>
__global__ __launch_bounds__(KW * 32) void propose_reduced(DraftRows base, int base_rows, DraftRows own, const std::int8_t* values, Half* out, int rows, R4dTail) {
    const int at = blockIdx.x * 16;
    const bool late = at >= base_rows;
    const DraftRows& from = late ? own : base;
    const int place = late ? at - base_rows : at;
    score_tile<KW, Steps>(late, from.planes + std::int64_t(place / 16) * kProxyBlocks * head_planes::kBlock, from.gains + place, values, 0, out + at, rows);
}
// Behind the base vocabulary's scores those of every sequence's own rows.
template <int KW, int Tokens>
__global__ __launch_bounds__(KW * 32) void propose_context(DraftLanes lanes, const std::int8_t* values, Half* out, int rows, R4dTail) {
    const int at = blockIdx.x * 16, b = blockIdx.y;
    const DraftRows& own = lanes.of[b].context_rows;
    score_tile<KW, Tokens>(true, own.planes + std::int64_t(blockIdx.x) * kProxyBlocks * head_planes::kBlock, own.gains + at, values, b * Rows,
                                 out + rows - kDraftContext + at, rows);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(~0u, v, s);
    return v;
}
// ---- the exact scores of the best 32 rows: candidate r of a row on wave r % 16 of its block ----

// The token of a place: the base vocabulary's, then the sequence's own; without a base the place is the token.
struct Places { const std::int32_t *base = nullptr, *own[kDraftBatch] = {}; int base_rows = 0; };
// x: the hidden rows in the head's basis. A lane has 64 columns of them and of the head row, which is in rows or in bit planes. `token_of` maps a
// place to its token. Leaves the exact scores and tokens in s_sc and s_id, in the order of the screen; wave 0 gets that order's keys.
template <int Bits, bool Planes, class TokenOf>
__device__ __forceinline__ unsigned long long rerank_best(const Half* x, const std::uint8_t* codes, const std::uint8_t* groups, const Half* gains,
                                                          TokenOf&& token_of, const unsigned long long* parts, int chunks, float (&s_sc)[Wide], int (&s_id)[Wide]) {
    __shared__ int s_in[Wide];
    const int m = blockIdx.x, lane = lane_of(), wv = wave_of();
    // The chunks' best 32 in order: the best of all of them, sixteen waves first and then wave 0.
    __shared__ unsigned long long lists[16][32];
    unsigned long long best = 0, floor = 0;
#pragma unroll 1
    for (int chunk = wv; chunk < chunks; chunk += 16) tk_wave_merge32(best, floor, parts[(std::int64_t(m) * chunks + chunk) * Wide + lane], Wide, lane);
    if (wv) lists[wv][lane] = best;
    lds_barrier();
    if (wv == 0) {
#pragma unroll 1
        for (int other = 1; other < min(16, chunks); ++other) tk_wave_merge32(best, floor, lists[other][lane], Wide, lane);
        const int place = best ? tk_idx(best) : 0;
        s_in[lane] = token_of(place);
    }
    lds_barrier();
    const Half* xr = x + m * H + lane * 64;
#pragma unroll 1
    for (int r = wv; r < Wide; r += 16) {
        const std::int64_t row = s_in[r];
        unsigned words[Planes ? 4 * head_planes::kBlocks<Bits> : Bits * 2];
        if constexpr (Planes) {
            // The lane's 64 columns are the first or the second half of those of a lane of the matrix cores; they take the first half's places.
            constexpr int Twos = head_planes::kTwos<Bits>;
            const int later = lane % 2;
            const auto load = [&](int place, int block) {
                const head_planes::Words four = *head_planes::block_of<Bits>(codes, row / 16, lane / 4, int(row % 16) + lane / 2 % 2 * 16, block);
#pragma unroll
                for (int i = 0; i < 4; ++i) words[4 * place + i] = four[i];
            };
#pragma unroll
            for (int p = 0; p < Twos; ++p) load(2 * p, 2 * p + later);
#pragma unroll
            for (int p = 0; p < 2; ++p) load(2 * Twos + p, 2 * Twos + 2 * later + p);
        } else {
            const auto* from = codes + row * 256 * Bits + lane * Bits * 8;
#pragma unroll
            for (int i = 0; i < Bits; ++i) { const uint2 two = *reinterpret_cast<const uint2*>(from + 8 * i); words[2 * i] = two.x; words[2 * i + 1] = two.y; }
        }
        const unsigned states = Bits < 8 ? reinterpret_cast<const unsigned*>(groups + row * 128)[lane] : 0u;
        float p0 = 0, p1 = 0, p2 = 0, p3 = 0;
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            const unsigned state = states >> 2 * g & 3u;
            float v[4];
            if constexpr (Planes) {
                unsigned low, high;
                head_planes::eight_codes<Bits>(words, g / 2, low, high);
                head_planes::four_floats<Bits>(g % 2 ? high : low, state, v);
            } else {
                unsigned four;
                if constexpr (Bits == 8) four = words[g];
                else {
                    const int bit = g * 4 * Bits, word = bit / 32, shift = bit % 32;
                    unsigned field = words[word];
                    if (shift + 4 * Bits > 32) field = __funnelshift_r(field, words[word + 1], shift);
                    else field >>= shift;
                    if constexpr (Bits == 4) four = packed::packed_group<4>(field, state);
                    else four = packed::packed_group_spread<Bits>(field, state);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = float(int(four << (24 - 8 * i)) >> 24);
            }
            const uint2 xw = *reinterpret_cast<const uint2*>(xr + 4 * g);
            p0 = fmaf(v[0], bf16w_lo(xw.x), p0);
            p1 = fmaf(v[1], bf16w_hi(xw.x), p1);
            p2 = fmaf(v[2], bf16w_lo(xw.y), p2);
            p3 = fmaf(v[3], bf16w_hi(xw.y), p3);
        }
        const float acc = r4d_wave_sum((p0 + p1) + (p2 + p3)) * bf(gains[row]);
        if (lane == 0) { s_sc[r] = acc; s_id[r] = s_in[r]; }
    }
    lds_barrier();
    return best;
}
template <int Bits, bool Planes>
__global__ __launch_bounds__(512) void rerank(const Half* x, const std::uint8_t* codes, const std::uint8_t* groups, const Half* gains,
                                              Places places, const unsigned long long* parts, int chunks, std::int32_t* ids, float* values, R4dTail) {
    r4d_chain_wait_vec();
    __shared__ float s_sc[Wide];
    __shared__ int s_id[Wide];
    const int m = blockIdx.x, lane = lane_of();
    rerank_best<Bits, Planes>(x, codes, groups, gains, [&](int place) {
        return !places.base ? place : place < places.base_rows ? places.base[place] : places.own[m / Rows][place - places.base_rows]; }, parts, chunks, s_sc, s_id);
    if (wave_of() == 0) {
        unsigned long long k = tk_key_f32(s_sc[lane], unsigned(s_id[lane]));
        k = tk_bitonic_sort32(k, false, lane);
        values[m * Wide + lane] = k ? tk_val(k) : -INFINITY;
        ids[m * Wide + lane] = k ? tk_idx(k) : 0;
    }
    r4d_chain_done();
}

// ---- a method that takes the best token of a row (best_tokens): every row has a sequence of its own ----

template <int KW>
__global__ __launch_bounds__(KW * 32) void propose_own(DraftRows own, RowSequences sequences, const std::int8_t* values, Half* out, int rows, R4dTail) {
    const int at = blockIdx.x * 16, row = blockIdx.y, first = sequences.of[row] * kDraftContext + at;
    score_tile<KW, 1>(true, own.planes + std::int64_t(first / 16) * kProxyBlocks * head_planes::kBlock, own.gains + first, values, row, out + rows - kDraftContext + at, rows);
}
// The best token of every row. `refined`, or null: row 0's 32 candidates, as the change of the sum of exp(score - best) that `share_best` applies.
template <int Bits>
__global__ __launch_bounds__(512) void take_best(const Half* x, const std::uint8_t* codes, const std::uint8_t* groups, const Half* gains, DraftRows base, int base_rows,
                                                 DraftRows own, RowSequences sequences, const unsigned long long* parts, int chunks, std::int32_t* winners,
                                                 const float* scales, float* refined, R4dTail) {
    r4d_chain_wait_vec();
    __shared__ float s_sc[Wide];
    __shared__ int s_id[Wide];
    const int m = blockIdx.x, lane = lane_of();
    const auto* mine = own.ids + std::int64_t(sequences.of[m]) * kDraftContext;
    const unsigned long long screened = rerank_best<Bits, true>(x, codes, groups, gains,
        [&](int place) { return place < base_rows ? base.ids[place] : mine[place - base_rows]; }, parts, chunks, s_sc, s_id);
    if (wave_of() == 0) {
        const auto best = tk_bitonic_sort32(tk_key_f32(s_sc[lane], unsigned(s_id[lane])), false, lane);
        if (!lane) winners[m] = tk_idx(best);
        if (refined && !m) {
            const float peak = tk_val(gen_shfl_u64(best, 0));
            const float change = r4d_wave_sum(expf(s_sc[lane] - peak) - (screened ? expf(tk_val(screened) * *scales - peak) : 0.0f));
            if (!lane) { refined[0] = peak; refined[1] = change; }
        }
    }
    r4d_chain_done();
}
// Row 0's softmax share of its best token, behind the token: the screened scores of all rows, with the refined ones' exact scores in their place.
// Screened scores lack the hidden row's INT8 scale, which no order of them needs; here they stand beside exact ones.
__global__ __launch_bounds__(512) void share_best(const Half* scores, int rows, const float* scales, const float* refined, float* share, R4dTail) {
    r4d_chain_wait_vec();
    __shared__ float parts[16];
    const float peak = refined[0], scale = *scales;
    float sum = 0;
#pragma unroll 1
    for (int at = threadIdx.x * 8; at < rows; at += 4096) {
        const Codes four = *reinterpret_cast<const Codes*>(scores + at);
#pragma unroll
        for (int i = 0; i < 4; ++i) sum += expf(bf16w_lo(four[i]) * scale - peak) + expf(bf16w_hi(four[i]) * scale - peak);
    }
    sum = r4d_wave_sum(sum);
    if (!lane_of()) parts[wave_of()] = sum;
    lds_barrier();
    if (!threadIdx.x) {
        float total = refined[1];
#pragma unroll
        for (float p : parts) total += p;
        *share = 1.0f / fmaxf(total, 1.0f);
    }
    r4d_chain_done();
}

// ---- selector: warp c scores candidate c of the current depth after its predecessor ----

// A codebook's rows: bf16, or INT8 codes with one scale a row, which stand for the bf16 values their products round to.
struct Codebook { const std::uint8_t* rows; const float* scales; };
template <bool Coded>
__device__ __forceinline__ float pair_score(Codebook predecessor, Codebook successor, const Half* gate, int before, int token) {
    const int lane = threadIdx.x % 32 * 8;
    const auto load = [&](Codebook book, int row, float (&v)[8]) {
        const std::int64_t at = std::int64_t(row) * Rank + lane;
        if constexpr (Coded) {
            const uint2 codes = *reinterpret_cast<const uint2*>(book.rows + at);
            const float scale = book.scales[row];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                v[i] = bf(__bfloat16_as_ushort(__float2bfloat16_rn(float(static_cast<signed char>((i < 4 ? codes.x : codes.y) >> i % 4 * 8)) * scale)));
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = bf(reinterpret_cast<const Half*>(book.rows)[at + i]);
        }
    };
    float p[8], s[8], sum = 0;
    load(predecessor, before, p);
    load(successor, token, s);
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += s[i] * (p[i] * bf(gate[lane + i]));
    return warp_sum(sum);
}
// ---- the window as a draft tree: the common rule (draft_tree::Walker). As Radiance's gen_dflash_tree_bf16.hip does, all warps score a taken node's
// continuations together and thread 0 chooses.
constexpr int Branch = shifter::draft_tree::kNodes;           // a parent has at most as many children as the tree has nodes: its other candidates never come up
struct Ranked { float chance[Branch], plain[Branch]; int token[Branch]; };       // a node's continuations, likeliest first: logarithms with the temperature and without it
struct Growth {
    shifter::draft_tree::Walker walker;
    shifter::window_tree::WalkSpace space;
    Ranked line[Steps], node[Rows];                 // by depth of the likeliest path, which `select` has walked; by node
    int token[Rows], step, before;
    bool kept[Rows];
};
static_assert(shifter::draft_tree::Walker::kPlaces == Rows);
// All warps: the best of the sixteen scores (a warp has one) and their shares of all sixteen. The first of equal ones comes first, as in the line's choice.
__device__ __forceinline__ void rank_scores(const float* scores, const std::int32_t* ids, float sharpness, Ranked& out) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const float own = scores[warp], other = lane < TopK ? scores[lane] : Low;
    const int rank = __popc(unsigned(__ballot(lane < TopK && (other > own || (other == own && lane < warp)))));
    const float peak = r4d_wave_max(other);
    const float plain = logf(warp_sum(lane < TopK ? expf(other - peak) : 0.0f)), sharp = logf(warp_sum(lane < TopK ? expf((other - peak) * sharpness) : 0.0f));
    const float odd = warp_sum(lane < TopK ? other - other : 0.0f);         // no number if a score is none: then nothing grows here
    if (lane || rank >= Branch) return;
    out.plain[rank] = own - peak - plain;
    out.chance[rank] = (own - peak) * sharpness - sharp + odd;
    out.token[rank] = ids[warp];
}
template <bool Coded>
__device__ __forceinline__ void grow(const DraftStep& step, const DraftWorth& worth, const float* values, const std::int32_t* ids, const Half* gate,
                                     Codebook predecessor, Codebook successor, std::uint32_t* result, float* scores, Growth& g) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (threadIdx.x == 0) {
        g.walker.begin();
        g.walker.offers(0, g.line[0].chance[0]);
        g.step = -1;
    }
#pragma unroll 1
    for (int round = 0; round < Rows; ++round) {
        if (threadIdx.x == 0) {
            auto& w = g.walker;
            if (g.step >= 0) w.offers(w.count, g.node[w.count].chance[0]);
            g.step = -1;
            while (w.count < Branch) {
                const int from = w.likeliest();
                if (from < 0) break;
                const Ranked& r = w.main[from] ? g.line[w.depth[from]] : g.node[from];
                const int rank = w.next[from], node = w.take(from, r.plain[rank]), depth = w.depth[node];
                g.token[node] = r.token[rank];
                if (rank + 1 < Branch) w.offers(from, r.chance[rank + 1]);
                if (depth == Steps || w.count == Branch) continue;
                if (w.main[node]) w.offers(node, g.line[depth].chance[0]);
                else { g.step = depth; g.before = g.token[node]; break; }
            }
        }
        __syncthreads();
        const int t = g.step, before = g.before;
        if (t < 0) break;
        const float score = values[t * Wide + warp] + pair_score<Coded>(predecessor, successor, gate + (t + 1) * Rank, before, ids[t * Wide + warp]);
        if (!lane) scores[warp] = score;
        __syncthreads();
        rank_scores(scores, ids + t * Wide, step.sharpness, g.node[g.walker.count]);
        __syncthreads();
    }
    if (threadIdx.x) return;
    // The host always gets the grown tree too (draft_tree::grow's words): it takes a window of its own where a round has room for fewer rows than the card kept.
    std::uint32_t* const grown = result + kGrownAt;
#pragma unroll 1
    for (int n = 1; n < Rows; ++n) {
        const bool there = n <= g.walker.count;
        grown[n] = there ? g.token[n] : 0;
        grown[8 + n] = there ? g.walker.parent[n] : 0;
        grown[16 + n] = there ? __float_as_uint(g.walker.belief[n]) : 0;
    }
    grown[0] = g.walker.count;
    if (!step.worth) return;
    const int start = step.record ? step.record->end : step.hist;
    const int side = step.every ? shifter::draft_tree::side_depth(start, Rows, step.every, 4) : 0;
    const int pay = g.walker.keep(step.tree, side, worth.tree, [](float x) { return expf(x); }, g.kept), rows = min(1 + pay, step.room);
    const std::uint32_t tree = g.walker.lay_out(g.kept, step.room);
#pragma unroll 1
    for (int n = 1; n <= g.walker.count; ++n) if (g.kept[n]) result[24 + g.walker.row_of[n]] = g.token[n];
    result[7] = rows - 1;
    result[23] = 1 + pay;                   // the rows that pay, whatever the pass has room for
    result[24] = tree;
    if (!step.record) return;               // the host starts the pass
    auto& record = *step.record;
#pragma unroll 1
    for (int n = 1; n <= g.walker.count; ++n) if (g.kept[n]) record.token[g.walker.row_of[n]] = g.token[n];
    record.live = rows;
    record.tree = tree;
    shifter::window_tree::Walk walk;
    if (tree && shifter::window_tree::walk(tree, rows, walk, g.space)) {
        // The pass may have more rows than the tree: those come last, beside the state, so that a pass of few steps takes every row of the tree.
        record.order = walk.order;
#pragma unroll 1
        for (int row = rows; row < Rows; ++row) record.order |= std::uint32_t(row | 8) << (4 * row);
        record.save = walk.save;
        record.restore = walk.restore;
    }
}

template <bool Coded, bool Tree = false>
__device__ __forceinline__ void select(const DraftStep& step, const DraftWorth* worth, const float* values, const std::int32_t* ids, const Half* gate,
                                       Codebook predecessor, Codebook successor, std::uint32_t* result, float* scores, Growth* growth = nullptr) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int before = step.record ? step.record->token[0] : step.anchor, live = 0;
    float reached = 1, expected = 1, most = 0;
#pragma unroll 1
    for (int t = 0; t < Steps; ++t) {
        const float score = values[t * Wide + warp] + pair_score<Coded>(predecessor, successor, gate + (t + 1) * Rank, before, ids[t * Wide + warp]);
        if (!lane) scores[warp] = score;
        __syncthreads();
        int best = 0;
        for (int i = 1; i < TopK; ++i) if (scores[i] > scores[best]) best = i;
        before = ids[t * Wide + best];
        if (threadIdx.x == 0) {
            float sum = 0, second = Low;
            for (int i = 0; i < TopK; ++i) { sum += expf(scores[i] - scores[best]); if (i != best) second = fmaxf(second, scores[i]); }
            result[t] = before;
            if (step.record) step.record->token[1 + t] = before;
            result[8 + t] = __float_as_uint(1.0f / sum);
            result[16 + t] = __float_as_uint(scores[best] - second);
            reached *= fminf(step.trust / sum, 1.0f);
            expected += reached;                                        // WindowPolicy.window
            if (const float gain = worth ? expected - worth->line[t + 1] : 0.0f; !live || gain > most) { most = gain; live = t + 1; }
        }
        if constexpr (Tree) rank_scores(scores, ids + t * Wide, step.sharpness, growth->line[t]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        result[7] = step.record && worth ? live : 0;       // 0: the host decides
        result[23] = 0;                                                 // no tree, unless `grow` says so
    }
    if (step.record && threadIdx.x == 0) {
        step.record->proposed = Steps;      // ADV_BTAKE
        if (worth) step.record->live = 1 + live;
    }
    if constexpr (Tree) {
        __syncthreads();
        grow<Coded>(step, worth ? *worth : DraftWorth{}, values, ids, gate, predecessor, successor, result, scores, *growth);
    }
}
__global__ __launch_bounds__(32) void stamp(std::uint64_t* out, R4dTail) {
    r4d_chain_wait();
    if (!threadIdx.x) *out = wall_clock64();
    r4d_chain_done();
}
template <bool Coded>
__global__ __launch_bounds__(512) void select_path(DraftStep step, DraftWorth worth, const float* values, const std::int32_t* ids, const Half* gate,
                             Codebook predecessor, Codebook successor, std::uint32_t* result, R4dTail) {
    r4d_chain_wait();
    __shared__ float scores[TopK];
    select<Coded>(step, step.worth ? &worth : nullptr, values, ids, gate, predecessor, successor, result, scores);
    r4d_chain_done();
}
template <bool Coded>
__global__ __launch_bounds__(512) void select_tree(DraftStep step, DraftWorth worth, const float* values, const std::int32_t* ids, const Half* gate,
                             Codebook predecessor, Codebook successor, std::uint32_t* result, R4dTail) {
    r4d_chain_wait();
    __shared__ float scores[TopK];
    __shared__ Growth growth;
    select<Coded, true>(step, step.worth ? &worth : nullptr, values, ids, gate, predecessor, successor, result, scores, &growth);
    r4d_chain_done();
}
// Here the values and the ids have all eight rows of a sequence. Tree: every sequence's tree is grown for the host, which gives the round one width.
template <bool Coded, bool Tree>
__global__ __launch_bounds__(512) void select_paths(DraftLanes lanes, const float* values, const std::int32_t* ids, const Half* gate,
                             Codebook predecessor, Codebook successor, R4dTail) {
    r4d_chain_wait();
    __shared__ float scores[TopK];
    const int b = blockIdx.x, row = b * Rows;
    const auto choose = [&](Growth* growth) {
        select<Coded, Tree>(lanes.of[b].step, nullptr, values + (row + 1) * Wide, ids + (row + 1) * Wide, gate + row * Rank, predecessor, successor,
                            lanes.of[b].result, scores, growth);
    };
    if constexpr (Tree) {
        __shared__ Growth growth;
        choose(&growth);
    } else choose(nullptr);
    r4d_chain_done();
}
} // namespace drafter

namespace {

using namespace drafter;

struct Launcher {
    const BlockDrafterSetup& s;
    const std::uint8_t* w;
    const DraftBuffers& q;
    hipStream_t stream;
    const DraftLanes* lanes = nullptr;       // several sequences: `count` of them
    int count = 1;
    int status = 0;

    dim3 rows() const { return dim3(Rows * count); }

    template <class... P, class... A>
    void run(void (*kernel)(P...), dim3 grid, int threads, const A&... args) { run_lds(kernel, grid, threads, 0, args...); }
    template <class... P, class... A>
    void run_lds(void (*kernel)(P...), dim3 grid, int threads, std::size_t lds, const A&... args) {
        if (!status) status = R4D_EMIT(stream, kernel, grid, dim3(threads), lds, args...);
    }
    const Half* at(std::int64_t offset) const { return reinterpret_cast<const Half*>(w + offset); }
    // The product's input as its producer must write it.
    Operand input(const DraftMatrix& m) const {
        return {q.operand, q.operand_scales, m.signs >= 0 ? reinterpret_cast<const std::int8_t*>(w + m.signs) : nullptr, m.scales >= 0};
    }
    template <int K, int KW, bool Glu = false>
    void project(const DraftMatrix& m, int rows, Half* out) {
        const auto launch = [&]<Stored S>() {
            const auto scales = reinterpret_cast<const float*>(w + std::max<std::int64_t>(m.scales, 0));
            if (count > 1) run(product<S, K, KW, Glu, 2 * Rows>, dim3(rows / 16, (count + 1) / 2), KW * (Glu ? 64 : 32), w + m.codes, scales, input(m), out, rows);
            else run(product<S, K, KW, Glu>, dim3(rows / 16), KW * (Glu ? 64 : 32), w + m.codes, scales, input(m), out, rows);
        };
        if (m.scales < 0) launch.template operator()<Stored::Bf16>();
        else if (m.states < 0) launch.template operator()<Stored::Int8>();
        else launch.template operator()<Stored::Sq4>();
    }
    // r4d_decode_launch_win<128, 8, B_OPT with the INT8 cache, 0, 128> of r4d_attn_paged_h128_gqa8w.hip for sequences of eight rows.
    void attend(const std::uint8_t* pages, const DraftStep& step) {
        constexpr int Tile = 16, Gqa = Heads / KvHeads, Waves = Rows * Gqa / 16, Options = (20207163 & ~O_KRAW) | O_KVI8;
        int longest = walked(step.hist);
        for (int b = 0; lanes && b < count; ++b) longest = std::max(longest, walked(lanes->of[b].step.hist));
        R4DArgs a{};
        a.q = q.q; a.kv = pages; a.block_table = q.block_table; a.out = q.attended; a.scratch = q.partial;
        a.num_seqs = count; a.q_len = Rows; a.total_q = Rows * count; a.q_heads = Heads; a.kv_heads = KvHeads; a.head_dim = HD; a.block_size = Page; a.max_blocks = 2 * Pages;
        a.kv_head_stride = Page * kDraftCacheRow; a.kv_block_stride = KvHeads * a.kv_head_stride;
        a.scale = 0.08838834764831845f; a.window = Window; a.causal = s.causal; a.max_ctx = longest; a.seqused_k = lanes ? q.used : step.record ? &step.record->draft_used : nullptr; a.chain = 1;
        a.first_k = q.used + kDraftBatch;           // written with the context of this step
        constexpr int splits = kDraftSplits;                   // r4d_decode_splits_win at the model's context
        run(r4dchain_attn_decode<Waves, Tile, HD, Gqa, Page, 0, Options, 1>, dim3(splits, KvHeads, count), Waves * 32, a, splits);
        if (!status) status = R4D_EMIT(stream, (r4dchain_attn_splitkv_combine<HD, 4, 1, 1>), dim3(Rows * count * Heads), dim3(HD), splits * sizeof(float), a, splits, Tile);
    }
    hipError_t result() const { return status ? hipErrorLaunchFailure : hipSuccess; }
};

} // namespace

namespace {
// The context rows behind their taps.
void context(Launcher& l, const DraftStep& step) {
    const auto& s = l.s;
    const auto& q = l.q;
    l.run(quantise_rows<Taps / 512>, l.rows(), Taps / 16, q.taps, l.input(s.fc));
    l.project<Taps, 10>(s.fc, H, q.projected);
    l.run(normalise_rows, l.rows(), 128, q.projected, l.at(s.hidden_norm), q.context, l.input(s.context_kv));
    l.project<H, 4>(s.context_kv, Qkv, q.raw_kv);
    KeyNorms norms;
    for (int i = 0; i < Layers; ++i) norms.layer[i] = l.at(s.layers[i].k_norm);
    if (l.lanes) l.run(store_contexts, dim3(Rows * l.count, Layers), 128, q.raw_kv, norms, *l.lanes);
    else l.run(store_context, dim3(Rows, Layers), 128, q.raw_kv, norms, step, q.pages);
}
}

hipError_t draft_context(const BlockDrafterSetup& s, const std::uint8_t* w, const DraftBuffers& q, const DraftHost& host, DraftStep step, hipStream_t stream) {
    Launcher l{s, w, q, stream};
    l.run(gather_taps, dim3(Layers, Rows), 256, host.features, step, q.used, q.taps);
    if (s.grouped) return l.status || grouped::context(s, w, q, step, stream) ? hipErrorLaunchFailure : hipSuccess;
    context(l, step);
    return l.result();
}

namespace {
// The layers and the head behind the block's first rows.
hipError_t block(Launcher& l, const DraftStep& step, std::uint32_t* result) {
    const auto& s = l.s;
    const auto& q = l.q;
    for (int i = 0; i < Layers; ++i) {
        const auto& a = s.layers[i];
        std::uint8_t* pages = q.pages + i * kDraftCacheLayer;
        if (s.grouped) {
            if (!l.status) l.status = grouped::layer_in(s, l.w, q, step, i, l.stream);
            l.attend(pages, step);
            if (!l.status) l.status = grouped::layer_out(s, l.w, q, i, l.stream);
            continue;
        }
        l.project<H, 4>(a.attention_dyn, 512, q.dyn);
        l.run(prepare, l.rows(), 128, q.normed, q.dyn, l.at(a.attention_base), l.input(a.qkv));
        l.project<H, 4>(a.qkv, Qkv, q.qkv);
        if (l.lanes) l.run(head_norms_of, l.rows(), 640, q.qkv, l.at(a.q_norm), l.at(a.k_norm), *l.lanes, i, q.q);
        else l.run(head_norms, l.rows(), 640, q.qkv, l.at(a.q_norm), l.at(a.k_norm), step, q.q, pages);
        l.attend(pages, step);
        l.run(quantise_rows<4>, l.rows(), 128, q.attended, l.input(a.out));
        l.project<H, 4>(a.out, H, q.projected);
        l.run(finish, l.rows(), 128, q.projected, q.dyn, l.at(a.attention_base), q.stream, l.at(a.post_norm), q.normed, l.input(a.mlp_dyn));
        l.project<H, 4>(a.mlp_dyn, 512, q.dyn);
        l.run(prepare, l.rows(), 128, q.normed, q.dyn, l.at(a.mlp_base), l.input(a.gate_up));
        l.project<H, 4, true>(a.gate_up, FF, q.mid);
        l.run(quantise_rows<FF / 512>, l.rows(), FF / 16, q.mid, l.input(a.down));
        l.project<FF, 12>(a.down, H, q.projected);
        const bool last = i + 1 == Layers;
        l.run(finish, l.rows(), 128, q.projected, q.dyn, l.at(a.mlp_base), q.stream, l.at(last ? s.final_norm : s.layers[i + 1].input_norm), q.normed,
              l.input(last ? s.gate : s.layers[i + 1].attention_dyn));
    }
    if (!s.grouped) l.project<H, 4>(s.gate, Rank, q.gate);
    if (q.stamps) l.run(stamp, dim3(1), 32, q.stamps);
    // normed[1..7] are the proposals' hidden rows
    // The experiment's order: the rows (here in the head's basis), quantiser, 2-bit product, top 32, exact scores.
    // Several sequences take all their rows along, one of eight for nothing.
    const int vocabulary = q.base.planes ? q.base_rows + kDraftContext : s.head_rows, rows = l.lanes ? Rows * l.count : Steps;
    Places places;
    const Half* hidden = l.lanes ? q.normed : q.normed + H;
    if (s.grouped) {
        l.run(quantise_rows<4>, dim3(rows), 128, hidden, Operand{q.hidden, nullptr, nullptr, false});
        l.run(r4dchain_quant_act_i8_vec16<true>, dim3(Steps), 128, reinterpret_cast<const __hip_bfloat16*>(q.hidden), static_cast<signed char*>(q.operand),
              q.operand_scales, q.operand_sums, Steps, H, 128, 16);
        // cfg_for(BR_W2A8) at one row tile: one tile a block, its columns split over two waves.
        constexpr int split = 2;
        l.run_lds(r4dchain_gemm_w2a8_nt<1, 1, true>, dim3(vocabulary / 16, 1), split * 32, split * 256 * sizeof(float), static_cast<const signed char*>(q.operand), q.operand_scales, q.head_codes,
              q.head_scales, q.operand_sums, reinterpret_cast<__hip_bfloat16*>(q.logits), Steps, H, vocabulary, 1, split);
    } else {
        const int blocks = head_planes::kUnits * (s.head_encoding == PackedRowEncoding::SQ8 ? head_planes::kBlocks<8> : head_planes::kBlocks<6>);
        l.run(hidden_rows, dim3(rows), 128, hidden, Operand{q.hidden, nullptr, s.head.signs, false}, Operand{q.operand, q.operand_scales, nullptr, true});
        const auto* values = static_cast<const std::int8_t*>(q.operand);
        const dim3 grid((q.base.planes ? q.base_rows : vocabulary) / 16, l.lanes ? (l.count + 1) / 2 : 1);
        if (q.base.planes) {
            DraftLanes own{};
            if (l.lanes) own = *l.lanes;
            else own.of[0].context_rows = q.context_rows;
            for (int b = 0; b < l.count; ++b) places.own[b] = own.of[b].context_rows.ids;
            places.base = q.base.ids;
            places.base_rows = q.base_rows;
            if (l.lanes) {
                l.run(propose<2, 2 * Rows, float>, grid, 64, q.base.planes, kProxyBlocks, q.base.gains, values, q.logits, vocabulary);
                l.run(propose_context<2, Rows>, dim3(kDraftContext / 16, l.count), 64, own, values, q.logits, vocabulary);
            } else l.run(propose_reduced<2>, dim3(vocabulary / 16), 64, q.base, q.base_rows, q.context_rows, values, q.logits, vocabulary);
        } else l.run(l.lanes ? propose<2, 2 * Rows, Half> : propose<2, Steps, Half>, grid, 64, s.head.codes, blocks, static_cast<const Half*>(s.head.scales), values,
                     q.logits, vocabulary);
    }
    // topk_params and rowtopk_bf16_sharded_emit: every chunk hands on its best 32, so the result is exact.
    const int width = rowtopk_chunk_width(vocabulary, (vocabulary + 2047) / 2048), chunks = (vocabulary + width - 1) / width, waves = rowtopk_stage1_wpb(rows, chunks);
    if (chunks > kDraftChunks || width > GEN_TOPK_CH_U32) return hipErrorNotSupported;
    l.run(r4dchain_rowtopk_stage1_u32<8>, dim3((chunks + waves - 1) / waves, rows), 32 * waves, q.logits, q.parts, vocabulary, Wide, chunks, width);
    // The container's 2-bit head is in the original basis, the exact scores in the head's.
    if (s.grouped && s.head.signs) l.run(quantise_rows<4>, dim3(Steps), 128, q.normed + H, Operand{q.hidden, nullptr, s.head.signs, false});
    const auto exact = [&]<int Bits, bool Planes = false>() {
        l.run(rerank<Bits, Planes>, dim3(rows), 512, q.hidden, s.head.codes, s.head.groups, static_cast<const Half*>(s.head.scales), places, q.parts, chunks, q.cand_ids, q.cand);
    };
    if (s.head.tile_columns == kHeadPlanes) {
        if (s.head_encoding == PackedRowEncoding::SQ8) exact.template operator()<8, true>();
        else exact.template operator()<6, true>();
    } else switch (s.head_encoding) {
    case PackedRowEncoding::SQ4: exact.template operator()<4>(); break;
    case PackedRowEncoding::SQ5: exact.template operator()<5>(); break;
    case PackedRowEncoding::SQ6: exact.template operator()<6>(); break;
    case PackedRowEncoding::SQ8: exact.template operator()<8>(); break;
    default: return hipErrorNotSupported;
    }
    if (s.grouped && !l.status) l.status = grouped::selector_gate(s, l.w, q, l.stream);
    const bool coded = s.predecessor_scales >= 0;
    if (coded != (s.successor_scales >= 0)) return hipErrorNotSupported;
    const auto book = [&](std::int64_t rows, std::int64_t scales) { return Codebook{l.w + rows, coded ? reinterpret_cast<const float*>(l.w + scales) : nullptr}; };
    const auto predecessor = book(s.predecessor, s.predecessor_scales), successor = book(s.successor, s.successor_scales);
    const DraftWorth worth = step.worth ? *step.worth : DraftWorth{};
    if (l.lanes) {
        bool grows = false;
        for (int b = 0; b < l.count; ++b) grows = grows || l.lanes->of[b].step.tree;
        l.run(grows ? coded ? select_paths<true, true> : select_paths<false, true> : coded ? select_paths<true, false> : select_paths<false, false>,
              dim3(l.count), 512, *l.lanes, q.cand, q.cand_ids, q.gate, predecessor, successor);
    } else if (step.tree)
        l.run(coded ? select_tree<true> : select_tree<false>, dim3(1), 512, step, worth, q.cand, q.cand_ids, q.gate, predecessor, successor, result);
    else l.run(coded ? select_path<true> : select_path<false>, dim3(1), 512, step, worth, q.cand, q.cand_ids, q.gate, predecessor, successor, result);
    return l.result();
}
}

hipError_t draft_stamp(std::uint64_t* out, hipStream_t stream) { return R4D_EMIT(stream, stamp, dim3(1), dim3(32), 0, out) ? hipErrorLaunchFailure : hipSuccess; }

hipError_t pack_rows(const BlockDrafterSetup& s, const std::int32_t* ids, DraftRows to, int rows, bool update, hipStream_t stream) {
    const DraftBuffers none{};
    Launcher l{s, nullptr, none, stream};
    if (s.head.tile_columns != kHeadPlanes || rows % 16) return hipErrorNotSupported;
    const auto pack = [&]<int Bits>() {
        l.run(update ? pack_proxy<Bits, true> : pack_proxy<Bits, false>, dim3(rows / 16), 512, s.head.codes, s.head.groups, static_cast<const Half*>(s.head.scales), ids, to);
    };
    if (s.head_encoding == PackedRowEncoding::SQ8) pack.template operator()<8>();
    else pack.template operator()<6>();
    return l.result();
}

hipError_t best_tokens(const BlockDrafterSetup& s, const HeadBuffers& q, const std::uint16_t* hidden, const RowSequences& sequences, int rows,
                       std::int32_t* winners, float* share, hipStream_t stream) {
    if (s.head.tile_columns != kHeadPlanes || rows < 1 || rows > kHeadRows) return hipErrorNotSupported;
    const DraftBuffers none{};
    Launcher l{s, nullptr, none, stream};
    const int all = q.base_rows + kDraftContext;
    l.run(hidden_rows, dim3(rows), 128, hidden, Operand{q.hidden, nullptr, s.head.signs, false}, Operand{q.operand, q.operand_scales, nullptr, true});
    const auto* values = static_cast<const std::int8_t*>(q.operand);
    l.run(rows == 1 ? propose<2, 1, float> : rows <= Steps ? propose<2, Steps, float> : propose<2, 2 * Rows, float>, dim3(q.base_rows / 16, (rows + 15) / 16), 64,
          q.base.planes, kProxyBlocks, q.base.gains, values, q.scores, all);
    l.run(propose_own<2>, dim3(kDraftContext / 16, rows), 64, q.own, sequences, values, q.scores, all);
    const int width = rowtopk_chunk_width(all, (all + 2047) / 2048), chunks = (all + width - 1) / width, waves = rowtopk_stage1_wpb(rows, chunks);
    if (chunks > kDraftChunks || width > GEN_TOPK_CH_U32) return hipErrorNotSupported;
    l.run(r4dchain_rowtopk_stage1_u32<8>, dim3((chunks + waves - 1) / waves, rows), 32 * waves, q.scores, q.parts, all, Wide, chunks, width);
    l.run(s.head_encoding == PackedRowEncoding::SQ8 ? take_best<8> : take_best<6>, dim3(rows), 512, q.hidden, s.head.codes, s.head.groups,
          static_cast<const Half*>(s.head.scales), q.base, q.base_rows, q.own, sequences, q.parts, chunks, winners, q.operand_scales, share ? q.refined : nullptr);
    if (share) l.run(share_best, dim3(1), 512, q.scores, all, q.operand_scales, q.refined, share);
    return l.result();
}

hipError_t draft_block(const BlockDrafterSetup& s, const std::uint8_t* w, const DraftBuffers& q, const DraftHost& host, DraftStep step,
                       hipStream_t stream) {
    if (!s.grouped && s.head.tile_columns != kHeadPlanes) return hipErrorNotSupported;
    Launcher l{s, w, q, stream};
    const auto begin = [&]<int Bits>() {
        l.run(begin_stream<Bits>, dim3(Rows), 128, host.row, host.tokens, step, l.at(s.mask_row), l.at(s.layers[0].input_norm), q.stream, q.normed,
              s.grouped ? Operand{} : l.input(s.layers[0].attention_dyn));
    };
    if (!step.record) begin.template operator()<0>();
    else switch (host.tokens.encoding) {
    case PackedRowEncoding::SQ4: begin.template operator()<4>(); break;
    case PackedRowEncoding::SQ5: begin.template operator()<5>(); break;
    case PackedRowEncoding::SQ6: begin.template operator()<6>(); break;
    case PackedRowEncoding::SQ8: begin.template operator()<8>(); break;
    default: return hipErrorNotSupported;
    }
    return block(l, step, host.result);
}

hipError_t draft_contexts(const BlockDrafterSetup& s, const std::uint8_t* w, const DraftBuffers& q, const DraftLanes& lanes, int count, hipStream_t stream) {
    if (s.grouped || count < 1 || count > kDraftBatch) return hipErrorNotSupported;
    for (int b = 0; b < count; ++b) if (lanes.of[b].step.record) return hipErrorNotSupported;
    Launcher l{s, w, q, stream, &lanes, count};
    l.run(gather_taps_of, dim3(Layers, Rows * count), 256, lanes, q.used, q.taps);
    context(l, lanes.of[0].step);
    return l.result();
}

hipError_t draft_lanes(const BlockDrafterSetup& s, const std::uint8_t* w, const DraftBuffers& q, const DraftLanes& lanes, int count, hipStream_t stream) {
    if (const auto status = draft_contexts(s, w, q, lanes, count, stream); status != hipSuccess) return status;
    Launcher l{s, w, q, stream, &lanes, count};
    l.run(begin_streams, l.rows(), 128, lanes, l.at(s.mask_row), l.at(s.layers[0].input_norm), q.stream, q.normed, l.input(s.layers[0].attention_dyn));
    return block(l, lanes.of[0].step, nullptr);
}

} // namespace shifter_native::ops::pass
