// The screened output head (screened_head.h). The scoring pass has the shape of the drafter's (drafter.hip, score_tile, after Radiance's
// r4d_gemm_i8a8.hip; Apache License 2.0, see LICENSE and NOTICE), with one bit a weight and a scale for every 128 columns.
#include "screened_head.h"
#include "shifter/kernels/hip/linear/pquant/g4_rows_wmma.cuh"
#include "link.h"

#include <algorithm>

#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"

namespace shifter_native::ops::pass {
namespace {

using Half = std::uint16_t;
using Codes = r4d_u32x4;
typedef int Frag8 __attribute__((ext_vector_type(2)));
typedef int Sum8 __attribute__((ext_vector_type(8)));
constexpr int H = ScreenedHead::kWidth, Columns = ScreenedHead::kColumns, Tile = 16, Units = H / 256, Span = 128, Spans = H / Span;
constexpr int CodeTile = Tile * H / 8, ScaleTile = Tile * Spans * 2;

struct Scratch {
    unsigned best[Columns];         // the largest score of a column, as a key that orders like the score
    int listed;
};
static_assert(sizeof(Scratch) <= 256);
__device__ __forceinline__ unsigned key_of(float v) { const unsigned b = __float_as_uint(v); return b & 0x80000000u ? ~b : b | 0x80000000u; }
__device__ __forceinline__ float value_of(unsigned k) { return __uint_as_float(k & 0x80000000u ? k & 0x7fffffffu : ~k); }

// ---- the copy ----
//
// A tile holds 16 rows: eight units of 256 columns, 32 lanes by 16 bytes. Lane l has row l % 16 and, of every 16 columns, the first eight
// (l < 16) or the last eight, as the matrix cores take them: words 0 and 1 for the unit's first 128 columns, 2 and 3 for the others. Word w
// holds four steps of 16 columns: column e of the eight of step t is bit 8 (e % 4) + 2 t + e / 4, one for a negative weight. The scales of a
// tile are [16 spans][16 rows] FP16.
//
// A thread has one row's 128 columns, which one lane of the head's planes holds.
template <int Bits>
__global__ __launch_bounds__(128) void fit_rows(detail::PquantOperands p, std::uint8_t* codes, std::uint8_t* scales) {
    const int i = blockIdx.x * 128 + threadIdx.x, row = i / Spans, span = i % Spans, lane = row % Tile;
    if (row >= p.rows) return;
    unsigned from[4 * head_planes::kBlocks<Bits>], states[2] = {};
    for (int block = 0; block < head_planes::kBlocks<Bits>; ++block) {
        const head_planes::Words four = *head_planes::block_of<Bits>(p.codes, row / Tile, span / 2, span % 2 * 16 + lane, block);
        for (int j = 0; j < 4; ++j) from[4 * block + j] = four[j];
    }
    if constexpr (Bits < 8)
        for (int j = 0; j < 2; ++j) states[j] = reinterpret_cast<const unsigned*>(p.high + std::int64_t(row) * (H / 16) + span * 8)[j];
    unsigned words[2][2] = {};
    float square = 0;
    for (int s = 0; s < Span / 8; ++s) {
        unsigned part[2];
        head_planes::eight_codes<Bits>(from, s, part[0], part[1]);
        for (int g = 0; g < 2; ++g) {
            float v[4];
            head_planes::four_floats<Bits>(part[g], states[s / 8] >> (2 * (2 * (s % 8) + g)) & 3u, v);
            for (int e = 0; e < 4; ++e) {
                square += v[e] * v[e];
                words[s % 2][s / 8] |= unsigned(v[e] < 0) << (8 * e + s / 2 % 4 * 2 + g);
            }
        }
    }
    for (int half = 0; half < 2; ++half)
        for (int w = 0; w < 2; ++w)
            reinterpret_cast<unsigned*>(codes + std::int64_t(row / Tile) * CodeTile + (span / 2) * 512 + (half * 16 + lane) * 16)[span % 2 * 2 + w] = words[half][w];
    reinterpret_cast<_Float16*>(scales + std::int64_t(row / Tile) * ScaleTile)[span * Tile + lane] = _Float16(sqrtf(square / Span) * __bfloat162float(p.scales[row]));
}

// ---- the pass ----

// BF16 as round_head_input makes it, and INT8 with one scale a column: the eight codes that a lane multiplies in one step lie together,
// [unit][half][span][step]. Block 0 opens the pass's scratch.
__global__ __launch_bounds__(128) void prepare_columns(const float* input, __hip_bfloat16* rounded, std::int8_t* codes, float* scales, Scratch* scratch, R4dTail) {
    __shared__ float peaks[4];
    r4d_chain_wait();
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, at = threadIdx.x * 16;
    const std::int64_t column = std::int64_t(blockIdx.x) * H;
    float v[16], peak = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = input[column + at + i];
        rounded[column + at + i] = __float2bfloat16_rn(v[i]);
        peak = fmaxf(peak, fabsf(v[i]));
    }
    peak = r4d_wave_max(peak);
    if (!lane) peaks[wave] = peak;
    lds_barrier();
#pragma unroll
    for (int i = 0; i < 4; ++i) peak = fmaxf(peak, peaks[i]);
    const float scale = peak > 0 ? peak * (1.0f / 127.0f) : 1.0f, inverse = 1.0f / scale;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint2 q{0, 0};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const unsigned code = unsigned(int(rintf(fminf(fmaxf(v[half * 8 + e] * inverse, -127.0f), 127.0f)))) & 255u;
            (e < 4 ? q.x : q.y) |= code << 8 * (e % 4);
        }
        *reinterpret_cast<uint2*>(codes + column + at / 256 * 256 + half * 128 + at % 256 / 2) = q;
    }
    if (!threadIdx.x) {
        scales[blockIdx.x] = scale * (1.0f / 64.0f);        // a weight is 64 or -64 in the product
        scratch->best[blockIdx.x] = 0;
        if (!blockIdx.x) scratch->listed = 0;
    }
    r4d_chain_done();
}

// A block is one tile, its two waves split the columns. Its weights are on their way while the kernel in front still runs.
__global__ __launch_bounds__(64) void score_rows(const std::uint8_t* codes, const std::uint8_t* steps, const std::int8_t* values, const float* scales,
                                                 Half* out, int rows, int columns, Scratch* scratch, R4dTail) {
    constexpr int Waves = 2, Own = Units / Waves;
    __shared__ __align__(16) float sums[Waves][32][8];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, token = lane & 15, half = lane >> 4, column = min(token, columns - 1);
    const auto* tile = reinterpret_cast<const Codes*>(codes + std::int64_t(blockIdx.x) * CodeTile) + lane;
    const auto* step_rows = reinterpret_cast<const Codes*>(steps + std::int64_t(blockIdx.x) * ScaleTile) + half;
    const auto* from = reinterpret_cast<const Codes*>(values + std::int64_t(column) * H + half * 128);
    Codes w[Own], s[2 * Own];
#pragma unroll
    for (int n = 0; n < Own; ++n) w[n] = __builtin_nontemporal_load(tile + (wave * Own + n) * 32);
#pragma unroll
    for (int n = 0; n < 2 * Own; ++n) s[n] = __builtin_nontemporal_load(step_rows + (wave * 2 * Own + n) * 2);
    r4d_chain_wait_vec();
    float total[8] = {};
    const auto load_x = [&](Codes (&x)[8], int n) {
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = from[(wave * Own + n) * 16 + i];
    };
    Codes x[8], next_x[8];
    load_x(x, 0);
#pragma unroll
    for (int n = 0; n < Own; ++n) {
        if (n + 1 < Own) load_x(next_x, n + 1);
#pragma unroll
        for (int span = 0; span < 2; ++span) {
            Sum8 acc{};
#pragma unroll
            for (int step = 0; step < 8; ++step) {
                const unsigned word = w[n][span * 2 + step / 4];
                const Codes& eight = x[span * 4 + step / 2];
                Frag8 a, b;
                a[0] = int((word << (7 - step % 4 * 2) & 0x80808080u) | 0x40404040u);
                a[1] = int((word << (6 - step % 4 * 2) & 0x80808080u) | 0x40404040u);
                b[0] = int(eight[step % 2 * 2]); b[1] = int(eight[step % 2 * 2 + 1]);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acc, false);
            }
            // acc[j]: head row half * 8 + j against column `token`
#pragma unroll
            for (int j = 0; j < 8; ++j)
                total[j] = fmaf(float(acc[j]), float(__builtin_bit_cast(_Float16, Half(s[2 * n + span][j / 2] >> j % 2 * 16))), total[j]);
        }
        if (n + 1 < Own)
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = next_x[i];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) sums[wave][lane][j] = total[j];
    lds_barrier();
    if (!wave) {
        const float scale = scales[column];
        float y[8], best = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            y[j] = (sums[0][lane][j] + sums[1][lane][j]) * scale;
            best = fmaxf(best, y[j]);
        }
        best = fmaxf(best, __uint_as_float(r4d_xor_lane_u32<16>(__float_as_uint(best))));
        if (token < columns) {
            Codes packed;
#pragma unroll
            for (int i = 0; i < 4; ++i) packed[i] = bf16x2_rne(y[2 * i], y[2 * i + 1]);
            *reinterpret_cast<Codes*>(out + std::int64_t(token) * rows + blockIdx.x * Tile + half * 8) = packed;
            // Most tiles are far below the best one so far: they only read it.
            unsigned* to = &scratch->best[token];
            if (!half && key_of(best) > __hip_atomic_load(to, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) atomicMax(to, key_of(best));
        }
    }
    r4d_chain_done();
}

// The rows that any column wants scored again. A score that is not a number counts as wanted. Columns from *live on want none.
__global__ __launch_bounds__(256) void list_rows(const Half* scores, int rows, int columns, float margin, Scratch* scratch, std::int32_t* list, const std::int32_t* live, R4dTail) {
    r4d_chain_wait();
    if (live) columns = min(columns, *live);
    const int first = (blockIdx.x * 256 + threadIdx.x) * 8, lane = threadIdx.x & 31;
    unsigned wanted = 0;
    if (first < rows)
#pragma unroll 1
        for (int c = 0; c < columns; ++c) {
            const float threshold = value_of(scratch->best[c]) - margin;
            const Codes v = *reinterpret_cast<const Codes*>(scores + std::int64_t(c) * rows + first);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (!(__uint_as_float(v[i / 2] >> i % 2 * 16 << 16) < threshold)) wanted |= 1u << i;
        }
    const int mine = __popc(wanted);
    int sum = mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int before = __shfl_up(sum, o);
        if (lane >= o) sum += before;
    }
    int at = 0;
    if (lane == 31 && sum) at = atomicAdd(&scratch->listed, sum);
    at = __shfl(at, 31) + sum - mine;
    for (; wanted; wanted &= wanted - 1) list[at++] = first + __ffs(int(wanted)) - 1;
    r4d_chain_done();
}

// The head's own kernel body over sixteen listed rows at a time: a row's score does not depend on the rows beside it.
template <int Bits>
__global__ __launch_bounds__(256, 8) void score_listed(detail::PquantOperands p, detail::LinearBf16Output out, const Scratch* scratch, const std::int32_t* list,
                                                       R4dTail) {
    using Shape = detail::g4w::Shape<H, Columns, 1>;
    __shared__ float reduction[Shape::kSharedBytes / 4];
    r4d_chain_wait();
    const int count = scratch->listed;
#pragma unroll 1
    for (int at = blockIdx.x * Shape::kRows; at < count; at += gridDim.x * Shape::kRows) {
        detail::g4w::rows_body<Bits, H, Columns, 1, false>(p.x, p.tokens, p.codes, p.high, at, count, reduction,
            [&](int local, const float (&sums)[Columns]) {
                const int row = list[at + local];
                const float scale = __bfloat162float(p.scales[row]);
#pragma unroll
                for (int c = 0; c < Columns; ++c)
                    if (c < p.tokens) out.store(row, c, sums[c] * scale);
            }, detail::g4w::NoWait{}, [&](int place) { return list[place]; });
        __syncthreads();
    }
    r4d_chain_done();
}

// A wave for a column: the first best row of each of the two score sets.
__global__ __launch_bounds__(32) void audit_rows(const Half* exact, const Half* screened, int rows, const Scratch* scratch, std::uint64_t* audit, R4dTail) {
    r4d_chain_wait();
    const int column = blockIdx.x, lane = threadIdx.x;
    float best[2] = {-INFINITY, -INFINITY};
    int at[2] = {rows, rows};
    for (int r = lane; r < rows; r += 32)
        for (int i = 0; i < 2; ++i) {
            const float v = bf16_to_f32((i ? screened : exact)[std::int64_t(column) * rows + r]);
            if (v > best[i]) { best[i] = v; at[i] = r; }
        }
    for (int o = 16; o; o >>= 1)
        for (int i = 0; i < 2; ++i) {
            const float v = __shfl_xor(best[i], o);
            const int r = __shfl_xor(at[i], o);
            if (v > best[i] || (v == best[i] && r < at[i])) { best[i] = v; at[i] = r; }
        }
    if (!lane) {
        auto* to = reinterpret_cast<unsigned long long*>(audit);
        atomicAdd(to, 1ull);
        if (bf16_to_f32(screened[std::int64_t(column) * rows + at[0]]) == best[0]) atomicAdd(to + 1, 1ull);
        if (at[0] == at[1]) atomicAdd(to + 2, 1ull);
        if (!column) {
            atomicAdd(to + 3, static_cast<unsigned long long>(scratch->listed));
            atomicAdd(to + 4, 1ull);
        }
    }
    r4d_chain_done();
}

std::uint8_t* scales_of(const ScreenedHead& h) { return static_cast<std::uint8_t*>(h.proxy) + std::size_t(h.rows) * (H / 8); }
Scratch* scratch_of(const ScreenedHead& h) { return static_cast<Scratch*>(h.scratch); }
std::int32_t* list_of(const ScreenedHead& h) { return reinterpret_cast<std::int32_t*>(static_cast<std::uint8_t*>(h.scratch) + 256); }

} // namespace

bool in_planes(const PackedRows& bank, PackedRowEncoding encoding) {
    return bank.tile_columns == kHeadPlanes && bank.codes && bank.scales && (encoding == PackedRowEncoding::SQ8 || (encoding == PackedRowEncoding::SQ6 && bank.groups));
}

hipError_t fit_screened_head(const ScreenedHead& head, const PackedRows& bank, PackedRowEncoding encoding, hipStream_t stream) {
    if (!head.proxy || head.rows <= 0 || head.rows % Tile || !in_planes(bank, encoding)) return hipErrorInvalidValue;
    const detail::PquantOperands p{nullptr, nullptr, bank.codes, bank.groups, static_cast<const __hip_bfloat16*>(bank.scales), head.rows, H, 1};
    auto* codes = static_cast<std::uint8_t*>(head.proxy);
    const dim3 grid((head.rows * Spans + 127) / 128);
    if (encoding == PackedRowEncoding::SQ8) fit_rows<8><<<grid, 128, 0, stream>>>(p, codes, scales_of(head));
    else fit_rows<6><<<grid, 128, 0, stream>>>(p, codes, scales_of(head));
    return hipGetLastError();
}

hipError_t screen_head(const ScreenedHead& head, const PackedRows& bank, PackedRowEncoding encoding, const float* input, int columns,
                       void* rounded, void* activation, void* scores, hipStream_t stream, const std::int32_t* live) {
    const bool sq8 = encoding == PackedRowEncoding::SQ8;
    if (!head.proxy || !head.scratch || !input || !rounded || !activation || !scores || head.rows % Tile || columns < 1 || columns > Columns)
        return hipErrorInvalidValue;
    if (!in_planes(bank, encoding) || !links(stream, columns)) return hipErrorNotSupported;
    auto* codes = static_cast<std::int8_t*>(activation);
    auto* scales = reinterpret_cast<float*>(codes + std::size_t(columns) * H);
    auto* scratch = scratch_of(head);
    auto* out = static_cast<Half*>(scores);
    detail::PquantOperands p{static_cast<const __hip_bfloat16*>(rounded), nullptr, bank.codes, bank.groups,
                             static_cast<const __hip_bfloat16*>(bank.scales), head.rows, H, columns};
    const detail::LinearBf16Output to{static_cast<__hip_bfloat16*>(scores), head.rows};
    const bool failed =
        r4d_emit(stream, prepare_columns, dim3(columns), dim3(128), 0, input, static_cast<__hip_bfloat16*>(rounded), codes, scales, scratch) ||
        r4d_emit(stream, score_rows, dim3(head.rows / Tile), dim3(64), 0, static_cast<const std::uint8_t*>(head.proxy),
                 static_cast<const std::uint8_t*>(scales_of(head)), static_cast<const std::int8_t*>(codes), static_cast<const float*>(scales), out, head.rows, columns, scratch) ||
        r4d_emit(stream, list_rows, dim3((head.rows + 2047) / 2048), dim3(256), 0, static_cast<const Half*>(out), head.rows, columns, head.margin, scratch, list_of(head), live) ||
        r4d_emit(stream, sq8 ? score_listed<108> : score_listed<106>, dim3(128), dim3(256), 0, p, to, static_cast<const Scratch*>(scratch),
                 static_cast<const std::int32_t*>(list_of(head)));
    return failed ? hipErrorLaunchFailure : hipSuccess;
}

hipError_t audit_screened_head(const ScreenedHead& head, const void* exact, const void* screened, int columns, std::uint64_t* audit, hipStream_t stream) {
    if (!head.scratch || !exact || !screened || !audit) return hipErrorInvalidValue;
    return r4d_emit(stream, audit_rows, dim3(columns), dim3(32), 0, static_cast<const Half*>(exact), static_cast<const Half*>(screened), head.rows,
                    static_cast<const Scratch*>(scratch_of(head)), audit) ? hipErrorLaunchFailure : hipSuccess;
}

} // namespace shifter_native::ops::pass
