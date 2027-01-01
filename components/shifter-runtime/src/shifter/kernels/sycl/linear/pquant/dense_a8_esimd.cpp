#include "shifter/kernels/sycl/linear/pquant/packed_rows.h"
#include "shifter/kernels/sycl/linear/pquant/sq_codes.h"

#include "shifter/kernels/sycl/common/dependency.h"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

// ESIMD INT8 projection of protected A8 activations onto a bank that was repacked into the matrix units' VNNI layout
// ([width / 4][rows][4]). One hardware thread owns a tile of up to 64 tokens by 32 weight rows: sixteen 8 x 16 x 32 DPAS
// per 32 columns, with both operands streamed straight into registers by 2-D block loads (the VNNI bank needs no
// decoding). The thread double-buffers its operands: the loads of step s + 1 are in flight while the DPAS of step s run.
//
// The epilogue (token scale, optional outlier corrections, row scale, BF16 rounding) is done in registers and stored
// with 2-D block stores that clip at the token count.

namespace shifter_native::ops::sycl_backend {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using es::simd;
using BF = sycl::ext::oneapi::bfloat16;
using u32x16 = simd<std::uint32_t, 16>;

constexpr int kStep = 32;

// Row-major weights read in place (no VNNI copy). FORMAT names them: 8 for SQ8's signed bytes, 4, 5 or 6 for packed rows of 32 codes and
// their state bytes, 0 for the VNNI tiles. A transposed block load of 8 dwords returns [8 column dwords][rows]: for SQ8 the VNNI tile
// the DPAS takes, for the packed formats a step of 32 columns (at most 7 dwords), decoded in registers to that tile.
struct RowSurface {
    const std::uint32_t* base;   // 64-byte aligned first row of the surface
    unsigned width_m1, height_m1, pitch_m1;   // bytes - 1, rows - 1, bytes - 1
    int y0;                      // first row of this tile
};
template<int FORMAT>
inline constexpr int half_dwords = FORMAT == 8 ? 16 : 2 * FORMAT + 1;             // of a step of 32 columns
template<int FORMAT>
inline unsigned packed_row_bytes(int width) { return unsigned(width / 32 * half_dwords<FORMAT> * 2); }

// `rows` holds the 8 dwords from the start of step `step` on for 16 rows (OFFSET: the first of them, PITCH: the rows of the message).
template<int FORMAT, int OFFSET, int PITCH>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline simd<std::uint32_t, 128> step_tile(simd<std::uint32_t, 8 * PITCH>& rows, bool odd) {
    if constexpr (FORMAT == 8) return rows.template bit_cast_view<std::uint32_t, 8, PITCH>().template select<8, 1, 16, 1>(0, OFFSET).read();
    else {
        const int start = odd ? 16 : 0;                                          // an odd step begins in the middle of a dword
        const auto word = [&](int bit) SYCL_ESIMD_FUNCTION -> u32x16 {
            const int e = bit >> 5, shift = bit & 31;
            u32x16 x = rows.template select<16, 1>(e * PITCH + OFFSET);
            if (shift == 0) return x;
            x >>= shift;
            if (e < 7) x |= u32x16(rows.template select<16, 1>((e < 7 ? e + 1 : 7) * PITCH + OFFSET) << (32 - shift));
            return x;
        };
        simd<std::uint32_t, 128> tile;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            tile.template select<16, 1>(16 * j) = sq_weights<FORMAT, u32x16>(sq_spread<FORMAT, u32x16>(word(start + 4 * FORMAT * j)),
                                                                              word(start + 32 * FORMAT + 2 * j));
        return tile;
    }
}
template<int FORMAT, int ROWS>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline simd<std::uint32_t, 8 * ROWS> load_step(const RowSurface& rs, int step) {
    // past the end of a packed row the surface returns zeros
    return es::load_2d<std::uint32_t, 8, ROWS, 1, true, false>(rs.base, rs.width_m1, rs.height_m1, rs.pitch_m1, (step * half_dwords<FORMAT>) >> 1, rs.y0);
}
// The dword holding column `column` of 16 consecutive rows (the outlier correction).
template<int FORMAT>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline u32x16 load_b_column(
    const std::uint32_t* vnni, int rows, int row, int column, const RowSurface& rs, int row_offset) {
    if constexpr (FORMAT == 0) return es::block_load<std::uint32_t, 16>(vnni + std::size_t(column >> 2) * rows + row);
    else {
        const simd<std::uint32_t, 16> starts = (simd<std::uint32_t, 16>(0, 1) + unsigned(rs.y0 + row_offset)) * (rs.pitch_m1 + 1);
        const auto dword = [&](int e) SYCL_ESIMD_FUNCTION -> u32x16 { return es::gather<std::uint32_t, 16>(rs.base, simd<std::uint32_t, 16>(starts + unsigned(e) * 4u)); };
        if constexpr (FORMAT == 8) return dword(column >> 2);
        else {
            const int start = (column >> 5) * half_dwords<FORMAT> * 16, j = (column >> 2) & 7;
            const int code = start + 4 * FORMAT * j, state = start + 32 * FORMAT + 2 * j;
            u32x16 x = dword(code >> 5) >> unsigned(code & 31);
            if (code & 31) x |= u32x16(dword((code >> 5) + 1) << unsigned(32 - (code & 31)));       // the state bytes follow: within the row
            return sq_weights<FORMAT, u32x16>(sq_spread<FORMAT, u32x16>(x), u32x16(dword(state >> 5) >> unsigned(state & 31)));
        }
    }
}

// Loads `count` consecutive per-token values, treating tokens at or beyond `tokens` as zero.
template<class T, int N>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline simd<T, N> load_tokens(const T* values, int first, int tokens) {
    if (first + N <= tokens) return es::block_load<T, N>(values + first);
    simd<std::uint32_t, N> offsets = simd<std::uint32_t, N>(0, 1) + std::uint32_t(first);
    simd<std::uint32_t, N> bytes = offsets * std::uint32_t(sizeof(T));
    es::simd_mask<N> valid = offsets < std::uint32_t(tokens);
    simd<T, N> fallback(T(0));
    return es::gather<T, N>(values, bytes, valid, fallback);
}

template<int MT, int FORMAT = 0>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void tile_run(
    const std::int8_t* a_base, const std::uint32_t* b_base, int width, int rows, int tokens, int token0, int row0,
    const std::uint16_t* row_scales, const ProtectedA8Input& input, std::uint16_t* output, const RowSurface& rs = {}) {
    static_assert(MT == 8 || MT == 4);
    const unsigned a_height = unsigned(tokens) - 1, a_width = unsigned(width) - 1;
    const unsigned b_width = unsigned(rows) * 4 - 1, b_height = unsigned(width / 4) - 1;
    const int steps = width / kStep, pairs = steps / 2;

    simd<std::int32_t, 128> acc[MT][2];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int n = 0; n < 2; ++n) acc[m][n] = 0;

    // The activations come in 64-byte-wide messages (whole cache lines: a 32-byte-wide message touches every line twice and
    // the cache's line rate, not the matrix engine, becomes the limit): [32 tokens][64 columns] per message, two messages
    // for 64 tokens. Each DPAS reads its 8 x 32 byte tile through a region move. The weights come per 32 columns.
    simd<std::int8_t, 2048> alo, ahi;
    simd<std::uint32_t, 128> b[2][2];
    const auto load_a = [&](simd<std::int8_t, 2048>& target, int pair, int token) SYCL_ESIMD_FUNCTION {
        const int k = (pair < pairs ? pair : pairs - 1) * 64;
        target = es::load_2d<std::int8_t, 64, 32, 1>(a_base, a_width, a_height, a_width, k, token);
    };
    const auto load_b = [&](int stage, int step) SYCL_ESIMD_FUNCTION {
        const int checked = step < steps ? step : steps - 1;
        if constexpr (FORMAT != 0) {
            // one transposed message for the tile's 32 rows ([8 dwords][32 rows]), split into the two 16-row DPAS operands
            auto both = load_step<FORMAT, 32>(rs, checked);
            b[stage][0] = step_tile<FORMAT, 0, 32>(both, stage == 1);             // stage 1 holds the odd steps
            b[stage][1] = step_tile<FORMAT, 16, 32>(both, stage == 1);
        } else {
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                b[stage][n] = es::load_2d<std::uint32_t, 16, 8, 1>(b_base, b_width, b_height, b_width, row0 + 16 * n, checked * 8);
        }
    };
    const auto multiply = [&](int m, int half) SYCL_ESIMD_FUNCTION {
        simd<std::int8_t, 256> tile = (m < 4 ? alo : ahi).template bit_cast_view<std::int8_t, 32, 64>()
                                          .template select<8, 1, 32, 1>(8 * (m % 4), 32 * half).read();
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            acc[m][n] = xmx::dpas<8, 8, std::int32_t, std::int32_t, std::int8_t, std::int8_t>(
                acc[m][n], b[half][n].template bit_cast_view<std::int8_t>().read(), tile);
    };
    load_a(alo, 0, token0);
    if constexpr (MT == 8) load_a(ahi, 0, token0 + 32);
    load_b(0, 0);
    load_b(1, 1);
    #pragma unroll 1
    for (int p = 0; p < pairs; ++p) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) multiply(m, 0);
        load_b(0, 2 * p + 2);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            multiply(m, 1);
            if (m == 3) load_a(alo, p + 1, token0);                     // the first four tiles are done with alo
            if constexpr (MT == 8) if (m == 7) load_a(ahi, p + 1, token0 + 32);
        }
        load_b(1, 2 * p + 3);
    }

    // Epilogue ---------------------------------------------------------------------------------------------------------
    simd<float, MT * 8> token_scale = load_tokens<float, MT * 8>(input.scales, token0, tokens);
    simd<int, MT * 8> counts(0);
    if (input.correction_stride) counts = load_tokens<int, MT * 8>(input.correction_counts, token0, tokens);
    simd<float, 16> row_scale[2];
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        u32x16 raw = es::block_load<std::uint16_t, 16>(row_scales + row0 + 16 * n);
        raw <<= 16;
        row_scale[n] = raw.template bit_cast_view<float>().read();
    }
    int pending = 0;
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int j = 0; j < 8; ++j) pending |= counts[8 * m + j];

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (token0 + 8 * m >= tokens) break;
        simd<float, 128> f[2];
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            f[n] = acc[m][n];
            f[n] *= token_scale.template select<8, 1>(8 * m).template replicate_vs_w_hs<8, 1, 16, 0>(0);
        }
        if (pending != 0) {
            // Outlier columns the quantizer kept in floating point: add their exact contribution before the row scale.
            #pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                const int count = counts[8 * m + j];
                if (count <= 0) continue;
                const std::size_t token = std::size_t(token0 + 8 * m + j);
                const int* columns = input.correction_columns + token * input.correction_stride;
                const float* values = input.correction_values + token * input.correction_stride;
                simd<float, 16> correction[2] = {simd<float, 16>(0.0f), simd<float, 16>(0.0f)};
                #pragma unroll 1
                for (int c = 0; c < count && c < input.correction_stride; ++c) {
                    const int column = columns[c];
                    const float value = values[c];
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const u32x16 word = load_b_column<FORMAT>(b_base, rows, row0 + 16 * n, column, rs, 16 * n);
                        simd<std::int32_t, 16> weight = simd<std::int32_t, 16>(word << (24 - 8 * (column & 3)));
                        weight >>= 24;
                        correction[n] += simd<float, 16>(weight) * value;
                    }
                }
                #pragma unroll
                for (int n = 0; n < 2; ++n) f[n].template select<16, 1>(16 * j) += correction[n];
            }
        }
        simd<std::uint16_t, 256> packed_out;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            f[n] *= row_scale[n].template replicate<8>();
            simd<BF, 128> narrow = f[n];
            simd<std::uint16_t, 128> raw = narrow.template bit_cast_view<std::uint16_t>().read();
            #pragma unroll
            for (int j = 0; j < 8; ++j) packed_out.template select<16, 1>(32 * j + 16 * n) = raw.template select<16, 1>(16 * j);
        }
        es::store_2d<std::uint16_t, 32, 8>(output, unsigned(rows) * 2 - 1, a_height, unsigned(rows) * 2 - 1, row0,
                                           token0 + 8 * m, packed_out);
    }
}

// Split-K INT8 product with raw int32 results: the tile of 64 (MT = 8) or 32 (MT = 4) rows of A8 codes by 32 bank rows for the
// column range of pairs [pair_begin, pair_end) (64 columns each). Same operand streaming as tile_run; no epilogue.
template<int MT>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void partial_run(
    const std::int8_t* a_base, const std::uint32_t* b_base, int width, int rows, int tokens, int token0, int row0,
    int pair_begin, int pair_end, std::int32_t* out) {
    static_assert(MT == 8 || MT == 4);
    const unsigned a_height = unsigned(tokens) - 1, a_width = unsigned(width) - 1;
    const unsigned b_width = unsigned(rows) * 4 - 1, b_height = unsigned(width / 4) - 1;
    const int last_pair = pair_end - 1, last_step = 2 * pair_end - 1;

    simd<std::int32_t, 128> acc[MT][2];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int n = 0; n < 2; ++n) acc[m][n] = 0;

    simd<std::int8_t, 2048> alo, ahi;
    simd<std::uint32_t, 128> b[2][2];
    const auto load_a = [&](simd<std::int8_t, 2048>& target, int pair, int token) SYCL_ESIMD_FUNCTION {
        const int k = (pair < pair_end ? pair : last_pair) * 64;
        target = es::load_2d<std::int8_t, 64, 32, 1>(a_base, a_width, a_height, a_width, k, token);
    };
    const auto load_b = [&](int stage, int step) SYCL_ESIMD_FUNCTION {
        const int checked = step < last_step + 1 ? step : last_step;
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            b[stage][n] = es::load_2d<std::uint32_t, 16, 8, 1>(b_base, b_width, b_height, b_width, row0 + 16 * n, checked * 8);
    };
    const auto multiply = [&](int m, int half) SYCL_ESIMD_FUNCTION {
        simd<std::int8_t, 256> tile = (m < 4 ? alo : ahi).template bit_cast_view<std::int8_t, 32, 64>()
                                          .template select<8, 1, 32, 1>(8 * (m % 4), 32 * half).read();
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            acc[m][n] = xmx::dpas<8, 8, std::int32_t, std::int32_t, std::int8_t, std::int8_t>(
                acc[m][n], b[half][n].template bit_cast_view<std::int8_t>().read(), tile);
    };
    load_a(alo, pair_begin, token0);
    if constexpr (MT == 8) load_a(ahi, pair_begin, token0 + 32);
    load_b(0, 2 * pair_begin);
    load_b(1, 2 * pair_begin + 1);
    #pragma unroll 1
    for (int p = pair_begin; p < pair_end; ++p) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) multiply(m, 0);
        load_b(0, 2 * p + 2);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            multiply(m, 1);
            if (m == 3) load_a(alo, p + 1, token0);
            if constexpr (MT == 8) if (m == 7) load_a(ahi, p + 1, token0 + 32);
        }
        load_b(1, 2 * p + 3);
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (token0 + 8 * m >= tokens) break;
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            es::store_2d<std::int32_t, 16, 8>(out, unsigned(rows) * 4 - 1, a_height, unsigned(rows) * 4 - 1, row0 + 16 * n, token0 + 8 * m, acc[m][n]);
    }
}

// Work-group shape. The 16 threads of a work group share a core's L1: they cover `a` token tiles x `16 / a` row tiles, so each
// activation tile is fetched from L2 once per work group by `16 / a` threads and each weight tile once by `a` threads. A thread
// per tile in linear order (one row tile per eight consecutive token tiles) fetches 136 KB of operands per thread; eight token
// tiles by two row tiles fetch 72 KB, and the 2,048-token projections of the 4,096 x 2,048 and 8,192 x 2,048 banks run 8-10%
// faster (the matrix units are not the limit; the L2-to-L1 fills are).
constexpr unsigned kDenseGroup = 16;

// Order in which the work groups visit the (token tile, row tile) grid. A work group covers `a` token tiles x 16 / a row tiles.
// Consecutive work groups sweep every row group over one super-block of token groups before the next super-block starts, so the
// activations of a super-block (about 2 MB) stay in L2 while all the weight tiles stream past them. The plain order (all token groups
// of one row group, then the next row group) makes the resident working set the whole activation matrix once a window holds more
// than ~3,000 tokens; the L2 then thrashes in a way that depends on the token count (4,096 tokens ran 25% slower per token than
// 4,000, 8,192 tokens 30% slower than 8,000).
struct DenseOrder {
    unsigned a = 0;                 // token tiles per work group (0: linear order)
    unsigned token_tiles = 0;       // real token tiles (the last group may be padded with idle threads)
    unsigned token_groups = 0;      // ceil(token_tiles / a)
    unsigned row_groups = 0;        // row tiles / (16 / a)
    unsigned super_groups = 0;      // token groups per super-block
    unsigned full = 0, rem = 0;     // complete super-blocks and the token groups of the incomplete last one
    std::size_t threads = 0;        // work-items of the padded grid
};

inline DenseOrder dense_order(unsigned token_tiles, unsigned row_tiles, unsigned tile_tokens, unsigned k_bytes, std::size_t bank_bytes,
                              unsigned preferred, unsigned group = kDenseGroup) {
    static const bool linear_order = std::getenv("SHIFTER_B70_NO_DENSE_ARR") != nullptr;
    static const long super_env = std::getenv("SHIFTER_B70_DENSE_SUPER_TOKENS") ? std::atol(std::getenv("SHIFTER_B70_DENSE_SUPER_TOKENS")) : -1;
    DenseOrder o;
    o.token_tiles = token_tiles;
    if (!linear_order)
        for (const unsigned candidate : {8u, 4u, 2u, 1u})
            if (candidate <= std::min(preferred, group) && row_tiles % (group / candidate) == 0) { o.a = candidate; break; }
    if (o.a == 0) { o.threads = std::size_t(token_tiles) * row_tiles; return o; }
    o.token_groups = (token_tiles + o.a - 1) / o.a;
    o.row_groups = row_tiles / (group / o.a);
    // Activations of a super-block: what the weights leave of an ~18 MB budget, between 2 and 8 MB (measured: the 16 MB bank of 8,192 x
    // 2,048 wants 2 MB = 1,024 tokens; the 8 MB banks of 4,096 x 2,048 and 2,048 x 4,096 run best with 4-8 MB). The environment
    // overrides it in tokens (0: no blocking).
    const std::size_t budget = (std::size_t(18) << 20) > bank_bytes ? (std::size_t(18) << 20) - bank_bytes : 0;
    const std::size_t super_bytes = std::min<std::size_t>(std::max<std::size_t>(budget, std::size_t(2) << 20), std::size_t(8) << 20);
    const unsigned super_tokens = super_env >= 0 ? unsigned(super_env) : unsigned(std::max<std::size_t>(256, super_bytes / std::max(k_bytes, 1u)));
    o.super_groups = super_tokens == 0 ? o.token_groups : std::min(o.token_groups, std::max(1u, super_tokens / (tile_tokens * o.a)));
    o.full = o.token_groups / o.super_groups;
    o.rem = o.token_groups % o.super_groups;
    o.threads = std::size_t(o.token_groups) * o.row_groups * group;
    return o;
}

// Device side: thread `tile` of the grid -> (row tile, token tile). 32-bit arithmetic only.
__attribute__((always_inline)) inline void dense_tile(const DenseOrder& o, unsigned tile, int& row_tile, int& token_tile) {
    const unsigned wg = tile / kDenseGroup, in_wg = tile % kDenseGroup;
    const unsigned span = o.super_groups * o.row_groups;
    unsigned r, width, tg0;
    if (wg < o.full * span) { const unsigned sb = wg / span; r = wg - sb * span; width = o.super_groups; tg0 = sb * o.super_groups; }
    else { r = wg - o.full * span; width = o.rem; tg0 = o.full * o.super_groups; }
    const unsigned rg = r / width;
    token_tile = int((tg0 + (r - rg * width)) * o.a + in_wg % o.a);
    row_tile = int(rg * (kDenseGroup / o.a) + in_wg / o.a);
}

// The same order for a kernel without an integer division: the compiler makes that a call, which costs latency in front of the first load.
// n / d = n * ceil(2^32 / d) >> 32, exact while n * d < 2^32 (tiles times tiles of one window: below 2^26).
struct DensePlace {
    unsigned threads, token_tiles, group, a, row_step, whole, span, super_groups, rem, rem_first;
    std::uint64_t by_tokens, by_span, by_super, by_rem;
    static std::uint64_t inverse(unsigned d) { return d == 0 ? 0 : ((std::uint64_t(1) << 32) + d - 1) / d; }

    DensePlace(const DenseOrder& o, unsigned group)
        : threads(unsigned(o.threads)), token_tiles(o.token_tiles), group(group), a(o.a), row_step(o.a ? group / o.a : 0),
          whole(o.full * o.super_groups * o.row_groups), span(o.super_groups * o.row_groups), super_groups(o.super_groups), rem(o.rem),
          rem_first(o.full * o.super_groups), by_tokens(inverse(o.token_tiles)), by_span(inverse(span)), by_super(inverse(o.super_groups)),
          by_rem(inverse(o.rem)) {}

    __attribute__((always_inline)) static unsigned divided(unsigned n, std::uint64_t by) { return unsigned((std::uint64_t(n) * by) >> 32); }

    // Work group `wg`, its thread `in_wg` -> (row tile, token tile). `a` and `group` are powers of two.
    __attribute__((always_inline)) void at(unsigned wg, unsigned in_wg, int& row_tile, int& token_tile) const {
        if (a == 0) {
            const unsigned tile = wg * group + in_wg, row = divided(tile, by_tokens);
            row_tile = int(row);
            token_tile = int(tile - row * token_tiles);
            return;
        }
        unsigned r = wg - whole, width = rem, first = rem_first;
        std::uint64_t by = by_rem;
        if (wg < whole) {
            const unsigned block = divided(wg, by_span);
            r = wg - block * span; width = super_groups; first = block * super_groups; by = by_super;
        }
        const unsigned row_group = divided(r, by);
        unsigned row_in = 0, token_in = in_wg;                  // in_wg / a and in_wg % a, a <= 8
        for (unsigned bit = 8; bit > 0; bit >>= 1)
            if (token_in >= bit * a) { token_in -= bit * a; row_in += bit; }
        token_tile = int((first + (r - row_group * width)) * a + token_in);
        row_tile = int(row_group * row_step + row_in);
    }
};

// A thread of the padding ends at once: not before its kernel arguments have arrived.
template<class... Pointers>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void arguments_arrived(const DensePlace& place, Pointers... pointers) {
    namespace esx = sycl::ext::intel::experimental::esimd;
    const auto value = [](auto v) SYCL_ESIMD_FUNCTION { esx::wait(simd<std::uint64_t, 1>(std::uint64_t(v))); };
    (value(reinterpret_cast<std::uintptr_t>(pointers)), ...);
    value(place.token_tiles); value(place.a); value(place.whole); value(place.super_groups); value(place.rem_first);
    value(place.by_tokens); value(place.by_span); value(place.by_super); value(place.by_rem);
}

template<int MT>
sycl::event launch(sycl::queue& queue, PackedRowView bank, int first, int rows, const std::int8_t* packed, ProtectedA8Input input,
                   std::uint16_t* output, const sycl::event& dependency) {
    const int width = bank.width, tokens = input.tokens;
    // 32-bit tile arithmetic: a 64-bit division in a thread prologue costs several microseconds of latency on Xe2.
    const unsigned token_tiles = (unsigned(tokens) + MT * 8 - 1) / (MT * 8);
    const unsigned row_tiles = unsigned(rows) / 32;
    const std::uint16_t* row_scales = bank.scales + first;
    const auto* b_base = reinterpret_cast<const std::uint32_t*>(packed);
    // Token tiles per work group (the other 16 / a threads cover row tiles). Four x four fetch the fewest operand bytes per group
    // (a x 128 KB of activations + 16 / a x 64 KB of weights at a 2,048-wide bank); the order of the groups matters more (see DenseOrder).
    static const int forced = std::getenv("SHIFTER_B70_DENSE_ATILES") ? std::atoi(std::getenv("SHIFTER_B70_DENSE_ATILES")) : 0;
    const DenseOrder order = dense_order(token_tiles, row_tiles, MT * 8, unsigned(width), std::size_t(rows) * width, forced > 0 ? unsigned(forced) : 4u);
    const std::size_t global = (order.threads + kDenseGroup - 1) / kDenseGroup * kDenseGroup;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{global, std::size_t(kDenseGroup)}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const unsigned tile = unsigned(item.get_global_linear_id());
            if (tile >= order.threads) return;
            int row_tile, token_tile;
            if (order.a != 0) dense_tile(order, tile, row_tile, token_tile);
            else { row_tile = int(tile / token_tiles); token_tile = int(tile - unsigned(row_tile) * token_tiles); }
            if (unsigned(token_tile) >= token_tiles) return;
            tile_run<MT>(input.codes, b_base, width, rows, tokens, token_tile * MT * 8, row_tile * 32, row_scales, input, output);
        });
    });
}

// The same projection over row-major codes read in place: each 32-row tile finds its segment and loads transposed blocks of it.
template<int MT, int FORMAT>
sycl::event launch_rows(sycl::queue& queue, PackedRowView bank, int first, int rows, const DenseRowSegments& segments,
                        ProtectedA8Input input, std::uint16_t* output, const sycl::event& dependency) {
    const int width = bank.width, tokens = input.tokens;
    const unsigned token_tiles = (unsigned(tokens) + MT * 8 - 1) / (MT * 8);
    const unsigned row_tiles = unsigned(rows) / 32;
    const std::uint16_t* row_scales = bank.scales + first;
    static const int forced = std::getenv("SHIFTER_B70_DENSE_ATILES") ? std::atoi(std::getenv("SHIFTER_B70_DENSE_ATILES")) : 0;
    const DenseOrder order = dense_order(token_tiles, row_tiles, MT * 8, unsigned(width), std::size_t(rows) * width, forced > 0 ? unsigned(forced) : 4u);
    const std::size_t global = (order.threads + kDenseGroup - 1) / kDenseGroup * kDenseGroup;
    const DenseRowSegments table = segments;
    const unsigned row_bytes = packed_row_bytes<FORMAT>(width);
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{global, std::size_t(kDenseGroup)}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const unsigned tile = unsigned(item.get_global_linear_id());
            if (tile >= order.threads) return;
            int row_tile, token_tile;
            if (order.a != 0) dense_tile(order, tile, row_tile, token_tile);
            else { row_tile = int(tile / token_tiles); token_tile = int(tile - unsigned(row_tile) * token_tiles); }
            if (unsigned(token_tile) >= token_tiles) return;
            const int row = first + row_tile * 32;
            int s = 0;
            while (s + 1 < table.count && row >= table.begin[s + 1]) ++s;
            const RowSurface rs{reinterpret_cast<const std::uint32_t*>(table.source[s]), row_bytes - 1,
                                unsigned(table.begin[s + 1] - table.begin[s]) - 1, row_bytes - 1, row - table.begin[s]};
            tile_run<MT, FORMAT>(input.codes, nullptr, width, rows, tokens, token_tile * MT * 8, row_tile * 32, row_scales, input, output, rs);
        });
    });
}

// ---- Gate / up projection pair with the SwiGLU in the epilogue ----------------------------------------------------------------
//
// The shared expert's two banks ([rows][width] each, both in the VNNI layout) share the activations: a thread owns up to 64 tokens by
// one 16-row block of the gate bank and the matching block of the up bank, so a token's gate and up sums meet in the same lane of
// the two accumulators and the epilogue finishes the activation in registers (the arithmetic of `expert_swiglu` applied to the BF16
// rounded projections):
//
//   g = bf16(gate), u = bf16(up), mid = bf16(bf16(g * sigmoid(g)) * u)
//
// Only `mid` ([tokens][rows], half the bytes of the two projections) is stored.
template<int MT, int FORMAT = 0>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void tile_run_swiglu(
    const std::int8_t* a_base, const std::uint32_t* const (&b_base)[2], int width, int rows, int tokens, int token0, int row0,
    const std::uint16_t* const (&row_scales)[2], const ProtectedA8Input& input, std::uint16_t* output, const RowSurface& rs0 = {}, const RowSurface& rs1 = {}) {
    static_assert(MT == 8 || MT == 4);
    const unsigned a_height = unsigned(tokens) - 1, a_width = unsigned(width) - 1;
    const unsigned b_width = unsigned(rows) * 4 - 1, b_height = unsigned(width / 4) - 1;
    const int steps = width / kStep, pairs = steps / 2;

    simd<std::int32_t, 128> acc[MT][2];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int n = 0; n < 2; ++n) acc[m][n] = 0;

    simd<std::int8_t, 2048> alo, ahi;
    simd<std::uint32_t, 128> b[2][2];
    const auto load_a = [&](simd<std::int8_t, 2048>& target, int pair, int token) SYCL_ESIMD_FUNCTION {
        const int k = (pair < pairs ? pair : pairs - 1) * 64;
        target = es::load_2d<std::int8_t, 64, 32, 1>(a_base, a_width, a_height, a_width, k, token);
    };
    const auto load_b = [&](int stage, int step) SYCL_ESIMD_FUNCTION {
        const int checked = step < steps ? step : steps - 1;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            if constexpr (FORMAT != 0) {
                auto bank = load_step<FORMAT, 16>(n == 0 ? rs0 : rs1, checked);
                b[stage][n] = step_tile<FORMAT, 0, 16>(bank, stage == 1);
            } else b[stage][n] = es::load_2d<std::uint32_t, 16, 8, 1>(b_base[n], b_width, b_height, b_width, row0, checked * 8);
        }
    };
    const auto multiply = [&](int m, int half) SYCL_ESIMD_FUNCTION {
        simd<std::int8_t, 256> tile = (m < 4 ? alo : ahi).template bit_cast_view<std::int8_t, 32, 64>()
                                          .template select<8, 1, 32, 1>(8 * (m % 4), 32 * half).read();
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            acc[m][n] = xmx::dpas<8, 8, std::int32_t, std::int32_t, std::int8_t, std::int8_t>(
                acc[m][n], b[half][n].template bit_cast_view<std::int8_t>().read(), tile);
    };
    load_a(alo, 0, token0);
    if constexpr (MT == 8) load_a(ahi, 0, token0 + 32);
    load_b(0, 0);
    load_b(1, 1);
    #pragma unroll 1
    for (int p = 0; p < pairs; ++p) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) multiply(m, 0);
        load_b(0, 2 * p + 2);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            multiply(m, 1);
            if (m == 3) load_a(alo, p + 1, token0);
            if constexpr (MT == 8) if (m == 7) load_a(ahi, p + 1, token0 + 32);
        }
        load_b(1, 2 * p + 3);
    }

    simd<float, MT * 8> token_scale = load_tokens<float, MT * 8>(input.scales, token0, tokens);
    simd<int, MT * 8> counts(0);
    if (input.correction_stride) counts = load_tokens<int, MT * 8>(input.correction_counts, token0, tokens);
    simd<float, 16> row_scale[2];
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        u32x16 raw = es::block_load<std::uint16_t, 16>(row_scales[n] + row0);
        raw <<= 16;
        row_scale[n] = raw.template bit_cast_view<float>().read();
    }
    int pending = 0;
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int j = 0; j < 8; ++j) pending |= counts[8 * m + j];

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (token0 + 8 * m >= tokens) break;
        simd<float, 128> f[2];
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            f[n] = acc[m][n];
            f[n] *= token_scale.template select<8, 1>(8 * m).template replicate_vs_w_hs<8, 1, 16, 0>(0);
        }
        if (pending != 0) {
            // Outlier columns the quantizer kept in floating point: add their exact contribution before the row scale.
            #pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                const int count = counts[8 * m + j];
                if (count <= 0) continue;
                const std::size_t token = std::size_t(token0 + 8 * m + j);
                const int* columns = input.correction_columns + token * input.correction_stride;
                const float* values = input.correction_values + token * input.correction_stride;
                simd<float, 16> correction[2] = {simd<float, 16>(0.0f), simd<float, 16>(0.0f)};
                #pragma unroll 1
                for (int c = 0; c < count && c < input.correction_stride; ++c) {
                    const int column = columns[c];
                    const float value = values[c];
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const u32x16 word = load_b_column<FORMAT>(b_base[n], rows, row0, column, n == 0 ? rs0 : rs1, 0);
                        simd<std::int32_t, 16> weight = simd<std::int32_t, 16>(word << (24 - 8 * (column & 3)));
                        weight >>= 24;
                        correction[n] += simd<float, 16>(weight) * value;
                    }
                }
                #pragma unroll
                for (int n = 0; n < 2; ++n) f[n].template select<16, 1>(16 * j) += correction[n];
            }
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            f[n] *= row_scale[n].template replicate<8>();
            simd<BF, 128> narrow = f[n];
            f[n] = simd<float, 128>(narrow);
        }
        const simd<float, 128> gate = es::inv(1.0f + es::exp(-f[0]));
        simd<BF, 128> silu_narrow = f[0] * gate;
        const simd<float, 128> silu = simd<float, 128>(silu_narrow);
        simd<BF, 128> result = silu * f[1];
        es::store_2d<std::uint16_t, 16, 8>(output, unsigned(rows) * 2 - 1, a_height, unsigned(rows) * 2 - 1, row0, token0 + 8 * m,
                                           result.template bit_cast_view<std::uint16_t>().read());
    }
}

template<int MT>
sycl::event launch_swiglu(sycl::queue& queue, const std::uint32_t* gate_vnni, const std::uint32_t* up_vnni, const std::uint16_t* gate_scales,
                          const std::uint16_t* up_scales, int width, int rows, ProtectedA8Input input, std::uint16_t* output,
                          const sycl::event& dependency) {
    const int tokens = input.tokens;
    const unsigned token_tiles = (unsigned(tokens) + MT * 8 - 1) / (MT * 8);
    const unsigned row_tiles = unsigned(rows) / 16;
    static const int forced = std::getenv("SHIFTER_B70_SWIGLU_ATILES") ? std::atoi(std::getenv("SHIFTER_B70_SWIGLU_ATILES")) : 0;
    const DenseOrder order = dense_order(token_tiles, row_tiles, MT * 8, unsigned(width), std::size_t(2) * rows * width,
                                         forced > 0 ? unsigned(forced) : 4u);
    const std::size_t global = (order.threads + kDenseGroup - 1) / kDenseGroup * kDenseGroup;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{global, std::size_t(kDenseGroup)}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const unsigned tile = unsigned(item.get_global_linear_id());
            if (tile >= order.threads) return;
            int row_tile, token_tile;
            if (order.a != 0) dense_tile(order, tile, row_tile, token_tile);
            else { row_tile = int(tile / token_tiles); token_tile = int(tile - unsigned(row_tile) * token_tiles); }
            if (unsigned(token_tile) >= token_tiles) return;
            const std::uint32_t* const banks[2] = {gate_vnni, up_vnni};
            const std::uint16_t* const scales[2] = {gate_scales, up_scales};
            tile_run_swiglu<MT>(input.codes, banks, width, rows, tokens, token_tile * MT * 8, row_tile * 16, scales, input, output);
        });
    });
}

template<int MT, int FORMAT>
sycl::event launch_swiglu_rows(sycl::queue& queue, const std::uint8_t* gate_codes, const std::uint8_t* up_codes, const std::uint16_t* gate_scales,
                               const std::uint16_t* up_scales, int width, int rows, ProtectedA8Input input, std::uint16_t* output,
                               const sycl::event& dependency) {
    const int tokens = input.tokens;
    const unsigned token_tiles = (unsigned(tokens) + MT * 8 - 1) / (MT * 8);
    const unsigned row_tiles = unsigned(rows) / 16;
    static const int forced = std::getenv("SHIFTER_B70_SWIGLU_ATILES") ? std::atoi(std::getenv("SHIFTER_B70_SWIGLU_ATILES")) : 0;
    const DenseOrder order = dense_order(token_tiles, row_tiles, MT * 8, unsigned(width), std::size_t(2) * rows * width,
                                         forced > 0 ? unsigned(forced) : 4u);
    const std::size_t global = (order.threads + kDenseGroup - 1) / kDenseGroup * kDenseGroup;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{global, std::size_t(kDenseGroup)}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const unsigned tile = unsigned(item.get_global_linear_id());
            if (tile >= order.threads) return;
            int row_tile, token_tile;
            if (order.a != 0) dense_tile(order, tile, row_tile, token_tile);
            else { row_tile = int(tile / token_tiles); token_tile = int(tile - unsigned(row_tile) * token_tiles); }
            if (unsigned(token_tile) >= token_tiles) return;
            const std::uint32_t* const banks[2] = {nullptr, nullptr};
            const std::uint16_t* const scales[2] = {gate_scales, up_scales};
            const unsigned row_bytes = packed_row_bytes<FORMAT>(width);
            const RowSurface gate{reinterpret_cast<const std::uint32_t*>(gate_codes), row_bytes - 1, unsigned(rows) - 1, row_bytes - 1, row_tile * 16};
            const RowSurface up{reinterpret_cast<const std::uint32_t*>(up_codes), row_bytes - 1, unsigned(rows) - 1, row_bytes - 1, row_tile * 16};
            tile_run_swiglu<MT, FORMAT>(input.codes, banks, width, rows, tokens, token_tile * MT * 8, row_tile * 16, scales, input, output,
                                      gate, up);
        });
    });
}

// ---- BF16 projection on the matrix units ---------------------------------------------------------------------------------
//
// C[tokens][stride] = A[tokens][width] x W^T with BF16 operands and FP32 accumulation (one DPAS per 16 columns in ascending order, so
// the result equals the joint_matrix kernel's). The weights are in the matrix units' VNNI layout [width / 2][rows][2]: a dword per
// pair of consecutive columns of one row. Same tile and operand streaming as the INT8 projection: a thread owns up to 64 tokens by
// 32 rows, the activations arrive in 64-byte-wide messages ([32 tokens][32 columns]).
// The sums of up to MT x 8 tokens by 32 rows over the reduction steps [first, first + steps) of 16 columns (steps even).
template<int MT>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void bf16_accumulate(
    const std::uint16_t* a_base, const std::uint32_t* b_base, int width, int rows, int tokens, int token0, int row0, int first, int steps,
    simd<float, 128> (&acc)[MT][2]) {
    static_assert(MT == 8 || MT == 4);
    const unsigned a_height = unsigned(tokens) - 1, a_width = unsigned(width) * 2 - 1;
    const unsigned b_width = unsigned(rows) * 4 - 1, b_height = unsigned(width / 2) - 1;
    const int pairs = steps / 2;

    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int n = 0; n < 2; ++n) acc[m][n] = 0.0f;

    simd<std::uint16_t, 1024> alo, ahi;
    simd<std::uint32_t, 128> b[2][2];
    const auto load_a = [&](simd<std::uint16_t, 1024>& target, int pair, int token) SYCL_ESIMD_FUNCTION {
        const int k = first * 16 + (pair < pairs ? pair : pairs - 1) * 32;
        target = es::load_2d<std::uint16_t, 32, 32, 1>(a_base, a_width, a_height, a_width, k, token);
    };
    const auto load_b = [&](int stage, int step) SYCL_ESIMD_FUNCTION {
        const int checked = first + (step < steps ? step : steps - 1);
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            b[stage][n] = es::load_2d<std::uint32_t, 16, 8, 1>(b_base, b_width, b_height, b_width, row0 + 16 * n, checked * 8);
    };
    const auto multiply = [&](int m, int half) SYCL_ESIMD_FUNCTION {
        simd<std::uint16_t, 128> tile = (m < 4 ? alo : ahi).template bit_cast_view<std::uint16_t, 32, 32>()
                                            .template select<8, 1, 16, 1>(8 * (m % 4), 16 * half).read();
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            acc[m][n] = xmx::dpas<8, 8, float, float, BF, BF>(
                acc[m][n], b[half][n].template bit_cast_view<BF>().read(), tile.template bit_cast_view<BF>().read());
    };
    load_a(alo, 0, token0);
    if constexpr (MT == 8) load_a(ahi, 0, token0 + 32);
    load_b(0, 0);
    load_b(1, 1);
    #pragma unroll 1
    for (int p = 0; p < pairs; ++p) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) multiply(m, 0);
        load_b(0, 2 * p + 2);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            multiply(m, 1);
            if (m == 3) load_a(alo, p + 1, token0);
            if constexpr (MT == 8) if (m == 7) load_a(ahi, p + 1, token0 + 32);
        }
        load_b(1, 2 * p + 3);
    }
    // The last requests repeat operands that nothing uses: no thread may end while they are on their way.
    sycl::ext::intel::experimental::esimd::wait(alo);
    if constexpr (MT == 8) sycl::ext::intel::experimental::esimd::wait(ahi);
    #pragma unroll
    for (int half = 0; half < 2; ++half)
        #pragma unroll
        for (int n = 0; n < 2; ++n) sycl::ext::intel::experimental::esimd::wait(b[half][n]);
}

template<int MT, class Out>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void bf16_tile_run(
    const std::uint16_t* a_base, const std::uint32_t* b_base, int width, int rows, int tokens, int stride, int token0, int row0, Out* output,
    const std::uint16_t* scales) {
    static_assert(MT == 8 || MT == 4);
    const unsigned a_height = unsigned(tokens) - 1;
    simd<float, 128> acc[MT][2];
    bf16_accumulate<MT>(a_base, b_base, width, rows, tokens, token0, row0, 0, width / 16, acc);

    if (scales) {   // SQ9: the tiles hold the integer codes, the row scales follow the exact sums
        const simd<std::uint16_t, 32> raw = es::block_load<std::uint16_t, 32>(scales + row0, es::properties{es::alignment<4>});
        simd<std::uint32_t, 32> wide = raw;
        wide <<= 16;
        simd<float, 32> factor = wide.template bit_cast_view<float>().read();
        #pragma unroll
        for (int m = 0; m < MT; ++m)
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[m][n].template select<16, 1>(16 * j) *= factor.template select<16, 1>(16 * n).read();
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (token0 + 8 * m >= tokens) break;
        if constexpr (std::is_same_v<Out, float>) {
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                es::store_2d<float, 16, 8>(output, unsigned(stride) * 4 - 1, a_height, unsigned(stride) * 4 - 1, row0 + 16 * n, token0 + 8 * m, acc[m][n]);
        } else {
            simd<std::uint16_t, 256> packed_out;
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                simd<BF, 128> narrow = acc[m][n];
                simd<std::uint16_t, 128> raw = narrow.template bit_cast_view<std::uint16_t>().read();
                #pragma unroll
                for (int j = 0; j < 8; ++j) packed_out.template select<16, 1>(32 * j + 16 * n) = raw.template select<16, 1>(16 * j);
            }
            es::store_2d<std::uint16_t, 32, 8>(output, unsigned(stride) * 2 - 1, a_height, unsigned(stride) * 2 - 1, row0, token0 + 8 * m, packed_out);
        }
    }
}

template<int MT, class Out>
sycl::event launch_bf16(sycl::queue& queue, const std::uint16_t* input, const std::uint32_t* weights, int tokens, int width, int rows,
                        int stride, Out* output, const std::uint16_t* scales, const sycl::event& dependency) {
    const unsigned token_tiles = (unsigned(tokens) + MT * 8 - 1) / (MT * 8);
    const unsigned row_tiles = unsigned(rows) / 32;
    // The order of the INT8 projection: both operands are twice as large here, so a bank is less often in the L2 as a whole.
    static const int forced = std::getenv("SHIFTER_B70_DENSE_ATILES") ? std::atoi(std::getenv("SHIFTER_B70_DENSE_ATILES")) : 0;
    const DenseOrder order = dense_order(token_tiles, row_tiles, MT * 8, 2 * unsigned(width), std::size_t(2) * rows * width,
                                         forced > 0 ? unsigned(forced) : 4u);
    const DensePlace place(order, kDenseGroup);
    const std::size_t global = (order.threads + kDenseGroup - 1) / kDenseGroup * kDenseGroup;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{global, std::size_t(kDenseGroup)}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const unsigned group = unsigned(item.get_group_linear_id()), local = unsigned(item.get_local_linear_id());
            int row_tile, token_tile;
            place.at(group, local, row_tile, token_tile);
            arguments_arrived(place, input, weights, output, scales);
            if (group * kDenseGroup + local >= place.threads || unsigned(token_tile) >= place.token_tiles) return;
            bf16_tile_run<MT, Out>(input, weights, width, rows, tokens, stride, token_tile * MT * 8, row_tile * 32, output, scales);
        });
    });
}

// The projection with x / 4 * sigmoid(x / 4) of the BF16 results in its epilogue, stored tile-major in BF16
// [token block of 32][row / 16][token][16 rows] (a HyperConnection's low rank, the operand of its up projection). SPLITS threads share the
// reduction of a tile through local memory: a short window has few tiles.
template<int MT, int SPLITS>
sycl::event launch_bf16_quarter_silu(sycl::queue& queue, const std::uint16_t* input, const std::uint32_t* weights, int tokens, int width, int rows,
                                     std::uint16_t* output, const std::uint16_t* scales, const sycl::event& dependency) {
    static_assert(SPLITS == 1 || SPLITS >= MT);
    const unsigned token_tiles = (unsigned(tokens) + MT * 8 - 1) / (MT * 8), row_tiles = unsigned(rows) / 32;
    // One tile a work group: the rows of the bank pass over one block of activations before the next block is read.
    const DensePlace place(dense_order(token_tiles, row_tiles, MT * 8, 2 * unsigned(width), std::size_t(2) * rows * width, 1, 1), 1);
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{std::size_t(place.threads) * SPLITS, SPLITS}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            constexpr int TILE = 512, THREAD = MT * 2 * TILE;
            if constexpr (SPLITS > 1) es::slm_init<SPLITS * THREAD>();
            const int split = int(item.get_local_linear_id());
            int row_tile, token_tile;
            place.at(unsigned(item.get_group_linear_id()), 0, row_tile, token_tile);
            const int token0 = token_tile * MT * 8, row0 = row_tile * 32;
            const int steps = width / 16 / SPLITS;
            simd<float, 128> acc[MT][2];
            bf16_accumulate<MT>(input, weights, width, rows, tokens, token0, row0, split * steps, steps, acc);
            if constexpr (SPLITS > 1) {
                #pragma unroll
                for (int m = 0; m < MT; ++m)
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) es::slm_block_store<float, 128>(split * THREAD + (2 * m + n) * TILE, acc[m][n]);
                es::barrier();
                if (split >= MT) return;
            }
            simd<float, 32> factor = 1.0f;
            if (scales) {
                const simd<std::uint16_t, 32> raw = es::block_load<std::uint16_t, 32>(scales + row0, es::properties{es::alignment<4>});
                simd<std::uint32_t, 32> wide = raw;
                wide <<= 16;
                factor = wide.template bit_cast_view<float>().read();
            }
            const auto finish = [&](simd<float, 128> sum, int m, int n) SYCL_ESIMD_FUNCTION {
                const int token = token0 + 8 * m, row = row0 + 16 * n;
                if (token >= tokens) return;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sum.template select<16, 1>(16 * j) *= factor.template select<16, 1>(16 * n).read();
                simd<BF, 128> projected = sum;
                simd<BF, 128> quarter = simd<float, 128>(projected) * 0.25f;
                const simd<float, 128> value = quarter;
                // evaluated on the positive side so BF16 midpoints round as in the reference
                const simd<float, 128> e = es::exp(-es::abs(value));
                const simd<float, 128> tail = es::div_ieee(e, simd<float, 128>(e + 1.0f));
                simd<float, 128> activated = value * tail;
                activated.merge(value - value * tail, value >= 0.0f);
                simd<BF, 128> narrow = activated;
                es::block_store<std::uint16_t, 128>(output + (std::size_t(token / 32) * (rows / 16) + row / 16) * 512 + (token % 32) * 16,
                                                    narrow.template bit_cast_view<std::uint16_t>().read());
            };
            if constexpr (SPLITS > 1) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    simd<float, 128> sum = es::slm_block_load<float, 128>((2 * split + n) * TILE);
                    #pragma unroll
                    for (int s = 1; s < SPLITS; ++s) sum += es::slm_block_load<float, 128>(s * THREAD + (2 * split + n) * TILE);
                    finish(sum, split, n);
                }
            } else {
                #pragma unroll
                for (int m = 0; m < MT; ++m)
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) finish(acc[m][n], m, n);
            }
        });
    });
}

template<class Out>
sycl::event project_bf16_esimd_impl(sycl::queue& queue, const std::uint16_t* input, const std::uint32_t* weights, int tokens, int width,
                                    int rows, int stride, Out* output, const std::uint16_t* scales, const sycl::event& dependency) {
    if (!project_bf16_esimd_supported(tokens, width, rows, stride) || !input || !weights || !output)
        throw std::invalid_argument("Invalid ESIMD BF16 projection operands");
    const std::int64_t tiles8 = std::int64_t((tokens + 63) / 64) * (rows / 32);
    if (tiles8 >= 1024) return launch_bf16<8, Out>(queue, input, weights, tokens, width, rows, stride, output, scales, dependency);
    return launch_bf16<4, Out>(queue, input, weights, tokens, width, rows, stride, output, scales, dependency);
}

}  // namespace

bool project_dense_a8_esimd_supported(PackedRowView bank, int rows, int tokens) {
    return bank.width % 64 == 0 && bank.width >= 128 && rows % 32 == 0 && rows > 0 && tokens > 0 && bank.scales;
}

sycl::event project_dense_a8_esimd(sycl::queue& queue, PackedRowView bank, int first, int rows, const std::int8_t* packed,
                                   ProtectedA8Input input, std::uint16_t* output, const sycl::event& dependency) {
    if (!project_dense_a8_esimd_supported(bank, rows, input.tokens) || !packed || !output || !input.codes || !input.scales ||
        (input.correction_stride && (!input.correction_counts || !input.correction_columns || !input.correction_values)))
        throw std::invalid_argument("Invalid dense A8 ESIMD projection operands");
    const auto tiles = [&](int mt) { return std::int64_t((input.tokens + mt * 8 - 1) / (mt * 8)) * (rows / 32); };
    if (tiles(8) >= 1024) return launch<8>(queue, bank, first, rows, packed, input, output, dependency);
    return launch<4>(queue, bank, first, rows, packed, input, output, dependency);
}


bool project_dense_a8_swiglu_esimd_supported(PackedRowView gate, PackedRowView up, int rows, int tokens) {
    return gate.width == up.width && gate.width % 64 == 0 && gate.width >= 128 && rows % 16 == 0 && rows > 0 && tokens >= 64 &&
           gate.scales && up.scales;
}

sycl::event project_dense_a8_swiglu_esimd(sycl::queue& queue, PackedRowView gate, PackedRowView up, int rows, const std::int8_t* gate_packed,
                                          const std::int8_t* up_packed, ProtectedA8Input input, std::uint16_t* output,
                                          const sycl::event& dependency) {
    if (!project_dense_a8_swiglu_esimd_supported(gate, up, rows, input.tokens) || !gate_packed || !up_packed || !output || !input.codes ||
        !input.scales || (input.correction_stride && (!input.correction_counts || !input.correction_columns || !input.correction_values)))
        throw std::invalid_argument("Invalid dense A8 SwiGLU ESIMD projection operands");
    const auto* gate_base = reinterpret_cast<const std::uint32_t*>(gate_packed);
    const auto* up_base = reinterpret_cast<const std::uint32_t*>(up_packed);
    const std::int64_t tiles8 = std::int64_t((input.tokens + 63) / 64) * (rows / 16);
    if (tiles8 >= 1024)
        return launch_swiglu<8>(queue, gate_base, up_base, gate.scales, up.scales, gate.width, rows, input, output, dependency);
    return launch_swiglu<4>(queue, gate_base, up_base, gate.scales, up.scales, gate.width, rows, input, output, dependency);
}

// The row format of an in-place projection (0: none). Packed rows need their codes and state bytes interleaved in steps of 32 columns.
static int in_place_format(PackedRowEncoding encoding, const PackedRowView& bank, bool gathered) {
    if (bank.tiled) return 0;
    if (encoding == PackedRowEncoding::SQ8) return bank.interleaved ? 0 : 8;
    if (!(bank.interleaved || gathered) || bank.width % 128) return 0;
    return encoding == PackedRowEncoding::SQ4 ? 4 : encoding == PackedRowEncoding::SQ5 ? 5 : encoding == PackedRowEncoding::SQ6 ? 6 : 0;
}
template<class Launch>
static sycl::event with_format(int format, Launch&& launch) {
    switch (format) {
        case 4: return launch.template operator()<4>();
        case 5: return launch.template operator()<5>();
        case 6: return launch.template operator()<6>();
        default: return launch.template operator()<8>();
    }
}

bool project_dense_a8_esimd_rows_supported(PackedRowEncoding encoding, PackedRowView bank, int first, int rows, int tokens, const DenseRowSegments& segments) {
    if (!project_dense_a8_esimd_supported(bank, rows, tokens) || !in_place_format(encoding, bank, true) || first < 0 || first % 32 ||
        segments.count <= 0 || segments.count > DenseRowSegments::max_segments || segments.begin[0] != 0 ||
        segments.begin[segments.count] < first + rows)
        return false;
    for (int s = 0; s < segments.count; ++s)
        if (!segments.source[s] || reinterpret_cast<std::uintptr_t>(segments.source[s]) % 64 ||
            segments.begin[s] % 32 || segments.begin[s + 1] <= segments.begin[s]) return false;
    return true;
}

sycl::event project_dense_a8_esimd_rows(sycl::queue& queue, PackedRowEncoding encoding, PackedRowView bank, int first, int rows, const DenseRowSegments& segments,
                                        ProtectedA8Input input, std::uint16_t* output, const sycl::event& dependency) {
    if (!project_dense_a8_esimd_rows_supported(encoding, bank, first, rows, input.tokens, segments) || !output || !input.codes || !input.scales ||
        (input.correction_stride && (!input.correction_counts || !input.correction_columns || !input.correction_values)))
        throw std::invalid_argument("Invalid row-major dense A8 ESIMD projection operands");
    const auto tiles = [&](int mt) { return std::int64_t((input.tokens + mt * 8 - 1) / (mt * 8)) * (rows / 32); };
    return with_format(in_place_format(encoding, bank, true), [&]<int FORMAT>() {
        if (tiles(8) >= 1024) return launch_rows<8, FORMAT>(queue, bank, first, rows, segments, input, output, dependency);
        return launch_rows<4, FORMAT>(queue, bank, first, rows, segments, input, output, dependency);
    });
}

bool project_dense_a8_swiglu_esimd_rows_supported(PackedRowEncoding encoding, PackedRowView gate, PackedRowView up, int rows, int tokens) {
    return project_dense_a8_swiglu_esimd_supported(gate, up, rows, tokens) && in_place_format(encoding, gate, false) && in_place_format(encoding, up, false) && gate.codes && up.codes &&
           reinterpret_cast<std::uintptr_t>(gate.codes) % 64 == 0 && reinterpret_cast<std::uintptr_t>(up.codes) % 64 == 0;
}

sycl::event project_dense_a8_swiglu_esimd_rows(sycl::queue& queue, PackedRowEncoding encoding, PackedRowView gate, PackedRowView up, int rows, ProtectedA8Input input,
                                               std::uint16_t* output, const sycl::event& dependency) {
    if (!project_dense_a8_swiglu_esimd_rows_supported(encoding, gate, up, rows, input.tokens) || !output || !input.codes || !input.scales ||
        (input.correction_stride && (!input.correction_counts || !input.correction_columns || !input.correction_values)))
        throw std::invalid_argument("Invalid row-major dense A8 SwiGLU ESIMD projection operands");
    const std::int64_t tiles8 = std::int64_t((input.tokens + 63) / 64) * (rows / 16);
    return with_format(in_place_format(encoding, gate, false), [&]<int FORMAT>() {
        if (tiles8 >= 1024)
            return launch_swiglu_rows<8, FORMAT>(queue, gate.codes, up.codes, gate.scales, up.scales, gate.width, rows, input, output, dependency);
        return launch_swiglu_rows<4, FORMAT>(queue, gate.codes, up.codes, gate.scales, up.scales, gate.width, rows, input, output, dependency);
    });
}

bool project_int8_partials_esimd_supported(int tokens_padded, int width, int rows, int splits) {
    return tokens_padded > 0 && rows > 0 && rows % 32 == 0 && splits > 0 && width % (64 * splits) == 0 && width >= 128;
}

sycl::event project_int8_partials_esimd(sycl::queue& queue, const std::int8_t* codes, const std::int8_t* vnni, int tokens_padded, int width,
                                        int rows, int splits, std::int32_t* partials, const sycl::event& dependency) {
    if (!codes || !vnni || !partials || !project_int8_partials_esimd_supported(tokens_padded, width, rows, splits))
        throw std::invalid_argument("Invalid ESIMD INT8 partial product operands");
    static const bool part_arr_env = std::getenv("SHIFTER_B70_NO_DENSE_ARR") == nullptr;
    const unsigned row_tiles = unsigned(rows) / 32;
    const auto launch_with = [&]<int MT>() {
        const unsigned token_tiles = (unsigned(tokens_padded) + MT * 8 - 1) / (MT * 8);
        const unsigned tiles = unsigned(splits) * token_tiles * row_tiles;
        // Work groups of 16 threads cover two token tiles x eight row tiles when the bank has eight row tiles, so the operand tiles
        // the threads share are fetched from L2 once per work group.
        const bool paired = part_arr_env && row_tiles == 8 && token_tiles % 2 == 0;
        const unsigned kGroup = paired ? 16u : 8u;
        const std::size_t global = (std::size_t(tiles) + kGroup - 1) / kGroup * kGroup;
        const int pairs_per_split = width / (64 * splits);
        const auto* b_base = reinterpret_cast<const std::uint32_t*>(vnni);
        return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, dependency);
            h.parallel_for(sycl::nd_range<1>{global, std::size_t(kGroup)}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                const unsigned tile = unsigned(item.get_global_linear_id());
                if (tile >= tiles) return;
                unsigned row_tile = tile % row_tiles, rest = tile / row_tiles;
                unsigned token_tile = rest % token_tiles, split = rest / token_tiles;
                if (paired) {
                    const unsigned wg = tile >> 4, in_wg = tile & 15u, wg_tokens = token_tiles / 2;
                    row_tile = in_wg & 7u;
                    token_tile = (wg % wg_tokens) * 2 + (in_wg >> 3);
                    split = wg / wg_tokens;
                }
                partial_run<MT>(codes, b_base, width, rows, tokens_padded, int(token_tile) * MT * 8, int(row_tile) * 32,
                                int(split) * pairs_per_split, (int(split) + 1) * pairs_per_split,
                                partials + std::size_t(split) * std::size_t(tokens_padded) * std::size_t(rows));
            });
        });
    };
    const unsigned tiles8 = unsigned(splits) * ((unsigned(tokens_padded) + 63) / 64) * row_tiles;
    return tiles8 >= 1024 ? launch_with.template operator()<8>() : launch_with.template operator()<4>();
}

sycl::event project_bf16_quarter_silu(sycl::queue& queue, const std::uint16_t* input, const std::uint32_t* weights, int tokens, int width,
                                      int rows, std::uint16_t* output, const std::uint16_t* row_scales, const sycl::event& dependency) {
    if (!project_bf16_esimd_supported(tokens, width, rows, rows) || width % 512 || !input || !weights || !output)
        throw std::invalid_argument("Invalid activated BF16 projection operands");
    if (tokens <= 256) return launch_bf16_quarter_silu<4, 16>(queue, input, weights, tokens, width, rows, output, row_scales, dependency);
    if (tokens <= 2048) return launch_bf16_quarter_silu<4, 4>(queue, input, weights, tokens, width, rows, output, row_scales, dependency);
    return launch_bf16_quarter_silu<4, 1>(queue, input, weights, tokens, width, rows, output, row_scales, dependency);
}

bool project_bf16_esimd_supported(int tokens, int width, int rows, int stride) {
    return tokens >= 16 && width >= 64 && width % 32 == 0 && rows > 0 && rows % 32 == 0 && stride >= rows && stride % 8 == 0;
}

sycl::event project_bf16_esimd(sycl::queue& queue, const std::uint16_t* input, const std::uint32_t* weights, int tokens, int width,
                               int rows, int stride, std::uint16_t* output, const sycl::event& dependency, const std::uint16_t* scales) {
    return project_bf16_esimd_impl<std::uint16_t>(queue, input, weights, tokens, width, rows, stride, output, scales, dependency);
}

sycl::event project_bf16_esimd(sycl::queue& queue, const std::uint16_t* input, const std::uint32_t* weights, int tokens, int width,
                               int rows, int stride, float* output, const sycl::event& dependency) {
    return project_bf16_esimd_impl<float>(queue, input, weights, tokens, width, rows, stride, output, nullptr, dependency);
}

// ---- Split-K BF16 projection of a pair of skinny matrices ------------------------------------------------------------------
//
// The two control matrices of a gated delta layer ([32][width] each, one VNNI bank of 64 rows) multiply every token's rotated activations.
// With only 64 weight rows a conventional tile layout leaves most of the machine idle (a thread owns 32 rows x up to 64 tokens), so the
// reduction is split instead: a work group of kSkinnySplits threads owns 16 tokens, thread s accumulates the contiguous range
// [s, s + 1) * width / kSkinnySplits with two token tiles x four row tiles of DPAS, and the partial sums meet in local memory (added in
// split order, so the result does not depend on scheduling). Rows [0, rows_each) go to the first FP32 output, the rest to the second.
constexpr int kSkinnySplits = 8;
constexpr int kSkinnyTokens = 16;

bool project_bf16_pair_esimd_supported(int tokens, int width, int rows_each) {
    return tokens >= 1 && width > 0 && width % (32 * kSkinnySplits) == 0 && rows_each == 32;
}

sycl::event project_bf16_pair_esimd(sycl::queue& queue, const std::uint16_t* input, const std::uint32_t* weights, int tokens, int width,
                                    int rows_each, float* first_output, float* second_output, const sycl::event& dependency) {
    if (!project_bf16_pair_esimd_supported(tokens, width, rows_each) || !input || !weights || !first_output || !second_output)
        throw std::invalid_argument("Invalid ESIMD BF16 projection pair operands");
    const int rows = 2 * rows_each;
    const std::size_t groups = (std::size_t(tokens) + kSkinnyTokens - 1) / kSkinnyTokens;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{groups * kSkinnySplits, std::size_t(kSkinnySplits)}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            es::slm_init<kSkinnySplits * 8 * 512>();
            const int split = int(item.get_local_linear_id());
            const int token0 = int(item.get_group_linear_id()) * kSkinnyTokens;
            const unsigned a_height = unsigned(tokens) - 1, a_width = unsigned(width) * 2 - 1;
            const unsigned b_width = unsigned(rows) * 4 - 1, b_height = unsigned(width / 2) - 1;
            const int range = width / kSkinnySplits, pairs = range / 32;
            const int k_first = split * range;

            simd<float, 128> acc[2][4];
            #pragma unroll
            for (int m = 0; m < 2; ++m)
                #pragma unroll
                for (int n = 0; n < 4; ++n) acc[m][n] = 0.0f;

            simd<std::uint16_t, 512> a;
            simd<std::uint32_t, 128> b[2][4];
            const auto load = [&](simd<std::uint16_t, 512>& a_target, simd<std::uint32_t, 128> (&b_target)[2][4], int pair) SYCL_ESIMD_FUNCTION {
                const int k = k_first + (pair < pairs ? pair : pairs - 1) * 32;
                a_target = es::load_2d<std::uint16_t, 32, 16, 1>(input, a_width, a_height, a_width, k, token0);
                #pragma unroll
                for (int half = 0; half < 2; ++half)
                    #pragma unroll
                    for (int n = 0; n < 4; ++n)
                        b_target[half][n] = es::load_2d<std::uint32_t, 16, 8, 1>(weights, b_width, b_height, b_width, 16 * n, (k + 16 * half) / 2);
            };
            load(a, b, 0);
            #pragma unroll 1
            for (int p = 0; p < pairs; ++p) {
                simd<std::uint16_t, 512> next_a;
                simd<std::uint32_t, 128> next_b[2][4];
                load(next_a, next_b, p + 1);
                #pragma unroll
                for (int half = 0; half < 2; ++half)
                    #pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        simd<std::uint16_t, 128> tile = a.template bit_cast_view<std::uint16_t, 16, 32>()
                                                            .template select<8, 1, 16, 1>(8 * m, 16 * half).read();
                        #pragma unroll
                        for (int n = 0; n < 4; ++n)
                            acc[m][n] = xmx::dpas<8, 8, float, float, BF, BF>(
                                acc[m][n], b[half][n].template bit_cast_view<BF>().read(), tile.template bit_cast_view<BF>().read());
                    }
                a = next_a;
                #pragma unroll
                for (int half = 0; half < 2; ++half)
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) b[half][n] = next_b[half][n];
            }

            #pragma unroll
            for (int m = 0; m < 2; ++m)
                #pragma unroll
                for (int n = 0; n < 4; ++n) es::slm_block_store<float, 128>((split * 8 + m * 4 + n) * 512, acc[m][n]);
            es::barrier();
            // Thread t sums block t (token tile t / 4, row tile t % 4) over the splits in ascending order.
            const int m = split / 4, n = split % 4;
            simd<float, 128> sum = es::slm_block_load<float, 128>(split * 512);
            #pragma unroll
            for (int s = 1; s < kSkinnySplits; ++s) sum += es::slm_block_load<float, 128>((s * 8 + split) * 512);
            const int row = 16 * n;
            float* output = row < rows_each ? first_output : second_output;
            const int column = row < rows_each ? row : row - rows_each;
            es::store_2d<float, 16, 8>(output, unsigned(rows_each) * 4 - 1, a_height, unsigned(rows_each) * 4 - 1, column, token0 + 8 * m, sum);
        });
    });
}

sycl::event repack_bf16_vnni(sycl::queue& queue, const std::uint16_t* weights, int rows, int width, std::uint32_t* packed,
                             const sycl::event& dependency) {
    if (!weights || !packed || rows <= 0 || width <= 0 || width % 2) throw std::invalid_argument("Invalid BF16 VNNI repack operands");
    const std::size_t pairs = std::size_t(width) / 2;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{std::size_t(rows) * pairs}, [=](sycl::id<1> index) {
            const std::size_t row = index[0] / pairs, pair = index[0] % pairs;
            const std::uint32_t low = weights[row * std::size_t(width) + 2 * pair], high = weights[row * std::size_t(width) + 2 * pair + 1];
            packed[pair * std::size_t(rows) + row] = low | (high << 16);
        });
    });
}

// Diagnostic (SHIFTER_B70_GDN_OOO_PROBE): an independent ESIMD copy kernel built in this large-register translation unit.
sycl::event probe_copy_esimd(sycl::queue& queue, const std::uint32_t* source, std::uint32_t* target, std::size_t words,
                             const sycl::event& dependency) {
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{words / 256, 16}, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const std::size_t base = it.get_global_id(0) * 256;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                simd<std::uint32_t, 64> v = es::block_load<std::uint32_t, 64>(source + base + 64 * j);
                es::block_store<std::uint32_t, 64>(target + base + 64 * j, v + 1u);
            }
        });
    });
}

}  // namespace shifter_native::ops::sycl_backend
