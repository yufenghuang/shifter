#pragma once
#include <type_traits>
// What the dense_xmx thread body (dense_xmx_body.inc) needs, and dense_xmx_rows8, the body as a function, for a fused launch
// that runs a dense projection beside another kernel's work-groups in one nd_range (hcdense_xmx.cpp includes the body text).
#include "hcdense_common.h"
#include "shifter/kernels/sycl/linear/pquant/sq_codes.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

namespace shifter_sycl::dense {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using sycl::half;
using hcd::u32;
using hcd::i32;
using shifter_native::ops::sycl_backend::sq_spread;
using shifter_native::ops::sycl_backend::sq_weights;

using VU = es::simd<u32, 16>;
using VF = es::simd<float, 16>;
using VH = es::simd<half, 16>;

SYCL_ESIMD_FUNCTION inline VF vf(VU bits) { return bits.template bit_cast_view<float>(); }
SYCL_ESIMD_FUNCTION inline VU vu(VF value) { return value.template bit_cast_view<u32>(); }
// mask ? a : b
SYCL_ESIMD_FUNCTION inline VU pick(const es::simd_mask<16>& mask, VU a, VU b) {
    b.merge(a, mask);
    return b;
}

// fp32 -> fp16 as the original's half(x) on the graphics driver: round to nearest even, fp16 subnormals flushed to signed zero.
SYCL_ESIMD_FUNCTION inline VH to_half(const VF& x) {
    VH h = x;
    es::simd<std::uint16_t, 16> bits = h.template bit_cast_view<std::uint16_t>();
    const es::simd_mask<16> tiny = (bits & 0x7c00u) == 0;
    bits.merge(es::simd<std::uint16_t, 16>(bits & 0x8000u), tiny);
    return bits.template bit_cast_view<half>();
}

SYCL_ESIMD_FUNCTION inline VF round_bf16_v(const VF& x) {
    const VU bits = vu(x);
    return vf((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

// The A fragment: row m is the 16 floats at base + min(m, last) * stride (row-major 8 x 16 halves).
// PAST_L1: the activations are a launch's that this one has waited for in the kernel (native/pass/linked.h): L1 may hold older lines.
template<bool PAST_L1 = false, class Convert>
SYCL_ESIMD_FUNCTION inline es::simd<half, 128> a_fragment(const float* base, u32 stride, u32 last, Convert convert) {
    es::simd<half, 128> a;
    VF row;
#pragma unroll
    for (u32 m = 0; m < 8; ++m) {
        const float* from = base + (m < last ? m : last) * stride;
        if constexpr (PAST_L1) {
            // each row once: a repeated load past L1 goes to L3 again. A row past the last keeps the one in front, which is the last.
            if (m == 0 || m <= last) row = es::block_load<float, 16>(from, es::properties{es::cache_hint_L1<es::cache_hint::uncached>,
                                                                     es::cache_hint_L2<es::cache_hint::cached>, es::alignment<4>});
        } else row = es::block_load<float, 16>(from);
        a.template select<16, 1>(m * 16) = to_half(convert(row));
    }
    return a;
}

// dense_xmx_b8's DPAS operands: BF16. The activations are BF16 values held in FP32 (prepare_h512), so the conversion is exact
// and one instruction, where FP16 rounds and flushes subnormals.
constexpr bool DENSE_BF16 = true;

// B fragment of int8 codes: raw holds four dword registers (SoA, register q lane l = codes 4q..4q+3 of row l); B[k][lane] = code k.
// E: half, or bfloat16 (dense_xmx_b8: DENSE_BF16).
template<class E = half>
SYCL_ESIMD_FUNCTION inline es::simd<E, 256> int8_b(es::simd<u32, 64> raw) {
    es::simd<std::int8_t, 256> bytes = raw.template bit_cast_view<std::int8_t>();
    es::simd<E, 256> b;
#pragma unroll
    for (u32 q = 0; q < 4; ++q)
#pragma unroll
        for (u32 s = 0; s < 2; ++s)
#pragma unroll
            for (u32 e = 0; e < 2; ++e) {
                es::simd<std::int8_t, 16> codes = bytes.template select<16, 4>(q * 64 + 2 * s + e);
                es::simd<E, 16> h;
                if constexpr (std::is_same_v<E, half>) h = codes;
                else h = es::simd<float, 16>(codes);
                b.template select<16, 2>((2 * q + s) * 32 + e) = h;
            }
    return b;
}

// bf16 pairs (one dword per k pair, lane = row) -> B halves: B[2w][lane] = half(lo), B[2w+1][lane] = half(hi)
SYCL_ESIMD_FUNCTION inline void bf16_b_pair(es::simd<half, 256>& b, u32 w, const VU& v) {
    b.template select<16, 2>(w * 32 + 0) = to_half(vf(v << 16));
    b.template select<16, 2>(w * 32 + 1) = to_half(vf(v & 0xffff0000u));
}

struct Projection {
    u32 columns, rows, rowOffset, bits, rowStride, blockStride, scaleStride, usesSigns, tokens, mappedRows, outputStride,
        outputOffset;
};

struct DenseBindings {
    const std::byte* weights;
    const std::byte* scales;
    const float* sourcePairs;
    const float* actPairs;
    float* result;
    const u32* rowMap;
};

inline DenseBindings dense_bindings(const shifter_sycl::Dispatch& d) {
    return {d.binding<const std::byte>(0), d.binding<const std::byte>(1), d.binding<const float>(3), d.binding<const float>(4),
            d.binding<float>(5), d.binding<const u32>(8)};
}

constexpr u32 D_SPLITS = 16;          // threads of a 16-row group

// The GDN control projections (32 SQ8 rows with signs, 2,048 columns) inside a dense launch: one thread a row, with
// project_narrow_b8's FP32 arithmetic term for term (element 4 * lane + k of a 128-column step is lane's sum k, then the
// balanced tree of wave_sum_tree32), so the bits are the narrow kernel's while the rows share a launch with the layer's
// projections instead of needing one of their own.
constexpr u32 CONTROL_ROWS = 32;

template<bool PAST_L1 = false>
SYCL_ESIMD_FUNCTION inline void control_row(const Projection& args, const DenseBindings& b, u32 gx, u32 split) {
    namespace ee = sycl::ext::intel::experimental::esimd;
    const u32 r = gx * 16 + split;
    if (r >= args.rows) return;
    const u32 row = args.mappedRows == 1 ? u32(es::block_load<u32, 1>(b.rowMap + r)[0]) : args.rowOffset + r;
    const u32* codes = reinterpret_cast<const u32*>(b.weights + std::size_t(row) * args.rowStride);
    const u32 at = row * args.scaleStride;          // the bf16 row scale at byte `at`
    const u32 field = (u32(es::block_load<u32, 1>(reinterpret_cast<const u32*>(b.scales) + (at >> 2))[0]) >> ((at & 3u) * 8u)) & 0xffffu;
    const float scale = sycl::bit_cast<float>(field << 16);
    const float* activations = args.usesSigns != 0 ? b.actPairs : b.sourcePairs;
    for (u32 token = 0; token < args.tokens; ++token) {
        const float* x = activations + std::size_t(token) * args.columns;
        es::simd<float, 128> s(0.0f);
        for (u32 column = 0; column < args.columns; column += 128) {
            es::simd<u32, 32> words = es::block_load<u32, 32>(codes + column / 4);
            const es::simd<std::int8_t, 128> w = words.template bit_cast_view<std::int8_t>();
            es::simd<float, 128> in;
            if constexpr (PAST_L1) {
                const es::properties past{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<4>};
                in.template select<64, 1>(0) = es::block_load<float, 64>(x + column, past);
                in.template select<64, 1>(64) = es::block_load<float, 64>(x + column + 64, past);
            } else in = es::block_load<float, 128>(x + column);
            s = ee::fma(in, es::simd<float, 128>(w), s);
        }
        es::simd<float, 32> s0 = s.template select<32, 4>(0), s1 = s.template select<32, 4>(1);
        es::simd<float, 32> s2 = s.template select<32, 4>(2), s3 = s.template select<32, 4>(3);
        es::simd<float, 32> t = es::simd<float, 32>(s0 + s2) + es::simd<float, 32>(s1 + s3);
        // the lane tree as IGC compiles the narrow kernel's: distance 16 first, then 8, 4, 2, 1
        es::simd<float, 16> u = t.template select<16, 1>(0) + t.template select<16, 1>(16);
        es::simd<float, 8> v = u.template select<8, 1>(0) + u.template select<8, 1>(8);
        es::simd<float, 4> y = v.template select<4, 1>(0) + v.template select<4, 1>(4);
        es::simd<float, 2> z = y.template select<2, 1>(0) + y.template select<2, 1>(2);
        const es::simd<float, 1> value((float(z[0]) + float(z[1])) * scale);
        es::block_store<float, 1>(b.result + std::size_t(token) * (args.outputStride != 0 ? args.outputStride : args.rows) +
                                  args.outputOffset + r, value);
    }
}
constexpr u32 ROWS8_SLM = D_SPLITS * 512;   // SLM bytes of a group of dense_xmx_rows8, from offset 0

// One thread (`split`, 0..15) of a 16-thread work-group (gx, gz) of a dense_xmx dispatch of at most 8 output rows
// (args.tokens <= 8): the 16 weight rows from gz * 32768 + gx * 16. It uses SLM [0, ROWS8_SLM) of its group (the kernel's
// slm_init reserves at least that) and one barrier of the group, so all 16 threads call it; a group past the last row returns
// at once. The bits are those of dense_xmx: one copy of the arithmetic.
template<int BITS>
SYCL_ESIMD_FUNCTION inline void dense_xmx_rows8(const Projection& args, const DenseBindings& b, u32 gx, u32 gz, u32 split) {
    constexpr u32 TILES = 1;
    constexpr bool PACKED = false;
    const half* const packed = nullptr;
    const std::byte* weights = b.weights;
    const std::byte* scales = b.scales;
    const float* sourcePairs = b.sourcePairs;
    const float* actPairs = b.actPairs;
    float* result = b.result;
    const u32* rowMap = b.rowMap;
#include "dense_xmx_body.inc"
}

}  // namespace shifter_sycl::dense
