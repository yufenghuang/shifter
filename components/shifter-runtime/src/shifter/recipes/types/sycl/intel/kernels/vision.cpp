// Vision tower kernels for Xe2, with the interface of vision_*: the same bindings (0 weights, 1
// workspace, offsets in 16-byte words), the same packed operands and dispatch grids, and other tiles. The AMD kernels follow
// Radiance 2.5.0 (Apache License 2.0, see THIRD_PARTY_NOTICES); from there come the row-major FP16 operands read in place,
// the epilogue fused into the product, the query scale folded into the packed queries, and the running maximum that is only
// a reference. The matrix kernels here are ESIMD: a hardware thread owns one tile and keeps it in registers. A transposed
// block load of row-major dwords is exactly the B operand of an FP16 DPAS, so no operand needs another layout.
#include "../kernel.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using es::simd;
using sycl::half;
using u32 = std::uint32_t;
constexpr u32 HEAD = 72, PAD = 80;

struct Buffers {
    const sycl::uint4* w;
    sycl::uint4* ws;
    explicit Buffers(const shifter_sycl::Dispatch& d) : w(d.binding<const sycl::uint4>(0)), ws(d.binding<sycl::uint4>(1)) {}
};

enum class Weights { Fp16, Codes, Packed };        // Packed: SQ4 planes, expanded in the registers
struct Gemm { u32 x, w, bias, y, M, K, N, ldx, ldy, act, scale, states; };
struct GemmCodes { u32 x, w, bias, y, M, K, N, ldy, act, scale, states; };      // INT8 operands
enum class Out { Half, Add, AddHalf, GeluTanh, Gelu, Bf16 };      // Add, AddHalf: to the residual, FP32 or FP16

#define VISION_LAMBDA __attribute__((always_inline)) SYCL_ESIMD_FUNCTION       // no calls: the machine-code check follows every load to its use
#define VISION_INLINE VISION_LAMBDA inline

VISION_INLINE simd<float, 128> gelu_tanh(simd<float, 128> x) {        // 0.5 x (1 + tanh(u)) = x / (1 + exp(-2u))
    simd<float, 128> u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return x * es::inv(simd<float, 128>(1.0f + es::exp(simd<float, 128>(-2.0f * u))));
}
VISION_INLINE simd<float, 128> gelu_erf(simd<float, 128> x) {         // Abramowitz and Stegun 7.1.26
    simd<float, 128> a = es::abs(x) * 0.7071067811865475f, t = es::inv(simd<float, 128>(1.0f + 0.3275911f * a));
    simd<float, 128> tail = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t *
                            es::exp(simd<float, 128>(-1.0f * a * a));            // 1 - erf(|x| / sqrt(2))
    simd<float, 128> lower = 0.5f * x * tail;                                      // x < 0: 0.5 x (1 - erf(|.|))
    simd<float, 128> upper = x - lower;
    upper.merge(lower, x < 0.0f);
    return upper;
}

constexpr int MT = 8;                                               // a tile's rows / 8
template <Out OUT, bool CODES, bool PACKED = false, class Sum>
VISION_INLINE void finish_tile(const Buffers& b, const Gemm& g, u32 m0, u32 n0, simd<Sum, 128> (&acc)[MT][2]) {
    const unsigned a_height = g.M - 1;
    simd<float, 32> bias = es::block_load<float, 32>(reinterpret_cast<const float*>(b.w + g.bias) + n0);
    simd<float, 32> scale;
    if constexpr (CODES) scale = es::block_load<float, 32>(reinterpret_cast<const float*>(b.w + g.scale) + n0);
    if constexpr (PACKED) scale *= 0.25f;                           // sums of four times the codes
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m && m0 + 8 * m >= g.M) break;
        simd<float, 256> out;
        simd<float, 128> act;
        if constexpr (CODES) {                                      // the scale of each row; past the last row: any
            simd<u32, 8> row(m0 + 8 * m, 1);
            simd<u32, 8> at = es::min(row, simd<u32, 8>(g.M - 1)) * 16u;
            simd<float, 8> value = es::gather<float, 8>(reinterpret_cast<const float*>(b.ws + g.act), at);
            act = value.template replicate_vs_w_hs<8, 1, 16, 0>(0);
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            simd<float, 16> part = bias.template select<16, 1>(16 * n);
            simd<float, 128> f = acc[m][n];
            if constexpr (CODES) f *= act * simd<float, 16>(scale.template select<16, 1>(16 * n)).template replicate<8>();
            f += part.template replicate<8>();
            if constexpr (OUT == Out::GeluTanh) f = gelu_tanh(f);
            if constexpr (OUT == Out::Gelu) f = gelu_erf(f);
            out.template bit_cast_view<float, 8, 32>().template select<8, 1, 16, 1>(0, 16 * n) = f;
        }
        const unsigned pitch = g.ldy * 16 - 1;
        if constexpr (OUT == Out::Add) {
            auto* y = reinterpret_cast<float*>(b.ws + g.y);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                simd<float, 128> sum = es::load_2d<float, 16, 8, 1>(y, g.N * 4 - 1, a_height, pitch, n0 + 16 * n, m0 + 8 * m);
                sum += simd<float, 128>(out.template bit_cast_view<float, 8, 32>().template select<8, 1, 16, 1>(0, 16 * n).read());
                es::store_2d<float, 16, 8>(y, g.N * 4 - 1, a_height, pitch, n0 + 16 * n, m0 + 8 * m, sum);
            }
        } else {
            simd<std::uint16_t, 256> bits;
            if constexpr (OUT == Out::AddHalf)
                out += simd<float, 256>(es::load_2d<half, 32, 8, 1>(reinterpret_cast<const half*>(b.ws + g.y), g.N * 2 - 1, a_height, pitch, n0, m0 + 8 * m));
            if constexpr (OUT == Out::Bf16) {
                simd<sycl::ext::oneapi::bfloat16, 256> narrow = out;
                bits = narrow.template bit_cast_view<std::uint16_t>().read();
            } else {
                simd<half, 256> narrow = out;
                bits = narrow.template bit_cast_view<std::uint16_t>().read();
            }
            es::store_2d<std::uint16_t, 32, 8>(reinterpret_cast<std::uint16_t*>(b.ws + g.y), g.N * 2 - 1, a_height, pitch, n0, m0 + 8 * m, bits);
        }
    }
}

// One tile: up to 64 rows by 32 outputs, 16 DPAS per 16 columns. Loads outside a 2-D surface give zeros, so K needs only
// whole 16-element steps and the last odd one costs a padded pair.
template <Out OUT>
VISION_INLINE void gemm_tile(const Buffers& b, const Gemm& g, u32 m0, u32 n0) {
    const auto* rows = reinterpret_cast<const half*>(b.ws + g.x);
    const auto* weights = reinterpret_cast<const u32*>(b.w + g.w);
    const unsigned a_width = g.K * 2 - 1, a_pitch = g.ldx * 16 - 1, a_height = g.M - 1, w_width = g.K * 2 - 1, w_height = g.N - 1;
    const int pairs = int((g.K + 31) / 32);
    simd<float, 128> acc[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < 2; ++n) acc[m][n] = 0;
    simd<half, 1024> low, high;                                     // [32 rows][32 columns] each
    simd<u32, 256> w[2];                                            // [8 column pairs][32 outputs]
    const auto load_a = [&](simd<half, 1024>& to, int pair, int row) VISION_LAMBDA {
        to = es::load_2d<half, 32, 32, 1>(rows, a_width, a_height, a_pitch, pair * 32, row);
    };
    const auto load_w = [&](int stage, int step) VISION_LAMBDA {
        w[stage] = es::load_2d<u32, 8, 32, 1, true, false>(weights, w_width, w_height, w_width, step * 8, n0);
    };
    const auto multiply = [&](int m, int stage) VISION_LAMBDA {
        simd<half, 128> a = (m < 4 ? low : high).template bit_cast_view<half, 32, 32>()
                                      .template select<8, 1, 16, 1>(8 * (m % 4), 16 * stage).read();
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            simd<u32, 128> block = w[stage].template bit_cast_view<u32, 8, 32>().template select<8, 1, 16, 1>(0, 16 * n).read();
            acc[m][n] = xmx::dpas<8, 8, float>(acc[m][n], simd<half, 256>(block.template bit_cast_view<half>().read()), a);
        }
    };
    load_a(low, 0, int(m0));
    load_a(high, 0, int(m0) + 32);
    load_w(0, 0);
    load_w(1, 1);
#pragma unroll 1
    for (int p = 0; p < pairs - 1; ++p) {
#pragma unroll
        for (int m = 0; m < MT; ++m) multiply(m, 0);
        load_w(0, 2 * p + 2);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            multiply(m, 1);
            if (m == 3) load_a(low, p + 1, int(m0));
            if (m == 7) load_a(high, p + 1, int(m0) + 32);
        }
        load_w(1, 2 * p + 3);
    }
#pragma unroll
    for (int stage = 0; stage < 2; ++stage)                         // the last pair, apart: no thread ends with a load under way
#pragma unroll
        for (int m = 0; m < MT; ++m) multiply(m, stage);
    finish_tile<OUT, false>(b, g, m0, n0, acc);
}

// The same tile of INT8 codes; a pair of codes takes the place of an FP16 element, and K counts pairs. One scale a row,
// and the whole sum in INT32. A step is 32 columns: all sixteen products of a step are independent, which hides the latency of DPAS,
// and every operand is loaded in the layout and the registers that DPAS reads.
// PACKED: the SQ4 planes instead, in the order `sq4_tiles` of vision_driver.py puts them, expanded a step ahead. A code is
// (2 base + append) << shift. Bases [N][K / 2]: byte i of a dword holds base i of the first four columns in its low half and base i of
// the next four in its high half. States by 16 outputs and 32 columns: for each four columns a lane mask of `append`, then one of
// "not shifted". The registers take four times the code, which needs no shift of its own; the sum is divided with the scale.
VISION_INLINE simd<u32, 16> four_codes(simd<u32, 16> high, std::uint16_t append, std::uint16_t unshifted) {   // bases in the high halves
    simd<u32, 16> x = high & 0xf0f0f0f0u;
    x.merge(simd<u32, 16>(x | 0x08080808u), es::unpack_mask<16>(append));               // 8 (2 base + append)
    simd<u32, 16> y = x;
    y.merge(simd<u32, 16>(x >> 1), es::unpack_mask<16>(unshifted));                     // bytes halved, but for their signs
    return (y & 0x7f7f7f7fu) | (x & 0x80808080u);
}
template <Out OUT, bool PACKED>
VISION_INLINE void codes_tile(const Buffers& b, const Gemm& g, u32 m0, u32 n0) {
    const auto* rows = reinterpret_cast<const u32*>(b.ws + g.x);
    const auto* weights = reinterpret_cast<const u32*>(b.w + g.w);
    const unsigned width = g.K * 2 - 1, a_height = g.M - 1, w_height = g.N - 1;
    const int groups = int(g.K / 64), steps = groups * 4;
    simd<int, 128> acc[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc[m][0] = 0; acc[m][1] = 0; }
    simd<u32, 128> w[2][2];                                         // steps, halves: [8 dwords of columns][16 outputs]
    simd<u32, 128> a[MT / 2];                                       // [16 rows][8 dwords of columns]
    const auto load_w = [&](int to, int step) VISION_LAMBDA {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            if constexpr (!PACKED) w[to][n] = es::load_2d<u32, 8, 16, 1, true, false>(weights, width, w_height, width, step * 8, n0 + 16 * n);
            else {
                simd<u32, 64> bases = es::load_2d<u32, 4, 16, 1, true, false>(weights, width / 2, w_height, width / 2, step * 4, n0 + 16 * n);
                const u32 outputs = es::min(n0 / 16 + n, (g.N - 1) / 16);          // past the last output: any states, for bases of zero
                simd<std::uint16_t, 16> state = es::block_load<std::uint16_t, 16>(
                    reinterpret_cast<const std::uint16_t*>(b.w + g.states) + (std::size_t(outputs) * steps + step) * 16, es::properties{es::alignment<16>});
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    simd<u32, 16> four = bases.template select<16, 1>(j / 2 * 16);
                    if (j % 2 == 0) four <<= 4;
                    w[to][n].template select<16, 1>(j * 16) = four_codes(four, state[j], state[8 + j]);
                }
            }
        }
    };
    const auto load_a = [&](int quarter, int step) VISION_LAMBDA {
        a[quarter] = es::load_2d<u32, 8, 16, 1>(rows, width, a_height, width, step * 8, m0 + 16 * quarter);
    };
#pragma unroll
    for (int quarter = 0; quarter < MT / 2; ++quarter) load_a(quarter, 0);
    load_w(0, 0);
    load_w(1, 1);
    const auto multiply = [&](int to, int next, auto more) VISION_LAMBDA {      // rows past the last are zeros
#pragma unroll
        for (int quarter = 0; quarter < MT / 2; ++quarter) {
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int n = 0; n < 2; ++n)
                    acc[2 * quarter + m][n] = xmx::dpas<8, 8, int, int, std::int8_t, std::int8_t>(
                        acc[2 * quarter + m][n], simd<std::int8_t, 512>(w[to][n].template bit_cast_view<std::int8_t>().read()),
                        simd<std::int8_t, 256>(a[quarter].template bit_cast_view<std::int8_t>().template select<256, 1>(256 * m).read()));
            if constexpr (more.value) load_a(quarter, next);
        }
    };
#pragma unroll 1
    for (int step = 0; step < steps - 2; step += 2) {
        multiply(0, step + 1, std::true_type{});
        load_w(0, step + 2);
        multiply(1, step + 2, std::true_type{});
        load_w(1, step + 3);
    }
    multiply(0, steps - 1, std::true_type{});                       // the last two, apart: no thread ends with a load under way
    multiply(1, 0, std::false_type{});
    finish_tile<OUT, true, PACKED>(b, g, m0, n0, acc);
}

VISION_INLINE u32 quotient(u32 a, u32 b) {                          // of tile counts; the integer division is a call
    u32 q = u32(float((simd<float, 1>(float(a)) * es::inv(simd<float, 1>(float(b))))[0]));
    if (q * b > a) --q;
    else if ((q + 1) * b <= a) ++q;
    return q;
}
// Groups of our own, whatever grid the driver dispatches: 128 rows by 128 outputs, eight threads, 2 by 4 tiles; eight bands of rows sweep the outputs.
template <Out OUT, Weights WEIGHTS = Weights::Fp16>
void gemm(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr bool CODES = WEIGHTS != Weights::Fp16;
    const Buffers b(d);
    const auto g = [&] {
        if constexpr (!CODES) return d.constants<Gemm>();
        else {
            const auto c = d.constants<GemmCodes>();
            return Gemm{c.x, c.w, c.bias, c.y, c.M, c.K / 2, c.N, c.K / 16, c.ldy, c.act, c.scale, c.states};
        }
    }();
    const std::size_t groups = std::size_t((g.M + 127) / 128) * ((g.N + 127) / 128);
    queue.parallel_for(sycl::nd_range<1>(groups * 8, 8), sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const u32 group = u32(it.get_group(0)), thread = u32(it.get_local_id(0));
        const u32 bands = (g.M + 127) / 128, columns = (g.N + 127) / 128, per = 8 * columns;
        const u32 sweep = quotient(group, per), first = sweep * 8, inner = group - sweep * per, width = bands - first < 8 ? bands - first : 8;
        const u32 column = quotient(inner, width), m0 = (first + inner - column * width) * 128 + (thread / 4) * 64, n0 = column * 128 + (thread % 4) * 32;
        if ((m0 < g.M) & (n0 < g.N) & (b.w != nullptr) & (b.ws != nullptr)) {        // never null: a thread without a tile waits for its arguments too
            if constexpr (CODES) codes_tile<OUT, WEIGHTS == Weights::Packed>(b, g, m0, n0);
            else gemm_tile<OUT>(b, g, m0, n0);
        }
    });
}

struct Attention { u32 q, k, v, y, n, padded, heads; };

// 16 queries of one head a thread: S = Q K^T and O += P V over blocks of 32 keys, everything in registers.
// Rows -> INT8 codes in the signed Hadamard basis of the matrix that reads them, one scale (peak / 127) a row; a hardware thread a
// row. A butterfly pass adds and subtracts even and odd neighbours and puts the halves one after the other: it turns the index bits by
// one place, so log2(n) equal passes end in the natural order. The passes run in FP16 on rows at 1/16, so that sums of 512 stay in range.
// NORM: the input is the FP16 residual and is layer-normalized first; its weight (at `signs`) and bias carry the signs.
struct Quantize { u32 x, codes, act, signs, bias, rows, columns; float eps; };
template <int N>
SYCL_ESIMD_FUNCTION inline void hadamard(simd<half, N>& v) {
#pragma unroll
    for (int bit = 1; bit < N; bit *= 2) {
        simd<half, N / 2> a = v.template select<N / 2, 2>(0), b = v.template select<N / 2, 2>(1);
        v.template select<N / 2, 1>(0) = a + b;
        v.template select<N / 2, 1>(N / 2) = a - b;
    }
}
template <int BLOCKS, int BASIS, bool NORM>
void quantize(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const Buffers b(d);
    const auto g = d.constants<Quantize>();
    // Groups of its own: a plain range that is no multiple of 32 gets rounded up in a wrapper, and an ESIMD kernel in that
    // wrapper loses the device.
    queue.parallel_for(sycl::nd_range<1>((std::size_t(g.rows) + 7) / 8 * 8, 8),
                       sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                       [=](sycl::nd_item<1> id) SYCL_ESIMD_KERNEL {
        if (id.get_global_id(0) >= g.rows) return;
        constexpr int PART = BASIS == 512 ? 512 : 128, PARTS = BLOCKS * 128 / PART;
        constexpr float INPUT = 0.0625f;
        const std::size_t row = id.get_global_id(0);
        const auto* x = reinterpret_cast<const half*>(b.ws + g.x) + row * g.columns;
        const auto* signs = reinterpret_cast<const float*>(b.w + g.signs);
        simd<half, PART> kept[PARTS];                 // apart: one variable may take half of the registers at most
#pragma unroll
        for (int i = 0; i < BLOCKS; ++i)
            kept[i * 128 / PART].template select<128, 1>(i * 128 % PART) = es::block_load<half, 128>(x + i * 128, es::properties{es::alignment<16>});
        const auto block = [&](int i) SYCL_ESIMD_FUNCTION { return simd<half, 128>(kept[i * 128 / PART].template select<128, 1>(i * 128 % PART)); };
        float mean = 0, inverse = INPUT;
        if constexpr (NORM) {
            simd<float, 128> sum = 0, square = 0;
#pragma unroll
            for (int i = 0; i < BLOCKS; ++i) sum += simd<float, 128>(block(i));
            mean = es::reduce<float>(sum, std::plus<>()) / float(g.columns);
#pragma unroll
            for (int i = 0; i < BLOCKS; ++i) {
                simd<float, 128> v = simd<float, 128>(block(i)) - mean;
                square += v * v;
            }
            inverse = INPUT * es::rsqrt(simd<float, 16>(es::reduce<float>(square, std::plus<>()) / float(g.columns) + g.eps))[0];
        }
#pragma unroll
        for (int i = 0; i < BLOCKS; ++i) {
            simd<float, 128> by = es::block_load<float, 128>(signs + i * 128);
            simd<half, 128> v;
            if constexpr (NORM) {
                simd<float, 128> bias = es::block_load<float, 128>(reinterpret_cast<const float*>(b.w + g.bias) + i * 128);
                v = (simd<float, 128>(block(i)) - mean) * inverse * by + bias * INPUT;
            } else {
                v = block(i) * simd<half, 128>(by * INPUT);
                if (BLOCKS == 34 && i == BLOCKS - 1) v.merge(simd<half, 128>(half(0)), simd<int, 128>(i * 128, 1) >= int(g.columns));      // padded
            }
            kept[i * 128 / PART].template select<128, 1>(i * 128 % PART) = v;
        }
        simd<half, 128> top = 0;
#pragma unroll
        for (int p = 0; p < PARTS; ++p) {
            hadamard<PART>(kept[p]);
#pragma unroll
            for (int i = 0; i < PART; i += 128) top = es::max(top, simd<half, 128>(es::abs(simd<half, 128>(kept[p].template select<128, 1>(i)))));
        }
        const float peak = es::hmax<half>(top);
        const half to = peak > 0.0025f ? 127.0f / peak : 50000.0f;
        auto* codes = reinterpret_cast<std::int8_t*>(b.ws + g.codes) + row * (BLOCKS * 128);
#pragma unroll
        for (int i = 0; i < BLOCKS; i += 2) {
            simd<std::int8_t, 256> out;
#pragma unroll
            for (int j = 0; j < 2; ++j)
                if (i + j < BLOCKS) {
                    simd<half, 128> n = block(i + j) * to + half(1536);     // the low byte: the code
                    out.template select<128, 1>(j * 128) = n.template bit_cast_view<std::int8_t>().template select<128, 2>(0);
                }
            if (i + 1 < BLOCKS) es::block_store<std::int8_t, 256>(codes + i * 128, out, es::properties{es::alignment<16>});
            else es::block_store<std::int8_t, 128>(codes + i * 128, simd<std::int8_t, 128>(out.template select<128, 1>(0)), es::properties{es::alignment<16>});
        }
        es::block_store<float, 4>(reinterpret_cast<float*>(b.ws + g.act) + row * 4, simd<float, 4>(1.0f / (float(to) * INPUT)));
    });
}

SYCL_ESIMD_FUNCTION inline void prefetch_operand(const half* packed, u32 keys16, u32 part) {
    const auto* at = reinterpret_cast<const std::uint64_t*>(packed + std::size_t(keys16 * (PAD / 16) + part) * 256);
    es::prefetch<std::uint64_t, 64>(at, es::properties{es::alignment<64>, es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
}
SYCL_ESIMD_FUNCTION inline simd<half, 256> load_operand(const half* packed, u32 keys16, u32 part) {
    const auto* at = reinterpret_cast<const std::uint64_t*>(packed + std::size_t(keys16 * (PAD / 16) + part) * 256);
    simd<std::uint64_t, 64> words = es::block_load<std::uint64_t, 64>(
        at, es::properties{es::alignment<64>, es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
    return words.template bit_cast_view<half>().read();
}

template <u32 QUERIES>
void attention(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const Buffers b(d);
    const auto g = d.constants<Attention>();
    queue.parallel_for(shifter_sycl::range(d.groups, QUERIES / 16), sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                       [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        constexpr int STEPS = PAD / 16;
        const u32 q0 = u32(it.get_group(2)) * QUERIES + u32(it.get_local_id(2)) * 16, head = u32(it.get_group(1));
        if (q0 >= g.n) return;
        const auto* queries = reinterpret_cast<const half*>(b.ws + g.q) + std::size_t(head * g.padded + q0) * PAD;
        // K and V lie packed as DPAS operands of 512 bytes, [16 keys][80 / 16 parts]: whole cache lines, each read once.
        const auto* keys = reinterpret_cast<const half*>(b.ws + g.k) + std::size_t(head) * g.padded * PAD;
        const auto* values = reinterpret_cast<const half*>(b.ws + g.v) + std::size_t(head) * g.padded * PAD;
        simd<half, 128> q[2][STEPS];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            simd<half, PAD> row = es::block_load<half, PAD>(queries + r * PAD);
#pragma unroll
            for (int s = 0; s < STEPS; ++s) q[r / 8][s].template select<16, 1>((r % 8) * 16) = row.template select<16, 1>(s * 16);
        }
        simd<float, 128> acc[2][STEPS];
        simd<float, 16> reference = -1.0e30f, sum = 0;
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int s = 0; s < STEPS; ++s) acc[r][s] = 0;
        const u32 blocks = (g.n + 31) / 32;
        // The twenty operands of a block, K then V, are loaded AHEAD uses early: a load takes longer than the products it feeds.
        constexpr int USES = 4 * STEPS, AHEAD = 4, BRING = 12;
        simd<half, 256> ring[AHEAD];
        const auto fetch = [&](int use, u32 block) SYCL_ESIMD_FUNCTION {
            const u32 at = use < USES ? block : (block + 1 < blocks ? block + 1 : block);
            const int i = use % USES;
            ring[use % AHEAD] = load_operand(i < USES / 2 ? keys : values, at * 2 + i % 2, i % (USES / 2) / 2);
        };
        // The threads of a group read the same blocks. Each brings its share of a coming one into the cache they have in common.
        const u32 threads = QUERIES / 16, self = u32(it.get_local_id(2));
        const auto bring = [&](u32 block) SYCL_ESIMD_FUNCTION {
            if (block >= blocks) return;
#pragma unroll 1
            for (u32 i = self; i < USES; i += threads)
                prefetch_operand(i < USES / 2 ? keys : values, block * 2 + i % 2, i % (USES / 2) / 2);
        };
#pragma unroll 1
        for (u32 block = 0; block < BRING; ++block) bring(block);
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) fetch(i, 0);
#pragma unroll 1
        for (u32 block = 0; block < blocks; ++block) {
            bring(block + BRING);
            simd<float, 128> s[2][2];
#pragma unroll
            for (int r = 0; r < 2; ++r) { s[r][0] = 0; s[r][1] = 0; }
#pragma unroll
            for (int t = 0; t < STEPS; ++t) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) s[r][n] = xmx::dpas<8, 8, float>(s[r][n], ring[(2 * t + n) % AHEAD], q[r][t]);
                    fetch(2 * t + n + AHEAD, block);
                }
            }
            if ((block + 1) * 32 > g.n) {                           // keys past the image
                simd<int, 16> key(int(block * 32), 1);
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const es::simd_mask<16> past = key + 16 * n >= int(g.n);
#pragma unroll
                    for (int r = 0; r < 16; ++r) s[r / 8][n].template select<16, 1>((r % 8) * 16).merge(simd<float, 16>(-1.0e30f), past);
                }
            }
            simd<float, 16> peak;
#pragma unroll
            for (int r = 0; r < 16; ++r)
                peak[r] = es::hmax<float>(simd<float, 16>(es::max(simd<float, 16>(s[r / 8][0].template select<16, 1>((r % 8) * 16)),
                                                                  simd<float, 16>(s[r / 8][1].template select<16, 1>((r % 8) * 16)))));
            if ((peak > reference + 14.0f).any()) {
                simd<float, 16> now = es::max(reference, peak), scale = es::exp2(simd<float, 16>(reference - now));
#pragma unroll
                for (int r = 0; r < 16; ++r)
#pragma unroll
                    for (int t = 0; t < STEPS; ++t) acc[r / 8][t].template select<16, 1>((r % 8) * 16) *= float(scale[r]);
                sum *= scale;
                reference = now;
            }
            simd<half, 128> p[2][2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                simd<float, 128> base = simd<float, 8>(reference.template select<8, 1>(8 * r)).template replicate_vs_w_hs<8, 1, 16, 0>(0);
#pragma unroll
                for (int n = 0; n < 2; ++n) p[r][n] = es::exp2(simd<float, 128>(s[r][n] - base));
            }
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                simd<float, 16> total = p[r / 8][0].template select<16, 1>((r % 8) * 16);
                total += simd<float, 16>(p[r / 8][1].template select<16, 1>((r % 8) * 16));
                sum[r] += es::reduce<float>(total, std::plus<>());
            }
#pragma unroll
            for (int t = 0; t < STEPS; ++t)
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int use = USES / 2 + 2 * t + n;
#pragma unroll
                    for (int r = 0; r < 2; ++r) acc[r][t] = xmx::dpas<8, 8, float>(acc[r][t], ring[use % AHEAD], p[r][n]);
                    fetch(use + AHEAD, block);
                }
        }
        simd<float, 16> inverse = es::inv(sum);
        auto* out = reinterpret_cast<half*>(b.ws + g.y) + std::size_t(head) * HEAD;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (q0 + r >= g.n) break;
            simd<float, PAD> row;
#pragma unroll
            for (int t = 0; t < STEPS; ++t) row.template select<16, 1>(t * 16) = acc[r / 8][t].template select<16, 1>((r % 8) * 16);
            simd<half, HEAD> narrow = simd<float, HEAD>(row.template select<HEAD, 1>(0)) * float(inverse[r]);
            es::block_store<half, HEAD>(out + std::size_t(q0 + r) * g.heads * HEAD, narrow, es::properties{es::alignment<16>});
        }
    });
}

// Attention with both products in INT8, on the operands of vision_pack_heads_i8 and vision_head_codes. Queries have a scale a
// row, keys and values one a head. The softmax weights of a query are integers below 2^16 in units of 2^-offset and multiply as
// two digits; the high one is skipped where sixteen queries have none for 32 keys. A row of ones behind V adds the weights up along
// with the products. Past twice `limit`, or at a weight that does not fit, the unit of a query grows until its sum is within
// `limit`, and its INT32 sums shift with it.
//
// The sixteen queries of a thread are the lanes of its registers: S^T = K Q^T, O^T = V^T P^T. The weights of four keys then meet in a
// dword without crossing lanes, which is the order a B operand needs. The products of S start at the bits of 1.5 * 2^23, so
// that their INT32 results are floats already.
struct AttentionCodes { u32 q, k, v, y, n, padded, heads, scales, limit; };
constexpr u32 QUERY = PAD + 16;                                     // bytes of a packed query: its codes, then its scale
constexpr u32 TILE = 32 * PAD;                                      // bytes of K or V for 32 keys
constexpr int DIMS = HEAD / 8;                                      // of eight elements

template <int BYTES>
SYCL_ESIMD_FUNCTION inline simd<std::int8_t, BYTES> load_codes(const std::int8_t* at) {
    simd<std::uint64_t, BYTES / 8> words = es::block_load<std::uint64_t, BYTES / 8>(
        reinterpret_cast<const std::uint64_t*>(at),
        es::properties{es::alignment<64>, es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
    return words.template bit_cast_view<std::int8_t>().read();
}
constexpr float SCORE_ZERO = 12582912.0f;                           // 1.5 * 2^23: adding an integer to its bits adds it to the number

// 2^(i + f) as the float whose bits are (127 + i + f) * 2^23: 1 + f stands in for 2^f, at most 6% more, and no exponential is needed.
constexpr float ONE = 8388608.0f;
struct Queries {                                                    // of a thread
    simd<float, 16> act, offset;                                    // weight = 2^(score * act - offset)
    simd<float, 16> slope, start;                                   // of the bits of the weight over the score as a float
    simd<int, 128> acc[DIMS];
    simd<int, 16> sum;
};
SYCL_ESIMD_FUNCTION inline void place(Queries& t, simd<float, 16> offset) {
    t.offset = offset;
    t.slope = t.act * ONE;
    t.start = (127.0f - offset - t.act * SCORE_ZERO) * ONE;
}
SYCL_ESIMD_FUNCTION inline void grow(Queries& t, simd<int, 16> by) {
    place(t, t.offset + simd<float, 16>(by));
    simd<int, 16> shift = es::min(by, simd<int, 16>(31));
#pragma unroll
    for (int i = 0; i < DIMS; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) t.acc[i].template select<16, 1>(e * 16) >>= shift;
    t.sum >>= shift;
}
SYCL_ESIMD_FUNCTION inline simd<float, 16> steps_over(simd<float, 16> sum, float limit) {      // to halve `sum` down to the limit
    return es::rndu<float>(es::log2(simd<float, 16>(es::max(simd<float, 16>(sum * (1.0f / limit)), simd<float, 16>(1.0f)))));
}
SYCL_ESIMD_FUNCTION inline simd<float, 16> linear(simd<float, 16> x) {
    simd<u32, 16> bits = es::saturate<u32>(simd<float, 16>((x + 127.0f) * ONE));
    return bits.template bit_cast_view<float>().read();
}
// For the queries of which a weight does not fit; s: the scores as floats.
SYCL_ESIMD_FUNCTION inline void rescale(Queries& t, simd<float, 128> (&s)[4], float limit) {
    simd<float, 16> top = s[0].template select<16, 1>(0), own = 0;
#pragma unroll
    for (int k = 1; k < 32; ++k) top = es::max(top, simd<float, 16>(s[k / 8].template select<16, 1>(k % 8 * 16)));
    top = (top - SCORE_ZERO) * t.act;
    simd<float, 16> first = es::max(t.offset, simd<float, 16>(es::rndu<float>(top) - 15.0f));
#pragma unroll
    for (int k = 0; k < 32; ++k)
        own += linear(simd<float, 16>((s[k / 8].template select<16, 1>(k % 8 * 16) - SCORE_ZERO) * t.act - first));
    own += simd<float, 16>(t.sum) * es::exp2(simd<float, 16>(t.offset - first));
    simd<int, 16> by = simd<float, 16>(first + steps_over(own, limit) - t.offset);
    by.merge(simd<int, 16>(0), top - t.offset < 15.99f);
    grow(t, by);
}
// The weights of 32 keys, each rounded by adding 1.5 * 2^23, below which a float has no fraction.
constexpr u32 ROUND = 0x4b400000u;                                  // its bits
SYCL_ESIMD_FUNCTION inline void weigh(const Queries& t, simd<float, 128> (&s)[4], simd<float, 128> (&x)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        simd<float, 128> y;
#pragma unroll
        for (int e = 0; e < 8; ++e) y.template select<16, 1>(e * 16) = s[i].template select<16, 1>(e * 16) * t.slope + t.start;
        simd<u32, 128> bits = es::saturate<u32>(y);                 // from below: a weight of zero; from above: not a number
        x[i] = bits.template bit_cast_view<float>() + SCORE_ZERO;
    }
}
// All bits of a query's weights, each added to 1.5 * 2^23: ROUND | the weights where they fit; anything else has other bits in the upper half.
SYCL_ESIMD_FUNCTION inline simd<u32, 16> all_bits(simd<float, 128> (&x)[4]) {
    constexpr es::bfn_t OR = es::bfn_t::x | es::bfn_t::y | es::bfn_t::z;
    const auto of = [&](int i) SYCL_ESIMD_FUNCTION { return simd<u32, 128>(x[i].template bit_cast_view<u32>()); };
    simd<u32, 128> a = es::bfn<OR>(of(0), of(1), of(2));
    simd<u32, 64> b = es::bfn<OR>(simd<u32, 64>(a.template select<64, 1>(0)), simd<u32, 64>(a.template select<64, 1>(64)), simd<u32, 64>(x[3].template bit_cast_view<u32>().template select<64, 1>(0)));
    b |= simd<u32, 64>(x[3].template bit_cast_view<u32>().template select<64, 1>(64));
    simd<u32, 16> c = es::bfn<OR>(simd<u32, 16>(b.template select<16, 1>(0)), simd<u32, 16>(b.template select<16, 1>(16)), simd<u32, 16>(b.template select<16, 1>(32)));
    return c | simd<u32, 16>(b.template select<16, 1>(48));
}
using Digits = simd<u32, 128>;                                      // [8 fours of keys][16 queries], a byte a key
// The sums of four neighbours times 1, 2^8, 2^16 and 2^24, less those of `base`, which all contain.
SYCL_ESIMD_FUNCTION inline Digits pack(simd<u32, 128> (&x)[4], u32 base) {
    Digits p;
    const simd<std::uint16_t, 16> next = 256;
#pragma unroll
    for (int k = 0; k < 32; k += 4) {
        simd<u32, 16> v = x[k / 8].template select<16, 1>(k % 8 * 16 + 48);
#pragma unroll
        for (int e = 2; e >= 0; --e) v = simd<u32, 16>(x[k / 8].template select<16, 1>((k % 8 + e) * 16)) + v * next;
        p.template select<16, 1>(k * 4) = v;
    }
    return p - base * 0x01010101u;
}

// O^T += V^T P^T for a fifth of V: sixteen columns, or the last eight and the ones. Where a weight of the block has a high digit,
// 2^8 times the products with those too; they wait in `late` for the next fifth, as a thread that reads a product at once stands still.
SYCL_ESIMD_FUNCTION inline void add_late(Queries& t, int use, simd<int, 128> (&late)[2]) {
    t.acc[2 * use] += late[0] << 8;
    if (use < 4) t.acc[2 * use + 1] += late[1] << 8;
    else t.sum += simd<int, 16>(late[1].template select<16, 1>(0)) << 8;
}
template <bool DEEP>
SYCL_ESIMD_FUNCTION inline void weighted(Queries& t, int use, simd<std::int8_t, 512>& from, simd<u32, 128>& low, simd<u32, 128>& high,
                                         simd<int, 128> (&late)[2][2]) {
    const simd<std::uint8_t, 512> p = low.template bit_cast_view<std::uint8_t>();
    simd<std::int8_t, 256> first = from.template select<256, 1>(0), second = from.template select<256, 1>(256);
    t.acc[2 * use] = xmx::dpas<8, 8, int, int, std::uint8_t, std::int8_t>(t.acc[2 * use], p, first);
    if (use < 4) t.acc[2 * use + 1] = xmx::dpas<8, 8, int, int, std::uint8_t, std::int8_t>(t.acc[2 * use + 1], p, second);
    else t.sum = xmx::dpas<8, 1, int, int, std::uint8_t, std::int8_t>(t.sum, p, simd<std::int8_t, 32>(second.template select<32, 1>(0)));
    if constexpr (DEEP) {
        const simd<std::uint8_t, 512> h = high.template bit_cast_view<std::uint8_t>();
        late[use % 2][0] = xmx::dpas<8, 8, int, std::uint8_t, std::int8_t>(h, first);
        if (use < 4) late[use % 2][1] = xmx::dpas<8, 8, int, std::uint8_t, std::int8_t>(h, second);
        else late[use % 2][1].template select<16, 1>(0) = xmx::dpas<8, 1, int, std::uint8_t, std::int8_t>(h, simd<std::int8_t, 32>(second.template select<32, 1>(0)));
        if (use) add_late(t, use - 1, late[1 - use % 2]);
    }
}

void attention_codes(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const Buffers b(d);
    const auto g = d.constants<AttentionCodes>();
    constexpr u32 QUERIES = 512;                                    // two of the interface's groups: the 32 threads of a core share K and V
    queue.parallel_for(sycl::nd_range<3>({1, g.heads, (g.n + QUERIES - 1) / QUERIES * (QUERIES / 16)}, {1, 1, QUERIES / 16}), sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                       [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        const u32 self = u32(it.get_local_id(2)), q0 = u32(it.get_group(2)) * QUERIES + self * 16, head = u32(it.get_group(1));
        if (q0 >= g.n) return;
        const auto* queries = reinterpret_cast<const u32*>(b.ws + g.q) + std::size_t(head * g.padded + q0) * (QUERY / 4);
        const auto* keys = reinterpret_cast<const std::int8_t*>(b.ws + g.k) + std::size_t(head) * g.padded * PAD;
        const auto* values = reinterpret_cast<const std::int8_t*>(b.ws + g.v) + std::size_t(head) * g.padded * PAD;
        simd<float, 4> scales = es::block_load<float, 4>(reinterpret_cast<const float*>(b.ws + g.scales + head));
        constexpr int STEPS = 3;                                    // of 32 columns; the last has 16
        Queries t;
        simd<u32, 128> q[STEPS];                                    // [8 fours of columns][16 queries]
        q[2] = 0;
        q[0] = es::block_load<u32, 128>(queries, es::properties{es::alignment<64>});
        q[1] = es::block_load<u32, 128>(queries + 128, es::properties{es::alignment<64>});
        q[2].template select<64, 1>(0) = es::block_load<u32, 64>(queries + 256, es::properties{es::alignment<64>});
        t.act = es::block_load<float, 16>(reinterpret_cast<const float*>(queries + 320), es::properties{es::alignment<64>});
        t.act *= float(scales[0]);
        place(t, -300.0f);
        t.sum = 0;
#pragma unroll
        for (int i = 0; i < DIMS; ++i) t.acc[i] = 0;
        const u32 blocks = (g.n + 31) / 32;
        const float limit = float(g.limit);
        constexpr u32 LINES = 2 * TILE / 256, BRING = 16;           // each thread brings a share of a coming block for all
        const auto bring = [&](u32 block) SYCL_ESIMD_FUNCTION {
            if (block >= blocks) return;
#pragma unroll 1
            for (u32 i = self; i < LINES; i += QUERIES / 16)
                es::prefetch<std::uint64_t, 32>(reinterpret_cast<const std::uint64_t*>((i < LINES / 2 ? keys : values) + std::size_t(block) * TILE + i % (LINES / 2) * 256),
                                                es::properties{es::alignment<64>, es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
        };
#pragma unroll 1
        for (u32 block = 0; block < BRING; ++block) bring(block);
        // A product takes some 200 clocks and a thread has only four independent ones in S, so those of the block before with V run
        // between them. The operands alternate, five of K ([32 keys][32] twice, [32 keys][16]) and five of V of the block before
        // ([80][32 keys]), and are loaded AHEAD uses early into a ring.
        constexpr int AHEAD = 2;
        const auto* before = values - TILE;                         // the first one, K's end or another head's, meets weights of zero
        simd<std::int8_t, 512> ring[AHEAD];
        const auto fetch = [&](int use, int to, u32 block) SYCL_ESIMD_FUNCTION {
            const u32 at = use < 10 ? block : (block + 1 < blocks ? block + 1 : block);
            const int i = use % 10;
            ring[to % AHEAD] = load_codes<512>((i % 2 ? before : keys) + std::size_t(at) * TILE + i / 2 * 512);
        };
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) fetch(i, i, 0);
        Digits low = 0, high = 0;                                   // of the block before
        bool deep = false;
        const simd<int, 128> zero = sycl::bit_cast<int>(SCORE_ZERO);
        const auto step = [&]<int PHASE>(u32 block) SYCL_ESIMD_FUNCTION {      // PHASE: where the block starts in the ring
            bring(block + BRING);
            simd<float, 128> s[4];
            const auto products = [&]<bool DEEP>() SYCL_ESIMD_FUNCTION {
                simd<int, 128> late[2][2];
                simd<int, 128> c[4];
#pragma unroll
                for (int use = 0; use < 5; ++use) {
                    auto from = ring[(PHASE + 2 * use) % AHEAD].template bit_cast_view<std::int8_t>();
                    if (use < 4) {
                        const simd<std::int8_t, 512> columns = q[use / 2].template bit_cast_view<std::int8_t>();
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            simd<int, 128>& to = c[use % 2 * 2 + i];
                            to = xmx::dpas<8, 8, int, int, std::int8_t, std::int8_t>(use < 2 ? zero : to, columns, simd<std::int8_t, 256>(from.template select<256, 1>(i * 256)));
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            simd<std::int8_t, 256> last = 0;
                            last.template bit_cast_view<std::int8_t, 8, 32>().template select<8, 1, 16, 1>(0, 0) = from.template select<128, 1>(i * 128);
                            c[i] = xmx::dpas<8, 8, int, int, std::int8_t, std::int8_t>(c[i], simd<std::int8_t, 512>(q[2].template bit_cast_view<std::int8_t>()), last);
                        }
                    }
                    fetch(2 * use + AHEAD, PHASE + 2 * use, block);
                    weighted<DEEP>(t, use, ring[(PHASE + 2 * use + 1) % AHEAD], low, high, late);
                    fetch(2 * use + 1 + AHEAD, PHASE + 2 * use + 1, block);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) s[i] = c[i].template bit_cast_view<float>();
                if constexpr (DEEP) add_late(t, 4, late[0]);
            };
            if (deep) products.template operator()<true>();
            else products.template operator()<false>();
            simd<float, 128> x[4];
            if (block % 4 == 3 && (t.sum > int(2 * g.limit)).any()) {
                simd<int, 16> by = steps_over(simd<float, 16>(t.sum), limit);
                by.merge(simd<int, 16>(0), t.sum <= int(2 * g.limit));
                grow(t, by);
            }
            weigh(t, s, x);
            simd<u32, 128> w[4];
            simd<u32, 16> all = all_bits(x);
            deep = (all > ROUND + 255u).any();
            if (deep && (all > ROUND + 65535u).any()) {
                rescale(t, s, limit);
                weigh(t, s, x);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) w[i] = x[i].template bit_cast_view<u32>();
            low = pack(w, ROUND);                                   // where a weight has a high digit: with those, as carries
            if (deep) {
#pragma unroll
                for (int i = 0; i < 4; ++i) w[i] >>= 8;
                high = pack(w, ROUND >> 8);
                low -= high << 8;
            }
        };
#pragma unroll 1
        for (u32 block = 0; block < blocks; ++block) step.template operator()<0>(block);      // ten operands a block: the ring returns
        simd<int, 128> late[2][2];
        if (!deep) high = 0;
#pragma unroll
        for (int use = 0; use < 5; ++use) {
            simd<std::int8_t, 512> from = load_codes<512>(values + std::size_t(blocks - 1) * TILE + use * 512);
            weighted<true>(t, use, from, low, high, late);
        }
        add_late(t, 4, late[0]);
        simd<float, 16> inverse = float(scales[1]) * es::inv(simd<float, 16>(es::max(t.sum, simd<int, 16>(1))));
        auto* out = reinterpret_cast<half*>(b.ws + g.y) + std::size_t(head) * HEAD;
        simd<half, 16 * HEAD> narrow;                               // [72][16 queries]
#pragma unroll
        for (int i = 0; i < DIMS; ++i) narrow.template select<128, 1>(i * 128) = simd<float, 128>(t.acc[i]) * inverse.template replicate<8>();
#pragma unroll 1
        for (int i = 0; i < 16; ++i) {
            if (q0 + i >= g.n) break;
            simd<half, HEAD> row = narrow.template select<HEAD, 16>(i);
            es::block_store<half, HEAD>(out + std::size_t(q0 + i) * g.heads * HEAD, row, es::properties{es::alignment<16>});
        }
    });
}

struct Point { u32 a, b, c, d, n, columns, width, side; float eps, scale; u32 heads, padded, out0, out1, out2; };

inline sycl::uint2 patch_of(u32 t, u32 columns) {                    // row in merge order -> patch row and column
    const u32 cell = t / 4, r = t % 4, per = columns / 2;
    return {(cell / per) * 2 + r / 2, (cell % per) * 2 + r % 2};
}

}  // namespace

SHIFTER_SYCL_KERNEL(vision_gemm) { gemm<Out::Half>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_gemm_add) { gemm<Out::Add>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_gemm_add_half) { gemm<Out::AddHalf>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_gemm_gelu_tanh) { gemm<Out::GeluTanh>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_gemm_gelu) { gemm<Out::Gelu>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_gemm_bf16) { gemm<Out::Bf16>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_gemm_i8) { gemm<Out::Half, Weights::Codes>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_gemm_sq4) { gemm<Out::Half, Weights::Packed>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_gemm_i8_add_half) { gemm<Out::AddHalf, Weights::Codes>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_gemm_sq4_add_half) { gemm<Out::AddHalf, Weights::Packed>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_gemm_i8_gelu_tanh) { gemm<Out::GeluTanh, Weights::Codes>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_gemm_sq4_gelu_tanh) { gemm<Out::GeluTanh, Weights::Packed>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_gemm_i8_gelu) { gemm<Out::Gelu, Weights::Codes>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_gemm_sq4_gelu) { gemm<Out::Gelu, Weights::Packed>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_gemm_i8_bf16) { gemm<Out::Bf16, Weights::Codes>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_gemm_sq4_bf16) { gemm<Out::Bf16, Weights::Packed>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_quantize_norm) { quantize<9, 128, true>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_quantize_1152) { quantize<9, 128, false>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_quantize_4304) { quantize<34, 128, false>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_quantize_4608) { quantize<36, 512, false>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_attention) { attention<256>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_attention_small) { attention<128>(queue, d); }

SHIFTER_SYCL_KERNEL(vision_pixels) {
    const Buffers b(d);
    const auto g = d.constants<Point>();
    queue.parallel_for(sycl::range<1>(std::size_t(g.n) * 16), [=](sycl::id<1> i) {
        reinterpret_cast<half*>(b.ws + g.b)[i] = half(2.0f * float(reinterpret_cast<const std::uint8_t*>(b.ws + g.a)[i]) - 255.0f);
    });
}

SHIFTER_SYCL_KERNEL(vision_halves) {
    const Buffers b(d);
    const auto g = d.constants<Point>();
    queue.parallel_for(sycl::range<1>(std::size_t(g.b) * 8), [=](sycl::id<1> i) {
        auto* at = reinterpret_cast<std::uint16_t*>(b.ws + g.a) + i;
        *at = sycl::bit_cast<std::uint16_t>(half(sycl::bit_cast<float>(u32(*at) << 16)));
    });
}

namespace {
template <class Residual>
void positions(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const Buffers b(d);
    const auto g = d.constants<Point>();
    const u32 rows = g.n / g.columns;
    queue.parallel_for(sycl::range<2>(g.n, g.width), [=](sycl::id<2> id) {
        const auto patch = patch_of(u32(id[0]), g.columns);
        const float fy = rows > 1 ? float(patch.x()) * float(g.side - 1) / float(rows - 1) : 0.0f;
        const float fx = g.columns > 1 ? float(patch.y()) * float(g.side - 1) / float(g.columns - 1) : 0.0f;
        const u32 y0 = sycl::min(u32(fy), g.side - 1), x0 = sycl::min(u32(fx), g.side - 1);
        const u32 y1 = sycl::min(y0 + 1, g.side - 1), x1 = sycl::min(x0 + 1, g.side - 1);
        const float dy = fy - float(y0), dx = fx - float(x0);
        const float* table = reinterpret_cast<const float*>(b.w + g.a);
        const auto at = [&](u32 y, u32 x) { return table[std::size_t(y * g.side + x) * g.width + id[1]]; };
        reinterpret_cast<Residual*>(b.ws + g.b)[id[0] * g.width + id[1]] =
            (1 - dy) * ((1 - dx) * at(y0, x0) + dx * at(y0, x1)) + dy * ((1 - dx) * at(y1, x0) + dx * at(y1, x1));
    });
}
}  // namespace
SHIFTER_SYCL_KERNEL(vision_positions) { positions<float>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_positions_half) { positions<half>(queue, d); }

// A hardware thread a row.
namespace {
template <class Residual>
void norm(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const Buffers b(d);
    const auto g = d.constants<Point>();
    queue.parallel_for(sycl::nd_range<1>((std::size_t(g.n) + 7) / 8 * 8, 8), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const std::size_t row = it.get_global_id(0);
        if (row >= g.n) return;
        constexpr int PARTS = 9;                                    // of 128 columns: width 1152
        const auto* x = reinterpret_cast<const Residual*>(b.ws + g.a) + row * g.width;
        const auto *weight = reinterpret_cast<const float*>(b.w + g.c), *bias = reinterpret_cast<const float*>(b.w + g.d);
        auto* y = reinterpret_cast<half*>(b.ws + g.b) + row * g.width;
        simd<float, 128> v[PARTS], sum = 0;
#pragma unroll
        for (int i = 0; i < PARTS; ++i) { v[i] = es::block_load<Residual, 128>(x + i * 128, es::properties{es::alignment<16>}); sum += v[i]; }
        const float mean = es::reduce<float>(sum, std::plus<>()) / float(g.width);
        sum = 0;
#pragma unroll
        for (int i = 0; i < PARTS; ++i) { v[i] -= mean; sum += v[i] * v[i]; }
        const float inverse = es::rsqrt(simd<float, 16>(es::reduce<float>(sum, std::plus<>()) / float(g.width) + g.eps))[0];
#pragma unroll
        for (int i = 0; i < PARTS; ++i) {
            simd<half, 128> out = v[i] * inverse * es::block_load<float, 128>(weight + i * 128) + es::block_load<float, 128>(bias + i * 128);
            es::block_store<half, 128>(y + i * 128, out, es::properties{es::alignment<64>});
        }
    });
}
}  // namespace
SHIFTER_SYCL_KERNEL(vision_norm) { norm<float>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_norm_half) { norm<half>(queue, d); }

// Sixteen patches of one head a thread: Q and K turned by the patch's row and column, Q scaled, and K and V stored as the B
// operands of S += Q K^T ([8 pairs of elements][16 keys][2]) and of O += P V ([8 pairs of keys][16 elements][2]).
SHIFTER_SYCL_KERNEL(vision_pack_heads) {
    const Buffers b(d);
    const auto g = d.constants<Point>();
    const std::size_t blocks = std::size_t(g.heads) * (g.padded / 16);
    queue.parallel_for(sycl::nd_range<1>((blocks + 7) / 8 * 8, 8), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const std::size_t at = it.get_global_id(0);
        if (at >= blocks) return;
        constexpr int HALF = HEAD / 2, AXIS = HEAD / 4;             // rotated pairs of a head, and of one axis
        const u32 head = u32(at / (g.padded / 16)), first = u32(at % (g.padded / 16)) * 16;
        const auto* turns = reinterpret_cast<const float*>(b.ws + g.b);
        const std::size_t part = std::size_t(g.heads) * HEAD;
        simd<half, 16 * PAD> k = 0, v = 0;
        const auto turn = [&](const half* from, simd<float, HALF>& cosine, simd<float, HALF>& sine, float scale) SYCL_ESIMD_FUNCTION {
            simd<float, HEAD> x = es::block_load<half, HEAD>(from, es::properties{es::alignment<16>});
            simd<float, HALF> low = x.template select<HALF, 1>(0), high = x.template select<HALF, 1>(HALF);
            x.template select<HALF, 1>(0) = (low * cosine - high * sine) * scale;
            x.template select<HALF, 1>(HALF) = (high * cosine + low * sine) * scale;
            return simd<half, HEAD>(x);
        };
#pragma unroll 1
        for (u32 i = 0; i < 16; ++i) {
            const u32 t = first + i;
            simd<half, PAD> q = 0;
            if (t < g.n) {
                const u32 cell = t / 4, in = t % 4, per = g.columns / 2;
                const u32 y = (cell / per) * 2 + in / 2, x = (cell % per) * 2 + in % 2;
                simd<float, HEAD> pairs;                            // (cosine, sine) of the row's pairs, then of the column's
                pairs.template select<HALF, 1>(0) = es::block_load<float, HALF>(turns + std::size_t(y) * HALF, es::properties{es::alignment<4>});
                pairs.template select<HALF, 1>(HALF) = es::block_load<float, HALF>(turns + std::size_t(x) * HALF, es::properties{es::alignment<4>});
                simd<float, HALF> cosine = pairs.template select<HALF, 2>(0), sine = pairs.template select<HALF, 2>(1);
                const half* row = reinterpret_cast<const half*>(b.ws + g.a) + (std::size_t(t) * 3 * g.heads + head) * HEAD;
                q.template select<HEAD, 1>(0) = turn(row, cosine, sine, g.scale);
                k.template select<HEAD, 1>(i * PAD) = turn(row + part, cosine, sine, 1.0f);
                v.template select<HEAD, 1>(i * PAD) = es::block_load<half, HEAD>(row + 2 * part, es::properties{es::alignment<16>});
            }
            es::block_store<half, PAD>(reinterpret_cast<half*>(b.ws + g.out0) + (std::size_t(head) * g.padded + t) * PAD, q,
                                       es::properties{es::alignment<16>});
        }
        const std::size_t to = (std::size_t(head) * g.padded + first) * PAD;
        auto pairs = k.template bit_cast_view<u32>();
#pragma unroll
        for (int s = 0; s < int(PAD / 16); ++s) {
            simd<u32, 128> keys;
            simd<half, 256> values;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                keys.template select<16, 1>(p * 16) = pairs.template select<16, PAD / 2>(s * 8 + p);
                values.template select<16, 2>(p * 32) = v.template select<16, 1>(2 * p * PAD + s * 16);
                values.template select<16, 2>(p * 32 + 1) = v.template select<16, 1>((2 * p + 1) * PAD + s * 16);
            }
            es::block_store<u32, 128>(reinterpret_cast<u32*>(reinterpret_cast<half*>(b.ws + g.out1) + to + s * 256), keys, es::properties{es::alignment<64>});
            es::block_store<half, 256>(reinterpret_cast<half*>(b.ws + g.out2) + to + s * 256, values, es::properties{es::alignment<64>});
        }
    });
}

// The products of QKV as INT8 codes for attention_codes(), in two passes: PASS 0 writes the codes of Q with a scale a row and the
// peaks of K and V, PASS 1 the codes of K and V under one scale a head. Turning K twice moves less memory than keeping its FP16 rows.
// A thread takes 32 patches of one head and holds everything as [column][32 patches]. Q and K get their rotary position and turn into
// the Hadamard basis H4 x H20 (72 padded to 80), which leaves every score as it was. Within the places of the interface the layouts
// are those of the DPAS operands of S^T = K Q^T and O^T = V^T P^T:
//   Q      16 queries together: [20 fours of columns][16 queries][4], their 16 scales, unused bytes: 16 rows of QUERY bytes
//   K      32 keys together: [32 keys][32 columns] twice, [32 keys][16]
//   V      32 keys together: [80][32 keys]; row 72, in the padding of the head, holds ones for the keys of the image: its products are
//          the sums of the weights. Rows 73 to 79 are not used.
//   peaks  a word of 16 bytes a tile of 128 patches: (K, V) as halves for each of its four threads
// Rows behind the image repeat its last key, so that no score exceeds those of real ones, and have values of zero.
struct HeadCodes { u32 x, turn, q, k, v, peaks, scales, n, columns, heads, tiles; float scale; };
namespace {
constexpr float BASIS = 16.0f * 0.11180339887498949f;               // the rotation runs at 1/16 and leaves out 1 / sqrt(80)
constexpr int HALF = HEAD / 2;
constexpr half ROUNDING = 1536;                                     // added to |x| <= 127, it leaves the nearest integer in the low byte
SYCL_ESIMD_FUNCTION inline void rotate80(simd<half, 1280> (&x)[2]) {
    // The sign bits are the Hadamard matrix of order 20 (Paley, from the squares modulo 19).
    constexpr u32 H20[20] = {0x0, 0x9ea19, 0x3d433, 0x7a865, 0xf50c9, 0xea193, 0xd4327, 0xa864f, 0x50c9f, 0xa193d,
                             0x4327b, 0x864f5, 0xc9eb, 0x193d5, 0x327a9, 0x64f51, 0xc9ea1, 0x93d43, 0x27a87, 0x4f50d};
    // Elements a * 20 + i: H4 over a, then H20 over i.
#pragma unroll
    for (int i = 0; i < 20; ++i) {
        const auto at = [&](int a) SYCL_ESIMD_FUNCTION { return x[a / 2].template select<32, 1>((a % 2 * 20 + i) * 32); };
        simd<half, 32> s = at(0) + at(2), t = at(0) - at(2), u = at(1) + at(3), v = at(1) - at(3);
        at(0) = s + u;
        at(1) = s - u;
        at(2) = t + v;
        at(3) = t - v;
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        simd<half, 640> to;
#pragma unroll
        for (int o = 0; o < 20; ++o) {
            simd<half, 32> y = x[a / 2].template select<32, 1>(a % 2 * 640);
#pragma unroll
            for (int i = 1; i < 20; ++i) {
                if ((H20[i] >> o) & 1u) y -= x[a / 2].template select<32, 1>((a % 2 * 20 + i) * 32);
                else y += x[a / 2].template select<32, 1>((a % 2 * 20 + i) * 32);
            }
            to.template select<32, 1>(o * 32) = y;
        }
        x[a / 2].template select<640, 1>(a % 2 * 640) = to;
    }
}
SYCL_ESIMD_FUNCTION inline simd<half, 32> peaks_of(simd<half, 1280> (&x)[2]) {      // of each patch
    simd<half, 128> most = es::abs(simd<half, 128>(x[0].template select<128, 1>(0)));
#pragma unroll
    for (int i = 1; i < 20; ++i) most = es::max(most, simd<half, 128>(es::abs(simd<half, 128>(x[i / 10].template select<128, 1>(i % 10 * 128)))));
    simd<half, 64> less = es::max(simd<half, 64>(most.template select<64, 1>(0)), simd<half, 64>(most.template select<64, 1>(64)));
    return es::max(simd<half, 32>(less.template select<32, 1>(0)), simd<half, 32>(less.template select<32, 1>(32)));
}
// Four pairs of columns of Q (0), K (1) or V (2) of 32 patches, transposed in the load: [4][32 patches][2]. Zeros behind the last patch.
SYCL_ESIMD_FUNCTION inline simd<u32, 128> load_pairs(const Buffers& b, const HeadCodes& g, int which, u32 head, int pair, u32 row) {
    const unsigned pitch = 3 * g.heads * HEAD * 2 - 1;
    return es::load_2d<u32, 4, 32, 1, true, false>(reinterpret_cast<const u32*>(b.ws + g.x), pitch, g.n - 1, pitch,
                                                  int((which * g.heads + head) * HALF) + pair, int(row));
}
SYCL_ESIMD_FUNCTION inline simd<half, 32> column_of(simd<u32, 128>& pairs, int c) {
    return pairs.template bit_cast_view<half>().template select<32, 2>(c / 2 * 64 + c % 2);
}
struct Turns { simd<half, HALF * 32> cosine, sine; };
SYCL_ESIMD_FUNCTION inline void load_turns(const Buffers& b, const HeadCodes& g, u32 row, Turns& to) {
    simd<u32, 32> t = es::min(simd<u32, 32>(row, 1), simd<u32, 32>(g.n - 1));
    const u32 per = g.columns / 2;
    simd<u32, 32> cell = t >> 2, line = cell / per;
    simd<u32, 32> offsets[2] = {(line * 2 + ((t >> 1) & 1)) * (HALF * 4), ((cell - line * per) * 2 + (t & 1)) * (HALF * 4)};
    const auto* turns = reinterpret_cast<const float*>(b.ws + g.turn);
#pragma unroll
    for (int axis = 0; axis < 2; ++axis)
#pragma unroll
        for (int i = 0; i < HALF / 2; i += 2) {                     // (cosine, sine) of two pairs of columns
            simd<u32, 32> from = offsets[axis] + u32(i * 8);
            simd<float, 128> two = es::gather<float, 128, 4>(turns, from);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                to.cosine.template select<32, 1>((axis * HALF / 2 + i + j) * 32) = two.template select<32, 1>(j * 64);
                to.sine.template select<32, 1>((axis * HALF / 2 + i + j) * 32) = two.template select<32, 1>(j * 64 + 32);
            }
        }
}
// Q (0) or K (1) in the basis, over BASIS; `real` of the patches exist.
SYCL_ESIMD_FUNCTION inline void turned(const Buffers& b, const HeadCodes& g, int which, u32 head, u32 row, int real, Turns& turns, simd<half, 1280> (&x)[2]) {
#pragma unroll
    for (int pair = 0; pair < HALF / 2; pair += 4) {                // of the lower half of the head; the upper one lies HALF / 2 behind
        simd<u32, 128> low = load_pairs(b, g, which, head, pair, row), high = load_pairs(b, g, which, head, pair + HALF / 2, row);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = pair * 2 + j;
            if (c < HALF) {
                simd<half, 32> l = column_of(low, j) * half(0.0625f), h = column_of(high, j) * half(0.0625f);
                simd<half, 32> co = turns.cosine.template select<32, 1>(c * 32), si = turns.sine.template select<32, 1>(c * 32);
                x[0].template select<32, 1>(c * 32) = l * co - h * si;
                x[(c + HALF) / 40].template select<32, 1>((c + HALF) % 40 * 32) = h * co + l * si;
            }
        }
    }
    x[1].template select<256, 1>(32 * 32) = half(0);
    if (real < 32) {
        const es::simd_mask<32> behind = simd<int, 32>(0, 1) >= real;
#pragma unroll
        for (int c = 0; c < int(HEAD); ++c) {
            auto column = x[c / 40].template select<32, 1>(c % 40 * 32);
            const half last = column[real - 1];
            column.merge(simd<half, 32>(last), behind);
        }
    }
    rotate80(x);
}
SYCL_ESIMD_FUNCTION inline half code_scale(float peak) { return half(127.0f / (peak > 0.0025f ? peak : 0.0025f)); }        // finite

template <int PASS>
void head_codes(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const Buffers b(d);
    const auto g = d.constants<HeadCodes>();
    const u32 parts = g.tiles * 4;                                  // of 32 patches, a thread each
    queue.parallel_for(sycl::nd_range<2>({g.heads, parts}, {1, 4}), sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                       [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const u32 head = u32(it.get_global_id(0)), part = u32(it.get_global_id(1)), first = part * 32;
        const u32 row = first < g.n ? first : g.n - 1;              // where the rows start, and how many exist
        const int real = int(g.n - row < 32 ? g.n - row : 32);
        const std::size_t at = std::size_t(head) * parts + part;    // among all threads
        simd<half, 1280> x[2];
        if constexpr (PASS == 0) {
            Turns turns;
            load_turns(b, g, row, turns);
            turned(b, g, 0, head, row, real, turns, x);
            simd<half, 32> to = 127.0f / es::max(simd<float, 32>(peaks_of(x)), simd<float, 32>(0.0025f));
            simd<float, 32> scale = (g.scale * BASIS) / simd<float, 32>(to);
            simd<std::int8_t, 1280> codes[2];                       // of 16 queries each
#pragma unroll
            for (int c = 0; c < int(PAD); ++c) {
                simd<half, 32> n = x[c / 40].template select<32, 1>(c % 40 * 32) * to + ROUNDING;
                auto bytes = n.template bit_cast_view<std::int8_t>();
                codes[0].template select<16, 4>(c / 4 * 64 + c % 4) = bytes.template select<16, 2>(0);
                codes[1].template select<16, 4>(c / 4 * 64 + c % 4) = bytes.template select<16, 2>(32);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                auto* out = reinterpret_cast<std::int8_t*>(b.ws + g.q) + (at * 2 + i) * 16 * QUERY;
                es::block_store<std::int8_t, 512>(out, codes[i].template select<512, 1>(0), es::properties{es::alignment<64>});
                es::block_store<std::int8_t, 512>(out + 512, codes[i].template select<512, 1>(512), es::properties{es::alignment<64>});
                es::block_store<std::int8_t, 256>(out + 1024, codes[i].template select<256, 1>(1024), es::properties{es::alignment<64>});
                es::block_store<float, 16>(reinterpret_cast<float*>(out + 1280), scale.template select<16, 1>(i * 16), es::properties{es::alignment<64>});
            }
            turned(b, g, 1, head, row, real, turns, x);
            simd<half, 2> peaks;
            peaks[0] = es::hmax<half>(peaks_of(x));
            simd<half, 256> most = 0;
            if (first < g.n)
#pragma unroll
                for (int pair = 0; pair < HALF; pair += 4) {
                    simd<u32, 128> four = load_pairs(b, g, 2, head, pair, row);
                    most = es::max(most, simd<half, 256>(es::abs(simd<half, 256>(four.template bit_cast_view<half>()))));
                }
            peaks[1] = es::hmax<half>(most);
            es::block_store<u32, 1>(reinterpret_cast<u32*>(b.ws + g.peaks) + at, simd<u32, 1>(peaks.template bit_cast_view<u32>()));
        } else {
            float peak_k = 0, peak_v = 0;
            {
                const auto* peaks = reinterpret_cast<const u32*>(b.ws + g.peaks) + std::size_t(head) * parts;
                simd<half, 128> most = 0;
                u32 i = 0;
#pragma unroll 1
                for (; i + 64 <= parts; i += 64) {
                    simd<u32, 64> some = es::block_load<u32, 64>(peaks + i);
                    most = es::max(most, simd<half, 128>(some.template bit_cast_view<half>()));
                }
#pragma unroll 1
                for (; i < parts; i += 4) {
                    simd<u32, 4> some = es::block_load<u32, 4>(peaks + i);
                    most.template select<8, 1>(0) = es::max(simd<half, 8>(most.template select<8, 1>(0)), simd<half, 8>(some.template bit_cast_view<half>()));
                }
                peak_k = float(es::hmax<half>(simd<half, 64>(most.template select<64, 2>(0))));
                peak_v = float(es::hmax<half>(simd<half, 64>(most.template select<64, 2>(1))));
            }
            const half to_k = code_scale(peak_k), to_v = code_scale(peak_v);
            if (part == 0) {
                simd<float, 4> scales = 0;
                scales[0] = BASIS / float(to_k);
                scales[1] = 1.0f / float(to_v);
                es::block_store<float, 4>(reinterpret_cast<float*>(b.ws + g.scales + head), scales);
            }
            {
                Turns turns;
                load_turns(b, g, row, turns);
                turned(b, g, 1, head, row, real, turns, x);
            }
            auto* keys = reinterpret_cast<std::int8_t*>(b.ws + g.k) + at * TILE;
#pragma unroll
            for (int step = 0; step < 3; ++step) {
                simd<std::int8_t, 1024> codes;                      // [8 fours of columns][32 keys][4]
                const int wide = step < 2 ? 32 : 16;
#pragma unroll
                for (int c = 0; c < wide; ++c) {
                    const int from = step * 32 + c;
                    simd<half, 32> n = x[from / 40].template select<32, 1>(from % 40 * 32) * to_k + ROUNDING;
                    auto bytes = n.template bit_cast_view<std::int8_t>();
                    codes.template select<16, 4>(c / 4 * 128 + c % 4) = bytes.template select<16, 2>(0);
                    codes.template select<16, 4>(c / 4 * 128 + 64 + c % 4) = bytes.template select<16, 2>(32);
                }
                // Every shuffle turns the index bits by one place: from [fours][keys] to [keys][fours].
                const auto store = [&]<int FOURS, int SHUFFLES>() SYCL_ESIMD_FUNCTION {
                    constexpr int N = FOURS * 32;
                    simd<u32, N> w = codes.template bit_cast_view<u32>().template select<N, 1>(0);
#pragma unroll
                    for (int i = 0; i < SHUFFLES; ++i) {
                        simd<u32, N> z;
                        z.template select<N / 2, 2>(0) = w.template select<N / 2, 1>(0);
                        z.template select<N / 2, 2>(1) = w.template select<N / 2, 1>(N / 2);
                        w = z;
                    }
#pragma unroll
                    for (int i = 0; i < FOURS / 4; ++i)
                        es::block_store<u32, 128>(reinterpret_cast<u32*>(keys + step * 1024) + i * 128, w.template select<128, 1>(i * 128), es::properties{es::alignment<64>});
                };
                if (step < 2) store.template operator()<8, 3>();
                else store.template operator()<4, 2>();
            }
            auto* values = reinterpret_cast<std::int8_t*>(b.ws + g.v) + at * TILE;
#pragma unroll
            for (int pair = 0; pair < HALF; pair += 4) {
                simd<u32, 128> four = 0;
                if (first < g.n) four = load_pairs(b, g, 2, head, pair, row);
                simd<std::int8_t, 256> codes;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    simd<half, 32> n = column_of(four, j) * to_v + ROUNDING;
                    codes.template select<32, 1>(j * 32) = n.template bit_cast_view<std::int8_t>().template select<32, 2>(0);
                }
                es::block_store<std::int8_t, 256>(values + pair * 64, codes, es::properties{es::alignment<64>});
            }
            simd<std::int8_t, 64> ones = 0;
            ones.merge(simd<std::int8_t, 64>(1), simd<int, 64>(int(first), 1) < int(g.n) & simd<int, 64>(0, 1) < 32);
            es::block_store<std::int8_t, 64>(values + HEAD * 32, ones, es::properties{es::alignment<64>});
        }
    });
}
}  // namespace
SHIFTER_SYCL_KERNEL(vision_head_codes_0) { head_codes<0>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_head_codes_1) { head_codes<1>(queue, d); }
SHIFTER_SYCL_KERNEL(vision_attention_i8) { attention_codes(queue, d); }
