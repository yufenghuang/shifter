#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/kernels/sycl/linear_attention/gated_delta_chunked.h"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace shifter_native::ops::sycl_backend {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using es::simd;
using es::simd_mask;
using Half = sycl::half;
using BF = sycl::ext::oneapi::bfloat16;

constexpr int kC = gated_delta_chunk;   // tokens per chunk
constexpr int kKeys = 128;              // key and value width of every head
constexpr int kRowTiles = kC / 8;       // 8-token row tiles per chunk
constexpr int kTokenSteps = kC / 16;    // 16-token contraction steps per chunk
constexpr int kKeySteps = kKeys / 16;   // 16-key contraction steps
constexpr int kGroupsPerHead = kKeys / 16;
constexpr float kLog2e = 1.4426950408889634f;
static_assert(kC == 32, "the chunk kernels are written for 32-token chunks");

struct Layout {
    std::size_t q, k, kt, v, ktil, tb, am, gam, cdec, gamc, total;
    int chunks, padded;
};

Layout make_layout(int tokens, int qk_heads, int value_heads) {
    Layout l{};
    l.chunks = (tokens + kC - 1) / kC;
    l.padded = l.chunks * kC;
    std::size_t offset = 0;
    const auto take = [&](std::size_t bytes) {
        const auto at = offset;
        offset += (bytes + 255) & ~std::size_t(255);
        return at;
    };
    const std::size_t qk_elements = std::size_t(l.padded) * qk_heads * kKeys;
    const std::size_t v_elements = std::size_t(l.padded) * value_heads * kKeys;
    const std::size_t chunk_heads = std::size_t(l.chunks) * value_heads;
    l.q = take(qk_elements * 2);
    l.k = take(qk_elements * 2);
    l.kt = take(qk_elements * 2);
    l.v = take(v_elements * 2);
    l.ktil = take(v_elements * 2);
    l.tb = take(chunk_heads * kC * kC * 2);
    l.am = take(chunk_heads * kC * kC * 2);
    l.gam = take(chunk_heads * kC * 4);
    l.cdec = take(chunk_heads * kC * 4);
    l.gamc = take(chunk_heads * 4);
    l.total = offset;
    return l;
}

inline float bf16_float(std::uint16_t bits) { return sycl::bit_cast<float>(std::uint32_t(bits) << 16); }
inline std::uint16_t half_bits(float value) { return sycl::bit_cast<std::uint16_t>(Half(value)); }

template <int D>
SYCL_ESIMD_FUNCTION inline void scan_step(simd<float, kC>& v) {
    simd<float, kC> shifted = 0.0f;
    shifted.template select<kC - D, 1>(D) = v.template select<kC - D, 1>(0);
    v += shifted;
}

SYCL_ESIMD_FUNCTION inline simd<float, 128> mma(simd<float, 128> c, simd<Half, 256> b, simd<Half, 128> a) {
    return xmx::dpas<8, 8, float, float, Half, Half>(c, b, a);
}

template <int NBlocks, int Height>
SYCL_ESIMD_FUNCTION inline void prefetch_tile(const Half* ptr, unsigned width_bytes, unsigned rows, int x, int y) {
    es::prefetch_2d<Half, 16, Height, NBlocks>(ptr, width_bytes - 1, rows - 1, width_bytes - 1, x, y,
        es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
}

// Row I of T = (I + L)^-1: T_I = e_I - sum_{j < I} L_Ij T_j. The row index is a template parameter so that every trip count
// is a compile-time constant: with a trip count that depends on a loop variable the compiler keeps the inner loop as a loop
// with indirect register and stack accesses (the solve then took as long as all the matrix products together).
template <int I>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) void trsm_row(const simd<float, kC * kC>& lmat, simd<float, kC * kC>& tmat) {
    simd<float, 16> lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    simd<float, 16> hi[2] = {0.0f, 0.0f};
    #pragma unroll
    for (int j = 0; j < I; ++j) {
        const float lij = lmat[kC * I + j];
        lo[j & 3] += lij * tmat.template select<16, 1>(kC * j).read();
        if (j >= 16) hi[j & 1] += lij * tmat.template select<16, 1>(kC * j + 16).read();
    }
    simd<float, 16> low = -((lo[0] + lo[1]) + (lo[2] + lo[3]));
    simd<float, 16> high = -(hi[0] + hi[1]);
    if constexpr (I < 16) low[I] = low[I] + 1.0f;
    else high[I - 16] = high[I - 16] + 1.0f;
    tmat.template select<16, 1>(kC * I) = low;
    tmat.template select<16, 1>(kC * I + 16) = high;
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 1: normalize q and k (L2 over the 128 channels), convert to FP16, store keys transposed per chunk.
// ---------------------------------------------------------------------------------------------------------------
sycl::event run_normalize(sycl::queue& queue, const GatedDeltaChunkedInput& in, const Layout& l, char* scratch,
                          const sycl::event& dependency) {
    Half* q_out = reinterpret_cast<Half*>(scratch + l.q);
    Half* k_out = reinterpret_cast<Half*>(scratch + l.k);
    Half* kt_out = reinterpret_cast<Half*>(scratch + l.kt);
    const auto groups = std::size_t(l.chunks) * in.qk_heads;
    const int tokens = in.tokens, qk_heads = in.qk_heads;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<std::uint16_t, 1> tile(sycl::range<1>{std::size_t(kKeys) * kC}, h);
        h.parallel_for(sycl::nd_range<1>{groups * 256, 256}, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int group = int(item.get_group_linear_id());
            const int c = group / qk_heads, kh = group % qk_heads;
            const auto sg = item.get_sub_group();
            const int lane = int(sg.get_local_linear_id());
            const int sgi = int(sg.get_group_linear_id());
            for (int r = 0; r < 2; ++r) {
                const int i = sgi + 16 * r;
                const int t = c * kC + i;
                float qv[8], kv[8];
                if (t < tokens) {
                    const auto at = (std::size_t(t) * qk_heads + kh) * kKeys + 8 * lane;
                    const auto qraw = *reinterpret_cast<const sycl::vec<std::uint16_t, 8>*>(in.query + at);
                    const auto kraw = *reinterpret_cast<const sycl::vec<std::uint16_t, 8>*>(in.key + at);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) { qv[e] = bf16_float(qraw[e]); kv[e] = bf16_float(kraw[e]); }
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) { qv[e] = 0.0f; kv[e] = 0.0f; }
                }
                float qs = 0.0f, ks = 0.0f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) { qs = sycl::fma(qv[e], qv[e], qs); ks = sycl::fma(kv[e], kv[e], ks); }
                qs = sycl::reduce_over_group(sg, qs, sycl::plus<float>());
                ks = sycl::reduce_over_group(sg, ks, sycl::plus<float>());
                const float qn = 1.0f / sycl::sqrt(qs + 1.0e-6f), kn = 1.0f / sycl::sqrt(ks + 1.0e-6f);
                std::uint16_t qb[8], kb[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    qb[e] = half_bits(qv[e] * qn);
                    kb[e] = half_bits(kv[e] * kn);
                    tile[(8 * lane + e) * kC + i] = kb[e];
                }
                const auto at = (std::size_t(t) * qk_heads + kh) * kKeys + 8 * lane;
                *reinterpret_cast<sycl::vec<std::uint16_t, 8>*>(reinterpret_cast<std::uint16_t*>(q_out) + at) =
                    sycl::vec<std::uint16_t, 8>(qb[0], qb[1], qb[2], qb[3], qb[4], qb[5], qb[6], qb[7]);
                *reinterpret_cast<sycl::vec<std::uint16_t, 8>*>(reinterpret_cast<std::uint16_t*>(k_out) + at) =
                    sycl::vec<std::uint16_t, 8>(kb[0], kb[1], kb[2], kb[3], kb[4], kb[5], kb[6], kb[7]);
            }
            sycl::group_barrier(item.get_group());
            const int lid = int(item.get_local_linear_id());
            auto* dst = reinterpret_cast<std::uint16_t*>(kt_out) + std::size_t(group) * kKeys * kC;
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int at = lid * 16 + part * 8;
                *reinterpret_cast<sycl::vec<std::uint16_t, 8>*>(dst + at) =
                    sycl::vec<std::uint16_t, 8>(tile[at], tile[at + 1], tile[at + 2], tile[at + 3], tile[at + 4],
                                                tile[at + 5], tile[at + 6], tile[at + 7]);
            }
        });
    });
}

// Kernel 1b: values to FP16 (rows past the window are zero).
sycl::event run_values(sycl::queue& queue, const GatedDeltaChunkedInput& in, const Layout& l, char* scratch,
                       const sycl::event& dependency) {
    auto* v_out = reinterpret_cast<std::uint16_t*>(scratch + l.v);
    const std::size_t width = std::size_t(in.value_heads) * kKeys;
    const std::size_t count = std::size_t(l.padded) * width / 8;
    const int tokens = in.tokens;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{count}, [=](sycl::id<1> id) {
            const std::size_t element = id[0] * 8;
            const std::size_t t = element / width;
            sycl::vec<std::uint16_t, 8> out(0);
            if (t < std::size_t(tokens)) {
                const auto raw = *reinterpret_cast<const sycl::vec<std::uint16_t, 8>*>(in.value + element);
                #pragma unroll
                for (int e = 0; e < 8; ++e) out[e] = half_bits(bf16_float(raw[e]));
            }
            *reinterpret_cast<sycl::vec<std::uint16_t, 8>*>(v_out + element) = out;
        });
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 1, fused form: the causal convolution and SiLU of the projected rows, then the normalization of the kernel above and
// the value conversion, in one pass over the raw rows. One work-group per (chunk, qk head); a sub-group of 16 lanes covers
// the 128 channels of a head, eight consecutive channels per lane, one token at a time.
// ---------------------------------------------------------------------------------------------------------------
template <bool kFastSilu>
sycl::event run_prepare_inputs_impl(sycl::queue& queue, const GatedDeltaChunkedInput& in, const Layout& l, char* scratch,
                                    const sycl::event& dependency) {
    Half* q_out = reinterpret_cast<Half*>(scratch + l.q);
    Half* k_out = reinterpret_cast<Half*>(scratch + l.k);
    Half* kt_out = reinterpret_cast<Half*>(scratch + l.kt);
    std::uint16_t* v_out = reinterpret_cast<std::uint16_t*>(scratch + l.v);
    const auto groups = std::size_t(l.chunks) * in.qk_heads;
    const int tokens = in.tokens, qk_heads = in.qk_heads, value_heads = in.value_heads;
    const int per_key = value_heads / qk_heads;
    const std::size_t qk_width = std::size_t(qk_heads) * kKeys;
    const std::size_t channels = 2 * qk_width + std::size_t(value_heads) * kKeys;
    const std::uint16_t* qkv = in.qkv;
    const std::uint16_t* history = in.history;
    const std::uint16_t* conv = in.conv;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<std::uint16_t, 1> tile(sycl::range<1>{std::size_t(kKeys) * kC}, h);
        h.parallel_for(sycl::nd_range<1>{groups * 256, 256}, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int group = int(item.get_group_linear_id());
            const int c = group / qk_heads, kh = group % qk_heads;
            const auto sg = item.get_sub_group();
            const int lane = int(sg.get_local_linear_id());
            const int sgi = int(sg.get_group_linear_id());
            using Raw8 = sycl::vec<std::uint16_t, 8>;
            // SiLU of the convolution of eight consecutive channels of token t, as BF16 bits (the arithmetic of the
            // standalone convolution kernel: taps accumulated oldest first with fused multiply-adds).
            const auto convolve = [&](int t, std::size_t column, float (&out)[8]) {
                const auto row = [&](int back) -> const std::uint16_t* {
                    return t >= back ? qkv + std::size_t(t - back) * channels + column
                                     : history + std::size_t(3 + t - back) * channels + column;
                };
                const Raw8 x0 = *reinterpret_cast<const Raw8*>(row(3));
                const Raw8 x1 = *reinterpret_cast<const Raw8*>(row(2));
                const Raw8 x2 = *reinterpret_cast<const Raw8*>(row(1));
                const Raw8 x3 = *reinterpret_cast<const Raw8*>(row(0));
                const Raw8 w0 = *reinterpret_cast<const Raw8*>(conv + column);
                const Raw8 w1 = *reinterpret_cast<const Raw8*>(conv + channels + column);
                const Raw8 w2 = *reinterpret_cast<const Raw8*>(conv + 2 * channels + column);
                const Raw8 w3 = *reinterpret_cast<const Raw8*>(conv + 3 * channels + column);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float sum = bf16_float(w0[e]) * bf16_float(x0[e]);
                    sum = sycl::fma(bf16_float(w1[e]), bf16_float(x1[e]), sum);
                    sum = sycl::fma(bf16_float(w2[e]), bf16_float(x2[e]), sum);
                    sum = sycl::fma(bf16_float(w3[e]), bf16_float(x3[e]), sum);
                    if constexpr (kFastSilu) {
                        // The rounding to BF16 hides the difference of the native exponential and reciprocal (a few ulps of FP32).
                        out[e] = bf16_float(ops::sycl_backend::bf16_bits(sum * sycl::native::recip(1.0f + sycl::native::exp(-sum))));
                    } else {
                        out[e] = bf16_float(ops::sycl_backend::bf16_bits(sum * (1.0f / (1.0f + sycl::exp(-sum)))));
                    }
                }
            };
            for (int r = 0; r < 2; ++r) {
                const int i = sgi + 16 * r;
                const int t = c * kC + i;
                float qv[8], kv[8];
                if (t < tokens) {
                    convolve(t, std::size_t(kh) * kKeys + 8 * lane, qv);
                    convolve(t, qk_width + std::size_t(kh) * kKeys + 8 * lane, kv);
                    for (int hv = 0; hv < per_key; ++hv) {
                        float vv[8];
                        convolve(t, 2 * qk_width + std::size_t(per_key * kh + hv) * kKeys + 8 * lane, vv);
                        sycl::vec<std::uint16_t, 8> packed;
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) packed[e] = half_bits(vv[e]);
                        *reinterpret_cast<sycl::vec<std::uint16_t, 8>*>(v_out + (std::size_t(t) * value_heads + per_key * kh + hv) * kKeys + 8 * lane) = packed;
                    }
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) { qv[e] = 0.0f; kv[e] = 0.0f; }
                    for (int hv = 0; hv < per_key; ++hv)
                        *reinterpret_cast<sycl::vec<std::uint16_t, 8>*>(v_out + (std::size_t(t) * value_heads + per_key * kh + hv) * kKeys + 8 * lane) =
                            sycl::vec<std::uint16_t, 8>(0);
                }
                float qs = 0.0f, ks = 0.0f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) { qs = sycl::fma(qv[e], qv[e], qs); ks = sycl::fma(kv[e], kv[e], ks); }
                qs = sycl::reduce_over_group(sg, qs, sycl::plus<float>());
                ks = sycl::reduce_over_group(sg, ks, sycl::plus<float>());
                const float qn = 1.0f / sycl::sqrt(qs + 1.0e-6f), kn = 1.0f / sycl::sqrt(ks + 1.0e-6f);
                std::uint16_t qb[8], kb[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    qb[e] = half_bits(qv[e] * qn);
                    kb[e] = half_bits(kv[e] * kn);
                    tile[(8 * lane + e) * kC + i] = kb[e];
                }
                const auto at = (std::size_t(t) * qk_heads + kh) * kKeys + 8 * lane;
                *reinterpret_cast<sycl::vec<std::uint16_t, 8>*>(reinterpret_cast<std::uint16_t*>(q_out) + at) =
                    sycl::vec<std::uint16_t, 8>(qb[0], qb[1], qb[2], qb[3], qb[4], qb[5], qb[6], qb[7]);
                *reinterpret_cast<sycl::vec<std::uint16_t, 8>*>(reinterpret_cast<std::uint16_t*>(k_out) + at) =
                    sycl::vec<std::uint16_t, 8>(kb[0], kb[1], kb[2], kb[3], kb[4], kb[5], kb[6], kb[7]);
            }
            sycl::group_barrier(item.get_group());
            const int lid = int(item.get_local_linear_id());
            auto* dst = reinterpret_cast<std::uint16_t*>(kt_out) + std::size_t(group) * kKeys * kC;
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int at = lid * 16 + part * 8;
                *reinterpret_cast<sycl::vec<std::uint16_t, 8>*>(dst + at) =
                    sycl::vec<std::uint16_t, 8>(tile[at], tile[at + 1], tile[at + 2], tile[at + 3], tile[at + 4],
                                                tile[at + 5], tile[at + 6], tile[at + 7]);
            }
        });
    });
}

sycl::event run_prepare_inputs(sycl::queue& queue, const GatedDeltaChunkedInput& in, const Layout& l, char* scratch,
                               const sycl::event& dependency) {
    static const bool precise = std::getenv("SHIFTER_B70_GDN_PRECISE_SILU") != nullptr;
    return precise ? run_prepare_inputs_impl<false>(queue, in, l, scratch, dependency)
                   : run_prepare_inputs_impl<true>(queue, in, l, scratch, dependency);
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 2: state independent terms of one (chunk, value head) per thread.
// ---------------------------------------------------------------------------------------------------------------
sycl::event run_prepare(sycl::queue& queue, const GatedDeltaChunkedInput& in, const Layout& l, char* scratch,
                        const sycl::event& dependency) {
    const Half* qh = reinterpret_cast<const Half*>(scratch + l.q);
    const Half* kh_ptr = reinterpret_cast<const Half*>(scratch + l.k);
    const Half* kt_ptr = reinterpret_cast<const Half*>(scratch + l.kt);
    Half* ktil_out = reinterpret_cast<Half*>(scratch + l.ktil);
    Half* tb_out = reinterpret_cast<Half*>(scratch + l.tb);
    Half* am_out = reinterpret_cast<Half*>(scratch + l.am);
    float* gam_out = reinterpret_cast<float*>(scratch + l.gam);
    float* cdec_out = reinterpret_cast<float*>(scratch + l.cdec);
    float* gamc_out = reinterpret_cast<float*>(scratch + l.gamc);
    const int tokens = in.tokens, qk_heads = in.qk_heads, value_heads = in.value_heads, chunks = l.chunks;
    const int padded = l.padded;
    const int per_key = value_heads / qk_heads;
    const float scale = in.output_scale;
    const float* log_decay = in.log_decay;
    const float* beta = in.beta;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{std::size_t(chunks) * value_heads}, [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int index = int(id[0]);
            const int c = index / value_heads, hh = index % value_heads, kh = hh / per_key;
            const unsigned qk_row_bytes = unsigned(qk_heads * kKeys * 2);
            const unsigned kt_rows = unsigned(chunks * qk_heads * kKeys);
            const int chunk_head = c * value_heads + hh;

            // Controls of the chunk: inclusive cumulative log decay G, beta; tokens past the window decay by 1 and
            // carry beta 0, which makes them inert.
            simd<std::uint32_t, kC> token = simd<std::uint32_t, kC>(0, 1) + std::uint32_t(c * kC);
            simd_mask<kC> valid = token < std::uint32_t(tokens);
            simd<std::uint32_t, kC> control_bytes = (token * std::uint32_t(value_heads) + std::uint32_t(hh)) * 4u;
            simd<float, kC> glog = es::gather<float, kC>(log_decay, control_bytes, valid, simd<float, kC>(0.0f));
            simd<float, kC> bet = es::gather<float, kC>(beta, control_bytes, valid, simd<float, kC>(0.0f));
            simd<float, kC> G = glog;
            scan_step<1>(G);
            scan_step<2>(G);
            scan_step<4>(G);
            scan_step<8>(G);
            scan_step<16>(G);
            simd<float, kC> gamma = es::exp2(G * kLog2e);
            const float g_last = G[kC - 1];
            simd<float, kC> cdec = es::exp2((g_last - G) * kLog2e);
            const simd<int, kC> jvec(0, 1);
            const simd<float, kC> zero = 0.0f;

            // L = beta_i D_ij (k_i . k_j) for j < i.
            simd<float, kC * kC> lmat;   // one object (not an array of rows) so that its elements stay in registers
            {
                simd<float, 128> ckk[kRowTiles][2];
                #pragma unroll
                for (int mt = 0; mt < kRowTiles; ++mt) { ckk[mt][0] = 0.0f; ckk[mt][1] = 0.0f; }
                #pragma unroll
                for (int ks = 0; ks < kKeySteps; ++ks) {
                    simd<Half, 256> bt[2];
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
                        bt[nt] = es::load_2d<Half, 16, 16, 1, false, true>(kt_ptr, kC * 2 - 1, kt_rows - 1, kC * 2 - 1,
                                                                           16 * nt, (c * qk_heads + kh) * kKeys + 16 * ks);
                    #pragma unroll
                    for (int mt = 0; mt < kRowTiles; ++mt) {
                        simd<Half, 128> a = es::load_2d<Half, 16, 8, 1>(kh_ptr, qk_row_bytes - 1, unsigned(padded) - 1,
                                                                        qk_row_bytes - 1, kh * kKeys + 16 * ks, c * kC + 8 * mt);
                        #pragma unroll
                        for (int nt = 0; nt < 2; ++nt) ckk[mt][nt] = mma(ckk[mt][nt], bt[nt], a);
                    }
                }
                #pragma unroll
                for (int i = 0; i < kC; ++i) {
                    simd<float, kC> kk;
                    kk.template select<16, 1>(0) = ckk[i / 8][0].template select<16, 1>(16 * (i % 8));
                    kk.template select<16, 1>(16) = ckk[i / 8][1].template select<16, 1>(16 * (i % 8));
                    const float gi = G[i];
                    const float bi = bet[i];
                    simd<float, kC> d = es::exp2(es::min<float, kC>((gi - G) * kLog2e, zero));
                    simd<float, kC> row = (d * kk) * bi;
                    row.merge(zero, jvec >= i);
                    lmat.template select<kC, 1>(kC * i) = row;
                }
            }

            // T = (I + L)^-1 by forward substitution on the rows (T is lower triangular).
            simd<float, kC * kC> tmat;
            [&]<int... Rows>(std::integer_sequence<int, Rows...>) SYCL_ESIMD_FUNCTION {
                (trsm_row<Rows>(lmat, tmat), ...);
            }(std::make_integer_sequence<int, kC>{});

            // Tb = T diag(beta) goes to memory; -T diag(beta Gamma) feeds Kt = T diag(beta Gamma) K.
            simd<Half, 128> a_tbg[kRowTiles][kTokenSteps];
            #pragma unroll
            for (int mt = 0; mt < kRowTiles; ++mt) {
                #pragma unroll
                for (int kj = 0; kj < kTokenSteps; ++kj) {
                    simd<Half, 128> tb_tile, tbg_tile;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        simd<float, 16> tbeta = tmat.template select<16, 1>(kC * (8 * mt + r) + 16 * kj).read() *
                                                bet.template select<16, 1>(16 * kj).read();
                        tb_tile.template select<16, 1>(16 * r) = tbeta;
                        tbg_tile.template select<16, 1>(16 * r) = -(tbeta * gamma.template select<16, 1>(16 * kj).read());
                    }
                    a_tbg[mt][kj] = tbg_tile;
                    es::store_2d<Half, 16, 8>(tb_out, kC * 2 - 1, unsigned(chunks * value_heads * kC) - 1, kC * 2 - 1,
                                              16 * kj, chunk_head * kC + 8 * mt, tb_tile);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < kKeySteps; ++nt) {
                simd<Half, 256> bk[kTokenSteps];
                #pragma unroll
                for (int kj = 0; kj < kTokenSteps; ++kj)
                    bk[kj] = es::load_2d<Half, 16, 16, 1, false, true>(kh_ptr, qk_row_bytes - 1, unsigned(padded) - 1,
                                                                       qk_row_bytes - 1, kh * kKeys + 16 * nt, c * kC + 16 * kj);
                #pragma unroll
                for (int mt = 0; mt < kRowTiles; ++mt) {
                    simd<float, 128> acc = 0.0f;
                    #pragma unroll
                    for (int kj = 0; kj < kTokenSteps; ++kj) acc = mma(acc, bk[kj], a_tbg[mt][kj]);
                    simd<Half, 128> out = acc;
                    es::store_2d<Half, 16, 8>(ktil_out, kKeys * 2 - 1, unsigned(chunks * value_heads * kC) - 1,
                                              kKeys * 2 - 1, 16 * nt, chunk_head * kC + 8 * mt, out);
                }
            }

            // A = scale D (q_i . k_j) for j <= i.
            {
                simd<float, 128> cqk[kRowTiles][2];
                #pragma unroll
                for (int mt = 0; mt < kRowTiles; ++mt) { cqk[mt][0] = 0.0f; cqk[mt][1] = 0.0f; }
                #pragma unroll
                for (int ks = 0; ks < kKeySteps; ++ks) {
                    simd<Half, 256> bt[2];
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
                        bt[nt] = es::load_2d<Half, 16, 16, 1, false, true>(kt_ptr, kC * 2 - 1, kt_rows - 1, kC * 2 - 1,
                                                                           16 * nt, (c * qk_heads + kh) * kKeys + 16 * ks);
                    #pragma unroll
                    for (int mt = 0; mt < kRowTiles; ++mt) {
                        simd<Half, 128> a = es::load_2d<Half, 16, 8, 1>(qh, qk_row_bytes - 1, unsigned(padded) - 1,
                                                                        qk_row_bytes - 1, kh * kKeys + 16 * ks, c * kC + 8 * mt);
                        #pragma unroll
                        for (int nt = 0; nt < 2; ++nt) cqk[mt][nt] = mma(cqk[mt][nt], bt[nt], a);
                    }
                }
                #pragma unroll
                for (int mt = 0; mt < kRowTiles; ++mt) {
                    simd<Half, 128> tiles[2];
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int i = 8 * mt + r;
                        const float gi = G[i];
                        simd<float, kC> qk;
                        qk.template select<16, 1>(0) = cqk[mt][0].template select<16, 1>(16 * r);
                        qk.template select<16, 1>(16) = cqk[mt][1].template select<16, 1>(16 * r);
                        simd<float, kC> d = es::exp2(es::min<float, kC>((gi - G) * kLog2e, zero));
                        simd<float, kC> row = (d * qk) * scale;
                        row.merge(zero, jvec > i);
                        tiles[0].template select<16, 1>(16 * r) = row.template select<16, 1>(0);
                        tiles[1].template select<16, 1>(16 * r) = row.template select<16, 1>(16);
                    }
                    #pragma unroll
                    for (int kj = 0; kj < kTokenSteps; ++kj)
                        es::store_2d<Half, 16, 8>(am_out, kC * 2 - 1, unsigned(chunks * value_heads * kC) - 1, kC * 2 - 1,
                                                  16 * kj, chunk_head * kC + 8 * mt, tiles[kj]);
                }
            }
            es::block_store<float, kC>(gam_out + std::size_t(chunk_head) * kC, gamma * scale);
            es::block_store<float, kC>(cdec_out + std::size_t(chunk_head) * kC, cdec);
            gamc_out[chunk_head] = gamma[kC - 1];
        });
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 3: the sequential walk over the chunks. One thread owns 16 value rows (one lane per row) of one value head
// and keeps their state, transposed and in FP16, as the B operand tiles of the matrix unit: tile ks holds keys
// 16 ks .. 16 ks + 15, dword d of lane n holds keys (2d, 2d + 1) of row n.
// ---------------------------------------------------------------------------------------------------------------
sycl::event run_walk(sycl::queue& queue, const GatedDeltaChunkedInput& in, const Layout& l, char* scratch, float* state,
                     std::uint16_t* output, const sycl::event& dependency) {
    const Half* qh = reinterpret_cast<const Half*>(scratch + l.q);
    const Half* kt_ptr = reinterpret_cast<const Half*>(scratch + l.kt);
    const Half* v_ptr = reinterpret_cast<const Half*>(scratch + l.v);
    const Half* ktil_ptr = reinterpret_cast<const Half*>(scratch + l.ktil);
    const Half* tb_ptr = reinterpret_cast<const Half*>(scratch + l.tb);
    const Half* am_ptr = reinterpret_cast<const Half*>(scratch + l.am);
    const float* gam_ptr = reinterpret_cast<const float*>(scratch + l.gam);
    const float* cdec_ptr = reinterpret_cast<const float*>(scratch + l.cdec);
    const float* gamc_ptr = reinterpret_cast<const float*>(scratch + l.gamc);
    const int tokens = in.tokens, qk_heads = in.qk_heads, value_heads = in.value_heads, chunks = l.chunks;
    const int padded = l.padded;
    const int per_key = value_heads / qk_heads;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{std::size_t(value_heads) * kGroupsPerHead, kGroupsPerHead},
                       [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const int hh = int(item.get_group(0));
            const int g = int(item.get_local_id(0));
            const int kh = hh / per_key;
            const unsigned qk_row_bytes = unsigned(qk_heads * kKeys * 2);
            const unsigned v_row_bytes = unsigned(value_heads * kKeys * 2);
            const unsigned kt_rows = unsigned(chunks * qk_heads * kKeys);
            const unsigned chunk_head_rows = unsigned(chunks * value_heads * kC);

            // State: FP32 [value head][value row][key] -> FP16 B tiles.
            simd<Half, 256> sb[kKeySteps];
            {
                auto* state32 = reinterpret_cast<std::uint32_t*>(state);
                simd<std::uint32_t, 16> row_bytes = (simd<std::uint32_t, 16>(0, 1) + std::uint32_t(hh * kKeys + 16 * g)) * std::uint32_t(kKeys * 4);
                #pragma unroll
                for (int m = 0; m < 16; ++m) {
                    simd<std::uint32_t, 128> raw = es::gather<std::uint32_t, 128, 8>(state32 + 8 * m, row_bytes);
                    simd<float, 128> f = raw.template bit_cast_view<float>().read();
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        #pragma unroll
                        for (int e = 0; e < 2; ++e)
                            sb[m / 2].template select<16, 2>(32 * (4 * (m % 2) + p) + e) =
                                f.template select<16, 1>(16 * (2 * p + e));
                    }
                }
            }

            // Operand messages of one chunk (all of them are independent of the state, so they are prefetched one
            // chunk ahead): 2 KB loads return two 16-column blocks of 32 rows, block-major, every 8-row tile contiguous.
            const unsigned ktil_row_bytes = unsigned(kKeys * 2);
            const unsigned token_row_bytes = unsigned(kC * 2);
            const unsigned padded_rows = unsigned(padded);
            const auto prefetch_chunk = [&](int cn) SYCL_ESIMD_FUNCTION {
                const int chead = cn * value_heads + hh;
                // Fourteen shared messages, split across the eight threads of the work-group.
                #pragma unroll
                for (int slot = 0; slot < 2; ++slot) {
                    const int msg = g + 8 * slot;
                    if (msg < 4)
                        prefetch_tile<2, 32>(ktil_ptr, ktil_row_bytes, chunk_head_rows, 32 * msg, chead * kC);
                    else if (msg < 8)
                        prefetch_tile<2, 32>(qh, qk_row_bytes, padded_rows, kh * kKeys + 32 * (msg - 4), cn * kC);
                    else if (msg < 12)
                        prefetch_tile<2, 32>(kt_ptr, token_row_bytes, kt_rows, 0, (cn * qk_heads + kh) * kKeys + 32 * (msg - 8));
                    else if (msg == 12)
                        prefetch_tile<2, 32>(tb_ptr, token_row_bytes, chunk_head_rows, 0, chead * kC);
                    else if (msg == 13)
                        prefetch_tile<2, 32>(am_ptr, token_row_bytes, chunk_head_rows, 0, chead * kC);
                }
                prefetch_tile<1, 32>(v_ptr, v_row_bytes, padded_rows, hh * kKeys + 16 * g, cn * kC);
            };
            prefetch_chunk(0);
            // Gamma_C-scaled identity tiles (hi and lo FP16 parts): the matrix unit then applies the chunk decay to the FP16 state
            // tiles and widens them to FP32 in the same accumulation that adds the new keys, with no per-element conversion.
            simd<Half, 128> ai_hi[2], ai_lo[2];
            float gc_n = gamc_ptr[hh];
            #pragma unroll
            for (int h = 0; h < 2; ++h) { ai_hi[h] = Half(0.0f); ai_lo[h] = Half(0.0f); }

            for (int c = 0; c < chunks; ++c) {
                const int chunk_head = c * value_heads + hh;
                // Per-chunk scalars and decay vectors do not depend on the state: load them before anything waits on a result
                // (each of these loads used to start where its value was first needed and cost a full memory latency).
                const float gc = gc_n;
                if (c + 1 < chunks) gc_n = gamc_ptr[chunk_head + value_heads];
                simd<float, kC> cd = es::block_load<float, kC>(cdec_ptr + std::size_t(chunk_head) * kC);
                simd<float, kC> go = es::block_load<float, kC>(gam_ptr + std::size_t(chunk_head) * kC);
                {
                    const Half gh = Half(gc);
                    const Half gl = Half(gc - float(gh));
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            ai_hi[h][16 * m + 8 * h + m] = gh;
                            ai_lo[h][16 * m + 8 * h + m] = gl;
                        }
                    }
                }
                if (c + 1 < chunks) prefetch_chunk(c + 1);
                simd<float, 128> u[kRowTiles], r[kRowTiles];
                #pragma unroll
                for (int mt = 0; mt < kRowTiles; ++mt) { u[mt] = 0.0f; r[mt] = 0.0f; }

                // U = T_beta V  (innovation before the state term).
                {
                    simd<Half, 512> vb = es::load_2d<Half, 16, 32, 1, false, true>(v_ptr, v_row_bytes - 1, padded_rows - 1,
                                                                                   v_row_bytes - 1, hh * kKeys + 16 * g, c * kC);
                    simd<Half, 1024> tbm = es::load_2d<Half, 16, 32, 2>(tb_ptr, token_row_bytes - 1, chunk_head_rows - 1,
                                                                        token_row_bytes - 1, 0, chunk_head * kC);
                    #pragma unroll
                    for (int mt = 0; mt < kRowTiles; ++mt) {
                        #pragma unroll
                        for (int kj = 0; kj < kTokenSteps; ++kj)
                            u[mt] = mma(u[mt], vb.template select<256, 1>(256 * kj), tbm.template select<128, 1>(512 * kj + 128 * mt));
                    }
                }
                // U -= Kt S^T (Kt is stored negated).
                {
                    simd<Half, 1024> next = es::load_2d<Half, 16, 32, 2>(ktil_ptr, ktil_row_bytes - 1, chunk_head_rows - 1,
                                                                         ktil_row_bytes - 1, 0, chunk_head * kC);
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        simd<Half, 1024> cur = next;
                        if (m + 1 < 4)
                            next = es::load_2d<Half, 16, 32, 2>(ktil_ptr, ktil_row_bytes - 1, chunk_head_rows - 1,
                                                                ktil_row_bytes - 1, 32 * (m + 1), chunk_head * kC);
                        #pragma unroll
                        for (int b = 0; b < 2; ++b)
                            #pragma unroll
                            for (int mt = 0; mt < kRowTiles; ++mt)
                                u[mt] = mma(u[mt], sb[2 * m + b], cur.template select<128, 1>(512 * b + 128 * mt));
                    }
                }
                // R = Q S^T.
                {
                    simd<Half, 1024> next = es::load_2d<Half, 16, 32, 2>(qh, qk_row_bytes - 1, padded_rows - 1, qk_row_bytes - 1,
                                                                         kh * kKeys, c * kC);
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        simd<Half, 1024> cur = next;
                        if (m + 1 < 4)
                            next = es::load_2d<Half, 16, 32, 2>(qh, qk_row_bytes - 1, padded_rows - 1, qk_row_bytes - 1,
                                                                kh * kKeys + 32 * (m + 1), c * kC);
                        #pragma unroll
                        for (int b = 0; b < 2; ++b)
                            #pragma unroll
                            for (int mt = 0; mt < kRowTiles; ++mt)
                                r[mt] = mma(r[mt], sb[2 * m + b], cur.template select<128, 1>(512 * b + 128 * mt));
                    }
                }

                // U as B tiles (token pairs interleaved), plain and scaled by Gamma_C / Gamma_j. A dword holds the FP16 values of
                // tokens 2d and 2d + 1: both are converted into the low half of their own dword and joined with integer
                // operations (a conversion that writes the high half directly is split by the compiler into a chain of three
                // dependent instructions through one temporary, which serialised the whole block).
                simd<Half, 256> ub[kTokenSteps], ud[kTokenSteps];
                {
                    simd<std::uint32_t, 16> scale_pairs;
                    {
                        simd<Half, 32> se, so;
                        se.template select<16, 2>(0) = cd.template select<16, 2>(0).read();
                        so.template select<16, 2>(0) = cd.template select<16, 2>(1).read();
                        scale_pairs = (so.template bit_cast_view<std::uint32_t>().read() << 16) |
                                      (se.template bit_cast_view<std::uint32_t>().read() & 0xFFFFu);
                    }
                    #pragma unroll
                    for (int kj = 0; kj < kTokenSteps; ++kj) {
                        auto ubw = ub[kj].template bit_cast_view<std::uint32_t>();
                        #pragma unroll
                        for (int d = 0; d < 8; ++d) {
                            const int t = 16 * kj + 2 * d;
                            simd<float, 16> row_e = u[t / 8].template select<16, 1>(16 * (t % 8)).read();
                            simd<float, 16> row_o = u[t / 8].template select<16, 1>(16 * (t % 8) + 16).read();
                            simd<Half, 32> he, ho;
                            he.template select<16, 2>(0) = row_e;
                            ho.template select<16, 2>(0) = row_o;
                            ubw.template select<16, 1>(16 * d) = (ho.template bit_cast_view<std::uint32_t>().read() << 16) |
                                                                  (he.template bit_cast_view<std::uint32_t>().read() & 0xFFFFu);
                        }
                        #pragma unroll
                        for (int d = 0; d < 8; ++d) {
                            const std::uint32_t pair = scale_pairs[8 * kj + d];
                            simd<std::uint32_t, 16> sdup = pair;
                            simd<Half, 32> sh = sdup.template bit_cast_view<Half>().read();
                            simd<Half, 32> v = ub[kj].template select<32, 1>(32 * d).read();
                            ud[kj].template select<32, 1>(32 * d) = v * sh;
                        }
                    }
                }

                // O = Gamma R + A U, stored as BF16.
                {
                    simd<Half, 1024> amm = es::load_2d<Half, 16, 32, 2>(am_ptr, token_row_bytes - 1, chunk_head_rows - 1,
                                                                        token_row_bytes - 1, 0, chunk_head * kC);
                    #pragma unroll
                    for (int mt = 0; mt < kRowTiles; ++mt) {
                        simd<float, 128> o;
                        #pragma unroll
                        for (int rr = 0; rr < 8; ++rr) {
                            const float factor = go[8 * mt + rr];
                            o.template select<16, 1>(16 * rr) = r[mt].template select<16, 1>(16 * rr).read() * factor;
                        }
                        #pragma unroll
                        for (int kj = 0; kj < kTokenSteps; ++kj)
                            o = mma(o, ub[kj], amm.template select<128, 1>(512 * kj + 128 * mt));
                        simd<BF, 128> result = o;
                        es::store_2d<std::uint16_t, 16, 8>(output, v_row_bytes - 1, unsigned(tokens) - 1, v_row_bytes - 1,
                                                           hh * kKeys + 16 * g, c * kC + 8 * mt,
                                                           result.template bit_cast_view<std::uint16_t>().read());
                    }
                }

                // S <- Gamma_C S + U^T diag(Gamma_C / Gamma_j) K, four 8-key tiles (two state tiles) at a time. Each accumulator
                // starts from the decayed old state (two products with the scaled identity), receives the new keys, and is then
                // packed back into the FP16 state tiles with integer operations.
                {
                    simd<Half, 1024> next = es::load_2d<Half, 16, 32, 2>(kt_ptr, token_row_bytes - 1, kt_rows - 1, token_row_bytes - 1,
                                                                         0, (c * qk_heads + kh) * kKeys);
                    #pragma unroll
                    for (int m4 = 0; m4 < 4; ++m4) {
                        simd<Half, 1024> cur = next;
                        if (m4 + 1 < 4)
                            next = es::load_2d<Half, 16, 32, 2>(kt_ptr, token_row_bytes - 1, kt_rows - 1, token_row_bytes - 1, 0,
                                                                (c * qk_heads + kh) * kKeys + 32 * (m4 + 1));
                        simd<float, 128> cs[4];
                        #pragma unroll
                        for (int q4 = 0; q4 < 4; ++q4) cs[q4] = 0.0f;
                        #pragma unroll
                        for (int q4 = 0; q4 < 4; ++q4) cs[q4] = mma(cs[q4], sb[2 * m4 + (q4 >> 1)], ai_hi[q4 & 1]);
                        #pragma unroll
                        for (int q4 = 0; q4 < 4; ++q4) cs[q4] = mma(cs[q4], sb[2 * m4 + (q4 >> 1)], ai_lo[q4 & 1]);
                        #pragma unroll
                        for (int kj = 0; kj < kTokenSteps; ++kj)
                            #pragma unroll
                            for (int q4 = 0; q4 < 4; ++q4)
                                cs[q4] = mma(cs[q4], ud[kj], cur.template select<128, 1>(512 * kj + 128 * q4));
                        #pragma unroll
                        for (int t2 = 0; t2 < 2; ++t2) {
                            auto sw = sb[2 * m4 + t2].template bit_cast_view<std::uint32_t>();
                            #pragma unroll
                            for (int d = 0; d < 8; ++d) {
                                const int tile = 2 * t2 + d / 4;
                                const int p = d % 4;
                                simd<float, 16> row_e = cs[tile].template select<16, 1>(16 * (2 * p)).read();
                                simd<float, 16> row_o = cs[tile].template select<16, 1>(16 * (2 * p + 1)).read();
                                simd<Half, 32> he, ho;
                                he.template select<16, 2>(0) = row_e;
                                ho.template select<16, 2>(0) = row_o;
                                sw.template select<16, 1>(16 * d) = (ho.template bit_cast_view<std::uint32_t>().read() << 16) |
                                                                    (he.template bit_cast_view<std::uint32_t>().read() & 0xFFFFu);
                            }
                        }
                    }
                }
            }

            {
                auto* state32 = reinterpret_cast<std::uint32_t*>(state);
                simd<std::uint32_t, 16> row_bytes = (simd<std::uint32_t, 16>(0, 1) + std::uint32_t(hh * kKeys + 16 * g)) * std::uint32_t(kKeys * 4);
                #pragma unroll
                for (int m = 0; m < 16; ++m) {
                    simd<float, 128> f;
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        #pragma unroll
                        for (int e = 0; e < 2; ++e)
                            f.template select<16, 1>(16 * (2 * p + e)) =
                                sb[m / 2].template select<16, 2>(32 * (4 * (m % 2) + p) + e).read();
                    }
                    simd<std::uint32_t, 128> raw = f.template bit_cast_view<std::uint32_t>().read();
                    es::scatter<std::uint32_t, 128, 8>(state32 + 8 * m, row_bytes, raw);
                }
            }
        });
    });
}

}  // namespace


bool gated_delta_chunked_supported(const sycl::queue& queue, int tokens, int qk_heads, int value_heads, int key_width,
                                   int value_width) {
    static const bool disabled = std::getenv("SHIFTER_B70_NO_CHUNKED_GDN") != nullptr;
    if (disabled) return false;
    const auto device = queue.get_device();
    if (!device.is_gpu() || device.get_info<sycl::info::device::vendor_id>() != 0x8086) return false;
    return tokens >= 2 * kC && qk_heads > 0 && value_heads > 0 && value_heads % qk_heads == 0 && key_width == kKeys &&
           value_width == kKeys;
}

std::size_t gated_delta_chunked_scratch_bytes(int tokens, int qk_heads, int value_heads) {
    return make_layout(tokens, qk_heads, value_heads).total;
}

sycl::event gated_delta_chunked(sycl::queue& queue, const GatedDeltaChunkedInput& input, float* state,
                                std::uint16_t* output, void* scratch, const sycl::event& dependency) {
    if (!(input.qkv || (input.query && input.key && input.value)) || !input.log_decay || !input.beta || !state || !output || !scratch ||
        input.tokens <= 0 || input.qk_heads <= 0 || input.value_heads <= 0 || input.value_heads % input.qk_heads != 0)
        throw std::invalid_argument("Invalid chunked gated delta operands");
    const auto l = make_layout(input.tokens, input.qk_heads, input.value_heads);
    char* base = static_cast<char*>(scratch);
    sycl::event converted;
    if (input.qkv) {
        if (!input.history || !input.conv) throw std::invalid_argument("Invalid chunked gated delta convolution operands");
        converted = run_prepare_inputs(queue, input, l, base, dependency);
        submission().stage_events[0] = converted;
    } else {
        auto normalized = run_normalize(queue, input, l, base, dependency);
        converted = run_values(queue, input, l, base, normalized);
        submission().stage_events[0] = normalized;
    }
    auto prepared = run_prepare(queue, input, l, base, converted);
    auto walked = run_walk(queue, input, l, base, state, output, prepared);
    submission().stage_events[1] = converted; submission().stage_events[2] = prepared; submission().stage_events[3] = walked;
    return walked;
}

}  // namespace shifter_native::ops::sycl_backend
