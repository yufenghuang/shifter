#include "shifter/regions/shifter/qwen4_moe/sycl/attention_sparse_xmx.h"

#include "shifter/kernels/sycl/common/dependency.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace shifter_native::models::qwen4_moe::sycl_backend {

namespace {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using es::simd;
using es::simd_mask;
using BF = sycl::ext::oneapi::bfloat16;
using PV = sycl::half;                // the value product runs in FP16: INT8 -> FP16 is a native conversion and has more bits than BF16
constexpr float kPvScale = 1024.0f;   // the weights carry the value scale; scaled up to stay clear of the FP16 subnormals

constexpr int kWidth = 256;     // head width
constexpr int kGroup = 8;       // query heads per kv head
constexpr int kTile = 16;       // positions per DPAS tile
constexpr int kTiles = 4;       // tiles per iteration of the shortlist walk
constexpr int kIteration = kTile * kTiles;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kNegative = -1.0e30f;
constexpr int kDefaultTokenTile = 4;   // rows (tokens) of one kv head per work-group

struct SparseParams {
    const std::int8_t* codes;
    const float* scales;
    const int* peaks;
    const float* residuals;
    const std::int8_t* key;
    const std::int8_t* key_pair;
    const std::int8_t* value;
    const sycl::half* key_scale;
    const sycl::half* value_scale;
    const int* selected;
    const std::uint16_t* gate;
    std::uint16_t* output;
    int stride, frontier, kv_heads, query_heads, capacity, rows;
    int gate_pitch;                  // elements between the gate rows of consecutive (token, head) pairs
    int row_bytes;                   // bytes between the code rows of consecutive (position, head) pairs
    int value_offset;                // of the value codes from `value`, whose address is that of a cache line
    int blocks;                      // the selected rows list block numbers (four positions each) instead of positions
};

// Butterfly between lane n and n + S inside every group of 2 S lanes of a [8 heads][16 channels] vector.
template <int S>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) void lane_stage(simd<float, 128>& z) {
    constexpr int rows = 128 / (2 * S);
    auto view = z.template bit_cast_view<float, rows, 2 * S>();
    simd<float, rows * S> lo = view.template select<rows, 1, S, 1>(0, 0);
    simd<float, rows * S> hi = view.template select<rows, 1, S, 1>(0, S);
    view.template select<rows, 1, S, 1>(0, 0) = lo + hi;
    view.template select<rows, 1, S, 1>(0, S) = lo - hi;
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) float max16(simd<float, 16> v) {
    simd<float, 8> a = es::max<float, 8>(v.template select<8, 1>(0).read(), v.template select<8, 1>(8).read());
    simd<float, 4> b = es::max<float, 4>(a.template select<4, 1>(0).read(), a.template select<4, 1>(4).read());
    simd<float, 2> c = es::max<float, 2>(b.template select<2, 1>(0).read(), b.template select<2, 1>(2).read());
    const float c0 = c[0], c1 = c[1];
    return c0 > c1 ? c0 : c1;
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) float sum16(simd<float, 16> v) {
    simd<float, 8> a = v.template select<8, 1>(0) + v.template select<8, 1>(8);
    simd<float, 4> b = a.template select<4, 1>(0) + a.template select<4, 1>(4);
    simd<float, 2> c = b.template select<2, 1>(0) + b.template select<2, 1>(2);
    return c[0] + c[1];
}

template<int TT, bool PAIRED, bool OWNER>
sycl::event run_sparse(sycl::queue& queue, const SparseParams& p, int tokens, const sycl::event& kv_ready,
                       const sycl::event& query_ready);

}  // namespace

bool attend_sparse_xmx_supported(const sycl::queue& queue, const AttentionWindow& input) {
    static const bool disabled = std::getenv("SHIFTER_B70_NO_XMX_SPARSE") != nullptr;
    if (disabled) return false;
    const auto device = queue.get_device();
    if (!device.is_gpu() || device.get_info<sycl::info::device::vendor_id>() != 0x8086) return false;
    return input.selected && input.selected_stride > 0 && input.selected_stride % (input.selected_blocks ? 16 : 4) == 0 &&
           input.head_width == kWidth && input.kv_heads > 0 && input.query_heads == kGroup * input.kv_heads &&
           input.tokens >= 16;
}

bool attend_sparse_xmx_blocks_supported(const sycl::queue& queue, int tokens, int query_heads, int kv_heads, int head_width,
                                        int block_stride) {
    AttentionWindow probe{};
    static const int placeholder = 0;
    probe.selected = &placeholder;
    probe.tokens = tokens;
    probe.selected_stride = block_stride;
    probe.query_heads = query_heads;
    probe.kv_heads = kv_heads;
    probe.head_width = head_width;
    probe.selected_blocks = true;
    return attend_sparse_xmx_supported(queue, probe);
}

sycl::event attend_sparse_xmx(sycl::queue& queue, AttentionWindow input,
    shifter_native::ops::sycl_backend::ProtectedVectorKv cache, ProtectedAttentionQuery query,
    std::uint16_t* output, const sycl::event& dependency) {
    if (!attend_sparse_xmx_supported(queue, input) || !input.query || !input.key || !input.value || !input.gate ||
        !output || !query.codes || !query.scales || !query.peak_indices || !query.residuals)
        throw std::invalid_argument("Invalid sparse protected attention window");
    auto kv_ready = ops::sycl_backend::append_protected_vector_kv(queue, input.key, input.value, input.tokens,
        input.kv_heads, input.frontier, cache, dependency);
    auto query_ready = ops::sycl_backend::prepare_protected_vector_query(queue, input.query,
        input.tokens * input.query_heads, query.codes, query.scales, query.peak_indices, query.residuals, dependency);
    const SparseParams p{query.codes, query.scales, query.peak_indices, query.residuals, cache.key_row(0), cache.key_pair,
        cache.rows ? cache.rows : cache.value,
        cache.key_scale, cache.value_scale, input.selected, input.gate, output, input.selected_stride, input.frontier,
        input.kv_heads, input.query_heads, cache.capacity, input.tokens * input.query_heads,
        input.gate_pitch ? input.gate_pitch : kWidth,
        cache.rows ? int(cache.owner_row) : kWidth, cache.rows ? kWidth : 0, input.selected_blocks ? 1 : 0};
    // Adjacent rows select mostly the same blocks: a work-group of `tile` rows of one kv head (two threads each) runs on one
    // Xe core, so the key and value lines one row pulls into L1 serve its neighbours too.
    static const int tile = [] {
        const char* value = std::getenv("SHIFTER_B70_SPARSE_TILE");
        const int requested = value ? std::atoi(value) : kDefaultTokenTile;
        return requested == 1 || requested == 2 || requested == 4 || requested == 8 ? requested : kDefaultTokenTile;
    }();
    const auto run = [&]<int TT>() {
        const bool paired = cache.key_pair != nullptr, owner = cache.rows != nullptr;
        return paired ? owner ? run_sparse<TT, true, true>(queue, p, input.tokens, kv_ready, query_ready)
                              : run_sparse<TT, true, false>(queue, p, input.tokens, kv_ready, query_ready)
                      : owner ? run_sparse<TT, false, true>(queue, p, input.tokens, kv_ready, query_ready)
                              : run_sparse<TT, false, false>(queue, p, input.tokens, kv_ready, query_ready);
    };
    switch (tile) {
        case 1: return run.template operator()<1>();
        case 2: return run.template operator()<2>();
        case 8: return run.template operator()<8>();
        default: return run.template operator()<4>();
    }
}

namespace {

template<int TT, bool PAIRED, bool OWNER>
sycl::event run_sparse(sycl::queue& queue, const SparseParams& p, int tokens, const sycl::event& kv_ready,
                       const sycl::event& query_ready) {
    // One kv head after the other: the rows that run at the same time then read the keys and values of one head, twice as many
    // neighbours share them in the cache, and a deep window takes 30% less time than with the heads in turns.
    const std::size_t tiles = std::size_t(tokens + TT - 1) / TT, heads = p.kv_heads;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, kv_ready);
        shifter_native::ops::sycl_backend::depends(h, query_ready);
        h.parallel_for(sycl::nd_range<2>{{heads, tiles * 2 * TT}, {1, 2 * TT}},
            sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
            [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
            es::slm_init<TT * 2 * 8 * 128 * sizeof(float)>();
            const int lid = int(item.get_local_id(1));
            const int half = lid & 1, row_in_tile = lid >> 1;
            const int tile_index = int(item.get_group(1)), kvh = int(item.get_group(0));
            int token = tile_index * TT + row_in_tile;
            const bool live = token < tokens;
            if (!live) token = tokens - 1;      // keeps every thread of the group at the barrier; its result is not stored
            const int row0 = token * p.query_heads + kvh * kGroup;
            const int visible = p.frontier + token + 1;
            const int* sel = p.selected + std::size_t(token) * p.stride;
            const auto* key32 = reinterpret_cast<const std::uint32_t*>(PAIRED ? p.key_pair : p.key);
            const auto* key_scale16 = reinterpret_cast<const std::uint16_t*>(p.key_scale);
            const auto* value_scale16 = reinterpret_cast<const std::uint16_t*>(p.value_scale);
            const std::int8_t* value_surface = OWNER ? p.value : p.value + kvh * kWidth;

            // Query A tiles (8 heads x 32 channels per k step). The peak channel of every head is handled exactly: its query
            // residual is multiplied with the key value at that channel, which is read out of the gathered key tile (dword
            // offset and byte shift of the channel, per head).
            simd<std::int8_t, 256> aq[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                aq[k] = es::load_2d<std::int8_t, 32, 8, 1>(p.codes, kWidth - 1, p.rows - 1, kWidth - 1, 32 * k, row0);
            simd<int, 8> peak_dword, peak_shift;
            {
                const simd<int, 8> peaks = es::block_load<int, 8>(p.peaks + row0);
                peak_dword = (peaks >> 2) * 16;
                peak_shift = 24 - 8 * (peaks & 3);
            }
            simd<float, 8> qs = es::block_load<float, 8>(p.scales + row0);
            simd<float, 8> qr = es::block_load<float, 8>(p.residuals + row0);
            qs *= kLog2e / 16.0f;
            qr *= kLog2e / 16.0f;

            simd<float, 8> running = kNegative;
            // Codes lie in -127..127, so this never holds: a row without a tile to score must not end with its query loads outstanding.
            simd<std::int8_t, 8> lead;
            #pragma unroll
            for (int k = 0; k < 8; ++k) lead.template select<1, 1>(k) = aq[k].template select<1, 1>(0).read();
            running.merge(simd<float, 8>(0.0f), lead == std::int8_t(-128));
            simd<float, 128> denominators = 0.0f;
            simd<float, 128> acc[8];       // [part][block of 32 channels][parity]: channel 128 half + 64 part + 32 block + 2 lane + parity
            #pragma unroll
            for (int g = 0; g < 8; ++g) acc[g] = 0.0f;
            simd<float, 128> wsum = 0.0f;  // sum of the (fp16-rounded) weights per head: removes the 1152 offset of the converted values
            simd<std::uint32_t, 128> ones32(0x3C003C00u);
            const simd<PV, 256> ones = ones32.template bit_cast_view<PV>().read();
            simd<std::uint32_t, 32> kMask(0x00FF00FFu), kXor(0x64806480u);
            namespace ex = sycl::ext::intel::experimental::esimd;
            ex::config_2d_mem_access<std::uint16_t, 16, 4, 2> vload[2];
            // The owner's rows: a 2D load wants its base on a cache line and a pitch of a multiple of 16 bytes. Two positions of two
            // 516-byte rows are (one is not), so the even and the odd positions are read as two surfaces, joined below.
            ex::config_2d_mem_access<std::uint16_t, 16, 2, 2> oload[2][2];
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                if constexpr (OWNER) {
                    const int position_bytes = p.kv_heads * p.row_bytes;
                    #pragma unroll
                    for (int odd = 0; odd < 2; ++odd)
                        oload[part][odd] = ex::config_2d_mem_access<std::uint16_t, 16, 2, 2>(reinterpret_cast<const std::uint16_t*>(value_surface),
                            2 * position_bytes - 1, (p.capacity + 1) / 2 - 1, 2 * position_bytes - 1,
                            (odd * position_bytes + kvh * p.row_bytes + p.value_offset) / 2 + 64 * half + 32 * part, 0);
                } else {
                    vload[part] = ex::config_2d_mem_access<std::uint16_t, 16, 4, 2>(reinterpret_cast<const std::uint16_t*>(value_surface),
                        kWidth - 1, p.capacity - 1, p.kv_heads * kWidth - 1, 64 * half + 32 * part, 0);
                }
            }
            const simd<std::uint32_t, kIteration> entry_bytes(0, 4);

            // The two threads of a row share the QK work: thread `half` computes the scores of the tiles 2 tt + half of every
            // iteration and exchanges them through SLM ([buffer][tile][8 heads x 16 positions]).
            const int exchange = row_in_tile * (8 * 128 * 4);
            // Every thread of the work-group runs the same number of iterations (the barrier below): the rows of the group list at
            // most as many positions as the last of them sees (plus the rest of its 4-block).
            const int last_token = std::min((tile_index + 1) * TT, tokens) - 1;
            const int row_positions = p.blocks ? 4 * p.stride : p.stride;      // positions a row can list
            const int listed = std::min(row_positions, p.frontier + last_token + 1 + 3);
            const int walk_end = (listed + kIteration - 1) / kIteration * kIteration;
            const simd<int, kIteration> in_block = simd<int, kIteration>(0, 1) & 3;
            int buffer = 0;
            for (int base = 0; base < walk_end; base += kIteration, buffer ^= 1) {
                simd<int, kIteration> pos;
                if (p.blocks) {
                    // Sixteen block numbers (a 64-byte row segment; strides are multiples of 16) make the 64 positions of the iteration.
                    const simd<int, 16> ids = es::block_load<int, 16>(sel + base / 4);
                    pos = simd<int, kIteration>(ids.template replicate_vs_w_hs<16, 1, 4, 0>(0)) * 4 + in_block;
                    pos.merge(simd<int, kIteration>(-1), pos >= visible);   // the unfinished last block: no scales exist yet for these rows
                } else {
                    simd_mask<kIteration> in_row = (simd<int, kIteration>(base, 1) < p.stride);
                    pos = es::gather<int, kIteration>(sel + base, entry_bytes, in_row, simd<int, kIteration>(-1));
                }
                #pragma unroll
                for (int tt = 0; tt < 2; ++tt) {
                    const int tq = 2 * tt + half;
                    simd<int, 16> pt = pos.template select<16, 1>(kTile * tq);
                    if (pt[0] < 0) continue;
                    simd_mask<16> valid = (pt >= 0) & (pt < visible);
                    simd<int, 16> pc = pt;
                    pc.merge(simd<int, 16>(0), !valid);
                    simd<std::uint32_t, 16> row_index = simd<std::uint32_t, 16>(pc) * p.kv_heads + kvh;
                    simd<std::uint32_t, 16> offs;
                    if constexpr (PAIRED) {
                        simd<std::uint32_t, 16> pcu = simd<std::uint32_t, 16>(pc);
                        offs = ((pcu >> 1) * p.kv_heads + kvh) * 512u + (pcu & 1u) * 32u;
                    } else {
                        offs = row_index * p.row_bytes;
                    }
                    constexpr int kChunk = PAIRED ? 16 : 8;     // dwords between the 32-channel chunks of a row (pair layout: 64-byte lines)
                    simd<std::int32_t, 128> c0 = 0;
                    simd<std::uint32_t, 1024> kt;      // the key rows of the 16 positions: [32 dwords of 4 channels][16 positions] per 32 channels
                    #pragma unroll
                    for (int ks2 = 0; ks2 < 8; ++ks2) kt.template select<128, 1>(128 * ks2) = es::gather<std::uint32_t, 128, 8>(key32 + kChunk * ks2, offs);
                    #pragma unroll
                    for (int ks2 = 0; ks2 < 8; ++ks2) {
                        simd<std::uint32_t, 128> b = kt.template select<128, 1>(128 * ks2);
                        simd<std::int8_t, 512> bb = b.template bit_cast_view<std::int8_t>().read();
                        c0 = xmx::dpas<8, 8, std::int32_t, std::int32_t, std::int8_t, std::int8_t>(c0, bb, aq[ks2]);
                    }
                    simd<std::int32_t, 128> c1;       // key value at the peak channel of each head, per position
                    #pragma unroll
                    for (int h = 0; h < kGroup; ++h) {
                        const simd<std::uint32_t, 16> dw = kt.template select<16, 1>(peak_dword[h]);
                        simd<std::int32_t, 16> peak_value = simd<std::int32_t, 16>(dw << std::uint32_t(peak_shift[h]));
                        peak_value >>= 24;
                        c1.template select<16, 1>(16 * h) = peak_value;
                    }
                    simd<std::uint16_t, 16> ksr = es::gather<std::uint16_t, 16>(key_scale16, row_index * 2);
                    simd<float, 16> ks = es::convert<float>(ksr.template bit_cast_view<sycl::half>().read());
                    simd<float, 16> bias = 0.0f;
                    bias.merge(simd<float, 16>(-std::numeric_limits<float>::infinity()), !valid);
                    simd<float, 128> sc;
                    #pragma unroll
                    for (int h = 0; h < kGroup; ++h) {
                        simd<float, 16> a = es::convert<float>(c0.template select<16, 1>(16 * h).read());
                        simd<float, 16> r = es::convert<float>(c1.template select<16, 1>(16 * h).read());
                        const float qsh = qs[h], qrh = qr[h];
                        sc.template select<16, 1>(16 * h) = (qsh * a + qrh * r) * ks + bias;
                    }
                    es::slm_block_store<float, 128>(exchange + ((buffer * 4 + tq) * 128) * sizeof(float), sc);
                }
                es::barrier();
                simd<float, 128> scores[kTiles];
                simd<float, 16> value_scales[kTiles];
                simd<float, 8> tile_max = kNegative;
                simd<float, 128> mx = kNegative;
                #pragma unroll
                for (int t = 0; t < kTiles; ++t) {
                    scores[t] = kNegative;
                    value_scales[t] = 0.0f;
                    if (pos[kTile * t] < 0) continue;
                    scores[t] = es::slm_block_load<float, 128>(exchange + ((buffer * 4 + t) * 128) * sizeof(float));
                    simd<int, 16> pt = pos.template select<16, 1>(kTile * t);
                    simd<int, 16> pc = es::max(pt, simd<int, 16>(0));
                    simd<std::uint32_t, 16> row_index = simd<std::uint32_t, 16>(pc) * p.kv_heads + kvh;
                    simd<std::uint16_t, 16> vsr = es::gather<std::uint16_t, 16>(value_scale16, row_index * 2);
                    value_scales[t] = es::convert<float>(vsr.template bit_cast_view<sycl::half>().read());
                    mx = es::max(mx, scores[t]);
                }
                #pragma unroll
                for (int h = 0; h < kGroup; ++h) tile_max[h] = max16(mx.template select<16, 1>(16 * h));
                simd<float, 8> next = es::max(running, tile_max);
                simd<float, 8> alpha = es::exp2(running - next);
                running = next;
                if ((alpha < 1.0f).any()) {
                    #pragma unroll
                    for (int h = 0; h < kGroup; ++h) {
                        const float a = alpha[h];
                        denominators.template select<16, 1>(16 * h) *= a;
                        wsum.template select<16, 1>(16 * h) *= a;
                        #pragma unroll
                        for (int g = 0; g < 8; ++g) acc[g].template select<16, 1>(16 * h) *= a;
                    }
                }
                #pragma unroll
                for (int t = 0; t < kTiles; ++t) {
                    if (pos[kTile * t] < 0) continue;
                    simd<float, 128> weights;
                    #pragma unroll
                    for (int h = 0; h < kGroup; ++h) {
                        const float peak = next[h];
                        simd<float, 16> w = es::exp2(scores[t].template select<16, 1>(16 * h) - peak);
                        denominators.template select<16, 1>(16 * h) += w;
                        weights.template select<16, 1>(16 * h) = w * (value_scales[t] * kPvScale);
                    }
                    simd<PV, 128> a_tile = weights;
                    wsum = xmx::dpas<8, 8, float, float, PV, PV>(wsum, ones, a_tile);
                    #pragma unroll
                    for (int part = 0; part < 2; ++part) {
                        simd<std::uint16_t, 128> vraw[4];
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            int pb = pos[kTile * t + 4 * q];
                            pb = pb < 0 ? 0 : pb;
                            if constexpr (OWNER) {   // a quad starts at a multiple of four
                                oload[part][0].set_y(pb >> 1);
                                oload[part][1].set_y(pb >> 1);
                                simd<std::uint16_t, 64> even = ex::lsc_load_2d<std::uint16_t, 16, 2, 2>(oload[part][0]);
                                simd<std::uint16_t, 64> odd = ex::lsc_load_2d<std::uint16_t, 16, 2, 2>(oload[part][1]);
                                vraw[q].template select<64, 2>(0) = even;
                                vraw[q].template select<64, 2>(1) = odd;
                            } else {
                                vload[part].set_y(pb);
                                vraw[q] = ex::lsc_load_2d<std::uint16_t, 16, 4, 2, false, true>(vload[part]);
                            }
                        }
                        // vraw[q]: 4 positions x 64 channels as [block of 32 channels][position pair][16 dwords]; dword n holds the bytes
                        // (channel 2n, channel 2n+1) of the even position and of the odd position of the pair. The even/odd channel bytes
                        // become fp16 1024 + 128 + v (v = code) through the offset-binary trick: ((x & 0x00FF00FF) ^ 0x64806480).
                        #pragma unroll
                        for (int b = 0; b < 2; ++b) {
                            simd<std::uint32_t, 128> be, bo;
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                simd<std::uint32_t, 32> x = vraw[q].template bit_cast_view<std::uint32_t>().template select<32, 1>(32 * b);
                                be.template select<32, 1>(32 * q) = es::bfn<es::bfn_t::x & es::bfn_t::y ^ es::bfn_t::z>(x, kMask, kXor);
                                simd<std::uint32_t, 32> xs = x >> 8;
                                bo.template select<32, 1>(32 * q) = es::bfn<es::bfn_t::x & es::bfn_t::y ^ es::bfn_t::z>(xs, kMask, kXor);
                            }
                            acc[4 * part + 2 * b] = xmx::dpas<8, 8, float, float, PV, PV>(acc[4 * part + 2 * b],
                                be.template bit_cast_view<PV>().read(), a_tile);
                            acc[4 * part + 2 * b + 1] = xmx::dpas<8, 8, float, float, PV, PV>(acc[4 * part + 2 * b + 1],
                                bo.template bit_cast_view<PV>().read(), a_tile);
                        }
                    }

                }
            }

            es::barrier();     // the exchange area is reused by the epilogue
            // Normalize, combine the two channel halves, inverse H256, gate.
            simd<float, 8> inverse = 0.0f;
            #pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                const float total = sum16(denominators.template select<16, 1>(16 * h));
                inverse[h] = total > 0.0f ? (1.0f / kPvScale) / total : 0.0f;
            }
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                acc[g] -= wsum * 1152.0f;
                #pragma unroll
                for (int h = 0; h < kGroup; ++h) {
                    const float iv = inverse[h];
                    acc[g].template select<16, 1>(16 * h) *= iv;
                }
                es::slm_block_store<float, 128>(((row_in_tile * 2 + half) * 8 + g) * 128 * sizeof(float), acc[g]);
            }
            es::barrier();
            simd<float, 128> z[8];
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                simd<float, 128> other = es::slm_block_load<float, 128>(((row_in_tile * 2 + (half ^ 1)) * 8 + g) * 128 * sizeof(float));  // xor: the compiler folds (1 - half) into the wrong immediate
                z[g] = half == 0 ? acc[g] + other : other - acc[g];
            }
            #pragma unroll
            for (int s = 1; s < 8; s *= 2)
                #pragma unroll
                for (int g = 0; g < 8; ++g)
                    if (!(g & s)) {
                        simd<float, 128> lo = z[g], hi = z[g | s];
                        z[g] = lo + hi;
                        z[g | s] = lo - hi;
                    }
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                lane_stage<1>(z[g]);
                lane_stage<2>(z[g]);
                lane_stage<4>(z[g]);
                lane_stage<8>(z[g]);
                z[g] *= 0.0625f;
            }
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {        // blk = 2 part + b: 32 channels, even and odd channels interleaved
                simd<float, 256> att;
                auto av = att.template bit_cast_view<float, 8, 32>();
                av.template select<8, 1, 16, 2>(0, 0) = z[2 * blk].template bit_cast_view<float, 8, 16>();
                av.template select<8, 1, 16, 2>(0, 1) = z[2 * blk + 1].template bit_cast_view<float, 8, 16>();
                simd<std::uint16_t, 256> graw = es::load_2d<std::uint16_t, 32, 8, 1>(
                    p.gate, 2 * kWidth - 1, p.rows - 1, 2 * p.gate_pitch - 1, 128 * half + 32 * blk, row0);
                simd<std::uint32_t, 256> wide = graw;
                wide <<= 16;
                simd<float, 256> gate = wide.template bit_cast_view<float>().read();
                simd<float, 256> sigmoid = es::inv(1.0f + es::exp2(gate * -kLog2e));
                simd<BF, 256> attended = att;
                simd<BF, 256> gated = sigmoid;
                simd<float, 256> product = simd<float, 256>(attended) * simd<float, 256>(gated);
                simd<BF, 256> result = product;
                if (live)
                    es::store_2d<std::uint16_t, 32, 8>(p.output, 2 * kWidth - 1, p.rows - 1, 2 * kWidth - 1,
                        128 * half + 32 * blk, row0, result.template bit_cast_view<std::uint16_t>().read());
            }
        });
    });
}

}  // namespace

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
