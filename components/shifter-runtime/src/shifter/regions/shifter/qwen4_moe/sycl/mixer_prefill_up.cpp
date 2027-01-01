#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/mixer_prefill.h"

#include <sycl/ext/intel/esimd.hpp>

#include <cstdlib>
#include <stdexcept>

// Up projection of the prefill hyperconnection mixer on the matrix units, written with ESIMD so that every operand
// moves in large block messages and the epilogue (row scale, sigmoid gate, normalized stream, mean over the streams)
// stays in registers:
//
//   logit[t][s][c] = bf16(sum_k low_rank[t][k] * up[s * C + c][k] * row_scale[s][c])
//   output[t][c]   = bf16(mean_s bf16(bf16(sigmoid(logit)) * normalized[t][s][c]))
//
// The normalized stream is rebuilt from the residual and the per-row inverse RMS that the preparation kernel stored,
// which saves writing and reading it again. One thread owns 32 tokens by 16 channels of all four streams (sixteen
// 8 x 16 accumulators).

namespace shifter_native::models::qwen4_moe::sycl_backend {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using es::simd;
using es::simd_mask;
using BF = sycl::ext::oneapi::bfloat16;
using ops::sycl_backend::bf16_bits;

constexpr int kRank = 256;
constexpr int kStreams = 4;
constexpr int kTileTokens = 32;
constexpr int kTileChannels = 16;
constexpr int kGroupM = 4, kGroupC = 2;   // a work-group is 4 token blocks by 2 channel blocks: neighbours share cache lines
constexpr int kGroup = kGroupM * kGroupC;

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) simd<float, 128> bf16_floats(simd<std::uint16_t, 128> raw) {
    simd<std::uint32_t, 128> wide = raw;
    wide <<= 16;
    return wide.template bit_cast_view<float>().read();
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) simd<float, 128> bf16_round(simd<float, 128> value) {
    simd<BF, 128> narrow = value;
    return simd<float, 128>(narrow);
}

}  // namespace

sycl::event mixer_prefill_pack_up(sycl::queue& queue, const std::int8_t* codes, int channels, int width,
                                  std::uint16_t* packed, const sycl::event& dependency) {
    if (!codes || !packed || channels % kTileChannels || width != kRank) throw std::invalid_argument("Invalid fused mixer up packing");
    const std::size_t rows = std::size_t(channels) * kStreams;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        // One output dword (a k pair of one channel) per work item, in output order: the writes are contiguous (scattered
        // 16-bit writes ran at a few percent of the bandwidth, which mattered once the operand is built per call).
        auto* words = reinterpret_cast<std::uint32_t*>(packed);
        h.parallel_for(sycl::range<1>{rows * width / 2}, [=](sycl::id<1> index) {
            const std::size_t d = index[0];
            const std::size_t c = d % kTileChannels, t1 = d / kTileChannels;
            const std::size_t kp = t1 % 8, t2 = t1 / 8;
            const std::size_t stream = t2 % kStreams, tile = t2 / kStreams;
            const std::size_t channel = (tile / (kRank / 16)) * kTileChannels + c, k = (tile % (kRank / 16)) * 16 + kp * 2;
            const std::int8_t* from = codes + (stream * channels + channel) * width + k;
            words[d] = std::uint32_t(bf16_bits(float(from[0]))) | (std::uint32_t(bf16_bits(float(from[1]))) << 16);
        });
    });
}

sycl::event mixer_prefill_pack_up_rows(sycl::queue& queue, const void* rows, int bits, int channels, int width,
                                       std::uint16_t* packed, const sycl::event& dependency) {
    if (!rows || !packed || channels % kTileChannels || width != kRank || (bits != 9 && bits != 16))
        throw std::invalid_argument("Invalid fused mixer up packing");
    const auto* source = static_cast<const std::uint32_t*>(rows);
    const std::size_t row_words = std::size_t(width / 32) * bits;
    const std::size_t blocks = std::size_t(channels / kTileChannels) * kStreams * kTileChannels;       // (channel block, stream, channel)
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        auto* words = reinterpret_cast<std::uint32_t*>(packed);
        h.parallel_for(sycl::range<1>{blocks * width / 2}, [=](sycl::id<1> index) {
            const std::size_t d = index[0];
            const std::size_t c = d % kTileChannels, t1 = d / kTileChannels;
            const std::size_t kp = t1 % 8, t2 = t1 / 8;
            const std::size_t stream = t2 % kStreams, tile = t2 / kStreams;
            const std::size_t channel = (tile / (kRank / 16)) * kTileChannels + c, pair = (tile % (kRank / 16)) * 8 + kp;
            const std::uint32_t* from = source + (stream * channels + channel) * row_words;
            if (bits == 16) { words[d] = from[pair]; return; }
            const std::size_t bit = 18 * pair, at = bit >> 5, shift = bit & 31;                         // two fields of nine bits
            const std::uint32_t both = shift > 14 ? (from[at] >> shift) | (from[at + 1] << (32 - shift)) : from[at] >> shift;
            words[d] = std::uint32_t(bf16_bits(float(std::int32_t(both << 23) >> 23))) |
                       (std::uint32_t(bf16_bits(float(std::int32_t(both << 14) >> 23))) << 16);
        });
    });
}

sycl::event mixer_prefill_up_mix(sycl::queue& queue, const MixerPrefillUp& operands, int tokens, int tokens_padded,
                                 const sycl::event& dependency) {
    if (tokens <= 0 || tokens_padded < tokens || tokens_padded % kTileTokens || !operands.low_rank || !operands.packed ||
        !operands.residual || !operands.inverse || !operands.gain || !operands.output ||
        operands.channels % (kTileChannels * kGroupC) || operands.width != kRank)
        throw std::invalid_argument("Invalid fused mixer up projection");
    const MixerPrefillUp op = operands;
    // The epilogue used to round to BF16 after every elementwise step, as the reference does. It now keeps everything in fp32
    // and rounds only the stored result (fewer instructions, errors well below one BF16 ulp per step);
    // SHIFTER_B70_UP_EXACT=1 restores the stepwise rounding.
    static const bool exact_rounding = std::getenv("SHIFTER_B70_UP_EXACT") != nullptr;
    const bool exact = exact_rounding;
    // Work groups run in order of increasing id. Channel groups vary fastest by default, so the groups running at the same time
    // stream consecutive stretches of the residual (DRAM friendly); SHIFTER_B70_UP_TOKEN_FIRST=1 varies the token groups first.
    static const bool token_first_env = std::getenv("SHIFTER_B70_UP_TOKEN_FIRST") != nullptr;
    const bool token_first = token_first_env;
    const int channels = op.channels, rows = channels * kStreams;
    const int token_blocks = tokens_padded / kTileTokens, channel_blocks = channels / kTileChannels;
    const int group_count = (token_blocks + kGroupM - 1) / kGroupM, channel_groups = channel_blocks / kGroupC;
    const std::size_t threads = std::size_t(group_count) * kGroup * channel_groups;
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        handler.parallel_for(
            sycl::nd_range<1>{threads, kGroup},
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                const int wg = int(item.get_group_linear_id()), within = int(item.get_local_linear_id());
                const int mb = (token_first ? wg % group_count : wg / channel_groups) * kGroupM + (within % kGroupM);
                const int cb = (token_first ? wg / group_count : wg % channel_groups) * kGroupC + within / kGroupM;
                if (mb >= token_blocks) return;
                const int m0 = mb * kTileTokens, c0 = cb * kTileChannels;
                // Operands are stored tile-major (see mixer_prefill_activate and mixer_prefill_pack_up): per reduction step of 16
                // the thread reads 1 KB of activations (32 tokens x 16) and 2 KB of weights (4 streams x 16 channels x 16), each a
                // contiguous run, so every cache line is touched once.
                const std::uint32_t* a_tile = reinterpret_cast<const std::uint32_t*>(op.low_rank) + std::size_t(mb) * (kRank / 16) * 256;
                const std::uint32_t* b_tile = reinterpret_cast<const std::uint32_t*>(op.packed) + std::size_t(cb) * (kRank / 16) * 512;
                simd<float, 128> acc[4][kStreams];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int s = 0; s < kStreams; ++s) acc[i][s] = 0.0f;

                simd<std::uint32_t, 256> a = es::block_load<std::uint32_t, 256>(a_tile);
                simd<std::uint32_t, 512> b = es::block_load<std::uint32_t, 512>(b_tile);
                #pragma unroll 1
                for (int step = 0; step < kRank / 16; ++step) {
                    const int next = step + 1 < kRank / 16 ? step + 1 : step;
                    simd<std::uint32_t, 256> na = es::block_load<std::uint32_t, 256>(a_tile + next * 256);
                    simd<std::uint32_t, 512> nb = es::block_load<std::uint32_t, 512>(b_tile + next * 512);
                    // One 8 x 16 tile of the epilogue's residual per step (sixteen steps, sixteen tiles): the epilogue's loads then
                    // hit the cache. Spread over the loop this is 10% faster than loading the tiles after it; issued together at the
                    // start (or several per step) it is slower, because a prefetch message stalls its thread until the memory system
                    // accepts it and a burst delays the operand loads.
                    {
                        const int tile = step & 15;
                        es::prefetch_2d<std::uint16_t, 16, 8, 1>(op.residual, unsigned(rows) * 2 - 1, unsigned(tokens) - 1, unsigned(rows) * 2 - 1,
                                                                (tile & 3) * channels + c0, m0 + 8 * (tile / 4),
                                                                es::properties{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>});
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        simd<BF, 128> a_block = a.template select<64, 1>(64 * i).template bit_cast_view<BF>().read();
                        #pragma unroll
                        for (int s = 0; s < kStreams; ++s)
                            acc[i][s] = xmx::dpas<8, 8, float, float, BF, BF>(
                                acc[i][s], b.template select<128, 1>(128 * s).template bit_cast_view<BF>().read(), a_block);
                    }
                    a = na;
                    b = nb;
                }

                // Epilogue: four streams of an 8 x 16 tile at a time.
                simd<float, 128> row_scale[kStreams], one_plus_gain[kStreams];
                simd<float, 128> row_scale_l2[kStreams];   // -log2(e) * row scale: exp(-logit) = exp2(acc * this)
                #pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    simd<float, 16> scale = 1.0f;
                    if (op.scales) {
                        simd<std::uint16_t, 16> raw = es::block_load<std::uint16_t, 16>(op.scales + std::size_t(s) * channels + c0);
                        simd<std::uint32_t, 16> wide = raw;
                        wide <<= 16;
                        scale = wide.template bit_cast_view<float>().read();
                    }
                    simd<float, 16> gain = 1.0f + es::block_load<float, 16>(op.gain + std::size_t(s) * channels + c0);
                    row_scale[s] = scale.template replicate<8>();
                    row_scale_l2[s] = (scale * -1.4426950408889634f).template replicate<8>();
                    one_plus_gain[s] = gain.template replicate<8>();
                }
                const auto load_residual = [&](int i, int s) SYCL_ESIMD_FUNCTION {
                    return es::load_2d<std::uint16_t, 16, 8, 1>(op.residual, unsigned(rows) * 2 - 1, unsigned(tokens) - 1,
                                                                unsigned(rows) * 2 - 1, s * channels + c0, m0 + 8 * i);
                };
                // Inverse RMS of the 32 tokens x 4 streams (the buffer holds the padded token count).
                simd<float, 128> inverse_rows = es::block_load<float, 128>(op.inverse + std::size_t(m0) * kStreams);
                simd<std::uint16_t, 128> residual_now[kStreams], residual_next[kStreams];
                #pragma unroll
                for (int s = 0; s < kStreams; ++s) residual_now[s] = load_residual(0, s);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i + 1 < 4) {
                        #pragma unroll
                        for (int s = 0; s < kStreams; ++s) residual_next[s] = load_residual(i + 1, s);
                    }
                    simd<float, 128> mixed = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < kStreams; ++s) {
                        simd<float, 8> inverse8 = inverse_rows.template select<8, 4>(32 * i + s);
                        simd<float, 128> inverse = inverse8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                        if (exact) {
                            simd<float, 128> normalized = bf16_round(bf16_floats(residual_now[s]) * inverse * one_plus_gain[s]);
                            simd<float, 128> logit = bf16_round(acc[i][s] * row_scale[s]);
                            simd<float, 128> gate = bf16_round(es::inv(1.0f + es::exp(-logit)));
                            mixed += bf16_round(gate * normalized);
                        } else {
                            simd<float, 128> gate = es::inv(1.0f + es::exp2(acc[i][s] * row_scale_l2[s]));
                            mixed += gate * (bf16_floats(residual_now[s]) * inverse * one_plus_gain[s]);
                        }
                    }
                    simd<BF, 128> result = mixed * 0.25f;
                    es::store_2d<std::uint16_t, 16, 8>(op.output, unsigned(channels) * 2 - 1, unsigned(tokens) - 1,
                                                       unsigned(channels) * 2 - 1, c0, m0 + 8 * i,
                                                       result.template bit_cast_view<std::uint16_t>().read());
                    if (i + 1 < 4) {
                        #pragma unroll
                        for (int s = 0; s < kStreams; ++s) residual_now[s] = residual_next[s];
                    }
                }
            });
    });
}

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
