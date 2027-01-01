#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/esimd_rotation.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/mixer_prefill.h"

#include <sycl/ext/intel/esimd.hpp>

#include <cstdint>
#include <limits>
#include <stdexcept>

// Preparation of the prefill hyperconnection mixer (see mixer_prefill.h) written with ESIMD.
//
// One work-group of four hardware threads owns one token and every thread owns one 2,048-channel stream of it. A thread
// keeps its stream's BF16 row in registers, so every elementwise step is a full-width vector instruction and the
// 512-point Walsh-Hadamard rotation is nine passes of vector adds and subtracts (even/odd lanes in, low/high halves
// out) instead of sub-group shuffles. The four threads exchange only a handful of scalars through local memory: the
// energy of the rotated row, the four control sums, and the largest rotated magnitude. When no rotated element
// exceeds the outlier threshold (every row of the real model) a single barrier is enough; otherwise the threshold
// is doubled until at most `slots` outliers remain, exactly as the reference implementation does.

namespace shifter_native::models::qwen4_moe::sycl_backend {
namespace {

using namespace ops::sycl_backend::esimd_rows;
using ops::sycl_backend::bf16_bits;
using ops::sycl_backend::bf16_value;

constexpr int kStreams = 4, kStreamWidth = 2048, kFull = 8192, kChunks = kStreamWidth / kChunk;
constexpr int kSlots = ops::sycl_backend::protected_a8_correction_slots;

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) float max_of16(simd<float, 16> e) {
    simd<float, 8> f = es::max(e.template select<8, 1>(0).read(), e.template select<8, 1>(8).read());
    simd<float, 4> g = es::max(f.template select<4, 1>(0).read(), f.template select<4, 1>(4).read());
    simd<float, 2> h = es::max(g.template select<2, 1>(0).read(), g.template select<2, 1>(2).read());
    return h[0] > h[1] ? h[0] : h[1];
}

enum class Rows { SQ8, SQ9, BF16 };      // the banks' rows: INT8 activations, rotated BF16 activations, plain BF16 activations

template<Rows ROWS>
sycl::event launch_prepare(sycl::queue& queue, const MixerPrefillPrepare& operands, int tokens, const sycl::event& dependency) {
    const auto& q = operands.quantized;
    const MixerPrefillPrepare op = operands;
    const bool inject = op.inject_value != nullptr;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{std::size_t(tokens) * kStreams, kStreams}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            // Local memory: one 64-byte slot per thread. Floats: [0] energy, [1..4] control sums, [5] largest magnitude;
            // the outlier loop reuses [6] (count, as float) and [7] (largest magnitude below the threshold).
            es::slm_init<kStreams * 64>();
            const int stream = int(item.get_local_linear_id());
            const std::size_t token = item.get_group_linear_id();
            const std::size_t col0 = std::size_t(stream) * kStreamWidth;
            const std::size_t base = token * kFull + col0;

            // ---- 1. residual (with the injected update), squares ------------------------------------------------------
            simd<std::uint16_t, kChunk> row[kChunks];
            #pragma unroll
            for (int c = 0; c < kChunks; ++c) row[c] = es::block_load<std::uint16_t, kChunk>(op.residual + base + c * kChunk);
            simd<float, kChunk> squares = 0.0f;
            if (inject) {
                const float gate_input = bf16_value(op.inject_gates[token * 4 + stream]);
                simd<float, 8> gate_in = gate_input / 4;
                simd<float, 8> gate_r = round_bf16(gate_in);
                simd<float, 8> sig = es::inv(1.0f + es::exp(-gate_r));
                const float inject_gain = 2.0f * round_bf16(sig)[0];
                #pragma unroll
                for (int c = 0; c < kChunks; ++c) {
                    const simd<std::uint16_t, kChunk> raw_update =
                        es::block_load<std::uint16_t, kChunk>(op.inject_value + token * kStreamWidth + c * kChunk);
                    const simd<float, kChunk> update = widen(raw_update);
                    simd<float, kChunk> x = widen(row[c]);
                    x = round_bf16(x + round_bf16(inject_gain * update));
                    row[c] = bf16_raw(x);
                    es::block_store<std::uint16_t, kChunk>(op.residual + base + c * kChunk, row[c]);
                    squares += x * x;
                }
            } else {
                #pragma unroll
                for (int c = 0; c < kChunks; ++c) {
                    const simd<float, kChunk> x = widen(row[c]);
                    squares += x * x;
                }
            }
            const float total = sum_all(squares);
            const float inverse = reciprocal_ieee(sqrt_ieee(total / kStreamWidth + op.epsilon));
            if (op.inverse_out) op.inverse_out[token * 4 + stream] = inverse;

            // ---- 2. normalize, rotate, controls, energy -----------------------------------------------------------------
            simd<float, 16> control[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) control[r] = 0.0f;
            simd<float, kChunk> energy_sum = 0.0f;
            simd<float, kChunk> peak_sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < kChunks; ++c) {
                const simd<float, kChunk> gain = es::block_load<float, kChunk>(op.gain + col0 + c * kChunk);
                const simd<float, kChunk> x = widen(row[c]);
                simd<BF, kChunk> normalized = x * inverse * (1.0f + gain);
                if (op.normalized)
                    es::block_store<std::uint16_t, kChunk>(op.normalized + base + c * kChunk,
                                                           normalized.template bit_cast_view<std::uint16_t>().read());
                simd<float, kChunk> v = simd<float, kChunk>(normalized);
                if constexpr (ROWS != Rows::BF16) {
                    const simd<std::int8_t, kChunk> sign = es::block_load<std::int8_t, kChunk>(op.signs + col0 + c * kChunk);
                    v = v * simd<float, kChunk>(sign);
                    hadamard512(v);
                    v *= kRotationScale;
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    simd<float, kChunk> product;
                    if constexpr (ROWS == Rows::SQ8) {
                        const simd<std::int8_t, kChunk> weight =
                            es::block_load<std::int8_t, kChunk>(op.inject_codes + std::size_t(r) * kFull + col0 + c * kChunk);
                        product = v * simd<float, kChunk>(weight);
                    } else product = v * widen(es::block_load<std::uint16_t, kChunk>(op.inject_values + std::size_t(r) * kFull + col0 + c * kChunk));
                    #pragma unroll
                    for (int i = 0; i < kChunk / 16; ++i) control[r] += product.template select<16, 1>(16 * i);
                }
                simd<BF, kChunk> rotated = v;
                row[c] = rotated.template bit_cast_view<std::uint16_t>().read();
                if constexpr (ROWS != Rows::SQ8) es::block_store<std::uint16_t, kChunk>(op.activations + base + c * kChunk, row[c]);
                else {
                    const simd<float, kChunk> r = simd<float, kChunk>(rotated);
                    energy_sum += r * r;
                    peak_sum = es::max(peak_sum, es::abs(r));
                }
            }
            const float energy = sum_all(energy_sum);
            const float peak_mine = max_all(peak_sum);

            // ---- 3. exchange between the four streams ------------------------------------------------------------------------
            {
                simd<float, 16> slot = 0.0f;
                slot[0] = energy;
                #pragma unroll
                for (int r = 0; r < 4; ++r) slot[1 + r] = es::reduce<float>(control[r], std::plus<>());
                slot[5] = peak_mine;
                es::slm_block_store<float, 16>(stream * 64, slot);
            }
            es::barrier();
            simd<float, 64> slots = es::slm_block_load<float, 64>(0);
            const float row_energy = (slots[0] + slots[16]) + (slots[32] + slots[48]);
            {
                float control_total = slots[1 + stream];
                control_total += slots[16 + 1 + stream];
                control_total += slots[32 + 1 + stream];
                control_total += slots[48 + 1 + stream];
                op.inject_out[token * 4 + stream] = bf16_bits(ROWS == Rows::BF16 ? control_total : control_total * bf16_value(op.inject_scales[stream]));
            }
            if constexpr (ROWS != Rows::SQ8) return;
            float threshold = row_energy >= 0x1p-117f ? 6.0f * sqrt_ieee(row_energy / float(kFull)) : std::numeric_limits<float>::infinity();
            float global_peak = larger(larger(slots[5], slots[21]), larger(slots[37], slots[53]));

            // ---- 4. outliers ------------------------------------------------------------------------------------------------
            int my_count = 0, offset = 0, all = 0;
            float peak = global_peak;
            if (global_peak > threshold) {
                // Rare path: count the rotated values above the threshold and double it until at most `slots` remain.
                for (;;) {
                    simd<float, 16> count_lanes = 0.0f, kept_lanes = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < kChunks; ++c) accumulate_outlier_statistics(widen(row[c]), threshold, count_lanes, kept_lanes);
                    const int count = int(es::reduce<float>(count_lanes, std::plus<>()));
                    const float mine = max_of16(kept_lanes);
                    simd<float, 16> slot = 0.0f;
                    slot[6] = float(count);
                    slot[7] = mine;
                    es::barrier();          // everybody has finished reading the previous round
                    es::slm_block_store<float, 16>(stream * 64 + 0, slot);
                    es::barrier();
                    simd<float, 64> round_slots = es::slm_block_load<float, 64>(0);
                    all = int(round_slots[6]) + int(round_slots[22]) + int(round_slots[38]) + int(round_slots[54]);
                    peak = larger(larger(round_slots[7], round_slots[23]), larger(round_slots[39], round_slots[55]));
                    my_count = count;
                    offset = 0;
                    #pragma unroll
                    for (int s = 0; s < kStreams; ++s)
                        if (s < stream) offset += int(round_slots[16 * s + 6]);
                    if (all <= kSlots) break;
                    threshold *= 2.0f;
                }
            }
            if (stream == 0) q.correction_counts[token] = all;
            const float scale = larger(peak / 127.0f, 1.0e-30f);
            const float inverse_scale = reciprocal_ieee(scale);
            if (stream == 0) q.scales[token] = scale;

            // ---- 5. quantize -----------------------------------------------------------------------------------------------
            #pragma unroll
            for (int c = 0; c < kChunks; ++c) {
                simd<float, kChunk> r = widen(row[c]);
                simd<float, kChunk> code = es::rnde<float>(r * inverse_scale);
                code = es::max(es::min(code, 127.0f), -127.0f);
                if (global_peak > threshold) {
                    // Outliers: code 0, and the value goes to the correction list in ascending column order.
                    code.merge(0.0f, es::abs(r) > threshold);
                    if (my_count > 0)
                        offset += record_outliers(r, threshold, int(col0 + c * kChunk), q.correction_columns + token * kSlots + offset,
                                                  q.correction_values + token * kSlots + offset);
                }
                simd<std::int8_t, kChunk> packed = code;
                es::block_store<std::int8_t, kChunk>(q.codes + token * kFull + col0 + c * kChunk, packed);
            }
        });
    });
}

}  // namespace

sycl::event mixer_prefill_prepare_esimd(sycl::queue& queue, const MixerPrefillPrepare& operands, int tokens,
                                        const sycl::event& dependency) {
    const auto& q = operands.quantized;
    if (tokens <= 0 || !operands.residual || !operands.gain || !(operands.normalized || operands.inverse_out) || !operands.inject_out || 
        (operands.activations ? !operands.inject_values || bool(operands.signs) != bool(operands.inject_scales)
                              : !operands.signs || !operands.inject_codes || !operands.inject_scales || !q.codes || !q.scales ||
                                    !q.correction_counts || !q.correction_columns || !q.correction_values) ||
        bool(operands.inject_value) != bool(operands.inject_gates) || !(operands.epsilon > 0.0f))
        throw std::invalid_argument("Invalid fused mixer preparation operands");
    if (!operands.activations) return launch_prepare<Rows::SQ8>(queue, operands, tokens, dependency);
    return operands.signs ? launch_prepare<Rows::SQ9>(queue, operands, tokens, dependency)
                          : launch_prepare<Rows::BF16>(queue, operands, tokens, dependency);
}

// ---- activation of the down projection --------------------------------------------------------------------------------
//
// One thread owns 8 tokens by 64 of the 256 ranks: per step of 16 ranks it adds the split partial products (eight 64-byte rows
// each), applies the token scale, the outlier corrections (rare), the rank scale and the HC activation, and writes the 8 x 16
// BF16 values as one 256-byte block of the tile-major low-rank layout [token block of 32][rank / 16][token][16 ranks].
sycl::event mixer_prefill_activate_esimd(sycl::queue& queue, const MixerPrefillActivate& operands, int tokens,
                                         const sycl::event& dependency) {
    if (tokens <= 0 || !operands.partials || !operands.down_codes || !operands.down_scales || operands.rank != 256 ||
        !operands.low_rank || !operands.input.correction_counts || operands.tokens_padded < tokens || operands.tokens_padded % 32 != 0)
        throw std::invalid_argument("Invalid fused mixer activation operands");
    constexpr int kRank = 256, kTokens = 8, kSteps = 4, kParts = kRank / (16 * kSteps);
    const MixerPrefillActivate op = operands;
    const std::size_t tiles = (std::size_t(tokens) + kTokens - 1) / kTokens;
    const auto launch = [&]<int Splits>() {
        return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, dependency);
            h.parallel_for(sycl::range<1>{tiles * kParts}, [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                const int part = int(id[0] % kParts);
                const int token0 = int(id[0] / kParts) * kTokens;
                simd<int, kTokens> count = es::block_load<int, kTokens>(op.input.correction_counts + token0);
                count.merge(simd<int, kTokens>(0), (simd<int, kTokens>(0, 1) + token0) >= tokens);
                const simd<float, kTokens> token_scale = es::block_load<float, kTokens>(op.input.scales + token0);
                const simd<float, 128> scale_rows = token_scale.template replicate_vs_w_hs<kTokens, 1, 16, 0>(0);
                const bool corrected_rows = (count > 0).any();
                #pragma unroll
                for (int step = 0; step < kSteps; ++step) {
                    const int rank0 = 64 * part + 16 * step;
                    simd<std::int32_t, 128> sum = 0;
                    #pragma unroll
                    for (int s = 0; s < Splits; ++s)
                        #pragma unroll
                        for (int m = 0; m < kTokens; ++m)
                            sum.template select<16, 1>(16 * m) +=
                                es::block_load<std::int32_t, 16>(op.partials + (std::size_t(s) * op.tokens_padded + token0 + m) * kRank + rank0);
                    simd<float, 128> corrected = simd<float, 128>(sum) * scale_rows;
                    if (corrected_rows) {
                        // Protected-activation outliers: sum over the listed columns of (weight of the rank at the column) x value, in
                        // listing order.
                        #pragma unroll 1
                        for (int m = 0; m < kTokens; ++m) {
                            const int n = count[m];
                            if (n <= 0) continue;
                            simd<float, 16> correction = 0.0f;
                            const simd<std::uint32_t, 16> rank_row = (simd<std::uint32_t, 16>(0, 1) + std::uint32_t(rank0)) * std::uint32_t(op.width);
                            for (int j = 0; j < n; ++j) {
                                const auto slot = std::size_t(token0 + m) * op.input.correction_stride + j;
                                const std::uint32_t column = std::uint32_t(op.input.correction_columns[slot]);
                                const float value = op.input.correction_values[slot];
                                const simd<std::uint32_t, 16> byte_at = rank_row + column;
                                simd<std::uint32_t, 16> word = es::gather<std::uint32_t, 16>(
                                    reinterpret_cast<const std::uint32_t*>(op.down_codes), (byte_at >> 2) * 4u);
                                simd<std::int32_t, 16> weight = simd<std::int32_t, 16>(word << (24u - 8u * (byte_at & 3u)));
                                weight >>= 24;
                                correction = simd<float, 16>(weight) * value + correction;
                            }
                            corrected.template select<16, 1>(16 * m) += correction;
                        }
                    }
                    const simd<std::uint16_t, 16> rank_scale_raw = es::block_load<std::uint16_t, 16>(op.down_scales + rank0);
                    const simd<float, 16> rank_scale = widen(rank_scale_raw);
                    const simd<float, 128> projected = round_bf16(corrected * rank_scale.template replicate<kTokens>());
                    // HC activation, evaluated on the positive side so BF16 midpoints round as in the reference.
                    const simd<float, 128> value = round_bf16(projected * 0.25f);
                    const simd<float, 128> e = es::exp(-es::abs(value));
                    simd<float, 128> tail = es::div_ieee(e, e + 1.0f);
                    simd<float, 128> activated = value * tail;
                    activated.merge(value - value * tail, value >= 0.0f);
                    es::block_store<std::uint16_t, 128>(
                        op.low_rank + ((std::size_t(token0) / 32) * (kRank / 16) + rank0 / 16) * 512 + (token0 % 32) * 16, bf16_raw(activated));
                }
            });
        });
    };
    switch (op.splits) {
        case 1: return launch.template operator()<1>();
        case 2: return launch.template operator()<2>();
        case 4: return launch.template operator()<4>();
        default: throw std::invalid_argument("Unsupported fused mixer split count");
    }
}

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
