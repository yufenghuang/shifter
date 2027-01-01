#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/mixer_prefill.h"

#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/linear/pquant/packed_rows.h"

#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace shifter_native::models::qwen4_moe::sycl_backend {
namespace {

using ops::sycl_backend::bf16_bits;
using ops::sycl_backend::bf16_value;
namespace mx = sycl::ext::oneapi::experimental::matrix;

constexpr int slots = ops::sycl_backend::protected_a8_correction_slots;

float rounded(float value) { return bf16_value(bf16_bits(value)); }
float sigmoid(float value) { return 1.0f / (1.0f + sycl::exp(-value)); }

inline void unpack_bf16x8(const sycl::uint4& packed, float* out) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i] = sycl::bit_cast<float>(std::uint32_t(packed[i]) << 16);
        out[2 * i + 1] = sycl::bit_cast<float>(std::uint32_t(packed[i]) & 0xffff0000u);
    }
}

inline std::uint32_t pack_bf16x2(float low, float high) {
    return std::uint32_t(bf16_bits(low)) | (std::uint32_t(bf16_bits(high)) << 16);
}

inline float signed_byte(const sycl::uint4* words, int e) {
    return float(std::int8_t(std::uint8_t(words[e / 16][(e % 16) / 4] >> (8 * (e % 4)))));
}

}  // namespace

sycl::event mixer_prefill_prepare(sycl::queue& queue, const MixerPrefillPrepare& operands, int tokens,
                                  const sycl::event& dependency) {
    static const bool simt = std::getenv("SHIFTER_B70_MIXER_PREPARE_SIMT") != nullptr;
    return simt ? mixer_prefill_prepare_simt(queue, operands, tokens, dependency)
                : mixer_prefill_prepare_esimd(queue, operands, tokens, dependency);
}

sycl::event mixer_prefill_prepare_simt(sycl::queue& queue, const MixerPrefillPrepare& operands, int tokens,
                                       const sycl::event& dependency) {
    const auto& q = operands.quantized;
    if (tokens <= 0 || !operands.residual || !operands.gain || !operands.signs || !operands.inject_codes ||
        !operands.inject_scales || !(operands.normalized || operands.inverse_out) || !operands.inject_out || !q.codes || !q.scales ||
        !q.correction_counts || !q.correction_columns || !q.correction_values ||
        bool(operands.inject_value) != bool(operands.inject_gates) || !(operands.epsilon > 0.0f))
        throw std::invalid_argument("Invalid fused mixer preparation operands");
    constexpr int lanes = 16, sub_groups = 16, threads = lanes * sub_groups, per = 32, stream_width = 2048, full = 8192;
    const MixerPrefillPrepare op = operands;
    const bool inject = op.inject_value != nullptr;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<float, 1> sums(sycl::range<1>{sub_groups}, h);
        sycl::local_accessor<float, 1> controls(sycl::range<1>{sub_groups * 4}, h);
        sycl::local_accessor<float, 1> energies(sycl::range<1>{sub_groups}, h);
        sycl::local_accessor<float, 1> peaks(sycl::range<1>{sub_groups}, h);
        sycl::local_accessor<int, 1> counts(sycl::range<1>{sub_groups}, h);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(tokens) * threads}, {threads}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const int local = int(item.get_local_linear_id());
            const auto subgroup = item.get_sub_group();
            const int sub = int(subgroup.get_group_linear_id()), lane = int(subgroup.get_local_linear_id());
            const std::size_t token = item.get_group_linear_id();
            const int stream = sub / 4;
            const std::size_t col0 = std::size_t(local) * per;
            const std::size_t base = token * full + col0;
            const std::size_t channel0 = col0 - std::size_t(stream) * stream_width;

            // Issue every global load first so their latencies overlap.
            sycl::uint4 res[4], upd[4], sign_words[2], weight_words[4][2];
            sycl::float4 g[8];
            const auto* residual_vectors = reinterpret_cast<const sycl::uint4*>(op.residual + base);
            #pragma unroll
            for (int i = 0; i < 4; ++i) res[i] = residual_vectors[i];
            if (inject) {
                const auto* update_vectors = reinterpret_cast<const sycl::uint4*>(op.inject_value + token * stream_width + channel0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) upd[i] = update_vectors[i];
            }
            const auto* gain_vectors = reinterpret_cast<const sycl::float4*>(op.gain + col0);
            #pragma unroll
            for (int i = 0; i < 8; ++i) g[i] = gain_vectors[i];
            const auto* sign_vectors = reinterpret_cast<const sycl::uint4*>(op.signs + col0);
            sign_words[0] = sign_vectors[0];
            sign_words[1] = sign_vectors[1];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const auto* vectors = reinterpret_cast<const sycl::uint4*>(op.inject_codes + std::size_t(r) * full + col0);
                weight_words[r][0] = vectors[0];
                weight_words[r][1] = vectors[1];
            }
            float inject_gain = 0.0f;
            if (inject) inject_gain = 2.0f * rounded(sigmoid(rounded(bf16_value(op.inject_gates[token * 4 + stream]) / 4)));

            float x[per];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float r8[8];
                unpack_bf16x8(res[i], r8);
                if (inject) {
                    float u8[8];
                    unpack_bf16x8(upd[i], u8);
                    sycl::uint4 updated;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        r8[2 * j] = rounded(r8[2 * j] + rounded(inject_gain * u8[2 * j]));
                        r8[2 * j + 1] = rounded(r8[2 * j + 1] + rounded(inject_gain * u8[2 * j + 1]));
                        updated[j] = pack_bf16x2(r8[2 * j], r8[2 * j + 1]);
                    }
                    reinterpret_cast<sycl::uint4*>(op.residual + base)[i] = updated;
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) x[8 * i + j] = r8[j];
            }
            float squares[4]{};
            #pragma unroll
            for (int j = 0; j < per; ++j) squares[j & 3] = sycl::fma(x[j], x[j], squares[j & 3]);
            const float sub_total = sycl::reduce_over_group(subgroup, (squares[0] + squares[1]) + (squares[2] + squares[3]),
                                                            sycl::plus<float>());
            if (lane == 0) sums[sub] = sub_total;
            sycl::group_barrier(item.get_group());
            const float total = (sums[4 * stream] + sums[4 * stream + 1]) + (sums[4 * stream + 2] + sums[4 * stream + 3]);
            const float inverse = 1.0f / sycl::sqrt(total / stream_width + op.epsilon);
            if (op.inverse_out && (local & 63) == 0) op.inverse_out[token * 4 + stream] = inverse;

            float values[per];
            sycl::uint4 normalized_out[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int e = 8 * i + 2 * j;
                    const std::uint16_t low = bf16_bits(x[e] * inverse * (1.0f + g[e / 4][e % 4]));
                    const std::uint16_t high = bf16_bits(x[e + 1] * inverse * (1.0f + g[(e + 1) / 4][(e + 1) % 4]));
                    normalized_out[i][j] = std::uint32_t(low) | (std::uint32_t(high) << 16);
                    values[e] = bf16_value(low) * signed_byte(sign_words, e);
                    values[e + 1] = bf16_value(high) * signed_byte(sign_words, e + 1);
                }
            }
            if (op.normalized) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) reinterpret_cast<sycl::uint4*>(op.normalized + base)[i] = normalized_out[i];
            }

            // 32-point transform inside the lane, then a 16-lane butterfly across the sub-group (signed H512).
            #pragma unroll
            for (int step = 1; step < per; step *= 2) {
                #pragma unroll
                for (int i = 0; i < per; ++i) {
                    if (!(i & step)) {
                        const float left = values[i], right = values[i + step];
                        values[i] = left + right;
                        values[i + step] = left - right;
                    }
                }
            }
            #pragma unroll
            for (int step = 1; step < lanes; step *= 2) {
                #pragma unroll
                for (int i = 0; i < per; ++i) {
                    const float other = sycl::permute_group_by_xor(subgroup, values[i], step);
                    values[i] = (lane & step) ? other - values[i] : values[i] + other;
                }
            }
            #pragma unroll
            for (int i = 0; i < per; ++i) values[i] *= 0.04419417382415922f;

            // Stream-injection controls from the unrounded rotation.
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float partial[4]{};
                #pragma unroll
                for (int e = 0; e < per; ++e) partial[e & 3] = sycl::fma(values[e], signed_byte(weight_words[r], e), partial[e & 3]);
                const float row_total = sycl::reduce_over_group(subgroup, (partial[0] + partial[1]) + (partial[2] + partial[3]),
                                                                sycl::plus<float>());
                if (lane == 0) controls[sub * 4 + r] = row_total;
            }

            // Protected INT8 quantization of the BF16-rounded rotation.
            float energy = 0.0f;
            #pragma unroll
            for (int e = 0; e < per; ++e) {
                values[e] = rounded(values[e]);
                energy = sycl::fma(values[e], values[e], energy);
            }
            const float sub_energy = sycl::reduce_over_group(subgroup, energy, sycl::plus<float>());
            if (lane == 0) energies[sub] = sub_energy;
            sycl::group_barrier(item.get_group());
            if (local < 4) {
                float control_total = 0.0f;
                #pragma unroll
                for (int s = 0; s < sub_groups; ++s) control_total += controls[s * 4 + local];
                op.inject_out[token * 4 + local] = bf16_bits(control_total * bf16_value(op.inject_scales[local]));
            }
            float row_energy = 0.0f;
            #pragma unroll
            for (int s = 0; s < sub_groups; ++s) row_energy += energies[s];
            float threshold = row_energy >= 0x1p-117f ? 6.0f * sycl::sqrt(row_energy / float(full))
                                                      : std::numeric_limits<float>::infinity();
            int count = 0;
            float peak = 0.0f;
            for (;;) {
                count = 0;
                float mine = 0.0f;
                #pragma unroll
                for (int e = 0; e < per; ++e) {
                    const float magnitude = sycl::fabs(values[e]);
                    if (magnitude > threshold) ++count;
                    else mine = sycl::fmax(mine, magnitude);
                }
                const int sub_count = sycl::reduce_over_group(subgroup, count, sycl::plus<int>());
                const float sub_peak = sycl::reduce_over_group(subgroup, mine, sycl::maximum<float>());
                if (lane == 0) { counts[sub] = sub_count; peaks[sub] = sub_peak; }
                sycl::group_barrier(item.get_group());
                int all = 0;
                peak = 0.0f;
                #pragma unroll
                for (int s = 0; s < sub_groups; ++s) { all += counts[s]; peak = sycl::fmax(peak, peaks[s]); }
                if (all <= slots) {
                    if (local == 0) op.quantized.correction_counts[token] = all;
                    break;
                }
                sycl::group_barrier(item.get_group());
                threshold *= 2.0f;
            }
            const float scale = sycl::fmax(peak / 127.0f, 1.0e-30f);
            const float inverse_scale = 1.0f / scale;
            if (local == 0) op.quantized.scales[token] = scale;
            int offset = sycl::exclusive_scan_over_group(subgroup, count, sycl::plus<int>());
            #pragma unroll
            for (int s = 0; s < sub_groups; ++s) if (s < sub) offset += counts[s];
            sycl::uint4 coded[2];
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                std::uint32_t word = 0;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int e = 4 * w + b;
                    const float value = values[e];
                    if (sycl::fabs(value) > threshold) {
                        const std::size_t slot = token * slots + offset++;
                        op.quantized.correction_columns[slot] = int(col0 + e);
                        op.quantized.correction_values[slot] = value;
                    } else {
                        const float code = sycl::clamp(sycl::rint(value * inverse_scale), -127.0f, 127.0f);
                        word |= std::uint32_t(std::uint8_t(std::int8_t(code))) << (8 * b);
                    }
                }
                coded[w / 4][w % 4] = word;
            }
            auto* code_vectors = reinterpret_cast<sycl::uint4*>(op.quantized.codes + token * full + col0);
            code_vectors[0] = coded[0];
            code_vectors[1] = coded[1];
        });
    });
}

sycl::event mixer_prefill_down(sycl::queue& queue, const std::int8_t* codes, const std::int8_t* vnni, int tokens_padded,
                               int width, int rows, std::int32_t* partials, const sycl::event& dependency, int splits_requested) {
    constexpr int m = 8, n = 16, k = 32, lanes = 16, WM = 8, WN = 2, pack = 4;
    if (splits_requested < 1 || splits_requested > mixer_prefill_splits)
        throw std::invalid_argument("Invalid fused mixer down projection split count");
    // The joint_matrix fallback below is built for the full split count; the ESIMD kernel takes any.
    const int splits = ops::sycl_backend::project_int8_partials_esimd_supported(tokens_padded, width, rows, splits_requested)
        ? splits_requested : mixer_prefill_splits;
    if (!codes || !vnni || !partials || tokens_padded <= 0 || tokens_padded % 32 || rows % 32 || width % (splits * k))
        throw std::invalid_argument("Invalid fused mixer down projection");
    // The ESIMD split-K product streams the same operands with 64-token tiles and 2-D block loads: 25 to 35% faster than the
    // joint_matrix kernel below, with identical (exact integer) partial sums.
    if (ops::sycl_backend::project_int8_partials_esimd_supported(tokens_padded, width, rows, splits))
        return ops::sycl_backend::project_int8_partials_esimd(queue, codes, vnni, tokens_padded, width, rows, splits, partials, dependency);
    const std::size_t token_blocks = std::size_t(tokens_padded) / 32, row_blocks = std::size_t(rows) / 32;
    const std::size_t groups_m = (token_blocks + WM - 1) / WM, groups_n = (row_blocks + WN - 1) / WN;
    const int span = width / splits;
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        handler.parallel_for(
            sycl::nd_range<3>{{std::size_t(splits), groups_m * WM, groups_n * WN * lanes}, {1, WM, WN * lanes}},
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(lanes)]] {
                constexpr auto global = sycl::access::address_space::global_space;
                constexpr auto decoration = sycl::access::decorated::no;
                const auto sg = item.get_sub_group();
                const std::size_t split = item.get_group(0);
                const std::size_t block_m = item.get_global_id(1), block_n = item.get_global_id(2) / lanes;
                if (block_m >= token_blocks || block_n >= row_blocks) return;
                const std::size_t token_base = block_m * 32, row_base = block_n * 32;
                const auto activation = sycl::address_space_cast<global, decoration>(codes + token_base * width);
                const auto weight = sycl::address_space_cast<global, decoration>(vnni + row_base * pack);
                mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::a, m, k, mx::layout::row_major> a[4];
                mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::b, k, n, mx::layout::ext_intel_packed> b[2];
                mx::joint_matrix<sycl::sub_group, std::int32_t, mx::use::accumulator, m, n> acc[4][2];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) mx::joint_matrix_fill(sg, acc[i][j], 0);
                const int begin = int(split) * span;
                for (int depth = begin; depth < begin + span; depth += k) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) mx::joint_matrix_load(sg, a[i], activation + std::size_t(i * m) * width + depth, width);
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) mx::joint_matrix_load(sg, b[j], weight + std::size_t(depth) * rows + j * n * pack, rows * pack);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) mx::joint_matrix_mad(sg, acc[i][j], a[i], b[j], acc[i][j]);
                }
                auto out = sycl::address_space_cast<global, decoration>(
                    partials + (split * tokens_padded + token_base) * rows + row_base);
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j)
                        mx::joint_matrix_store(sg, acc[i][j], out + std::size_t(i * m) * rows + j * n, rows, mx::layout::row_major);
            });
    });
}

sycl::event mixer_prefill_activate(sycl::queue& queue, const MixerPrefillActivate& operands, int tokens,
                                   const sycl::event& dependency) {
    static const bool simt = std::getenv("SHIFTER_B70_MIXER_ACTIVATE_SIMT") != nullptr;
    static const bool check = std::getenv("SHIFTER_B70_MIXER_ACTIVATE_CHECK") != nullptr;
    if (check) {   // diagnostic: both implementations on the same partial products
        const std::size_t count = std::size_t(operands.tokens_padded) * operands.rank;
        auto* other = sycl::malloc_device<std::uint16_t>(count, queue);
        MixerPrefillActivate alternative = operands;
        alternative.low_rank = other;
        mixer_prefill_activate_simt(queue, operands, tokens, dependency).wait();
        mixer_prefill_activate_esimd(queue, alternative, tokens, dependency).wait();
        std::vector<std::uint16_t> a(count), b(count);
        queue.memcpy(a.data(), operands.low_rank, count * 2).wait();
        queue.memcpy(b.data(), other, count * 2).wait();
        sycl::free(other, queue);
        long differing = 0, total = 0;
        int worst = 0;
        for (int t = 0; t < tokens; ++t)
            for (int r = 0; r < operands.rank; ++r) {
                const std::size_t at = ((std::size_t(t) / 32) * (operands.rank / 16) + r / 16) * 512 + (t % 32) * 16 + r % 16;
                ++total;
                if (a[at] != b[at]) {
                    ++differing;
                    worst = std::max(worst, std::abs(int(a[at]) - int(b[at])));
                }
            }
        std::fprintf(stderr, "ACTIVATE_CHECK tokens %d values %ld differing %ld (%.4f%%) worst %d bf16 steps\n", tokens, total, differing,
                     100.0 * double(differing) / double(total), worst);
        return sycl::event{};
    }
    return simt ? mixer_prefill_activate_simt(queue, operands, tokens, dependency)
                : mixer_prefill_activate_esimd(queue, operands, tokens, dependency);
}

sycl::event mixer_prefill_activate_simt(sycl::queue& queue, const MixerPrefillActivate& operands, int tokens,
                                        const sycl::event& dependency) {
    if (tokens <= 0 || !operands.partials || !operands.down_codes || !operands.down_scales || operands.rank != 256 ||
        !operands.low_rank || !operands.input.correction_counts)
        throw std::invalid_argument("Invalid fused mixer activation operands");
    constexpr int lanes = 16, rank = 256;
    const MixerPrefillActivate op = operands;
    const auto launch = [&]<int Splits>() {
        return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, dependency);
            h.parallel_for(sycl::nd_range<1>{{std::size_t(tokens) * rank}, {rank}},
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
                const int local = int(item.get_local_linear_id());
                const std::size_t token = item.get_group_linear_id();
                std::int32_t sum = 0;
                #pragma unroll
                for (int s = 0; s < Splits; ++s)
                    sum += op.partials[(std::size_t(s) * op.tokens_padded + token) * rank + local];
                float correction = 0.0f;
                const int corrections = op.input.correction_counts[token];
                for (int j = 0; j < corrections; ++j) {
                    const auto slot = token * op.input.correction_stride + j;
                    const int weight = op.down_codes[std::size_t(local) * op.width + op.input.correction_columns[slot]];
                    correction = sycl::fma(float(weight), op.input.correction_values[slot], correction);
                }
                const float corrected = float(sum) * op.input.scales[token] + correction;
                const std::uint16_t projected = bf16_bits(corrected * bf16_value(op.down_scales[local]));
                // HC activation, evaluated on the positive side so BF16 midpoints round as in the reference.
                const float value = rounded(bf16_value(projected) * 0.25f);
                const float exp_negative_magnitude = sycl::exp(-sycl::fabs(value));
                const float tail = exp_negative_magnitude / (1.0f + exp_negative_magnitude);
                const float activated = value >= 0 ? sycl::fma(-value, tail, value) : value * tail;
                // Tile-major for the up projection: [token block of 32][reduction step of 16][token][16 values] (1 KB tiles).
                op.low_rank[((token / 32) * (rank / 16) + local / 16) * 512 + (token % 32) * 16 + local % 16] = bf16_bits(activated);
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
