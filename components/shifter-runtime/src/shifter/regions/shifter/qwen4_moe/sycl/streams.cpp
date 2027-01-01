#include <cstdlib>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/streams.h"

#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/dp4a.h"
#include "shifter/kernels/sycl/common/ordered_sum.h"
#include "shifter/kernels/sycl/common/grid_barrier.h"

#include <algorithm>
#include <stdexcept>

extern "C" SYCL_EXTERNAL std::uint64_t __builtin_IB_read_cycle_counter();

namespace shifter_native::models::qwen4_moe::sycl_backend {
namespace {

using ops::sycl_backend::bf16_bits;
using ops::sycl_backend::bf16_value;

void validate(StreamShape shape) {
    if (shape.tokens <= 0 || shape.streams <= 0 || shape.width <= 0)
        throw std::invalid_argument("Invalid Qwen4 hyperconnection geometry");
}

float rounded(float value) {
    return bf16_value(bf16_bits(value));
}

float sigmoid(float value) {
    return 1.0f / (1.0f + sycl::exp(-value));
}

}  // namespace

sycl::event expand_streams(sycl::queue& queue, StreamShape shape, const std::uint16_t* embedding,
                           std::uint16_t* residual, const sycl::event& dependency) {
    validate(shape);
    const auto elements = std::size_t(shape.tokens) * shape.streams * shape.width;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{elements}, [=](sycl::id<1> index) {
            const auto i = index[0];
            const auto token = i / shape.width / shape.streams;
            residual[i] = embedding[token * shape.width + i % shape.width];
        });
    });
}

sycl::event load_residual(sycl::queue& queue, StreamShape shape, ops::sycl_backend::PackedRowView rows,
                          ops::PackedRowEncoding encoding, std::uint16_t* embedding,
                          std::uint16_t* residual, const sycl::event& dependency) {
    validate(shape);
    if (rows.width != shape.width || rows.signs || rows.tiled || !embedding || !residual)
        throw std::invalid_argument("Invalid staged Qwen4 token embedding rows");
    const auto loaded = ops::sycl_backend::materialize_packed_rows(
        queue, rows, encoding, 0, shape.tokens, embedding, dependency);
    return expand_streams(queue, shape, embedding, residual, loaded);
}

sycl::event inject_streams(sycl::queue& queue, StreamShape shape, std::uint16_t* residual,
                           const std::uint16_t* value, const std::uint16_t* gates,
                           const sycl::event& dependency) {
    validate(shape);
    const auto elements = std::size_t(shape.tokens) * shape.streams * shape.width;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{elements}, [=](sycl::id<1> index) {
            const auto i = index[0];
            const auto stream = i / shape.width;
            const auto token = stream / shape.streams;
            const float gain = 2.0f * rounded(sigmoid(rounded(bf16_value(gates[stream]) / shape.streams)));
            const float update = rounded(gain * bf16_value(value[token * shape.width + i % shape.width]));
            residual[i] = bf16_bits(bf16_value(residual[i]) + update);
        });
    });
}

sycl::event normalize_streams(sycl::queue& queue, StreamShape shape, const std::uint16_t* residual,
                              const float* gain, float epsilon, std::uint16_t* normalized,
                              const sycl::event& dependency) {
    validate(shape);
    if (!(epsilon > 0.0f)) throw std::invalid_argument("Qwen4 RMS epsilon must be positive");
    constexpr int lanes = 256;
    const auto rows = std::size_t(shape.tokens) * shape.streams;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<float> partials(sycl::range<1>{lanes}, h);
        h.parallel_for(sycl::nd_range<1>{{rows * lanes}, {lanes}}, [=](sycl::nd_item<1> item) {
            const int lane = item.get_local_linear_id();
            const auto row = item.get_group_linear_id();
            const auto offset = row * shape.width;
            const auto gain_offset = (row % shape.streams) * shape.width;
            float sum = 0.0f;
            for (int channel = lane; channel < shape.width; channel += lanes) {
                const float x = bf16_value(residual[offset + channel]);
                sum = sycl::fma(x, x, sum);
            }
            const float total = ops::sycl_backend::ordered_sum<lanes>(item, partials, sum);
            const float inverse = 1.0f / sycl::sqrt(total / shape.width + epsilon);
            for (int channel = lane; channel < shape.width; channel += lanes)
                normalized[offset + channel] = bf16_bits(
                    bf16_value(residual[offset + channel]) * inverse * (1.0f + gain[gain_offset + channel]));
        });
    });
}

sycl::event inject_and_normalize_streams(sycl::queue& queue, StreamShape shape, std::uint16_t* residual,
    const std::uint16_t* value, const std::uint16_t* gates, const float* gain, float epsilon,
    std::uint16_t* normalized, const sycl::event& dependency) {
    validate(shape);
    if (!residual || !value || !gates || !gain || !normalized || !(epsilon > 0.0f))
        throw std::invalid_argument("Invalid fused stream injection and normalization");
    constexpr int lanes = 256;
    const auto rows = std::size_t(shape.tokens) * shape.streams;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<float> partials(sycl::range<1>{lanes}, h);
        h.parallel_for(sycl::nd_range<1>{{rows * lanes}, {lanes}}, [=](sycl::nd_item<1> item) {
            const int lane = item.get_local_linear_id();
            const auto row = item.get_group_linear_id(), token = row / shape.streams;
            const auto offset = row * shape.width, gain_offset = (row % shape.streams) * shape.width;
            const float inject_gain = 2.0f * rounded(sigmoid(rounded(bf16_value(gates[row]) / shape.streams)));
            float sum = 0.0f;
            for (int channel = lane; channel < shape.width; channel += lanes) {
                const float update = rounded(inject_gain * bf16_value(value[token * shape.width + channel]));
                const auto updated = bf16_bits(bf16_value(residual[offset + channel]) + update);
                residual[offset + channel] = updated;
                const float x = bf16_value(updated);
                sum = sycl::fma(x, x, sum);
            }
            const float total = ops::sycl_backend::ordered_sum<lanes>(item, partials, sum);
            const float inverse = 1.0f / sycl::sqrt(total / shape.width + epsilon);
            for (int channel = lane; channel < shape.width; channel += lanes)
                normalized[offset + channel] = bf16_bits(
                    bf16_value(residual[offset + channel]) * inverse * (1.0f + gain[gain_offset + channel]));
        });
    });
}

namespace {

// Eight BF16 values packed in four words, widened to FP32.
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

}  // namespace

// One 64-lane work-group (four sub-groups) per stream row. A lane owns 32 contiguous channels: it loads them with
// 16-byte vectors, normalizes, and then performs the signed H512 rotation of its sub-group's 512-channel block with a
// 32-point in-register transform followed by a 16-lane butterfly. Nothing is staged through local memory and the
// work-group needs a single barrier (the four sub-group sums of squares).
sycl::event normalize_rotate_streams(sycl::queue& queue, StreamShape shape, std::uint16_t* residual,
    const std::uint16_t* inject_value, const std::uint16_t* inject_gates, const float* gain, float epsilon,
    const std::int8_t* signs, std::uint16_t* normalized, std::uint16_t* rotated, const sycl::event& dependency,
    const ops::sycl_backend::PrefetchJob& prefetch) {
    validate(shape);
    if (!residual || !gain || !signs || !normalized || !rotated || !(epsilon > 0.0f) || shape.width != 2048 ||
        shape.streams != 4 || bool(inject_value) != bool(inject_gates))
        throw std::invalid_argument("Invalid fused stream normalization and rotation");
    constexpr int sub_groups = 4, lanes = 16, threads = sub_groups * lanes, per = 32, width = 2048;
    const auto rows = std::size_t(shape.tokens) * 4;
    const bool inject = inject_value != nullptr;
    // The kernel only captures the prefetch job when it carries one: the plain variant keeps its original arguments.
    const auto submit = [&]<bool carry>() { return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<float, 1> partials(sycl::range<1>{sub_groups}, h);
        h.parallel_for(sycl::nd_range<1>{{(rows + (carry ? prefetch.groups(threads) : 0)) * threads}, {threads}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const int local = int(item.get_local_linear_id());
            const auto subgroup = item.get_sub_group();
            const int sub = int(subgroup.get_group_linear_id()), lane = int(subgroup.get_local_linear_id());
            const auto row = item.get_group_linear_id(), token = row / 4, stream = row % 4;
            if constexpr (carry) {
                if (row >= rows) {
                    ops::sycl_backend::issue_prefetch(prefetch, (row - rows) * threads + local);
                    return;
                }
            }
            const std::size_t base = row * width + std::size_t(local) * per;
            const std::size_t shared = stream * width + std::size_t(local) * per;
            // Issue every global load first so their latencies overlap.
            sycl::uint4 res[4], upd[4], sign_words[2];
            sycl::float4 g[8];
            const auto* residual_vectors = reinterpret_cast<const sycl::uint4*>(residual + base);
            #pragma unroll
            for (int i = 0; i < 4; ++i) res[i] = residual_vectors[i];
            if (inject) {
                const auto* update_vectors = reinterpret_cast<const sycl::uint4*>(inject_value + token * width + local * per);
                #pragma unroll
                for (int i = 0; i < 4; ++i) upd[i] = update_vectors[i];
            }
            const auto* gain_vectors = reinterpret_cast<const sycl::float4*>(gain + shared);
            #pragma unroll
            for (int i = 0; i < 8; ++i) g[i] = gain_vectors[i];
            const auto* sign_vectors = reinterpret_cast<const sycl::uint4*>(signs + shared);
            sign_words[0] = sign_vectors[0];
            sign_words[1] = sign_vectors[1];
            float inject_gain = 0.0f;
            if (inject) inject_gain = 2.0f * rounded(sigmoid(rounded(bf16_value(inject_gates[row]) / 4)));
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
                    reinterpret_cast<sycl::uint4*>(residual + base)[i] = updated;
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) x[8 * i + j] = r8[j];
            }
            float sums[4]{};
            #pragma unroll
            for (int j = 0; j < per; ++j) sums[j & 3] = sycl::fma(x[j], x[j], sums[j & 3]);
            const float sub_total = sycl::reduce_over_group(subgroup, (sums[0] + sums[1]) + (sums[2] + sums[3]),
                                                            sycl::plus<float>());
            if (lane == 0) partials[sub] = sub_total;
            sycl::group_barrier(item.get_group());
            const float total = (partials[0] + partials[1]) + (partials[2] + partials[3]);
            const float inverse = 1.0f / sycl::sqrt(total / width + epsilon);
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
                    const auto word = sign_words[e / 16][(e % 16) / 4];
                    const float sign_low = float(std::int8_t(std::uint8_t(word >> (8 * (e % 4)))));
                    const float sign_high = float(std::int8_t(std::uint8_t(word >> (8 * (e % 4 + 1)))));
                    values[e] = bf16_value(low) * sign_low;
                    values[e + 1] = bf16_value(high) * sign_high;
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) reinterpret_cast<sycl::uint4*>(normalized + base)[i] = normalized_out[i];
            // 32-point transform inside the lane, then a 16-lane butterfly across the sub-group.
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
            for (int i = 0; i < 4; ++i) {
                sycl::uint4 out;
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    out[j] = pack_bf16x2(values[8 * i + 2 * j] * 0.04419417382415922f,
                                         values[8 * i + 2 * j + 1] * 0.04419417382415922f);
                reinterpret_cast<sycl::uint4*>(rotated + base)[i] = out;
            }
        });
    }); };
    return prefetch.empty() ? submit.template operator()<false>() : submit.template operator()<true>();
}

sycl::event project_sq8_mix_controls(sycl::queue& queue, ops::sycl_backend::PackedRowView first, ops::sycl_backend::PackedRowView second,
    const float* prepared, int tokens, int first_rows, int second_rows, int streams,
    std::uint16_t* first_output, std::uint16_t* second_output, const sycl::event& dependency) {
    if (!prepared || !first_output || !second_output || !first.codes || !first.scales ||
        !second.codes || !second.scales || tokens <= 0 || tokens > 4 || first_rows <= 0 || second_rows <= 0 ||
        first.tiled || second.tiled || streams <= 0 || first.width != second.width || first.width <= 0 || first.width % 256)
        throw std::invalid_argument("Invalid joined SQ8 mixer controls");
    // One work-group of 4 sub-groups per row: the k range is split four ways, every lane streams 16-byte
    // weight vectors and 16-float activation vectors, and the partial sums meet in local memory.
    constexpr int lanes = 16, subgroups = 4, threads = lanes * subgroups, vector = 16;
    const int width = first.width;
    const int vectors = width / vector;
    const auto submit = [&]<int batch>() { return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<float, 1> partial(sycl::range<1>(subgroups * batch), h);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(first_rows + second_rows) * threads}, {threads}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const auto index = item.get_group_linear_id();
            const bool is_second = index >= std::size_t(first_rows);
            const auto row = is_second ? index - first_rows : index;
            const auto bank = is_second ? second : first;
            const int output_stride = is_second ? second_rows : first_rows;
            auto* output = is_second ? second_output : first_output;
            const int local = int(item.get_local_linear_id());
            const auto subgroup = item.get_sub_group();
            const int sg = int(subgroup.get_group_linear_id()), lane = int(subgroup.get_local_linear_id());
            float acc[batch]{};
            const auto* codes = reinterpret_cast<const sycl::uchar16*>(bank.codes + row * width);
            for (int v = local; v < vectors; v += threads) {
                const sycl::uchar16 packed = codes[v];
                float w[vector];
                #pragma unroll
                for (int j = 0; j < vector; ++j) w[j] = float(std::int8_t(packed[j]));
                #pragma unroll
                for (int token = 0; token < batch; ++token) {
                    const auto* x = reinterpret_cast<const sycl::float4*>(prepared + std::size_t(token) * width + std::size_t(v) * vector);
                    float part = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < vector / 4; ++q) {
                        const sycl::float4 xv = x[q];
                        part = sycl::fma(w[4 * q + 0], xv[0], part);
                        part = sycl::fma(w[4 * q + 1], xv[1], part);
                        part = sycl::fma(w[4 * q + 2], xv[2], part);
                        part = sycl::fma(w[4 * q + 3], xv[3], part);
                    }
                    acc[token] += part;
                }
            }
            for (int token = 0; token < batch; ++token) {
                const float sum = sycl::reduce_over_group(subgroup, acc[token], sycl::plus<float>());
                if (lane == 0) partial[sg * batch + token] = sum;
            }
            sycl::group_barrier(item.get_group());
            if (local < batch) {
                float sum = 0.0f;
                for (int part = 0; part < subgroups; ++part) sum += partial[part * batch + local];
                auto projected = bf16_bits(sum * bf16_value(bank.scales[row]));
                if (is_second) {
                    const float value = rounded(bf16_value(projected) * (1.0f / float(streams)));
                    const float e = sycl::exp(-sycl::fabs(value));
                    const float correction = e / (1.0f + e);
                    projected = bf16_bits(value >= 0 ? sycl::fma(-value, correction, value) : value * correction);
                }
                output[std::size_t(local) * output_stride + row] = projected;
            }
        });
    }); };
    if (tokens == 1) return submit.template operator()<1>();
    if (tokens == 2) return submit.template operator()<2>();
    if (tokens == 3) return submit.template operator()<3>();
    return submit.template operator()<4>();
}

// Decode-time controls for a width-8192 SQ8 pair (4 inject rows, 256 down rows) with BF16 rotated activations.
// A 256-lane work-group owns two rows: each lane issues all of its 16-byte weight loads first, loads every token's
// 32 activation bytes once and applies them to both rows, then the sub-group sums meet in local memory.
sycl::event project_sq8_mix_controls_bf16(sycl::queue& queue, ops::sycl_backend::PackedRowView first,
    ops::sycl_backend::PackedRowView second, const std::uint16_t* rotated, int tokens, int first_rows,
    int second_rows, int streams, std::uint16_t* first_output, std::uint16_t* second_output,
    const sycl::event& dependency, const ops::sycl_backend::PrefetchJob& prefetch) {
    constexpr int lanes = 16, workgroup = 256, sub_groups = workgroup / lanes, rows_per = 2, width = 8192,
                  vectors = width / (workgroup * 16);
    if (!rotated || !first_output || !second_output || !first.codes || !first.scales || !second.codes ||
        !second.scales || tokens <= 0 || tokens > 4 || first_rows <= 0 || second_rows <= 0 || first_rows % rows_per ||
        second_rows % rows_per || first.tiled || second.tiled || streams <= 0 || first.width != width ||
        second.width != width)
        throw std::invalid_argument("Invalid joined SQ8 mixer controls");
    const auto submit = [&]<int batch, bool carry>() { return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<float, 1> partial(sycl::range<1>(sub_groups * rows_per * batch), h);
        const std::size_t work_groups = std::size_t((first_rows + second_rows) / rows_per);
        h.parallel_for(sycl::nd_range<1>{{(work_groups + (carry ? prefetch.groups(workgroup) : 0)) * workgroup}, {workgroup}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const auto group = item.get_group_linear_id();
            const int local = int(item.get_local_linear_id());
            if constexpr (carry) {
                if (group >= work_groups) {
                    ops::sycl_backend::issue_prefetch(prefetch, (group - work_groups) * workgroup + local);
                    return;
                }
            }
            const auto subgroup = item.get_sub_group();
            const int sg = int(subgroup.get_group_linear_id()), lane = int(subgroup.get_local_linear_id());
            const std::size_t row0 = group * rows_per;
            const bool is_second = row0 >= std::size_t(first_rows);
            const std::size_t row = is_second ? row0 - first_rows : row0;
            const auto bank = is_second ? second : first;
            sycl::uchar16 packed[rows_per][vectors];
            #pragma unroll
            for (int r = 0; r < rows_per; ++r) {
                const auto* codes = reinterpret_cast<const sycl::uchar16*>(bank.codes + (row + r) * width);
                #pragma unroll
                for (int i = 0; i < vectors; ++i) packed[r][i] = codes[local + workgroup * i];
            }
            float scale = 0.0f;
            if (local < rows_per * batch) scale = bf16_value(bank.scales[row + local / batch]);
            float acc[rows_per][batch]{};
            #pragma unroll
            for (int i = 0; i < vectors; ++i) {
                const int v = local + workgroup * i;
                float x[batch][16];
                #pragma unroll
                for (int t = 0; t < batch; ++t) {
                    const auto* source = reinterpret_cast<const sycl::ushort8*>(rotated + std::size_t(t) * width + std::size_t(v) * 16);
                    const sycl::ushort8 a = source[0], b = source[1];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        x[t][j] = sycl::bit_cast<float>(std::uint32_t(a[j]) << 16);
                        x[t][8 + j] = sycl::bit_cast<float>(std::uint32_t(b[j]) << 16);
                    }
                }
                #pragma unroll
                for (int r = 0; r < rows_per; ++r) {
                    #pragma unroll
                    for (int t = 0; t < batch; ++t) {
                        float part = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) part = sycl::fma(float(std::int8_t(packed[r][i][j])), x[t][j], part);
                        acc[r][t] += part;
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < rows_per; ++r) {
                #pragma unroll
                for (int t = 0; t < batch; ++t) {
                    const float sum = sycl::reduce_over_group(subgroup, acc[r][t], sycl::plus<float>());
                    if (lane == 0) partial[(sg * rows_per + r) * batch + t] = sum;
                }
            }
            sycl::group_barrier(item.get_group());
            if (local < rows_per * batch) {
                const int r = local / batch, t = local % batch;
                float sum = 0.0f;
                #pragma unroll
                for (int part = 0; part < sub_groups; ++part) sum += partial[(part * rows_per + r) * batch + t];
                auto projected = bf16_bits(sum * scale);
                if (is_second) {
                    const float value = rounded(bf16_value(projected) * (1.0f / float(streams)));
                    const float e = sycl::exp(-sycl::fabs(value));
                    const float correction = e / (1.0f + e);
                    projected = bf16_bits(value >= 0 ? sycl::fma(-value, correction, value) : value * correction);
                }
                (is_second ? second_output : first_output)[std::size_t(t) * (is_second ? second_rows : first_rows) + row + r] = projected;
            }
        });
    }); };
    if (prefetch.empty()) {
        if (tokens == 1) return submit.template operator()<1, false>();
        if (tokens == 2) return submit.template operator()<2, false>();
        if (tokens == 3) return submit.template operator()<3, false>();
        return submit.template operator()<4, false>();
    }
    if (tokens == 1) return submit.template operator()<1, true>();
    if (tokens == 2) return submit.template operator()<2, true>();
    if (tokens == 3) return submit.template operator()<3, true>();
    return submit.template operator()<4, true>();
}

sycl::event mix_decode_fused(sycl::queue& queue, StreamShape shape, std::uint16_t* residual,
    const std::uint16_t* inject_value, const std::uint16_t* inject_gates, const float* gain, float epsilon,
    ops::sycl_backend::PackedRowView inject_weights, ops::sycl_backend::PackedRowView down_weights,
    ops::sycl_backend::PackedRowView up_weights, int rank, std::uint16_t* normalized, float* rotated,
    std::uint16_t* inject, std::uint16_t* low_rank, std::uint16_t* output, std::uint32_t* counters,
    const sycl::event& dependency) {
    validate(shape);
    const int signs_width = shape.streams * shape.width;
    if (!residual || !gain || !down_weights.signs || !normalized || !rotated || !inject || !low_rank || !output ||
        !counters || !(epsilon > 0.0f) || shape.tokens > 4 || shape.streams != 4 || shape.width % 512 != 0 ||
        shape.width > 4096 || bool(inject_value) != bool(inject_gates) || inject_weights.width != signs_width ||
        down_weights.width != signs_width || up_weights.width != 256 || rank != 256 || signs_width % 256 != 0 ||
        !inject_weights.codes || !down_weights.codes || !up_weights.codes || inject_weights.tiled ||
        down_weights.tiled || up_weights.tiled || up_weights.signs)
        throw std::invalid_argument("Invalid fused decode mixer");
    constexpr int lanes = 256, subgroup_width = 16, per_lane = 512 / subgroup_width, teams = 4, team_threads = 64;
    constexpr int team_subgroups = 4;
    const int streams_count = shape.streams, width = shape.width, full = signs_width;
    const int control_rows = streams_count + rank;
    const int groups = std::max({(control_rows + teams - 1) / teams, shape.tokens * shape.streams, std::min(128, (width + 15) / 16)});
    const bool inject_flag = inject_value != nullptr;
    const bool no_prefetch = std::getenv("SHIFTER_B70_MIX_NOPF") != nullptr;
    const std::uint64_t prefetch_delay = std::getenv("SHIFTER_B70_MIX_PFDELAY") ? std::strtoull(std::getenv("SHIFTER_B70_MIX_PFDELAY"), nullptr, 10) : 2500;
    const auto submit = [&]<int batch>() { return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<float> partials(sycl::range<1>{lanes}, h);
        sycl::local_accessor<std::uint16_t> staged(sycl::range<1>{4096}, h);
        sycl::local_accessor<float, 1> team_partial(sycl::range<1>(teams * team_subgroups * batch), h);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(groups) * lanes}, {lanes}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(subgroup_width)]] {
            const int lane = item.get_local_linear_id();
            const auto row = item.get_group_linear_id();
            const auto subgroup = item.get_sub_group();
            const int sub = int(subgroup.get_group_linear_id()), sub_lane = int(subgroup.get_local_linear_id());
            if (!no_prefetch && row >= std::size_t(shape.tokens) * streams_count) {
                // Pull this group's phase-2 and phase-3 weights into L2 while phase 1 computes: the later phases
                // then read from cache instead of waiting on DRAM after each barrier. Wait first so phase 1's own
                // small loads are not queued behind the prefetch traffic.
                namespace exp = sycl::ext::oneapi::experimental;
                const auto started = __builtin_IB_read_cycle_counter();
                while (__builtin_IB_read_cycle_counter() - started < prefetch_delay) {}
                const int team = sub / team_subgroups, team_lane = (sub % team_subgroups) * subgroup_width + sub_lane;
                const auto control = std::size_t(row) * teams + team;
                if (control < std::size_t(control_rows)) {
                    const bool is_down = control >= std::size_t(streams_count);
                    const auto bank_row = is_down ? control - streams_count : control;
                    const auto* base = (is_down ? down_weights.codes : inject_weights.codes) + bank_row * full;
                    exp::prefetch(base + team_lane * 64, std::size_t(64), exp::properties{exp::prefetch_hint_L2});
                    exp::prefetch(base + (team_lane + 64) * 64, std::size_t(64), exp::properties{exp::prefetch_hint_L2});
                }
                for (int channel = int(row) * (lanes / subgroup_width) + sub; channel < width; channel += groups * (lanes / subgroup_width)) {
                    const auto weight_row = std::size_t(sub_lane / 4) * width + channel;
                    exp::prefetch(up_weights.codes + weight_row * rank + (sub_lane % 4) * 64, std::size_t(64),
                                  exp::properties{exp::prefetch_hint_L2});
                }
            }
            // Phase 1: normalize (+inject) and rotate one (token, stream) row per group.
            if (row < std::size_t(shape.tokens) * streams_count) {
                const auto token = row / streams_count;
                const auto offset = row * width, gain_offset = (row % streams_count) * width;
                float inject_gain = 0.0f;
                if (inject_flag) inject_gain = 2.0f * rounded(sigmoid(rounded(bf16_value(inject_gates[row]) / streams_count)));
                float sum = 0.0f;
                for (int channel = lane; channel < width; channel += lanes) {
                    std::uint16_t bits = residual[offset + channel];
                    if (inject_flag) {
                        const float update = rounded(inject_gain * bf16_value(inject_value[token * width + channel]));
                        bits = bf16_bits(bf16_value(bits) + update);
                        residual[offset + channel] = bits;
                    }
                    const float x = bf16_value(bits);
                    sum = sycl::fma(x, x, sum);
                }
                const float total = ops::sycl_backend::ordered_sum<lanes>(item, partials, sum);
                const float inverse = 1.0f / sycl::sqrt(total / width + epsilon);
                for (int channel = lane; channel < width; channel += lanes) {
                    const auto bits = bf16_bits(bf16_value(residual[offset + channel]) * inverse *
                                                (1.0f + gain[gain_offset + channel]));
                    normalized[offset + channel] = bits;
                    staged[channel] = bits;
                }
                sycl::group_barrier(item.get_group());
                if (sub < width / 512) {
                    float values[per_lane];
                    #pragma unroll
                    for (int i = 0; i < per_lane; ++i) {
                        const int channel = sub * 512 + i * subgroup_width + sub_lane;
                        values[i] = bf16_value(staged[channel]) * float(down_weights.signs[gain_offset + channel]);
                    }
                    #pragma unroll
                    for (int step = 1; step < subgroup_width; step *= 2) {
                        #pragma unroll
                        for (int i = 0; i < per_lane; ++i) {
                            const float other = sycl::permute_group_by_xor(subgroup, values[i], step);
                            values[i] = (sub_lane & step) ? other - values[i] : values[i] + other;
                        }
                    }
                    #pragma unroll
                    for (int step = 1; step < per_lane; step *= 2) {
                        #pragma unroll
                        for (int i = 0; i < per_lane; ++i) {
                            if (!(i & step)) {
                                const float left = values[i], right = values[i + step];
                                values[i] = left + right;
                                values[i + step] = left - right;
                            }
                        }
                    }
                    #pragma unroll
                    for (int i = 0; i < per_lane; ++i)
                        rotated[offset + sub * 512 + i * subgroup_width + sub_lane] = values[i] * 0.04419417382415922f;
                }
            }
            ops::sycl_backend::grid_barrier(item, counters, 0, groups);
            // Phase 2: control projections, one row per team of four sub-groups.
            {
                const int team = sub / team_subgroups, team_sub = sub % team_subgroups;
                const auto control = std::size_t(row) * teams + team;
                const bool active = control < std::size_t(control_rows);
                const bool is_down = control >= std::size_t(streams_count);
                const auto bank_row = is_down ? control - streams_count : control;
                const auto bank = is_down ? down_weights : inject_weights;
                const int output_stride = is_down ? rank : streams_count;
                auto* control_output = is_down ? low_rank : inject;
                float acc[batch]{};
                if (active) {
                    const auto* codes = reinterpret_cast<const sycl::uchar16*>(bank.codes + bank_row * full);
                    const int vectors = full / 16;
                    for (int v = team_sub * subgroup_width + sub_lane; v < vectors; v += team_threads) {
                        const sycl::uchar16 packed = codes[v];
                        float w[16];
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) w[j] = float(std::int8_t(packed[j]));
                        #pragma unroll
                        for (int token = 0; token < batch; ++token) {
                            const auto* x = reinterpret_cast<const sycl::float4*>(rotated + std::size_t(token) * full + std::size_t(v) * 16);
                            float part = 0.0f;
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const sycl::float4 xv = x[q];
                                part = sycl::fma(w[4 * q + 0], xv[0], part);
                                part = sycl::fma(w[4 * q + 1], xv[1], part);
                                part = sycl::fma(w[4 * q + 2], xv[2], part);
                                part = sycl::fma(w[4 * q + 3], xv[3], part);
                            }
                            acc[token] += part;
                        }
                    }
                }
                #pragma unroll
                for (int token = 0; token < batch; ++token) {
                    const float sum = sycl::reduce_over_group(subgroup, acc[token], sycl::plus<float>());
                    if (sub_lane == 0) team_partial[sub * batch + token] = sum;
                }
                sycl::group_barrier(item.get_group());
                if (active && team_sub == 0 && sub_lane < batch) {
                    float sum = 0.0f;
                    for (int part = 0; part < team_subgroups; ++part) sum += team_partial[(team * team_subgroups + part) * batch + sub_lane];
                    auto projected = bf16_bits(sum * bf16_value(bank.scales[bank_row]));
                    if (is_down) {
                        const float value = rounded(bf16_value(projected) * (1.0f / float(streams_count)));
                        const float e = sycl::exp(-sycl::fabs(value));
                        const float correction = e / (1.0f + e);
                        projected = bf16_bits(value >= 0 ? sycl::fma(-value, correction, value) : value * correction);
                    }
                    control_output[std::size_t(sub_lane) * output_stride + bank_row] = projected;
                }
            }
            ops::sycl_backend::grid_barrier(item, counters, 1, groups);
            // Phase 3: up projection and stream mix, one sub-group per channel.
            for (int channel = int(row) * (lanes / subgroup_width) + sub; channel < width; channel += groups * (lanes / subgroup_width)) {
                const int lane16 = sub_lane;
                float x[batch][16];
                #pragma unroll
                for (int token = 0; token < batch; ++token) {
                    const auto* source = reinterpret_cast<const sycl::ushort8*>(low_rank + std::size_t(token) * rank + lane16 * 16);
                    const sycl::ushort8 a = source[0], b = source[1];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) { x[token][j] = bf16_value(a[j]); x[token][8 + j] = bf16_value(b[j]); }
                }
                float mixed[batch]{};
                #pragma unroll
                for (int stream = 0; stream < 4; ++stream) {
                    const auto weight_row = std::size_t(stream) * width + channel;
                    const sycl::uchar16 packed = reinterpret_cast<const sycl::uchar16*>(up_weights.codes + weight_row * rank)[lane16];
                    float w[16];
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) w[j] = float(std::int8_t(packed[j]));
                    const float scale = bf16_value(up_weights.scales[weight_row]);
                    #pragma unroll
                    for (int token = 0; token < batch; ++token) {
                        float part = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) part = sycl::fma(w[j], x[token][j], part);
                        const float sum = sycl::reduce_over_group(subgroup, part, sycl::plus<float>());
                        const float logit = rounded(sum * scale);
                        const float gate = rounded(sigmoid(logit));
                        const auto source = (std::size_t(token) * 4 + stream) * width + channel;
                        mixed[token] += rounded(gate * bf16_value(normalized[source]));
                    }
                }
                if (sub_lane == 0) {
                    #pragma unroll
                    for (int token = 0; token < batch; ++token)
                        output[std::size_t(token) * width + channel] = bf16_bits(mixed[token] / 4.0f);
                }
            }
            ops::sycl_backend::grid_finish(item, counters, 2, groups);
        });
    }); };
    if (shape.tokens == 1) return submit.template operator()<1>();
    if (shape.tokens == 2) return submit.template operator()<2>();
    if (shape.tokens == 3) return submit.template operator()<3>();
    return submit.template operator()<4>();
}

sycl::event activate_hc_down(sycl::queue& queue, std::uint16_t* projected, std::size_t count,
                            int streams, const sycl::event& dependency) {
    if (!projected || !count || streams <= 0) throw std::invalid_argument("Invalid Qwen4 HC control");
    const float scale = 1.0f / float(streams);
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{count}, [=](sycl::id<1> i) {
            const float value = rounded(bf16_value(projected[i]) * scale);
            // Evaluate the small correction directly on the positive side.
            // Rounding 1 + exp(-value) first can put SiLU on the wrong side of a BF16 midpoint.
            const float exp_negative_magnitude = sycl::exp(-sycl::fabs(value));
            const float correction = exp_negative_magnitude / (1.0f + exp_negative_magnitude);
            const float activated = value >= 0 ? sycl::fma(-value, correction, value) : value * correction;
            projected[i] = bf16_bits(activated);
        });
    });
}

sycl::event mix_streams(sycl::queue& queue, StreamShape shape, const std::uint16_t* normalized,
                        const std::uint16_t* logits, std::uint16_t* output, const sycl::event& dependency) {
    validate(shape);
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{std::size_t(shape.tokens) * shape.width}, [=](sycl::id<1> index) {
            const auto i = index[0];
            const auto first = (i / shape.width) * shape.streams * shape.width + i % shape.width;
            float sum = 0.0f;
            for (int stream = 0; stream < shape.streams; ++stream) {
                const auto offset = first + stream * shape.width;
                const float gate = rounded(sigmoid(bf16_value(logits[offset])));
                sum += rounded(gate * bf16_value(normalized[offset]));
            }
            output[i] = bf16_bits(sum / shape.streams);
        });
    });
}

sycl::event mix_sq8_up(sycl::queue& queue, StreamShape shape, const std::uint16_t* normalized,
                       const std::uint16_t* low_rank, ops::sycl_backend::PackedRowView weights,
                       std::uint16_t* output, const sycl::event& dependency,
                       const ops::sycl_backend::PrefetchJob& prefetch) {
    validate(shape);
    if (!normalized || !low_rank || !weights.codes || !weights.scales || !output ||
        weights.width != 256 || weights.signs || weights.tiled)
        throw std::invalid_argument("Invalid fused Qwen4 SQ8 stream mix");
    constexpr int lanes = 16, octet = 8, rank = 256;
    static const bool float_up = std::getenv("SHIFTER_B70_MIXUP_F32") != nullptr;
    if (shape.tokens <= 4 && shape.streams == 4 && !float_up) {
        // The float kernel below is issue-bound: a sub-group per channel makes all 16 lanes repeat the gate
        // arithmetic and a reduction per (stream, token). Here a lane owns a channel instead: a 64-lane work-group
        // covers 16 channels with one sub-group per stream, each lane streams its own 256-byte weight row (16
        // vector loads) and takes int8 dot products (dp4a) with the low-rank vector, quantized once per token
        // (max-abs scale) into work-group local memory, so the gate arithmetic runs once per lane.
        const auto submit = [&]<int batch, bool carry>() { return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, dependency);
            sycl::local_accessor<sycl::uint4, 1> codes(sycl::range<1>{std::size_t(4) * batch * (rank / 16)}, h);
            sycl::local_accessor<float, 1> partial(sycl::range<1>{std::size_t(4) * batch * lanes}, h);
            const std::size_t groups = (std::size_t(shape.width) + lanes - 1) / lanes;
            h.parallel_for(sycl::nd_range<1>{{(groups + (carry ? prefetch.groups(64) : 0)) * 64}, {64}},
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
                const int local = int(item.get_local_linear_id());
                if constexpr (carry) {
                    if (item.get_group_linear_id() >= groups) {
                        ops::sycl_backend::issue_prefetch(prefetch, (item.get_group_linear_id() - groups) * 64 + local);
                        return;
                    }
                }
                const int stream = local / lanes, lane = local % lanes;
                const std::size_t channel = item.get_group_linear_id() * lanes + lane;
                const bool valid = channel < std::size_t(shape.width);
                const auto subgroup = item.get_sub_group();
                sycl::uint4 weight[16];
                float scale = 0.0f;
                float stream_value[batch];
                if (valid) {
                    const auto row = std::size_t(stream) * shape.width + channel;
                    const auto* source = reinterpret_cast<const sycl::uint4*>(weights.codes + row * rank);
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) weight[i] = source[i];
                    scale = bf16_value(weights.scales[row]);
                    #pragma unroll
                    for (int token = 0; token < batch; ++token)
                        stream_value[token] = bf16_value(normalized[(std::size_t(token) * 4 + stream) * shape.width + channel]);
                }
                // Quantize the low-rank vector of every token inside this sub-group (16 values per lane).
                float act_scale[batch];
                #pragma unroll
                for (int token = 0; token < batch; ++token) {
                    const auto* source = reinterpret_cast<const sycl::ushort8*>(low_rank + std::size_t(token) * rank + lane * 16);
                    const sycl::ushort8 a = source[0], b = source[1];
                    float x[16];
                    float peak = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        x[j] = bf16_value(a[j]); x[8 + j] = bf16_value(b[j]);
                        peak = sycl::fmax(peak, sycl::fmax(sycl::fabs(x[j]), sycl::fabs(x[8 + j])));
                    }
                    peak = sycl::reduce_over_group(subgroup, peak, sycl::maximum<float>());
                    const float inverse = peak > 0.0f ? 127.0f / peak : 0.0f;
                    act_scale[token] = peak / 127.0f;
                    sycl::uint4 packed[1];
                    #pragma unroll
                    for (int word = 0; word < 4; ++word) {
                        std::uint32_t value = 0;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int q = int(sycl::clamp(sycl::rint(x[4 * word + k] * inverse), -127.0f, 127.0f));
                            value |= std::uint32_t(q & 0xff) << (8 * k);
                        }
                        packed[0][word] = value;
                    }
                    codes[(stream * batch + token) * (rank / 16) + lane] = packed[0];
                }
                sycl::group_barrier(subgroup);
                float contribution[batch];
                if (valid) {
                    int sum[batch];
                    #pragma unroll
                    for (int token = 0; token < batch; ++token) sum[token] = 0;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        #pragma unroll
                        for (int token = 0; token < batch; ++token) {
                            const sycl::uint4 a = codes[(stream * batch + token) * (rank / 16) + i];
                            sum[token] = ops::sycl_backend::dp4a(std::int32_t(weight[i].x()), std::int32_t(a.x()), sum[token]);
                            sum[token] = ops::sycl_backend::dp4a(std::int32_t(weight[i].y()), std::int32_t(a.y()), sum[token]);
                            sum[token] = ops::sycl_backend::dp4a(std::int32_t(weight[i].z()), std::int32_t(a.z()), sum[token]);
                            sum[token] = ops::sycl_backend::dp4a(std::int32_t(weight[i].w()), std::int32_t(a.w()), sum[token]);
                        }
                    }
                    #pragma unroll
                    for (int token = 0; token < batch; ++token) {
                        const float logit = rounded(float(sum[token]) * act_scale[token] * scale);
                        const float gate = rounded(sigmoid(logit));
                        contribution[token] = rounded(gate * stream_value[token]);
                    }
                } else {
                    #pragma unroll
                    for (int token = 0; token < batch; ++token) contribution[token] = 0.0f;
                }
                #pragma unroll
                for (int token = 0; token < batch; ++token) partial[(stream * batch + token) * lanes + lane] = contribution[token];
                sycl::group_barrier(item.get_group());
                if (stream == 0 && valid) {
                    #pragma unroll
                    for (int token = 0; token < batch; ++token) {
                        float mixed = 0.0f;
                        #pragma unroll
                        for (int other = 0; other < 4; ++other) mixed += partial[(other * batch + token) * lanes + lane];
                        output[std::size_t(token) * shape.width + channel] = bf16_bits(mixed / 4.0f);
                    }
                }
            });
        }); };
        if (prefetch.empty()) {
            if (shape.tokens == 1) return submit.template operator()<1, false>();
            if (shape.tokens == 2) return submit.template operator()<2, false>();
            if (shape.tokens == 3) return submit.template operator()<3, false>();
            return submit.template operator()<4, false>();
        }
        if (shape.tokens == 1) return submit.template operator()<1, true>();
        if (shape.tokens == 2) return submit.template operator()<2, true>();
        if (shape.tokens == 3) return submit.template operator()<3, true>();
        return submit.template operator()<4, true>();
    }
    if (shape.tokens <= 4 && shape.streams == 4) {
        // One sub-group per channel serves every token: a lane owns 16 of the 256 rank columns, so each
        // stream's weight row is a single coalesced 16-byte load per lane. (Hoisting every load to the kernel
        // start and a reduce-scatter formulation were both measured slower on the B70.)
        const auto submit = [&]<int batch>() { return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, dependency);
            h.parallel_for(sycl::nd_range<1>{{std::size_t(shape.width) * lanes}, {lanes}},
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
                const auto channel = item.get_group_linear_id();
                const auto subgroup = item.get_sub_group();
                const int lane = int(subgroup.get_local_linear_id());
                float x[batch][16];
                #pragma unroll
                for (int token = 0; token < batch; ++token) {
                    const auto* source = reinterpret_cast<const sycl::ushort8*>(low_rank + std::size_t(token) * rank + lane * 16);
                    const sycl::ushort8 a = source[0], b = source[1];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) { x[token][j] = bf16_value(a[j]); x[token][8 + j] = bf16_value(b[j]); }
                }
                float mixed[batch]{};
                #pragma unroll
                for (int stream = 0; stream < 4; ++stream) {
                    const auto row = std::size_t(stream) * shape.width + channel;
                    const sycl::uchar16 packed = reinterpret_cast<const sycl::uchar16*>(weights.codes + row * rank)[lane];
                    float w[16];
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) w[j] = float(std::int8_t(packed[j]));
                    const float scale = bf16_value(weights.scales[row]);
                    #pragma unroll
                    for (int token = 0; token < batch; ++token) {
                        float part = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) part = sycl::fma(w[j], x[token][j], part);
                        const float sum = sycl::reduce_over_group(subgroup, part, sycl::plus<float>());
                        const float logit = rounded(sum * scale);
                        const float gate = rounded(sigmoid(logit));
                        const auto source = (std::size_t(token) * 4 + stream) * shape.width + channel;
                        mixed[token] += rounded(gate * bf16_value(normalized[source]));
                    }
                }
                if (lane == 0) {
                    #pragma unroll
                    for (int token = 0; token < batch; ++token)
                        output[std::size_t(token) * shape.width + channel] = bf16_bits(mixed[token] / 4.0f);
                }
            });
        }); };
        if (shape.tokens == 1) return submit.template operator()<1>();
        if (shape.tokens == 2) return submit.template operator()<2>();
        if (shape.tokens == 3) return submit.template operator()<3>();
        return submit.template operator()<4>();
    }
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        const auto outputs = std::size_t(shape.tokens) * shape.width;
        h.parallel_for(sycl::nd_range<1>{{outputs * lanes}, {lanes}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const auto index = item.get_group_linear_id();
            const auto token = index / shape.width;
            const auto channel = index % shape.width;
            const int lane = item.get_local_linear_id();
            const auto subgroup = item.get_sub_group();
            float mixed = 0.0f;
            for (int stream = 0; stream < shape.streams; ++stream) {
                const auto row = std::size_t(stream) * shape.width + channel;
                float even0 = 0.0f, odd0 = 0.0f, even1 = 0.0f, odd1 = 0.0f;
                for (int offset = 0; offset < octet; ++offset) {
                    const int c0 = lane * octet + offset, c1 = (lane + lanes) * octet + offset;
                    const float w0 = float(int(weights.codes[row * rank + c0] ^ 128) - 128);
                    const float w1 = float(int(weights.codes[row * rank + c1] ^ 128) - 128);
                    const float x0 = bf16_value(low_rank[token * rank + c0]);
                    const float x1 = bf16_value(low_rank[token * rank + c1]);
                    if (offset & 1) {
                        odd0 = sycl::fma(w0, x0, odd0); odd1 = sycl::fma(w1, x1, odd1);
                    } else {
                        even0 = sycl::fma(w0, x0, even0); even1 = sycl::fma(w1, x1, even1);
                    }
                }
                float sum = (even0 + odd0) + (even1 + odd1);
                for (int shift = 8; shift > 0; shift /= 2)
                    sum += sycl::permute_group_by_xor(subgroup, sum, shift);
                if (lane == 0) {
                    const float logit = rounded(sum * bf16_value(weights.scales[row]));
                    const float gate = rounded(sigmoid(logit));
                    const auto source = (token * shape.streams + stream) * shape.width + channel;
                    mixed += rounded(gate * bf16_value(normalized[source]));
                }
            }
            if (lane == 0) output[index] = bf16_bits(mixed / shape.streams);
        });
    });
}

sycl::event normalize_mtp_input(sycl::queue& queue, const std::uint16_t* input,
                                const std::uint16_t* gain, int rows, int width, float epsilon,
                                std::uint16_t* output, const sycl::event& dependency) {
    if (!input || !gain || !output || rows <= 0 || width <= 0 || !(epsilon > 0.0f))
        throw std::invalid_argument("Invalid Qwen4 MTP normalization operands");
    constexpr int lanes = 256;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<float> partials(sycl::range<1>{lanes}, h);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(rows) * lanes}, {lanes}}, [=](sycl::nd_item<1> item) {
            const int lane = item.get_local_linear_id();
            const auto base = item.get_group_linear_id() * width;
            float sum = 0.0f;
            for (int col = lane; col < width; col += lanes) {
                const float value = bf16_value(input[base + col]);
                sum = sycl::fma(value, value, sum);
            }
            const float total = ops::sycl_backend::ordered_sum<lanes>(item, partials, sum);
            const float inverse = 1.0f / sycl::sqrt(total / width + epsilon);
            for (int col = lane; col < width; col += lanes)
                output[base + col] = bf16_bits(bf16_value(input[base + col]) * inverse * (1.0f + bf16_value(gain[col])));
        });
    });
}

sycl::event add_mtp_embedding(sycl::queue& queue, StreamShape shape, const std::uint16_t* embedding,
                              std::uint16_t* streams, const sycl::event& dependency) {
    validate(shape);
    if (!embedding || !streams) throw std::invalid_argument("Invalid Qwen4 MTP stream operands");
    const auto count = std::size_t(shape.tokens) * shape.streams * shape.width;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{count}, [=](sycl::id<1> index) {
            const auto i = index[0];
            const auto token = i / (std::size_t(shape.streams) * shape.width);
            streams[i] = bf16_bits(bf16_value(streams[i]) + bf16_value(embedding[token * shape.width + i % shape.width]));
        });
    });
}

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
