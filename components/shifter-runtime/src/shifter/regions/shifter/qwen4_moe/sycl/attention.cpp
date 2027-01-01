#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/kernels/sycl/common/dp4a.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/attention.h"

#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/ordered_sum.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace shifter_native::models::qwen4_moe::sycl_backend {

void normalize_attention_rotary(std::uint16_t* values, const std::uint16_t* gain, int heads, int width,
                                int rotary, int position, float theta, float epsilon, std::span<const float> factors) {
    using ops::sycl_backend::bf16_bits;
    using ops::sycl_backend::bf16_value;
    const int half = rotary / 2;
    if (!factors.empty() && factors.size() != std::size_t(2 * half))
        throw std::invalid_argument("Invalid Qwen4 rotary factors");
    for (int head = 0; head < heads; ++head) {
        auto* row = values + head * width;
        float square = 0.0f;
        for (int col = 0; col < width; ++col) {
            const float x = bf16_value(row[col]);
            square = std::fma(x, x, square);
        }
        const float inverse = 1.0f / std::sqrt(square / width + epsilon);
        for (int col = 0; col < width; ++col)
            row[col] = bf16_bits(bf16_value(row[col]) * inverse * (1.0f + bf16_value(gain[col])));
        if (position == 0) continue;
        for (int col = 0; col < half; ++col) {
            float sine, cosine;
            if (factors.empty()) {
                const float angle = position * std::pow(theta, -2.0f * float(col) / rotary);
                sine = std::sin(angle); cosine = std::cos(angle);
            } else {
                sine = factors[2 * col]; cosine = factors[2 * col + 1];
            }
            const float a = bf16_value(row[col]), b = bf16_value(row[half + col]);
            row[col] = bf16_bits(std::fma(-b, sine, a * cosine));
            row[half + col] = bf16_bits(std::fma(a, sine, b * cosine));
        }
    }
}

// Dense copy of the gate half of the interleaved query/gate projection ([token][head][query 256 | gate 256] -> [token][head][256]).
// Only needed when a consumer cannot read the gate in place.
sycl::event copy_attention_gate(sycl::queue& queue, const std::uint16_t* projected_query_gate, std::uint16_t* gate,
                                int tokens, int query_heads, int width, const sycl::event& dependency) {
    if (!projected_query_gate || !gate || tokens <= 0 || query_heads <= 0 || width <= 0 || width % 8)
        throw std::invalid_argument("Invalid attention gate copy");
    const std::size_t vectors = std::size_t(tokens) * query_heads * (width / 8);
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{vectors}, [=](sycl::id<1> id) {
            const std::size_t index = id[0], per_row = std::size_t(width / 8);
            const std::size_t row = index / per_row, part = index % per_row;
            reinterpret_cast<sycl::uint4*>(gate + row * width)[part] =
                reinterpret_cast<const sycl::uint4*>(projected_query_gate + row * 2 * width + width)[part];
        });
    });
}

sycl::event prepare_attention_rows(sycl::queue& queue, const std::uint16_t* projected_query_gate,
    std::uint16_t* key, const std::uint16_t* query_gain, const std::uint16_t* key_gain,
    const float* rotary_factors, int tokens, int first, int query_heads, int kv_heads,
    int width, int rotary, float epsilon, std::uint16_t* query, std::uint16_t* gate,
    const sycl::event& dependency) {
    using ops::sycl_backend::bf16_bits;
    using ops::sycl_backend::bf16_value;
    // No query heads: only the keys are prepared (a draft layer that fills its cache and attends to nothing).
    if ((query_heads && (!projected_query_gate || !query_gain || !query)) || !key || !key_gain || !rotary_factors ||
        tokens <= 0 || first < 0 || query_heads < 0 || kv_heads <= 0 || width <= 0 ||
        rotary <= 0 || rotary % 2 || rotary > width || !(epsilon > 0.0f))
        throw std::invalid_argument("Invalid attention row preparation");
    // One sub-group per (token, head) row; each lane owns columns lane, lane+16, ... and, for the rotary
    // span, the partner column half+col, so no lane reads a value another lane writes after the reduction.
    const auto sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
    if (std::find(sizes.begin(), sizes.end(), std::size_t{16}) == sizes.end())
        throw std::runtime_error("Attention row preparation needs sub-group size 16");
    const std::size_t rows = std::size_t(tokens) * (query_heads + kv_heads);
    const bool classic = std::getenv("SHIFTER_B70_CLASSIC_ATTENTION_ROWS") != nullptr;
    if (!classic && width == 256 && rotary % 32 == 0 && rotary >= 32 && rotary <= width && ((rotary / 2) & (rotary / 2 - 1)) == 0) {
        // One sub-group per row; lane l owns the 16 contiguous columns 16 l ... 16 l + 15, so every access is a 32-byte vector
        // (the classic kernel below moves two bytes per lane and message). The rotary partner of a column (c, c + half) sits in the
        // lane `half / 16` positions away, which is fetched with a sub-group shuffle.
        const int partner_mask = rotary / 2 / 16;
        // Each sub-group owns kRowsPer consecutive rows and issues all of their loads before it computes: one row per sub-group kept
        // too few bytes in flight to cover the memory latency (about 40% of the bandwidth).
        static const int configured_rows = [] {
            const char* value = std::getenv("SHIFTER_B70_ATTENTION_ROWS_PER_GROUP");
            const int parsed = value ? std::atoi(value) : 4;
            return parsed == 1 || parsed == 2 || parsed == 4 || parsed == 8 ? parsed : 4;
        }();
        const int rows_per_group = rows >= 2048 ? configured_rows : 1;   // short decode windows have too few rows to batch
        const auto launch = [&]<int kRowsPer>() {
        const std::size_t groups = (rows + kRowsPer - 1) / kRowsPer;
        return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, dependency);
            h.parallel_for(sycl::nd_range<1>{{groups * 16}, {16}},
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto sg = item.get_sub_group();
                const int lane = int(item.get_local_linear_id());
                const std::size_t first_row = item.get_group_linear_id() * kRowsPer;
                sycl::uint4 raw[kRowsPer][2], gains[kRowsPer][2], gate_data[kRowsPer][2];
                #pragma unroll
                for (int r = 0; r < kRowsPer; ++r) {
                    const std::size_t row = first_row + r;
                    if (row >= rows) continue;
                    const auto token = row / (query_heads + kv_heads);
                    const int head = int(row % (query_heads + kv_heads));
                    const bool is_query = head < query_heads;
                    const auto base = is_query ? (token * query_heads + head) * width : (token * kv_heads + head - query_heads) * width;
                    const std::uint16_t* const src = (is_query ? projected_query_gate + 2 * base : key + base) + 16 * lane;
                    const std::uint16_t* const gain = (is_query ? query_gain : key_gain) + 16 * lane;
                    raw[r][0] = reinterpret_cast<const sycl::uint4*>(src)[0];
                    raw[r][1] = reinterpret_cast<const sycl::uint4*>(src)[1];
                    gains[r][0] = reinterpret_cast<const sycl::uint4*>(gain)[0];
                    gains[r][1] = reinterpret_cast<const sycl::uint4*>(gain)[1];
                    if (is_query && gate) {   // the gate half of the projection moves unchanged (a null gate is read in place)
                        const sycl::uint4* gate_in = reinterpret_cast<const sycl::uint4*>(projected_query_gate + 2 * base + width + 16 * lane);
                        gate_data[r][0] = gate_in[0];
                        gate_data[r][1] = gate_in[1];
                    }
                }
                #pragma unroll
                for (int r = 0; r < kRowsPer; ++r) {
                    const std::size_t row = first_row + r;
                    if (row >= rows) continue;
                    const auto token = row / (query_heads + kv_heads);
                    const int head = int(row % (query_heads + kv_heads));
                    const bool is_query = head < query_heads;
                    const auto base = is_query ? (token * query_heads + head) * width : (token * kv_heads + head - query_heads) * width;
                    std::uint16_t* const dst = (is_query ? query + base : key + base) + 16 * lane;
                    if (is_query && gate) {
                        sycl::uint4* gate_out = reinterpret_cast<sycl::uint4*>(gate + base + 16 * lane);
                        gate_out[0] = gate_data[r][0];
                        gate_out[1] = gate_data[r][1];
                    }
                    float x[16];
                    float square = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 2; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            x[8 * i + 2 * j] = sycl::bit_cast<float>(std::uint32_t(raw[r][i][j]) << 16);
                            x[8 * i + 2 * j + 1] = sycl::bit_cast<float>(std::uint32_t(raw[r][i][j]) & 0xffff0000u);
                        }
                    #pragma unroll
                    for (int e = 0; e < 16; ++e) square = sycl::fma(x[e], x[e], square);
                    const float total = sycl::reduce_over_group(sg, square, sycl::plus<float>());
                    const float inverse = 1.0f / sycl::sqrt(total / width + epsilon);
                    float normalized[16];
                    #pragma unroll
                    for (int i = 0; i < 2; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float g0 = sycl::bit_cast<float>(std::uint32_t(gains[r][i][j]) << 16);
                            const float g1 = sycl::bit_cast<float>(std::uint32_t(gains[r][i][j]) & 0xffff0000u);
                            normalized[8 * i + 2 * j] = bf16_value(bf16_bits(x[8 * i + 2 * j] * inverse * (1.0f + g0)));
                            normalized[8 * i + 2 * j + 1] = bf16_value(bf16_bits(x[8 * i + 2 * j + 1] * inverse * (1.0f + g1)));
                        }
                    const bool rotate = first + int(token) != 0;
                    float result[16];
                    #pragma unroll
                    for (int e = 0; e < 16; ++e) result[e] = normalized[e];
                    if (rotate && rotary > 0) {
                        // Partner values (the lane half / 16 away) travel as packed pairs of BF16.
                        float partner[16];
                        #pragma unroll
                        for (int e = 0; e < 16; e += 2) {
                            const std::uint32_t pair = std::uint32_t(bf16_bits(normalized[e])) | (std::uint32_t(bf16_bits(normalized[e + 1])) << 16);
                            const std::uint32_t other = sycl::permute_group_by_xor(sg, pair, partner_mask);
                            partner[e] = sycl::bit_cast<float>(other << 16);
                            partner[e + 1] = sycl::bit_cast<float>(other & 0xffff0000u);
                        }
                        const int half = rotary / 2;
                        if (16 * lane < rotary) {
                            const bool first_half = 16 * lane < half;
                            const int pair_col = 16 * lane - (first_half ? 0 : half);   // the column of the first element of the pair
                            const float* factors = rotary_factors + token * rotary + 2 * pair_col;
                            #pragma unroll
                            for (int e = 0; e < 16; ++e) {
                                const float sine = factors[2 * e], cosine = factors[2 * e + 1];
                                result[e] = first_half ? sycl::fma(-partner[e], sine, normalized[e] * cosine)
                                                       : sycl::fma(partner[e], sine, normalized[e] * cosine);
                            }
                        }
                    }
                    sycl::uint4 out[2];
                    #pragma unroll
                    for (int i = 0; i < 2; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            out[i][j] = std::uint32_t(bf16_bits(result[8 * i + 2 * j])) | (std::uint32_t(bf16_bits(result[8 * i + 2 * j + 1])) << 16);
                    reinterpret_cast<sycl::uint4*>(dst)[0] = out[0];
                    reinterpret_cast<sycl::uint4*>(dst)[1] = out[1];
                }
            });
        });
        };
        switch (rows_per_group) {
            case 1: return launch.template operator()<1>();
            case 2: return launch.template operator()<2>();
            case 8: return launch.template operator()<8>();
            default: return launch.template operator()<4>();
        }
    }
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{{rows * 16}, {16}},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const auto row = item.get_group_linear_id(), token = row / (query_heads + kv_heads);
            const int lane = int(item.get_local_linear_id());
            const int head = int(row % (query_heads + kv_heads));
            const bool is_query = head < query_heads;
            const auto base = is_query ? (token * query_heads + head) * width :
                (token * kv_heads + head - query_heads) * width;
            auto* dst = is_query ? query + base : key + base;
            const auto* src = is_query ? projected_query_gate + 2 * base : key + base;
            const auto* gain = is_query ? query_gain : key_gain;
            float square = 0.0f;
            for (int col = lane; col < width; col += 16) {
                const float x = bf16_value(src[col]);
                square = sycl::fma(x, x, square);
            }
            const float total = sycl::reduce_over_group(item.get_sub_group(), square, sycl::plus<float>());
            const float inverse = 1.0f / sycl::sqrt(total / width + epsilon);
            const auto normalized = [&](int col) {
                return bf16_value(bf16_bits(bf16_value(src[col]) * inverse * (1.0f + bf16_value(gain[col]))));
            };
            const int half = rotary / 2;
            const bool rotate = first + int(token) != 0;
            // Reads of `src` finished above (reduce_over_group is a sub-group synchronization point).
            for (int col = lane; col < width; col += 16) {
                if (is_query && gate) gate[base + col] = projected_query_gate[2 * base + width + col];
                if (rotate && col >= half && col < rotary) continue;  // written with its partner below
                float x = normalized(col);
                if (rotate && col < half) {
                    const float y = normalized(half + col);
                    const float sine = rotary_factors[token * rotary + 2 * col];
                    const float cosine = rotary_factors[token * rotary + 2 * col + 1];
                    dst[col] = bf16_bits(sycl::fma(-y, sine, x * cosine));
                    dst[half + col] = bf16_bits(sycl::fma(x, sine, y * cosine));
                } else {
                    dst[col] = bf16_bits(x);
                }
            }
        });
    });
}

sycl::event attend_window(sycl::queue& queue, AttentionWindow input, Bf16KvCache cache,
                          std::uint16_t* output, const sycl::event& dependency) {
    using ops::sycl_backend::bf16_bits;
    using ops::sycl_backend::bf16_value;
    constexpr int lanes = 32, channels_per_lane = 8;
    if (!input.query || !input.key || !input.value || !input.gate ||
        !cache.key || !cache.value || !output ||
        input.tokens <= 0 || input.frontier < 0 || input.tokens > cache.capacity ||
        input.frontier > cache.capacity - input.tokens ||
        input.kv_heads <= 0 || input.query_heads <= 0 || input.query_heads % input.kv_heads != 0 ||
        input.head_width <= 0 || input.head_width > lanes * channels_per_lane ||
        (input.selected && input.selected_stride <= 0) || input.selected_blocks)
        throw std::invalid_argument("Invalid Qwen4 BF16 attention window");

    const auto kv_stride = std::size_t(input.kv_heads) * input.head_width;
    const auto query_rows = std::size_t(input.tokens) * input.query_heads;
    const auto cache_begin = std::size_t(input.frontier) * kv_stride;
    const auto append = queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{std::size_t(input.tokens) * kv_stride}, [=](sycl::id<1> i) {
            cache.key[cache_begin + i[0]] = input.key[i];
            cache.value[cache_begin + i[0]] = input.value[i];
        });
    });

    const float scale = 1.0f / std::sqrt(float(input.head_width));
    const auto subgroup_sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
    if (input.tokens >= 128 && std::find(subgroup_sizes.begin(), subgroup_sizes.end(), std::size_t{32}) != subgroup_sizes.end()) {
        return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, append);
            h.parallel_for(sycl::nd_range<1>{{query_rows * lanes}, {lanes}},
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
                const auto query_row = item.get_group_linear_id();
                const auto token = query_row / input.query_heads;
                const auto qhead = query_row % input.query_heads;
                const auto kv_head = qhead / (input.query_heads / input.kv_heads);
                const auto base = query_row * input.head_width;
                const int lane = item.get_local_linear_id();
                const int visible = input.frontier + int(token) + 1;
                const int extent = input.selected ? input.selected_stride : visible;
                float maximum = -std::numeric_limits<float>::infinity(), denominator = 0.0f;
                float sums[channels_per_lane]{};
                for (int i = 0; i < extent; ++i) {
                    const int position = input.selected ? input.selected[token * input.selected_stride + i] : i;
                    if (position < 0 || position >= visible) continue;
                    const auto src = std::size_t(position) * kv_stride + kv_head * input.head_width;
                    float dot = 0.0f;
                    for (int col = lane; col < input.head_width; col += lanes)
                        dot = sycl::fma(bf16_value(input.query[base + col]), bf16_value(cache.key[src + col]), dot);
                    for (int shift = 16; shift > 0; shift /= 2)
                        dot += sycl::permute_group_by_xor(item.get_sub_group(), dot, shift);
                    const float score = scale * dot;
                    const float next = sycl::fmax(maximum, score);
                    const float prior = sycl::exp(maximum - next), current = sycl::exp(score - next);
                    for (int col = lane; col < input.head_width; col += lanes)
                        sums[col / lanes] = sycl::fma(current, bf16_value(cache.value[src + col]), prior * sums[col / lanes]);
                    denominator = prior * denominator + current;
                    maximum = next;
                }
                for (int col = lane; col < input.head_width; col += lanes) {
                    const float attention = denominator ? sums[col / lanes] / denominator : 0.0f;
                    const float gate = 1.0f / (1.0f + sycl::exp(-bf16_value(input.gate[base + col])));
                    output[base + col] = bf16_bits(bf16_value(bf16_bits(attention)) * bf16_value(bf16_bits(gate)));
                }
            });
        });
    }
    if (input.tokens >= 128 && std::find(subgroup_sizes.begin(), subgroup_sizes.end(), std::size_t{16}) != subgroup_sizes.end()) {
        constexpr int physical_lanes = 16;
        return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, append);
            h.parallel_for(sycl::nd_range<1>{{query_rows * physical_lanes}, {physical_lanes}},
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(physical_lanes)]] {
                const auto query_row = item.get_group_linear_id();
                const auto token = query_row / input.query_heads;
                const auto qhead = query_row % input.query_heads;
                const auto kv_head = qhead / (input.query_heads / input.kv_heads);
                const auto base = query_row * input.head_width;
                const int lane = item.get_local_linear_id();
                const int visible = input.frontier + int(token) + 1;
                const int extent = input.selected ? input.selected_stride : visible;
                float maximum = -std::numeric_limits<float>::infinity(), denominator = 0.0f;
                float sums0[channels_per_lane]{}, sums1[channels_per_lane]{};
                for (int i = 0; i < extent; ++i) {
                    const int position = input.selected ? input.selected[token * input.selected_stride + i] : i;
                    if (position < 0 || position >= visible) continue;
                    const auto src = std::size_t(position) * kv_stride + kv_head * input.head_width;
                    float dot0 = 0.0f, dot1 = 0.0f;
                    for (int col = lane; col < input.head_width; col += lanes)
                        dot0 = sycl::fma(bf16_value(input.query[base + col]), bf16_value(cache.key[src + col]), dot0);
                    for (int col = lane + physical_lanes; col < input.head_width; col += lanes)
                        dot1 = sycl::fma(bf16_value(input.query[base + col]), bf16_value(cache.key[src + col]), dot1);
                    float dot = dot0 + dot1;
                    const auto subgroup = item.get_sub_group();
                    for (int shift = 8; shift > 0; shift /= 2)
                        dot += sycl::permute_group_by_xor(subgroup, dot, shift);
                    const float score = scale * dot;
                    const float next_maximum = sycl::fmax(maximum, score);
                    const float prior = sycl::exp(maximum - next_maximum);
                    const float current = sycl::exp(score - next_maximum);
                    for (int col = lane; col < input.head_width; col += lanes)
                        sums0[col / lanes] = sycl::fma(current, bf16_value(cache.value[src + col]), prior * sums0[col / lanes]);
                    for (int col = lane + physical_lanes; col < input.head_width; col += lanes)
                        sums1[col / lanes] = sycl::fma(current, bf16_value(cache.value[src + col]), prior * sums1[col / lanes]);
                    denominator = prior * denominator + current;
                    maximum = next_maximum;
                }
                for (int half = 0; half < 2; ++half)
                    for (int col = lane + half * physical_lanes; col < input.head_width; col += lanes) {
                        const float sum = half ? sums1[col / lanes] : sums0[col / lanes];
                        const float attention = denominator ? sum / denominator : 0.0f;
                        const float gate = 1.0f / (1.0f + sycl::exp(-bf16_value(input.gate[base + col])));
                        output[base + col] = bf16_bits(bf16_value(bf16_bits(attention)) * bf16_value(bf16_bits(gate)));
                    }
            });
        });
    }
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, append);
        sycl::local_accessor<float> partials(sycl::range<1>{lanes}, h);
        h.parallel_for(sycl::nd_range<1>{{query_rows * lanes}, {lanes}}, [=](sycl::nd_item<1> item) {
            const auto query_row = item.get_group_linear_id();
            const auto token = query_row / input.query_heads;
            const auto qhead = query_row % input.query_heads;
            const auto kv_head = qhead / (input.query_heads / input.kv_heads);
            const auto base = query_row * input.head_width;
            const auto lane = item.get_local_linear_id();
            const int visible = input.frontier + int(token) + 1;
            const int extent = input.selected ? input.selected_stride : visible;

            float maximum = -std::numeric_limits<float>::infinity(), denominator = 0.0f;
            float sums[channels_per_lane]{};
            for (int i = 0; i < extent; ++i) {
                const int position = input.selected ? input.selected[token * input.selected_stride + i] : i;
                if (position < 0 || position >= visible) continue;
                const auto src = std::size_t(position) * kv_stride + kv_head * input.head_width;
                float dot = 0.0f;
                for (auto col = lane; col < std::size_t(input.head_width); col += lanes)
                    dot = sycl::fma(bf16_value(input.query[base + col]), bf16_value(cache.key[src + col]), dot);
                const float score = scale * ops::sycl_backend::ordered_sum<lanes>(item, partials, dot);
                const float next_maximum = sycl::fmax(maximum, score);
                const float prior = sycl::exp(maximum - next_maximum);
                const float current = sycl::exp(score - next_maximum);
                for (auto col = lane; col < std::size_t(input.head_width); col += lanes)
                    sums[col / lanes] = sycl::fma(current, bf16_value(cache.value[src + col]), prior * sums[col / lanes]);
                denominator = prior * denominator + current;
                maximum = next_maximum;
            }
            for (auto col = lane; col < std::size_t(input.head_width); col += lanes) {
                const float attention = denominator ? sums[col / lanes] / denominator : 0.0f;
                const float gate = 1.0f / (1.0f + sycl::exp(-bf16_value(input.gate[base + col])));
                output[base + col] = bf16_bits(bf16_value(bf16_bits(attention)) * bf16_value(bf16_bits(gate)));
            }
        });
    });
}

sycl::event attend_protected_window(sycl::queue& queue, AttentionWindow input,
    shifter_native::ops::sycl_backend::ProtectedVectorKv cache, ProtectedAttentionQuery query,
    std::uint16_t* output, const sycl::event& dependency, bool reference) {
    using ops::sycl_backend::bf16_bits;
    using ops::sycl_backend::bf16_value;
    constexpr int lanes = 32, width = 256, columns = 8;
    if (!input.query || !input.key || !input.value || !input.gate || !output || !query.codes ||
        !query.scales || !query.peak_indices || !query.residuals || input.head_width != width ||
        input.tokens <= 0 || input.kv_heads <= 0 || input.query_heads <= 0 ||
        input.query_heads % input.kv_heads || (input.selected && input.selected_stride <= 0) || input.selected_blocks)
        throw std::invalid_argument("Invalid protected attention window");
    sycl::event kv_ready, query_ready;
    if (input.tokens <= 4) {
        kv_ready = ops::sycl_backend::prepare_protected_query_and_kv(queue, input.query, input.key, input.value,
            input.tokens, input.query_heads, input.kv_heads, input.frontier, cache, query.codes, query.scales,
            query.peak_indices, query.residuals, dependency);
        query_ready = kv_ready;
    } else {
        kv_ready = ops::sycl_backend::append_protected_vector_kv(queue, input.key, input.value,
            input.tokens, input.kv_heads, input.frontier, cache, dependency);
        query_ready = ops::sycl_backend::prepare_protected_vector_query(queue, input.query,
            input.tokens * input.query_heads, query.codes, query.scales, query.peak_indices, query.residuals, dependency);
    }
    if (!reference) {
        constexpr int subgroups = 4, group = subgroups * lanes;
        const std::size_t rows = std::size_t(input.tokens) * input.query_heads;
        return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, kv_ready);
            if (input.tokens > 4) shifter_native::ops::sycl_backend::depends(h, query_ready);
            sycl::local_accessor<std::int32_t, 1> query_slm(sycl::range<1>(width / 4), h);
            sycl::local_accessor<float, 1> merge_sums(sycl::range<1>(subgroups * width), h);
            sycl::local_accessor<float, 1> merge_stats(sycl::range<1>(subgroups * 2), h);
            h.parallel_for(sycl::nd_range<1>{{rows * group}, {group}},
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
                const auto row = item.get_group_linear_id();
                const auto token = row / input.query_heads, head = row % input.query_heads;
                const int kv_head = int(head / (input.query_heads / input.kv_heads));
                const int local = int(item.get_local_linear_id());
                const int lane = local % lanes, owner = local / lanes;
                const auto subgroup = item.get_sub_group();
                const int visible = input.frontier + int(token) + 1;
                const int extent = input.selected ? input.selected_stride : visible;
                const auto base = row * width;
                if (local < width / 4)
                    query_slm[local] = reinterpret_cast<const std::int32_t*>(query.codes + base)[local];
                sycl::group_barrier(item.get_group());
                const float query_scale = query.scales[row], residual = query.residuals[row];
                const int peak = query.peak_indices[row];
                const int per_group = (extent + subgroups - 1) / subgroups;
                const int begin = owner * per_group, end = sycl::min(extent, begin + per_group);
                constexpr float negative_infinity = -std::numeric_limits<float>::infinity();
                float maximum = negative_infinity, denominator = 0.0f;
                float sums[columns]{};
                for (int block = begin; block < end; block += lanes) {
                    const int i = block + lane;
                    int position = -1;
                    if (i < end) position = input.selected ? input.selected[token * input.selected_stride + i] : i;
                    const bool valid = position >= 0 && position < visible;
                    const int safe = valid ? position : 0;
                    const auto kv_row = std::size_t(safe) * input.kv_heads + kv_head;
                    const auto* key_codes = cache.key_row(kv_row);
                    const auto* key_row = reinterpret_cast<const sycl::vec<std::uint32_t, 4>*>(key_codes);
                    int dot = 0;
                    #pragma unroll
                    for (int chunk = 0; chunk < width / 16; ++chunk) {
                        sycl::uint4 k;
                        k.load(0, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                            reinterpret_cast<const std::uint32_t*>(key_row + chunk)));   // the owner's rows are 4-byte aligned
                        dot = ops::sycl_backend::dp4a(query_slm[4 * chunk], sycl::bit_cast<std::int32_t>(std::uint32_t(k.x())), dot);
                        dot = ops::sycl_backend::dp4a(query_slm[4 * chunk + 1], sycl::bit_cast<std::int32_t>(std::uint32_t(k.y())), dot);
                        dot = ops::sycl_backend::dp4a(query_slm[4 * chunk + 2], sycl::bit_cast<std::int32_t>(std::uint32_t(k.z())), dot);
                        dot = ops::sycl_backend::dp4a(query_slm[4 * chunk + 3], sycl::bit_cast<std::int32_t>(std::uint32_t(k.w())), dot);
                    }
                    const float key_scale = float(cache.key_scale[kv_row]);
                    float score = sycl::fma(query_scale * key_scale, float(dot), 0.0f);
                    score = sycl::fma(residual, float(key_codes[peak]) * key_scale, score);
                    score *= 0x1p-4f;
                    if (!valid) score = negative_infinity;
                    const float block_maximum = sycl::reduce_over_group(subgroup, score, sycl::maximum<float>());
                    if (block_maximum == negative_infinity) continue;
                    const float next = sycl::fmax(maximum, block_maximum);
                    const float prior = sycl::exp(maximum - next);
                    const float weight = valid ? sycl::exp(score - next) : 0.0f;
                    const float coefficient = valid ? weight * float(cache.value_scale[kv_row]) : 0.0f;
                    denominator = prior * denominator + sycl::reduce_over_group(subgroup, weight, sycl::plus<float>());
                    maximum = next;
                    #pragma unroll
                    for (auto& sum : sums) sum *= prior;
                    const int count = sycl::min(lanes, end - block);
                    #pragma unroll
                    for (int j = 0; j < lanes; ++j) {
                        if (j >= count) continue;
                        const float scale = sycl::select_from_group(subgroup, coefficient, j);
                        const int source = sycl::select_from_group(subgroup, safe, j);
                        const auto* value_row = cache.value_row(std::size_t(source) * input.kv_heads + kv_head) + lane * columns;
                        std::uint32_t lo, hi;
                        __builtin_memcpy(&lo, value_row, sizeof(lo));
                        __builtin_memcpy(&hi, value_row + 4, sizeof(hi));
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            sums[k] = sycl::fma(scale, float(std::int8_t((lo >> (8 * k)) & 0xffu)), sums[k]);
                            sums[4 + k] = sycl::fma(scale, float(std::int8_t((hi >> (8 * k)) & 0xffu)), sums[4 + k]);
                        }
                    }
                }
                if (lane == 0) {
                    merge_stats[2 * owner] = maximum;
                    merge_stats[2 * owner + 1] = denominator;
                }
                #pragma unroll
                for (int k = 0; k < columns; ++k) merge_sums[owner * width + lane * columns + k] = sums[k];
                sycl::group_barrier(item.get_group());
                if (owner != 0) return;
                float overall = negative_infinity;
                #pragma unroll
                for (int s = 0; s < subgroups; ++s) overall = sycl::fmax(overall, merge_stats[2 * s]);
                float total = 0.0f, merged[columns]{};
                #pragma unroll
                for (int s = 0; s < subgroups; ++s) {
                    const float factor = merge_stats[2 * s] == negative_infinity ? 0.0f : sycl::exp(merge_stats[2 * s] - overall);
                    total = sycl::fma(factor, merge_stats[2 * s + 1], total);
                    #pragma unroll
                    for (int k = 0; k < columns; ++k)
                        merged[k] = sycl::fma(factor, merge_sums[s * width + lane * columns + k], merged[k]);
                }
                #pragma unroll
                for (auto& value : merged) value = total ? value / total : 0.0f;
                ops::sycl_backend::protected_hadamard_256(merged, subgroup, lane);
                const sycl::uint4 gates = reinterpret_cast<const sycl::uint4*>(input.gate + base + lane * columns)[0];
                const std::uint32_t gate_words[4] = {gates.x(), gates.y(), gates.z(), gates.w()};
                std::uint32_t packed[4];
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    std::uint32_t pair = 0;
                    #pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const float gate = 1.0f / (1.0f + sycl::exp(-bf16_value(std::uint16_t((gate_words[w] >> (16 * half)) & 0xffffu))));
                        const float product = bf16_value(bf16_bits(merged[2 * w + half])) * bf16_value(bf16_bits(gate));
                        pair |= std::uint32_t(bf16_bits(product)) << (16 * half);
                    }
                    packed[w] = pair;
                }
                reinterpret_cast<sycl::uint4*>(output + base + lane * columns)[0] = sycl::uint4(packed[0], packed[1], packed[2], packed[3]);
            });
        });
    }
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, kv_ready);
        if (input.tokens > 4) shifter_native::ops::sycl_backend::depends(h, query_ready);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(input.tokens) * input.query_heads * lanes}, {lanes}},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const auto row = item.get_group_linear_id();
            const auto token = row / input.query_heads, head = row % input.query_heads;
            const auto kv_head = head / (input.query_heads / input.kv_heads);
            const int lane = item.get_local_linear_id();
            const auto subgroup = item.get_sub_group();
            const int visible = input.frontier + int(token) + 1;
            const int extent = input.selected ? input.selected_stride : visible;
            const auto base = row * width;
            float maximum = -std::numeric_limits<float>::infinity(), denominator = 0.0f;
            float sums[columns]{};
            // Each lane owns eight adjacent INT8 values for the dot product.
            // Byte copies allow unaligned inputs without violating aliasing rules;
            // both operands use the same byte order, so the integer sum is unchanged.
            std::uint32_t q0, q1;
            __builtin_memcpy(&q0, query.codes + base + lane * 8, sizeof(q0));
            __builtin_memcpy(&q1, query.codes + base + lane * 8 + 4, sizeof(q1));
            for (int i = 0; i < extent; ++i) {
                const int position = input.selected ? input.selected[token * input.selected_stride + i] : i;
                if (position < 0 || position >= visible) continue;
                const auto kv_row = std::size_t(position) * input.kv_heads + kv_head;
                std::uint32_t k0, k1;
                __builtin_memcpy(&k0, cache.key_row(kv_row) + lane * 8, sizeof(k0));
                __builtin_memcpy(&k1, cache.key_row(kv_row) + lane * 8 + 4, sizeof(k1));
                int partial = ops::sycl_backend::dp4a(sycl::bit_cast<std::int32_t>(q0), sycl::bit_cast<std::int32_t>(k0), 0);
                partial = ops::sycl_backend::dp4a(sycl::bit_cast<std::int32_t>(q1), sycl::bit_cast<std::int32_t>(k1), partial);
                const int dot = sycl::reduce_over_group(subgroup, partial, sycl::plus<int>());
                const float ks = float(cache.key_scale[kv_row]);
                float score = sycl::fma(query.scales[row] * ks, float(dot), 0.0f);
                score = sycl::fma(query.residuals[row],
                    float(cache.key_row(kv_row)[query.peak_indices[row]]) * ks, score);
                score *= 0x1p-4f;
                const float next = sycl::fmax(maximum, score);
                const float prior = sycl::exp(maximum - next), current = sycl::exp(score - next);
                const float vs = float(cache.value_scale[kv_row]);
                for (int col = lane; col < width; col += lanes) {
                    const float v = float(sycl::half(float(cache.value_row(kv_row)[col]) * vs));
                    sums[col / lanes] = sycl::fma(current, v, prior * sums[col / lanes]);
                }
                denominator = prior * denominator + current;
                maximum = next;
            }
            for (auto& sum : sums) sum = denominator ? sum / denominator : 0.0f;
            ops::sycl_backend::protected_hadamard_256(sums, subgroup, lane);
            for (int col = lane; col < width; col += lanes) {
                const float gate = 1.0f / (1.0f + sycl::exp(-bf16_value(input.gate[base + col])));
                output[base + col] = bf16_bits(bf16_value(bf16_bits(sums[col / lanes])) * bf16_value(bf16_bits(gate)));
            }
        });
    });
}

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
