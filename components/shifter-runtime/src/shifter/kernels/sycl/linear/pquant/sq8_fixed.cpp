#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/kernels/sycl/common/dp4a.h"
#include "shifter/kernels/sycl/linear/pquant/sq8_fixed.h"

#include <bit>
#include <stdexcept>
#include <utility>

namespace shifter_native::ops::sycl_backend {
namespace {

constexpr int fixed_peak = 32639;   // largest code: (code + 128) >> 8 stays within int8
constexpr float rotation_norm = 0.04419417382415922f;   // 1 / sqrt(512)

// Sums `a[i]` of every lane over all 16 lanes of the sub-group and leaves the total of accumulator
// `lane >> (4 - log2 N)` in a[0] of the lanes whose low bits are zero (a reduce-scatter: 16 values need 15 shuffles
// instead of 64).
template<int N>
inline void reduce_scatter(sycl::sub_group sg, int lane, float (&a)[N]) {
    constexpr int log_n = N == 16 ? 4 : N == 8 ? 3 : N == 4 ? 2 : N == 2 ? 1 : 0;
    [&]<int... S>(std::integer_sequence<int, S...>) {
        ([&] {
            constexpr int distance = 8 >> S;
            constexpr int count = N >> S;
            const bool upper = (lane & distance) != 0;
            #pragma unroll
            for (int j = 0; j < count / 2; ++j) {
                const float keep = upper ? a[j + count / 2] : a[j];
                const float send = upper ? a[j] : a[j + count / 2];
                a[j] = keep + sycl::permute_group_by_xor(sg, send, distance);
            }
        }(), ...);
    }(std::make_integer_sequence<int, log_n>{});
    #pragma unroll
    for (int distance = 8 >> log_n; distance >= 1; distance >>= 1) a[0] += sycl::permute_group_by_xor(sg, a[0], distance);
}

template<int BLOCKS, bool ROTATE>
sycl::event prepare(sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs, int tokens, int width,
                    std::uint8_t* planes, float* scales, const sycl::event& dependency) {
    constexpr int lanes = 16, per_lane = 32, workgroup = BLOCKS * lanes;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<float, 1> peaks(sycl::range<1>{BLOCKS}, h);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(tokens) * workgroup}, {workgroup}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t token = item.get_group_linear_id();
            const auto subgroup = item.get_sub_group();
            const int lane = int(subgroup.get_local_linear_id());
            const int block = int(item.get_local_linear_id()) / lanes;
            const std::size_t column = std::size_t(block) * 512 + std::size_t(lane) * per_lane;
            float v[per_lane];
            const auto* source = reinterpret_cast<const sycl::uint4*>(input + token * width + column);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const sycl::uint4 packed = source[q];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v[8 * q + 2 * i] = std::bit_cast<float>(packed[i] << 16);
                    v[8 * q + 2 * i + 1] = std::bit_cast<float>(packed[i] & 0xffff0000u);
                }
            }
            if constexpr (ROTATE) {
                const auto* sign_source = reinterpret_cast<const sycl::uint4*>(signs + column);
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const sycl::uint4 packed = sign_source[q];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int b = 0; b < 4; ++b)
                            v[16 * q + 4 * i + b] *= float(std::int8_t((packed[i] >> (8 * b)) & 0xffu));
                }
                #pragma unroll
                for (int step = 1; step < per_lane; step *= 2) {
                    #pragma unroll
                    for (int i = 0; i < per_lane; ++i) {
                        if (!(i & step)) {
                            const float left = v[i], right = v[i + step];
                            v[i] = left + right;
                            v[i + step] = left - right;
                        }
                    }
                }
                #pragma unroll
                for (int step = 1; step < lanes; step *= 2) {
                    #pragma unroll
                    for (int i = 0; i < per_lane; ++i) {
                        const float other = sycl::permute_group_by_xor(subgroup, v[i], step);
                        v[i] = (lane & step) ? other - v[i] : v[i] + other;
                    }
                }
            }
            float peak = 0.0f;
            #pragma unroll
            for (int i = 0; i < per_lane; ++i) peak = sycl::fmax(peak, sycl::fabs(v[i]));
            peak = sycl::reduce_over_group(subgroup, peak, sycl::maximum<float>());
            if constexpr (BLOCKS > 1) {
                if (lane == 0) peaks[block] = peak;
                sycl::group_barrier(item.get_group());
                peak = peaks[0];
                #pragma unroll
                for (int b = 1; b < BLOCKS; ++b) peak = sycl::fmax(peak, peaks[b]);
            }
            const float multiplier = peak > 0.0f ? float(fixed_peak) / peak : 0.0f;
            std::uint32_t high[8], low[8];
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                std::uint32_t h_word = 0, l_word = 0;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int code = int(sycl::rint(v[4 * w + b] * multiplier));
                    const int hi = (code + 128) >> 8;
                    h_word |= std::uint32_t(hi & 0xff) << (8 * b);
                    l_word |= std::uint32_t((code - (hi << 8)) & 0xff) << (8 * b);
                }
                high[w] = h_word;
                low[w] = l_word;
            }
            auto* target = reinterpret_cast<sycl::vec<std::uint32_t, 8>*>(
                planes + (token * (std::size_t(width) / 16) + std::size_t(column / 16)) * 32);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                sycl::vec<std::uint32_t, 8> packed;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    packed[k] = high[4 * half + k];
                    packed[4 + k] = low[4 * half + k];
                }
                target[half] = packed;
            }
            if (item.get_local_linear_id() == 0)
                scales[token] = peak > 0.0f ? peak * (ROTATE ? rotation_norm : 1.0f) / float(fixed_peak) : 1.0f;
        });
    });
}

template<int T, int R, int WIDTH, int MATS>
sycl::event gemv(sycl::queue& queue, FixedRows first, FixedRows second, FixedRows third, const std::uint8_t* planes,
                 const float* scales, const sycl::event& dependency) {
    constexpr int workgroup = 128, per_group = workgroup / 16, iterations = WIDTH / 256;
    constexpr int values = R * T;
    constexpr int slots = values <= 1 ? 1 : values <= 2 ? 2 : values <= 4 ? 4 : values <= 8 ? 8 : 16;
    constexpr int log_slots = slots == 16 ? 4 : slots == 8 ? 3 : slots == 4 ? 2 : slots == 2 ? 1 : 0;
    const std::size_t first_groups = std::size_t(first.rows) / R;
    const std::size_t second_end = first_groups + std::size_t(second.rows) / R;
    const std::size_t total = second_end + std::size_t(third.rows) / R;
    const std::size_t groups = (total + per_group - 1) / per_group;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{{groups * workgroup}, {workgroup}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const auto subgroup = item.get_sub_group();
            const int lane = int(subgroup.get_local_linear_id());
            const std::size_t index = item.get_global_linear_id() / 16;
            if (index >= total) return;
            const std::int8_t* codes = first.codes;
            const std::uint16_t* row_scales = first.scales;
            std::uint16_t* output = first.output;
            int stride = first.stride;
            std::size_t row0 = index * R;
            if constexpr (MATS > 1) {
                if (index >= second_end) {
                    codes = third.codes; row_scales = third.scales; output = third.output; stride = third.stride;
                    row0 = (index - second_end) * R;
                } else if (index >= first_groups) {
                    codes = second.codes; row_scales = second.scales; output = second.output; stride = second.stride;
                    row0 = (index - first_groups) * R;
                }
            }
            int high[R][T], low[R][T];
            #pragma unroll
            for (int r = 0; r < R; ++r)
                #pragma unroll
                for (int t = 0; t < T; ++t) high[r][t] = low[r][t] = 0;
            #pragma unroll
            for (int it = 0; it < iterations; ++it) {
                const int group = it * 16 + lane;   // 16 consecutive columns per lane
                sycl::uint4 w[R];
                #pragma unroll
                for (int r = 0; r < R; ++r)
                    w[r] = *reinterpret_cast<const sycl::uint4*>(codes + (row0 + r) * WIDTH + std::size_t(group) * 16);
                sycl::vec<std::uint32_t, 8> x[T];
                #pragma unroll
                for (int t = 0; t < T; ++t)
                    x[t] = *reinterpret_cast<const sycl::vec<std::uint32_t, 8>*>(planes + (std::size_t(t) * (WIDTH / 16) + group) * 32);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const std::int32_t quad = std::int32_t(w[r][k]);
                        #pragma unroll
                        for (int t = 0; t < T; ++t) {
                            high[r][t] = dp4a(quad, std::int32_t(x[t][k]), high[r][t]);
                            low[r][t] = dp4a(quad, std::int32_t(x[t][4 + k]), low[r][t]);
                        }
                    }
                }
            }
            float sums[slots];
            #pragma unroll
            for (int i = 0; i < slots; ++i) sums[i] = 0.0f;
            #pragma unroll
            for (int r = 0; r < R; ++r)
                #pragma unroll
                for (int t = 0; t < T; ++t) sums[r * T + t] = float(high[r][t] * 256 + low[r][t]);
            reduce_scatter<slots>(subgroup, lane, sums);
            constexpr int shift = 4 - log_slots;
            const int slot = lane >> shift;
            if ((lane & ((1 << shift) - 1)) == 0 && slot < values) {
                const int r = slot / T, t = slot % T;
                const std::size_t row = row0 + r;
                output[std::size_t(t) * stride + row] = bf16_bits(sums[0] * scales[t] * bf16_value(row_scales[row]));
            }
        });
    });
}

template<int T, int WIDTH>
sycl::event gemv_rows(sycl::queue& queue, const FixedRows& first, const FixedRows& second, const FixedRows& third,
                      const std::uint8_t* planes, const float* scales, const sycl::event& dependency) {
    if (second.rows || third.rows) return gemv<T, 1, WIDTH, 3>(queue, first, second, third, planes, scales, dependency);
    if (first.rows >= 4096 && first.rows % 4 == 0) return gemv<T, 4, WIDTH, 1>(queue, first, second, third, planes, scales, dependency);
    return gemv<T, 2, WIDTH, 1>(queue, first, second, third, planes, scales, dependency);
}

template<int WIDTH>
sycl::event gemv_tokens(sycl::queue& queue, const FixedRows& first, const FixedRows& second, const FixedRows& third,
                        const std::uint8_t* planes, const float* scales, int tokens, const sycl::event& dependency) {
    switch (tokens) {
        case 1: return gemv_rows<1, WIDTH>(queue, first, second, third, planes, scales, dependency);
        case 2: return gemv_rows<2, WIDTH>(queue, first, second, third, planes, scales, dependency);
        case 3: return gemv_rows<3, WIDTH>(queue, first, second, third, planes, scales, dependency);
        default: return gemv_rows<4, WIDTH>(queue, first, second, third, planes, scales, dependency);
    }
}

bool valid(const FixedRows& rows, int width) {
    return rows.codes && rows.scales && rows.output && rows.rows > 0 && rows.rows % 2 == 0 && rows.stride >= rows.rows &&
           width > 0;
}

}  // namespace

sycl::event prepare_fixed_activation(sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs, int tokens,
                                     int width, std::uint8_t* planes, float* scales, const sycl::event& dependency) {
    if (!input || !planes || !scales || tokens <= 0 || tokens > fixed_activation_max_tokens || width % 512 != 0 ||
        width < 512 || width > 4096)
        throw std::invalid_argument("Invalid fixed-point activation preparation operands");
    const auto run = [&]<int BLOCKS>() {
        if (signs) return prepare<BLOCKS, true>(queue, input, signs, tokens, width, planes, scales, dependency);
        return prepare<BLOCKS, false>(queue, input, nullptr, tokens, width, planes, scales, dependency);
    };
    switch (width) {
        case 512: return run.template operator()<1>();
        case 1024: return run.template operator()<2>();
        case 2048: return run.template operator()<4>();
        case 4096: return run.template operator()<8>();
        default: break;
    }
    throw std::invalid_argument("Unsupported fixed-point activation width");
}

sycl::event project_sq8_fixed(sycl::queue& queue, const FixedRows& first, const FixedRows& second, const FixedRows& third,
                              const std::uint8_t* planes, const float* scales, int tokens, int width,
                              const sycl::event& dependency) {
    if (!planes || !scales || tokens <= 0 || tokens > fixed_activation_max_tokens || !valid(first, width) ||
        (second.rows && !valid(second, width)) || (third.rows && (!second.rows || !valid(third, width))))
        throw std::invalid_argument("Invalid fixed-point SQ8 projection operands");
    switch (width) {
        case 512: return gemv_tokens<512>(queue, first, second, third, planes, scales, tokens, dependency);
        case 2048: return gemv_tokens<2048>(queue, first, second, third, planes, scales, tokens, dependency);
        case 4096: return gemv_tokens<4096>(queue, first, second, third, planes, scales, tokens, dependency);
        default: throw std::invalid_argument("Unsupported fixed-point projection width");
    }
}

}  // namespace shifter_native::ops::sycl_backend
