#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/kernels/sycl/common/dp4a.h"
#include "shifter/kernels/sycl/linear/pquant/planar_rows.h"

#include <algorithm>
#include <stdexcept>

namespace shifter_native::ops::sycl_backend {
namespace {

constexpr int segments_per_row = planar_width / 32;   // one lane-iteration covers 32 columns

int planar_bits(PackedRowEncoding encoding) {
    switch (encoding) {
        case PackedRowEncoding::SQ4: return 4;
        case PackedRowEncoding::SQ5: return 5;
        case PackedRowEncoding::SQ6: return 6;
        default: return 0;
    }
}

// Four sub-group iterations of 16 lanes, each lane decoding 32 columns of `R` rows per iteration. The weight loads
// of an iteration are issued together, the activation quad sums are shared by all rows, and every quad costs one
// dp4a per token plus a few integer instructions:
//   weight = (2 * (u - sign) + s0) << s1  with u the unsigned field, s0 / s1 the group state bits of the quad, so
//   sum(weight * a) = (dp4a(2u + s0, a) - 2 * sign * sum(a)) << s1.
template<int BITS, int T, int R = 2>
sycl::event gemv(sycl::queue& queue, PlanarRows first, PlanarRows second, int first_rows, int second_rows,
                 const std::int8_t* codes, const float* scales, std::uint16_t* first_output, int first_stride,
                 std::uint16_t* second_output, int second_stride, const sycl::event& dependency,
                 PlanarControls controls) {
    constexpr int workgroup = 128, per_group = workgroup / 16;
    const std::size_t sub_groups = std::size_t(first_rows + second_rows) / R;
    const std::size_t control_sub_groups = 2 * std::size_t(controls.rows);
    const std::size_t total_sub_groups = sub_groups + control_sub_groups;
    const std::size_t groups = (total_sub_groups + per_group - 1) / per_group;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{{groups * workgroup}, {workgroup}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const auto subgroup = item.get_sub_group();
            const int lane = int(subgroup.get_local_linear_id());
            const std::size_t sub_group_index = item.get_global_linear_id() / 16;
            if (sub_group_index >= total_sub_groups) return;
            if (sub_group_index < control_sub_groups) {
                // Control rows come first so they overlap the streaming rows: one row per sub-group, coalesced
                // 16-byte weight loads (8 columns per lane and step), all tokens sharing the weights.
                const bool second_control = sub_group_index >= std::size_t(controls.rows);
                const std::size_t row = second_control ? sub_group_index - controls.rows : sub_group_index;
                const auto* weights = (second_control ? controls.second_weights : controls.first_weights) + row * planar_width;
                float* const target = second_control ? controls.second_output : controls.first_output;
                float acc[T][2];
                #pragma unroll
                for (int token = 0; token < T; ++token) acc[token][0] = acc[token][1] = 0.0f;
                #pragma unroll 4
                for (int step = 0; step < planar_width / 128; ++step) {
                    const int col = step * 128 + lane * 8;
                    const sycl::uint4 packed = *reinterpret_cast<const sycl::uint4*>(weights + col);
                    float w[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        w[2 * i] = sycl::bit_cast<float>(packed[i] << 16);
                        w[2 * i + 1] = sycl::bit_cast<float>(packed[i] & 0xffff0000u);
                    }
                    #pragma unroll
                    for (int token = 0; token < T; ++token) {
                        const auto* x = reinterpret_cast<const sycl::float4*>(controls.prepared + std::size_t(token) * planar_width + col);
                        const sycl::float4 x0 = x[0], x1 = x[1];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            acc[token][0] = sycl::fma(bf16_value(bf16_bits(x0[i])), w[i], acc[token][0]);
                            acc[token][1] = sycl::fma(bf16_value(bf16_bits(x1[i])), w[4 + i], acc[token][1]);
                        }
                    }
                }
                #pragma unroll
                for (int token = 0; token < T; ++token) {
                    const float total = sycl::reduce_over_group(subgroup, acc[token][0] + acc[token][1], sycl::plus<float>());
                    if (lane == 0) target[std::size_t(token) * controls.rows + row] = total;
                }
                return;
            }
            const std::size_t global_row = (sub_group_index - control_sub_groups) * R;
            const bool is_second = global_row >= std::size_t(first_rows);
            const std::size_t row0 = is_second ? global_row - first_rows : global_row;
            const PlanarRows bank = is_second ? second : first;
            std::uint16_t* const output = is_second ? second_output : first_output;
            const int stride = is_second ? second_stride : first_stride;
            constexpr int bias = 1 << BITS;  // 2 * sign
            int acc[R][T];
            #pragma unroll
            for (int r = 0; r < R; ++r)
                #pragma unroll
                for (int t = 0; t < T; ++t) acc[r][t] = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int seg = 16 * k + lane;
                sycl::uint4 nibble[R];
                std::uint32_t state[R];
                std::uint32_t high[R][BITS == 6 ? 2 : 1];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const std::size_t row = row0 + r;
                    nibble[r] = reinterpret_cast<const sycl::uint4*>(bank.nibbles + row * (planar_width / 2))[seg];
                    state[r] = reinterpret_cast<const unsigned short*>(bank.groups + row * (planar_width / 16))[seg];
                    if constexpr (BITS == 5) {
                        high[r][0] = reinterpret_cast<const std::uint32_t*>(bank.high + row * (planar_width / 8))[seg];
                    } else if constexpr (BITS == 6) {
                        const sycl::uint2 v = reinterpret_cast<const sycl::uint2*>(bank.high + row * (planar_width / 4))[seg];
                        high[r][0] = v.x();
                        high[r][1] = v.y();
                    }
                }
                sycl::uint4 activation[T][2];
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    const auto* source = reinterpret_cast<const sycl::uint4*>(codes + std::size_t(t) * planar_width + seg * 32);
                    activation[t][0] = source[0];
                    activation[t][1] = source[1];
                }
                int negative_sum[T][8];
                #pragma unroll
                for (int t = 0; t < T; ++t)
                    #pragma unroll
                    for (int q = 0; q < 8; ++q)
                        negative_sum[t][q] = -bias * dp4a(0x01010101, std::int32_t(activation[t][q / 4][q % 4]), 0);
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const std::uint32_t word = nibble[r][q / 2];
                        const std::uint32_t quad = (q & 1) ? ((word >> 4) & 0x0F0F0F0Fu) : (word & 0x0F0F0F0Fu);
                        std::uint32_t operand = quad << 1;
                        if constexpr (BITS == 5) operand += ((high[r][0] >> q) & 0x01010101u) << 5;
                        if constexpr (BITS == 6) operand += ((high[r][q / 4] >> (2 * (q % 4))) & 0x03030303u) << 5;
                        const std::uint32_t group = (state[r] >> (2 * q)) & 3u;
                        operand += (group & 1u) * 0x01010101u;
                        const int multiplier = 1 + int(group >> 1);
                        #pragma unroll
                        for (int t = 0; t < T; ++t) {
                            const int dot = dp4a(std::int32_t(operand), std::int32_t(activation[t][q / 4][q % 4]), 0) +
                                            negative_sum[t][q];
                            acc[r][t] += dot * multiplier;
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float row_scale = bf16_value(bank.scales[row0 + r]);
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int sum = sycl::reduce_over_group(subgroup, acc[r][t], sycl::plus<int>());
                    if (lane == r) output[std::size_t(t) * stride + row0 + r] = bf16_bits(float(sum) * scales[t] * row_scale);
                }
            }
        });
    });
}

template<int BITS>
sycl::event gemv_tokens(sycl::queue& queue, PlanarRows first, PlanarRows second, int first_rows, int second_rows,
                        const std::int8_t* codes, const float* scales, int tokens, std::uint16_t* first_output,
                        int first_stride, std::uint16_t* second_output, int second_stride, const sycl::event& dependency,
                        PlanarControls controls) {
    switch (tokens) {
        case 1: return gemv<BITS, 1>(queue, first, second, first_rows, second_rows, codes, scales, first_output, first_stride, second_output, second_stride, dependency, controls);
        case 2: return gemv<BITS, 2>(queue, first, second, first_rows, second_rows, codes, scales, first_output, first_stride, second_output, second_stride, dependency, controls);
        case 3: return gemv<BITS, 3>(queue, first, second, first_rows, second_rows, codes, scales, first_output, first_stride, second_output, second_stride, dependency, controls);
        default: return gemv<BITS, 4>(queue, first, second, first_rows, second_rows, codes, scales, first_output, first_stride, second_output, second_stride, dependency, controls);
    }
}

sycl::event dispatch(sycl::queue& queue, PlanarRows first, PlanarRows second, int first_rows, int second_rows,
                     const std::int8_t* codes, const float* scales, int tokens, std::uint16_t* first_output,
                     int first_stride, std::uint16_t* second_output, int second_stride, const sycl::event& dependency,
                     PlanarControls controls) {
    if (!codes || !scales || !first_output || tokens <= 0 || tokens > 4 || first_rows <= 0 || first_rows % 2 ||
        second_rows < 0 || second_rows % 2 || (second_rows && (!second_output || second.bits != first.bits)) ||
        !first.nibbles || !first.groups || !first.scales || (first.bits > 4 && !first.high) ||
        (second_rows && (!second.nibbles || !second.groups || !second.scales || (second.bits > 4 && !second.high))) ||
        controls.rows < 0 || (controls.rows && (!controls.first_weights || !controls.second_weights || !controls.prepared ||
                                                !controls.first_output || !controls.second_output)))
        throw std::invalid_argument("Invalid planar projection operands");
    switch (first.bits) {
        case 4: return gemv_tokens<4>(queue, first, second, first_rows, second_rows, codes, scales, tokens, first_output, first_stride, second_output, second_stride, dependency, controls);
        case 5: return gemv_tokens<5>(queue, first, second, first_rows, second_rows, codes, scales, tokens, first_output, first_stride, second_output, second_stride, dependency, controls);
        case 6: return gemv_tokens<6>(queue, first, second, first_rows, second_rows, codes, scales, tokens, first_output, first_stride, second_output, second_stride, dependency, controls);
        default: throw std::invalid_argument("Unsupported planar row width");
    }
}

}  // namespace

sycl::event repack_planar_rows(sycl::queue& queue, PackedRowView native, PackedRowEncoding encoding, int rows,
                               std::uint8_t* nibbles, std::uint8_t* high, const sycl::event& dependency) {
    const int bits = planar_bits(encoding);
    if (!bits || !native.codes || native.tiled || native.width != planar_width || rows <= 0 || !nibbles ||
        (bits > 4 && !high))
        throw std::invalid_argument("Invalid planar repack operands");
    const std::size_t items = std::size_t(rows) * segments_per_row;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{items}, [=](sycl::id<1> index) {
            const std::size_t row = index[0] / segments_per_row;
            const int segment = int(index[0] % segments_per_row);
            const std::uint8_t* bytes = native.codes + row * (planar_width * bits / 8) + std::size_t(segment) * 4 * bits;
            std::uint8_t raw[24];
            for (int i = 0; i < 4 * bits; ++i) raw[i] = bytes[i];
            const unsigned sign = 1u << (bits - 1);
            unsigned u[32];
            for (int c = 0; c < 32; ++c) {
                const int bit = c * bits, byte = bit / 8;
                unsigned word = raw[byte];
                if (bit % 8 + bits > 8) word |= unsigned(raw[byte + 1]) << 8;
                if (bit % 8 + bits > 16) word |= unsigned(raw[byte + 2]) << 16;
                u[c] = ((word >> (bit % 8)) & ((1u << bits) - 1)) ^ sign;
            }
            auto* nibble_out = reinterpret_cast<std::uint32_t*>(nibbles + row * (planar_width / 2) + std::size_t(segment) * 16);
            for (int d = 0; d < 4; ++d) {
                std::uint32_t word = 0;
                for (int j = 0; j < 4; ++j)
                    word |= ((u[8 * d + j] & 15u) << (8 * j)) | ((u[8 * d + 4 + j] & 15u) << (8 * j + 4));
                nibble_out[d] = word;
            }
            if (bits == 5) {
                std::uint32_t word = 0;
                for (int q = 0; q < 8; ++q)
                    for (int j = 0; j < 4; ++j) word |= ((u[4 * q + j] >> 4) & 1u) << (8 * j + q);
                reinterpret_cast<std::uint32_t*>(high + row * (planar_width / 8))[segment] = word;
            } else if (bits == 6) {
                auto* high_out = reinterpret_cast<std::uint32_t*>(high + row * (planar_width / 4)) + 2 * segment;
                for (int e = 0; e < 2; ++e) {
                    std::uint32_t word = 0;
                    for (int q = 0; q < 4; ++q)
                        for (int j = 0; j < 4; ++j) word |= ((u[16 * e + 4 * q + j] >> 4) & 3u) << (8 * j + 2 * q);
                    high_out[e] = word;
                }
            }
        });
    });
}

sycl::event quantize_a8_rows(sycl::queue& queue, const float* prepared, int tokens, int width, std::int8_t* codes,
                             float* scales, const sycl::event& dependency) {
    if (!prepared || !codes || !scales || tokens <= 0 || width != planar_width)
        throw std::invalid_argument("Invalid planar activation quantization operands");
    constexpr int lanes = 256, per_lane = planar_width / lanes;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(tokens) * lanes}, {lanes}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const auto token = item.get_group_linear_id();
            const int lane = int(item.get_local_linear_id());
            const auto* source = reinterpret_cast<const sycl::float4*>(prepared + token * planar_width + lane * per_lane);
            const sycl::float4 a = source[0], b = source[1];
            float peak = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) peak = sycl::fmax(peak, sycl::fmax(sycl::fabs(a[i]), sycl::fabs(b[i])));
            peak = sycl::reduce_over_group(item.get_group(), peak, sycl::maximum<float>());
            const float inverse = peak > 0.0f ? 127.0f / peak : 0.0f;
            std::uint32_t low = 0, high = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int q0 = int(sycl::clamp(sycl::rint(a[i] * inverse), -127.0f, 127.0f));
                const int q1 = int(sycl::clamp(sycl::rint(b[i] * inverse), -127.0f, 127.0f));
                low |= std::uint32_t(q0 & 0xff) << (8 * i);
                high |= std::uint32_t(q1 & 0xff) << (8 * i);
            }
            reinterpret_cast<sycl::uint2*>(codes + token * planar_width)[lane] = sycl::uint2{low, high};
            if (lane == 0) scales[token] = peak > 0.0f ? peak / 127.0f : 1.0f;
        });
    });
}

sycl::event prepare_quantize_a8(sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs, int tokens,
                                int width, float* prepared, std::int8_t* codes, float* scales,
                                const sycl::event& dependency) {
    if (!input || !signs || !codes || !scales || tokens <= 0 || tokens > 4 || width != planar_width)
        throw std::invalid_argument("Invalid fused activation preparation operands");
    constexpr int lanes = 16, per_lane = 32, workgroup = 64;   // four sub-groups rotate the four 512-column blocks
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<float, 1> peaks(sycl::range<1>{workgroup / lanes}, h);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(tokens) * workgroup}, {workgroup}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t token = item.get_group_linear_id();
            const auto subgroup = item.get_sub_group();
            const int lane = int(subgroup.get_local_linear_id());
            const int block = int(item.get_local_linear_id()) / lanes;
            const std::size_t base = std::size_t(block) * 512 + lane;
            float values[per_lane];
            #pragma unroll
            for (int i = 0; i < per_lane; ++i)
                values[i] = bf16_value(input[token * planar_width + base + i * lanes]) * float(signs[base + i * lanes]);
            #pragma unroll
            for (int step = 1; step < lanes; step *= 2) {
                #pragma unroll
                for (int i = 0; i < per_lane; ++i) {
                    const float other = sycl::permute_group_by_xor(subgroup, values[i], step);
                    values[i] = (lane & step) ? other - values[i] : values[i] + other;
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
            float peak = 0.0f;
            #pragma unroll
            for (int i = 0; i < per_lane; ++i) {
                values[i] *= 0.04419417382415922f;
                if (prepared) prepared[token * planar_width + base + i * lanes] = values[i];
                peak = sycl::fmax(peak, sycl::fabs(values[i]));
            }
            peak = sycl::reduce_over_group(subgroup, peak, sycl::maximum<float>());
            if (lane == 0) peaks[block] = peak;
            sycl::group_barrier(item.get_group());
            peak = sycl::fmax(sycl::fmax(peaks[0], peaks[1]), sycl::fmax(peaks[2], peaks[3]));
            const float inverse = peak > 0.0f ? 127.0f / peak : 0.0f;
            #pragma unroll
            for (int i = 0; i < per_lane; ++i)
                codes[token * planar_width + base + i * lanes] =
                    std::int8_t(int(sycl::clamp(sycl::rint(values[i] * inverse), -127.0f, 127.0f)));
            if (item.get_local_linear_id() == 0) scales[token] = peak > 0.0f ? peak / 127.0f : 1.0f;
        });
    });
}

sycl::event project_planar_a8(sycl::queue& queue, PlanarRows bank, const std::int8_t* codes, const float* scales,
                              int tokens, int rows, std::uint16_t* output, int stride, const sycl::event& dependency) {
    return dispatch(queue, bank, bank, rows, 0, codes, scales, tokens, output, stride, nullptr, 0, dependency, {});
}

sycl::event project_planar_pair_a8(sycl::queue& queue, PlanarRows first, PlanarRows second, const std::int8_t* codes,
                                   const float* scales, int tokens, int first_rows, int second_rows,
                                   std::uint16_t* first_output, std::uint16_t* second_output,
                                   const sycl::event& dependency, PlanarControls controls) {
    return dispatch(queue, first, second, first_rows, second_rows, codes, scales, tokens, first_output, first_rows,
                    second_output, second_rows, dependency, controls);
}

}  // namespace shifter_native::ops::sycl_backend
