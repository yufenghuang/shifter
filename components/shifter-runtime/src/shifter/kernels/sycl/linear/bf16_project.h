#pragma once

#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/dependency.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

namespace shifter_native::ops::sycl_backend {

// Prefill-sized BF16 projection on the matrix units: each sub-group owns 16 tokens x 64 weight rows (2 x 4 joint
// matrix tiles of 8 x 16), eight x two sub-groups form a work-group. B is read straight from the row-major weights
// (col_major layout); accumulation is FP32 and the result is rounded to BF16 once.
inline bool project_bf16_xmx_supported(const sycl::queue& queue, int tokens, int width, int rows, int stride) {
    const auto sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
    return std::find(sizes.begin(), sizes.end(), std::size_t{16}) != sizes.end() &&
           tokens >= 16 && tokens % 16 == 0 && width % 16 == 0 && rows % 16 == 0 && stride >= rows &&
           std::getenv("SHIFTER_B70_NO_XMX_BF16") == nullptr;
}

template<typename Output = std::uint16_t>
inline sycl::event project_bf16_xmx(sycl::queue& queue, const std::uint16_t* input,
                                    const std::uint16_t* weights, int tokens, int width,
                                    int rows, int stride, Output* output, const sycl::event& dependency = {}) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using BF = sycl::ext::oneapi::bfloat16;
    constexpr int TM = 2, TN = 4, WM = 8, WN = 2, lanes = 16;
    const int token_blocks = tokens / (8 * TM), row_blocks = (rows + 16 * TN - 1) / (16 * TN);
    const int groups_m = (token_blocks + WM - 1) / WM, groups_n = (row_blocks + WN - 1) / WN;
    const bool vector_store = stride % 8 == 0 && rows % 8 == 0;
    return queue.submit([&](sycl::handler& h) {
        depends(h, dependency);
        sycl::local_accessor<float, 1> stage(sycl::range<1>{std::size_t(WM) * WN * 128}, h);
        h.parallel_for(sycl::nd_range<2>{{std::size_t(groups_m) * WM, std::size_t(groups_n) * WN * lanes}, {WM, WN * lanes}},
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto sg = item.get_sub_group();
                const int block_m = int(item.get_global_id(0)), block_n = int(item.get_global_id(1) / lanes);
                if (block_m >= token_blocks || block_n >= row_blocks) return;
                const int lane = int(sg.get_local_linear_id());
                const int m0 = block_m * 8 * TM, n0 = block_n * 16 * TN;
                const int n_tiles = std::min(TN, (rows - n0 + 15) / 16);
                const std::uint16_t* a_base = input + std::size_t(m0) * width;
                mx::joint_matrix<sycl::sub_group, BF, mx::use::a, 8, 16, mx::layout::row_major> a[TM];
                mx::joint_matrix<sycl::sub_group, BF, mx::use::b, 16, 16, mx::layout::col_major> b[TN];
                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16> acc[TM][TN];
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) mx::joint_matrix_fill(sg, acc[i][j], 0.0f);
                const auto global = [](const std::uint16_t* pointer) {
                    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        const_cast<BF*>(reinterpret_cast<const BF*>(pointer)));
                };
                if (n_tiles == TN) {
                    for (int k = 0; k < width; k += 16) {
                        #pragma unroll
                        for (int i = 0; i < TM; ++i) mx::joint_matrix_load(sg, a[i], global(a_base + std::size_t(8 * i) * width + k), width);
                        #pragma unroll
                        for (int j = 0; j < TN; ++j) mx::joint_matrix_load(sg, b[j], global(weights + std::size_t(n0 + 16 * j) * width + k), width);
                        #pragma unroll
                        for (int i = 0; i < TM; ++i)
                            #pragma unroll
                            for (int j = 0; j < TN; ++j) mx::joint_matrix_mad(sg, acc[i][j], a[i], b[j], acc[i][j]);
                    }
                } else {
                    for (int k = 0; k < width; k += 16) {
                        #pragma unroll
                        for (int i = 0; i < TM; ++i) mx::joint_matrix_load(sg, a[i], global(a_base + std::size_t(8 * i) * width + k), width);
                        #pragma unroll
                        for (int j = 0; j < TN; ++j)
                            if (j < n_tiles) mx::joint_matrix_load(sg, b[j], global(weights + std::size_t(n0 + 16 * j) * width + k), width);
                        #pragma unroll
                        for (int i = 0; i < TM; ++i)
                            #pragma unroll
                            for (int j = 0; j < TN; ++j)
                                if (j < n_tiles) mx::joint_matrix_mad(sg, acc[i][j], a[i], b[j], acc[i][j]);
                    }
                }
                float* tile = &stage[std::size_t(item.get_local_id(0) * WN + item.get_local_id(1) / lanes) * 128];
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        if (j >= n_tiles) continue;
                        mx::joint_matrix_store(sg, acc[i][j], sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(tile), 16, mx::layout::row_major);
                        sycl::group_barrier(sg);
                        const int row = lane / 2, half = lane % 2;
                        const std::size_t destination = std::size_t(m0 + 8 * i + row) * stride + n0 + 16 * j + half * 8;
                        if constexpr (std::is_same_v<Output, float>) {
                            #pragma unroll
                            for (int w = 0; w < 8; ++w) output[destination + w] = tile[row * 16 + half * 8 + w];
                        } else if (vector_store) {
                            std::uint32_t words[4];
                            #pragma unroll
                            for (int w = 0; w < 4; ++w)
                                words[w] = std::uint32_t(bf16_bits(tile[row * 16 + half * 8 + 2 * w])) |
                                           (std::uint32_t(bf16_bits(tile[row * 16 + half * 8 + 2 * w + 1])) << 16);
                            *reinterpret_cast<sycl::uint4*>(output + destination) = sycl::uint4(words[0], words[1], words[2], words[3]);
                        } else {
                            #pragma unroll
                            for (int w = 0; w < 8; ++w) output[destination + w] = bf16_bits(tile[row * 16 + half * 8 + w]);
                        }
                        sycl::group_barrier(sg);
                    }
            });
    });
}

// Both inputs are row-major BF16. Accumulate each output element in FP32 and round once.
inline sycl::event project_bf16(sycl::queue& queue, const std::uint16_t* input,
                                const std::uint16_t* weights, int tokens, int width,
                                int rows, int stride, std::uint16_t* output) {
    if (!input || !weights || !output || tokens <= 0 || width <= 0 || rows <= 0 || stride < rows)
        throw std::invalid_argument("Invalid SYCL BF16 projection operands");
    if (tokens >= 128 && project_bf16_xmx_supported(queue, tokens / 16 * 16, width, rows, stride)) {
        const int body = tokens / 16 * 16, tail = tokens - body;
        if (!tail) return project_bf16_xmx(queue, input, weights, body, width, rows, stride, output);
        // The last (tokens % 16) rows first (one dot product per work-item), then the matrix-unit body, so the returned
        // event is the one that carries the cost.
        const auto* tail_input = input + std::size_t(body) * width;
        auto* tail_output = output + std::size_t(body) * stride;
        const auto done = queue.parallel_for(sycl::range<2>{std::size_t(tail), std::size_t(rows)}, [=](sycl::id<2> i) {
            float sum = 0.0f;
            for (int col = 0; col < width; ++col)
                sum = sycl::fma(bf16_value(tail_input[i[0] * width + col]), bf16_value(weights[i[1] * width + col]), sum);
            tail_output[i[0] * stride + i[1]] = bf16_bits(sum);
        });
        return project_bf16_xmx(queue, input, weights, body, width, rows, stride, output, done);
    }
    if (tokens >= 16 && tokens % 16 == 0) {
        return queue.parallel_for(sycl::range<2>{std::size_t(tokens / 16), std::size_t(rows)}, [=](sycl::id<2> i) {
            const auto first = i[0] * 16;
            const auto row = i[1];
            float sums[16]{};
            for (int col = 0; col < width; ++col) {
                const float weight = bf16_value(weights[row * width + col]);
                #pragma unroll
                for (int token = 0; token < 16; ++token)
                    sums[token] = sycl::fma(bf16_value(input[(first + token) * width + col]), weight, sums[token]);
            }
            #pragma unroll
            for (int token = 0; token < 16; ++token)
                output[(first + token) * stride + row] = bf16_bits(sums[token]);
        });
    }
    if (tokens >= 8 && tokens % 8 == 0) {
        return queue.parallel_for(sycl::range<2>{std::size_t(tokens / 8), std::size_t(rows)}, [=](sycl::id<2> i) {
            const auto first = i[0] * 8;
            const auto row = i[1];
            float sums[8]{};
            for (int col = 0; col < width; ++col) {
                const float weight = bf16_value(weights[row * width + col]);
                #pragma unroll
                for (int token = 0; token < 8; ++token)
                    sums[token] = sycl::fma(bf16_value(input[(first + token) * width + col]), weight, sums[token]);
            }
            #pragma unroll
            for (int token = 0; token < 8; ++token)
                output[(first + token) * stride + row] = bf16_bits(sums[token]);
        });
    }
    if (tokens >= 4 && tokens % 4 == 0) {
        return queue.parallel_for(sycl::range<2>{std::size_t(tokens / 4), std::size_t(rows)}, [=](sycl::id<2> i) {
            const auto first = i[0] * 4;
            const auto row = i[1];
            float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
            for (int col = 0; col < width; ++col) {
                const float weight = bf16_value(weights[row * width + col]);
                a = sycl::fma(bf16_value(input[first * width + col]), weight, a);
                b = sycl::fma(bf16_value(input[(first + 1) * width + col]), weight, b);
                c = sycl::fma(bf16_value(input[(first + 2) * width + col]), weight, c);
                d = sycl::fma(bf16_value(input[(first + 3) * width + col]), weight, d);
            }
            output[first * stride + row] = bf16_bits(a);
            output[(first + 1) * stride + row] = bf16_bits(b);
            output[(first + 2) * stride + row] = bf16_bits(c);
            output[(first + 3) * stride + row] = bf16_bits(d);
        });
    }
    return queue.parallel_for(sycl::range<2>{std::size_t(tokens), std::size_t(rows)}, [=](sycl::id<2> i) {
        float sum = 0.0f;
        for (int col = 0; col < width; ++col)
            sum = sycl::fma(bf16_value(input[i[0] * width + col]), bf16_value(weights[i[1] * width + col]), sum);
        output[i[0] * stride + i[1]] = bf16_bits(sum);
    });
}

// Project the same token rows onto two independent BF16 matrices in one
// dispatch, preserving each output's serial FP32 accumulation order.
inline sycl::event project_bf16_pair(sycl::queue& queue, const std::uint16_t* input,
    const std::uint16_t* first, const std::uint16_t* second, int tokens, int width,
    int first_rows, int second_rows, std::uint16_t* first_output, std::uint16_t* second_output) {
    if (!input || !first || !second || !first_output || !second_output ||
        tokens <= 0 || width <= 0 || first_rows <= 0 || second_rows <= 0)
        throw std::invalid_argument("Invalid SYCL BF16 projection pair");
    return queue.parallel_for(sycl::range<2>{std::size_t(tokens), std::size_t(first_rows + second_rows)},
        [=](sycl::id<2> i) {
            const bool is_second = i[1] >= std::size_t(first_rows);
            const auto row = is_second ? i[1] - first_rows : i[1];
            const auto* weights = (is_second ? second : first) + row * width;
            float sum = 0.0f;
            for (int col = 0; col < width; ++col)
                sum = sycl::fma(bf16_value(input[i[0] * width + col]), bf16_value(weights[col]), sum);
            (is_second ? second_output : first_output)[i[0] * (is_second ? second_rows : first_rows) + row] = bf16_bits(sum);
        });
}

// Decode-sized variant of project_bf16_pair for 2,048-column matrices and at most four tokens: one 16-lane
// sub-group streams two weight rows with 16-byte loads and reuses each activation vector for both rows.
// The sums are accumulated per lane and then across lanes, so the FP32 order differs from the serial kernel.
inline sycl::event project_bf16_pair_decode(sycl::queue& queue, const std::uint16_t* input,
    const std::uint16_t* first, const std::uint16_t* second, int tokens, int first_rows, int second_rows,
    std::uint16_t* first_output, std::uint16_t* second_output, const sycl::event& dependency = {}) {
    constexpr int lanes = 16, width = 2048, rows_per = 2, steps = width / (lanes * 8), group_subgroups = 8;
    if (!input || !first || !second || !first_output || !second_output || tokens <= 0 || tokens > 4 ||
        first_rows <= 0 || second_rows <= 0 || first_rows % rows_per || second_rows % rows_per ||
        (first_rows + second_rows) % (rows_per * group_subgroups))
        throw std::invalid_argument("Invalid SYCL BF16 decode projection pair");
    const auto submit = [&]<int batch>() { return queue.submit([&](sycl::handler& h) {
        depends(h, dependency);
        const std::size_t subgroups = std::size_t(first_rows + second_rows) / rows_per;
        h.parallel_for(sycl::nd_range<1>{{subgroups * lanes}, {lanes * group_subgroups}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const auto subgroup = item.get_sub_group();
            const int lane = int(subgroup.get_local_linear_id());
            const std::size_t row0 = (item.get_global_linear_id() / lanes) * rows_per;
            const bool is_second = row0 >= std::size_t(first_rows);
            const std::size_t row = is_second ? row0 - first_rows : row0;
            const auto* weights = reinterpret_cast<const sycl::uint4*>((is_second ? second : first) + row * width);
            const auto* activations = reinterpret_cast<const sycl::uint4*>(input);
            float acc[rows_per][batch]{};
            const auto widen = [](std::uint32_t word, float& low, float& high) {
                low = sycl::bit_cast<float>(word << 16);
                high = sycl::bit_cast<float>(word & 0xffff0000u);
            };
            #pragma unroll
            for (int begin = 0; begin < steps; begin += 4) {
                sycl::uint4 w[rows_per][4], x[batch][4];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    #pragma unroll
                    for (int r = 0; r < rows_per; ++r) w[r][s] = weights[r * (width / 8) + (begin + s) * lanes + lane];
                    #pragma unroll
                    for (int t = 0; t < batch; ++t) x[t][s] = activations[t * (width / 8) + (begin + s) * lanes + lane];
                }
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    float xv[batch][8];
                    #pragma unroll
                    for (int t = 0; t < batch; ++t) {
                        widen(x[t][s].x(), xv[t][0], xv[t][1]); widen(x[t][s].y(), xv[t][2], xv[t][3]);
                        widen(x[t][s].z(), xv[t][4], xv[t][5]); widen(x[t][s].w(), xv[t][6], xv[t][7]);
                    }
                    #pragma unroll
                    for (int r = 0; r < rows_per; ++r) {
                        float wv[8];
                        widen(w[r][s].x(), wv[0], wv[1]); widen(w[r][s].y(), wv[2], wv[3]);
                        widen(w[r][s].z(), wv[4], wv[5]); widen(w[r][s].w(), wv[6], wv[7]);
                        #pragma unroll
                        for (int t = 0; t < batch; ++t) {
                            float part = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) part = sycl::fma(wv[j], xv[t][j], part);
                            acc[r][t] += part;
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < rows_per; ++r)
                #pragma unroll
                for (int t = 0; t < batch; ++t) {
                    const float sum = sycl::reduce_over_group(subgroup, acc[r][t], sycl::plus<float>());
                    if (lane == 0) {
                        if (is_second) second_output[std::size_t(t) * second_rows + row + r] = bf16_bits(sum);
                        else first_output[std::size_t(t) * first_rows + row + r] = bf16_bits(sum);
                    }
                }
        });
    }); };
    if (tokens == 1) return submit.template operator()<1>();
    if (tokens == 2) return submit.template operator()<2>();
    if (tokens == 3) return submit.template operator()<3>();
    return submit.template operator()<4>();
}

// Narrow control projections preserve FP32 scores and combine contiguous K splits in order.
inline sycl::event project_bf16_controls(sycl::queue& queue, const std::uint16_t* input,
                                         const std::uint16_t* weights, int tokens, int width,
                                         int rows, float* output) {
    constexpr int split = 128;
    if (!input || !weights || !output || tokens <= 0 || width <= 0 || width % split || rows <= 0)
        throw std::invalid_argument("Invalid SYCL BF16 control projection operands");
    return queue.parallel_for(sycl::range<2>{std::size_t(tokens), std::size_t(rows)}, [=](sycl::id<2> i) {
        const auto* x = input + i[0] * width;
        const auto* w = weights + i[1] * width;
        float total = 0.0f;
        for (int first = 0; first < width; first += split) {
            float partial = 0.0f;
            for (int col = first; col < first + split; ++col)
                partial = sycl::fma(bf16_value(x[col]), bf16_value(w[col]), partial);
            total += partial;
        }
        output[i[0] * rows + i[1]] = total;
    });
}

// The two control matrices share the same activations and shape, but retain
// the original independent 128-column accumulation order.
inline sycl::event project_bf16_control_pair(sycl::queue& queue, const std::uint16_t* input,
    const std::uint16_t* first, const std::uint16_t* second, int tokens, int width, int rows,
    float* first_output, float* second_output) {
    constexpr int split = 128;
    if (!input || !first || !second || !first_output || !second_output || tokens <= 0 ||
        width <= 0 || width % split || rows <= 0)
        throw std::invalid_argument("Invalid SYCL BF16 control projection pair");
    const auto subgroup_sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
    if (tokens <= 4 && width == 2048 &&
        std::find(subgroup_sizes.begin(), subgroup_sizes.end(), std::size_t{16}) != subgroup_sizes.end()) {
        constexpr int lanes = 16;
        return queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>{{std::size_t(tokens) * rows * 2 * lanes}, {lanes}},
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
                const auto job = item.get_group_linear_id();
                const auto token = job / (rows * 2);
                const auto position = job % (rows * 2);
                const bool second_matrix = position >= std::size_t(rows);
                const auto row = second_matrix ? position - rows : position;
                const int lane = item.get_local_linear_id();
                const auto* x = input + token * width;
                const auto* w = (second_matrix ? second : first) + row * width;
                float partial = 0.0f;
                for (int col = lane * split; col < (lane + 1) * split; ++col)
                    partial = sycl::fma(bf16_value(x[col]), bf16_value(w[col]), partial);
                float total = 0.0f;
                const auto subgroup = item.get_sub_group();
                for (int part = 0; part < lanes; ++part)
                    total += sycl::select_from_group(subgroup, partial, part);
                if (lane == 0) (second_matrix ? second_output : first_output)[token * rows + row] = total;
            });
        });
    }
    if (tokens >= 128 && project_bf16_xmx_supported(queue, tokens / 16 * 16, width, rows, rows)) {
        // Prefill windows: both control matrices on the matrix units (FP32 accumulation and FP32 results), the last
        // tokens % 16 rows through the scalar kernel below.
        const int body = tokens / 16 * 16, tail = tokens - body;
        sycl::event done = project_bf16_xmx(queue, input, first, body, width, rows, rows, first_output);
        done = project_bf16_xmx(queue, input, second, body, width, rows, rows, second_output, done);
        if (!tail) return done;
        const auto* tail_input = input + std::size_t(body) * width;
        auto* first_tail = first_output + std::size_t(body) * rows;
        auto* second_tail = second_output + std::size_t(body) * rows;
        return queue.submit([&](sycl::handler& h) {
            depends(h, done);
            h.parallel_for(sycl::range<2>{std::size_t(tail), std::size_t(rows) * 2}, [=](sycl::id<2> i) {
                const bool second_matrix = i[1] >= std::size_t(rows);
                const auto row = second_matrix ? i[1] - rows : i[1];
                const auto* x = tail_input + i[0] * width;
                const auto* w = (second_matrix ? second : first) + row * width;
                float total = 0.0f;
                for (int start = 0; start < width; start += split) {
                    float partial = 0.0f;
                    for (int col = start; col < start + split; ++col)
                        partial = sycl::fma(bf16_value(x[col]), bf16_value(w[col]), partial);
                    total += partial;
                }
                (second_matrix ? second_tail : first_tail)[i[0] * rows + row] = total;
            });
        });
    }
    return queue.parallel_for(sycl::range<2>{std::size_t(tokens), std::size_t(rows) * 2}, [=](sycl::id<2> i) {
        const bool second_matrix = i[1] >= std::size_t(rows);
        const auto row = second_matrix ? i[1] - rows : i[1];
        const auto* x = input + i[0] * width;
        const auto* w = (second_matrix ? second : first) + row * width;
        float total = 0.0f;
        for (int start = 0; start < width; start += split) {
            float partial = 0.0f;
            for (int col = start; col < start + split; ++col)
                partial = sycl::fma(bf16_value(x[col]), bf16_value(w[col]), partial);
            total += partial;
        }
        (second_matrix ? second_output : first_output)[i[0] * rows + row] = total;
    });
}

}  // namespace shifter_native::ops::sycl_backend
