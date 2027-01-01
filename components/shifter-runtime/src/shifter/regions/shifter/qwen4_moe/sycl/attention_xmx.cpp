#include "shifter/regions/shifter/qwen4_moe/sycl/attention_xmx.h"

#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/dependency.h"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace shifter_native::models::qwen4_moe::sycl_backend {

#ifndef FA_QK_UNROLL
#define FA_QK_UNROLL 1
#endif
#ifndef FA_PV_UNROLL
#define FA_PV_UNROLL 1
#endif

namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
using BF = sycl::ext::oneapi::bfloat16;

constexpr int kWidth = 256;        // head width
constexpr int kHeads = 16;         // query heads
constexpr int kKvHeads = 2;
constexpr int kGroup = kHeads / kKvHeads;
constexpr int kQueryTile = 32;     // queries (tokens of one head) per work-group: two 16-lane column tiles
constexpr int kSubgroups = 8;
constexpr int kBlock = 256;        // keys per iteration; every sub-group scores 32 of them and owns 32 output channels
constexpr int kLanes = 16;
constexpr float kScaleLog2 = 0.0625f * 1.4426950408889634f;  // 1/sqrt(256) in the base-2 domain

int padded_tokens(int tokens) { return (tokens + kBlock - 1) / kBlock * kBlock; }

}  // namespace

bool attend_fresh_xmx_supported(const sycl::queue& queue, int tokens, int query_heads, int kv_heads, int head_width) {
    const auto sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
    return std::find(sizes.begin(), sizes.end(), std::size_t{16}) != sizes.end() && query_heads == kHeads &&
           kv_heads == kKvHeads && head_width == kWidth && tokens >= 128 && tokens % kQueryTile == 0 &&
           std::getenv("SHIFTER_B70_NO_XMX_ATTENTION") == nullptr;
}

std::size_t attend_fresh_scratch_elements(int tokens) {
    // zero padded keys [kv head][position][channel] and transposed values [kv head][channel][position]
    return 2 * std::size_t(kKvHeads) * padded_tokens(tokens) * kWidth;
}

sycl::event attend_fresh_xmx(sycl::queue& queue, const std::uint16_t* query, const std::uint16_t* key,
                             const std::uint16_t* value, const std::uint16_t* gate, int tokens, std::uint16_t* scratch,
                             std::uint16_t* output, const sycl::event& dependency, int gate_pitch) {
    using ops::sycl_backend::bf16_bits;
    using ops::sycl_backend::bf16_value;
    if (!query || !key || !value || !gate || !scratch || !output || tokens < kQueryTile || tokens % kQueryTile)
        throw std::invalid_argument("Invalid XMX attention window");
    const int padded = padded_tokens(tokens);
    const int tiles = tokens / kQueryTile;
    std::uint16_t* key_rows = scratch;
    std::uint16_t* value_columns = scratch + std::size_t(kKvHeads) * padded * kWidth;

    // Repack the keys per kv head (zero padded) and transpose the values, so that both load directly as matrix operands.
    const int position_tiles = padded / 32;
    const auto packed = queue.submit([&](sycl::handler& h) {
        ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<std::uint16_t, 1> tile(sycl::range<1>{32 * 33}, h);
        h.parallel_for(sycl::nd_range<1>{std::size_t(kKvHeads) * position_tiles * 8 * 256, 256},
            [=](sycl::nd_item<1> item) {
                const int wg = int(item.get_group_linear_id()), local = int(item.get_local_linear_id());
                const int d_tile = wg % 8, p_tile = (wg / 8) % position_tiles, g = wg / (8 * position_tiles);
                const int lx = local % 32, ly = local / 32;
                for (int r = ly; r < 32; r += 8) {
                    const int position = p_tile * 32 + r, d = d_tile * 32 + lx;
                    std::uint16_t k = 0, v = 0;
                    if (position < tokens) {
                        const std::size_t source = (std::size_t(position) * kKvHeads + g) * kWidth + d;
                        k = key[source];
                        v = value[source];
                    }
                    key_rows[(std::size_t(g) * padded + position) * kWidth + d] = k;
                    tile[r * 33 + lx] = v;
                }
                sycl::group_barrier(item.get_group());
                for (int r = ly; r < 32; r += 8) {
                    const int d = d_tile * 32 + r, position = p_tile * 32 + lx;
                    value_columns[(std::size_t(g) * kWidth + d) * padded + position] = tile[lx * 33 + r];
                }
            });
    });

    return queue.submit([&](sycl::handler& h) {
        ops::sycl_backend::depends(h, packed);
        sycl::local_accessor<std::uint32_t, 1> p_slm(sycl::range<1>{kBlock / 2 * kQueryTile}, h);  // packed bf16 pairs
        sycl::local_accessor<std::uint32_t, 1> q_slm(sycl::range<1>{kWidth / 2 * kQueryTile}, h);  // the tile's queries, packed
        sycl::local_accessor<float, 1> stat(sycl::range<1>{kSubgroups * kQueryTile}, h);
        h.parallel_for(sycl::nd_range<1>{std::size_t(tiles) * kHeads * kSubgroups * kLanes, kSubgroups * kLanes},
            sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                constexpr auto global = sycl::access::address_space::global_space;
                constexpr auto local_space = sycl::access::address_space::local_space;
                constexpr auto decoration = sycl::access::decorated::no;
                constexpr float negative_infinity = -std::numeric_limits<float>::infinity();
                const auto sg = item.get_sub_group();
                const int lane = int(sg.get_local_linear_id());
                const int s = int(sg.get_group_linear_id());
                const int wg = int(item.get_group_linear_id());
                const int head = wg % kHeads;
                const int tile = tiles - 1 - wg / kHeads;  // longest causal prefixes first
                const int kv = head / kGroup;
                const int q0 = tile * kQueryTile, q_last = q0 + kQueryTile - 1;
                const int blocks = q_last / kBlock + 1;

                const auto gptr = [](const std::uint16_t* pointer) {
                    return sycl::address_space_cast<global, decoration>(const_cast<BF*>(reinterpret_cast<const BF*>(pointer)));
                };
                const std::uint16_t* query_base = query + (std::size_t(q0) * kHeads + head) * kWidth;
                const std::uint16_t* key_base = key_rows + std::size_t(kv) * padded * kWidth;
                const std::uint16_t* value_base = value_columns + std::size_t(kv) * kWidth * padded;
                auto* p_words = p_slm.get_multi_ptr<decoration>().get();
                BF* p_bf = reinterpret_cast<BF*>(p_words);
                auto* q_words = q_slm.get_multi_ptr<decoration>().get();
                BF* q_bf = reinterpret_cast<BF*>(q_words);
                // B-operand (k-pair, query) packing of this work-group's queries, read once per work-group
                for (int index = int(item.get_local_linear_id()); index < kWidth / 2 * kQueryTile; index += kSubgroups * kLanes) {
                    const int column = index % kQueryTile, pair = index / kQueryTile;
                    q_words[index] = *reinterpret_cast<const std::uint32_t*>(
                        query + (std::size_t(q0 + column) * kHeads + head) * kWidth + 2 * pair);
                }
                sycl::group_barrier(item.get_group());

                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16> scores[4][2];
                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16> output_acc[4][2];
                mx::joint_matrix<sycl::sub_group, BF, mx::use::a, 8, 16, mx::layout::row_major> a_key[4];
                mx::joint_matrix<sycl::sub_group, BF, mx::use::b, 16, 16, mx::layout::ext_intel_packed> b_query[2];
                mx::joint_matrix<sycl::sub_group, BF, mx::use::a, 8, 16, mx::layout::row_major> a_value[4];
                mx::joint_matrix<sycl::sub_group, BF, mx::use::b, 16, 16, mx::layout::ext_intel_packed> b_prob[2];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) mx::joint_matrix_fill(sg, output_acc[i][j], 0.0f);

                float running_max[2] = {negative_infinity, negative_infinity};
                float running_sum[2] = {0.0f, 0.0f};

                for (int block = 0; block < blocks; ++block) {
                    const int key0 = block * kBlock;
                    const bool diagonal = key0 + kBlock - 1 > q0;

                    // S^T[key][query] for this sub-group's 32 keys and the tile's 32 queries
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) mx::joint_matrix_fill(sg, scores[i][j], 0.0f);
#ifndef FA_NO_QK
                    #pragma unroll FA_QK_UNROLL
                    for (int step = 0; step < kWidth / 16; ++step) {
                        #pragma unroll
                        for (int j = 0; j < 2; ++j)
                            mx::joint_matrix_load(sg, b_query[j], sycl::address_space_cast<local_space, decoration>(
                                q_bf + std::size_t(8 * step) * (2 * kQueryTile) + 32 * j), 2 * kQueryTile);
#ifndef FA_QK_NO_A
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            mx::joint_matrix_load(sg, a_key[i], gptr(key_base + std::size_t(key0 + 32 * s + 8 * i) * kWidth + 16 * step), kWidth);
#endif
#ifndef FA_QK_NO_MAD
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 2; ++j) mx::joint_matrix_mad(sg, scores[i][j], a_key[i], b_query[j], scores[i][j]);
#endif
                    }
#endif

                    // scale, causal mask, per-column maximum over this sub-group's keys
                    float block_max[2] = {negative_infinity, negative_infinity};
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int token = q0 + 16 * j + lane;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            auto elements = sycl::ext::oneapi::detail::get_wi_data(sg, scores[i][j]);
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                float v = elements[e] * kScaleLog2;
                                if (diagonal && key0 + 32 * s + 8 * i + e > token) v = negative_infinity;
                                elements[e] = v;
                                block_max[j] = sycl::fmax(block_max[j], v);
                            }
                        }
                        stat[s * kQueryTile + 16 * j + lane] = block_max[j];
                    }
                    sycl::group_barrier(item.get_group());

                    float alpha[2];
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        float maximum = block_max[j];
                        #pragma unroll
                        for (int other = 0; other < kSubgroups; ++other)
                            maximum = sycl::fmax(maximum, stat[other * kQueryTile + 16 * j + lane]);
                        const float next = sycl::fmax(running_max[j], maximum);
                        const float safe = next == negative_infinity ? 0.0f : next;
                        alpha[j] = sycl::exp2(running_max[j] - safe);
                        running_max[j] = next;
                        float sum = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            auto elements = sycl::ext::oneapi::detail::get_wi_data(sg, scores[i][j]);
                            std::uint32_t words[4];
                            #pragma unroll
                            for (int w = 0; w < 4; ++w) {
                                const float p0 = sycl::exp2(float(elements[2 * w]) - safe);
                                const float p1 = sycl::exp2(float(elements[2 * w + 1]) - safe);
                                sum += p0 + p1;
                                words[w] = std::uint32_t(sycl::bit_cast<std::uint16_t>(BF(p0))) |
                                           (std::uint32_t(sycl::bit_cast<std::uint16_t>(BF(p1))) << 16);
                            }
                            #pragma unroll
                            for (int w = 0; w < 4; ++w)
                                p_words[(16 * s + 4 * i + w) * kQueryTile + 16 * j + lane] = words[w];
                        }
                        running_sum[j] = running_sum[j] * alpha[j] + sum;
                    }
                    sycl::group_barrier(item.get_group());

                    // O^T[channel][query] += V^T[channel][key] P^T[key][query]
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            auto elements = sycl::ext::oneapi::detail::get_wi_data(sg, output_acc[i][j]);
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) elements[e] = float(elements[e]) * alpha[j];
                        }
#ifdef FA_NO_PV
                    const int steps = 0;
#else
                    const int steps = std::min(kBlock / 16, (q_last - key0) / 16 + 1);
#endif
                    #pragma unroll FA_PV_UNROLL
                    for (int step = 0; step < steps; ++step) {
                        #pragma unroll
                        for (int j = 0; j < 2; ++j)
                            mx::joint_matrix_load(sg, b_prob[j], sycl::address_space_cast<local_space, decoration>(
                                p_bf + std::size_t(8 * step) * (2 * kQueryTile) + 32 * j), 2 * kQueryTile);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            mx::joint_matrix_load(sg, a_value[i], gptr(value_base + std::size_t(32 * s + 8 * i) * padded + key0 + 16 * step), padded);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 2; ++j) mx::joint_matrix_mad(sg, output_acc[i][j], a_value[i], b_prob[j], output_acc[i][j]);
                    }
                }

                // total denominators over the sub-groups, then normalize, gate and store
                #pragma unroll
                for (int j = 0; j < 2; ++j) stat[s * kQueryTile + 16 * j + lane] = running_sum[j];
                sycl::group_barrier(item.get_group());
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float denominator = 0.0f;
                    #pragma unroll
                    for (int other = 0; other < kSubgroups; ++other) denominator += stat[other * kQueryTile + 16 * j + lane];
                    const std::size_t row = (std::size_t(q0 + 16 * j + lane) * kHeads + head) * kWidth;
                    const std::size_t gate_row = (std::size_t(q0 + 16 * j + lane) * kHeads + head) * gate_pitch;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        auto elements = sycl::ext::oneapi::detail::get_wi_data(sg, output_acc[i][j]);
                        const std::size_t offset = row + 32 * s + 8 * i;
                        const sycl::uint4 gates = *reinterpret_cast<const sycl::uint4*>(gate + gate_row + 32 * s + 8 * i);
                        const std::uint32_t gate_words[4] = {gates.x(), gates.y(), gates.z(), gates.w()};
                        std::uint32_t packed_words[4];
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            std::uint32_t pair = 0;
                            #pragma unroll
                            for (int half = 0; half < 2; ++half) {
                                const float attention = denominator ? float(elements[2 * w + half]) / denominator : 0.0f;
                                const float gate_value = 1.0f / (1.0f + sycl::exp(-bf16_value(std::uint16_t((gate_words[w] >> (16 * half)) & 0xffffu))));
                                const float product = bf16_value(bf16_bits(attention)) * bf16_value(bf16_bits(gate_value));
                                pair |= std::uint32_t(bf16_bits(product)) << (16 * half);
                            }
                            packed_words[w] = pair;
                        }
                        *reinterpret_cast<sycl::uint4*>(output + offset) = sycl::uint4(packed_words[0], packed_words[1], packed_words[2], packed_words[3]);
                    }
                }
            });
    });
}

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
