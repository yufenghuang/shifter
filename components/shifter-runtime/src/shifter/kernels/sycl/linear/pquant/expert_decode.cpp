#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/kernels/sycl/linear/pquant/expert_decode.h"
#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/dp4a.h"


#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace shifter_native::ops::sycl_backend {
namespace {

constexpr int subgroup_width = 16;
constexpr int rotation_block = 512;

inline float sigmoid(float value) { return 1.0f / (1.0f + sycl::exp(-value)); }
inline float rounded(float value) { return bf16_value(bf16_bits(value)); }

}  // namespace

sycl::event quantize_a8_blocks(sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs,
                               int rows, int width, std::int8_t* codes, float* scales,
                               const sycl::event& dependency, float* rotated) {
    if (!input || !codes || !scales || rows <= 0 || width <= 0 || width % rotation_block ||
        (!signs && width % a8_block))
        throw std::invalid_argument("Invalid A8 activation quantization operands");
    // Every lane owns 32 contiguous values of a 512-value block, so each lane moves 16-byte vectors instead of
    // 2-byte elements. The Walsh-Hadamard stages run over index bits 0..4 in registers and 5..8 across lanes, in
    // the same bit order as a lane-interleaved layout, so the arithmetic is unchanged.
    constexpr int per_lane = rotation_block / subgroup_width;  // 32 values
    const auto blocks = std::size_t(rows) * (width / rotation_block);
    const bool vector_ok = (reinterpret_cast<std::uintptr_t>(input) & 15) == 0 &&
                           (reinterpret_cast<std::uintptr_t>(codes) & 15) == 0 &&
                           (!signs || (reinterpret_cast<std::uintptr_t>(signs) & 15) == 0) &&
                           (!rotated || (reinterpret_cast<std::uintptr_t>(rotated) & 15) == 0);
    if (!vector_ok) throw std::invalid_argument("Unaligned A8 activation quantization operands");
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{{blocks * subgroup_width}, {subgroup_width}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(subgroup_width)]] {
            const auto block = item.get_group_linear_id();
            const int lane = item.get_local_linear_id();
            const auto subgroup = item.get_sub_group();
            const auto base = block * rotation_block + std::size_t(lane) * per_lane;
            float values[per_lane];
            {
                const auto* source = reinterpret_cast<const sycl::uint4*>(input + base);
                sycl::uint4 raw[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) raw[k] = source[k];
                if (signs) {
                    const auto* sign_source = reinterpret_cast<const sycl::uint4*>(signs + (base % std::size_t(width)));
                    const sycl::uint4 s0 = sign_source[0], s1 = sign_source[1];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const std::uint32_t word = raw[k][j];
                            const int element = 8 * k + 2 * j;
                            const std::uint32_t sign_word = (element < 16 ? s0 : s1)[(element % 16) / 4];
                            const int shift = (element % 4) * 8;
                            values[element] = bf16_value(std::uint16_t(word & 0xFFFFu)) *
                                              float(std::int8_t((sign_word >> shift) & 0xFFu));
                            values[element + 1] = bf16_value(std::uint16_t(word >> 16)) *
                                                  float(std::int8_t((sign_word >> (shift + 8)) & 0xFFu));
                        }
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const std::uint32_t word = raw[k][j];
                            values[8 * k + 2 * j] = bf16_value(std::uint16_t(word & 0xFFFFu));
                            values[8 * k + 2 * j + 1] = bf16_value(std::uint16_t(word >> 16));
                        }
                    }
                }
            }
            if (signs) {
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
                for (int step = 1; step < subgroup_width; step *= 2) {
                    #pragma unroll
                    for (int i = 0; i < per_lane; ++i) {
                        const float other = sycl::permute_group_by_xor(subgroup, values[i], step);
                        values[i] = (lane & step) ? other - values[i] : values[i] + other;
                    }
                }
                #pragma unroll
                for (int i = 0; i < per_lane; ++i) values[i] *= 0.04419417382415922f;
            }
            // A 128-value quantization block spans four consecutive lanes.
            float peak = 0.0f;
            #pragma unroll
            for (int i = 0; i < per_lane; ++i) peak = sycl::fmax(peak, sycl::fabs(values[i]));
            peak = sycl::fmax(peak, sycl::permute_group_by_xor(subgroup, peak, 1));
            peak = sycl::fmax(peak, sycl::permute_group_by_xor(subgroup, peak, 2));
            const float scale = peak > 0.0f ? peak / 127.0f : 1.0f;
            const float inverse = 1.0f / scale;
            if ((lane & 3) == 0) scales[block * (rotation_block / a8_block) + lane / 4] = scale;
            if (rotated) {
                auto* destination = reinterpret_cast<sycl::float4*>(rotated + base);
                #pragma unroll
                for (int k = 0; k < 8; ++k)
                    destination[k] = sycl::float4(rounded(values[4 * k]), rounded(values[4 * k + 1]),
                                                  rounded(values[4 * k + 2]), rounded(values[4 * k + 3]));
            }
            sycl::uint4 packed[2];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                std::uint32_t word = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float scaled = sycl::fmin(127.0f, sycl::fmax(-127.0f, values[4 * k + j] * inverse));
                    word |= std::uint32_t(std::uint8_t(std::int8_t(sycl::rint(scaled)))) << (8 * j);
                }
                packed[k / 4][k % 4] = word;
            }
            auto* destination = reinterpret_cast<sycl::uint4*>(codes + base);
            destination[0] = packed[0];
            destination[1] = packed[1];
        });
    });
}

sycl::event project_sq8_pair_a8(sycl::queue& queue, PackedRowView first, PackedRowView second, A8Block input,
                                int tokens, int first_rows, int second_rows, std::uint16_t* first_output,
                                std::uint16_t* second_output, const sycl::event& dependency,
                                const std::uint16_t* control_first, const std::uint16_t* control_second,
                                int control_rows, const float* rotated, float* control_first_output,
                                float* control_second_output) {
    if (!first.codes || !second.codes || !first.scales || !second.scales || !input.codes || !input.scales ||
        !first_output || !second_output || tokens <= 0 || tokens > 4 || first.width != second.width ||
        first.width % 256 || first.tiled || second.tiled || first_rows <= 0 || second_rows <= 0 ||
        control_rows < 0 || (control_rows && (first.width != 2048 || !control_first || !control_second || !rotated ||
                                              !control_first_output || !control_second_output)))
        throw std::invalid_argument("Invalid paired SQ8 A8 projection operands");
    constexpr int lanes = 16;
    const int width = first.width;
    const auto submit = [&]<int Tokens>() { return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(first_rows + second_rows + 2 * control_rows) * lanes}, {lanes}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const auto group = item.get_group_linear_id();
            const int lane = item.get_local_linear_id();
            const auto subgroup = item.get_sub_group();
            if (group < std::size_t(2 * control_rows)) {
                const bool second_control = group >= std::size_t(control_rows);
                const auto row = second_control ? group - control_rows : group;
                const auto* weights = (second_control ? control_second : control_first) + row * width;
                auto* output = second_control ? control_second_output : control_first_output;
                float partial[Tokens]{};
                for (int col = lane * 8; col < width; col += lanes * 8) {
                    const auto packed = *reinterpret_cast<const sycl::uint4*>(weights + col);
                    float w[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        w[2 * i] = bf16_value(std::uint16_t(packed[i] & 0xFFFFu));
                        w[2 * i + 1] = bf16_value(std::uint16_t(packed[i] >> 16));
                    }
                    #pragma unroll
                    for (int token = 0; token < Tokens; ++token) {
                        const auto* x = rotated + std::size_t(token) * width + col;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) partial[token] = sycl::fma(x[i], w[i], partial[token]);
                    }
                }
                #pragma unroll
                for (int token = 0; token < Tokens; ++token) {
                    float total = partial[token];
                    for (int shift = 8; shift > 0; shift /= 2) total += sycl::permute_group_by_xor(subgroup, total, shift);
                    if (lane == 0) output[std::size_t(token) * control_rows + row] = total;
                }
                return;
            }
            auto index = group - std::size_t(2 * control_rows);
            const bool is_second = index >= std::size_t(first_rows);
            const auto row = is_second ? index - first_rows : index;
            const auto bank = is_second ? second : first;
            const int stride = is_second ? second_rows : first_rows;
            auto* output = is_second ? second_output : first_output;
            const auto* row_codes = reinterpret_cast<const sycl::uint4*>(bank.codes + row * std::int64_t(width));
            const int chunks = width / 16, blocks = width / a8_block;
            float acc[Tokens]{};
            #pragma unroll 4
            for (int chunk = lane; chunk < chunks; chunk += lanes) {
                const auto packed = row_codes[chunk];
                #pragma unroll
                for (int token = 0; token < Tokens; ++token) {
                    const auto activation = *reinterpret_cast<const sycl::uint4*>(input.codes + std::size_t(token) * width + chunk * 16);
                    int dot = 0;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) dot = dp4a(int(packed[q]), int(activation[q]), dot);
                    acc[token] = sycl::fma(float(dot), input.scales[token * blocks + chunk / (a8_block / 16)], acc[token]);
                }
            }
            #pragma unroll
            for (int token = 0; token < Tokens; ++token) {
                float sum = acc[token];
                for (int shift = 8; shift > 0; shift /= 2) sum += sycl::permute_group_by_xor(subgroup, sum, shift);
                if (lane == 0) output[std::size_t(token) * stride + row] = bf16_bits(sum * bf16_value(bank.scales[row]));
            }
        });
    }); };
    if (tokens == 1) return submit.template operator()<1>();
    if (tokens == 2) return submit.template operator()<2>();
    if (tokens == 3) return submit.template operator()<3>();
    return submit.template operator()<4>();
}

sycl::event build_siq300_table(sycl::queue& queue, const std::int8_t* first_book, std::uint32_t* table,
                               const sycl::event& dependency) {
    if (!first_book || !table) throw std::invalid_argument("Invalid SIQ300 table operands");
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{4096}, [=](sycl::id<1> i) {
            const unsigned field = unsigned(i[0]), index = field & 255u, signs = field >> 8;
            std::uint32_t word = 0;
            for (int j = 0; j < 4; ++j) {
                const int magnitude = first_book[index * 4 + j];
                const int value = (signs >> j) & 1 ? -magnitude : magnitude;
                word |= std::uint32_t(std::uint8_t(std::int8_t(value))) << (8 * j);
            }
            table[i] = word;
        });
    });
}

bool expert_gate_up_siq300_supported(PackedRowView bank, PackedRowEncoding encoding, int rows_per_expert,
                                     int paths, const sycl::queue& queue) {
    const auto sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
    return encoding == PackedRowEncoding::SIQ300 && bank.table && bank.codes && bank.scales && !bank.tiled &&
           bank.width == 2048 && rows_per_expert == 1024 && paths > 0 && paths <= 32 &&
           std::find(sizes.begin(), sizes.end(), std::size_t{16}) != sizes.end();
}

sycl::event expert_gate_up_siq300(sycl::queue& queue, PackedRowView bank, A8Block input,
                                  const int* experts, int paths, int rows_per_expert, int input_repeat,
                                  bool broadcast, std::uint16_t* output, const sycl::event& dependency,
                                  const int* route_info) {
    if (!expert_gate_up_siq300_supported(bank, PackedRowEncoding::SIQ300, rows_per_expert, paths, queue) ||
        !input.codes || !input.scales || !experts || !output || input_repeat <= 0 || (broadcast && input_repeat != 1))
        throw std::invalid_argument("Invalid SIQ300 expert gate/up operands");
    constexpr int width = 2048, half = 512, row_bytes = width / 4 * 12 / 8;  // 768
    constexpr int row_batch = 2, subgroups = 8, workgroup = subgroups * subgroup_width;
    constexpr int groups_per_path = half / (row_batch * subgroups);
    // Every path computes its own rows: serving duplicate experts from one work-group measured no faster
    // (their weights hit in cache), and the follower code cost registers. route_info is used by expert_down only.
    (void)route_info;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<std::uint32_t, 1> table(sycl::range<1>(4096), h);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(paths) * groups_per_path * workgroup}, {workgroup}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(subgroup_width)]] {
            const int linear = item.get_local_linear_id();
            const int lane = linear % subgroup_width, subgroup_index = linear / subgroup_width;
            const auto group = item.get_group_linear_id();
            const int path = int(group / groups_per_path), group_block = int(group % groups_per_path);
            const int expert = experts[path];
            {
                // 16 KB table copy with all loads in flight at once (the scalar loop serialized ~30 us of latency).
                constexpr int per_thread = 1024 / workgroup;
                const auto* source_table = reinterpret_cast<const sycl::uint4*>(bank.table);
                sycl::uint4 staged[per_thread];
                #pragma unroll
                for (int k = 0; k < per_thread; ++k) staged[k] = source_table[linear + k * workgroup];
                #pragma unroll
                for (int k = 0; k < per_thread; ++k) {
                    const int base = (linear + k * workgroup) * 4;
                    table[base] = staged[k].x(); table[base + 1] = staged[k].y();
                    table[base + 2] = staged[k].z(); table[base + 3] = staged[k].w();
                }
            }
            sycl::group_barrier(item.get_group());
            const auto subgroup = item.get_sub_group();
            const int source = broadcast ? 0 : path / input_repeat;
            std::uint32_t activation[32];
            const auto* codes = reinterpret_cast<const sycl::uint4*>(input.codes + std::size_t(source) * width + lane * 128);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const sycl::uint4 v = codes[i];
                activation[4 * i] = v.x(); activation[4 * i + 1] = v.y();
                activation[4 * i + 2] = v.z(); activation[4 * i + 3] = v.w();
            }
            const float activation_scale = input.scales[std::size_t(source) * (width / a8_block) + lane];
            const int first_row = group_block * (row_batch * subgroups) + subgroup_index * row_batch;
            #pragma unroll
            for (int r = 0; r < row_batch; ++r) {
                const auto gate_row = std::size_t(expert) * rows_per_expert + first_row + r;
                const auto up_row = gate_row + half;
                const auto* gate_ptr = reinterpret_cast<const sycl::uint4*>(bank.codes + gate_row * row_bytes + lane * 48);
                const auto* up_ptr = reinterpret_cast<const sycl::uint4*>(bank.codes + up_row * row_bytes + lane * 48);
                std::uint32_t gate[12], up[12];
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const sycl::uint4 g = gate_ptr[i], u = up_ptr[i];
                    gate[4 * i] = g.x(); gate[4 * i + 1] = g.y(); gate[4 * i + 2] = g.z(); gate[4 * i + 3] = g.w();
                    up[4 * i] = u.x(); up[4 * i + 1] = u.y(); up[4 * i + 2] = u.z(); up[4 * i + 3] = u.w();
                }
                int gate_sum = 0, up_sum = 0;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const int bit = 12 * j, word = bit >> 5, shift = bit & 31;
                    std::uint32_t g_field, u_field;
                    if (shift + 12 <= 32) {
                        g_field = (gate[word] >> shift) & 0xfffu;
                        u_field = (up[word] >> shift) & 0xfffu;
                    } else {
                        g_field = ((gate[word] >> shift) | (gate[word + 1] << (32 - shift))) & 0xfffu;
                        u_field = ((up[word] >> shift) | (up[word + 1] << (32 - shift))) & 0xfffu;
                    }
                    gate_sum = dp4a(std::int32_t(table[g_field]), std::int32_t(activation[j]), gate_sum);
                    up_sum = dp4a(std::int32_t(table[u_field]), std::int32_t(activation[j]), up_sum);
                }
                float gate_value = sycl::reduce_over_group(subgroup, float(gate_sum) * activation_scale, sycl::plus<float>{});
                float up_value = sycl::reduce_over_group(subgroup, float(up_sum) * activation_scale, sycl::plus<float>{});
                if (lane == 0) {
                    const float gate_out = rounded(gate_value * bf16_value(bank.scales[gate_row]));
                    const float up_out = rounded(up_value * bf16_value(bank.scales[up_row]));
                    const float active = rounded(gate_out * sigmoid(gate_out));
                    output[std::size_t(path) * half + first_row + r] = bf16_bits(active * up_out);
                }
            }
        });
    });
}

sycl::event build_siq350_table(sycl::queue& queue, const std::int8_t* first_book, std::uint32_t* table,
                               const sycl::event& dependency) {
    if (!first_book || !table) throw std::invalid_argument("Invalid SIQ350 table operands");
    // 1,024 magnitude words; the four sign bits are applied by the kernel.
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{1024}, [=](sycl::id<1> i) {
            std::uint32_t word = 0;
            for (int j = 0; j < 4; ++j) word |= std::uint32_t(std::uint8_t(first_book[i[0] * 4 + j])) << (8 * j);
            table[i] = word;
        });
    });
}

sycl::event build_siq425_table(sycl::queue& queue, const std::int8_t* first_book, const std::int8_t* second_book,
                               std::uint32_t* table, const sycl::event& dependency) {
    if (!first_book || !second_book || !table) throw std::invalid_argument("Invalid SIQ425 table operands");
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{384}, [=](sycl::id<1> i) {
            // word k < 128: first-book pairs 2k, 2k+1; word k >= 128: second-book pairs 2(k-128), 2(k-128)+1
            const bool second = i[0] >= 128;
            const std::size_t base = (second ? i[0] - 128 : i[0]) * 4;
            const std::int8_t* book = second ? second_book : first_book;
            std::uint32_t word = 0;
            for (int j = 0; j < 4; ++j) word |= std::uint32_t(std::uint8_t(book[base + j])) << (8 * j);
            table[i] = word;
        });
    });
}

bool expert_down_supported(PackedRowView bank, PackedRowEncoding encoding, int rows_per_expert, int paths,
                           const sycl::queue& queue) {
    const auto sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
    return (encoding == PackedRowEncoding::SIQ350 || encoding == PackedRowEncoding::SIQ425) && bank.table &&
           bank.codes && bank.scales && !bank.tiled && bank.width == 512 && rows_per_expert > 0 &&
           rows_per_expert % 128 == 0 && paths > 0 && paths <= 64 &&
           std::find(sizes.begin(), sizes.end(), std::size_t{16}) != sizes.end();
}

sycl::event expert_down(sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, A8Block input,
                        const int* experts, int paths, int rows_per_expert, std::uint16_t* output,
                        const sycl::event& dependency, const int* route_info) {
    if (!expert_down_supported(bank, encoding, rows_per_expert, paths, queue) || !input.codes || !input.scales ||
        !experts || !output)
        throw std::invalid_argument("Invalid expert down operands");
    constexpr int width = 512, group = 128, max_members = 3;
    const bool wide = encoding == PackedRowEncoding::SIQ425;
    const std::size_t groups_per_path = std::size_t(rows_per_expert) / group;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<std::uint32_t, 1> act(sycl::range<1>(max_members * (width / 4)), h);
        sycl::local_accessor<float, 1> act_scale(sycl::range<1>(max_members * 4), h);
        sycl::local_accessor<std::uint32_t, 1> magnitudes(sycl::range<1>(wide ? 1 : 1024), h);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(paths) * groups_per_path * group}, {group}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int lid = item.get_local_linear_id();
            const auto wg = item.get_group_linear_id();
            const int path = int(wg / groups_per_path);
            const int row = int(wg % groups_per_path) * group + lid;
            // Paths that picked the same expert share one read of its weights: duplicates are served in groups of
            // three by the first path of each group.
            const int expert = experts[path];
            int members[max_members];
            int member_count = 1, earlier = 0;
            members[0] = path;
            if (route_info) {
                const int info = route_info[path];
                if (info < 0) return;
                member_count = 1 + (info & 3);
                members[1] = (info >> 2) & 31;
                members[2] = (info >> 7) & 31;
            } else {
                for (int other = 0; other < paths; ++other) {
                    if (other == path || experts[other] != expert) continue;
                    if (other < path) ++earlier;
                    else if (member_count < max_members) members[member_count++] = other;
                }
                if (earlier % max_members) return;
            }
            if (earlier) { /* later duplicates of a group start after the owner; keep only the next two */ }
            for (int m = 0; m < member_count; ++m) {
                const auto* source = reinterpret_cast<const std::uint32_t*>(input.codes + std::size_t(members[m]) * width);
                for (int i = lid; i < width / 4; i += group) act[m * (width / 4) + i] = source[i];
                if (lid < 4) act_scale[m * 4 + lid] = input.scales[members[m] * 4 + lid];
            }
            if (!wide) {
                const auto* source_table = reinterpret_cast<const sycl::uint4*>(bank.table);
                constexpr int per_thread = 256 / group;
                sycl::uint4 staged[per_thread];
                #pragma unroll
                for (int k = 0; k < per_thread; ++k) staged[k] = source_table[lid + k * group];
                #pragma unroll
                for (int k = 0; k < per_thread; ++k) {
                    const int base = (lid + k * group) * 4;
                    magnitudes[base] = staged[k].x(); magnitudes[base + 1] = staged[k].y();
                    magnitudes[base + 2] = staged[k].z(); magnitudes[base + 3] = staged[k].w();
                }
            }
            sycl::group_barrier(item.get_group());
            const auto logical = std::size_t(expert) * rows_per_expert + row;
            const auto run = [&]<int Members>() {
                float total[Members];
                #pragma unroll
                for (int m = 0; m < Members; ++m) total[m] = 0.0f;
                if (!wide) {
                    // 14-bit fields: 10-bit magnitude index plus four sign bits; 56 words per row.
                    const auto* rp = reinterpret_cast<const sycl::uint4*>(bank.codes + logical * 224);
                    std::uint32_t w[56];
                    #pragma unroll
                    for (int i = 0; i < 14; ++i) {
                        const sycl::uint4 v = rp[i];
                        w[4 * i] = v.x(); w[4 * i + 1] = v.y(); w[4 * i + 2] = v.z(); w[4 * i + 3] = v.w();
                    }
                    #pragma unroll
                    for (int block = 0; block < 4; ++block) {
                        std::int32_t positive[Members], negative[Members];
                        #pragma unroll
                        for (int m = 0; m < Members; ++m) { positive[m] = 0; negative[m] = 0; }
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) {
                            const int bit = 14 * (32 * block + j), word = bit >> 5, shift = bit & 31;
                            std::uint32_t field = w[word] >> shift;
                            if (shift + 14 > 32) field |= w[word + 1] << (32 - shift);
                            const std::uint32_t magnitude = magnitudes[field & 1023u];
                            const std::uint32_t signs = (field >> 10) & 15u;
                            const std::uint32_t mask = ((signs * 0x00204081u) & 0x01010101u) * 0xFFu;
                            #pragma unroll
                            for (int m = 0; m < Members; ++m) {
                                const std::int32_t activation = std::int32_t(act[m * (width / 4) + block * 32 + j]);
                                positive[m] = dp4a(std::int32_t(magnitude), activation, positive[m]);
                                negative[m] = dp4a(std::int32_t(magnitude & mask), activation, negative[m]);
                            }
                        }
                        #pragma unroll
                        for (int m = 0; m < Members; ++m)
                            total[m] += float(positive[m] - 2 * negative[m]) * act_scale[m * 4 + block];
                    }
                } else {
                    const auto* words = reinterpret_cast<const std::uint32_t*>(bank.codes + logical * 272);
                    const auto* pairs = reinterpret_cast<const std::uint16_t*>(bank.table);
                    for (int block = 0; block < 4; ++block) {
                        std::int32_t sum[Members];
                        #pragma unroll
                        for (int m = 0; m < Members; ++m) sum[m] = 0;
                        const std::uint32_t* w = words + block * 17;
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) {
                            const int bit = 17 * j, word = bit >> 5, shift = bit & 31;
                            std::uint32_t field = w[word] >> shift;
                            if (shift + 17 > 32) field |= w[word + 1] << (32 - shift);
                            const std::uint32_t entry = std::uint32_t(pairs[field & 255u]) |
                                                        (std::uint32_t(pairs[256 + ((field >> 8) & 511u)]) << 16);
                            #pragma unroll
                            for (int m = 0; m < Members; ++m)
                                sum[m] = dp4a(std::int32_t(entry), std::int32_t(act[m * (width / 4) + block * 32 + j]), sum[m]);
                        }
                        #pragma unroll
                        for (int m = 0; m < Members; ++m) total[m] += float(sum[m]) * act_scale[m * 4 + block];
                    }
                }
                const float scale = bf16_value(bank.scales[logical]);
                #pragma unroll
                for (int m = 0; m < Members; ++m)
                    output[std::size_t(members[m]) * rows_per_expert + row] = bf16_bits(total[m] * scale);
            };
            if (member_count == 1) run.template operator()<1>();
            else if (member_count == 2) run.template operator()<2>();
            else run.template operator()<3>();
        });
    });
}

}  // namespace shifter_native::ops::sycl_backend
