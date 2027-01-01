#include "shifter/kernels/sycl/linear/pquant/moe_prefill.h"

#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/kernels/sycl/linear/pquant/expert_decode.h"

#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace shifter_native::ops::sycl_backend {
namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;

constexpr int subgroup_width = 16;
constexpr int rotation_width = 512;

float rounded(float value) { return bf16_value(bf16_bits(value)); }
float sigmoid(float value) { return 1.0f / (1.0f + sycl::exp(-value)); }

template<PackedRowEncoding Encoding> struct Siq;
template<> struct Siq<PackedRowEncoding::SIQ300> {
    static constexpr int bits = 12, fields = 32, words = 12, table_words = 4096;
};
template<> struct Siq<PackedRowEncoding::SIQ350> {
    static constexpr int bits = 14, fields = 32, words = 14, table_words = 4096;
};
template<> struct Siq<PackedRowEncoding::SIQ425> {
    static constexpr int bits = 17, fields = 32, words = 17, table_words = 384;
};

// Signed INT8 effective weight of an SIQ row at one column (rows are never tiled here).
inline int decode_siq(PackedRowView bank, PackedRowEncoding encoding, std::int64_t row, int col) {
    const int bits = static_cast<int>(encoding);
    const auto stride = std::int64_t(bank.width / 4) * bits / 8;
    const auto* bytes = bank.codes + row * stride;
    const auto bit = std::int64_t(col / 4) * bits;
    const auto byte = bit / 8;
    unsigned word = bytes[byte];
    if (bit % 8 + bits > 8) word |= unsigned(bytes[byte + 1]) << 8;
    if (bit % 8 + bits > 16) word |= unsigned(bytes[byte + 2]) << 16;
    const int field = (word >> (bit % 8)) & ((1u << bits) - 1);
    if (encoding == PackedRowEncoding::SIQ425) {
        if (col & 2) return bank.second_book[(field >> 8) * 2 + (col & 1)];
        return bank.first_book[(field & 255) * 2 + (col & 1)];
    }
    const int index_bits = encoding == PackedRowEncoding::SIQ300 ? 8 : 10;
    const int magnitude = bank.first_book[(field & ((1 << index_bits) - 1)) * 4 + (col & 3)];
    return (field >> (index_bits + (col & 3))) & 1 ? -magnitude : magnitude;
}

template<int Bits, int Fields, int Words>
inline void unpack_fields(const std::uint32_t (&words)[Words], std::uint32_t (&fields)[Fields]) {
    #pragma unroll
    for (int f = 0; f < Fields; ++f) {
        const int bit = Bits * f, word = bit >> 5, shift = bit & 31;
        std::uint32_t value = words[word] >> shift;
        if (shift + Bits > 32) value |= words[word + 1] << (32 - shift);
        fields[f] = value & ((1u << Bits) - 1u);
    }
}

// The four signed INT8 weights of one field, packed little-endian (one VNNI word of the B operand).
template<PackedRowEncoding Encoding, class Table>
inline std::uint32_t field_word(const Table& table, std::uint32_t field) {
    if constexpr (Encoding == PackedRowEncoding::SIQ300) {
        return table[field];
    } else if constexpr (Encoding == PackedRowEncoding::SIQ350) {
        const std::uint32_t index = field & 1023u, signs = (field >> 10) & 15u;
        return (table[((signs & 3u) << 10) | index] & 0x0000FFFFu) |
               (table[((signs >> 2) << 10) | index] & 0xFFFF0000u);
    } else {
        // Table words 0..127 hold the 256 first-book pairs, words 128..383 the 512 second-book pairs.
        const std::uint32_t first = field & 255u, second = (field >> 8) & 511u;
        const std::uint32_t low = (table[first >> 1] >> ((first & 1u) * 16u)) & 0xFFFFu;
        const std::uint32_t high = (table[128u + (second >> 1)] >> ((second & 1u) * 16u)) & 0xFFFFu;
        return low | (high << 16);
    }
}

template<PackedRowEncoding Encoding>
sycl::event gemm_impl(sycl::queue& queue, PackedRowView bank, const std::uint32_t* table, int rows_per_expert,
                      ProtectedA8Input input, MoeRoutePlan plan, std::uint16_t* output,
                      const sycl::event& dependency) {
    using Traits = Siq<Encoding>;
    constexpr int m = 8, n = 16, k = 32, tile_m = 4, tile_n = 2, sub_groups = 4;
    constexpr int unit_rows = tile_n * n;                  // weight rows per sub-group
    constexpr int step_fields = Traits::fields;            // fields (4 weights each) per row per iteration
    constexpr int step_depth = step_fields * 4;            // columns per iteration
    constexpr int k_steps = step_depth / k;                // matrix k-steps per iteration
    const int width = bank.width;
    const int n_units = rows_per_expert / unit_rows;
    const int row_bytes = width / 4 * Traits::bits / 8;
    const std::size_t work_groups = std::size_t(plan.tile_capacity) * n_units / sub_groups;
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        sycl::local_accessor<std::uint32_t, 1> shared_table(sycl::range<1>(Traits::table_words), handler);
        sycl::local_accessor<std::uint32_t, 1> scratch(sycl::range<1>(sub_groups * 1024), handler);
        handler.parallel_for(
            sycl::nd_range<1>{work_groups * sub_groups * subgroup_width, sub_groups * subgroup_width},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(subgroup_width)]] {
                constexpr auto global = sycl::access::address_space::global_space;
                constexpr auto local = sycl::access::address_space::local_space;
                constexpr auto decoration = sycl::access::decorated::no;
                const auto sg = item.get_sub_group();
                const int lane = int(sg.get_local_linear_id());
                const int sg_index = int(sg.get_group_linear_id());
                const std::size_t group = item.get_group_linear_id();
                const std::size_t unit = group * sub_groups + sg_index;
                const int tile = int((group * sub_groups) / n_units);
                const int expert = plan.tile_expert[tile];
                if (expert < 0) return;
                // Decode table to SLM, four words per work-item and step.
#ifndef MOE_ABLATE_TABLE
                {
                    const auto* source = reinterpret_cast<const sycl::uint4*>(table);
                    for (int i = int(item.get_local_linear_id()); i < Traits::table_words / 4; i += sub_groups * subgroup_width) {
                        const sycl::uint4 v = source[i];
                        shared_table[4 * i] = v.x(); shared_table[4 * i + 1] = v.y();
                        shared_table[4 * i + 2] = v.z(); shared_table[4 * i + 3] = v.w();
                    }
                }
#endif
                sycl::group_barrier(item.get_group());
                const std::size_t row0 = std::size_t(tile) * moe_tile_tokens;
                const int n0 = int(unit % n_units) * unit_rows;
                const std::int64_t weight_row = std::int64_t(expert) * rows_per_expert + n0;
                const int slab_base = sg_index * 1024;
                std::int8_t* slab_bytes = reinterpret_cast<std::int8_t*>(scratch.template get_multi_ptr<decoration>().get_raw() + slab_base);
                const std::int8_t* activation = input.codes + row0 * width;

                mx::joint_matrix<sycl::sub_group, std::int32_t, mx::use::accumulator, m, n> acc[tile_m][tile_n];
                #pragma unroll
                for (int i = 0; i < tile_m; ++i)
                    #pragma unroll
                    for (int j = 0; j < tile_n; ++j) mx::joint_matrix_fill(sg, acc[i][j], 0);

                const std::uint32_t* row_words[tile_n];
                #pragma unroll
                for (int j = 0; j < tile_n; ++j)
                    row_words[j] = reinterpret_cast<const std::uint32_t*>(
                        bank.codes + (weight_row + j * n + lane) * row_bytes);

                for (int iteration = 0; iteration < width / step_depth; ++iteration) {
#ifndef MOE_ABLATE_DEQUANT
                    #pragma unroll
                    for (int j = 0; j < tile_n; ++j) {
                        std::uint32_t words[Traits::words];
                        const std::uint32_t* source = row_words[j] + iteration * Traits::words;
#ifdef MOE_ABLATE_WORDS
                        #pragma unroll
                        for (int w = 0; w < Traits::words; ++w) words[w] = 0x12345678u * (w + 1 + iteration + lane);
#else
                        if constexpr (Encoding == PackedRowEncoding::SIQ300) {
                            #pragma unroll
                            for (int v = 0; v < Traits::words / 4; ++v) {
                                const sycl::uint4 q = reinterpret_cast<const sycl::uint4*>(source)[v];
                                words[4 * v] = q.x(); words[4 * v + 1] = q.y(); words[4 * v + 2] = q.z(); words[4 * v + 3] = q.w();
                            }
                        } else if constexpr (Encoding == PackedRowEncoding::SIQ350) {
                            #pragma unroll
                            for (int v = 0; v < Traits::words / 2; ++v) {
                                const sycl::uint2 q = reinterpret_cast<const sycl::uint2*>(source)[v];
                                words[2 * v] = q.x(); words[2 * v + 1] = q.y();
                            }
                        } else {
                            #pragma unroll
                            for (int w = 0; w < Traits::words; ++w) words[w] = source[w];
                        }
#endif
                        std::uint32_t fields[step_fields];
                        unpack_fields<Traits::bits>(words, fields);
                        #pragma unroll
                        for (int f = 0; f < step_fields; ++f)
#ifdef MOE_ABLATE_LOOKUP
                            scratch[slab_base + ((f / 8) * tile_n + j) * 128 + (f % 8) * subgroup_width + lane] = fields[f];
#else
                            scratch[slab_base + ((f / 8) * tile_n + j) * 128 + (f % 8) * subgroup_width + lane] =
                                field_word<Encoding>(shared_table, fields[f]);
#endif
                    }
#endif
                    sycl::group_barrier(sg);
                    #pragma unroll
                    for (int step = 0; step < k_steps; ++step) {
                        const int depth = iteration * step_depth + step * k;
                        mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::a, m, k, mx::layout::row_major> a[tile_m];
                        mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::b, k, n, mx::layout::ext_intel_packed> b[tile_n];
                        #pragma unroll
                        for (int i = 0; i < tile_m; ++i)
                            mx::joint_matrix_load(sg, a[i],
                                sycl::address_space_cast<global, decoration>(activation + std::size_t(i * m) * width + depth), width);
                        #pragma unroll
                        for (int j = 0; j < tile_n; ++j)
                            mx::joint_matrix_load(sg, b[j],
                                sycl::address_space_cast<local, decoration>(slab_bytes + (step * tile_n + j) * 512), n * 4);
#ifndef MOE_ABLATE_MAD
                        #pragma unroll
                        for (int i = 0; i < tile_m; ++i)
                            #pragma unroll
                            for (int j = 0; j < tile_n; ++j) mx::joint_matrix_mad(sg, acc[i][j], a[i], b[j], acc[i][j]);
#else
                        mx::joint_matrix_mad(sg, acc[0][0], a[3], b[1], acc[0][0]);
#endif
                    }
                    sycl::group_barrier(sg);
                }

                // Accumulators -> SLM (32 tokens x 32 rows) -> publish.
                std::int32_t* stage = reinterpret_cast<std::int32_t*>(slab_bytes);
                #pragma unroll
                for (int i = 0; i < tile_m; ++i)
                    #pragma unroll
                    for (int j = 0; j < tile_n; ++j)
                        mx::joint_matrix_store(sg, acc[i][j],
                            sycl::address_space_cast<local, decoration>(stage + i * m * unit_rows + j * n),
                            unit_rows, mx::layout::row_major);
                sycl::group_barrier(sg);
                float row_scale[tile_n];
                #pragma unroll
                for (int j = 0; j < tile_n; ++j) row_scale[j] = bf16_value(bank.scales[weight_row + j * n + lane]);
                for (int t = 0; t < moe_tile_tokens; ++t) {
                    const std::size_t row = row0 + t;
                    if (plan.sorted_path[row] < 0) continue;
                    const float token_scale = input.scales[row];
                    const int count = input.correction_counts[row];
                    #pragma unroll
                    for (int j = 0; j < tile_n; ++j) {
                        const std::int64_t weight = weight_row + j * n + lane;
                        float correction = 0.0f;
                        for (int c = 0; c < count; ++c) {
                            const auto slot = row * input.correction_stride + c;
                            correction = sycl::fma(float(decode_siq(bank, Encoding, weight, input.correction_columns[slot])),
                                                   input.correction_values[slot], correction);
                        }
                        const float corrected = float(std::int32_t(scratch[slab_base + t * unit_rows + j * n + lane])) * token_scale + correction;
                        output[row * rows_per_expert + n0 + j * n + lane] = bf16_bits(corrected * row_scale[j]);
                    }
                }
            });
    });
}

// Work-group = 8 sub-groups: `moe_group_tiles` token tiles x (8 / moe_group_tiles) units of 32 weight rows. Every
// iteration the whole work-group decodes the weights of its 256 / moe_group_tiles rows for 256 columns into local
// memory once; each sub-group then multiplies its own 32-token tile with its own 32 rows.
template<PackedRowEncoding Encoding>
sycl::event gemm_shared_impl(sycl::queue& queue, PackedRowView bank, const std::uint32_t* table, int rows_per_expert,
                             ProtectedA8Input input, MoeRoutePlan plan, std::uint16_t* output,
                             const sycl::event& dependency) {
    using Traits = Siq<Encoding>;
    constexpr int T = moe_group_tiles;
    constexpr int m = 8, n = 16, k = 32, tile_m = 4, tile_n = 2, sub_groups = 8, threads = sub_groups * subgroup_width;
    constexpr int R = 256 / T;                              // weight rows per work-group
    constexpr int row_units = R / 32;                       // units of 32 rows (sub-groups per token tile)
    constexpr int row16s = R / 16;
    constexpr int depth = 2 * Traits::fields * 4;           // columns per iteration: two decode halves of 128
    constexpr int ksteps = depth / k;
    constexpr int jobs_per_lane = R * 2 / threads;
    constexpr int slab_dwords = row16s * ksteps * 128;
    constexpr int stage_dwords = sub_groups * 32 * 32;
    constexpr int scratch_dwords = slab_dwords > stage_dwords ? slab_dwords : stage_dwords;
    static_assert(R % 64 == 0 && jobs_per_lane >= 1);
    const int width = bank.width;
#ifdef MOE2_ONE_ITER
    const int iterations = 1;
#else
    const int iterations = width / depth;
#endif
    const int row_bytes = width / 4 * Traits::bits / 8;
    const int row_blocks = rows_per_expert / R;
    const std::size_t groups = std::size_t(plan.tile_capacity + T - 1) / T;
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        sycl::local_accessor<std::uint32_t, 1> shared_table(sycl::range<1>(Traits::table_words), handler);
        sycl::local_accessor<std::uint32_t, 1> scratch(sycl::range<1>(scratch_dwords), handler);
        handler.parallel_for(
            sycl::nd_range<1>{groups * row_blocks * threads, threads},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(subgroup_width)]] {
                constexpr auto global = sycl::access::address_space::global_space;
                constexpr auto local = sycl::access::address_space::local_space;
                constexpr auto decoration = sycl::access::decorated::no;
                const auto sg = item.get_sub_group();
                const int lane = int(sg.get_local_linear_id());
                const int sg_index = int(sg.get_group_linear_id());
                const int lid = int(item.get_local_linear_id());
                const std::size_t wg = item.get_group_linear_id();
                const std::size_t group = wg / row_blocks;
                const int row_block = int(wg % row_blocks);
                const int first_tile = int(group) * T;
                const int expert = plan.tile_expert[first_tile];
                if (expert < 0) return;
                const int token_tile = sg_index / row_units, unit = sg_index % row_units;
                const int tile = first_tile + token_tile;
                const bool active = tile < plan.tile_capacity && plan.sorted_path[std::size_t(tile) * moe_tile_tokens] >= 0;
                {
                    const auto* source = reinterpret_cast<const sycl::uint4*>(table);
                    for (int i = lid; i < Traits::table_words / 4; i += threads) {
                        const sycl::uint4 v = source[i];
                        shared_table[4 * i] = v.x(); shared_table[4 * i + 1] = v.y();
                        shared_table[4 * i + 2] = v.z(); shared_table[4 * i + 3] = v.w();
                    }
                }
                const std::int64_t weight_base = std::int64_t(expert) * rows_per_expert + std::int64_t(row_block) * R;
                std::int8_t* slab_bytes = reinterpret_cast<std::int8_t*>(scratch.template get_multi_ptr<decoration>().get_raw());
                const std::size_t row0 = std::size_t(tile) * moe_tile_tokens;
                const std::int8_t* activation = input.codes + row0 * width;

                mx::joint_matrix<sycl::sub_group, std::int32_t, mx::use::accumulator, m, n> acc[tile_m][tile_n];
                #pragma unroll
                for (int i = 0; i < tile_m; ++i)
                    #pragma unroll
                    for (int j = 0; j < tile_n; ++j) mx::joint_matrix_fill(sg, acc[i][j], 0);

                for (int iteration = 0; iteration < iterations; ++iteration) {
                    sycl::group_barrier(item.get_group());   // the previous iteration's matrix reads are done
#ifndef MOE2_NO_DECODE
                    #pragma unroll
                    for (int q = 0; q < jobs_per_lane; ++q) {
                        const int job = lid + q * threads;
                        const int half = job / R, r = job % R;
                        const std::uint32_t* source = reinterpret_cast<const std::uint32_t*>(
                            bank.codes + (weight_base + r) * row_bytes) + (iteration * 2 + half) * Traits::words;
                        std::uint32_t words[Traits::words];
                        if constexpr (Encoding == PackedRowEncoding::SIQ300) {
                            #pragma unroll
                            for (int v = 0; v < Traits::words / 4; ++v) {
                                const sycl::uint4 value = reinterpret_cast<const sycl::uint4*>(source)[v];
                                words[4 * v] = value.x(); words[4 * v + 1] = value.y();
                                words[4 * v + 2] = value.z(); words[4 * v + 3] = value.w();
                            }
                        } else if constexpr (Encoding == PackedRowEncoding::SIQ350) {
                            #pragma unroll
                            for (int v = 0; v < Traits::words / 2; ++v) {
                                const sycl::uint2 value = reinterpret_cast<const sycl::uint2*>(source)[v];
                                words[2 * v] = value.x(); words[2 * v + 1] = value.y();
                            }
                        } else {
                            #pragma unroll
                            for (int w = 0; w < Traits::words; ++w) words[w] = source[w];
                        }
                        std::uint32_t fields[Traits::fields];
                        unpack_fields<Traits::bits>(words, fields);
                        const int tile_base = ((r / 16) * ksteps + half * 4) * 128 + lane;
                        #pragma unroll
                        for (int f = 0; f < Traits::fields; ++f)
                            scratch[tile_base + (f / 8) * 128 + (f % 8) * subgroup_width] = field_word<Encoding>(shared_table, fields[f]);
                    }
#endif
                    sycl::group_barrier(item.get_group());
                    if (active) {
                        #pragma unroll
                        for (int step = 0; step < ksteps; ++step) {
                            mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::a, m, k, mx::layout::row_major> a[tile_m];
                            mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::b, k, n, mx::layout::ext_intel_packed> b[tile_n];
#ifdef MOE2_NO_AROW
                            if (step == 0)
#endif
                            #pragma unroll
                            for (int i = 0; i < tile_m; ++i)
                                mx::joint_matrix_load(sg, a[i], sycl::address_space_cast<global, decoration>(
                                    activation + std::size_t(i * m) * width + iteration * depth + step * k), width);
                            #pragma unroll
                            for (int j = 0; j < tile_n; ++j)
                                mx::joint_matrix_load(sg, b[j], sycl::address_space_cast<local, decoration>(
                                    slab_bytes + ((unit * tile_n + j) * ksteps + step) * 512), n * 4);
#ifdef MOE2_NO_MAD
                            if (step == 0)
#endif
                            #pragma unroll
                            for (int i = 0; i < tile_m; ++i)
                                #pragma unroll
                                for (int j = 0; j < tile_n; ++j) mx::joint_matrix_mad(sg, acc[i][j], a[i], b[j], acc[i][j]);
                        }
                    }
                }
                sycl::group_barrier(item.get_group());   // the staging area overlaps the decoded weights
                if (!active) return;

                // Accumulators -> local memory [32 tokens][32 rows] -> eight consecutive rows per lane.
                std::int32_t* stage = reinterpret_cast<std::int32_t*>(slab_bytes) + sg_index * 1024;
                #pragma unroll
                for (int i = 0; i < tile_m; ++i)
                    #pragma unroll
                    for (int j = 0; j < tile_n; ++j)
                        mx::joint_matrix_store(sg, acc[i][j],
                            sycl::address_space_cast<local, decoration>(stage + i * m * 32 + j * n), 32, mx::layout::row_major);
                sycl::group_barrier(sg);
                const int row_group = lane & 3, token_lane = lane >> 2;
                const std::int64_t weight_row = weight_base + unit * 32 + row_group * 8;
                float row_scale[8];
                {
                    const sycl::uint4 packed = *reinterpret_cast<const sycl::uint4*>(bank.scales + weight_row);
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        row_scale[2 * w] = bf16_value(std::uint16_t(packed[w] & 0xffffu));
                        row_scale[2 * w + 1] = bf16_value(std::uint16_t(packed[w] >> 16));
                    }
                }
                const int n0 = row_block * R + unit * 32 + row_group * 8;
                #pragma unroll 1
                for (int step = 0; step < moe_tile_tokens / 4; ++step) {
                    const int t = step * 4 + token_lane;
                    const std::size_t row = row0 + t;
                    if (plan.sorted_path[row] < 0) continue;
                    const float token_scale = input.scales[row];
                    const int count = input.correction_counts[row];
                    float corrections[8]{};
                    for (int c = 0; c < count; ++c) {
                        const auto slot = row * input.correction_stride + c;
                        const int column = input.correction_columns[slot];
                        const float value = input.correction_values[slot];
                        #pragma unroll
                        for (int e = 0; e < 8; ++e)
                            corrections[e] = sycl::fma(float(decode_siq(bank, Encoding, weight_row + e, column)), value, corrections[e]);
                    }
                    std::uint32_t packed[4];
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        std::uint32_t pair = 0;
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int e = 2 * w + h;
                            const float corrected = float(stage[t * 32 + row_group * 8 + e]) * token_scale + corrections[e];
                            pair |= std::uint32_t(bf16_bits(corrected * row_scale[e])) << (16 * h);
                        }
                        packed[w] = pair;
                    }
                    *reinterpret_cast<sycl::uint4*>(output + row * rows_per_expert + n0) = sycl::uint4(packed[0], packed[1], packed[2], packed[3]);
                }
            });
    });
}

// Software-pipelined variant: one decode job per lane (a row's 32-field block, 128 columns) per iteration, two slabs, one
// barrier per iteration. The next block's words are loaded before the matrix work of the current one, which then runs
// while the lookups for the next block are issued. Requires 256 / moe_group_tiles == 128 weight rows per work-group.
template<PackedRowEncoding Encoding>
sycl::event gemm_pipelined_impl(sycl::queue& queue, PackedRowView bank, const std::uint32_t* table, int rows_per_expert,
                                ProtectedA8Input input, MoeRoutePlan plan, std::uint16_t* output,
                                const sycl::event& dependency) {
    using Traits = Siq<Encoding>;
    constexpr int T = moe_group_tiles;
    static_assert(T == 2, "the pipelined MoE kernel is written for two token tiles per work-group");
    constexpr int m = 8, n = 16, k = 32, tile_m = 4, tile_n = 2, sub_groups = 8, threads = sub_groups * subgroup_width;
    constexpr int R = 128, row_units = 4;
    constexpr int depth = Traits::fields * 4;               // 128 columns per iteration
    constexpr int ksteps = depth / k;                       // 4
    constexpr int slab_dwords = (R / 16) * ksteps * 128;    // 8 * 4 * 128 = 4096 (16 KB)
    constexpr int stage_dwords = sub_groups * 32 * 32;      // 8192 (32 KB): both slabs
    const int width = bank.width;
    const int iterations = width / depth;
    const int row_bytes = width / 4 * Traits::bits / 8;
    const int row_blocks = rows_per_expert / R;
    const std::size_t groups = std::size_t(plan.tile_capacity + T - 1) / T;
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        sycl::local_accessor<std::uint32_t, 1> shared_table(sycl::range<1>(Traits::table_words), handler);
        sycl::local_accessor<std::uint32_t, 1> scratch(sycl::range<1>(stage_dwords), handler);
        handler.parallel_for(
            sycl::nd_range<1>{groups * row_blocks * threads, threads},
            sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(subgroup_width)]] {
                constexpr auto global = sycl::access::address_space::global_space;
                constexpr auto local = sycl::access::address_space::local_space;
                constexpr auto decoration = sycl::access::decorated::no;
                const auto sg = item.get_sub_group();
                const int lane = int(sg.get_local_linear_id());
                const int sg_index = int(sg.get_group_linear_id());
                const int lid = int(item.get_local_linear_id());
                const std::size_t wg = item.get_group_linear_id();
                const std::size_t group = wg / row_blocks;
                const int row_block = int(wg % row_blocks);
                const int first_tile = int(group) * T;
                const int expert = plan.tile_expert[first_tile];
                if (expert < 0) return;
                const int token_tile = sg_index / row_units, unit = sg_index % row_units;
                const int tile = first_tile + token_tile;
                const bool active = tile < plan.tile_capacity && plan.sorted_path[std::size_t(tile) * moe_tile_tokens] >= 0;
                const std::size_t row0 = std::size_t(tile) * moe_tile_tokens;
                const std::int64_t weight_base = std::int64_t(expert) * rows_per_expert + std::int64_t(row_block) * R;

                // Epilogue operands of this lane's tokens, requested early so their latency overlaps the main loop.
                const int row_group = lane & 3, token_lane = lane >> 2;
                float token_scales[8];
                int token_counts[8];
                bool token_valid[8];
                #pragma unroll
                for (int step = 0; step < 8; ++step) {
                    const std::size_t row = row0 + step * 4 + token_lane;
                    token_valid[step] = active && plan.sorted_path[row] >= 0;
                    token_scales[step] = token_valid[step] ? input.scales[row] : 0.0f;
                    token_counts[step] = token_valid[step] ? input.correction_counts[row] : 0;
                }
#ifndef MOE2_NO_TABLE
                {
                    const auto* source = reinterpret_cast<const sycl::uint4*>(table);
                    for (int i = lid; i < Traits::table_words / 4; i += threads) {
                        const sycl::uint4 v = source[i];
                        shared_table[4 * i] = v.x(); shared_table[4 * i + 1] = v.y();
                        shared_table[4 * i + 2] = v.z(); shared_table[4 * i + 3] = v.w();
                    }
                }
#endif
                sycl::group_barrier(item.get_group());
#ifdef MOE2_EXIT_AFTER_TABLE
                if (token_scales[0] == 12345.0f) output[0] = 1;
                return;
#endif
                std::int8_t* slab_bytes = reinterpret_cast<std::int8_t*>(scratch.template get_multi_ptr<decoration>().get_raw());
                const std::int8_t* activation = input.codes + row0 * width;
                const std::uint32_t* row_source = reinterpret_cast<const std::uint32_t*>(bank.codes + (weight_base + lid) * row_bytes);
                const int tile_base = ((lid / 16) * ksteps) * 128 + lane;

                const auto load_words = [&](int iteration, std::uint32_t (&words)[Traits::words]) {
                    const std::uint32_t* source = row_source + iteration * Traits::words;
                    if constexpr (Encoding == PackedRowEncoding::SIQ300) {
                        #pragma unroll
                        for (int v = 0; v < Traits::words / 4; ++v) {
                            const sycl::uint4 value = reinterpret_cast<const sycl::uint4*>(source)[v];
                            words[4 * v] = value.x(); words[4 * v + 1] = value.y();
                            words[4 * v + 2] = value.z(); words[4 * v + 3] = value.w();
                        }
                    } else if constexpr (Encoding == PackedRowEncoding::SIQ350) {
                        #pragma unroll
                        for (int v = 0; v < Traits::words / 2; ++v) {
                            const sycl::uint2 value = reinterpret_cast<const sycl::uint2*>(source)[v];
                            words[2 * v] = value.x(); words[2 * v + 1] = value.y();
                        }
                    } else {
                        #pragma unroll
                        for (int w = 0; w < Traits::words; ++w) words[w] = source[w];
                    }
                };
                const auto decode_into = [&](const std::uint32_t (&words)[Traits::words], int buffer) {
                    std::uint32_t fields[Traits::fields];
                    unpack_fields<Traits::bits>(words, fields);
                    #pragma unroll
                    for (int f = 0; f < Traits::fields; ++f)
                        scratch[buffer * slab_dwords + tile_base + (f / 8) * 128 + (f % 8) * subgroup_width] =
                            field_word<Encoding>(shared_table, fields[f]);
                };

                mx::joint_matrix<sycl::sub_group, std::int32_t, mx::use::accumulator, m, n> acc[tile_m][tile_n];
                #pragma unroll
                for (int i = 0; i < tile_m; ++i)
                    #pragma unroll
                    for (int j = 0; j < tile_n; ++j) mx::joint_matrix_fill(sg, acc[i][j], 0);

#ifndef MOE3_NO_DECODE
                {
                    std::uint32_t words[Traits::words];
                    load_words(0, words);
                    decode_into(words, 0);
                }
#endif
                sycl::group_barrier(item.get_group());
                for (int iteration = 0; iteration < iterations; ++iteration) {
                    const int buffer = iteration & 1;
                    std::uint32_t next_words[Traits::words];
                    const bool more = iteration + 1 < iterations;
#ifndef MOE3_NO_DECODE
                    if (more) load_words(iteration + 1, next_words);
#endif
                    if (active) {
                        #pragma unroll
                        for (int step = 0; step < ksteps; ++step) {
                            mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::a, m, k, mx::layout::row_major> a[tile_m];
                            mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::b, k, n, mx::layout::ext_intel_packed> b[tile_n];
#ifdef MOE3_NO_AROW
                            if (step == 0)
#endif
                            #pragma unroll
                            for (int i = 0; i < tile_m; ++i)
                                mx::joint_matrix_load(sg, a[i], sycl::address_space_cast<global, decoration>(
                                    activation + std::size_t(i * m) * width + iteration * depth + step * k), width);
                            #pragma unroll
                            for (int j = 0; j < tile_n; ++j)
                                mx::joint_matrix_load(sg, b[j], sycl::address_space_cast<local, decoration>(
                                    slab_bytes + buffer * slab_dwords * 4 + ((unit * tile_n + j) * ksteps + step) * 512), n * 4);
#ifdef MOE3_NO_MAD
                            if (step == 0)
#endif
                            #pragma unroll
                            for (int i = 0; i < tile_m; ++i)
                                #pragma unroll
                                for (int j = 0; j < tile_n; ++j) mx::joint_matrix_mad(sg, acc[i][j], a[i], b[j], acc[i][j]);
                        }
                    }
#ifndef MOE3_NO_DECODE
                    if (more) decode_into(next_words, buffer ^ 1);
#endif
                    sycl::group_barrier(item.get_group());
                }
                if (!active) return;
#ifdef MOE3_NO_EPILOGUE
                {
                    std::int32_t probe = 0;
                    #pragma unroll
                    for (int i = 0; i < tile_m; ++i)
                        #pragma unroll
                        for (int j = 0; j < tile_n; ++j) {
                            mx::joint_matrix_store(sg, acc[i][j], sycl::address_space_cast<local, decoration>(reinterpret_cast<std::int32_t*>(slab_bytes) + sg_index * 1024), 32, mx::layout::row_major);
                            probe += reinterpret_cast<std::int32_t*>(slab_bytes)[sg_index * 1024 + lane];
                        }
                    if (probe == 0x7654321) output[0] = 1;
                    return;
                }
#endif

                // Accumulators -> local memory [32 tokens][32 rows] -> eight consecutive rows per lane.
                std::int32_t* stage = reinterpret_cast<std::int32_t*>(slab_bytes) + sg_index * 1024;
                #pragma unroll
                for (int i = 0; i < tile_m; ++i)
                    #pragma unroll
                    for (int j = 0; j < tile_n; ++j)
                        mx::joint_matrix_store(sg, acc[i][j],
                            sycl::address_space_cast<local, decoration>(stage + i * m * 32 + j * n), 32, mx::layout::row_major);
                sycl::group_barrier(sg);
                const std::int64_t weight_row = weight_base + unit * 32 + row_group * 8;
                float row_scale[8];
                {
                    const sycl::uint4 packed = *reinterpret_cast<const sycl::uint4*>(bank.scales + weight_row);
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        row_scale[2 * w] = bf16_value(std::uint16_t(packed[w] & 0xffffu));
                        row_scale[2 * w + 1] = bf16_value(std::uint16_t(packed[w] >> 16));
                    }
                }
                const int n0 = row_block * R + unit * 32 + row_group * 8;
                #pragma unroll
                for (int step = 0; step < 8; ++step) {
                    if (!token_valid[step]) continue;
                    const int t = step * 4 + token_lane;
                    const std::size_t row = row0 + t;
                    float corrections[8]{};
                    for (int c = 0; c < token_counts[step]; ++c) {
                        const auto slot = row * input.correction_stride + c;
                        const int column = input.correction_columns[slot];
                        const float value = input.correction_values[slot];
                        #pragma unroll
                        for (int e = 0; e < 8; ++e)
                            corrections[e] = sycl::fma(float(decode_siq(bank, Encoding, weight_row + e, column)), value, corrections[e]);
                    }
                    std::uint32_t packed[4];
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        std::uint32_t pair = 0;
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int e = 2 * w + h;
                            const float corrected = float(stage[t * 32 + row_group * 8 + e]) * token_scales[step] + corrections[e];
                            pair |= std::uint32_t(bf16_bits(corrected * row_scale[e])) << (16 * h);
                        }
                        packed[w] = pair;
                    }
#ifdef MOE2_NO_STORE
                    if (packed[0] == 0x12345678u && packed[1] == 0x9abcdefu)
#endif
                    *reinterpret_cast<sycl::uint4*>(output + row * rows_per_expert + n0) = sycl::uint4(packed[0], packed[1], packed[2], packed[3]);
                }
            });
    });
}

// Producer/consumer variant: a work-group of 16 sub-groups. Eight consumers (two token tiles x four units of 32 rows) run
// the matrix work of one decoded block while the other eight (producers) decode the next block of the 128 weight rows
// into the second slab; one barrier per iteration. Requires 256 / moe_group_tiles == 128 weight rows per work-group.
template<PackedRowEncoding Encoding>
sycl::event gemm_specialized_impl(sycl::queue& queue, PackedRowView bank, const std::uint32_t* table, int rows_per_expert,
                                  ProtectedA8Input input, MoeRoutePlan plan, std::uint16_t* output,
                                  const sycl::event& dependency) {
    using Traits = Siq<Encoding>;
    constexpr int T = moe_group_tiles;
    static_assert(T == 2, "the specialized MoE kernel is written for two token tiles per work-group");
    constexpr int m = 8, n = 16, k = 32, tile_m = 4, tile_n = 2, consumers = 8, sub_groups = 16;
    constexpr int threads = sub_groups * subgroup_width;
    constexpr int R = 128, row_units = 4;
    constexpr int depth = Traits::fields * 4;               // 128 columns per iteration
    constexpr int ksteps = depth / k;                       // 4
    constexpr int slab_dwords = (R / 16) * ksteps * 128;    // 4096 (16 KB)
    constexpr int stage_dwords = consumers * 32 * 32;       // 8192 (32 KB): both slabs
    const int width = bank.width;
    const int iterations = width / depth;
    const int row_bytes = width / 4 * Traits::bits / 8;
    const int row_blocks = rows_per_expert / R;
    const std::size_t groups = std::size_t(plan.tile_capacity + T - 1) / T;
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        sycl::local_accessor<std::uint32_t, 1> shared_table(sycl::range<1>(Traits::table_words), handler);
        sycl::local_accessor<std::uint32_t, 1> scratch(sycl::range<1>(stage_dwords), handler);
        handler.parallel_for(
            sycl::nd_range<1>{groups * row_blocks * threads, threads},
#ifdef MOE_GRF256
            sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
#endif
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(subgroup_width)]] {
                constexpr auto global = sycl::access::address_space::global_space;
                constexpr auto local = sycl::access::address_space::local_space;
                constexpr auto decoration = sycl::access::decorated::no;
                const auto sg = item.get_sub_group();
                const int lane = int(sg.get_local_linear_id());
                const int sg_index = int(sg.get_group_linear_id());
                const int lid = int(item.get_local_linear_id());
                const std::size_t wg = item.get_group_linear_id();
                const std::size_t group = wg / row_blocks;
                const int row_block = int(wg % row_blocks);
                const int first_tile = int(group) * T;
                const int expert = plan.tile_expert[first_tile];
                if (expert < 0) return;
                const bool consumer = sg_index < consumers;
                const std::int64_t weight_base = std::int64_t(expert) * rows_per_expert + std::int64_t(row_block) * R;
                {
                    const auto* source = reinterpret_cast<const sycl::uint4*>(table);
                    for (int i = lid; i < Traits::table_words / 4; i += threads) {
                        const sycl::uint4 v = source[i];
                        shared_table[4 * i] = v.x(); shared_table[4 * i + 1] = v.y();
                        shared_table[4 * i + 2] = v.z(); shared_table[4 * i + 3] = v.w();
                    }
                }
                std::int8_t* slab_bytes = reinterpret_cast<std::int8_t*>(scratch.template get_multi_ptr<decoration>().get_raw());

                // Producer state: the row of this lane and its decode destination.
                const int producer_row = (sg_index - consumers) * subgroup_width + lane;       // 0..127 (producers only)
                const std::uint32_t* row_source = reinterpret_cast<const std::uint32_t*>(
                    bank.codes + (weight_base + (producer_row & (R - 1))) * row_bytes);
                const int tile_base = ((producer_row / 16) * ksteps) * 128 + lane;
                const auto load_words = [&](int iteration, std::uint32_t (&words)[Traits::words]) {
                    const std::uint32_t* source = row_source + iteration * Traits::words;
                    if constexpr (Encoding == PackedRowEncoding::SIQ300) {
                        #pragma unroll
                        for (int v = 0; v < Traits::words / 4; ++v) {
                            const sycl::uint4 value = reinterpret_cast<const sycl::uint4*>(source)[v];
                            words[4 * v] = value.x(); words[4 * v + 1] = value.y();
                            words[4 * v + 2] = value.z(); words[4 * v + 3] = value.w();
                        }
                    } else if constexpr (Encoding == PackedRowEncoding::SIQ350) {
                        #pragma unroll
                        for (int v = 0; v < Traits::words / 2; ++v) {
                            const sycl::uint2 value = reinterpret_cast<const sycl::uint2*>(source)[v];
                            words[2 * v] = value.x(); words[2 * v + 1] = value.y();
                        }
                    } else {
                        #pragma unroll
                        for (int w = 0; w < Traits::words; ++w) words[w] = source[w];
                    }
                };
                const auto decode_into = [&](const std::uint32_t (&words)[Traits::words], int buffer) {
                    std::uint32_t fields[Traits::fields];
                    unpack_fields<Traits::bits>(words, fields);
                    #pragma unroll
                    for (int f = 0; f < Traits::fields; ++f)
                        scratch[buffer * slab_dwords + tile_base + (f / 8) * 128 + (f % 8) * subgroup_width] =
                            field_word<Encoding>(shared_table, fields[f]);
                };

                // Consumer state.
                const int token_tile = (sg_index & (consumers - 1)) / row_units, unit = sg_index % row_units;
                const int tile = first_tile + token_tile;
                const std::size_t row0 = std::size_t(tile) * moe_tile_tokens;
                int valid8 = 0;
                if (consumer && tile < plan.tile_capacity) {
                    #pragma unroll
                    for (int i = 0; i < tile_m; ++i) valid8 += plan.sorted_path[row0 + i * m] >= 0 ? 1 : 0;
                }
                const bool active = consumer && valid8 > 0;
                const std::int8_t* activation = input.codes + row0 * width;
                mx::joint_matrix<sycl::sub_group, std::int32_t, mx::use::accumulator, m, n> acc[tile_m][tile_n];
                #pragma unroll
                for (int i = 0; i < tile_m; ++i)
                    #pragma unroll
                    for (int j = 0; j < tile_n; ++j) mx::joint_matrix_fill(sg, acc[i][j], 0);

                std::uint32_t words[Traits::words];
                if (!consumer) {
                    load_words(0, words);
                    sycl::group_barrier(item.get_group());   // the table is complete
                    decode_into(words, 0);
                    if (iterations > 1) load_words(1, words);
                } else {
                    sycl::group_barrier(item.get_group());
                }
                sycl::group_barrier(item.get_group());       // block 0 is decoded
                for (int iteration = 0; iteration < iterations; ++iteration) {
                    const int buffer = iteration & 1;
                    if (consumer) {
#ifdef MOE4_NO_CONSUMER
                        if (false) {
#else
                        if (active) {
#endif
                            #pragma unroll
                            for (int step = 0; step < ksteps; ++step) {
                                mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::a, m, k, mx::layout::row_major> a[tile_m];
                                mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::b, k, n, mx::layout::ext_intel_packed> b[tile_n];
                                #pragma unroll
                                for (int i = 0; i < tile_m; ++i)
                                    if (i < valid8)
                                        mx::joint_matrix_load(sg, a[i], sycl::address_space_cast<global, decoration>(
                                            activation + std::size_t(i * m) * width + iteration * depth + step * k), width);
                                #pragma unroll
                                for (int j = 0; j < tile_n; ++j)
                                    mx::joint_matrix_load(sg, b[j], sycl::address_space_cast<local, decoration>(
                                        slab_bytes + buffer * slab_dwords * 4 + ((unit * tile_n + j) * ksteps + step) * 512), n * 4);
                                #pragma unroll
                                for (int i = 0; i < tile_m; ++i)
                                    if (i < valid8)
                                        #pragma unroll
                                        for (int j = 0; j < tile_n; ++j) mx::joint_matrix_mad(sg, acc[i][j], a[i], b[j], acc[i][j]);
                            }
                        }
#ifdef MOE4_NO_PRODUCER
                    } else if (false) {
#else
                    } else if (iteration + 1 < iterations) {
#endif
                        std::uint32_t current[Traits::words];
                        #pragma unroll
                        for (int w = 0; w < Traits::words; ++w) current[w] = words[w];
                        if (iteration + 2 < iterations) load_words(iteration + 2, words);
                        decode_into(current, buffer ^ 1);
                    }
                    sycl::group_barrier(item.get_group());
                }
                if (!active) return;

                // Accumulators -> local memory [32 tokens][32 rows] -> eight consecutive rows per lane.
                const int row_group = lane & 3, token_lane = lane >> 2;
                std::int32_t* stage = reinterpret_cast<std::int32_t*>(slab_bytes) + sg_index * 1024;
                #pragma unroll
                for (int i = 0; i < tile_m; ++i)
                    #pragma unroll
                    for (int j = 0; j < tile_n; ++j)
                        mx::joint_matrix_store(sg, acc[i][j],
                            sycl::address_space_cast<local, decoration>(stage + i * m * 32 + j * n), 32, mx::layout::row_major);
                sycl::group_barrier(sg);
                const std::int64_t weight_row = weight_base + unit * 32 + row_group * 8;
                float row_scale[8];
                {
                    const sycl::uint4 packed = *reinterpret_cast<const sycl::uint4*>(bank.scales + weight_row);
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        row_scale[2 * w] = bf16_value(std::uint16_t(packed[w] & 0xffffu));
                        row_scale[2 * w + 1] = bf16_value(std::uint16_t(packed[w] >> 16));
                    }
                }
                const int n0 = row_block * R + unit * 32 + row_group * 8;
                #pragma unroll
                for (int step = 0; step < 8; ++step) {
                    const int t = step * 4 + token_lane;
                    if (t >= valid8 * 8) continue;
                    const std::size_t row = row0 + t;
                    if (plan.sorted_path[row] < 0) continue;
                    const float token_scale = input.scales[row];
                    const int count = input.correction_counts[row];
                    float corrections[8]{};
                    for (int c = 0; c < count; ++c) {
                        const auto slot = row * input.correction_stride + c;
                        const int column = input.correction_columns[slot];
                        const float value = input.correction_values[slot];
                        #pragma unroll
                        for (int e = 0; e < 8; ++e)
                            corrections[e] = sycl::fma(float(decode_siq(bank, Encoding, weight_row + e, column)), value, corrections[e]);
                    }
                    std::uint32_t packed[4];
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        std::uint32_t pair = 0;
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int e = 2 * w + h;
                            const float corrected = float(stage[t * 32 + row_group * 8 + e]) * token_scale + corrections[e];
                            pair |= std::uint32_t(bf16_bits(corrected * row_scale[e])) << (16 * h);
                        }
                        packed[w] = pair;
                    }
                    *reinterpret_cast<sycl::uint4*>(output + row * rows_per_expert + n0) = sycl::uint4(packed[0], packed[1], packed[2], packed[3]);
                }
            });
    });
}

}  // namespace

sycl::event moe_route_plan(sycl::queue& queue, const int* expert_ids, int paths, int experts,
                           MoeRoutePlan plan, const sycl::event& dependency) {
    if (!expert_ids || !plan.sorted_path || !plan.tile_expert || !plan.path_position || paths <= 0 ||
        experts <= 0 || experts > 1024 || plan.tile_capacity < moe_tile_capacity(paths, experts))
        throw std::invalid_argument("Invalid MoE route plan operands");
    constexpr int group_size = 1024;
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        sycl::local_accessor<int, 1> counts(sycl::range<1>(group_size), handler);
        sycl::local_accessor<int, 1> prefix(sycl::range<1>(group_size), handler);
        handler.parallel_for(sycl::nd_range<1>{group_size, group_size}, [=](sycl::nd_item<1> item) {
            const int lid = int(item.get_local_linear_id());
            const auto group = item.get_group();
            counts[lid] = 0;
            for (int i = lid; i < plan.tile_capacity * moe_tile_tokens; i += group_size) plan.sorted_path[i] = -1;
            sycl::group_barrier(group);
            for (int path = lid; path < paths; path += group_size) {
                sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space> counter(counts[expert_ids[path]]);
                plan.path_position[path] = counter.fetch_add(1);
            }
            sycl::group_barrier(group);
            const int used_tiles = lid < experts ? (counts[lid] + moe_tile_tokens - 1) / moe_tile_tokens : 0;
            const int tiles = (used_tiles + moe_group_tiles - 1) / moe_group_tiles * moe_group_tiles;
            const int first = sycl::exclusive_scan_over_group(group, tiles, sycl::plus<int>{});
            const int total = sycl::reduce_over_group(group, tiles, sycl::plus<int>{});
            prefix[lid] = first;
            sycl::group_barrier(group);
            for (int path = lid; path < paths; path += group_size) {
                const int row = prefix[expert_ids[path]] * moe_tile_tokens + plan.path_position[path];
                plan.sorted_path[row] = path;
                plan.path_position[path] = row;
            }
            for (int t = 0; t < tiles; ++t) plan.tile_expert[first + t] = lid;
            for (int t = total + lid; t < plan.tile_capacity; t += group_size) plan.tile_expert[t] = -1;
        });
    });
}

sycl::event moe_gather_a8(sycl::queue& queue, ProtectedA8Input source, int width, int paths_per_token,
                          MoeRoutePlan plan, ProtectedA8Workspace destination, const sycl::event& dependency) {
    constexpr int slots = protected_a8_correction_slots;
    if (!source.codes || !source.scales || !source.correction_counts || !source.correction_columns ||
        !source.correction_values || source.correction_stride != slots || !destination.codes ||
        !destination.scales || !destination.correction_counts || !destination.correction_columns ||
        !destination.correction_values || width % 16 != 0 || paths_per_token <= 0)
        throw std::invalid_argument("Invalid MoE A8 gather operands");
    const std::size_t rows = std::size_t(plan.sorted_rows());
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        handler.parallel_for(sycl::nd_range<1>{rows * subgroup_width, subgroup_width},
                             [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(subgroup_width)]] {
            const std::size_t row = item.get_group_linear_id();
            const int lane = int(item.get_local_linear_id());
            const int path = plan.sorted_path[row];
            if (path < 0) {
                if (lane == 0) { destination.scales[row] = 1.0f; destination.correction_counts[row] = 0; }
                return;
            }
            const std::size_t token = std::size_t(path / paths_per_token);
            const auto* from = reinterpret_cast<const sycl::uint4*>(source.codes + token * width);
            auto* to = reinterpret_cast<sycl::uint4*>(destination.codes + row * width);
            for (int i = lane; i < width / 16; i += subgroup_width) to[i] = from[i];
            const int count = source.correction_counts[token];
            if (lane == 0) {
                destination.scales[row] = source.scales[token];
                destination.correction_counts[row] = count;
            }
            if (lane < count) {
                destination.correction_columns[row * slots + lane] = source.correction_columns[token * slots + lane];
                destination.correction_values[row * slots + lane] = source.correction_values[token * slots + lane];
            }
            if (lane + subgroup_width < count) {
                destination.correction_columns[row * slots + lane + subgroup_width] =
                    source.correction_columns[token * slots + lane + subgroup_width];
                destination.correction_values[row * slots + lane + subgroup_width] =
                    source.correction_values[token * slots + lane + subgroup_width];
            }
        });
    });
}

// `Activated`: the rows already hold mid = bf16(bf16(g * sigmoid(g)) * u) ([row][mid]) instead of [gate | up].
template<bool Activated>
static sycl::event swiglu_quantize_impl(sycl::queue& queue, const std::uint16_t* gate_up, int mid,
                                        const std::int8_t* signs, MoeRoutePlan plan,
                                        ProtectedA8Workspace destination, const sycl::event& dependency) {
    constexpr int slots = protected_a8_correction_slots, per_lane = rotation_width / subgroup_width;
    if (!gate_up || mid != rotation_width || !destination.codes || !destination.scales ||
        !destination.correction_counts || !destination.correction_columns || !destination.correction_values)
        throw std::invalid_argument("Invalid MoE SwiGLU quantization operands");
    const std::size_t rows = std::size_t(plan.sorted_rows());
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        handler.parallel_for(sycl::nd_range<1>{rows * subgroup_width, subgroup_width},
                             [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(subgroup_width)]] {
            const std::size_t row = item.get_group_linear_id();
            const int lane = int(item.get_local_linear_id());
            const auto sg = item.get_sub_group();
            if (plan.sorted_path[row] < 0) {
                if (lane == 0) { destination.scales[row] = 1.0f; destination.correction_counts[row] = 0; }
                return;
            }
            // Lane l owns the columns 32 l .. 32 l + 31: its gate, up and sign runs are contiguous, so they move as 16-byte
            // vectors instead of one 2-byte element per lane and message. The butterfly stages are applied in the order of the
            // column bits (0..8), which is the order of the former column = 16 i + lane mapping: bits 0..4 now live in the
            // registers and bits 5..8 across the lanes, so every value sees the same sequence of additions.
            const std::uint16_t* gate = gate_up + row * (Activated ? 1 : 2) * mid + lane * per_lane;
            float values[per_lane];
            #pragma unroll
            for (int v = 0; v < per_lane / 8; ++v) {
                if constexpr (Activated) {
                    const sycl::vec<std::uint16_t, 8> a = *reinterpret_cast<const sycl::vec<std::uint16_t, 8>*>(gate + 8 * v);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) values[8 * v + e] = bf16_value(a[e]);
                } else {
                    const sycl::vec<std::uint16_t, 8> g = *reinterpret_cast<const sycl::vec<std::uint16_t, 8>*>(gate + 8 * v);
                    const sycl::vec<std::uint16_t, 8> u = *reinterpret_cast<const sycl::vec<std::uint16_t, 8>*>(gate + mid + 8 * v);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float gv = bf16_value(g[e]);
                        values[8 * v + e] = bf16_value(bf16_bits(rounded(gv * sigmoid(gv)) * bf16_value(u[e])));
                    }
                }
            }
            if (signs) {
                const std::int8_t* lane_signs = signs + lane * per_lane;
                #pragma unroll
                for (int v = 0; v < per_lane / 16; ++v) {
                    const sycl::vec<std::int8_t, 16> sg16 = *reinterpret_cast<const sycl::vec<std::int8_t, 16>*>(lane_signs + 16 * v);
                    #pragma unroll
                    for (int e = 0; e < 16; ++e) values[16 * v + e] *= float(sg16[e]);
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
                for (int step = 1; step < subgroup_width; step *= 2) {
                    #pragma unroll
                    for (int i = 0; i < per_lane; ++i) {
                        const float other = sycl::permute_group_by_xor(sg, values[i], step);
                        values[i] = (lane & step) ? other - values[i] : values[i] + other;
                    }
                }
                #pragma unroll
                for (int i = 0; i < per_lane; ++i) values[i] = rounded(values[i] * 0.04419417382415922f);
            }
            float energy = 0.0f;
            #pragma unroll
            for (int i = 0; i < per_lane; ++i) energy = sycl::fma(values[i], values[i], energy);
            energy = sycl::reduce_over_group(sg, energy, sycl::plus<float>{});
            float threshold = energy >= 0x1p-117f ? 6.0f * sycl::sqrt(energy / float(rotation_width))
                                                  : std::numeric_limits<float>::infinity();
            int total = 0;
            float peak = 0.0f;
            while (true) {
                int count = 0;
                float local_peak = 0.0f;
                #pragma unroll
                for (int i = 0; i < per_lane; ++i) {
                    const float magnitude = sycl::fabs(values[i]);
                    if (magnitude > threshold) ++count; else local_peak = sycl::fmax(local_peak, magnitude);
                }
                total = sycl::reduce_over_group(sg, count, sycl::plus<int>{});
                peak = sycl::reduce_over_group(sg, local_peak, sycl::maximum<float>{});
                if (total <= slots) break;
                threshold *= 2.0f;
            }
            const float scale = sycl::fmax(peak / 127.0f, 1.0e-30f);
            const float inverse = 1.0f / scale;
            if (lane == 0) { destination.scales[row] = scale; destination.correction_counts[row] = total; }
            sycl::vec<std::int8_t, 16> packed[per_lane / 16];
            int mine = 0;
            #pragma unroll
            for (int i = 0; i < per_lane; ++i) {
                const bool outlier = sycl::fabs(values[i]) > threshold;
                mine += outlier ? 1 : 0;
                packed[i / 16][i % 16] = outlier ? std::int8_t(0)
                                                 : std::int8_t(sycl::clamp(sycl::rint(values[i] * inverse), -127.0f, 127.0f));
            }
            std::int8_t* codes = destination.codes + row * rotation_width + lane * per_lane;
            #pragma unroll
            for (int v = 0; v < per_lane / 16; ++v) *reinterpret_cast<sycl::vec<std::int8_t, 16>*>(codes + 16 * v) = packed[v];
            if (total) {
                // Corrections are listed in column order: lanes in order, and the columns of a lane in order.
                int next = sycl::exclusive_scan_over_group(sg, mine, sycl::plus<int>{});
                #pragma unroll
                for (int i = 0; i < per_lane; ++i) {
                    if (sycl::fabs(values[i]) > threshold) {
                        destination.correction_columns[row * slots + next] = lane * per_lane + i;
                        destination.correction_values[row * slots + next] = values[i];
                        ++next;
                    }
                }
            }
        });
    });
}

sycl::event moe_swiglu_quantize(sycl::queue& queue, const std::uint16_t* gate_up, int mid,
                                const std::int8_t* signs, MoeRoutePlan plan,
                                ProtectedA8Workspace destination, const sycl::event& dependency) {
    return swiglu_quantize_impl<false>(queue, gate_up, mid, signs, plan, destination, dependency);
}

sycl::event moe_swiglu_quantize_mid(sycl::queue& queue, const std::uint16_t* activated, int mid,
                                    const std::int8_t* signs, MoeRoutePlan plan,
                                    ProtectedA8Workspace destination, const sycl::event& dependency) {
    return swiglu_quantize_impl<true>(queue, activated, mid, signs, plan, destination, dependency);
}

int moe_table_words(PackedRowEncoding encoding) {
    switch (encoding) {
        case PackedRowEncoding::SIQ300: return Siq<PackedRowEncoding::SIQ300>::table_words;
        case PackedRowEncoding::SIQ350: return Siq<PackedRowEncoding::SIQ350>::table_words;
        case PackedRowEncoding::SIQ425: return Siq<PackedRowEncoding::SIQ425>::table_words;
        default: return 0;
    }
}

sycl::event moe_build_table(sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding,
                            std::uint32_t* table, const sycl::event& dependency) {
    if (!table || !bank.first_book) throw std::invalid_argument("Invalid MoE decode table operands");
    if (encoding == PackedRowEncoding::SIQ300) return build_siq300_table(queue, bank.first_book, table, dependency);
    if (encoding == PackedRowEncoding::SIQ425) {
        if (!bank.second_book) throw std::invalid_argument("SIQ425 needs its second codebook");
        return build_siq425_table(queue, bank.first_book, bank.second_book, table, dependency);
    }
    if (encoding != PackedRowEncoding::SIQ350) throw std::invalid_argument("Unsupported MoE decode table encoding");
    // Index (sign pair << 10 | magnitude index): the low half holds bytes 0-1 and the high half bytes 2-3,
    // both negated according to the pair's two bits.
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        const std::int8_t* book = bank.first_book;
        handler.parallel_for(sycl::range<1>{4096}, [=](sycl::id<1> i) {
            const unsigned index = unsigned(i[0]) & 1023u, pair = unsigned(i[0]) >> 10;
            std::uint32_t word = 0;
            for (int j = 0; j < 4; ++j) {
                const int magnitude = book[index * 4 + j];
                const int value = (pair >> (j & 1)) & 1 ? -magnitude : magnitude;
                word |= std::uint32_t(std::uint8_t(std::int8_t(value))) << (8 * j);
            }
            table[i] = word;
        });
    });
}

bool moe_gemm_supported(PackedRowView bank, PackedRowEncoding encoding, int rows_per_expert,
                        const sycl::queue& queue) {
    const auto sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
    if (std::find(sizes.begin(), sizes.end(), std::size_t{subgroup_width}) == sizes.end()) return false;
    int fields = 0;
    if (encoding == PackedRowEncoding::SIQ300) fields = Siq<PackedRowEncoding::SIQ300>::fields;
    else if (encoding == PackedRowEncoding::SIQ350) fields = Siq<PackedRowEncoding::SIQ350>::fields;
    else if (encoding == PackedRowEncoding::SIQ425) fields = Siq<PackedRowEncoding::SIQ425>::fields;
    else return false;
    return bank.codes && bank.scales && bank.first_book && !bank.tiled && bank.width > 0 &&
           bank.width % (fields * 8) == 0 && rows_per_expert > 0 && rows_per_expert % 256 == 0 &&
           (encoding != PackedRowEncoding::SIQ425 || bank.second_book);
}

sycl::event moe_gemm(sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding,
                     const std::uint32_t* table, int rows_per_expert, ProtectedA8Input input,
                     MoeRoutePlan plan, std::uint16_t* output, const sycl::event& dependency) {
    if (!moe_gemm_supported(bank, encoding, rows_per_expert, queue) || !table || !output || !input.codes ||
        !input.scales || !input.correction_counts || !input.correction_columns || !input.correction_values ||
        input.correction_stride != protected_a8_correction_slots || !plan.sorted_path || !plan.tile_expert)
        throw std::invalid_argument("Invalid MoE grouped projection operands");
#ifdef MOE_OLD_GEMM
    if (encoding == PackedRowEncoding::SIQ300)
        return gemm_impl<PackedRowEncoding::SIQ300>(queue, bank, table, rows_per_expert, input, plan, output, dependency);
    if (encoding == PackedRowEncoding::SIQ350)
        return gemm_impl<PackedRowEncoding::SIQ350>(queue, bank, table, rows_per_expert, input, plan, output, dependency);
    return gemm_impl<PackedRowEncoding::SIQ425>(queue, bank, table, rows_per_expert, input, plan, output, dependency);
#elif defined(MOE_SHARED_V1)
    if (encoding == PackedRowEncoding::SIQ300)
        return gemm_shared_impl<PackedRowEncoding::SIQ300>(queue, bank, table, rows_per_expert, input, plan, output, dependency);
    if (encoding == PackedRowEncoding::SIQ350)
        return gemm_shared_impl<PackedRowEncoding::SIQ350>(queue, bank, table, rows_per_expert, input, plan, output, dependency);
    return gemm_shared_impl<PackedRowEncoding::SIQ425>(queue, bank, table, rows_per_expert, input, plan, output, dependency);
#elif defined(MOE_SPECIALIZED)
    if (encoding == PackedRowEncoding::SIQ300)
        return gemm_specialized_impl<PackedRowEncoding::SIQ300>(queue, bank, table, rows_per_expert, input, plan, output, dependency);
    if (encoding == PackedRowEncoding::SIQ350)
        return gemm_specialized_impl<PackedRowEncoding::SIQ350>(queue, bank, table, rows_per_expert, input, plan, output, dependency);
    return gemm_specialized_impl<PackedRowEncoding::SIQ425>(queue, bank, table, rows_per_expert, input, plan, output, dependency);
#else
    if (encoding == PackedRowEncoding::SIQ300)
        return gemm_pipelined_impl<PackedRowEncoding::SIQ300>(queue, bank, table, rows_per_expert, input, plan, output, dependency);
    if (encoding == PackedRowEncoding::SIQ350)
        return gemm_pipelined_impl<PackedRowEncoding::SIQ350>(queue, bank, table, rows_per_expert, input, plan, output, dependency);
    return gemm_pipelined_impl<PackedRowEncoding::SIQ425>(queue, bank, table, rows_per_expert, input, plan, output, dependency);
#endif
}

}  // namespace shifter_native::ops::sycl_backend
