#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/kernels/sycl/linear/pquant/packed_rows.h"
#include "shifter/kernels/sycl/linear/pquant/sq_codes.h"
#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/ordered_sum.h"

#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace shifter_native::ops::sycl_backend {
namespace {

constexpr int rotation_width = 512;

constexpr bool codebook_encoding(PackedRowEncoding encoding) {
    return encoding == PackedRowEncoding::SIQ300 || encoding == PackedRowEncoding::SIQ350 ||
           encoding == PackedRowEncoding::SIQ425;
}

void validate(PackedRowView bank, PackedRowEncoding encoding, int first, int count) {
    switch (encoding) {
        case PackedRowEncoding::SQ4:
        case PackedRowEncoding::SQ5:
        case PackedRowEncoding::SQ6:
            if (!bank.groups) throw std::invalid_argument("SQ rows require group states");
            break;
        case PackedRowEncoding::SQ8:
        case PackedRowEncoding::SQ9:
            break;
        case PackedRowEncoding::SIQ300:
        case PackedRowEncoding::SIQ350:
        case PackedRowEncoding::SIQ425:
            if (!bank.first_book || (encoding == PackedRowEncoding::SIQ425 && !bank.second_book))
                throw std::invalid_argument("SIQ rows require their codebooks");
            break;
        default:
            throw std::invalid_argument("Unsupported packed row encoding");
    }
    if (!bank.codes || !bank.scales || first < 0 || count <= 0 || bank.width <= 0 ||
        (bank.tiled && bank.width % 128 != 0) ||
        (codebook_encoding(encoding) && bank.width % 32 != 0) ||
        (encoding != PackedRowEncoding::SQ8 && !codebook_encoding(encoding) && bank.width % 16 != 0))
        throw std::invalid_argument("Invalid packed row view or row range");
}

int decode(PackedRowView bank, PackedRowEncoding encoding, std::int64_t row, int col) {
    constexpr int tile_width = 128;
    const int width = bank.tiled ? tile_width : bank.width;
    if (bank.tiled) {
        row = (row / 16 * 16) * (bank.width / tile_width) +
              (col / tile_width) * 16 + row % 16;
        col %= tile_width;
    }
    const bool siq = codebook_encoding(encoding);
    const int bits = static_cast<int>(encoding);
    const auto stride = std::int64_t(siq ? width / 4 : width) * bits / 8;
    const auto* bytes = bank.codes + row * stride;
    if (encoding == PackedRowEncoding::SQ8)
        return static_cast<int>(bytes[col] ^ 128) - 128;

    const auto bit = std::int64_t(siq ? col / 4 : col) * bits;
    const auto byte = bit / 8;
    unsigned word = bytes[byte];
    if (bit % 8 + bits > 8) word |= unsigned(bytes[byte + 1]) << 8;
    if (bit % 8 + bits > 16) word |= unsigned(bytes[byte + 2]) << 16;
    const int field = (word >> (bit % 8)) & ((1u << bits) - 1);
    if (encoding == PackedRowEncoding::SIQ425) {
        if (col & 2) return bank.second_book[(field >> 8) * 2 + (col & 1)];
        return bank.first_book[(field & 255) * 2 + (col & 1)];
    }
    if (siq) {
        const int index_bits = encoding == PackedRowEncoding::SIQ300 ? 8 : 10;
        const int magnitude = bank.first_book[(field & ((1 << index_bits) - 1)) * 4 + (col & 3)];
        return (field >> (index_bits + (col & 3))) & 1 ? -magnitude : magnitude;
    }
    const int sign = 1 << (bits - 1);
    const int value = (field ^ sign) - sign;
    if (encoding == PackedRowEncoding::SQ9) return value;
    const int state = (bank.groups[row * (width / 16) + col / 16] >> (2 * ((col / 4) % 4))) & 3;
    return (2 * value + (state & 1)) * (1 << (state >> 1));
}

// `decode` for the rows that keep the file's blocks (PackedRowView::interleaved): per 32 columns 4 * bits code bytes, then two group bytes.
int decode_interleaved(PackedRowView bank, PackedRowEncoding encoding, std::int64_t row, int col) {
    const int bits = static_cast<int>(encoding), block_codes = 4 * bits, block_bytes = block_codes + 2, sign = 1 << (bits - 1);
    const auto* block = bank.codes + (row * (bank.width / 32) + col / 32) * block_bytes;
    const int bit = (col % 32) * bits, at = bit % 8;
    unsigned word = block[bit / 8];
    if (at + bits > 8) word |= unsigned(block[bit / 8 + 1]) << 8;
    const int value = (int((word >> at) & ((1u << bits) - 1)) ^ sign) - sign;
    const int state = (block[block_codes + (col % 32) / 16] >> (2 * ((col / 4) % 4))) & 3;
    return (2 * value + (state & 1)) * (1 << (state >> 1));
}

float h512(sycl::nd_item<1> item, sycl::local_accessor<float> scratch, float value) {
    const int lane = item.get_local_linear_id();
    for (int step = 1; step < rotation_width; step *= 2) {
        scratch[lane] = value;
        sycl::group_barrier(item.get_group());
        const float other = scratch[lane ^ step];
        value = (lane & step) ? other - value : value + other;
        sycl::group_barrier(item.get_group());
    }
    return value * 0.04419417382415922f;
}

bool supports_subgroup16(const sycl::queue& queue) {
    const auto sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
    return std::find(sizes.begin(), sizes.end(), std::size_t{16}) != sizes.end();
}

template<class T>
sycl::event rotate_h512_subgroup(sycl::queue& queue, const std::uint16_t* input,
                                const std::int8_t* signs, int paths, int width, T* output,
                                const sycl::event& dependency, bool round_output = false) {
    constexpr int subgroup_width = 16, per_lane = rotation_width / subgroup_width;
    const auto blocks = std::size_t(paths) * width / rotation_width;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{{blocks * subgroup_width}, {subgroup_width}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(subgroup_width)]] {
            const auto block = item.get_group_linear_id();
            const int lane = item.get_local_linear_id();
            const auto subgroup = item.get_sub_group();
            float values[per_lane];
            #pragma unroll
            for (int i = 0; i < per_lane; ++i) {
                const auto index = block * rotation_width + i * subgroup_width + lane;
                values[i] = bf16_value(input[index]) * float(signs[index % width]);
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
            for (int i = 0; i < per_lane; ++i) {
                const auto index = block * rotation_width + i * subgroup_width + lane;
                const float value = values[i] * 0.04419417382415922f;
                if constexpr (std::is_same_v<T, float>) output[index] = round_output ? bf16_value(bf16_bits(value)) : value;
                else output[index] = bf16_bits(value);
            }
        });
    });
}

void validate_projection(PackedRowView bank, PackedRowEncoding encoding, int first, int rows,
                         ProtectedA8Input input, const std::uint16_t* output) {
    validate(bank, encoding, first, rows);
    if (!output || !input.codes || !input.scales || input.tokens <= 0 ||
        input.correction_stride < 0 || bank.width > std::numeric_limits<std::int32_t>::max() / (128 * 128) ||
        (input.correction_stride && (!input.correction_counts || !input.correction_columns ||
                                     !input.correction_values)))
        throw std::invalid_argument("Invalid protected A8 projection operands");
}

std::uint16_t publish(PackedRowView bank, PackedRowEncoding encoding, ProtectedA8Input input,
                     std::size_t token, std::int64_t row, int sum) {
    float correction = 0.0f;
    if (input.correction_stride) {
        const auto begin = token * input.correction_stride;
        for (int j = 0; j < input.correction_counts[token]; ++j) {
            const auto slot = begin + j;
            const int weight = decode(bank, encoding, row, input.correction_columns[slot]);
            correction = sycl::fma(float(weight), input.correction_values[slot], correction);
        }
    }
    const float corrected = float(sum) * input.scales[token] + correction;
    return bf16_bits(corrected * bf16_value(bank.scales[row]));
}

}  // namespace

sycl::event materialize_packed_rows(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, int first,
    int count, std::uint16_t* output, const sycl::event& dependency, std::int16_t* decoded_codes) {
    validate(bank, encoding, first, count);
    if (!output) throw std::invalid_argument("Packed rows require output storage");
    const auto elements = std::size_t(count) * bank.width;
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        if (!bank.signs) {
            handler.parallel_for(sycl::range<1>{elements}, [=](sycl::id<1> index) {
                const auto i = index[0];
                const auto row = std::int64_t(first) + std::int64_t(i / bank.width);
                const int code = bank.interleaved ? decode_interleaved(bank, encoding, row, i % bank.width) : decode(bank, encoding, row, i % bank.width);
                if (decoded_codes) decoded_codes[i] = code;
                output[i] = bf16_bits(float(code) * bf16_value(bank.scales[row]));
            });
            return;
        }
        // The last block can be partial. Its unused lanes participate with zeros.
        const auto blocks_per_row = (std::size_t(bank.width) + rotation_width - 1) / rotation_width;
        sycl::local_accessor<float> scratch(sycl::range<1>{rotation_width}, handler);
        handler.parallel_for(
            sycl::nd_range<1>{{std::size_t(count) * blocks_per_row * rotation_width}, {rotation_width}},
            [=](sycl::nd_item<1> item) {
                const int lane = item.get_local_linear_id();
                const auto row_offset = item.get_group_linear_id() / blocks_per_row;
                const auto row = std::int64_t(first) + std::int64_t(row_offset);
                const auto col = (item.get_group_linear_id() % blocks_per_row) * rotation_width + lane;
                const auto i = row_offset * bank.width + col;
                float value = 0.0f;
                if (col < std::size_t(bank.width)) {
                    const int code = bank.interleaved ? decode_interleaved(bank, encoding, row, col) : decode(bank, encoding, row, col);
                    if (decoded_codes) decoded_codes[i] = code;
                    value = float(code) * bf16_value(bank.scales[row]);
                }
                value = h512(item, scratch, value);
                if (col < std::size_t(bank.width))
                    output[i] = bf16_bits(value * float(bank.signs[col]));
            });
    });
}

sycl::event materialize_indexed_packed_row(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, std::size_t code_row_bytes,
    std::size_t group_row_bytes, const int* index, const std::int32_t* map, std::uint16_t* output,
    const sycl::event& dependency) {
    validate(bank, encoding, 0, 1);
    if (!output || !index || bank.signs || bank.tiled) throw std::invalid_argument("Invalid indexed row operands");
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        handler.parallel_for(sycl::nd_range<1>{{std::size_t((bank.width + 255) / 256) * 256}, {256}}, [=](sycl::nd_item<1> item) {
            const int column = int(item.get_global_linear_id());
            if (column >= bank.width) return;
            int row = index[0];
            if (row < 0) row = 0;
            if (map) row = map[row];
            PackedRowView view = bank;
            view.codes += std::size_t(row) * code_row_bytes;
            if (view.groups) view.groups += std::size_t(row) * group_row_bytes;
            view.scales += row;
            const int code = decode(view, encoding, 0, column);
            output[column] = bf16_bits(float(code) * bf16_value(view.scales[0]));
        });
    });
}

sycl::event materialize_gathered_packed_rows(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, std::size_t code_row_bytes,
    std::size_t group_row_bytes, const int* ids, int count, std::uint16_t* output, const sycl::event& dependency) {
    validate(bank, encoding, 0, 1);
    if (!output || !ids || count <= 0 || bank.signs || bank.tiled) throw std::invalid_argument("Invalid gathered row operands");
    const auto elements = std::size_t(count) * std::size_t(bank.width);
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        handler.parallel_for(sycl::range<1>{elements}, [=](sycl::id<1> index) {
            const std::size_t i = index[0];
            const int token = int(i / std::size_t(bank.width)), column = int(i % std::size_t(bank.width));
            int row = ids[token];
            if (row < 0) row = 0;
            PackedRowView view = bank;
            view.codes += std::size_t(row) * code_row_bytes;
            if (view.groups) view.groups += std::size_t(row) * group_row_bytes;
            view.scales += row;
            const int code = decode(view, encoding, 0, column);
            output[i] = bf16_bits(float(code) * bf16_value(view.scales[0]));
        });
    });
}

sycl::event expand_packed_rows_to_int8(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, int rows,
    std::int8_t* output, const sycl::event& dependency) {
    if (encoding != PackedRowEncoding::SQ4 && encoding != PackedRowEncoding::SQ5 &&
        encoding != PackedRowEncoding::SQ6) throw std::invalid_argument("Only SQ4, SQ5 and SQ6 rows expand to INT8");
    validate(bank, encoding, 0, rows);
    if (!output || bank.tiled) throw std::invalid_argument("Invalid INT8 expansion operands");
    const auto elements = std::size_t(rows) * bank.width;
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        handler.parallel_for(sycl::range<1>{elements}, [=](sycl::id<1> index) {
            const auto i = index[0];
            output[i] = std::int8_t(decode(bank, encoding, std::int64_t(i / bank.width), int(i % bank.width)));
        });
    });
}

sycl::event prepare_packed_a16(
    sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs,
    int paths, int width, float* prepared, const sycl::event& dependency, bool round_bf16) {
    if (!input || !prepared || paths <= 0 || width <= 0 || (signs && width % rotation_width != 0))
        throw std::invalid_argument("Invalid packed A16 activation rows");
    if (signs && paths >= 64 && supports_subgroup16(queue))
        return rotate_h512_subgroup(queue, input, signs, paths, width, prepared, dependency, round_bf16);
    const auto extent = std::size_t(paths) * width;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        if (!signs) {
            h.parallel_for(sycl::range<1>{extent}, [=](sycl::id<1> i) {
                prepared[i] = bf16_value(input[i]);
            });
            return;
        }
        sycl::local_accessor<float> scratch(sycl::range<1>{rotation_width}, h);
        h.parallel_for(sycl::nd_range<1>{{extent}, {rotation_width}}, [=](sycl::nd_item<1> item) {
            const auto i = item.get_global_linear_id();
            const float value = h512(item, scratch, bf16_value(input[i]) * float(signs[i % width]));
            prepared[i] = round_bf16 ? bf16_value(bf16_bits(value)) : value;
        });
    });
}

sycl::event prepare_packed_a16_bf16(
    sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs,
    int paths, int width, std::uint16_t* prepared, const sycl::event& dependency) {
    if (!input || !prepared || paths <= 0 || width <= 0 || (signs && width % rotation_width != 0))
        throw std::invalid_argument("Invalid rounded packed A16 activation rows");
    if (signs && paths >= 64 && supports_subgroup16(queue))
        return rotate_h512_subgroup(queue, input, signs, paths, width, prepared, dependency);
    const auto extent = std::size_t(paths) * width;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        if (!signs) {
            h.parallel_for(sycl::range<1>{extent}, [=](sycl::id<1> i) { prepared[i] = input[i]; });
            return;
        }
        sycl::local_accessor<float> scratch(sycl::range<1>{rotation_width}, h);
        h.parallel_for(sycl::nd_range<1>{{extent}, {rotation_width}}, [=](sycl::nd_item<1> item) {
            const auto i = item.get_global_linear_id();
            prepared[i] = bf16_bits(h512(item, scratch, bf16_value(input[i]) * float(signs[i % width])));
        });
    });
}

sycl::event project_packed_a16(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, const float* prepared,
    int first, int rows, int paths, std::uint16_t* output, const sycl::event& dependency,
    const int* experts, int rows_per_expert, bool broadcast_input, int output_stride, int input_repeat, bool fused_swiglu) {
    validate(bank, encoding, first, rows);
    if (bank.interleaved && (bank.tiled || experts || fused_swiglu || paths > 8 || bank.width % 256 != 0 ||
        !(encoding == PackedRowEncoding::SQ4 || encoding == PackedRowEncoding::SQ5 || encoding == PackedRowEncoding::SQ6) ||
        !supports_subgroup16(queue)))
        throw std::invalid_argument("Interleaved packed rows need the single-pass SQ4/5/6 A16 projection");
    if (!prepared || !output || paths <= 0 || input_repeat <= 0 || paths % input_repeat ||
        (broadcast_input && input_repeat != 1) ||
        (experts && (rows_per_expert < rows || first > rows_per_expert - rows)))
        throw std::invalid_argument("Invalid packed A16 projection operands");

    if (fused_swiglu && !(experts && !bank.tiled && rows % 2 == 0 && bank.width % 256 == 0 &&
        (encoding == PackedRowEncoding::SIQ300 || encoding == PackedRowEncoding::SIQ350 || encoding == PackedRowEncoding::SIQ425) &&
        supports_subgroup16(queue))) throw std::invalid_argument("Unsupported fused routed SwiGLU projection");
    const int output_rows = fused_swiglu ? rows / 2 : rows;
    const int stride = output_stride ? output_stride : output_rows;
    if (stride < output_rows) throw std::invalid_argument("Packed A16 output stride is too short");

    // A short verifier reuses each decoded weight across its tokens,
    // while retaining the same independent 32-logical-lane reduction for each.
    if (!bank.tiled && !bank.interleaved && !experts && !broadcast_input && input_repeat == 1 && paths >= 2 &&
        (paths <= 4 || (paths % 4 == 0 && rows <= 256)) && bank.width % 256 == 0 &&
        (encoding == PackedRowEncoding::SQ4 || encoding == PackedRowEncoding::SQ5 ||
         encoding == PackedRowEncoding::SQ6 || encoding == PackedRowEncoding::SQ8) && supports_subgroup16(queue)) {
        constexpr int physical_lanes = 16, octet = 8, logical_lanes = 32;
        const auto submit = [&]<PackedRowEncoding Encoding, int batch>() { return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, dependency);
            h.parallel_for(sycl::nd_range<1>{{std::size_t(rows) * (paths / batch) * physical_lanes}, {physical_lanes}},
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(physical_lanes)]] {
                const auto row = item.get_group_linear_id() % rows;
                const auto first_token = (item.get_group_linear_id() / rows) * batch;
                const auto logical_row = std::int64_t(first) + row;
                const int lane = item.get_local_linear_id();
                float even0[batch]{}, odd0[batch]{}, even1[batch]{}, odd1[batch]{};
                constexpr int bits = int(Encoding);
                const auto* bytes = bank.codes + logical_row * (std::int64_t(bank.width) * bits / 8);
                const auto* groups = Encoding == PackedRowEncoding::SQ8 ? nullptr : bank.groups + logical_row * (bank.width / 16);
                for (int start = lane * octet; start < bank.width; start += logical_lanes * octet) {
                    for (int offset = 0; offset < octet; offset += 4) {
                        const int c0 = start + offset, c1 = c0 + physical_lanes * octet;
                        unsigned field0 = 0, field1 = 0;
                        int state0 = 0, state1 = 0;
                        if constexpr (Encoding != PackedRowEncoding::SQ8) {
                            const auto field4 = [=](int col) {
                                const auto bit = std::int64_t(col) * bits, byte = bit / 8;
                                unsigned word = unsigned(bytes[byte]) | (unsigned(bytes[byte + 1]) << 8);
                                if constexpr (bits > 4) word |= unsigned(bytes[byte + 2]) << 16;
                                return word >> (bit % 8);
                            };
                            field0 = field4(c0); field1 = field4(c1);
                            state0 = (groups[c0 / 16] >> (2 * ((c0 / 4) % 4))) & 3;
                            state1 = (groups[c1 / 16] >> (2 * ((c1 / 4) % 4))) & 3;
                        }
                        for (int j = 0; j < 4; ++j) {
                            float w0, w1;
                            if constexpr (Encoding == PackedRowEncoding::SQ8) {
                                w0 = float(int(bytes[c0 + j] ^ 128) - 128);
                                w1 = float(int(bytes[c1 + j] ^ 128) - 128);
                            } else {
                                constexpr int sign = 1 << (bits - 1), mask = (1 << bits) - 1;
                                const int a = (field0 >> (j * bits)) & mask, b = (field1 >> (j * bits)) & mask;
                                w0 = float((2 * ((a ^ sign) - sign) + (state0 & 1)) * (1 << (state0 >> 1)));
                                w1 = float((2 * ((b ^ sign) - sign) + (state1 & 1)) * (1 << (state1 >> 1)));
                            }
                            #pragma unroll
                            for (int token = 0; token < batch; ++token) {
                                const auto* x = prepared + (first_token + token) * bank.width;
                                if (j & 1) {
                                    odd0[token] = sycl::fma(w0, x[c0 + j], odd0[token]);
                                    odd1[token] = sycl::fma(w1, x[c1 + j], odd1[token]);
                                } else {
                                    even0[token] = sycl::fma(w0, x[c0 + j], even0[token]);
                                    even1[token] = sycl::fma(w1, x[c1 + j], even1[token]);
                                }
                            }
                        }
                    }
                }
                const auto subgroup = item.get_sub_group();
                #pragma unroll
                for (int token = 0; token < batch; ++token) {
                    float sum = (even0[token] + odd0[token]) + (even1[token] + odd1[token]);
                    for (int shift = 8; shift > 0; shift /= 2)
                        sum += sycl::permute_group_by_xor(subgroup, sum, shift);
                    if (lane == 0)
                        output[(first_token + token) * stride + row] = bf16_bits(sum * bf16_value(bank.scales[logical_row]));
                }
            });
        }); };
        const auto select_batch = [&]<PackedRowEncoding Encoding>() {
            if (paths == 2) return submit.template operator()<Encoding, 2>();
            if (paths == 3) return submit.template operator()<Encoding, 3>();
            return submit.template operator()<Encoding, 4>();
        };
        if (encoding == PackedRowEncoding::SQ4) return select_batch.template operator()<PackedRowEncoding::SQ4>();
        if (encoding == PackedRowEncoding::SQ5) return select_batch.template operator()<PackedRowEncoding::SQ5>();
        if (encoding == PackedRowEncoding::SQ6) return select_batch.template operator()<PackedRowEncoding::SQ6>();
        return select_batch.template operator()<PackedRowEncoding::SQ8>();
    }

    if (!bank.tiled && !bank.interleaved && !experts && !broadcast_input && input_repeat == 1 && paths == 1 &&
        encoding == PackedRowEncoding::SQ4 && bank.width % 256 == 0 && rows >= 4096 && rows % 2 == 0 &&
        supports_subgroup16(queue)) {
        constexpr int lanes = 16, logical_lanes = 32, octet = 8;
        return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, dependency);
            h.parallel_for(sycl::nd_range<1>{{std::size_t(rows / 2) * lanes}, {lanes}},
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
                const auto row = item.get_group_linear_id() * 2;
                const int lane = item.get_local_linear_id();
                float even0[2] = {}, odd0[2] = {}, even1[2] = {}, odd1[2] = {};
                for (int start = lane * octet; start < bank.width; start += logical_lanes * octet) {
                    for (int offset = 0; offset < octet; offset += 4) {
                        const int c0 = start + offset, c1 = c0 + lanes * octet;
                        unsigned field0[2], field1[2]; int state0[2], state1[2];
                        for (int r = 0; r < 2; ++r) {
                            const auto logical = std::int64_t(first) + row + r;
                            const auto* bytes = bank.codes + logical * (bank.width / 2);
                            const auto* groups = bank.groups + logical * (bank.width / 16);
                            field0[r] = unsigned(bytes[c0 / 2]) | (unsigned(bytes[c0 / 2 + 1]) << 8);
                            field1[r] = unsigned(bytes[c1 / 2]) | (unsigned(bytes[c1 / 2 + 1]) << 8);
                            state0[r] = (groups[c0 / 16] >> (2 * ((c0 / 4) % 4))) & 3;
                            state1[r] = (groups[c1 / 16] >> (2 * ((c1 / 4) % 4))) & 3;
                        }
                        for (int j = 0; j < 4; ++j) {
                            const float x0 = prepared[c0 + j], x1 = prepared[c1 + j];
                            for (int r = 0; r < 2; ++r) {
                                const int a = (field0[r] >> (j * 4)) & 15, b = (field1[r] >> (j * 4)) & 15;
                                const float w0 = float((2 * ((a ^ 8) - 8) + (state0[r] & 1)) * (1 << (state0[r] >> 1)));
                                const float w1 = float((2 * ((b ^ 8) - 8) + (state1[r] & 1)) * (1 << (state1[r] >> 1)));
                                if (j & 1) { odd0[r] = sycl::fma(w0, x0, odd0[r]); odd1[r] = sycl::fma(w1, x1, odd1[r]); }
                                else { even0[r] = sycl::fma(w0, x0, even0[r]); even1[r] = sycl::fma(w1, x1, even1[r]); }
                            }
                        }
                    }
                }
                const auto subgroup = item.get_sub_group();
                for (int r = 0; r < 2; ++r) {
                    float sum = (even0[r] + odd0[r]) + (even1[r] + odd1[r]);
                    for (int shift = 8; shift > 0; shift /= 2) sum += sycl::permute_group_by_xor(subgroup, sum, shift);
                    if (lane == 0) output[row + r] = bf16_bits(sum * bf16_value(bank.scales[std::size_t(first) + row + r]));
                }
            });
        });
    }

    // One physical subgroup computes the same 32-lane tree, with two
    // logical lanes per physical lane for complete 256-column blocks.
    if (!bank.tiled && (encoding == PackedRowEncoding::SQ4 || encoding == PackedRowEncoding::SQ5 ||
                        encoding == PackedRowEncoding::SQ6) && bank.width % 256 == 0 && paths <= 8 &&
        [&] { const auto sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
              return std::find(sizes.begin(), sizes.end(), std::size_t{16}) != sizes.end(); }()) {
        constexpr int physical_lanes = 16, octet = 8, logical_lanes = 32;
        const auto submit = [&]<PackedRowEncoding Encoding, bool Interleaved>() { return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, dependency);
            h.parallel_for(sycl::nd_range<1>{{std::size_t(paths) * rows * physical_lanes}, {physical_lanes}},
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(physical_lanes)]] {
                const auto path = item.get_group_linear_id() / rows;
                const auto row = item.get_group_linear_id() % rows;
                const int lane = item.get_local_linear_id();
                const auto base = experts ? std::int64_t(experts[path]) * rows_per_expert : 0;
                const auto logical_row = base + first + std::int64_t(row);
                const auto* x = prepared + (broadcast_input ? 0 : (path / input_repeat) * bank.width);
                float even0 = 0.0f, odd0 = 0.0f, even1 = 0.0f, odd1 = 0.0f;
                constexpr int bits = int(Encoding), sign = 1 << (bits - 1);
                // Interleaved: per 32 columns, 4 * bits code bytes then 2 group bytes; 4 columns never cross a block.
                constexpr int block_codes = 4 * bits, block_bytes = block_codes + 2;
                const auto* bytes = Interleaved ? bank.codes + logical_row * (std::int64_t(bank.width / 32) * block_bytes)
                                                : bank.codes + logical_row * (std::int64_t(bank.width) * bits / 8);
                const auto* groups = Interleaved ? bytes : bank.groups + logical_row * (bank.width / 16);
                for (int start = lane * octet; start < bank.width; start += logical_lanes * octet) {
                    for (int offset = 0; offset < octet; offset += 4) {
                        const int c0 = start + offset, c1 = c0 + physical_lanes * octet;
                        const auto field4 = [=](int col) {
                            const auto bit = std::int64_t(Interleaved ? col % 32 : col) * bits;
                            const auto byte = bit / 8 + (Interleaved ? std::int64_t(col / 32) * block_bytes : 0);
                            unsigned word = unsigned(bytes[byte]) | (unsigned(bytes[byte + 1]) << 8);
                            if constexpr (bits > 4) word |= unsigned(bytes[byte + 2]) << 16;
                            return word >> (bit % 8);
                        };
                        const unsigned field0 = field4(c0), field1 = field4(c1);
                        const auto group = [=](int col) {
                            return Interleaved ? groups[(col / 32) * block_bytes + block_codes + (col % 32) / 16] : groups[col / 16];
                        };
                        const int state0 = (group(c0) >> (2 * ((c0 / 4) % 4))) & 3;
                        const int state1 = (group(c1) >> (2 * ((c1 / 4) % 4))) & 3;
                        for (int j = 0; j < 4; ++j) {
                            const int a = (field0 >> (j * bits)) & ((1 << bits) - 1);
                            const int b = (field1 >> (j * bits)) & ((1 << bits) - 1);
                            const float w0 = float((2 * ((a ^ sign) - sign) + (state0 & 1)) * (1 << (state0 >> 1)));
                            const float w1 = float((2 * ((b ^ sign) - sign) + (state1 & 1)) * (1 << (state1 >> 1)));
                            if (j & 1) {
                                odd0 = sycl::fma(w0, x[c0 + j], odd0); odd1 = sycl::fma(w1, x[c1 + j], odd1);
                            } else {
                                even0 = sycl::fma(w0, x[c0 + j], even0); even1 = sycl::fma(w1, x[c1 + j], even1);
                            }
                        }
                    }
                }
                float sum = (even0 + odd0) + (even1 + odd1);
                const auto subgroup = item.get_sub_group();
                for (int shift = 8; shift > 0; shift /= 2)
                    sum += sycl::permute_group_by_xor(subgroup, sum, shift);
                if (lane == 0) output[path * stride + row] = bf16_bits(sum * bf16_value(bank.scales[logical_row]));
            });
        }); };
        if (bank.interleaved) {
            if (encoding == PackedRowEncoding::SQ4) return submit.template operator()<PackedRowEncoding::SQ4, true>();
            if (encoding == PackedRowEncoding::SQ5) return submit.template operator()<PackedRowEncoding::SQ5, true>();
            return submit.template operator()<PackedRowEncoding::SQ6, true>();
        }
        if (encoding == PackedRowEncoding::SQ4) return submit.template operator()<PackedRowEncoding::SQ4, false>();
        if (encoding == PackedRowEncoding::SQ5) return submit.template operator()<PackedRowEncoding::SQ5, false>();
        if (encoding == PackedRowEncoding::SQ6) return submit.template operator()<PackedRowEncoding::SQ6, false>();
    }

    if (!bank.tiled && encoding == PackedRowEncoding::SQ8 && bank.width % 256 == 0 && paths <= 8 &&
        [&] { const auto sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
              return std::find(sizes.begin(), sizes.end(), std::size_t{16}) != sizes.end(); }()) {
        constexpr int physical_lanes = 16, octet = 8, logical_lanes = 32;
        return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, dependency);
            h.parallel_for(sycl::nd_range<1>{{std::size_t(paths) * rows * physical_lanes}, {physical_lanes}},
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(physical_lanes)]] {
                const auto path = item.get_group_linear_id() / rows;
                const auto row = item.get_group_linear_id() % rows;
                const int lane = item.get_local_linear_id();
                const auto base = experts ? std::int64_t(experts[path]) * rows_per_expert : 0;
                const auto logical_row = base + first + std::int64_t(row);
                const auto* x = prepared + (broadcast_input ? 0 : (path / input_repeat) * bank.width);
                const auto* codes = bank.codes + logical_row * bank.width;
                float even0 = 0.0f, odd0 = 0.0f, even1 = 0.0f, odd1 = 0.0f;
                for (int start = lane * octet; start < bank.width; start += logical_lanes * octet) {
                    for (int offset = 0; offset < octet; ++offset) {
                        const int c0 = start + offset, c1 = c0 + physical_lanes * octet;
                        const float w0 = float(int(codes[c0] ^ 128) - 128);
                        const float w1 = float(int(codes[c1] ^ 128) - 128);
                        if (offset & 1) {
                            odd0 = sycl::fma(w0, x[c0], odd0); odd1 = sycl::fma(w1, x[c1], odd1);
                        } else {
                            even0 = sycl::fma(w0, x[c0], even0); even1 = sycl::fma(w1, x[c1], even1);
                        }
                    }
                }
                float sum = (even0 + odd0) + (even1 + odd1);
                const auto subgroup = item.get_sub_group();
                for (int shift = 8; shift > 0; shift /= 2)
                    sum += sycl::permute_group_by_xor(subgroup, sum, shift);
                if (lane == 0) output[path * stride + row] = bf16_bits(sum * bf16_value(bank.scales[logical_row]));
            });
        });
    }

    // Preserve the 32-logical-lane reduction while using one native 16-lane
    // subgroup for the common 256-wide SQ8 mixer. Each physical lane owns
    // logical lanes lane and lane+16, so their first sum is the stride-16
    // step of the original reduction tree.
    if (!bank.tiled && encoding == PackedRowEncoding::SQ8 && bank.width == 256 && paths >= 64 &&
        [&] { const auto sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
              return std::find(sizes.begin(), sizes.end(), std::size_t{16}) != sizes.end(); }()) {
        constexpr int physical_lanes = 16, octet = 8;
        return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, dependency);
            h.parallel_for(sycl::nd_range<1>{{std::size_t(paths) * rows * physical_lanes}, {physical_lanes}},
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(physical_lanes)]] {
                const auto path = item.get_group_linear_id() / rows;
                const auto row = item.get_group_linear_id() % rows;
                const int lane = item.get_local_linear_id();
                const auto base = experts ? std::int64_t(experts[path]) * rows_per_expert : 0;
                const auto logical_row = base + first + std::int64_t(row);
                const auto* x = prepared + (broadcast_input ? 0 : (path / input_repeat) * bank.width);
                float even0 = 0.0f, odd0 = 0.0f, even1 = 0.0f, odd1 = 0.0f;
                for (int offset = 0; offset < octet; ++offset) {
                    const int c0 = lane * octet + offset;
                    const int c1 = (lane + physical_lanes) * octet + offset;
                    const float w0 = float(int(bank.codes[logical_row * bank.width + c0] ^ 128) - 128);
                    const float w1 = float(int(bank.codes[logical_row * bank.width + c1] ^ 128) - 128);
                    if (offset & 1) {
                        odd0 = sycl::fma(w0, x[c0], odd0);
                        odd1 = sycl::fma(w1, x[c1], odd1);
                    } else {
                        even0 = sycl::fma(w0, x[c0], even0);
                        even1 = sycl::fma(w1, x[c1], even1);
                    }
                }
                float sum = (even0 + odd0) + (even1 + odd1);
                const auto subgroup = item.get_sub_group();
                for (int shift = 8; shift > 0; shift /= 2)
                    sum += sycl::permute_group_by_xor(subgroup, sum, shift);
                if (lane == 0)
                    output[path * stride + row] = bf16_bits(sum * bf16_value(bank.scales[logical_row]));
            });
        });
    }

    if (experts && !bank.tiled && rows % 2 == 0 && bank.width % 256 == 0 && (fused_swiglu || supports_subgroup16(queue)) &&
        (encoding == PackedRowEncoding::SIQ300 || encoding == PackedRowEncoding::SIQ350 || encoding == PackedRowEncoding::SIQ425)) {
        constexpr int lanes = 16, logical_lanes = 32, octet = 8, row_batch = 2;
        const auto paired = [&]<int Encoding, bool Fused>() { return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, dependency);
            h.parallel_for(sycl::nd_range<1>{{std::size_t(paths) * (rows / row_batch) * lanes}, {lanes}},
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
                const auto path = item.get_group_linear_id() / (rows / row_batch);
                const auto row = (item.get_group_linear_id() % (rows / row_batch)) * (Fused ? 1 : row_batch);
                const int lane = item.get_local_linear_id();
                const auto logical = std::int64_t(experts[path]) * rows_per_expert + first + row;
                const auto* x = prepared + (broadcast_input ? 0 : (path / input_repeat) * bank.width);
                constexpr int bits = Encoding;
                constexpr int index_bits = Encoding == int(PackedRowEncoding::SIQ300) ? 8 : 10;
                float even[2][row_batch]{}, odd[2][row_batch]{};
                for (int start = lane * octet; start < bank.width; start += logical_lanes * octet) {
                    #pragma unroll
                    for (int side = 0; side < 2; ++side) {
                        const int side_start = start + side * lanes * octet;
                        unsigned packed_pair[row_batch]{};
                        if constexpr (Encoding == int(PackedRowEncoding::SIQ300)) {
                            for (int r = 0; r < row_batch; ++r) {
                                const auto weight_row = logical + (Fused ? std::int64_t(r) * (rows / 2) : r);
                                const auto* bytes = bank.codes + weight_row * (std::int64_t(bank.width / 4) * bits / 8);
                                const auto byte = (side_start / 8) * 3;
                                packed_pair[r] = unsigned(bytes[byte]) | (unsigned(bytes[byte + 1]) << 8) |
                                                 (unsigned(bytes[byte + 2]) << 16);
                            }
                        }
                        for (int offset = 0; offset < octet; offset += 4) {
                            const int col = side_start + offset;
                            const auto bit = (col / 4) * bits, byte = bit / 8;
                            int field[row_batch];
                            for (int r = 0; r < row_batch; ++r) {
                                if constexpr (Encoding == int(PackedRowEncoding::SIQ300))
                                    field[r] = (packed_pair[r] >> ((offset / 4) * bits)) & ((1u << bits) - 1);
                                else {
                                    const auto weight_row = logical + (Fused ? std::int64_t(r) * (rows / 2) : r);
                                    const auto* bytes = bank.codes + weight_row * (std::int64_t(bank.width / 4) * bits / 8);
                                    unsigned word = bytes[byte];
                                    if (bit % 8 + bits > 8) word |= unsigned(bytes[byte + 1]) << 8;
                                    if (bit % 8 + bits > 16) word |= unsigned(bytes[byte + 2]) << 16;
                                    field[r] = (word >> (bit % 8)) & ((1u << bits) - 1);
                                }
                            }
                            for (int j = 0; j < 4; ++j) {
                                const float activation = x[col + j];
                                for (int r = 0; r < row_batch; ++r) {
                                    int code;
                                    if constexpr (Encoding == int(PackedRowEncoding::SIQ425)) {
                                        code = (j & 2) ? bank.second_book[(field[r] >> 8) * 2 + (j & 1)]
                                                       : bank.first_book[(field[r] & 255) * 2 + (j & 1)];
                                    } else {
                                        const int magnitude = bank.first_book[(field[r] & ((1 << index_bits) - 1)) * 4 + j];
                                        code = (field[r] >> (index_bits + j)) & 1 ? -magnitude : magnitude;
                                    }
                                    if (j & 1) odd[side][r] = sycl::fma(float(code), activation, odd[side][r]);
                                    else even[side][r] = sycl::fma(float(code), activation, even[side][r]);
                                }
                            }
                        }
                    }
                }
                const auto subgroup = item.get_sub_group();
                std::uint16_t projected[row_batch]{};
                for (int r = 0; r < row_batch; ++r) {
                    float sum = (even[0][r] + odd[0][r]) + (even[1][r] + odd[1][r]);
                    for (int shift = 8; shift > 0; shift /= 2)
                        sum += sycl::permute_group_by_xor(subgroup, sum, shift);
                    if (lane == 0) {
                        const auto weight_row = logical + (Fused ? std::int64_t(r) * (rows / 2) : r);
                        projected[r] = bf16_bits(sum * bf16_value(bank.scales[weight_row]));
                        if constexpr (!Fused) output[path * stride + row + r] = projected[r];
                    }
                }
                if constexpr (Fused) {
                    if (lane == 0) {
                        const float gate = bf16_value(projected[0]);
                        const float sigmoid = 1.0f / (1.0f + sycl::exp(-gate));
                        const float active = bf16_value(bf16_bits(gate * sigmoid));
                        output[path * stride + row] = bf16_bits(active * bf16_value(projected[1]));
                    }
                }
            });
        }); };
        const auto select_fused = [&]<int Encoding>() {
            if (fused_swiglu) return paired.template operator()<Encoding, true>();
            return paired.template operator()<Encoding, false>();
        };
        if (encoding == PackedRowEncoding::SIQ300) return select_fused.template operator()<int(PackedRowEncoding::SIQ300)>();
        if (encoding == PackedRowEncoding::SIQ350) return select_fused.template operator()<int(PackedRowEncoding::SIQ350)>();
        return select_fused.template operator()<int(PackedRowEncoding::SIQ425)>();
    }

    if (experts && !bank.tiled && rows % 2 == 0 && bank.width % 256 == 0 &&
        (encoding == PackedRowEncoding::SIQ300 || encoding == PackedRowEncoding::SIQ350)) {
        constexpr int lanes = 32, octet = 8;
        const auto paired = [&]<int Encoding, int row_batch>() { return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, dependency);
            sycl::local_accessor<float> partial(sycl::range<1>{lanes}, h);
            h.parallel_for(sycl::nd_range<1>{{std::size_t(paths) * (rows / row_batch) * lanes}, {lanes}}, [=](sycl::nd_item<1> item) {
                const auto path = item.get_group_linear_id() / (rows / row_batch);
                const auto row = (item.get_group_linear_id() % (rows / row_batch)) * row_batch;
                const int lane = item.get_local_linear_id();
                const auto logical = std::int64_t(experts[path]) * rows_per_expert + first + row;
                const auto* x = prepared + (broadcast_input ? 0 : (path / input_repeat) * bank.width);
                float even[row_batch] = {}, odd[row_batch] = {};
                constexpr int bits = Encoding;
                constexpr int index_bits = Encoding == int(PackedRowEncoding::SIQ300) ? 8 : 10;
                for (int start = lane * octet; start < bank.width; start += lanes * octet) {
                    unsigned packed_pair[row_batch];
                    if constexpr (Encoding == int(PackedRowEncoding::SIQ300)) {
                        for (int r = 0; r < row_batch; ++r) {
                            const auto* bytes = bank.codes + (logical + r) * (std::int64_t(bank.width / 4) * bits / 8);
                            const auto byte = (start / 8) * 3;
                            packed_pair[r] = unsigned(bytes[byte]) | (unsigned(bytes[byte + 1]) << 8) |
                                             (unsigned(bytes[byte + 2]) << 16);
                        }
                    }
                    for (int offset = 0; offset < octet; offset += 4) {
                        const int col = start + offset;
                        const auto bit = (col / 4) * bits;
                        const auto byte = bit / 8;
                        int field[row_batch];
                        for (int r = 0; r < row_batch; ++r) {
                            if constexpr (Encoding == int(PackedRowEncoding::SIQ300)) {
                                field[r] = (packed_pair[r] >> ((offset / 4) * bits)) & ((1u << bits) - 1);
                            } else {
                                const auto* bytes = bank.codes + (logical + r) * (std::int64_t(bank.width / 4) * bits / 8);
                                unsigned word = bytes[byte];
                                if (bit % 8 + bits > 8) word |= unsigned(bytes[byte + 1]) << 8;
                                if (bit % 8 + bits > 16) word |= unsigned(bytes[byte + 2]) << 16;
                                field[r] = (word >> (bit % 8)) & ((1u << bits) - 1);
                            }
                        }
                        for (int j = 0; j < 4; ++j) {
                            const float activation = x[col + j];
                            for (int r = 0; r < row_batch; ++r) {
                                const int magnitude = bank.first_book[(field[r] & ((1 << index_bits) - 1)) * 4 + j];
                                const int code = (field[r] >> (index_bits + j)) & 1 ? -magnitude : magnitude;
                                if (j & 1) odd[r] = sycl::fma(float(code), activation, odd[r]);
                                else even[r] = sycl::fma(float(code), activation, even[r]);
                            }
                        }
                    }
                }
                for (int r = 0; r < row_batch; ++r) {
                    const float sum = ordered_sum<lanes>(item, partial, even[r] + odd[r]);
                    if (lane == 0) output[path * stride + row + r] = bf16_bits(sum * bf16_value(bank.scales[logical + r]));
                }
            });
        }); };
        if (encoding == PackedRowEncoding::SIQ300) return paired.template operator()<int(PackedRowEncoding::SIQ300), 2>();
        return paired.template operator()<int(PackedRowEncoding::SIQ350), 2>();
    }

    constexpr int lanes = 32, octet = 8;
    const auto submit = [&]<int Encoding>() {
      return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<float> partial(sycl::range<1>{lanes}, h);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(paths) * rows * lanes}, {lanes}},
                       [=](sycl::nd_item<1> item) {
            const auto path = item.get_group_linear_id() / rows;
            const auto row = item.get_group_linear_id() % rows;
            const auto lane = item.get_local_linear_id();
            const auto base = experts ? std::int64_t(experts[path]) * rows_per_expert : 0;
            const auto logical_row = base + first + std::int64_t(row);
            const auto* x = prepared + (broadcast_input ? 0 : (path / input_repeat) * bank.width);
            float even = 0.0f, odd = 0.0f;
            for (auto start = lane * octet; start < std::size_t(bank.width); start += lanes * octet) {
                if constexpr (Encoding == int(PackedRowEncoding::SIQ300) ||
                              Encoding == int(PackedRowEncoding::SIQ350) ||
                              Encoding == int(PackedRowEncoding::SIQ425)) {
                    constexpr int bits = Encoding;
                    const auto* bytes = bank.codes + logical_row * (std::int64_t(bank.width / 4) * bits / 8);
                    for (int offset = 0; offset < octet; offset += 4) {
                        const auto col = start + offset;
                        const auto bit = (col / 4) * bits;
                        const auto byte = bit / 8;
                        unsigned word = bytes[byte];
                        if (bit % 8 + bits > 8) word |= unsigned(bytes[byte + 1]) << 8;
                        if (bit % 8 + bits > 16) word |= unsigned(bytes[byte + 2]) << 16;
                        const int field = (word >> (bit % 8)) & ((1u << bits) - 1);
                        for (int j = 0; j < 4; ++j) {
                            int code;
                            if constexpr (Encoding == int(PackedRowEncoding::SIQ425)) {
                                code = (j & 2) ? bank.second_book[(field >> 8) * 2 + (j & 1)]
                                               : bank.first_book[(field & 255) * 2 + (j & 1)];
                            } else {
                                constexpr int index_bits = Encoding == int(PackedRowEncoding::SIQ300) ? 8 : 10;
                                const int magnitude = bank.first_book[(field & ((1 << index_bits) - 1)) * 4 + j];
                                code = (field >> (index_bits + j)) & 1 ? -magnitude : magnitude;
                            }
                            if (j & 1) odd = sycl::fma(float(code), x[col + j], odd);
                            else even = sycl::fma(float(code), x[col + j], even);
                        }
                    }
                    continue;
                }
                for (auto col = start; col < start + octet && col < std::size_t(bank.width); ++col) {
                    float weight;
                    if constexpr (Encoding == int(PackedRowEncoding::SQ8)) {
                        const auto code = bank.codes[logical_row * bank.width + col];
                        weight = float(int(code ^ 128) - 128);
                    } else if constexpr (Encoding != 0) {
                        weight = float(decode(bank, PackedRowEncoding(Encoding), logical_row, col));
                    } else {
                        weight = float(decode(bank, encoding, logical_row, col));
                    }
                    if (col & 1) odd = sycl::fma(weight, x[col], odd);
                    else even = sycl::fma(weight, x[col], even);
                }
            }
            const float sum = ordered_sum<lanes>(item, partial, even + odd);
            if (lane == 0)
                output[path * stride + row] = bf16_bits(sum * bf16_value(bank.scales[logical_row]));
        });
      });
    };
    if (!bank.tiled) {
        if (encoding == PackedRowEncoding::SQ8) return submit.template operator()<int(PackedRowEncoding::SQ8)>();
        if (encoding == PackedRowEncoding::SIQ300) return submit.template operator()<int(PackedRowEncoding::SIQ300)>();
        if (encoding == PackedRowEncoding::SIQ350) return submit.template operator()<int(PackedRowEncoding::SIQ350)>();
        if (encoding == PackedRowEncoding::SIQ425) return submit.template operator()<int(PackedRowEncoding::SIQ425)>();
    }
    return submit.template operator()<0>();
}

sycl::event project_packed_pair_a16(
    sycl::queue& queue, PackedRowView first, PackedRowView second, PackedRowEncoding encoding, const float* prepared,
    int paths, int first_rows, int second_rows, std::uint16_t* first_output,
    std::uint16_t* second_output, const sycl::event& dependency,
    const std::uint16_t* control_first, const std::uint16_t* control_second,
    int control_rows, float* control_first_output, float* control_second_output) {
    if (!prepared || !first_output || !second_output || !first.codes || !first.scales ||
        !second.codes || !second.scales || paths <= 0 || paths > 4 || first_rows <= 0 || second_rows <= 0 ||
        first.tiled || second.tiled || first.width != second.width || first.width <= 0 || first.width % 256 ||
        (encoding != PackedRowEncoding::SQ4 && encoding != PackedRowEncoding::SQ5 &&
         encoding != PackedRowEncoding::SQ6 && encoding != PackedRowEncoding::SQ8) ||
        (encoding != PackedRowEncoding::SQ8 && (!first.groups || !second.groups)) || !supports_subgroup16(queue) ||
        control_rows < 0 || (control_rows && (first.width != 2048 || !control_first || !control_second ||
                                              !control_first_output || !control_second_output)))
        throw std::invalid_argument("Invalid paired packed A16 projections");
    constexpr int lanes = 16, logical_lanes = 32, octet = 8;
    const auto submit = [&]<PackedRowEncoding Encoding, int batch>() { return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(first_rows + second_rows + 2 * control_rows) * lanes}, {lanes}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const auto index = item.get_group_linear_id();
            const int lane = item.get_local_linear_id();
            if (index >= std::size_t(first_rows + second_rows)) {
                const auto control = index - first_rows - second_rows;
                const bool is_second_control = control >= std::size_t(control_rows);
                const auto row = is_second_control ? control - control_rows : control;
                const auto* weights = (is_second_control ? control_second : control_first) + row * first.width;
                auto* output = is_second_control ? control_second_output : control_first_output;
                const auto subgroup = item.get_sub_group();
                #pragma unroll
                for (int token = 0; token < batch; ++token) {
                    const auto* x = prepared + std::size_t(token) * first.width;
                    float partial = 0.0f;
                    for (int col = lane * 128; col < (lane + 1) * 128; ++col)
                        partial = sycl::fma(bf16_value(bf16_bits(x[col])), bf16_value(weights[col]), partial);
                    float total = 0.0f;
                    for (int part = 0; part < lanes; ++part)
                        total += sycl::select_from_group(subgroup, partial, part);
                    if (lane == 0) output[std::size_t(token) * control_rows + row] = total;
                }
                return;
            }
            const bool is_second = index >= std::size_t(first_rows);
            const auto row = is_second ? index - first_rows : index;
            const auto bank = is_second ? second : first;
            const int stride = is_second ? second_rows : first_rows;
            auto* output = is_second ? second_output : first_output;
            float even0[batch]{}, odd0[batch]{}, even1[batch]{}, odd1[batch]{};
            constexpr int bits = int(Encoding);
            const auto* codes = bank.codes + row * (std::int64_t(bank.width) * bits / 8);
            const auto* groups = Encoding == PackedRowEncoding::SQ8 ? nullptr : bank.groups + row * (bank.width / 16);
            for (int start = lane * octet; start < bank.width; start += logical_lanes * octet) {
                for (int offset = 0; offset < octet; offset += 4) {
                    const int c0 = start + offset, c1 = c0 + lanes * octet;
                    unsigned field0 = 0, field1 = 0;
                    int state0 = 0, state1 = 0;
                    if constexpr (Encoding != PackedRowEncoding::SQ8) {
                        const auto field4 = [=](int col) {
                            const auto bit = std::int64_t(col) * bits, byte = bit / 8;
                            unsigned word = unsigned(codes[byte]) | (unsigned(codes[byte + 1]) << 8);
                            if constexpr (bits > 4) word |= unsigned(codes[byte + 2]) << 16;
                            return word >> (bit % 8);
                        };
                        field0 = field4(c0); field1 = field4(c1);
                        state0 = (groups[c0 / 16] >> (2 * ((c0 / 4) % 4))) & 3;
                        state1 = (groups[c1 / 16] >> (2 * ((c1 / 4) % 4))) & 3;
                    }
                    for (int j = 0; j < 4; ++j) {
                        float w0, w1;
                        if constexpr (Encoding == PackedRowEncoding::SQ8) {
                            w0 = float(int(codes[c0 + j] ^ 128) - 128);
                            w1 = float(int(codes[c1 + j] ^ 128) - 128);
                        } else {
                            constexpr int sign = 1 << (bits - 1), mask = (1 << bits) - 1;
                            const int a = (field0 >> (j * bits)) & mask, b = (field1 >> (j * bits)) & mask;
                            w0 = float((2 * ((a ^ sign) - sign) + (state0 & 1)) * (1 << (state0 >> 1)));
                            w1 = float((2 * ((b ^ sign) - sign) + (state1 & 1)) * (1 << (state1 >> 1)));
                        }
                        #pragma unroll
                        for (int token = 0; token < batch; ++token) {
                            const auto* x = prepared + std::size_t(token) * bank.width;
                            if (j & 1) {
                                odd0[token] = sycl::fma(w0, x[c0 + j], odd0[token]);
                                odd1[token] = sycl::fma(w1, x[c1 + j], odd1[token]);
                            } else {
                                even0[token] = sycl::fma(w0, x[c0 + j], even0[token]);
                                even1[token] = sycl::fma(w1, x[c1 + j], even1[token]);
                            }
                        }
                    }
                }
            }
            const auto subgroup = item.get_sub_group();
            #pragma unroll
            for (int token = 0; token < batch; ++token) {
                float sum = (even0[token] + odd0[token]) + (even1[token] + odd1[token]);
                for (int shift = 8; shift > 0; shift /= 2)
                    sum += sycl::permute_group_by_xor(subgroup, sum, shift);
                if (lane == 0)
                    output[std::size_t(token) * stride + row] = bf16_bits(sum * bf16_value(bank.scales[row]));
            }
        });
    }); };
    const auto select_batch = [&]<PackedRowEncoding Encoding>() {
        if (paths == 1) return submit.template operator()<Encoding, 1>();
        if (paths == 2) return submit.template operator()<Encoding, 2>();
        if (paths == 3) return submit.template operator()<Encoding, 3>();
        return submit.template operator()<Encoding, 4>();
    };
    if (encoding == PackedRowEncoding::SQ4) return select_batch.template operator()<PackedRowEncoding::SQ4>();
    if (encoding == PackedRowEncoding::SQ5) return select_batch.template operator()<PackedRowEncoding::SQ5>();
    if (encoding == PackedRowEncoding::SQ6) return select_batch.template operator()<PackedRowEncoding::SQ6>();
    return select_batch.template operator()<PackedRowEncoding::SQ8>();
}

sycl::event prepare_protected_a8(
    sycl::queue& queue, const std::uint16_t* input, const std::uint16_t* input_scales,
    const std::int8_t* signs, int tokens, int width, ProtectedA8Workspace workspace,
    const sycl::event& dependency) {
    if (!input || !workspace.codes || !workspace.scales || !workspace.correction_counts ||
        !workspace.correction_columns || !workspace.correction_values || tokens <= 0 ||
        width <= 0 || (signs && (!workspace.rotated || width % rotation_width != 0)))
        throw std::invalid_argument("Invalid protected A8 activation workspace or input");

    if (prepare_protected_a8_esimd_supported(queue, tokens, width, signs, input_scales))
        return prepare_protected_a8_esimd(queue, input, signs, tokens, width, workspace, dependency);
    auto prepared = dependency;
    const auto* source = input;
    if (signs) {
        source = workspace.rotated;
        if (tokens >= 64 && supports_subgroup16(queue)) {
            prepared = rotate_h512_subgroup(queue, input, signs, tokens, width, workspace.rotated, dependency);
        } else prepared = queue.submit([&](sycl::handler& handler) {
            shifter_native::ops::sycl_backend::depends(handler, dependency);
            sycl::local_accessor<float> scratch(sycl::range<1>{rotation_width}, handler);
            handler.parallel_for(
                sycl::nd_range<1>{{std::size_t(tokens) * width}, {rotation_width}},
                [=](sycl::nd_item<1> item) {
                    const auto index = item.get_global_linear_id();
                    const float value = bf16_value(input[index]) * float(signs[index % width]);
                    workspace.rotated[index] = bf16_bits(h512(item, scratch, value));
                });
        });
    }
    // Preserve the source quantizer's 256-lane energy reduction order. These
    // logical groups are independent of the Intel device's physical subgroup size.
    constexpr int lanes = 256, reduction_width = 32;
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, prepared);
        sycl::local_accessor<float> energy(sycl::range<1>{lanes}, handler);
        sycl::local_accessor<float> parameters(sycl::range<1>{2}, handler);
        sycl::local_accessor<int> offsets(sycl::range<1>{lanes}, handler);
        sycl::local_accessor<int> accepted(sycl::range<1>{1}, handler);
        handler.parallel_for(
            sycl::nd_range<1>{{std::size_t(tokens) * lanes}, {lanes}},
            [=](sycl::nd_item<1> item) {
                const int lane = item.get_local_linear_id();
                const auto token = item.get_group_linear_id();
                const auto offset = token * width;
                const auto value = [=](int col) {
                    const float x = bf16_value(source[offset + col]);
                    return input_scales ? x * bf16_value(input_scales[col]) : x;
                };
                float sum = 0.0f;
                for (int col = lane; col < width; col += lanes) {
                    const float x = value(col);
                    sum = sycl::fma(x, x, sum);
                }
                const float group_sum = ordered_sum<reduction_width>(item, energy, sum);
                if (lane % reduction_width == 0) energy[lane] = group_sum;
                sycl::group_barrier(item.get_group());
                if (lane == 0) {
                    float total = 0.0f;
                    for (int base = 0; base < lanes; base += reduction_width) total += energy[base];
                    parameters[0] = total >= 0x1p-117f
                        ? 6.0f * sycl::sqrt(total / float(width))
                        : std::numeric_limits<float>::infinity();
                }
                sycl::group_barrier(item.get_group());
                const int block = width / lanes + (width % lanes != 0);
                const int begin = sycl::min(lane * block, width);
                const int end = begin + sycl::min(block, width - begin);
                do {
                    int count = 0;
                    float peak = 0.0f;
                    for (int col = begin; col < end; ++col) {
                        const float magnitude = sycl::fabs(value(col));
                        if (magnitude > parameters[0]) ++count;
                        else peak = sycl::fmax(peak, magnitude);
                    }
                    const auto group = item.get_group();
                    const int offset_count = sycl::exclusive_scan_over_group(group, count, sycl::plus<int>{});
                    const int total = sycl::reduce_over_group(group, count, sycl::plus<int>{});
                    const float max_value = sycl::reduce_over_group(group, peak, sycl::maximum<float>{});
                    offsets[lane] = offset_count;
                    if (lane == 0) {
                        accepted[0] = total <= protected_a8_correction_slots;
                        if (accepted[0]) {
                            const float scale = sycl::fmax(max_value / 127.0f, 1.0e-30f);
                            workspace.correction_counts[token] = total;
                            workspace.scales[token] = scale;
                            parameters[1] = 1.0f / scale;
                        } else {
                            parameters[0] *= 2.0f;
                        }
                    }
                    sycl::group_barrier(item.get_group());
                } while (!accepted[0]);
                auto correction = token * protected_a8_correction_slots + offsets[lane];
                for (int col = begin; col < end; ++col) {
                    const float x = value(col);
                    if (sycl::fabs(x) > parameters[0]) {
                        workspace.correction_columns[correction] = col;
                        workspace.correction_values[correction++] = x;
                    }
                }
                for (int col = lane; col < width; col += lanes) {
                    const float x = value(col);
                    const float code = sycl::fabs(x) > parameters[0] ? 0.0f
                        : sycl::clamp(sycl::rint(x * parameters[1]), -127.0f, 127.0f);
                    workspace.codes[offset + col] = static_cast<std::int8_t>(code);
                }
            });
    });
}

sycl::event project_protected_a8(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, int first,
    int rows, ProtectedA8Input input, std::uint16_t* output, const sycl::event& dependency,
    std::int32_t* products) {
    validate_projection(bank, encoding, first, rows, input, output);
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        handler.parallel_for(sycl::range<2>{std::size_t(input.tokens), std::size_t(rows)},
                             [=](sycl::id<2> index) {
            const auto token = index[0];
            const auto row = std::int64_t(first) + std::int64_t(index[1]);
            const auto* activations = input.codes + token * bank.width;
            int sum = 0;
            for (int col = 0; col < bank.width; ++col)
                sum += int(activations[col]) * decode(bank, encoding, row, col);
            const auto i = token * rows + index[1];
            if (products) products[i] = sum;
            output[i] = publish(bank, encoding, input, token, row, sum);
        });
    });
}

sycl::event project_protected_a8_xmx(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, int first,
    int rows, ProtectedA8Input input, std::uint16_t* output, const sycl::event& dependency,
    std::int32_t* products) {
    validate_projection(bank, encoding, first, rows, input, output);
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    constexpr int m = 8, n = 16, k = 32, lanes = 16, pack = 4;
    const auto token_tiles = (std::size_t(input.tokens) + m - 1) / m;
    const auto row_tiles = (std::size_t(rows) + n - 1) / n;
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        sycl::local_accessor<std::int8_t> activations(sycl::range<1>{m * k}, handler);
        sycl::local_accessor<std::int8_t> weights(sycl::range<1>{k * n}, handler);
        sycl::local_accessor<std::int32_t> sums(sycl::range<1>{m * n}, handler);
        handler.parallel_for(
            sycl::nd_range<2>{{token_tiles, row_tiles * lanes}, {1, lanes}},
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(lanes)]] {
                const auto sg = item.get_sub_group();
                const int lane = item.get_local_linear_id();
                const auto token_base = item.get_group(0) * m;
                const auto row_base = item.get_group(1) * n;
                mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::a, m, k,
                                 mx::layout::row_major> tile_a;
                mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::b, k, n,
                                 mx::layout::ext_intel_packed> tile_b;
                mx::joint_matrix<sycl::sub_group, std::int32_t, mx::use::accumulator, m, n> tile_c;
                mx::joint_matrix_fill(sg, tile_c, 0);
                for (int depth = 0; depth < bank.width; depth += k) {
                    for (int i = lane; i < m * k; i += lanes) {
                        const auto token = token_base + i / k;
                        const int col = depth + i % k;
                        activations[i] = token < std::size_t(input.tokens) && col < bank.width
                            ? input.codes[token * bank.width + col] : 0;
                    }
                    for (int i = lane; i < k * n; i += lanes) {
                        const auto row = row_base + (i / pack) % n;
                        const int col = depth + (i / (n * pack)) * pack + i % pack;
                        weights[i] = row < std::size_t(rows) && col < bank.width
                            ? decode(bank, encoding, std::int64_t(first) + std::int64_t(row), col) : 0;
                    }
                    sycl::group_barrier(sg);
                    mx::joint_matrix_load(sg, tile_a, activations.get_multi_ptr<sycl::access::decorated::no>(), k);
                    mx::joint_matrix_load(sg, tile_b, weights.get_multi_ptr<sycl::access::decorated::no>(), n * pack);
                    mx::joint_matrix_mad(sg, tile_c, tile_a, tile_b, tile_c);
                    sycl::group_barrier(sg);
                }
                mx::joint_matrix_store(sg, tile_c, sums.get_multi_ptr<sycl::access::decorated::no>(),
                                       n, mx::layout::row_major);
                sycl::group_barrier(sg);
                for (int i = lane; i < m * n; i += lanes) {
                    const auto token = token_base + i / n;
                    const auto row = row_base + i % n;
                    if (token < std::size_t(input.tokens) && row < std::size_t(rows)) {
                        const auto index = token * rows + row;
                        const int sum = sums[i];
                        if (products) products[index] = sum;
                        output[index] = publish(bank, encoding, input, token,
                                                std::int64_t(first) + std::int64_t(row), sum);
                    }
                }
            });
    });
}

sycl::event repack_protected_a8_xmx(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, int first,
    int rows, std::int8_t* packed, const sycl::event& dependency, int bank_count, const int* source_banks) {
    validate(bank, encoding, first, rows);
    if (!packed || rows % 16 != 0 || bank.width % 32 != 0 || bank_count <= 0)
        throw std::invalid_argument("Invalid XMX packed weight tile geometry");
    constexpr int pack = 4;
    const auto bank_elements = std::size_t(rows) * bank.width;
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        handler.parallel_for(sycl::range<1>{bank_elements / pack * bank_count}, [=](sycl::id<1> index) {
            const auto bank_groups = bank_elements / pack;
            const auto offset = index[0] % bank_groups;
            const auto group = offset / rows;
            const auto bank_slot = index[0] / bank_groups;
            const auto bank_index = source_banks ? source_banks[bank_slot] : bank_slot;
            const auto row = std::int64_t(first) + bank_index * rows + offset % rows;
            const auto output = index[0] * pack;
            if (!bank.tiled && (encoding == PackedRowEncoding::SIQ300 || encoding == PackedRowEncoding::SIQ350 ||
                                encoding == PackedRowEncoding::SIQ425)) {
                const int bits = int(encoding);
                const auto stride = std::int64_t(bank.width / 4) * bits / 8;
                const auto* bytes = bank.codes + row * stride;
                const auto bit = group * bits;
                const auto byte = bit / 8;
                unsigned word = bytes[byte];
                if (bit % 8 + bits > 8) word |= unsigned(bytes[byte + 1]) << 8;
                if (bit % 8 + bits > 16) word |= unsigned(bytes[byte + 2]) << 16;
                const int field = (word >> (bit % 8)) & ((1u << bits) - 1);
                for (int col = 0; col < pack; ++col) {
                    int value;
                    if (encoding == PackedRowEncoding::SIQ425) {
                        value = (col & 2) ? bank.second_book[(field >> 8) * 2 + (col & 1)]
                                          : bank.first_book[(field & 255) * 2 + (col & 1)];
                    } else {
                        const int index_bits = encoding == PackedRowEncoding::SIQ300 ? 8 : 10;
                        const int magnitude = bank.first_book[(field & ((1 << index_bits) - 1)) * 4 + col];
                        value = (field >> (index_bits + col)) & 1 ? -magnitude : magnitude;
                    }
                    packed[output + col] = std::int8_t(value);
                }
            } else {
                for (int col = 0; col < pack; ++col)
                    packed[output + col] = std::int8_t(decode(bank, encoding, row, group * pack + col));
            }
        });
    });
}

sycl::event project_prepacked_protected_a8_xmx(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, int first,
    int rows, const std::int8_t* packed, ProtectedA8Input input, std::uint16_t* output,
    const sycl::event& dependency, std::int32_t* products, const int* tile_banks, const int* source_banks,
    bool packed_source_banks) {
    validate_projection(bank, encoding, first, rows, input, output);
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    constexpr int m = 8, n = 16, k = 32, lanes = 16, pack = 4;
    if (!packed || rows % n != 0 || bank.width % k != 0 ||
        (packed_source_banks && !source_banks))
        throw std::invalid_argument("Invalid prepacked XMX projection tile geometry");
    static const bool esimd_dense = std::getenv("SHIFTER_B70_NO_DENSE_ESIMD") == nullptr;
    if (esimd_dense && !products && !tile_banks && !source_banks && !packed_source_banks && input.tokens >= 64 &&
        project_dense_a8_esimd_supported(bank, rows, input.tokens))
        return project_dense_a8_esimd(queue, bank, first, rows, packed, input, output, dependency);
    static const bool narrow_dense = std::getenv("SHIFTER_B70_NARROW_DENSE_XMX") != nullptr;
    if (!narrow_dense && !tile_banks && !source_banks && !packed_source_banks && input.tokens >= 128 && input.tokens % 32 != 0 &&
        rows % 32 == 0) {
        // The wide kernel takes whole 32-token blocks; the remaining (tokens % 32) rows go through the generic tile path.
        const int body = input.tokens / 32 * 32, tail = input.tokens - body;
        const auto part = [&](int first_token, int count) {
            ProtectedA8Input shifted = input;
            shifted.codes += std::size_t(first_token) * bank.width;
            shifted.scales += first_token;
            shifted.correction_counts += first_token;
            shifted.correction_columns += std::size_t(first_token) * input.correction_stride;
            shifted.correction_values += std::size_t(first_token) * input.correction_stride;
            shifted.tokens = count;
            return shifted;
        };
        // The small tail runs first so the returned event (the wide kernel) is the one that carries the cost.
        const auto done = project_prepacked_protected_a8_xmx(queue, bank, encoding, first, rows, packed, part(body, tail),
            output + std::size_t(body) * rows, dependency, products ? products + std::size_t(body) * rows : nullptr);
        return project_prepacked_protected_a8_xmx(queue, bank, encoding, first, rows, packed, part(0, body), output,
            done, products);
    }
    if (!narrow_dense && !tile_banks && !source_banks && !packed_source_banks && input.tokens >= 128 && input.tokens % 32 == 0 &&
        rows % 32 == 0) {
        // 32 tokens x 32 rows per sub-group (4 x 2 tiles of 8 x 16 accumulators); an 8 x 2 grid of sub-groups shares the
        // operand tiles through the cache. Microbenchmark: ~190 TOPS vs ~65 for one 16-row tile per sub-group.
        constexpr int WM = 8, WN = 2;
        const std::size_t token_blocks = std::size_t(input.tokens) / 32, row_blocks = std::size_t(rows) / 32;
        const std::size_t groups_m = (token_blocks + WM - 1) / WM, groups_n = (row_blocks + WN - 1) / WN;
        return queue.submit([&](sycl::handler& handler) {
            shifter_native::ops::sycl_backend::depends(handler, dependency);
            sycl::local_accessor<std::int32_t> sums(sycl::range<1>{std::size_t(WM) * WN * m * n}, handler);
            handler.parallel_for(sycl::nd_range<2>{{groups_m * WM, groups_n * WN * lanes}, {WM, WN * lanes}},
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(lanes)]] {
                    constexpr auto global = sycl::access::address_space::global_space;
                    constexpr auto decoration = sycl::access::decorated::no;
                    const auto sg = item.get_sub_group();
                    const std::size_t block_m = item.get_global_id(0), block_n = item.get_global_id(1) / lanes;
                    if (block_m >= token_blocks || block_n >= row_blocks) return;
                    const std::size_t token_base = block_m * 32, row_base = block_n * 32;
                    const auto activation = sycl::address_space_cast<global, decoration>(input.codes + token_base * bank.width);
                    const auto weight = sycl::address_space_cast<global, decoration>(packed + row_base * pack);
                    mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::a, m, k, mx::layout::row_major> a[4];
                    mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::b, k, n, mx::layout::ext_intel_packed> b[2];
                    mx::joint_matrix<sycl::sub_group, std::int32_t, mx::use::accumulator, m, n> acc[4][2];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) mx::joint_matrix_fill(sg, acc[i][j], 0);
                    for (int depth = 0; depth < bank.width; depth += k) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) mx::joint_matrix_load(sg, a[i], activation + std::size_t(i * m) * bank.width + depth, bank.width);
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) mx::joint_matrix_load(sg, b[j], weight + std::size_t(depth) * rows + j * n * pack, rows * pack);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 2; ++j) mx::joint_matrix_mad(sg, acc[i][j], a[i], b[j], acc[i][j]);
                    }
                    auto slab = sums.get_multi_ptr<decoration>() + std::size_t(item.get_local_id(0) * WN + item.get_local_id(1) / lanes) * (m * n);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            mx::joint_matrix_store(sg, acc[i][j], slab, n, mx::layout::row_major);
                            sycl::group_barrier(sg);
                            for (int e = int(item.get_local_linear_id()) % lanes; e < m * n; e += lanes) {
                                const auto token = token_base + i * m + e / n, row = row_base + j * n + e % n;
                                const auto out = token * rows + row;
                                const int sum = slab[e];
                                if (products) products[out] = sum;
                                output[out] = publish(bank, encoding, input, token, std::int64_t(first) + row, sum);
                            }
                            sycl::group_barrier(sg);
                        }
                });
        });
    }
    if (!tile_banks && !source_banks && !packed_source_banks && input.tokens >= 128 && input.tokens % 32 == 0) {
        constexpr int quad_m = 32;
        return queue.submit([&](sycl::handler& handler) {
            shifter_native::ops::sycl_backend::depends(handler, dependency);
            sycl::local_accessor<std::int32_t> sums(sycl::range<1>{quad_m * n}, handler);
            handler.parallel_for(sycl::nd_range<2>{{std::size_t(input.tokens / quad_m), std::size_t(rows / n) * lanes}, {1, lanes}},
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(lanes)]] {
                    constexpr auto global = sycl::access::address_space::global_space;
                    constexpr auto decoration = sycl::access::decorated::no;
                    const auto sg = item.get_sub_group();
                    const auto token_base = item.get_group(0) * quad_m, row_base = item.get_group(1) * n;
                    const auto activation = sycl::address_space_cast<global, decoration>(input.codes + token_base * bank.width);
                    const auto weight = sycl::address_space_cast<global, decoration>(packed + row_base * pack);
                    mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::a, m, k, mx::layout::row_major> a0, a1, a2, a3;
                    mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::b, k, n, mx::layout::ext_intel_packed> b;
                    mx::joint_matrix<sycl::sub_group, std::int32_t, mx::use::accumulator, m, n> s0, s1, s2, s3;
                    mx::joint_matrix_fill(sg, s0, 0); mx::joint_matrix_fill(sg, s1, 0);
                    mx::joint_matrix_fill(sg, s2, 0); mx::joint_matrix_fill(sg, s3, 0);
                    for (int depth = 0; depth < bank.width; depth += k) {
                        mx::joint_matrix_load(sg, a0, activation + depth, bank.width);
                        mx::joint_matrix_load(sg, a1, activation + std::size_t(m) * bank.width + depth, bank.width);
                        mx::joint_matrix_load(sg, a2, activation + std::size_t(2 * m) * bank.width + depth, bank.width);
                        mx::joint_matrix_load(sg, a3, activation + std::size_t(3 * m) * bank.width + depth, bank.width);
                        mx::joint_matrix_load(sg, b, weight + std::size_t(depth) * rows, rows * pack);
                        mx::joint_matrix_mad(sg, s0, a0, b, s0); mx::joint_matrix_mad(sg, s1, a1, b, s1);
                        mx::joint_matrix_mad(sg, s2, a2, b, s2); mx::joint_matrix_mad(sg, s3, a3, b, s3);
                    }
                    auto storage = sums.get_multi_ptr<decoration>();
                    mx::joint_matrix_store(sg, s0, storage, n, mx::layout::row_major);
                    mx::joint_matrix_store(sg, s1, storage + m * n, n, mx::layout::row_major);
                    mx::joint_matrix_store(sg, s2, storage + 2 * m * n, n, mx::layout::row_major);
                    mx::joint_matrix_store(sg, s3, storage + 3 * m * n, n, mx::layout::row_major);
                    sycl::group_barrier(sg);
                    for (int i = item.get_local_linear_id(); i < quad_m * n; i += lanes) {
                        const auto token = token_base + i / n, row = row_base + i % n;
                        const auto out = token * rows + row;
                        if (products) products[out] = sums[i];
                        output[out] = publish(bank, encoding, input, token, std::int64_t(first) + row, sums[i]);
                    }
                });
        });
    }
    if (input.tokens >= 64 && input.tokens % 8 == 0) {
        constexpr int wide_m = 16;
        const auto submit_wide = [&]<bool Odd>() { return queue.submit([&](sycl::handler& handler) {
            shifter_native::ops::sycl_backend::depends(handler, dependency);
            sycl::local_accessor<std::int32_t> sums(sycl::range<1>{wide_m * n}, handler);
            handler.parallel_for(sycl::nd_range<2>{{std::size_t((input.tokens + wide_m - 1) / wide_m), std::size_t(rows / n) * lanes}, {1, lanes}},
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(lanes)]] {
                    constexpr auto global = sycl::access::address_space::global_space;
                    constexpr auto decoration = sycl::access::decorated::no;
                    const auto sg = item.get_sub_group();
                    const auto token_base = item.get_group(0) * wide_m, row_base = item.get_group(1) * n;
                    const auto activation = sycl::address_space_cast<global, decoration>(input.codes + token_base * bank.width);
                    const bool has_second = !Odd || token_base + m < std::size_t(input.tokens);
                    const auto slot0 = tile_banks ? std::size_t(tile_banks[2 * item.get_group(0)]) : 0;
                    const auto slot1 = tile_banks && has_second ? std::size_t(tile_banks[2 * item.get_group(0) + 1]) : slot0;
                    const auto source0 = source_banks ? std::size_t(source_banks[slot0]) * rows : slot0 * rows;
                    const auto source1 = source_banks ? std::size_t(source_banks[slot1]) * rows : slot1 * rows;
                    const auto packed0 = packed_source_banks ? source0 : slot0 * rows;
                    const auto packed1 = packed_source_banks ? source1 : slot1 * rows;
                    const auto weight0 = sycl::address_space_cast<global, decoration>(packed + packed0 * bank.width + row_base * pack);
                    const auto weight1 = sycl::address_space_cast<global, decoration>(packed + packed1 * bank.width + row_base * pack);
                    mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::a, m, k, mx::layout::row_major> a0, a1;
                    mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::b, k, n, mx::layout::ext_intel_packed> b;
                    mx::joint_matrix<sycl::sub_group, std::int32_t, mx::use::accumulator, m, n> s0, s1;
                    mx::joint_matrix_fill(sg, s0, 0); mx::joint_matrix_fill(sg, s1, 0);
                    for (int depth = 0; depth < bank.width; depth += k) {
                        mx::joint_matrix_load(sg, a0, activation + depth, bank.width);
                        if (has_second) mx::joint_matrix_load(sg, a1, activation + std::size_t(m) * bank.width + depth, bank.width);
                        mx::joint_matrix_load(sg, b, weight0 + std::size_t(depth) * rows, rows * pack);
                        mx::joint_matrix_mad(sg, s0, a0, b, s0);
                        if (has_second) {
                            if (slot0 != slot1) mx::joint_matrix_load(sg, b, weight1 + std::size_t(depth) * rows, rows * pack);
                            mx::joint_matrix_mad(sg, s1, a1, b, s1);
                        }
                    }
                    auto storage = sums.get_multi_ptr<decoration>();
                    mx::joint_matrix_store(sg, s0, storage, n, mx::layout::row_major);
                    if (has_second) mx::joint_matrix_store(sg, s1, storage + m * n, n, mx::layout::row_major);
                    sycl::group_barrier(sg);
                    for (int i = item.get_local_linear_id(); i < (has_second ? wide_m : m) * n; i += lanes) {
                        const auto token = token_base + i / n, row = row_base + i % n;
                        const auto out = token * rows + row;
                        if (products) products[out] = sums[i];
                        const auto source = i < m * n ? source0 : source1;
                        output[out] = publish(bank, encoding, input, token, std::int64_t(first) + source + row, sums[i]);
                    }
                });
        }); };
        return input.tokens % wide_m ? submit_wide.template operator()<true>() : submit_wide.template operator()<false>();
    }
    const auto submit = [&]<bool HasTail>() {
      return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        sycl::local_accessor<std::int32_t> sums(sycl::range<1>{m * n}, handler);
        sycl::local_accessor<std::int8_t> tail;
        if constexpr (HasTail) tail = sycl::local_accessor<std::int8_t>(sycl::range<1>{m * k}, handler);
        handler.parallel_for(
            sycl::nd_range<2>{{(std::size_t(input.tokens) + m - 1) / m, std::size_t(rows / n) * lanes}, {1, lanes}},
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(lanes)]] {
                constexpr auto global = sycl::access::address_space::global_space;
                constexpr auto decoration = sycl::access::decorated::no;
                const auto sg = item.get_sub_group();
                const auto token_base = item.get_group(0) * m;
                const auto row_base = item.get_group(1) * n;
                const auto bank_slot = tile_banks ? std::size_t(tile_banks[item.get_group(0)]) : 0;
                const auto bank_row = bank_slot * rows;
                const auto source_row = source_banks ? std::size_t(source_banks[bank_slot]) * rows : bank_row;
                const auto activation = sycl::address_space_cast<global, decoration>(
                    input.codes + token_base * bank.width);
                const auto packed_row = packed_source_banks ? source_row : bank_row;
                const auto weight = sycl::address_space_cast<global, decoration>(
                    packed + packed_row * bank.width + row_base * pack);
                mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::a, m, k,
                                 mx::layout::row_major> a;
                mx::joint_matrix<sycl::sub_group, std::int8_t, mx::use::b, k, n,
                                 mx::layout::ext_intel_packed> b;
                mx::joint_matrix<sycl::sub_group, std::int32_t, mx::use::accumulator, m, n> sum;
                mx::joint_matrix_fill(sg, sum, 0);
                for (int depth = 0; depth < bank.width; depth += k) {
                    if constexpr (HasTail) {
                        if (token_base + m > std::size_t(input.tokens)) {
                            for (int i = item.get_local_linear_id(); i < m * k; i += lanes) {
                                const auto token = token_base + i / k;
                                tail[i] = token < std::size_t(input.tokens)
                                    ? input.codes[token * bank.width + depth + i % k] : 0;
                            }
                            sycl::group_barrier(sg);
                            mx::joint_matrix_load(sg, a, tail.get_multi_ptr<decoration>(), k);
                        } else mx::joint_matrix_load(sg, a, activation + depth, bank.width);
                    } else mx::joint_matrix_load(sg, a, activation + depth, bank.width);
                    mx::joint_matrix_load(sg, b, weight + std::size_t(depth) * rows, rows * pack);
                    mx::joint_matrix_mad(sg, sum, a, b, sum);
                    if constexpr (HasTail)
                        if (token_base + m > std::size_t(input.tokens)) sycl::group_barrier(sg);
                }
                mx::joint_matrix_store(sg, sum, sums.get_multi_ptr<decoration>(), n, mx::layout::row_major);
                sycl::group_barrier(sg);
                for (int i = item.get_local_linear_id(); i < m * n; i += lanes) {
                    const auto token = token_base + i / n;
                    const auto row = row_base + i % n;
                    if constexpr (HasTail) if (token >= std::size_t(input.tokens)) continue;
                    const auto out = token * rows + row;
                    if (products) products[out] = sums[i];
                    output[out] = publish(bank, encoding, input, token, std::int64_t(first) + source_row + row, sums[i]);
                }
            });
      });
    };
    return input.tokens % m ? submit.template operator()<true>() : submit.template operator()<false>();
}


// ---- Packed rows to operand tiles ---------------------------------------------------------------------------------------------
//
// A work group transposes 32 rows by COLUMNS columns through local memory: rows are read, and the runs [dword][row] of the tiles
// written, in contiguous pieces (a strided per-dword copy ran at a fraction of the bandwidth).
namespace {

template<int N>      // code bits; 8 and 9 have no state bytes, 16 is BF16
sycl::event launch_repack_rows(sycl::queue& queue, int width, int first, int rows, const DenseRowSegments& segments, std::uint32_t* out,
                               const sycl::event& dependency) {
    constexpr int COLUMNS = N >= 8 ? 256 : 512;                                  // a tile of packed rows is WORDS dwords wide
    constexpr int STEP_BITS = N >= 8 ? 32 * N : 32 * N + 16;         // 32 columns
    constexpr int WORDS = COLUMNS / 32 * STEP_BITS / 32, PIECE = WORDS / 8;
    constexpr int OUT = N >= 9 ? COLUMNS / 2 : COLUMNS / 4, PASSES = OUT / 64;   // dwords of the operand tiles for one row
    static_assert(WORDS % 8 == 0 && OUT % 64 == 0);
    const std::size_t row_words = std::size_t(width / COLUMNS) * WORDS;
    const DenseRowSegments table = segments;
    return queue.submit([&](sycl::handler& h) {
        depends(h, dependency);
        sycl::local_accessor<std::uint32_t, 1> tile(sycl::range<1>{32 * (WORDS + 1)}, h);
        h.parallel_for(sycl::nd_range<2>{{std::size_t(rows / 32) * 256, std::size_t(width / COLUMNS)}, {256, 1}}, [=](sycl::nd_item<2> item) {
            const int t = int(item.get_local_id(0));
            const int row_tile = int(item.get_group(0)), column_tile = int(item.get_group(1));
            {
                const int r = t / 8, piece = (t % 8) * PIECE, row = first + row_tile * 32 + r;
                int s = 0;
                while (s + 1 < table.count && row >= table.begin[s + 1]) ++s;
                const auto* from = reinterpret_cast<const std::uint32_t*>(table.source[s]) + std::size_t(row - table.begin[s]) * row_words +
                                   column_tile * WORDS + piece;
                #pragma unroll
                for (int i = 0; i < PIECE; ++i) tile[r * (WORDS + 1) + piece + i] = from[i];
            }
            sycl::group_barrier(item.get_group());
            const int quarter = (t % 4) * 8;
            #pragma unroll
            for (int pass = 0; pass < PASSES; ++pass) {
                const int w = pass * 64 + t / 4;
                auto* to = out + std::size_t(column_tile * OUT + w) * rows + row_tile * 32 + quarter;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int base = (quarter + i) * (WORDS + 1);
                    // The 32 bits from bit `bit` of the row on (the bits past its last dword, one spare column, are not used)
                    const auto word = [&](int bit) {
                        const int e = base + (bit >> 5), shift = bit & 31;
                        return shift ? (tile[e] >> shift) | (tile[e + 1] << (32 - shift)) : std::uint32_t(tile[e]);
                    };
                    if constexpr (N == 8 || N == 16) to[i] = tile[base + w];
                    else if constexpr (N == 9) {
                        const auto value = [&](int column) { return sycl::bit_cast<std::uint32_t>(float(std::int32_t(word(9 * column) << 23) >> 23)); };
                        to[i] = (value(2 * w) >> 16) | (value(2 * w + 1) & 0xffff0000u);
                    } else {
                        const int step = (w >> 3) * STEP_BITS, j = w & 7;
                        to[i] = sq_weights<N, std::uint32_t>(sq_spread<N, std::uint32_t>(word(step + 4 * N * j)), word(step + 32 * N + 2 * j));
                    }
                }
            }
        });
    });
}

}  // namespace

int dense_row_bytes(PackedRowEncoding encoding, int width) {
    switch (encoding) {
        case PackedRowEncoding::SQ4: return width / 32 * 18;
        case PackedRowEncoding::SQ5: return width / 32 * 22;
        case PackedRowEncoding::SQ6: return width / 32 * 26;
        case PackedRowEncoding::SQ8: return width;
        case PackedRowEncoding::SQ9: return width / 32 * 36;
        default: return 0;
    }
}

static bool segments_hold(int first, int rows, const DenseRowSegments& segments) {
    if (rows <= 0 || rows % 32 || first < 0 || segments.count <= 0 || segments.count > DenseRowSegments::max_segments || segments.begin[0] != 0 ||
        segments.begin[segments.count] < first + rows)
        return false;
    for (int s = 0; s < segments.count; ++s)
        if (!segments.source[s] || reinterpret_cast<std::uintptr_t>(segments.source[s]) % 4 || segments.begin[s + 1] <= segments.begin[s]) return false;
    return true;
}

bool repack_bf16_rows_supported(int width, int rows, const DenseRowSegments& segments) {
    return width > 0 && width % 256 == 0 && segments_hold(0, rows, segments);
}

sycl::event repack_bf16_rows(sycl::queue& queue, int width, int rows, const DenseRowSegments& segments, void* packed, const sycl::event& dependency) {
    if (!packed || !repack_bf16_rows_supported(width, rows, segments)) throw std::invalid_argument("Invalid BF16 row repack operands");
    return launch_repack_rows<16>(queue, width, 0, rows, segments, static_cast<std::uint32_t*>(packed), dependency);
}

bool repack_dense_rows_supported(PackedRowEncoding encoding, int width, int first, int rows, const DenseRowSegments& segments) {
    return width > 0 && dense_row_bytes(encoding, width) &&
           width % (encoding == PackedRowEncoding::SQ8 || encoding == PackedRowEncoding::SQ9 ? 256 : 512) == 0 && segments_hold(first, rows, segments);
}

sycl::event repack_dense_rows(sycl::queue& queue, PackedRowEncoding encoding, int width, int first, int rows,
                              const DenseRowSegments& segments, void* packed, const sycl::event& dependency) {
    if (!packed || !repack_dense_rows_supported(encoding, width, first, rows, segments))
        throw std::invalid_argument("Invalid dense row repack operands");
    auto* out = static_cast<std::uint32_t*>(packed);
    switch (encoding) {
        case PackedRowEncoding::SQ4: return launch_repack_rows<4>(queue, width, first, rows, segments, out, dependency);
        case PackedRowEncoding::SQ5: return launch_repack_rows<5>(queue, width, first, rows, segments, out, dependency);
        case PackedRowEncoding::SQ6: return launch_repack_rows<6>(queue, width, first, rows, segments, out, dependency);
        case PackedRowEncoding::SQ8: return launch_repack_rows<8>(queue, width, first, rows, segments, out, dependency);
        default: return launch_repack_rows<9>(queue, width, first, rows, segments, out, dependency);
    }
}

}  // namespace shifter_native::ops::sycl_backend
