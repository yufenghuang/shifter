#pragma once

#include "expert_simd.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SHIFTER_CPU_DECODE_AVX2
#endif

namespace shifter_native::cpu_decode {

inline bool accelerated() {
#ifdef SHIFTER_CPU_DECODE_AVX2
    static const bool supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
                                  __builtin_cpu_supports("f16c");
    return supported;
#else
    return false;
#endif
}

inline float bf16(std::uint16_t value) {
    return std::bit_cast<float>(std::uint32_t(value) << 16);
}

inline float round_bf16(float value) {
    if (!std::isfinite(value)) return value;
    const auto bits = std::bit_cast<std::uint32_t>(value);
    return bf16((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

inline float fp16(std::uint16_t value) {
    const unsigned exponent = (value >> 10) & 31;
    const unsigned mantissa = value & 1023;
    const auto normal = exponent == 31
        ? std::bit_cast<float>(0x7f800000u | (mantissa << 13))
        : std::ldexp(float(mantissa + (exponent ? 1024 : 0)), exponent ? int(exponent) - 25 : -24);
    return value & 0x8000 ? -normal : normal;
}

// A borrowed row-major view into the canonical packed artifact, sliced to one expert.
// Block and row strides are bytes. Codes are SQ at 4/5/6/8 bits and SIQ at 12/14/17 bits.
struct PackedMatrix {
    std::span<const std::uint8_t> weights, scales, signs, book, second_book;
    std::size_t columns, rows, row_stride, scale_stride, block_stride;
    unsigned bits;
    const int* simd_book = nullptr;

    void validate() const {
        const bool sq = bits >= 4 && bits <= 6;
        if (!columns || !rows || (bits != 8 && bits != 12 && bits != 14 && bits != 17 && !sq) ||
            (!signs.empty() && (columns % 512 || signs.size() < columns)) ||
            (sq && (columns % 32 || block_stride < 4 * bits + 2)) ||
            (bits >= 12 && columns % 4))
            throw std::invalid_argument("invalid CPU packed projection geometry");
        const auto bytes_per_row = sq ? columns / 32 * block_stride
            : (bits == 8 ? columns : (columns / 4 * bits + 7) / 8);
        const auto book_bytes = bits == 17 ? 512u : (bits >= 12 ? (1u << (bits - 4)) * 4 : 0u);
        if (row_stride < bytes_per_row || rows > weights.size() / row_stride ||
            scale_stride < 2 || rows > scales.size() / scale_stride ||
            book.size() < book_bytes || (bits == 17 && second_book.size() < 1024))
            throw std::invalid_argument("truncated CPU packed projection");
    }
};

namespace detail {

inline unsigned read_bits(const std::uint8_t* row, std::size_t offset, unsigned count) {
    const auto shift = offset % 8;
    row += offset / 8;
    unsigned packed = row[0];
    if (shift + count > 8) packed |= unsigned(row[1]) << 8;
    if (shift + count > 16) packed |= unsigned(row[2]) << 16;
    return (packed >> shift) & ((1u << count) - 1);
}

inline int sign_extend(unsigned code, unsigned sign) {
    return int(code ^ sign) - int(sign);
}

inline std::uint32_t load_u32(const std::uint8_t* source) {
    std::uint32_t value;
    std::memcpy(&value, source, sizeof(value));
    return value;
}

inline void expand_four(const PackedMatrix& matrix, const std::uint8_t* row,
                        std::size_t column, float* output) {
    const unsigned bits = matrix.bits;
    if (bits == 8) {
        for (unsigned i = 0; i < 4; ++i) output[i] = sign_extend(row[column + i], 128);
    } else if (bits >= 12) {
        const auto field = read_bits(row, column / 4 * bits, bits);
        if (bits == 17) {
            for (unsigned i = 0; i < 2; ++i) {
                output[i] = sign_extend(matrix.book[(field & 255) * 2 + i], 128);
                output[i + 2] = sign_extend(matrix.second_book[(field >> 8) * 2 + i], 128);
            }
        } else {
            const auto index_bits = bits - 4;
            const auto index = field & ((1u << index_bits) - 1);
            const auto signs = field >> index_bits;
            for (unsigned i = 0; i < 4; ++i)
                output[i] = (signs & (1u << i) ? -1 : 1) * int(matrix.book[index * 4 + i]);
        }
    } else {
        row += column / 32 * matrix.block_stride;
        const auto first = column % 32;
        const auto state = read_bits(row, 32 * bits + (first / 4) * 2, 2);
        for (unsigned i = 0; i < 4; ++i) {
            const auto q = sign_extend(read_bits(row, (first + i) * bits, bits), 1u << (bits - 1));
            output[i] = (2 * q + int(state & 1)) * (1 << (state >> 1));
        }
    }
}

inline float packed_dot_scalar(const PackedMatrix& matrix, const std::uint8_t* row,
                               std::span<const float> input, std::size_t first = 0) {
    float sum = 0;
    for (std::size_t column = first; column + 4 <= input.size(); column += 4) {
        float weights[4];
        expand_four(matrix, row, column, weights);
        for (unsigned i = 0; i < 4; ++i) sum = std::fma(input[column + i], weights[i], sum);
    }
    // Only SQ8 permits a tail shorter than four columns.
    for (auto column = input.size() & ~std::size_t(3); column < input.size(); ++column)
        sum = std::fma(input[column], float(sign_extend(row[column], 128)), sum);
    return sum;
}

#ifdef SHIFTER_CPU_DECODE_AVX2
template<unsigned Bits>
[[gnu::target("avx2,fma")]]
inline __m256 expand_eight(const PackedMatrix& matrix, const std::uint8_t* row, std::size_t column) {
    if constexpr (Bits == 8) {
        const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + column));
        return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
    } else if constexpr (Bits == 12 || Bits == 14) {
        constexpr auto bits = Bits;
        const auto first = read_bits(row, column / 4 * bits, bits);
        const auto second = read_bits(row, (column / 4 + 1) * bits, bits);
        const auto mask = (1u << (bits - 4)) - 1;
        const auto low = load_u32(matrix.book.data() + (first & mask) * 4);
        const auto high = load_u32(matrix.book.data() + (second & mask) * 4);
        const auto bytes = _mm_set_epi32(0, 0, high, low);
        const auto magnitudes = _mm256_cvtepu8_epi32(bytes);
        const auto fields = _mm256_set_epi32(second, second, second, second, first, first, first, first);
        const auto shifts = _mm256_add_epi32(_mm256_set1_epi32(bits - 4), _mm256_set_epi32(3, 2, 1, 0, 3, 2, 1, 0));
        const auto sign = _mm256_and_si256(_mm256_srlv_epi32(fields, shifts), _mm256_set1_epi32(1));
        const auto multiplier = _mm256_sub_epi32(_mm256_set1_epi32(1), _mm256_slli_epi32(sign, 1));
        return _mm256_cvtepi32_ps(_mm256_sign_epi32(magnitudes, multiplier));
    } else if constexpr (Bits == 17) {
        const auto pair = [&](unsigned field) {
            std::uint16_t left, right;
            std::memcpy(&left, matrix.book.data() + (field & 255) * 2, 2);
            std::memcpy(&right, matrix.second_book.data() + (field >> 8) * 2, 2);
            return std::uint32_t(left) | (std::uint32_t(right) << 16);
        };
        const auto a = pair(read_bits(row, column / 4 * 17, 17));
        const auto b = pair(read_bits(row, (column / 4 + 1) * 17, 17));
        return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_set_epi32(0, 0, b, a)));
    } else if constexpr (Bits == 4) {
        const auto* block = row + column / 32 * matrix.block_stride;
        const auto lane = column % 32;
        const auto codes = load_u32(block + lane / 2);
        const auto lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const auto code = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(codes), _mm256_slli_epi32(lanes, 2)),
                                          _mm256_set1_epi32(15));
        const auto signed_code = _mm256_sub_epi32(_mm256_xor_si256(code, _mm256_set1_epi32(8)), _mm256_set1_epi32(8));
        const auto state_bits = read_bits(block, 128 + lane / 4 * 2, 4);
        const auto states = _mm256_srlv_epi32(_mm256_set1_epi32(state_bits), _mm256_set_epi32(2, 2, 2, 2, 0, 0, 0, 0));
        const auto base = _mm256_add_epi32(_mm256_slli_epi32(signed_code, 1), _mm256_and_si256(states, _mm256_set1_epi32(1)));
        const auto shift = _mm256_and_si256(_mm256_srli_epi32(states, 1), _mm256_set1_epi32(1));
        return _mm256_cvtepi32_ps(_mm256_sllv_epi32(base, shift));
    } else {
        alignas(32) float weights[8];
        expand_four(matrix, row, column, weights);
        expand_four(matrix, row, column + 4, weights + 4);
        return _mm256_load_ps(weights);
    }
}

[[gnu::target("avx2,fma")]]
inline __m256 expand_eight(const PackedMatrix& matrix, const std::uint8_t* row, std::size_t column) {
    switch (matrix.bits) {
    case 4: return expand_eight<4>(matrix, row, column);
    case 8: return expand_eight<8>(matrix, row, column);
    case 12: return expand_eight<12>(matrix, row, column);
    case 14: return expand_eight<14>(matrix, row, column);
    case 17: return expand_eight<17>(matrix, row, column);
    default: return expand_eight<0>(matrix, row, column);
    }
}

[[gnu::target("avx2,fma")]]
inline float packed_dot_avx2(const PackedMatrix& matrix, const std::uint8_t* row,
                             std::span<const float> input) {
    auto sum = _mm256_setzero_ps();
    const auto vector_end = input.size() & ~std::size_t(7);
    for (std::size_t column = 0; column < vector_end; column += 8) {
        sum = _mm256_fmadd_ps(_mm256_loadu_ps(input.data() + column), expand_eight(matrix, row, column), sum);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, sum);
    float total = packed_dot_scalar(matrix, row, input, vector_end);
    for (float lane : lanes) total += lane;
    return total;
}

// RDNA's narrow path accumulates four adjacent columns per lane over
// 128-column strides, then folds the four components and reduces the wave.
template<unsigned Bits>
[[gnu::target("avx2,fma")]]
inline float packed_dot_rdna32(const PackedMatrix& matrix, const std::uint8_t* row,
                               std::span<const float> input) {
    if (input.size() % 128) return packed_dot_avx2(matrix, row, input);
    if constexpr (Bits==14 || Bits==17) {
        if (matrix.simd_book) return expert_simd::dot<Bits,true>(row,matrix.simd_book,input.data(),int(input.size()));
    } else if constexpr (Bits==4) {
        if (matrix.block_stride==18) return expert_simd::dot<4,true>(row,nullptr,input.data(),int(input.size()));
    }
    std::array<float, 32> wave;
    // Process eight wave lanes together, consuming a complete SQ block.
    // Each accumulator preserves the shader's 128-column FMA stride.
    for (size_t lane = 0; lane < 32; lane += 8) {
        __m256 acc[4]{};
        for (size_t column = 4 * lane; column < input.size(); column += 128) {
            if constexpr (Bits == 4) {
                const auto* block = row + (column / 32) * matrix.block_stride;
                const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block));
                const auto mask = _mm_set1_epi8(15);
                const auto low = _mm_and_si128(bytes,mask), high = _mm_and_si128(_mm_srli_epi16(bytes,4),mask);
                const auto codes = _mm256_set_m128i(_mm_unpackhi_epi8(low,high), _mm_unpacklo_epi8(low,high));
                const auto signed_codes = _mm256_sub_epi8(_mm256_xor_si256(codes,_mm256_set1_epi8(8)), _mm256_set1_epi8(8));
                const auto fields = _mm256_set1_epi32(block[16] | unsigned(block[17])<<8);
                const auto states = _mm256_shuffle_epi8(_mm256_srlv_epi32(fields,
                    _mm256_setr_epi32(0,2,4,6,8,10,12,14)),
                    _mm256_setr_epi32(0,0x04040404,0x08080808,0x0c0c0c0c,0,0x04040404,0x08080808,0x0c0c0c0c));
                const auto twice = _mm256_add_epi8(signed_codes,signed_codes);
                const auto base = _mm256_add_epi8(twice,_mm256_and_si256(states,_mm256_set1_epi8(1)));
                const auto q = _mm256_add_epi8(base,_mm256_and_si256(base,_mm256_cmpeq_epi8(
                    _mm256_and_si256(states,_mm256_set1_epi8(2)),_mm256_set1_epi8(2))));
                const auto left = _mm256_castsi256_si128(q), right = _mm256_extracti128_si256(q,1);
                const __m128i parts[]{left,_mm_srli_si128(left,8),right,_mm_srli_si128(right,8)};
                for (int i=0;i<4;++i)
                    acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(input.data()+column+i*8),
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(parts[i])),acc[i]);
            } else if constexpr (Bits == 17) {
                const auto* p = row + column/32 * 17;
                for (int i=0; i<4; ++i) {
                    const auto* start = p + 4*i;
                    const auto word = (std::uint64_t(load_u32(start)) | (std::uint64_t(start[4]) << 32)) >> (2*i);
                    const auto decode = [&](unsigned field) {
                        std::uint16_t a, b;
                        std::memcpy(&a,matrix.book.data()+2*(field&255),2);
                        std::memcpy(&b,matrix.second_book.data()+2*((field>>8)&511),2);
                        return unsigned(a) | (unsigned(b)<<16);
                    };
                    const auto bytes = _mm_setr_epi32(decode(word),decode(word>>17),0,0);
                    acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(input.data()+column+i*8),
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)),acc[i]);
                }
            } else {
                for (int i=0;i<4;++i)
                    acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(input.data()+column+i*8),
                        expand_eight<Bits>(matrix,row,column+i*8),acc[i]);
            }
        }
        for (int i=0;i<4;++i) {
            alignas(32) float v[8];
            _mm256_store_ps(v,acc[i]);
            wave[lane+2*i] = (v[0]+v[2])+(v[1]+v[3]);
            wave[lane+2*i+1] = (v[4]+v[6])+(v[5]+v[7]);
        }
    }
    for (size_t width = 1; width < wave.size(); width *= 2)
        for (size_t lane = 0; lane < wave.size(); lane += 2 * width)
            wave[lane] += wave[lane + width];
    return wave[0];
}
#endif

inline std::span<const float> rotate(const PackedMatrix& matrix, std::span<const float> input,
                                     std::span<float> scratch) {
    if (!matrix.signs.empty()) {
#ifdef SHIFTER_CPU_DECODE_AVX2
        if (accelerated() && input.size()%512==0) {
            std::copy(input.begin(),input.end(),scratch.begin());
            expert_simd::rotate<true>(scratch.data(),int(input.size()),matrix.signs.data());
            return scratch.first(input.size());
        }
#endif
        for (std::size_t i = 0; i < input.size(); ++i)
            scratch[i] = matrix.signs[i] == 255 ? -input[i] : input[i];
        for (std::size_t block = 0; block < input.size(); block += 512) {
            for (unsigned distance = 1; distance < 512; distance <<= 1) {
                for (unsigned i = 0; i < 512; i += 2 * distance) {
                    for (unsigned j = 0; j < distance; ++j) {
                        auto& a = scratch[block + i + j];
                        auto& b = scratch[block + i + j + distance];
                        const auto left = a;
                        a = left + b;
                        b = left - b;
                    }
                }
            }
            for (unsigned i = 0; i < 512; ++i)
                scratch[block + i] = round_bf16(scratch[block + i] * 0.04419417382415922f);
        }
        input = scratch.first(input.size());
    }

    return input;
}

inline void project_rows(const PackedMatrix& matrix, std::span<const float> input,
                         std::span<float> output, std::size_t first, bool rdna_order) {
    auto dot = [](const PackedMatrix& bank, const std::uint8_t* row, std::span<const float> values) {
        return packed_dot_scalar(bank, row, values);
    };
    using Dot = float (*)(const PackedMatrix&, const std::uint8_t*, std::span<const float>);
    Dot compute = dot;
#ifdef SHIFTER_CPU_DECODE_AVX2
    if (accelerated()) {
        if (!rdna_order) compute = packed_dot_avx2;
        else switch (matrix.bits) {
        case 4: compute = packed_dot_rdna32<4>; break;
        case 8: compute = packed_dot_rdna32<8>; break;
        case 12: compute = packed_dot_rdna32<12>; break;
        case 14: compute = packed_dot_rdna32<14>; break;
        case 17: compute = packed_dot_rdna32<17>; break;
        default: compute = packed_dot_rdna32<0>; break;
        }
    }
#else
    (void)rdna_order;
#endif
    for (std::size_t row = 0; row < output.size(); ++row)
        output[row] = compute(matrix, matrix.weights.data() + (row + first) * matrix.row_stride, input) *
                      bf16(read_bits(matrix.scales.data() + (row + first) * matrix.scale_stride, 0, 16));
}


inline void project(const PackedMatrix& matrix, std::span<const float> input,
                    std::span<float> output, std::span<float> scratch, bool rdna_order = false) {
    project_rows(matrix, rotate(matrix, input, scratch), output, 0, rdna_order);
}

inline int dot_i8_scalar(std::span<const std::int8_t, 256> query,
                         std::span<const std::int8_t, 256> key) {
    int sum = 0;
    for (std::size_t i = 0; i < query.size(); ++i) sum += int(query[i]) * int(key[i]);
    return sum;
}

inline void accumulate_i8_scalar(float* output, const std::int8_t* code, float old, float weight, float scale) {
    for (std::size_t i = 0; i < 256; ++i)
        output[i] = std::fma(weight * float(code[i]), scale, output[i] * old);
}

#ifdef SHIFTER_CPU_DECODE_AVX2
[[gnu::target("avx2")]]
inline int dot_i8_avx2(std::span<const std::int8_t, 256> query,
                       std::span<const std::int8_t, 256> key) {
    auto sum = _mm256_setzero_si256();
    for (std::size_t i = 0; i < query.size(); i += 16) {
        const auto q = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(query.data() + i)));
        const auto k = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(key.data() + i)));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(q, k));
    }
    alignas(32) int lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
    int total = 0;
    for (int lane : lanes) total += lane;
    return total;
}

[[gnu::target("avx2,fma")]]
inline void accumulate_i8_avx2(float* output, const std::int8_t* code, float old, float weight, float scale) {
    const auto previous = _mm256_set1_ps(old);
    const auto exponent = _mm256_set1_ps(weight);
    const auto value_scale = _mm256_set1_ps(scale);
    for (std::size_t i = 0; i < 256; i += 8) {
        const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i));
        const auto values = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
        const auto partial = _mm256_mul_ps(previous, _mm256_loadu_ps(output + i));
        const auto updated = _mm256_fmadd_ps(_mm256_mul_ps(exponent, values), value_scale, partial);
        _mm256_storeu_ps(output + i, updated);
    }
}
#endif
} // namespace detail

struct RoutedExpert {
    PackedMatrix gate, up, down;
};

// The caller supplies the selected input row and places the unweighted result in its route slot.
// Each backend applies its router weights and shared expert at the existing join.
inline void expert_a16(const RoutedExpert& expert, std::span<const float> input,
                       std::span<float> output, std::span<float> scratch, bool rdna_order = false,
                       std::span<const float> silu = {}) {
    expert.gate.validate();
    expert.up.validate();
    expert.down.validate();
    const auto width = expert.gate.rows;
    const auto rotation = std::max(input.size(), width);
    if (input.size() != expert.gate.columns || input.size() != expert.up.columns ||
        width != expert.up.rows || width != expert.down.columns || output.size() != expert.down.rows ||
        rotation > scratch.size() || width > (scratch.size() - rotation) / 2)
        throw std::invalid_argument("invalid CPU expert row or workspace");
    auto gate = scratch.first(width);
    auto up = scratch.subspan(width, width);
    auto rotated = scratch.subspan(2 * width, rotation);
    detail::project(expert.gate, input, gate, rotated, rdna_order);
    detail::project(expert.up, input, up, rotated, rdna_order);
    for (std::size_t i = 0; i < width; ++i) {
        const auto g = round_bf16(gate[i]);
        const auto activated = silu.empty() ? round_bf16(g / (1.0f + std::exp(-g)))
                                           : silu[std::bit_cast<std::uint32_t>(g) >> 16];
        gate[i] = round_bf16(activated * round_bf16(up[i]));
    }
    detail::project(expert.down, gate, output, rotated, rdna_order);
    for (auto& value : output) value = round_bf16(value);
}

// Per query/head, in the value basis of the primary's attention kernel.
// A worker never applies the output gate or the primary's output projection.
struct AttentionPartial {
    float maximum = -std::numeric_limits<float>::infinity();
    float sum = 0;
    std::array<float, 256> values{};

    void merge(const AttentionPartial& other) {
        if (!other.sum) return;
        if (!sum) {
            *this = other;
            return;
        }
        const auto next = std::max(maximum, other.maximum);
        const auto own_scale = std::exp(maximum - next);
        const auto other_scale = std::exp(other.maximum - next);
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = std::fma(other_scale, other.values[i], own_scale * values[i]);
        sum = std::fma(other_scale, other.sum, own_scale * sum);
        maximum = next;
    }

    void normalize(std::span<float, 256> output) const {
        for (std::size_t i = 0; i < values.size(); ++i)
            output[i] = sum ? values[i] / sum : 0.0f;
    }
};

struct ProtectedQuery {
    std::array<std::int8_t, 256> code;
    float scale, correction;
    std::size_t outlier;
};

inline void rotate_h256(std::span<float, 256> values) {
    for (unsigned distance = 1; distance < values.size(); distance <<= 1) {
        for (unsigned i = 0; i < values.size(); i += 2 * distance) {
            for (unsigned j = 0; j < distance; ++j) {
                auto& a = values[i + j];
                auto& b = values[i + j + distance];
                const auto left = a;
                a = left + b;
                b = left - b;
            }
        }
    }
    for (auto& value : values) value *= 0.0625f;
}

inline ProtectedQuery prepare_protected_query(std::span<const float, 256> input) {
    std::array<float, 256> rotated;
    std::transform(input.begin(), input.end(), rotated.begin(), round_bf16);
    rotate_h256(rotated);
    // The wave32 kernel breaks equal-absolute-value ties in lane-major order.
    std::size_t outlier = 0;
    for (unsigned lane = 0; lane < 32; ++lane)
        for (unsigned component = 0; component < 8; ++component) {
            const auto column = lane + component * 32;
            if (std::abs(rotated[column]) > std::abs(rotated[outlier])) outlier = column;
        }
    float maximum = 0;
    for (std::size_t i = 0; i < rotated.size(); ++i)
        if (i != outlier) maximum = std::max(maximum, std::abs(rotated[i]));
    ProtectedQuery query{{}, maximum / 127.0f, 0, outlier};
    if (query.scale > 0)
        for (std::size_t i = 0; i < rotated.size(); ++i)
            query.code[i] = int(std::clamp(std::nearbyint(rotated[i] / query.scale), -127.0f, 127.0f));
    query.correction = rotated[outlier] - query.code[outlier] * query.scale;
    return query;
}

struct ProtectedKv {
    std::array<std::int8_t, 256> key, value;
    std::uint16_t key_scale, value_scale;
};
static_assert(sizeof(ProtectedKv) == 516);

// Operates on the primary-selected positions after the caller maps them to host records.
// The frontier includes the latest permitted token for this query row.
struct SelectedKv {
    std::uint32_t position;
    const ProtectedKv* record;
};

inline AttentionPartial qsa_protected(const ProtectedQuery& query, std::span<const SelectedKv> selected,
                                       std::uint32_t frontier) {
    if (query.outlier >= query.code.size()) throw std::invalid_argument("invalid QSA outlier column");
    auto dot = detail::dot_i8_scalar;
    auto accumulate = detail::accumulate_i8_scalar;
#ifdef SHIFTER_CPU_DECODE_AVX2
    if (accelerated()) {
        dot = detail::dot_i8_avx2;
        accumulate = detail::accumulate_i8_avx2;
    }
#endif
    AttentionPartial result;
    for (const auto& entry : selected) {
        if (entry.position > frontier) continue;
        if (!entry.record) throw std::invalid_argument("missing selected host KV record");
        const auto& kv = *entry.record;
        const auto score = std::fma(query.correction, float(kv.key[query.outlier]),
                                    query.scale * dot(query.code, kv.key)) * fp16(kv.key_scale) * 0.0625f;
        const auto next = std::max(result.maximum, score);
        const auto old = std::exp(result.maximum - next);
        const auto weight = std::exp(score - next);
        accumulate(result.values.data(), kv.value.data(), old, weight, fp16(kv.value_scale));
        result.sum = std::fma(result.sum, old, weight);
        result.maximum = next;
    }
    return result;
}

// CUDA's FP8 QSA pages keep the key and value planes separate, with E4M3 bytes
// in the unrotated attention basis. The primary resolves slot, page and head.
struct SelectedFp8Kv {
    std::uint32_t position;
    std::span<const std::uint8_t, 256> key, value;
};

namespace detail {

inline float dot_fp8_scalar(const float* query, const std::uint8_t* key, const float* table) {
    float dot = 0;
    for (std::size_t i = 0; i < 256; ++i) dot = std::fma(query[i], table[key[i]], dot);
    return dot;
}

inline void accumulate_fp8_scalar(float* output, const std::uint8_t* value,
                                  const float* table, float old, float weight) {
    for (std::size_t i = 0; i < 256; ++i)
        output[i] = std::fma(weight, table[value[i]], output[i] * old);
}

#ifdef SHIFTER_CPU_DECODE_AVX2
[[gnu::target("avx2,fma")]]
inline __m256 decode_fp8_eight(const std::uint8_t* codes, const float* table) {
    const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes));
    return _mm256_i32gather_ps(table, _mm256_cvtepu8_epi32(bytes), sizeof(float));
}

[[gnu::target("avx2,fma")]]
inline float dot_fp8_avx2(const float* query, const std::uint8_t* key, const float* table) {
    auto sum = _mm256_setzero_ps();
    for (std::size_t i = 0; i < 256; i += 8)
        sum = _mm256_fmadd_ps(_mm256_loadu_ps(query + i), decode_fp8_eight(key + i, table), sum);
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, sum);
    float total = 0;
    for (float lane : lanes) total += lane;
    return total;
}

[[gnu::target("avx2,fma")]]
inline void accumulate_fp8_avx2(float* output, const std::uint8_t* value,
                                const float* table, float old, float weight) {
    const auto previous = _mm256_set1_ps(old);
    const auto exponent = _mm256_set1_ps(weight);
    for (std::size_t i = 0; i < 256; i += 8) {
        const auto partial = _mm256_mul_ps(previous, _mm256_loadu_ps(output + i));
        _mm256_storeu_ps(output + i, _mm256_fmadd_ps(exponent, decode_fp8_eight(value + i, table), partial));
    }
}
#endif
} // namespace detail

inline AttentionPartial qsa_fp8(std::span<const float, 256> query,
                                std::span<const SelectedFp8Kv> selected, std::uint32_t frontier, float scale) {
    static constexpr auto e4m3 = [] {
        std::array<float, 256> values{};
        for (unsigned i = 0; i < values.size(); ++i) {
            const auto exponent = (i >> 3) & 15;
            const auto fraction = i & 7;
            const auto value = exponent == 0 ? fraction * 0.001953125f :
                std::bit_cast<float>(((exponent + 120) << 23) | (fraction << 20));
            values[i] = (i & 127) == 127 ? std::numeric_limits<float>::quiet_NaN() : (i & 128 ? -value : value);
        }
        return values;
    }();
    auto dot = detail::dot_fp8_scalar;
    auto accumulate = detail::accumulate_fp8_scalar;
#ifdef SHIFTER_CPU_DECODE_AVX2
    if (accelerated()) {
        dot = detail::dot_fp8_avx2;
        accumulate = detail::accumulate_fp8_avx2;
    }
#endif
    AttentionPartial result;
    for (const auto& kv : selected) {
        if (kv.position > frontier) continue;
        const auto score = dot(query.data(), kv.key.data(), e4m3.data()) * scale;
        const auto next = std::max(result.maximum, score);
        const auto old = std::exp(result.maximum - next);
        const auto weight = std::exp(score - next);
        accumulate(result.values.data(), kv.value.data(), e4m3.data(), old, weight);
        result.sum = std::fma(result.sum, old, weight);
        result.maximum = next;
    }
    return result;
}

} // namespace shifter_native::cpu_decode

#undef SHIFTER_CPU_DECODE_AVX2
