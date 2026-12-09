#include "shifter_quant/cuda/packed_a16_sliced.cuh"
#include "shifter_quant/cuda/packed_a8_tma.cuh"
#include "shifter/kernels/cuda/common/host/launch.h"
#include "shifter_quant/cuda/linear_output.cuh"
#include "shifter/kernels/cuda/linear/pquant/packed_moe_decode.h"

#include "shifter/kernels/cuda/linear/pquant/packed_codes.cuh"
#include "shifter/kernels/cuda/common/numeric/hadamard.cuh"
#include "shifter/kernels/cuda/linear/pquant/channel_quant.cuh"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/pdl.cuh"

#include "shifter/kernels/cuda/linear/pquant/packed_hyperconnection.h"
#include "shifter/kernels/cuda/common/cuda/reduce.cuh"
#include "shifter/kernels/cuda/common/cuda/mma.cuh"

#include <cuda_bf16.h>
#include <algorithm>

namespace shifter_native::ops {
namespace {

using packed::packed_code;
using packed::packed_octet;

__global__ void repack_plane(std::uint8_t* bytes, int row_bytes, int tile_bytes) {
    constexpr int Interleave = 16;
    extern __shared__ std::uint8_t panel[];
    const int count = Interleave * row_bytes;
    auto* base = bytes + std::int64_t(blockIdx.x) * count;
    for (int i = threadIdx.x; i < count; i += blockDim.x) panel[i] = base[i];
    __syncthreads();
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int section = i / tile_bytes;
        base[i] = panel[(section % Interleave) * row_bytes + (section / Interleave) * tile_bytes + i % tile_bytes];
    }
}

template<PackedRowEncoding Encoding, bool Rotated>
__global__ void materialize_rows(PackedRows bank, int width, int first, int count,
                                  __nv_bfloat16* output, const int* experts, int rows_per_expert) {
    constexpr int block_width = 512;
    constexpr int warp_size = 32;
    const int tile_count = (width + block_width - 1) / block_width;
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / warp_size;
    const int tile_row = tile / tile_count;
    if (tile_row >= count) return;
    const int row = experts
        ? experts[tile_row / rows_per_expert] * rows_per_expert + tile_row % rows_per_expert
        : first + tile_row;
    const int lane = threadIdx.x % warp_size;
    const int start = (tile % tile_count) * block_width + lane;
    const float scale = __bfloat162float(static_cast<const __nv_bfloat16*>(bank.scales)[row]);
    float values[block_width / warp_size];
    #pragma unroll
    for (int i = 0; i < block_width / warp_size; ++i) {
        const int col = start + i * warp_size;
        values[i] = col < width ? float(packed_code<Encoding>(bank, row, col, width)) * scale : 0.0f;
    }
    if constexpr (Rotated) {
        #pragma unroll
        for (int step = 1; step < warp_size; step *= 2) {
            #pragma unroll
            for (auto& value : values) {
                const float other = __shfl_xor_sync(0xffffffffu, value, step);
                value = (lane & step) ? other - value : value + other;
            }
        }
        #pragma unroll
        for (int step = 1; step < block_width / warp_size; step *= 2) {
            #pragma unroll
            for (int i = 0; i < block_width / warp_size; ++i) {
                if ((i & step) == 0) {
                    const float low = values[i], high = values[i + step];
                    values[i] = low + high;
                    values[i + step] = low - high;
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < block_width / warp_size; ++i) {
        const int col = start + i * warp_size;
        if (col >= width) continue;
        float value = values[i];
        if constexpr (Rotated) value = (value * 0.04419417382415922f) * float(bank.signs[col]);
        output[std::int64_t(tile_row) * width + col] = __float2bfloat16_rn(value);
    }
}

template<PackedRowEncoding Encoding, bool Rotated>
__device__ __forceinline__ void bf16_weight_octets(PackedRows bank, int width, int row,
                                                  int col, float scale, uint4 (&result)[2]) {
    const int lane = threadIdx.x % 32;
    float values[2][8];
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        int decoded[8] = {};
        const int start = col + half * 256;
        if (start < width) packed_octet<Encoding>(bank, row, start, width, decoded);
        #pragma unroll
        for (int i = 0; i < 8; ++i) values[half][i] = float(decoded[i]) * scale;

        if constexpr (Rotated) {
            #pragma unroll
            for (int step = 1; step < 8; step *= 2) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if ((i & step) == 0) {
                        const float low = values[half][i], high = values[half][i + step];
                        values[half][i] = low + high;
                        values[half][i + step] = low - high;
                    }
                }
            }
            #pragma unroll
            for (int step = 1; step < 32; step *= 2) {
                #pragma unroll
                for (auto& v : values[half]) {
                    const float other = __shfl_xor_sync(0xffffffffu, v, step);
                    v = (lane & step) ? other - v : v + other;
                }
            }
        }
    }
    if constexpr (Rotated) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float low = values[0][i], high = values[1][i];
            values[0][i] = low + high;
            values[1][i] = low - high;
        }
    }
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int start = col + half * 256;
        auto& packed = result[half];
        if (start >= width) continue;
        auto* lanes = reinterpret_cast<std::uint16_t*>(&packed);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = values[half][i];
            if constexpr (Rotated) v = (v * 0.04419417382415922f) * float(bank.signs[start + i]);
            lanes[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
        }
    }
}

template<PackedRowEncoding Encoding, bool Rotated>
__global__ void materialize_octets(PackedRows bank, int width, int first, int count,
                                    __nv_bfloat16* output, const int* experts, int rows_per_expert) {
    constexpr int block_width = 512;
    const int lane = threadIdx.x % 32;
    const int tile_count = (width + block_width - 1) / block_width;
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int tile_row = tile / tile_count;
    if (tile_row >= count) return;
    const int row = experts
        ? experts[tile_row / rows_per_expert] * rows_per_expert + tile_row % rows_per_expert
        : first + tile_row;
    const int col = (tile % tile_count) * block_width + lane * 8;
    const float scale = __bfloat162float(static_cast<const __nv_bfloat16*>(bank.scales)[row]);

    uint4 values[2];
    bf16_weight_octets<Encoding, Rotated>(bank, width, row, col, scale, values);
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int start = col + half * 256;
        if (start < width) *reinterpret_cast<uint4*>(output + std::int64_t(tile_row) * width + start) = values[half];
    }
}

__device__ void narrow_sq8_h512(PackedRows bank, int width, int row, int col, float scale,
                                uint4 (&result)[2]) {
    // A finite, normal BF16 scale times any sum of 512 signed bytes fits
    // exactly in FP32 at ordinary exponents. Move the scale after the integer
    // butterfly and transform the two halves with one shuffle per pair.
    if (!(fabsf(scale) >= 0x1p-110f && fabsf(scale) <= 0x1p110f)) {
        bf16_weight_octets<PackedRowEncoding::SQ8, true>(bank, width, row, col, scale, result);
        return;
    }
    const int lane = threadIdx.x % 32;
    int lo[8], hi[8];
    packed_octet<PackedRowEncoding::SQ8>(bank, row, col, width, lo);
    packed_octet<PackedRowEncoding::SQ8>(bank, row, col + 256, width, hi);
    unsigned pair[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        pair[i] = unsigned(std::uint16_t(lo[i])) | (unsigned(std::uint16_t(hi[i])) << 16);
    #pragma unroll
    for (int step = 1; step < 8; step *= 2) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((i & step) == 0) {
                const unsigned a = pair[i], b = pair[i + step];
                pair[i] = __vadd2(a, b);
                pair[i + step] = __vsub2(a, b);
            }
        }
    }
    #pragma unroll
    for (int step = 1; step < 16; step *= 2) {
        #pragma unroll
        for (auto& v : pair) {
            const auto other = __shfl_xor_sync(0xffffffffu, v, step);
            v = (lane & step) ? __vsub2(other, v) : __vadd2(v, other);
        }
    }
    // Widen before the two final stages so even the extreme INT8 codes fit.
    auto* low = reinterpret_cast<std::uint16_t*>(&result[0]);
    auto* high = reinterpret_cast<std::uint16_t*>(&result[1]);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned v = pair[i], other = __shfl_xor_sync(0xffffffffu, v, 16);
        const auto combine = [&](int a, int b) { return lane & 16 ? b - a : a + b; };
        const int a = combine(std::int16_t(v), std::int16_t(other));
        const int b = combine(std::int16_t(v >> 16), std::int16_t(other >> 16));
        constexpr float norm = 0.04419417382415922f;
        low[i] = __bfloat16_as_ushort(__float2bfloat16_rn(
            ((float(a + b) * scale) * norm) * float(bank.signs[col + i])));
        high[i] = __bfloat16_as_ushort(__float2bfloat16_rn(
            ((float(a - b) * scale) * norm) * float(bank.signs[col + i + 256])));
    }
}

// Round reconstructed weights inside the CTA and reuse each loaded fragment
// across activation tiles. Keep the split reduction in FP32 until the output.
template<int Slice, int Warps, bool Rotated, int TokenTiles>
__global__ void packed_sq8_narrow_mma(PackedRows bank, const __nv_bfloat16* input,
                                     int width, int rows, int columns, int first,
                                     float* partial, __nv_bfloat16* output) {
#if __CUDA_ARCH__ >= 800
    constexpr int Rows = 16, TileColumns = 8, Columns = TileColumns * TokenTiles;
    using B = __nv_bfloat16;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row_base = blockIdx.x * Rows;
    const int k_base = blockIdx.y * Slice;
    __shared__ __align__(16) B weights[Rows][Slice + 8];
    __shared__ float sums[Warps][Rows][Columns];
    for (int r = warp; r < Rows; r += Warps) {
        const int row = first + row_base + r;
        const float scale = __bfloat162float(static_cast<const B*>(bank.scales)[row]);
        uint4 values[2];
        if constexpr (Rotated)
            narrow_sq8_h512(bank, width, row, k_base + lane * 8, scale, values);
        else
            bf16_weight_octets<PackedRowEncoding::SQ8, false>(
                bank, width, row, k_base + lane * 8, scale, values);
        *reinterpret_cast<uint4*>(&weights[r][lane * 8]) = values[0];
        if constexpr (Slice == 512)
            *reinterpret_cast<uint4*>(&weights[r][256 + lane * 8]) = values[1];
    }
    __syncthreads();
    const int row = lane / 4, pair = 2 * (lane % 4);
    constexpr int WarpSlice = Slice / Warps;
    const auto load = [](const B* x) { return *reinterpret_cast<const unsigned*>(x); };
    float acc[TokenTiles][4]{};
    for (int k = warp * WarpSlice; k < (warp + 1) * WarpSlice; k += 16) {
        const auto* a = &weights[row][k + pair];
        const auto* a8 = &weights[row + 8][k + pair];
        const unsigned a0 = load(a), a1 = load(a8), a2 = load(a + 8), a3 = load(a8 + 8);
        #pragma unroll
        for (int t = 0; t < TokenTiles; ++t) {
            unsigned b0 = 0, b1 = 0;
            const int token = t * TileColumns + row;
            if (token < columns) {
                const auto* b = input + std::int64_t(token) * width + k_base + k + pair;
                b0 = load(b);
                b1 = load(b + 8);
            }
            common::mma_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, b0, b1);
        }
    }
    #pragma unroll
    for (int t = 0; t < TokenTiles; ++t) {
        const int col = t * TileColumns + pair;
        sums[warp][row][col] = acc[t][0];
        sums[warp][row][col + 1] = acc[t][1];
        sums[warp][row + 8][col] = acc[t][2];
        sums[warp][row + 8][col + 1] = acc[t][3];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < Rows * Columns; i += Warps * 32) {
        const int col = i % Columns, r = i / Columns;
        if (col < columns) {
            float sum = 0.f;
            #pragma unroll
            for (int w = 0; w < Warps; ++w) sum += sums[w][r][col];
            if constexpr (Slice == 256)
                output[col * rows + row_base + r] = __float2bfloat16_rn(sum);
            else
                partial[(std::int64_t(blockIdx.y) * columns + col) * rows + row_base + r] = sum;
        }
    }
#endif
}

__global__ void merge_packed_sq8_narrow(const float* partial, __nv_bfloat16* output, int size, int splits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    float sum = 0.f;
    for (int split = 0; split < splits; ++split) sum += partial[std::int64_t(split) * size + i];
    output[i] = __float2bfloat16_rn(sum);
}

// Compute with the same rounded, inverse-rotated BF16 weights as the
// materialize-plus-GEMM path, keeping the expanded values in registers.
template<PackedRowEncoding Encoding, int Width, bool Rotated>
__global__ void packed_routed_bf16(PackedRows bank, const __nv_bfloat16* activation,
                                   const int* experts, int runtime_width, int rows, int count, int paths,
                                   __nv_bfloat16* output) {
    constexpr int warps = 4;
    const int width = Width ? Width : runtime_width;
    const int dot = blockIdx.x * warps + threadIdx.x / 32;
    const int route = dot / rows, row = dot % rows;
    if (route >= count) return;
    const int weight_row = resolve_packed_expert(bank, experts[route]) * rows + row;
    const int lane = threadIdx.x % 32;
    const auto* x = activation + std::int64_t(route / paths) * width;
    const float scale = __bfloat162float(static_cast<const __nv_bfloat16*>(bank.scales)[weight_row]);
    float acc[4]{};
    #pragma unroll
    for (int base = 0; base < width; base += 512) {
        const int col = base + lane * 8;
        uint4 weights[2];
        bf16_weight_octets<Encoding, Rotated>(bank, width, weight_row, col, scale, weights);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 input = *reinterpret_cast<const uint4*>(x + col + half * 256);
            const auto* a = reinterpret_cast<const __nv_bfloat16*>(&input);
            const auto* w = reinterpret_cast<const __nv_bfloat16*>(&weights[half]);
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[i % 4] = fmaf(__bfloat162float(a[i]), __bfloat162float(w[i]), acc[i % 4]);
        }
    }
    float sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    #pragma unroll
    for (int step = 16; step; step /= 2) sum += __shfl_down_sync(0xffffffffu, sum, step);
    if (!lane) output[dot] = __float2bfloat16_rn(sum);
}

template<PackedRowEncoding Encoding>
void launch(PackedRows bank, int width, int first, int count, void* output, cudaStream_t stream,
            const int* experts, int rows_per_expert) {
    constexpr int threads = 128;
    const int tiles = ((width + 511) / 512) * count;
    const int blocks = (tiles + threads / 32 - 1) / (threads / 32);
    if (width % 8 == 0 && reinterpret_cast<std::uintptr_t>(output) % alignof(uint4) == 0) {
        if (bank.signs)
            materialize_octets<Encoding, true><<<blocks, threads, 0, stream>>>(
                bank, width, first, count, static_cast<__nv_bfloat16*>(output), experts, rows_per_expert);
        else
            materialize_octets<Encoding, false><<<blocks, threads, 0, stream>>>(
                bank, width, first, count, static_cast<__nv_bfloat16*>(output), experts, rows_per_expert);
        return;
    }
    if (bank.signs) {
        materialize_rows<Encoding, true><<<blocks, threads, 0, stream>>>(
            bank, width, first, count, static_cast<__nv_bfloat16*>(output), experts, rows_per_expert);
    } else {
        materialize_rows<Encoding, false><<<blocks, threads, 0, stream>>>(
            bank, width, first, count, static_cast<__nv_bfloat16*>(output), experts, rows_per_expert);
    }
}

template<PackedA16Preparation Mode, bool Batched = false>
__global__ void prepare_a16(const __nv_bfloat16* input, const std::int8_t* signs, float* output,
                            int width, int columns, const std::int8_t* tail_signs,
                            int tail_start, bool broadcast) {
    if constexpr (Mode != PackedA16Preparation::Serial) {
        if (!threadIdx.x) pdl::trigger_dependents();
    }
    if constexpr (Mode == PackedA16Preparation::Dependent) pdl::wait_for_dependencies();
    if constexpr (Batched) {
        input += blockIdx.z * (broadcast ? 1 : columns) * width;
        output += blockIdx.z * columns * width;
    }
    const int row = blockIdx.y;
    if (row >= tail_start) signs = tail_signs;
    const auto input_offset = broadcast ? 0 : std::int64_t(row) * width;
    const int lane = threadIdx.x & 31;
    const int start = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 512;
    if (row >= columns || start >= width) return;
    float v[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int col = start + lane + 32 * i;
        v[i] = col < width ? __bfloat162float(input[input_offset + col]) : 0.f;
        if (signs) v[i] *= float(signs[col]);
    }
    if (signs) {
        #pragma unroll
        for (int stride = 1; stride < 32; stride *= 2) {
            #pragma unroll
            for (auto& x : v) {
                const float other = __shfl_xor_sync(0xffffffffu, x, stride);
                x = lane & stride ? other - x : x + other;
            }
        }
        #pragma unroll
        for (int stride = 1; stride < 16; stride *= 2) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if ((i & stride) == 0) {
                    const float lo = v[i], hi = v[i + stride];
                    v[i] = lo + hi;
                    v[i + stride] = lo - hi;
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int col = start + lane + 32 * i;
        if (col < width) output[std::int64_t(row) * width + col] = signs ? v[i] * 0.04419417382415922f : v[i];
    }
    // The dot also reads router outputs. Finish after the router publishes them.
    if constexpr (Mode == PackedA16Preparation::Independent) pdl::wait_for_dependencies();
}

// SQ6 packs eight base codes in six bytes. An aligned octet needs one
// group-state byte and three 16-bit loads, shared across the two quartets.
__device__ __forceinline__ void sq6_row_octet(
    PackedRows bank, std::int64_t row, int col, int width, int (&values)[8]) {
    const auto offset = (row * width + col) * 3 / 4;
    const auto* fields = reinterpret_cast<const std::uint16_t*>(bank.codes + offset);
    const unsigned middle = fields[1];
    const unsigned lo = unsigned(fields[0]) | (middle << 16);
    const unsigned hi = (middle >> 8) | (unsigned(fields[2]) << 8);
    const unsigned states = bank.groups[row * (width / 16) + col / 16] >> (col % 16 / 2);
    const auto decode = [](unsigned field, int shift, unsigned state) {
        const int base = (int((field >> shift) & 63u) ^ 32) - 32;
        return (base * 2 + int(state & 1)) * (1 << (state >> 1));
    };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        values[i] = decode(lo, 6 * i, states & 3);
        values[i + 4] = decode(hi, 6 * i, (states >> 2) & 3);
    }
}

__device__ __forceinline__ void accumulate_octet(const int (&values)[8], const float2 (&x)[4],
                                                  float& even, float& odd) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
#if __CUDA_ARCH__ >= 1000
        const auto value = __ffma2_rn(make_float2(float(values[2 * i]), float(values[2 * i + 1])),
                                     x[i], make_float2(even, odd));
        even = value.x;
        odd = value.y;
#else
        even = fmaf(float(values[2 * i]), x[i].x, even);
        odd = fmaf(float(values[2 * i + 1]), x[i].y, odd);
#endif
    }
}

template<PackedRowEncoding Encoding, bool PlainBf16 = false, int RowWarps = 1,
         bool AlignedSq6 = false>
__device__ float dot_row(PackedRows bank, const void* input, int width, std::int64_t row) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int start = (lane + (RowWarps == 1 ? 0 : warp * 32)) * 8;
    float even = 0, odd = 0;
    for (int k = start; k < width; k += RowWarps * 256) {
        int values[8];
        if constexpr (AlignedSq6)
            sq6_row_octet(bank, row, k, width, values);
        else
            packed_octet<Encoding>(bank, row, k, width, values);
        float2 x[4];
        if constexpr (PlainBf16) {
            const auto* values = static_cast<const __nv_bfloat162*>(input) + k / 2;
            #pragma unroll
            for (int i = 0; i < 4; ++i) x[i] = __bfloat1622float2(values[i]);
        } else {
            const auto* values = static_cast<const float2*>(input) + k / 2;
            #pragma unroll
            for (int i = 0; i < 4; ++i) x[i] = values[i];
        }
        accumulate_octet(values, x, even, odd);
    }
    even += odd;
    #pragma unroll
    for (int stride = 16; stride; stride /= 2) even += __shfl_down_sync(0xffffffffu, even, stride);
    if constexpr (RowWarps > 1) {
        __shared__ float partial[RowWarps];
        if (lane == 0) partial[warp] = even;
        __syncthreads();
        if (threadIdx.x == 0) {
            even = 0.f;
            #pragma unroll
            for (int i = 0; i < RowWarps; ++i) even += partial[i];
        }
    }
    const auto scale = __bfloat162float(static_cast<const __nv_bfloat16*>(bank.scales)[row]);
    return even * scale;
}

__device__ float round_bf16(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

constexpr int kHcWidth = 2048, kHcStreams = 4, kHcRank = 256, kHcThreads = 256;

__device__ float hc_weighted_value(float gate, __nv_bfloat16 normalized) {
    const float rounded_gate = round_bf16(gate);
    const float factor = round_bf16(1.f / (1.f + expf(-rounded_gate)));
    return round_bf16(factor * __bfloat162float(normalized));
}

template<int Tokens, int Rows>
__device__ __forceinline__ void hc_row_tile_dot(
    PackedRows bank, const float* input, int row, float (&results)[Rows][Tokens]) {
    constexpr int Width = kHcWidth * kHcStreams, Warps = 4;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int first = (lane + warp * 32) * 8;
    constexpr int Loads = Width / (Warps * 256);
    uint2 weight[Rows][Loads];
    const auto* codes = reinterpret_cast<const uint2*>(bank.codes + std::int64_t(row) * Width);
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        #pragma unroll
        for (int i = 0; i < Loads; ++i) {
            const auto* ptr = codes + r * (Width / 8) + first / 8 + i * Warps * 32;
            asm volatile("ld.global.v2.u32 {%0,%1}, [%2];"
                         : "=r"(weight[r][i].x), "=r"(weight[r][i].y) : "l"(ptr) : "memory");
        }
    }
    pdl::wait_for_dependencies();
    // For the single-token mixer, overlap up-weight reads with this dot product
    // after the normalization and rotation kernel has released its resources.
    if constexpr (Tokens == 1 && Rows == 2) {
        if (!threadIdx.x) pdl::trigger_dependents();
    }
    float even[Rows][Tokens]{}, odd[Rows][Tokens]{};
    #pragma unroll
    for (int i = 0; i < Loads; ++i) {
        const int column = first + i * Warps * 256;
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const auto* x = reinterpret_cast<const float2*>(input + t * Width + column);
            const float2 values[4] = {x[0], x[1], x[2], x[3]};
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                int code[8];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    code[j] = static_cast<std::int8_t>(weight[r][i].x >> (8 * j));
                    code[4 + j] = static_cast<std::int8_t>(weight[r][i].y >> (8 * j));
                }
                accumulate_octet(code, values, even[r][t], odd[r][t]);
            }
        }
    }
    __shared__ float partial[Rows][Tokens][Warps];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            float value = even[r][t] + odd[r][t];
            #pragma unroll
            for (int d = 16; d; d /= 2) value += __shfl_down_sync(0xffffffffu, value, d);
            if (!lane) partial[r][t][warp] = value;
        }
    }
    __syncthreads();
    for (int r = 0; r < Rows; ++r) {
        if (!threadIdx.x) {
            const float scale = __bfloat162float(static_cast<const __nv_bfloat16*>(bank.scales)[row + r]);
            #pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                float value = 0.f;
                #pragma unroll
                for (int i = 0; i < Warps; ++i) value += partial[r][t][i];
                results[r][t] = value * scale;
            }
        }
    }
}

__device__ PackedHcRead hc_column(PackedHcRead args, int column) {
    const int hidden = kHcWidth * kHcStreams;
    args.residual = static_cast<__nv_bfloat16*>(args.residual) + column*hidden;
    if (args.previous) args.previous = static_cast<const __nv_bfloat16*>(args.previous) + column*kHcWidth;
    if (args.previous_gates) args.previous_gates = static_cast<const __nv_bfloat16*>(args.previous_gates) + column*kHcStreams;
    args.normalized = static_cast<__nv_bfloat16*>(args.normalized) + column*hidden;
    args.rotated += column*hidden;
    args.low_rank = static_cast<__nv_bfloat16*>(args.low_rank) + column*kHcRank;
    args.injection = static_cast<__nv_bfloat16*>(args.injection) + column*kHcStreams;
    args.output = static_cast<__nv_bfloat16*>(args.output) + column*kHcWidth;
    return args;
}

template<bool Batched, int Tokens = 1, int Rows = 1>
__global__ void hc_down_inject_a16(PackedHcRead args) {
    if constexpr (Batched) args = hc_column(args, blockIdx.y);
    if constexpr (Tokens != 1 || Rows != 2) {
        if (!threadIdx.x) pdl::trigger_dependents();
    }
    static_assert(kHcRank % Rows == 0 && kHcStreams % Rows == 0);
    const int row = blockIdx.x * Rows;
    const bool injection = row >= kHcRank;
    float values[Rows][Tokens];
    hc_row_tile_dot<Tokens, Rows>(injection ? args.inject : args.down, args.rotated,
                           injection ? row - kHcRank : row, values);
    if (!threadIdx.x) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            #pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (injection) {
                    static_cast<__nv_bfloat16*>(args.injection)[t * kHcStreams + row + r - kHcRank] =
                        __float2bfloat16_rn(values[r][t]);
                } else {
                    const float a = round_bf16(round_bf16(values[r][t]) / kHcStreams);
                    static_cast<__nv_bfloat16*>(args.low_rank)[t * kHcRank + row + r] =
                        __float2bfloat16_rn(a * (1.f / (1.f + expf(-a))));
                }
            }
        }
    }
}

__global__ void hc_up_mix_a16(PackedRows weights, const __nv_bfloat16* low_rank,
                              const __nv_bfloat16* normalized, __nv_bfloat16* output) {
    // Four warps compute all stream gates for one column. Keep their rounded
    // contributions inside the CTA for the ordered stream reduction.
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int stream = warp % kHcStreams;
    const int col = blockIdx.x * 2 + warp / kHcStreams;
    const int row = stream * kHcWidth + col;
    const float gate = dot_row<PackedRowEncoding::SQ8, true>(weights, low_rank, kHcRank, row);
    __shared__ float contributions[8];
    if (lane == 0) contributions[warp] = hc_weighted_value(gate, normalized[row]);
    __syncthreads();
    if (threadIdx.x < 2) {
        float sum = 0.f;
        for (int s = 0; s < kHcStreams; ++s) sum += contributions[threadIdx.x * kHcStreams + s];
        output[blockIdx.x * 2 + threadIdx.x] = __float2bfloat16_rn(sum / kHcStreams);
    }
}

// Split the down projection across streams. Each warp owns one SQ8 row.
constexpr int kHcRows = kHcRank + kHcStreams;
constexpr int kHcDownBlocks = 170;
// Widest window that runs the fused decode kernels with one grid row per column. Wider windows
// use the multi-column chain below, whose cost does not scale with the redundant norm/rotation.
constexpr int kHcFusedColumns = kPackedHcFusedColumns;
static_assert((kHcRows + 7) / 8 <= kHcDownBlocks / kHcStreams);
// The FP32 rotation workspace holds four partial vectors followed by a staged BF16 residual.
static_assert(kHcRows * kHcStreams * sizeof(float) + kHcWidth * kHcStreams * sizeof(__nv_bfloat16)
              <= kHcWidth * kHcStreams * sizeof(float));
// All warps participate. Input contains one signed, normalized BF16 stream.
__device__ __forceinline__ void hc_rotate_signed_stream(const __nv_bfloat16* z, float* rotated) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int segment = warp / 2, tile = warp % 2;
    const int r = lane / 4, k = 2 * (lane % 4);
    const int n = tile * 8 + r;
    // B[k,n] = (-1)^popcount(k & n) is a Sylvester H16 coefficient.
    const auto coefficient = [&](int j) {
        return 0x3f80u | ((__popc(j & n) & 1u) << 15);
    };
    const unsigned b0 = coefficient(k) | (coefficient(k + 1) << 16);
    const unsigned b1 = coefficient(k + 8) | (coefficient(k + 9) << 16);
    // Two 16-by-16 input tiles cover one H512. Each warp produces eight H16
    // columns and completes the outer H32 across rows in FP32.
    float h[2][4]{};
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const auto* a = z + segment * 512 + half * 256 + r * 16 + k;
        const auto load = [](const __nv_bfloat16* v) { return *reinterpret_cast<const unsigned*>(v); };
        auto& c = h[half];
        common::mma_bf16(c[0], c[1], c[2], c[3], load(a), load(a + 128),
                         load(a + 8), load(a + 136), b0, b1);
        #pragma unroll
        for (int stride = 1; stride < 8; stride *= 2) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float v = __shfl_xor_sync(0xffffffffu, c[i], stride * 4);
                c[i] = (r & stride) ? v - c[i] : c[i] + v;
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float lo = c[i], hi = c[i + 2];
            c[i] = lo + hi;
            c[i + 2] = lo - hi;
        }
    }
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = segment * 512 + half * 256 + (r + 8 * (i / 2)) * 16 + tile * 8 + k + i % 2;
            const float v = half ? h[0][i] - h[1][i] : h[0][i] + h[1][i];
            rotated[j ^ (((j >> 5) & 3) << 2)] = v * 0.04419417382415922f;
        }
    }
}

template <int RowsPerWarp = 1>
__global__ void hc_stream_down(const PackedHcRead args) {
    using B = __nv_bfloat16;
    // Column offsets are applied to local pointers: reassigning the by-value kernel argument
    // would force the whole struct into local memory.
    const int column = blockIdx.y;
    const int stream = blockIdx.x % kHcStreams;
    const int group = blockIdx.x / kHcStreams;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int groups = (gridDim.x + kHcStreams - 1 - stream) / kHcStreams;
    const int first = group * kHcRows / groups;
    const int end = (group + 1) * kHcRows / groups;
    const int base = stream * kHcWidth;
    if (!tid) pdl::trigger_dependents();
    // With programmatic dependent launch the weight loads overlap the producer. Otherwise a stream of
    // weight requests would hold the residual update, norm and rotation behind it, so they are issued
    // once the rotation is done and overlap only the dot.
#if SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr bool early_weights = true;
#else
    constexpr bool early_weights = false;
#endif
    uint4 weights_of[RowsPerWarp][4];
    const auto load_weights = [&] {
        #pragma unroll
        for (int w = 0; w < RowsPerWarp; ++w) {
            const int row = first + warp + w * 8;
            const auto bank = row < kHcRank ? args.down : args.inject;
            const int bank_row = row < kHcRank ? row : row - kHcRank;
            if (row < end) {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const auto* at = bank.codes + bank_row * kHcWidth * kHcStreams + base + (it * 32 + lane) * 16;
                    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" :
                        "=r"(weights_of[w][it].x), "=r"(weights_of[w][it].y), "=r"(weights_of[w][it].z),
                        "=r"(weights_of[w][it].w) : "l"(at));
                }
            }
        }
    };
    if constexpr (early_weights) load_weights();
    __shared__ __align__(16) B z[kHcWidth];
    __shared__ __align__(16) float rotated[kHcWidth];
    __shared__ float sums[8], inv;
    const uint2 signs = reinterpret_cast<const uint2*>(args.down.signs + base)[tid];
    constexpr int hidden = kHcWidth * kHcStreams;
    const auto* prev = args.previous ? static_cast<const B*>(args.previous) + column * kHcWidth : nullptr;
    const auto* residual = static_cast<const B*>(args.residual) + column * hidden;
    float* rotated_out = args.rotated + column * hidden;
    auto* staged_residual = reinterpret_cast<B*>(rotated_out + kHcRows * kHcStreams);
    struct alignas(16) Pack { B v[8]; };
    const int offset = tid * 8, index = base + offset;
    const float4 gain0 = *reinterpret_cast<const float4*>(args.norm + index);
    const float4 gain1 = *reinterpret_cast<const float4*>(args.norm + index + 4);
    // Weights, signs and gains are immutable; the residual and the previous block come from the producer.
    pdl::wait_for_dependencies();
    Pack values = reinterpret_cast<const Pack*>(residual + base)[tid], normalized_block{};
    const float norms[] = {gain0.x,gain0.y,gain0.z,gain0.w,gain1.x,gain1.y,gain1.z,gain1.w};
    float sum = 0.f;
    if (prev) {
        const auto block = reinterpret_cast<const Pack*>(prev)[tid];
        const float gate = round_bf16(
            float(static_cast<const B*>(args.previous_gates)[column * kHcStreams + stream]) / kHcStreams);
        const float factor = 2.f * round_bf16(1.f / (1.f + expf(-gate)));
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            values.v[i] = __float2bfloat16_rn(float(values.v[i]) + round_bf16(factor * float(block.v[i])));
        if (!group) *reinterpret_cast<Pack*>(staged_residual + index) = values;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float a = float(values.v[i]), b = float(values.v[i+1]);
        sum += a*a + b*b;
    }
    sum = common::block_reduce_sum<256>(sum, sums);
    if (!tid) inv = rsqrtf(sum / kHcWidth + args.epsilon);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) normalized_block.v[i] = __float2bfloat16_rn(float(values.v[i]) * inv * (1.f + norms[i]));
    if (!group) *reinterpret_cast<Pack*>(static_cast<B*>(args.normalized) + column * hidden + index) = normalized_block;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned bits = i < 4 ? signs.x : signs.y;
        normalized_block.v[i] = __ushort_as_bfloat16(__bfloat16_as_ushort(normalized_block.v[i]) ^
                                                (((bits >> (8*(i%4))) & 128u) << 8));
    }
    *reinterpret_cast<Pack*>(z + offset) = normalized_block;
    __syncthreads();
    hc_rotate_signed_stream(z, rotated);
    __syncthreads();
    if constexpr (!early_weights) load_weights();
    #pragma unroll
    for (int w = 0; w < RowsPerWarp; ++w) {
    const int row = first + warp + w * 8;
    if (row >= end) break;
    const auto& weights = weights_of[w];
    float even = 0.f, odd = 0.f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const unsigned words[] = {weights[it].x,weights[it].y,weights[it].z,weights[it].w};
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int code[8]; float2 xs[4];
            #pragma unroll
            for (int j = 0; j < 8; ++j) code[j] = std::int8_t(words[half*2+j/4] >> ((j%4)*8));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int index = (it * 32 + lane) * 16 + half * 8 + j * 2;
                xs[j] = *reinterpret_cast<const float2*>(rotated + (index ^ (((index >> 5) & 3) << 2)));
            }
            accumulate_octet(code,xs,even,odd);
        }
    }
    const float dot = common::warp_reduce_sum(even + odd);
    if (!lane) rotated_out[stream * kHcRows + row] = dot;
    }
}

// Eight output features across four streams. Each warp contracts 16 rows over
// a quarter of K, with the single BF16 activation in column zero of the MMA.
constexpr unsigned kHcReadAheadChunk = 32768;
constexpr unsigned kHcReadAheadTiles = kHcWidth / 8;

static void bound_hc_read_ahead(ProjectionReadAhead& read_ahead) {
    constexpr std::size_t budget = std::size_t(kHcReadAheadChunk) * kHcReadAheadTiles;
    const auto total = read_ahead.bytes[0] + read_ahead.bytes[1] + read_ahead.bytes[2];
    if (total <= budget) return;
    // Admit independent reads in order and leave room for the following projections.
    read_ahead.bytes[0] = std::min(read_ahead.bytes[0], budget * 3 / 4);
    std::size_t remaining = budget - read_ahead.bytes[0];
    for (int i = 1; i < 3; ++i) {
        read_ahead.bytes[i] = std::min(read_ahead.bytes[i], remaining);
        remaining -= read_ahead.bytes[i];
    }
}

__global__ __launch_bounds__(256) void hc_up_mix_mma(const PackedHcRead args) {
    // Column offsets go into local pointers; reassigning the by-value argument spills it to local memory.
    const int column = blockIdx.y;
    constexpr int hidden = kHcWidth * kHcStreams;
    const auto weights = args.up;
    const auto* normalized = static_cast<const __nv_bfloat16*>(args.normalized) + column * hidden;
    auto* output = static_cast<__nv_bfloat16*>(args.output) + column * kHcWidth;
    const float* partials = args.rotated + column * hidden;
    constexpr int Features = 8, Slice = kHcRank / 4;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int tile = warp / 4, part = warp % 4;
    const int feature = blockIdx.x * Features;
    const int load_row = tile * 16 + lane / 2;
    const int row = load_row / Features * kHcWidth + feature + load_row % Features;
    __shared__ __align__(16) __nv_bfloat16 staged[8][16][Slice + 8];
    __shared__ float partial[4][32];
    // Convert the independent SQ8 weights before the down projection completes.
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int k = half * 32 + (lane % 2) * 16;
        const auto bytes = *reinterpret_cast<const uint4*>(weights.codes + row * kHcRank + part * Slice + k);
        const unsigned words[] = {bytes.x, bytes.y, bytes.z, bytes.w};
        #pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            const unsigned v = words[pair / 2] >> ((pair % 2) * 16);
            const auto bf = __floats2bfloat162_rn(float(static_cast<std::int8_t>(v)),
                                                  float(static_cast<std::int8_t>(v >> 8)));
            reinterpret_cast<__nv_bfloat162*>(&staged[warp][lane / 2][k])[pair] = bf;
        }
    }
#if __CUDA_ARCH__ >= 900
    if (!tid && args.read_ahead.codes[0]) {
        constexpr unsigned chunk = kHcReadAheadChunk;
        unsigned tile = blockIdx.x;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const auto tiles = args.read_ahead.bytes[i] / chunk;
            if (tile < tiles) {
                const auto* ptr = args.read_ahead.codes[i] + std::size_t(tile) * chunk;
                if (!(reinterpret_cast<std::uintptr_t>(ptr) & 15u))
                    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(ptr), "r"(chunk));
                break;
            }
            tile -= tiles;
        }
    }
#endif
    __syncwarp();
    pdl::wait_for_dependencies();
    __shared__ __align__(4) __nv_bfloat16 low_rank[kHcRank];
    const auto finish = [&](int r, const void* scales, int i) {
        float v = partials[r];
        #pragma unroll
        for (int stream = 1; stream < kHcStreams; ++stream) v += partials[stream*kHcRows+r];
        return v * float(static_cast<const __nv_bfloat16*>(scales)[i]);
    };
    const float a = round_bf16(round_bf16(finish(tid,args.down.scales,tid)) / kHcStreams);
    low_rank[tid] = __float2bfloat16_rn(a * (1.f / (1.f + expf(-a))));
    if (!blockIdx.x && tid < kHcStreams) static_cast<__nv_bfloat16*>(args.injection)[column * kHcStreams + tid] =
        __float2bfloat16_rn(finish(kHcRank+tid,args.inject.scales,tid));
    if (args.previous && tid < 32) {
        const int j = tid / Features * kHcWidth + feature + tid % Features;
        static_cast<__nv_bfloat16*>(args.residual)[column * hidden + j] =
            reinterpret_cast<const __nv_bfloat16*>(partials + kHcRows*kHcStreams)[j];
    }
    __syncthreads();
    float acc[4]{};
    const int r = lane / 4, j = 2 * (lane % 4);
    #pragma unroll
    for (int k = 0; k < Slice; k += 16) {
        const auto load = [](const __nv_bfloat16* v) { return *reinterpret_cast<const unsigned*>(v); };
        const auto* a = &staged[warp][r][k + j];
        const auto* a8 = &staged[warp][r + 8][k + j];
        const auto* b = low_rank + part * Slice + k + j;
        common::mma_bf16(acc[0], acc[1], acc[2], acc[3], load(a), load(a8),
                         load(a + 8), load(a8 + 8), r == 0 ? load(b) : 0, r == 0 ? load(b + 8) : 0);
    }
    if (lane % 4 == 0) {
        partial[part][tile * 16 + r] = acc[0];
        partial[part][tile * 16 + r + 8] = acc[2];
    }
    __syncthreads();
    if (tid < 32) {
        const int index = tid / Features * kHcWidth + feature + tid % Features;
        const float dot = partial[0][tid] + partial[1][tid] + partial[2][tid] + partial[3][tid];
        const float scale = __bfloat162float(static_cast<const __nv_bfloat16*>(weights.scales)[index]);
        const float v = hc_weighted_value(dot * scale, normalized[index]);
        const float v1 = __shfl_down_sync(0xffffffffu, v, 8);
        const float v2 = __shfl_down_sync(0xffffffffu, v, 16);
        const float v3 = __shfl_down_sync(0xffffffffu, v, 24);
        if (tid < Features) output[feature + tid] = __float2bfloat16_rn((v + v1 + v2 + v3) / kHcStreams);
    }
}

// One CTA per eight features stages its up weights once and contracts every column of the
// window with tokens in the MMA N dimension. Per column, the operations and their order match hc_up_mix_mma.
__global__ __launch_bounds__(256) void hc_up_mix_mma_cols(const PackedHcRead args, int columns) {
    constexpr int hidden = kHcWidth * kHcStreams;
    const auto weights = args.up;
    const auto* normalized = static_cast<const __nv_bfloat16*>(args.normalized);
    auto* output = static_cast<__nv_bfloat16*>(args.output);
    constexpr int Features = 8, Slice = kHcRank / 4;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int tile = warp / 4, part = warp % 4;
    const int feature = blockIdx.x * Features;
    const int load_row = tile * 16 + lane / 2;
    const int row = load_row / Features * kHcWidth + feature + load_row % Features;
    __shared__ __align__(16) __nv_bfloat16 staged[8][16][Slice + 8];
    __shared__ __align__(8) float partial[4][32][8];
    __shared__ __align__(4) __nv_bfloat16 low_rank[8][kHcRank];
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int k = half * 32 + (lane % 2) * 16;
        const auto bytes = *reinterpret_cast<const uint4*>(weights.codes + row * kHcRank + part * Slice + k);
        const unsigned words[] = {bytes.x, bytes.y, bytes.z, bytes.w};
        #pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            const unsigned v = words[pair / 2] >> ((pair % 2) * 16);
            const auto bf = __floats2bfloat162_rn(float(static_cast<std::int8_t>(v)),
                                                  float(static_cast<std::int8_t>(v >> 8)));
            reinterpret_cast<__nv_bfloat162*>(&staged[warp][lane / 2][k])[pair] = bf;
        }
    }
    __syncwarp();
    pdl::wait_for_dependencies();
    for (int column = 0; column < columns; ++column) {
        const float* partials = args.rotated + column * hidden;
        const auto finish = [&](int r, const void* scales, int i) {
            float v = partials[r];
            #pragma unroll
            for (int stream = 1; stream < kHcStreams; ++stream) v += partials[stream*kHcRows+r];
            return v * float(static_cast<const __nv_bfloat16*>(scales)[i]);
        };
        const float a = round_bf16(round_bf16(finish(tid,args.down.scales,tid)) / kHcStreams);
        low_rank[column][tid] = __float2bfloat16_rn(a * (1.f / (1.f + expf(-a))));
        if (!blockIdx.x && tid < kHcStreams) static_cast<__nv_bfloat16*>(args.injection)[column * kHcStreams + tid] =
            __float2bfloat16_rn(finish(kHcRank+tid,args.inject.scales,tid));
        if (args.previous && tid < 32) {
            const int j = tid / Features * kHcWidth + feature + tid % Features;
            static_cast<__nv_bfloat16*>(args.residual)[column * hidden + j] =
                reinterpret_cast<const __nv_bfloat16*>(partials + kHcRows*kHcStreams)[j];
        }
    }
    __syncthreads();
    float acc[4]{};
    const int r = lane / 4, j = 2 * (lane % 4);
    #pragma unroll
    for (int k = 0; k < Slice; k += 16) {
        const auto load = [](const __nv_bfloat16* v) { return *reinterpret_cast<const unsigned*>(v); };
        const auto* a = &staged[warp][r][k + j];
        const auto* a8 = &staged[warp][r + 8][k + j];
        const auto* b = &low_rank[r][part * Slice + k + j];
        const bool live = r < columns;
        common::mma_bf16(acc[0], acc[1], acc[2], acc[3], load(a), load(a8),
                         load(a + 8), load(a8 + 8), live ? load(b) : 0, live ? load(b + 8) : 0);
    }
    *reinterpret_cast<float2*>(&partial[part][tile * 16 + r][j]) = make_float2(acc[0], acc[1]);
    *reinterpret_cast<float2*>(&partial[part][tile * 16 + r + 8][j]) = make_float2(acc[2], acc[3]);
    __syncthreads();
    const int column = tid / 32, t = tid % 32;
    if (column < columns) {
        const int index = t / Features * kHcWidth + feature + t % Features;
        const float dot = partial[0][t][column] + partial[1][t][column] + partial[2][t][column] + partial[3][t][column];
        const float scale = __bfloat162float(static_cast<const __nv_bfloat16*>(weights.scales)[index]);
        const float v = hc_weighted_value(dot * scale, normalized[column * hidden + index]);
        const float v1 = __shfl_down_sync(0xffffffffu, v, 8);
        const float v2 = __shfl_down_sync(0xffffffffu, v, 16);
        const float v3 = __shfl_down_sync(0xffffffffu, v, 24);
        if (t < Features) output[column * kHcWidth + feature + t] = __float2bfloat16_rn((v + v1 + v2 + v3) / kHcStreams);
    }
}

// ---------------------------------------------------------------------------------------------
// Multi-column HC chain (norm + rotate once per stream/column, weight-resident down dots over a
// column tile, a small finish kernel, then an MMA up-mix with tokens in the N dimension). Every
// output element is computed with the same operations in the same order as the single-column
// decode kernels above.
// ---------------------------------------------------------------------------------------------
// One block per (stream, column): pending-injection update, RMS norm and signed H512 rotation.
// The rotated vector is exported as BF16 hi/lo halves in natural order for the MMA down kernel.
__global__ void hc_norm_rotate_cols(const PackedHcRead args) {
    using B = __nv_bfloat16;
    const int column = blockIdx.y, stream = blockIdx.x;
    const int tid = threadIdx.x;
    constexpr int hidden = kHcWidth * kHcStreams;
    if (!tid) pdl::trigger_dependents();
    __shared__ __align__(16) B z[kHcWidth];
    __shared__ __align__(16) float rotated[kHcWidth];
    __shared__ float sums[8], inv;
    const int base = stream * kHcWidth;
    // Weights first: they do not depend on the producer of the residual stream.
    const uint2 signs = reinterpret_cast<const uint2*>(args.down.signs + base)[tid];
    struct alignas(16) Pack { B v[8]; };
    const int offset = tid * 8, index = base + offset;
    const float4 gain0 = *reinterpret_cast<const float4*>(args.norm + index);
    const float4 gain1 = *reinterpret_cast<const float4*>(args.norm + index + 4);
    pdl::wait_for_dependencies();
    auto* residual = static_cast<B*>(args.residual) + column * hidden;
    Pack values = reinterpret_cast<const Pack*>(residual + base)[tid], normalized_block{};
    const float norms[] = {gain0.x,gain0.y,gain0.z,gain0.w,gain1.x,gain1.y,gain1.z,gain1.w};
    float sum = 0.f;
    if (args.previous) {
        const auto block = reinterpret_cast<const Pack*>(
            static_cast<const B*>(args.previous) + column * kHcWidth)[tid];
        const float gate = round_bf16(
            float(static_cast<const B*>(args.previous_gates)[column * kHcStreams + stream]) / kHcStreams);
        const float factor = 2.f * round_bf16(1.f / (1.f + expf(-gate)));
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            values.v[i] = __float2bfloat16_rn(float(values.v[i]) + round_bf16(factor * float(block.v[i])));
        // This block is the only reader of its stream slice: update the residual in place.
        *reinterpret_cast<Pack*>(residual + index) = values;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float a = float(values.v[i]), b = float(values.v[i+1]);
        sum += a*a + b*b;
    }
    sum = common::block_reduce_sum<256>(sum, sums);
    if (!tid) inv = rsqrtf(sum / kHcWidth + args.epsilon);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) normalized_block.v[i] = __float2bfloat16_rn(float(values.v[i]) * inv * (1.f + norms[i]));
    *reinterpret_cast<Pack*>(static_cast<B*>(args.normalized) + column * hidden + index) = normalized_block;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned bits = i < 4 ? signs.x : signs.y;
        normalized_block.v[i] = __ushort_as_bfloat16(__bfloat16_as_ushort(normalized_block.v[i]) ^
                                                (((bits >> (8*(i%4))) & 128u) << 8));
    }
    *reinterpret_cast<Pack*>(z + offset) = normalized_block;
    __syncthreads();
    hc_rotate_signed_stream(z, rotated);
    __syncthreads();
    // Natural K order. Two INT8 slices with one scale per stream vector reproduce the FP32 value to
    // about 16 bits of the vector maximum: z ~ scale * (slice0 + slice1 / 254).
    float v[8];
    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = offset + i;
        v[i] = rotated[j ^ (((j >> 5) & 3) << 2)];
        amax = fmaxf(amax, fabsf(v[i]));
    }
    __shared__ float maxima[8];
    amax = common::warp_max(amax);
    if (!(tid % 32)) maxima[tid / 32] = amax;
    __syncthreads();
    amax = maxima[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) amax = fmaxf(amax, maxima[w]);
    const float qinv = amax > 0.f ? 127.f / amax : 0.f;
    auto* planes = reinterpret_cast<std::int8_t*>(args.rotation) + std::size_t(column) * 4 * hidden;
    unsigned coarse[2]{}, fine[2]{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float u = v[i] * qinv;
        const float c = fminf(fmaxf(rintf(u), -127.f), 127.f);
        const float f = fminf(fmaxf(rintf((u - c) * 254.f), -127.f), 127.f);
        coarse[i / 4] |= (static_cast<unsigned>(static_cast<std::uint8_t>(static_cast<std::int8_t>(c)))) << (8 * (i % 4));
        fine[i / 4] |= (static_cast<unsigned>(static_cast<std::uint8_t>(static_cast<std::int8_t>(f)))) << (8 * (i % 4));
    }
    *reinterpret_cast<uint2*>(planes + index) = make_uint2(coarse[0], coarse[1]);
    *reinterpret_cast<uint2*>(planes + hidden + index) = make_uint2(fine[0], fine[1]);
    if (!tid) reinterpret_cast<float*>(planes + 2 * hidden)[stream] = amax / 127.f;
}

__device__ __forceinline__ unsigned s8x2_to_bf16x2(unsigned word, int shift) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(float(static_cast<std::int8_t>(word >> shift)),
                                                   float(static_cast<std::int8_t>(word >> (shift + 8))));
    return *reinterpret_cast<const unsigned*>(&v);
}

constexpr int kHcMmaRowTiles = 3;                                  // 16-row MMA tiles per block
constexpr int kHcMmaRowBlocks = (kHcRows + 16 * kHcMmaRowTiles - 1) / (16 * kHcMmaRowTiles);

// Tensor-core down/inject projection. Block (stream, row block, K slice, column tile): each warp
// contracts its slice of the stream with the SQ8 rows against the two INT8 slices of the rotated
// activations (exact int32 accumulation), then the warps are reduced through shared memory. KS blocks
// split the 2048-wide stream so that small column windows still occupy the whole GPU; hc_finish_down
// adds the KS partial sums.
template<int NT, int KS>
__global__ __launch_bounds__(256) void hc_down_mma(const PackedHcRead args, int columns) {
    constexpr int MT = kHcMmaRowTiles, Rows = MT * 16, Cols = NT * 8, hidden = kHcWidth * kHcStreams;
    constexpr int Slice = kHcWidth / KS / 8, Steps = Slice / 64;   // K per warp, 64-wide super-steps
    static_assert(Slice % 64 == 0 && Steps >= 1);
    const int stream = blockIdx.x / (kHcMmaRowBlocks * KS);
    const int row0 = (blockIdx.x / KS % kHcMmaRowBlocks) * Rows, split = blockIdx.x % KS;
    const int c0 = blockIdx.y * Cols;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int r = lane / 4, kq = lane % 4;
    const int k0 = split * (kHcWidth / KS) + warp * Slice + kq * 16;   // first K element this lane owns
    const std::int8_t* a_ptr[MT][2];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = row0 + mt * 16 + r + 8 * h;
            const bool down = row < kHcRank;
            const auto codes = down ? args.down.codes : args.inject.codes;
            a_ptr[mt][h] = row < kHcRows ? reinterpret_cast<const std::int8_t*>(codes) +
                std::size_t(down ? row : row - kHcRank) * hidden + stream * kHcWidth + k0 : nullptr;
        }
    }
    if (!tid) pdl::trigger_dependents();
    // The weight rows do not depend on the producer: pull them into L2 while it is still running.
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (!a_ptr[mt][h]) continue;
            #pragma unroll
            for (int step = 0; step < Steps; ++step)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(a_ptr[mt][h] + step * 64));
        }
    }
    pdl::wait_for_dependencies();
    const std::int8_t* coarse[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int column = c0 + nt * 8 + r;
        coarse[nt] = reinterpret_cast<const std::int8_t*>(args.rotation) +
                     std::size_t(min(column, columns - 1)) * 4 * hidden + stream * kHcWidth + k0;
    }
    int acc0[MT][NT][4]{}, acc1[MT][NT][4]{};
    #pragma unroll 1
    for (int step = 0; step < Steps; ++step) {
        uint4 a[MT][2];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            #pragma unroll
            for (int h = 0; h < 2; ++h)
                a[mt][h] = a_ptr[mt][h] ? *reinterpret_cast<const uint4*>(a_ptr[mt][h] + step * 64) : uint4{0, 0, 0, 0};
        }
        uint4 bc[NT], bf[NT];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            bc[nt] = *reinterpret_cast<const uint4*>(coarse[nt] + step * 64);
            bf[nt] = *reinterpret_cast<const uint4*>(coarse[nt] + hidden + step * 64);
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const unsigned a0 = (&a[mt][0].x)[2 * half], a1 = (&a[mt][1].x)[2 * half];
                const unsigned a2 = (&a[mt][0].x)[2 * half + 1], a3 = (&a[mt][1].x)[2 * half + 1];
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    common::mma_s8(acc0[mt][nt][0], acc0[mt][nt][1], acc0[mt][nt][2], acc0[mt][nt][3],
                                   a0, a1, a2, a3, (&bc[nt].x)[2 * half], (&bc[nt].x)[2 * half + 1]);
                    common::mma_s8(acc1[mt][nt][0], acc1[mt][nt][1], acc1[mt][nt][2], acc1[mt][nt][3],
                                   a0, a1, a2, a3, (&bf[nt].x)[2 * half], (&bf[nt].x)[2 * half + 1]);
                }
            }
        }
    }
    __shared__ float reduce[8][MT * NT * 4 * 32];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                reduce[warp][((mt * NT + nt) * 4 + i) * 32 + lane] =
                    fmaf(static_cast<float>(acc1[mt][nt][i]), 1.f / 254.f, static_cast<float>(acc0[mt][nt][i]));
    __syncthreads();
    for (int o = tid; o < Rows * Cols; o += 256) {
        const int rr = o / Cols, cc = o % Cols;
        const int mt = rr / 16, nt = cc / 8, row_in = rr % 16, col_in = cc % 8;
        const int src_lane = (row_in % 8) * 4 + col_in / 2, i = (row_in / 8) * 2 + col_in % 2;
        float sum = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += reduce[w][((mt * NT + nt) * 4 + i) * 32 + src_lane];
        const int row = row0 + rr, column = c0 + cc;
        if (row < kHcRows && column < columns) {
            const float scale = reinterpret_cast<const float*>(
                reinterpret_cast<const std::int8_t*>(args.rotation) + std::size_t(column) * 4 * hidden + 2 * hidden)[stream];
            args.rotated[column * hidden + (stream * KS + split) * kHcRows + row] = sum * scale;
        }
    }
}

// One block per column: combine the stream (and K-slice) partials into the low-rank activation and
// the injection gates.
template<int KS>
__global__ void hc_finish_down(const PackedHcRead args) {
    const int column = blockIdx.x, tid = threadIdx.x;
    constexpr int hidden = kHcWidth * kHcStreams;
    if (!tid) pdl::trigger_dependents();
    const float scale = float(static_cast<const __nv_bfloat16*>(args.down.scales)[tid]);
    const float inject_scale = tid < kHcStreams ? float(static_cast<const __nv_bfloat16*>(args.inject.scales)[tid]) : 0.f;
    pdl::wait_for_dependencies();
    const float* partial = args.rotated + column * hidden;
    const auto reduce = [&](int r) {
        float v = 0.f;
        #pragma unroll
        for (int stream = 0; stream < kHcStreams; ++stream) {
            float t = partial[stream * KS * kHcRows + r];
            #pragma unroll
            for (int split = 1; split < KS; ++split) t += partial[(stream * KS + split) * kHcRows + r];
            v = stream ? v + t : t;
        }
        return v;
    };
    const float a = round_bf16(round_bf16(reduce(tid) * scale) / kHcStreams);
    static_cast<__nv_bfloat16*>(args.low_rank)[column * kHcRank + tid] =
        __float2bfloat16_rn(a * (1.f / (1.f + expf(-a))));
    if (tid < kHcStreams)
        static_cast<__nv_bfloat16*>(args.injection)[column * kHcStreams + tid] =
            __float2bfloat16_rn(reduce(kHcRank + tid) * inject_scale);
}

// Eight output features across four streams for 8 * NT columns. Each warp contracts 16 rows over a
// quarter of K; the low-rank activations of up to 8 columns form the MMA N dimension per tile. The SQ8
// codes stay INT8 in shared memory (exact in BF16) and are converted when the fragments are loaded.
template<int NT>
__global__ __launch_bounds__(256) void hc_up_mix_cols(const PackedHcRead args, int columns) {
    constexpr int Features = 8, Slice = kHcRank / 4, Cols = 8 * NT, hidden = kHcWidth * kHcStreams;
    const auto weights = args.up;
    const auto* normalized = static_cast<const __nv_bfloat16*>(args.normalized);
    auto* output = static_cast<__nv_bfloat16*>(args.output);
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int tile = warp / 4, part = warp % 4;
    const int feature = blockIdx.x * Features;
    const int c0 = blockIdx.y * Cols;
    const int load_row = tile * 16 + lane / 2;
    const int row = load_row / Features * kHcWidth + feature + load_row % Features;
    constexpr int StagedStride = Slice + 16;   // 80 bytes: conflict-free fragment reads
    __shared__ __align__(16) std::int8_t staged[8][16][StagedStride];
    // Low-rank activations [Cols][kHcRank + 8]; afterwards the same storage holds the partial dots.
    constexpr int LatentBytes = Cols * (kHcRank + 8) * 2, DotBytes = 4 * 32 * (Cols + 1) * 4;
    __shared__ __align__(16) unsigned char shared_latent[LatentBytes > DotBytes ? LatentBytes : DotBytes];
    auto* latent = reinterpret_cast<__nv_bfloat16*>(shared_latent);
    const auto latent_at = [&](int c, int k) -> __nv_bfloat16& { return latent[c * (kHcRank + 8) + k]; };
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int k = half * 32 + (lane % 2) * 16;
        *reinterpret_cast<uint4*>(&staged[warp][lane / 2][k]) =
            *reinterpret_cast<const uint4*>(weights.codes + row * kHcRank + part * Slice + k);
    }
    // Per-lane output scale (the epilogue maps lane -> stream/feature), independent of the producers.
    const int out_index = lane / Features * kHcWidth + feature + lane % Features;
    const float out_scale = __bfloat162float(static_cast<const __nv_bfloat16*>(weights.scales)[out_index]);
    if (!tid) pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    #pragma unroll
    for (int c = 0; c < Cols; ++c)
        latent_at(c, tid) = c0 + c < columns ? static_cast<const __nv_bfloat16*>(args.low_rank)[(c0 + c) * kHcRank + tid]
                                          : __float2bfloat16_rn(0.f);
    // The residual-stream values this warp mixes later: issue their loads now.
    __nv_bfloat16 stream_value[Cols / 8];
    #pragma unroll
    for (int i = 0; i < Cols / 8; ++i) {
        const int col = warp + 8 * i;
        stream_value[i] = c0 + col < columns ? normalized[(c0 + col) * hidden + out_index] : __float2bfloat16_rn(0.f);
    }
    __syncthreads();
    float acc[NT][4]{};
    const int r = lane / 4, j = 2 * (lane % 4);
    #pragma unroll
    for (int k = 0; k < Slice; k += 16) {
        const auto load = [](const __nv_bfloat16* v) { return *reinterpret_cast<const unsigned*>(v); };
        const auto code2 = [&](int rr, int kk) {
            return s8x2_to_bf16x2(*reinterpret_cast<const unsigned short*>(&staged[warp][rr][kk]), 0);
        };
        const unsigned a0 = code2(r, k + j), a1 = code2(r + 8, k + j), a2 = code2(r, k + j + 8), a3 = code2(r + 8, k + j + 8);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const auto* b = &latent_at(t * 8 + r, part * Slice + k + j);
            common::mma_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, load(b), load(b + 8));
        }
    }
    __syncthreads();  // latent is reused for the partial dot products
    auto* dots = reinterpret_cast<float*>(shared_latent);
    const auto dot_at = [&](int p, int rr, int c) -> float& { return dots[(p * 32 + rr) * (Cols + 1) + c]; };
    {
        const int d = lane / 4 + tile * 16, t0 = 2 * (lane % 4);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            dot_at(part, d, t * 8 + t0) = acc[t][0];
            dot_at(part, d, t * 8 + t0 + 1) = acc[t][1];
            dot_at(part, d + 8, t * 8 + t0) = acc[t][2];
            dot_at(part, d + 8, t * 8 + t0 + 1) = acc[t][3];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < Cols / 8; ++i) {
        const int col = warp + 8 * i;
        if (c0 + col >= columns) break;
        const float dot = dot_at(0, lane, col) + dot_at(1, lane, col) + dot_at(2, lane, col) + dot_at(3, lane, col);
        const float v = hc_weighted_value(dot * out_scale, stream_value[i]);
        const float v1 = __shfl_down_sync(0xffffffffu, v, 8);
        const float v2 = __shfl_down_sync(0xffffffffu, v, 16);
        const float v3 = __shfl_down_sync(0xffffffffu, v, 24);
        if (lane < Features) output[(c0 + col) * kHcWidth + feature + lane] = __float2bfloat16_rn((v + v1 + v2 + v3) / kHcStreams);
    }
}

// Windows up to this many columns split each stream's K range four ways across blocks (a narrow
// window has too few column tiles to fill the GPU); wider windows split it in two.
constexpr int kHcNarrowSplitColumns = 32, kHcNarrowSplit = 4, kHcWideSplit = 2;

#if SHIFTER_NATIVE_HAS_TMA
#include "shifter/kernels/cuda/linear/pquant/hc_small.cuh"
#endif

static cudaError_t hc_columns_chain(PackedHcRead args, cudaStream_t stream, int columns) {
#if SHIFTER_NATIVE_HAS_TMA
    // The INT8 small-window chain uses TMA for its down projection.
    return hc_small::chain(args, columns, stream);
#else
    auto status = pdl::launch_dependent({dim3(kHcStreams, columns), 256, 0, stream}, hc_norm_rotate_cols, args);
    if (status != cudaSuccess) return status;
    constexpr int tile = 16;   // two 8-column MMA tiles per block
    const bool narrow = columns <= kHcNarrowSplitColumns;
    const int split = narrow ? kHcNarrowSplit : kHcWideSplit;
    const dim3 grid(kHcStreams * kHcMmaRowBlocks * split, (columns + tile - 1) / tile);
    status = narrow ? pdl::launch_dependent({grid, 256, 0, stream}, hc_down_mma<2, kHcNarrowSplit>, args, columns)
                    : pdl::launch_dependent({grid, 256, 0, stream}, hc_down_mma<2, kHcWideSplit>, args, columns);
    if (status != cudaSuccess) return status;
    status = narrow ? pdl::launch_dependent({dim3(columns), 256, 0, stream}, hc_finish_down<kHcNarrowSplit>, args)
                    : pdl::launch_dependent({dim3(columns), 256, 0, stream}, hc_finish_down<kHcWideSplit>, args);
    if (status != cudaSuccess) return status;
    const auto up = [&](auto kernel, int up_tile) {
        return pdl::launch_dependent({dim3(kHcWidth / 8, (columns + up_tile - 1) / up_tile), 256, 0, stream},
                                     kernel, args, columns);
    };
    if (columns <= 8) return up(hc_up_mix_cols<1>, 8);
    if (columns <= 16) return up(hc_up_mix_cols<2>, 16);
    return up(hc_up_mix_cols<4>, 32);
#endif
}

// ---------------------------------------------------------------------------------------------
// BF16 router projection. Block (row tile, column tile): each warp contracts a 256-wide K slice of
// 16 weight rows with 8 * NT tokens on tensor cores; the warps are reduced through shared memory.
// ---------------------------------------------------------------------------------------------
template<int NT>
__global__ __launch_bounds__(256) void router_logits_kernel(const __nv_bfloat16* __restrict__ weights,
                                                            const __nv_bfloat16* __restrict__ input,
                                                            __nv_bfloat16* __restrict__ output,
                                                            int rows, int columns) {
    constexpr int K = 2048, Cols = NT * 8;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int r = lane / 4, kq = lane % 4;
    const int row0 = blockIdx.x * 16, c0 = blockIdx.y * Cols;
    const int k0 = warp * 256 + kq * 4;
    const int row_a = row0 + r, row_b = row0 + r + 8;
    const __nv_bfloat16* a_lo = row_a < rows ? weights + std::size_t(row_a) * K + k0 : nullptr;
    const __nv_bfloat16* a_hi = row_b < rows ? weights + std::size_t(row_b) * K + k0 : nullptr;
    const __nv_bfloat16* b[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt)
        b[nt] = input + std::size_t(min(c0 + nt * 8 + r, columns - 1)) * K + k0;
    float acc[NT][4]{};
    #pragma unroll 4
    for (int step = 0; step < 16; ++step) {
        const int k = step * 16;
        const uint2 a0 = a_lo ? *reinterpret_cast<const uint2*>(a_lo + k) : uint2{0, 0};
        const uint2 a1 = a_hi ? *reinterpret_cast<const uint2*>(a_hi + k) : uint2{0, 0};
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const uint2 x = *reinterpret_cast<const uint2*>(b[nt] + k);
            common::mma_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0.x, a1.x, a0.y, a1.y, x.x, x.y);
        }
    }
    __shared__ float reduce[8][NT * 4 * 32];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt)
        #pragma unroll
        for (int i = 0; i < 4; ++i) reduce[warp][(nt * 4 + i) * 32 + lane] = acc[nt][i];
    __syncthreads();
    for (int o = tid; o < 16 * Cols; o += 256) {
        const int rr = o / Cols, cc = o % Cols;
        const int nt = cc / 8, col_in = cc % 8;
        const int src_lane = (rr % 8) * 4 + col_in / 2, i = (rr / 8) * 2 + col_in % 2;
        float sum = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += reduce[w][(nt * 4 + i) * 32 + src_lane];
        const int row = row0 + rr, column = c0 + cc;
        if (row < rows && column < columns) output[std::size_t(column) * rows + row] = __float2bfloat16_rn(sum);
    }
}

// Each half-warp computes one stream gate. Each thread retains its original
// two lane partials and combines them in the same order as the full warp.
template<bool Batched>
__global__ void hc_up_mix_half_warp(PackedRows weights, const __nv_bfloat16* low_rank,
                                    const __nv_bfloat16* normalized, __nv_bfloat16* output) {
    if constexpr (Batched) {
        low_rank += blockIdx.y*kHcRank;
        normalized += blockIdx.y*kHcWidth*kHcStreams;
        output += blockIdx.y*kHcWidth;
    }
    constexpr int Columns = 4;
    const int lane = threadIdx.x % 16;
    const int gate_index = threadIdx.x / 16;
    const int stream = gate_index % kHcStreams;
    const int column = blockIdx.x * Columns + gate_index / kHcStreams;
    const int row = stream * kHcWidth + column;
    const auto* source = reinterpret_cast<const uint2*>(weights.codes + std::int64_t(row) * kHcRank);
    uint2 packed[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        asm volatile("ld.global.v2.u32 {%0,%1}, [%2];"
                     : "=r"(packed[i].x), "=r"(packed[i].y)
                     : "l"(source + lane + 16 * i) : "memory");
    }
    pdl::wait_for_dependencies();
    float partial[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const auto* input = reinterpret_cast<const __nv_bfloat162*>(low_rank) + 4 * (lane + 16 * i);
        int codes[8];
        float2 activation[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            codes[j] = static_cast<std::int8_t>(packed[i].x >> (8 * j));
            codes[4 + j] = static_cast<std::int8_t>(packed[i].y >> (8 * j));
            activation[j] = __bfloat1622float2(input[j]);
        }
        float even = 0.f, odd = 0.f;
        accumulate_octet(codes, activation, even, odd);
        partial[i] = even + odd;
    }
    float gate = partial[0] + partial[1];
    #pragma unroll
    for (int offset = 8; offset; offset /= 2)
        gate += __shfl_down_sync(0xffffffffu, gate, offset, 16);
    __shared__ float contributions[Columns * kHcStreams];
    if (lane == 0) {
        gate *= __bfloat162float(static_cast<const __nv_bfloat16*>(weights.scales)[row]);
        contributions[gate_index] = hc_weighted_value(gate, normalized[row]);
    }
    __syncthreads();
    if (threadIdx.x < Columns) {
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < kHcStreams; ++i)
            sum += contributions[threadIdx.x * kHcStreams + i];
        output[blockIdx.x * Columns + threadIdx.x] = __float2bfloat16_rn(sum / kHcStreams);
    }
}

// One warp owns a gate row. Four eight-lane cohorts compute four positions
// from the same 256-byte row, retaining the ordinary warp's reduction tree.
__global__ void hc_up_mix_four(PackedRows weights, const __nv_bfloat16* low_rank,
                               const __nv_bfloat16* normalized, __nv_bfloat16* output) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int token = lane / 8, part = lane % 8;
    const int col = blockIdx.x * 2 + warp / kHcStreams;
    const int row = (warp % kHcStreams) * kHcWidth + col;
    const auto* codes = reinterpret_cast<const uint2*>(weights.codes + row * kHcRank);
    uint2 own;
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(own.x), "=r"(own.y) : "l"(codes + lane) : "memory");
    pdl::wait_for_dependencies();
    float partial[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        unsigned lo = __shfl_sync(0xffffffffu, own.x, part + 8 * q);
        unsigned hi = __shfl_sync(0xffffffffu, own.y, part + 8 * q);
        const auto* x = reinterpret_cast<const __nv_bfloat162*>(low_rank + token * kHcRank + (part + 8 * q) * 8);
        int w[8];
        float2 v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = static_cast<std::int8_t>(lo >> (8 * i));
            w[i + 4] = static_cast<std::int8_t>(hi >> (8 * i));
            v[i] = __bfloat1622float2(x[i]);
        }
        float even = 0.f, odd = 0.f;
        accumulate_octet(w, v, even, odd);
        partial[q] = even + odd;
    }
    float gate = (partial[0] + partial[2]) + (partial[1] + partial[3]);
    #pragma unroll
    for (int shift = 4; shift; shift /= 2) gate += __shfl_down_sync(0xffffffffu, gate, shift, 8);
    __shared__ float contributions[8][4];
    if (!part) {
        gate *= __bfloat162float(static_cast<const __nv_bfloat16*>(weights.scales)[row]);
        contributions[warp][token] = hc_weighted_value(gate, normalized[token * kHcWidth * kHcStreams + row]);
    }
    __syncthreads();
    if (threadIdx.x < 8) {
        const int t = threadIdx.x % 4, c = threadIdx.x / 4;
        float sum = 0.f;
        #pragma unroll
        for (int stream = 0; stream < kHcStreams; ++stream) sum += contributions[c * kHcStreams + stream][t];
        output[t * kHcWidth + blockIdx.x * 2 + c] = __float2bfloat16_rn(sum / kHcStreams);
    }
}

// Four warps split the fixed K dimension. Each staged weight serves all
// live tokens, with the output scale and rounded stream mix applied once.
__global__ void hc_up_mix_small(PackedHcRead args, int columns) {
#if __CUDA_ARCH__ >= 800
    using B = __nv_bfloat16;
    constexpr int Features = 4, Rows = Features * kHcStreams, Slice = 64;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int feature = blockIdx.x * Features;
    const int load_row = lane / 2;
    const int weight_row = load_row / Features * kHcWidth + feature + load_row % Features;
    __shared__ __align__(16) B weights[4][Rows][Slice + 8];
    __shared__ float partial[4][Rows][8];
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int k = half * 32 + (lane % 2) * 16;
        const auto bytes = *reinterpret_cast<const uint4*>(
            args.up.codes + weight_row * kHcRank + warp * Slice + k);
        const unsigned words[] = {bytes.x, bytes.y, bytes.z, bytes.w};
        auto* stage = reinterpret_cast<unsigned*>(&weights[warp][load_row][k]);
        #pragma unroll
        for (int pair = 0; pair < 8; ++pair)
            stage[pair] = detail::pquant_s8_pair_to_bf16(words[pair / 2] >> ((pair % 2) * 16));
    }
    __syncwarp();
    pdl::wait_for_dependencies();
    const auto* low = static_cast<const B*>(args.low_rank);
    const int row = lane / 4, col = (lane % 4) * 2;
    float acc[4]{};
    const auto load = [](const B* ptr) { return *reinterpret_cast<const unsigned*>(ptr); };
    #pragma unroll
    for (int k = 0; k < Slice; k += 16) {
        const auto* a = &weights[warp][row][k + col];
        const auto* a8 = &weights[warp][row + 8][k + col];
        unsigned b0 = 0, b1 = 0;
        if (row < columns) {
            const auto* b = low + row * kHcRank + warp * Slice + k + col;
            b0 = load(b);
            b1 = load(b + 8);
        }
        common::mma_bf16(acc[0], acc[1], acc[2], acc[3], load(a), load(a8),
                         load(a + 8), load(a8 + 8), b0, b1);
    }
    partial[warp][row][col] = acc[0];
    partial[warp][row][col + 1] = acc[1];
    partial[warp][row + 8][col] = acc[2];
    partial[warp][row + 8][col + 1] = acc[3];
    __syncthreads();
    if (tid < Features * columns) {
        const int token = tid / Features;
        const int f = tid % Features;
        const auto* normalized = static_cast<const B*>(args.normalized) +
            token * kHcWidth * kHcStreams;
        const auto* scales = static_cast<const B*>(args.up.scales);
        float sum = 0.f;
        #pragma unroll
        for (int s = 0; s < kHcStreams; ++s) {
            const int r = s * Features + f;
            const int i = s * kHcWidth + feature + f;
            const float value = ((partial[0][r][token] + partial[1][r][token]) +
                partial[2][r][token]) + partial[3][r][token];
            sum += hc_weighted_value(value * float(scales[i]), normalized[i]);
        }
        static_cast<B*>(args.output)[token * kHcWidth + feature + f] =
            __float2bfloat16_rn(sum / kHcStreams);
    }
#endif
}

template<bool Preload>
__device__ void hc_normalize_rotate(PackedHcRead args) {
    using B = __nv_bfloat16;
    auto* residual = static_cast<B*>(args.residual);
    auto* normalized = static_cast<B*>(args.normalized);
    const auto* previous = static_cast<const B*>(args.previous);
    const auto* gates = static_cast<const B*>(args.previous_gates);
    const int lane = threadIdx.x % 32;
    if (blockIdx.x < kHcStreams) {
        const int stream = blockIdx.x, base = stream * kHcWidth;
        float norm[kHcWidth / kHcThreads];
        __shared__ __align__(8) std::int8_t signs[Preload ? kHcWidth : 1];
        if constexpr (Preload) {
            // Stage the stream's signs and norm coefficients while the residual update is pending.
            static_assert(kHcWidth == kHcThreads * sizeof(std::uint64_t));
            const int offset = threadIdx.x * sizeof(std::uint64_t);
            const auto* source = reinterpret_cast<const unsigned long long*>(args.down.signs + base + offset);
            *reinterpret_cast<unsigned long long*>(signs + offset) = *source;
            #pragma unroll
            for (int slot = 0; slot < kHcWidth / kHcThreads; ++slot) {
                const int i = threadIdx.x + slot * kHcThreads;
                asm volatile("ld.global.f32 %0, [%1];" : "=f"(norm[slot]) : "l"(args.norm + base + i));
            }
        }
        float factor = 0.f;
        if (previous) {
            const float gate = round_bf16(__bfloat162float(gates[stream]) / kHcStreams);
            factor = 2.f * round_bf16(1.f / (1.f + expf(-gate)));
        }
        __shared__ B normalized_tile[kHcWidth];
        B updated[kHcWidth / kHcThreads];
        float sum = 0.f;
        #pragma unroll
        for (int slot = 0; slot < kHcWidth / kHcThreads; ++slot) {
            const int i = threadIdx.x + slot * kHcThreads;
            auto value = residual[base + i];
            if (previous) {
                value = __float2bfloat16_rn(__bfloat162float(value) +
                    round_bf16(factor * __bfloat162float(previous[i])));
                residual[base + i] = value;
            }
            updated[slot] = value;
            const float v = __bfloat162float(value);
            sum += v * v;
        }
        __shared__ float partial[kHcThreads / 32], inverse;
        const float total = common::block_reduce_sum<kHcThreads>(sum, partial);
        if (!threadIdx.x) inverse = rsqrtf(total / kHcWidth + args.epsilon);
        __syncthreads();
        #pragma unroll
        for (int slot = 0; slot < kHcWidth / kHcThreads; ++slot) {
            const int i = threadIdx.x + slot * kHcThreads;
            const B before = updated[slot];
            const B value = __float2bfloat16_rn(__bfloat162float(before) *
                inverse * (1.f + (Preload ? norm[slot] : args.norm[base + i])));
            normalized_tile[i] = value;
            normalized[base + i] = value;
        }
        __syncthreads();
        if (threadIdx.x / 32 < kHcWidth / 512) {
            const int start = base + threadIdx.x / 32 * 512;
            float values[16];
            detail::signed_h512_warp<512>(
                [&](int i) {
                    return __bfloat162float(normalized_tile[start - base + i]);
                },
                (Preload ? signs + (start - base) : args.down.signs + start), values);
            for (int i = 0; i < 16; ++i) args.rotated[start + lane + i * 32] = values[i];
        }
    }
}

template<bool Dependent, bool Batched = false>
__global__ void hc_normalize_rotate_a16(PackedHcRead args) {
    if constexpr (Batched) args = hc_column(args,blockIdx.y);
    if constexpr (Dependent) if (!threadIdx.x) pdl::trigger_dependents();
    hc_normalize_rotate<Dependent && !Batched>(args);
}

template<bool Dependent>
__device__ void start_moe_projection() {
    if constexpr (Dependent) {
        if (!threadIdx.x) pdl::trigger_dependents();
        pdl::wait_for_dependencies();
    }
}

template<PackedRowEncoding Encoding>
__device__ __forceinline__ float2 moe_gate_up_dot(
    PackedRows gate_bank, PackedRows up_bank, const float* activation,
    std::int64_t gate_row, std::int64_t up_row) {
    constexpr int Width = 2048;
    const int lane = threadIdx.x % 32;
    float gate_even = 0.f, gate_odd = 0.f, up_even = 0.f, up_odd = 0.f;
    // All octets in a lane have the same offset within a 128-column tile.
    // Resolve the first tile once, then advance through consecutive K tiles.
    const auto advance = [](PackedRows& bank, std::int64_t elements) {
        bank.codes += code_bytes(Encoding, elements);
        if constexpr (Encoding == PackedRowEncoding::SQ4 || Encoding == PackedRowEncoding::SQ5 ||
                      Encoding == PackedRowEncoding::SQ6)
            bank.groups += elements / 16;
    };
    const int tile = (lane * 8) / 128 * 128;
    const int local = lane * 8 % 128;
    const int gate_stride = gate_bank.tile_columns ? 4096 : 256;
    const int up_stride = up_bank.tile_columns ? 4096 : 256;
    advance(gate_bank, packed::tile_element(gate_bank, gate_row, tile, Width));
    advance(up_bank, packed::tile_element(up_bank, up_row, tile, Width));
    gate_bank.tile_columns = up_bank.tile_columns = 0;
    #pragma unroll
    for (int col = lane * 8; col < Width; col += 256) {
        const auto* pairs = reinterpret_cast<const float2*>(activation + col);
        const float2 x[4]{pairs[0], pairs[1], pairs[2], pairs[3]};
        int gate_codes[8], up_codes[8];
        packed_octet<Encoding>(gate_bank, 0, local, 128, gate_codes);
        packed_octet<Encoding>(up_bank, 0, local, 128, up_codes);
        if (col + 256 < Width) {
            advance(gate_bank, gate_stride);
            advance(up_bank, up_stride);
        }
        accumulate_octet(gate_codes, x, gate_even, gate_odd);
        accumulate_octet(up_codes, x, up_even, up_odd);
    }
    float gate = gate_even + gate_odd;
    float up = up_even + up_odd;
    #pragma unroll
    for (int stride = 16; stride; stride /= 2) {
        gate += __shfl_down_sync(0xffffffffu, gate, stride);
        up += __shfl_down_sync(0xffffffffu, up, stride);
    }
    if (!lane) {
        gate *= __bfloat162float(static_cast<const __nv_bfloat16*>(gate_bank.scales)[gate_row]);
        up *= __bfloat162float(static_cast<const __nv_bfloat16*>(up_bank.scales)[up_row]);
    }
    return make_float2(gate, up);
}

template<PackedRowEncoding Routed, bool Dependent, bool Batched, PackedRowEncoding Shared>
__global__ void moe_gate_up_a16(PackedMoeDecodeWeights weights, const float* input,
                                const int* experts, int width, int intermediate,
                                __nv_bfloat16* activated) {
    // The down projection may fetch expert weights as soon as routing is published.
    if constexpr (Dependent) {
        pdl::wait_for_dependencies();
        if (!threadIdx.x) pdl::trigger_dependents();
    } else start_moe_projection<Dependent>();
    if constexpr (Batched) {
        input += blockIdx.x * 2 * width;
        experts += blockIdx.x * 8;
        activated += blockIdx.x * 9 * intermediate;
    }
    const int path = blockIdx.y;
    const int row = (Batched ? blockIdx.z : blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    float2 products;
    if (path < 8) {
        auto bank = weights.routed_gate_up;
        const std::int64_t first = std::int64_t(resolve_packed_expert(bank, experts[path])) * 2 * intermediate + row;
        products = moe_gate_up_dot<Routed>(bank, bank,
                                           input, first, first + intermediate);
    } else {
        products = moe_gate_up_dot<Shared>(weights.shared_gate, weights.shared_up,
                                                           input + width, row, row);
    }
    if (threadIdx.x % 32 == 0) {
        const float a = round_bf16(products.x);
        const float sigmoid = 1.f / (1.f + expf(-a));
        const float silu = round_bf16(a * sigmoid);
        activated[path * intermediate + row] = __float2bfloat16_rn(silu * round_bf16(products.y));
    }
}

// Match the single-row dot's reduction order while reusing each activation octet.
template<PackedRowEncoding Encoding, int Rows, bool Preload>
__device__ __forceinline__ void moe_down_rows(PackedRows bank, const float* activation,
                                               std::int64_t first, float (&result)[Rows]) {
    constexpr int Width = 512;
    const int lane = threadIdx.x % 32;
    float even[Rows]{}, odd[Rows]{};
    int prefetched[2][Rows][8];
    if constexpr (Preload) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int row = 0; row < Rows; ++row)
                packed_octet<Encoding>(bank, first + row, half * 256 + lane * 8,
                                       Width, prefetched[half][row]);
        }
        pdl::wait_for_dependencies();
    }
    #pragma unroll
    for (int offset = 0; offset < Width; offset += 256) {
        const int col = offset + lane * 8;
        const auto* pairs = reinterpret_cast<const float2*>(activation + col);
        const float2 x[4]{pairs[0], pairs[1], pairs[2], pairs[3]};
        #pragma unroll
        for (int row = 0; row < Rows; ++row) {
            int codes[8];
            if constexpr (Preload) {
                accumulate_octet(prefetched[offset / 256][row], x, even[row], odd[row]);
            } else {
                packed_octet<Encoding>(bank, first + row, col, Width, codes);
                accumulate_octet(codes, x, even[row], odd[row]);
            }
        }
    }
    if (lane == 0) {
        const auto* scales = static_cast<const __nv_bfloat16*>(bank.scales) + first;
        #pragma unroll
        for (int row = 0; row < Rows; ++row) result[row] = __bfloat162float(scales[row]);
    }
    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
        float value = even[row] + odd[row];
        #pragma unroll
        for (int stride = 16; stride; stride /= 2)
            value += __shfl_down_sync(0xffffffffu, value, stride);
        if (lane == 0) result[row] *= value;
    }
}

template<bool Dependent, int Rows, bool Batched, PackedRowEncoding Shared, PackedRowEncoding Down>
__global__ void moe_down_a16(PackedMoeDecodeWeights weights, const float* input,
                             const int* experts, const float* coefficients, const float* shared_coefficient,
                             int width, int intermediate, __nv_bfloat16* output) {
    constexpr bool Preload = Dependent;   // as for one token: fetch expert rows before the activations are ready
    if constexpr (Preload) {
        if (!threadIdx.x) pdl::trigger_dependents();
    } else start_moe_projection<Dependent>();
    if constexpr (Batched) {
        input += blockIdx.x * 9 * intermediate;
        experts += blockIdx.x * 8;
        coefficients += blockIdx.x * 8;
        shared_coefficient += blockIdx.x;
        output += blockIdx.x * width;
    }
    const int path = threadIdx.x / 32;
    const int row = (Batched ? blockIdx.z : blockIdx.x) * Rows;
    const auto* activation = input + path * intermediate;
    const float coefficient = round_bf16(path < 8 ? coefficients[path] : *shared_coefficient);
    float values[Rows];
    if (path < 8) {
        auto bank = weights.routed_down;
        const std::int64_t first = std::int64_t(resolve_packed_expert(bank, experts[path])) * width + row;
        moe_down_rows<Down, Rows, Preload>(bank, activation, first, values);
    } else {
        moe_down_rows<Shared, Rows, Preload>(weights.shared_down, activation, row, values);
    }

    __shared__ float partial[9][Rows];
    if (threadIdx.x % 32 == 0) {
        #pragma unroll
        for (int i = 0; i < Rows; ++i)
            partial[path][i] = round_bf16(round_bf16(values[i]) * coefficient);
    }
    __syncthreads();
    if (threadIdx.x < Rows) {
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum = round_bf16(sum + partial[i][threadIdx.x]);
        output[row + threadIdx.x] = __float2bfloat16_rn(sum + partial[8][threadIdx.x]);
    }
}

template<PackedRowEncoding Encoding, bool AlignedSq6 = false, bool Dependent = false>
__global__ void packed_dot(PackedRows bank, const float* input, int width, int rows, int first,
                           const int* experts, bool broadcast, __nv_bfloat16* out) {
    if constexpr (Dependent) {
        if (!threadIdx.x) pdl::trigger_dependents();
        pdl::wait_for_dependencies();
    }
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    const int path = blockIdx.y;
    const auto weight_row = std::int64_t(first) + row +
        (experts ? std::int64_t(resolve_packed_expert(bank, experts[path])) * rows : 0);
    const auto* x = input + (broadcast ? 0 : std::int64_t(path) * width);
    const float value = dot_row<Encoding, false, 1, AlignedSq6>(bank, x, width, weight_row);
    if (threadIdx.x % 32 == 0) out[std::int64_t(path) * rows + row] = __float2bfloat16_rn(value);
}

template<PackedRowEncoding Encoding>
__global__ void packed_dot_bf16(PackedRows bank, const __nv_bfloat16* x, int width, int rows,
                               int first, __nv_bfloat16* out) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    const float value = dot_row<Encoding, true>(bank, x, width, first + row);
    if (threadIdx.x % 32 == 0) out[row] = __float2bfloat16_rn(value);
}

template<PackedRowEncoding Encoding, bool SiluFirst = false, int RowWarps = 1>
__global__ void packed_dot_set(PackedProjectionSet set, const float* x, int width, int total_rows,
                               float first_silu_scale) {
    int row = RowWarps == 1 ? blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32 : blockIdx.x;
    if (row >= total_rows) return;
    int bank = 0;
    while (row >= set.rows[bank]) row -= set.rows[bank++];
    const float value = dot_row<Encoding, false, RowWarps>(set.bank[bank], x, width, row);
    if (RowWarps == 1 ? threadIdx.x % 32 == 0 : threadIdx.x == 0) {
        auto output = __float2bfloat16_rn(value);
        if constexpr (SiluFirst) {
            if (bank == 0) {
                // Match the unfused projection and scaled SiLU rounding boundaries.
                const auto scaled = __float2bfloat16_rn(__bfloat162float(output) * first_silu_scale);
                const float a = __bfloat162float(scaled);
                const float sigmoid = 1.f / (1.f + expf(-a));
                output = __float2bfloat16_rn(a * sigmoid);
            }
        }
        static_cast<__nv_bfloat16*>(set.outputs[bank])[row] = output;
    }
}

using detail::PquantA8Workspace;
namespace group = detail::moe_cuda::groupwise_int;

template<int Width, bool Rotated, bool SwiGLU = false, bool Fragment = false>
__global__ void prepare_and_quantize_packed(const __nv_bfloat16* input, const std::int8_t* signs,
                                            PquantA8Workspace output, float* a16) {
    const int token = blockIdx.x;
    const auto offset = std::int64_t(token) * Width;
    const auto* x = input + (SwiGLU ? 2 : 1) * offset;
    const auto read = [&](int i) {
        const float gate = __bfloat162float(x[i]);
        if constexpr (SwiGLU) {
            const float silu = __bfloat162float(__float2bfloat16_rn(gate / (1.f + expf(-gate))));
            return __bfloat162float(__float2bfloat16_rn(silu * __bfloat162float(x[i+Width])));
        }
        return gate;
    };
    if constexpr (Rotated) {
        __shared__ float rotation[Width];
        detail::signed_h512_block<Width>(read, signs, rotation);
        if (a16) {
            #pragma unroll
            for (int i = threadIdx.x; i < Width; i += 256) a16[offset + i] = rotation[i];
        }
        group::channel_quantize_values<Width, Fragment>([&](int i) { return rotation[i]; }, output, token);
    } else {
        if (a16) {
            #pragma unroll
            for (int i = threadIdx.x; i < Width; i += 256) a16[offset + i] = read(i);
        }
        group::channel_quantize_values<Width, Fragment>(read, output, token);
    }
}

// One warp handles one routed 512-channel expert output. The shared Qwen3.5
// quantizer preserves the protection threshold and column ordering.
template<bool Rotated,bool SwiGLU=true,bool Fragment=false>
__global__ void prepare_expert_warps(const __nv_bfloat16* both, const std::int8_t* signs,
                                     PquantA8Workspace output, int count) {
    const int token = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (token >= count) return;
    const auto* x = both + std::int64_t(token) * (SwiGLU?1024:512);
    const auto read = [&](int col) {
        if constexpr(!SwiGLU) return __bfloat162float(x[col]);
        const float gate = __bfloat162float(x[col]);
        const float silu = __bfloat162float(__float2bfloat16_rn(gate / (1.f + expf(-gate))));
        return __bfloat162float(__float2bfloat16_rn(silu * __bfloat162float(x[col+512])));
    };
    float values[16];
    if constexpr (Rotated) detail::signed_h512_warp<512>(read, signs, values);
    else {
        #pragma unroll
        for (int i=0; i<16; ++i) values[i] = read(i*32 + (threadIdx.x & 31));
    }
    group::channel_quantize_warp<512, Fragment>(values, output, token);
}

template<PackedRowEncoding Encoding, int Lanes>
__device__ float dp4a_row(PackedRows bank, PquantA8Workspace activation,
                          int width, int token, std::int64_t weight_row) {
    const int lane = threadIdx.x % Lanes;
    const auto* x = activation.codes + std::int64_t(token) * width;
    int low = 0, high = 0;
    for (int k = lane * 8; k < width; k += Lanes * 8) {
        const auto a = *reinterpret_cast<const int2*>(x + k);
        low = __dp4a(int(packed::packed_four<Encoding>(bank, weight_row, k, width)), a.x, low);
        high = __dp4a(int(packed::packed_four<Encoding>(bank, weight_row, k + 4, width)), a.y, high);
    }
    low += high;
    float protected_dot = 0;
    const int outliers = activation.outliers.counts[token];
    for (int j = lane; j < outliers; j += Lanes) {
        const int index = token * 32 + j;
        const int code = packed_code<Encoding>(bank, weight_row, activation.outliers.columns[index], width);
        protected_dot = fmaf(float(code), activation.outliers.values[index], protected_dot);
    }
    const auto active = __activemask();
    #pragma unroll
    for (int d = Lanes / 2; d > 0; d /= 2) {
        low += __shfl_down_sync(active, low, d, Lanes);
        protected_dot += __shfl_down_sync(active, protected_dot, d, Lanes);
    }
    const auto scale = __bfloat162float(static_cast<const __nv_bfloat16*>(bank.scales)[weight_row]);
    return fmaf(float(low), activation.scales[token], protected_dot) * scale;
}

template<PackedRowEncoding Encoding, int Lanes>
__global__ void packed_dp4a(PackedRows bank, PquantA8Workspace activation, int width, int rows,
                            int first, const int* experts, bool broadcast, __nv_bfloat16* out) {
    const int row = blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes;
    if (row >= rows) return;
    const int path = blockIdx.y, token = broadcast ? 0 : path;
    const auto weight_row = std::int64_t(first) + row +
        (experts ? std::int64_t(resolve_packed_expert(bank, experts[path])) * rows : 0);
    const auto value = dp4a_row<Encoding, Lanes>(bank, activation, width, token, weight_row);
    if (threadIdx.x % Lanes == 0)
        out[std::int64_t(path) * rows + row] = __float2bfloat16_rn(value);
}

// Each warp owns one output feature. Its subwarps evaluate pairs of gate
// rows with the same reduction as the standalone protected A8 projection.
__global__ void packed_a8_four_stream_mix(PackedRows bank, PquantA8Workspace activation,
                                          int rank, int width, const __nv_bfloat16* normalized,
                                          __nv_bfloat16* out) {
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int column = blockIdx.x * (blockDim.x / 32) + warp;
    if (column >= width) return;
    const int half = lane / 16;
    float total = 0.f;
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const int row = (pair * 2 + half) * width + column;
        const float dot = dp4a_row<PackedRowEncoding::SQ8, 16>(bank, activation, rank, 0, row);
        float term = 0.f;
        if (lane % 16 == 0) {
            const float gate = __bfloat162float(__float2bfloat16_rn(dot));
            const auto sigmoid = __float2bfloat16_rn(1.f / (1.f + expf(-gate)));
            term = __bfloat162float(__float2bfloat16_rn(
                __bfloat162float(sigmoid) * __bfloat162float(normalized[row])));
        }
        const float second = __shfl_sync(0xffffffffu, term, 16);
        if (lane == 0) {
            total += term;
            total += second;
        }
    }
    if (lane == 0) out[column] = __float2bfloat16_rn(total * 0.25f);
}

template<PackedRowEncoding Encoding>
__global__ void packed_dp4a_set(PackedProjectionSet set, PquantA8Workspace x, const float* unquantized,
                               int width, int total_rows) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= total_rows) return;
    int bank = 0;
    while (row >= set.rows[bank]) row -= set.rows[bank++];
    const float sum = set.rows[bank] >= 2048
        ? dp4a_row<Encoding, 32>(set.bank[bank], x, width, 0, row)
        : dot_row<Encoding>(set.bank[bank], unquantized, width, row);
    if (threadIdx.x % 32 == 0)
        static_cast<__nv_bfloat16*>(set.outputs[bank])[row] = __float2bfloat16_rn(sum);
}

template<PackedRowEncoding Format>
__global__ void unpack_channel(PackedRows weights, int rows, int columns, std::int8_t* codes) {
    const auto i = (std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    const auto row = i / columns;
    if (row >= rows) return;
    const int col = i % columns;
    const auto low = packed::packed_four<Format>(weights, row, col, columns);
    const auto high = packed::packed_four<Format>(weights, row, col + 4, columns);
    *reinterpret_cast<uint2*>(codes + i) = make_uint2(low, high);
}

__global__ void channel_metadata(const __nv_bfloat16* row_scales, const std::int8_t* signs,
                                 int rows, int columns, __nv_bfloat16* scales, __nv_bfloat16* transform) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = 128 + columns;
    if (i < rows / 128 * stride) {
        const int within = i % stride;
        scales[i] = within < 128 ? row_scales[i / stride * 128 + within] : __float2bfloat16_rn(1.f);
    }
    if (signs && i < columns) transform[i] = __float2bfloat16_rn(float(signs[i]));
}

#include "shifter/kernels/cuda/linear/pquant/moe_a8_narrow.cuh"

} // namespace

static cudaError_t materialize(PackedRows rows, PackedRowEncoding encoding, int width,
                                    int first, int count, void* output, cudaStream_t stream,
                               const int* experts, int rows_per_expert) {
    if (width <= 0 || first < 0 || count <= 0 || !rows.codes || !rows.scales || !output ||
        (rows.signs && width % 512)) return cudaErrorInvalidValue;
    switch (encoding) {
    case PackedRowEncoding::SQ4:
    case PackedRowEncoding::SQ5:
    case PackedRowEncoding::SQ6:
        if (width % 16 || !rows.groups) return cudaErrorInvalidValue;
        if (encoding == PackedRowEncoding::SQ4) launch<PackedRowEncoding::SQ4>(rows, width, first, count, output, stream, experts, rows_per_expert);
        else if (encoding == PackedRowEncoding::SQ5) launch<PackedRowEncoding::SQ5>(rows, width, first, count, output, stream, experts, rows_per_expert);
        else launch<PackedRowEncoding::SQ6>(rows, width, first, count, output, stream, experts, rows_per_expert);
        break;
    case PackedRowEncoding::SQ8:
        launch<PackedRowEncoding::SQ8>(rows, width, first, count, output, stream, experts, rows_per_expert);
        break;
    case PackedRowEncoding::SIQ425:
        if (width % 32 || !rows.first_book || !rows.second_book) return cudaErrorInvalidValue;
        launch<PackedRowEncoding::SIQ425>(rows, width, first, count, output, stream, experts, rows_per_expert);
        break;
    case PackedRowEncoding::SIQ300:
    case PackedRowEncoding::SIQ350:
        if (width % 32 || !rows.first_book) return cudaErrorInvalidValue;
        if (encoding == PackedRowEncoding::SIQ300) launch<PackedRowEncoding::SIQ300>(rows, width, first, count, output, stream, experts, rows_per_expert);
        else launch<PackedRowEncoding::SIQ350>(rows, width, first, count, output, stream, experts, rows_per_expert);
        break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

bool prepare_packed_expert_layout(PackedRows& bank, PackedRowEncoding encoding, int rows, int columns,
                                  cudaStream_t stream) {
    constexpr int Tile = 128, Interleave = 16;
    if (!bank.codes || rows <= 0 || rows % Interleave || columns <= 0 ||
        columns % Tile || columns > 2048 || bank.tile_columns) return false;
    const int row_bytes = int(code_bytes(encoding, columns)), tile_bytes = int(code_bytes(encoding, Tile));
    repack_plane<<<rows / Interleave, 256, Interleave * row_bytes, stream>>>(
        const_cast<std::uint8_t*>(bank.codes), row_bytes, tile_bytes);
    CUDA_CHECK(cudaGetLastError());
    if (bank.groups) {
        repack_plane<<<rows / Interleave, 256, Interleave * columns / 16, stream>>>(
            const_cast<std::uint8_t*>(bank.groups), columns / 16, Tile / 16);
        CUDA_CHECK(cudaGetLastError());
    }
    bank.tile_columns = Tile;
    return true;
}

cudaError_t materialize_packed_rows(PackedRows rows, PackedRowEncoding encoding, int width,
                                    int first, int count, void* output, cudaStream_t stream) {
    return materialize(rows, encoding, width, first, count, output, stream, nullptr, 0);
}

cudaError_t project_packed_sq8_narrow(PackedRows bank, const void* input, int width, int rows,
                                      int columns, int first, float* partial, void* output,
                                      cudaStream_t stream) {
    if (!bank.codes || !bank.scales || !input || (!partial && width != 256) || !output || first < 0 ||
        rows <= 0 || rows % 16 || columns < 2 || columns > 16 ||
        (width != 256 && (width < 512 || width % 512)) || (width == 256 && bank.signs))
        return cudaErrorInvalidValue;
    const auto* x = static_cast<const __nv_bfloat16*>(input);
    auto* y = static_cast<__nv_bfloat16*>(output);
    const int splits = width == 256 ? 1 : width / 512;
    const dim3 grid(rows / 16, splits);
    const auto launch = [&]<int Tiles>() {
        if (width == 256)
            packed_sq8_narrow_mma<256, 4, false, Tiles><<<grid, 128, 0, stream>>>(
                bank, x, width, rows, columns, first, partial, y);
        else if (bank.signs)
            packed_sq8_narrow_mma<512, 8, true, Tiles><<<grid, 256, 0, stream>>>(
                bank, x, width, rows, columns, first, partial, y);
        else
            packed_sq8_narrow_mma<512, 8, false, Tiles><<<grid, 256, 0, stream>>>(
                bank, x, width, rows, columns, first, partial, y);
    };
    if (columns <= 8) launch.template operator()<1>();
    else launch.template operator()<2>();
    if (width == 256) return cudaGetLastError();
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    const int size = rows * columns;
    merge_packed_sq8_narrow<<<(size + 127) / 128, 128, 0, stream>>>(
        partial, y, size, splits);
    return cudaGetLastError();
}

cudaError_t materialize_packed_experts(PackedRows rows, PackedRowEncoding encoding, int width,
                                      int rows_per_expert, const int* experts, int count,
                                      void* output, cudaStream_t stream) {
    if (!experts || rows_per_expert <= 0 || count <= 0) return cudaErrorInvalidValue;
    return materialize(rows, encoding, width, 0, rows_per_expert * count, output, stream,
                       experts, rows_per_expert);
}

cudaError_t project_packed_routed_bf16(PackedRows bank, PackedRowEncoding format, const void* input,
                                      int width, int rows, const int* experts, int count, int paths,
                                      void* output, cudaStream_t stream) {
    if (!bank.codes || !bank.scales || !input || !experts || !output ||
        rows <= 0 || count <= 0 || paths <= 0 || width <= 0 || width % 512)
        return cudaErrorInvalidValue;
    const auto run = [&]<PackedRowEncoding Encoding, int Width>() {
        const auto* x = static_cast<const __nv_bfloat16*>(input);
        auto* y = static_cast<__nv_bfloat16*>(output);
        const int blocks = (rows * count + 3) / 4;
        if (bank.signs)
            packed_routed_bf16<Encoding, Width, true><<<blocks,128,0,stream>>>(bank,x,experts,width,rows,count,paths,y);
        else
            packed_routed_bf16<Encoding, Width, false><<<blocks,128,0,stream>>>(bank,x,experts,width,rows,count,paths,y);
    };
    const auto dispatch = [&]<PackedRowEncoding Encoding>() {
        if (width == 512) run.template operator()<Encoding, 512>();
        else if (width == 2048) run.template operator()<Encoding, 2048>();
        else run.template operator()<Encoding, 0>();
    };
    switch (format) {
    case PackedRowEncoding::SQ4: dispatch.template operator()<PackedRowEncoding::SQ4>(); break;
    case PackedRowEncoding::SQ5: dispatch.template operator()<PackedRowEncoding::SQ5>(); break;
    case PackedRowEncoding::SQ6: dispatch.template operator()<PackedRowEncoding::SQ6>(); break;
    case PackedRowEncoding::SQ8: dispatch.template operator()<PackedRowEncoding::SQ8>(); break;
    case PackedRowEncoding::SIQ425: dispatch.template operator()<PackedRowEncoding::SIQ425>(); break;
    case PackedRowEncoding::SIQ300: dispatch.template operator()<PackedRowEncoding::SIQ300>(); break;
    case PackedRowEncoding::SIQ350: dispatch.template operator()<PackedRowEncoding::SIQ350>(); break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t prepare_packed_a16(const void* input, const std::int8_t* signs, float* output,
                               int width, int columns, cudaStream_t stream,
                               PackedA16Preparation preparation) {
    if (!input || !output || width <= 0 || columns <= 0 || (signs && width % 512))
        return cudaErrorInvalidValue;
    const dim3 grid((width + 2047) / 2048, columns);
    const auto* values = static_cast<const __nv_bfloat16*>(input);
    if (preparation == PackedA16Preparation::Independent)
        return pdl::launch_dependent({grid, 128, 0, stream}, prepare_a16<PackedA16Preparation::Independent>,
                                     values, signs, output, width, columns, nullptr, columns, false);
    if (preparation == PackedA16Preparation::Dependent)
        return pdl::launch_dependent({grid, 128, 0, stream}, prepare_a16<PackedA16Preparation::Dependent>,
                                     values, signs, output, width, columns, nullptr, columns, false);
    prepare_a16<PackedA16Preparation::Serial><<<grid, 128, 0, stream>>>(values, signs, output, width, columns, nullptr, columns, false);
    return cudaGetLastError();
}

// Four contiguous verifier columns share the packed row and its scale.
// blockIdx.y selects a group of four columns, so wider inputs still take one launch.
template<PackedRowEncoding Encoding, bool AlignedSq6, int Columns = 4>
__global__ void packed_four_columns(PackedRows bank, const float* x, int width, int rows,
                                    int first, __nv_bfloat16* output) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    x += std::int64_t(blockIdx.y) * Columns * width;
    output += std::int64_t(blockIdx.y) * Columns * rows;
    float even[Columns]{}, odd[Columns]{};
    for (int k = lane * 8; k < width; k += 256) {
        int weights[8];
        if constexpr (AlignedSq6) sq6_row_octet(bank, first + row, k, width, weights);
        else packed_octet<Encoding>(bank, first + row, k, width, weights);
        #pragma unroll
        for (int c = 0; c < Columns; ++c) {
            const auto* input = reinterpret_cast<const float2*>(x + c * width + k);
            const float2 values[4] = {input[0], input[1], input[2], input[3]};
            accumulate_octet(weights, values, even[c], odd[c]);
        }
    }
    const float scale = __bfloat162float(static_cast<const __nv_bfloat16*>(bank.scales)[first+row]);
    #pragma unroll
    for (int c = 0; c < Columns; ++c) {
        float sum = even[c] + odd[c];
        #pragma unroll
        for (int stride = 16; stride; stride /= 2) sum += __shfl_down_sync(0xffffffffu,sum,stride);
        if (lane == 0) output[c * rows + row] = __float2bfloat16_rn(sum * scale);
    }
}

// Wide rows of a short bank: eight warps split one row's K range, so the serial walk along
// the row is an eighth as long. blockIdx.y selects the group of four columns.
template<PackedRowEncoding Encoding, bool AlignedSq6>
__global__ void packed_four_columns_split(PackedRows bank, const float* x, int width, int rows,
                                          int first, __nv_bfloat16* output) {
    constexpr int kWarps = 8;
    __shared__ float partial[kWarps][4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int row = blockIdx.x;
    x += std::int64_t(blockIdx.y) * 4 * width;
    output += std::int64_t(blockIdx.y) * 4 * rows;
    float even[4]{}, odd[4]{};
    for (int k = lane * 8 + warp * 256; k < width; k += 256 * kWarps) {
        int weights[8];
        if constexpr (AlignedSq6) sq6_row_octet(bank, first + row, k, width, weights);
        else packed_octet<Encoding>(bank, first + row, k, width, weights);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const auto* input = reinterpret_cast<const float2*>(x + c * width + k);
            const float2 values[4] = {input[0], input[1], input[2], input[3]};
            accumulate_octet(weights, values, even[c], odd[c]);
        }
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float sum = even[c] + odd[c];
        #pragma unroll
        for (int stride = 16; stride; stride /= 2) sum += __shfl_down_sync(0xffffffffu,sum,stride);
        if (lane == 0) partial[warp][c] = sum;
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        float sum = 0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) sum += partial[w][threadIdx.x];
        const float scale = __bfloat162float(static_cast<const __nv_bfloat16*>(bank.scales)[first+row]);
        output[threadIdx.x * rows + row] = __float2bfloat16_rn(sum * scale);
    }
}

namespace {
// H512 produces an FP32 activation. Use two of the eight MMA columns per
// token so rounding it to BF16 does not discard the low part of the rotation.
__global__ void split_head_input(const float* input, __nv_bfloat16* parts, int width) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= width) return;
    const int t = blockIdx.y;
    const float x = input[t * width + k];
    const auto high = __float2bfloat16_rn(x);
    parts[2 * t * width + k] = high;
    parts[(2 * t + 1) * width + k] = __float2bfloat16_rn(x - __bfloat162float(high));
}

struct CombineHeadParts {
    template<class Output>
    __device__ void store_parts(Output dest, int row, int column, float hi, float lo, float scale) const {
        dest.store(row, column / 2, (hi + lo) * scale);
    }
};
using HeadBase = detail::A16SlicedKMmaSchedule<8,8,2,Cache::ca,Cache::cg,
    detail::SlicedActivationStage::ActiveOnly,2>;
struct HeadSchedule : HeadBase {
    static constexpr int kPackedStride = kBlockK * 6 / 8 + ((kBlockK / 16 + 15) / 16) * 16;
    static constexpr int kSharedBytes = HeadBase::kSharedBytes + kStages * kBlockRows * kPackedStride;
};
// Several sequences: one CTA covers every column's two parts, so each head row is read once.
template<int Tokens>
using WideHeadBase = detail::A16SlicedKMmaSchedule<(Tokens <= 16 ? 8 : 4), Tokens, 1, Cache::ca, Cache::cg,
    detail::SlicedActivationStage::ActiveOnly, 1>;
template<int Bits, int Tokens>
struct WideHeadSchedule : WideHeadBase<Tokens> {
    using Base = WideHeadBase<Tokens>;
    static constexpr int kPackedStride = Base::kBlockK * Bits / 8 + ((Base::kBlockK / 16 + 15) / 16) * 16;
    static constexpr int kSharedBytes = Base::kSharedBytes + Base::kStages * Base::kBlockRows * kPackedStride;
};
}

namespace {
__global__ void round_head_input(const float* input, __nv_bfloat16* rounded, int width) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= width) return;
    const std::int64_t at = std::int64_t(blockIdx.y) * width + k;
    rounded[at] = __float2bfloat16_rn(input[at]);
}
template<int Bits, int Tokens>
struct RoundedHeadSchedule : detail::A16SlicedKMmaSchedule<(Tokens <= 16 ? 8 : 4), Tokens, (Tokens <= 8 ? 2 : 1),
        Cache::ca, Cache::cg, detail::SlicedActivationStage::ActiveOnly, (Tokens <= 8 ? 2 : 1)> {
    using Base = detail::A16SlicedKMmaSchedule<(Tokens <= 16 ? 8 : 4), Tokens, (Tokens <= 8 ? 2 : 1),
        Cache::ca, Cache::cg, detail::SlicedActivationStage::ActiveOnly, (Tokens <= 8 ? 2 : 1)>;
    static constexpr int kPackedStride = Base::kBlockK * Bits / 8 + ((Base::kBlockK / 16 + 15) / 16) * 16;
    static constexpr int kSharedBytes = Base::kSharedBytes + Base::kStages * Base::kBlockRows * kPackedStride;
};
template<int Bits, class Schedule>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm)
void packed_g4_siblings(PackedProjectionSet set, const __nv_bfloat16* input, int width, int columns) {
    using namespace detail;
    int block = blockIdx.x;
    int bank = 0;
    while (block >= set.rows[bank] / 16) {
        block -= set.rows[bank] / 16;
        ++bank;
    }
    const auto packed = set.bank[bank];
    const int rows = set.rows[bank];
    PquantOperands p{input, nullptr, packed.codes, packed.groups,
                     static_cast<const __nv_bfloat16*>(packed.scales), rows, width, columns};
    p.compact_output_scales = true;
    LinearBf16Output output{static_cast<__nv_bfloat16*>(set.outputs[bank]), rows};
    pquant_a16_sliced_body<false, Schedule, LinearBf16Output, LinearIdentityEpilogue,
                           PquantIdentityRows, Bits, true, true, false, false, false, true>(
        p, output, {}, {}, 0, block);
}

template<int Bits>
cudaError_t project_g4_rounded_bits(PackedRows bank, const __nv_bfloat16* rounded,
                                    int width, int rows, int columns, void* output, cudaStream_t stream) {
    using namespace detail;
    PquantOperands p{rounded,nullptr,bank.codes,bank.groups,static_cast<const __nv_bfloat16*>(bank.scales),
                     rows,width,columns};
    p.compact_output_scales = true;
    const auto launch = [&]<int Tokens>() {
        using S = RoundedHeadSchedule<Bits, Tokens>;
        constexpr auto kernel = pquant_a16_sliced_kernel<false,S,LinearBf16Output,
            LinearIdentityEpilogue,PquantIdentityRows,Bits,true,true,false,false,true>;
        const int shared = common::prepare_shared<S::kSharedBytes,kernel>();
        kernel<<<rows/16,S::kThreads,shared,stream>>>(p,{static_cast<__nv_bfloat16*>(output),rows},{},{},0);
        return cudaGetLastError();
    };
    if (columns <= 8) return launch.template operator()<8>();
    if (columns <= 16) return launch.template operator()<16>();
    return launch.template operator()<32>();
}
template<int Bits>
cudaError_t project_g4_head_rounded_bits(PackedRows bank, const float* input, void* scratch,
                                         int width, int rows, int columns, void* output, cudaStream_t stream) {
    auto* rounded = static_cast<__nv_bfloat16*>(scratch);
    round_head_input<<<dim3((width+255)/256,columns),256,0,stream>>>(input,rounded,width);
    return project_g4_rounded_bits<Bits>(bank, rounded, width, rows, columns, output, stream);
}
template<int Bits>
cudaError_t project_g4_head_wide(detail::PquantOperands p, int rows, int columns, void* output, cudaStream_t stream) {
    using namespace detail;
    const auto wide = [&]<int Tokens>() {
        using S = WideHeadSchedule<Bits, Tokens>;
        constexpr auto kernel = pquant_a16_sliced_kernel<false,S,LinearBf16Output,
            CombineHeadParts,PquantIdentityRows,Bits,true,true,false,false,true>;
        const int shared = common::prepare_shared<S::kSharedBytes,kernel>();
        kernel<<<rows/16,S::kThreads,shared,stream>>>(p,{static_cast<__nv_bfloat16*>(output),rows},{},{},0);
        return cudaGetLastError();
    };
    if (columns <= 8) return wide.template operator()<16>();
    if (columns <= 16) return wide.template operator()<32>();
    return wide.template operator()<64>();
}
}

cudaError_t project_g4_head_rounded(PackedRows bank, int bits, const float* input, void* scratch,
                                    int width, int rows, int columns, void* output, cudaStream_t stream) {
    if (!bank.codes || !bank.groups || !bank.scales || bank.tile_columns || !input || !scratch || !output ||
        width % HeadSchedule::kBlockK || rows % 16 || columns < 1 || columns > 32 || (bits != 4 && bits != 6))
        return cudaErrorInvalidValue;
    return bits == 4 ? project_g4_head_rounded_bits<4>(bank, input, scratch, width, rows, columns, output, stream)
                     : project_g4_head_rounded_bits<6>(bank, input, scratch, width, rows, columns, output, stream);
}

cudaError_t round_columns_bf16(const float* input, void* output, int width, int columns, cudaStream_t stream) {
    if (!input || !output || width <= 0 || columns < 1) return cudaErrorInvalidValue;
    round_head_input<<<dim3((width+255)/256,columns),256,0,stream>>>(input,static_cast<__nv_bfloat16*>(output),width);
    return cudaGetLastError();
}

cudaError_t project_g4_rounded(PackedRows bank, int bits, const void* rounded, int width, int rows, int columns,
                               void* output, cudaStream_t stream) {
    if (!bank.codes || !bank.groups || !bank.scales || bank.tile_columns || !rounded || !output ||
        width % HeadSchedule::kBlockK || rows % 16 || columns < 1 || columns > 32 || bits < 4 || bits > 6)
        return cudaErrorInvalidValue;
    const auto* x = static_cast<const __nv_bfloat16*>(rounded);
    return bits == 4 ? project_g4_rounded_bits<4>(bank, x, width, rows, columns, output, stream)
         : bits == 5 ? project_g4_rounded_bits<5>(bank, x, width, rows, columns, output, stream)
                     : project_g4_rounded_bits<6>(bank, x, width, rows, columns, output, stream);
}

cudaError_t project_g4_rounded_set(const PackedProjectionSet& set, int bits, const void* rounded,
                                   int width, int columns, cudaStream_t stream) {
    if (set.count < 2 || set.count > 4 || !rounded || width <= 0 || width % HeadSchedule::kBlockK ||
        columns < 2 || columns > 32 || bits < 4 || bits > 6)
        return cudaErrorInvalidValue;
    int blocks = 0;
    for (int i = 0; i < set.count; ++i) {
        const auto& packed = set.bank[i];
        if (!packed.codes || !packed.groups || !packed.scales || packed.tile_columns ||
            !set.outputs[i] || set.rows[i] <= 0 || set.rows[i] % 16)
            return cudaErrorInvalidValue;
        blocks += set.rows[i] / 16;
    }
    const auto tokens = [&]<int Bits, int Tokens>() {
        using Schedule = RoundedHeadSchedule<Bits, Tokens>;
        constexpr auto kernel = packed_g4_siblings<Bits, Schedule>;
        const int shared = common::prepare_shared<Schedule::kSharedBytes, kernel>();
        kernel<<<blocks, Schedule::kThreads, shared, stream>>>(
            set, static_cast<const __nv_bfloat16*>(rounded), width, columns);
        return cudaGetLastError();
    };
    // The same schedules as project_g4_rounded, so a set matches its banks projected one by one.
    const auto launch = [&]<int Bits>() {
        if (columns <= 8) return tokens.template operator()<Bits, 8>();
        if (columns <= 16) return tokens.template operator()<Bits, 16>();
        return tokens.template operator()<Bits, 32>();
    };
    if (bits == 4) return launch.template operator()<4>();
    if (bits == 5) return launch.template operator()<5>();
    return launch.template operator()<6>();
}

cudaError_t project_sq4_g4_head(PackedRows bank, const float* input, void* scratch,
                                int width, int rows, int columns, void* output, cudaStream_t stream) {
    using namespace detail;
    if (!bank.codes || !bank.groups || !bank.scales || bank.tile_columns || !input || !scratch || !output ||
        width % HeadSchedule::kBlockK || rows % 16 || columns < 2 || columns > 32)
        return cudaErrorInvalidValue;
    auto* parts = static_cast<__nv_bfloat16*>(scratch);
    split_head_input<<<dim3((width+255)/256,columns),256,0,stream>>>(input,parts,width);
    PquantOperands p{parts,nullptr,bank.codes,bank.groups,static_cast<const __nv_bfloat16*>(bank.scales),
                     rows,width,2*columns};
    p.compact_output_scales = true;
    return project_g4_head_wide<4>(p, rows, columns, output, stream);
}

cudaError_t project_sq6_g4_head(PackedRows bank, const float* input, void* scratch,
                                int width, int rows, int columns, void* output, cudaStream_t stream) {
    using namespace detail;
    if (!bank.codes || !bank.groups || !bank.scales || bank.tile_columns || !input || !scratch || !output ||
        width % HeadSchedule::kBlockK || rows % 16 || columns < 1 || columns > 32)
        return cudaErrorInvalidValue;
    auto* parts = static_cast<__nv_bfloat16*>(scratch);
    split_head_input<<<dim3((width+255)/256,columns),256,0,stream>>>(input,parts,width);
    PquantOperands p{parts,nullptr,bank.codes,bank.groups,static_cast<const __nv_bfloat16*>(bank.scales),
                     rows,width,2*columns};
    p.compact_output_scales = true;
    if (columns > 4) return project_g4_head_wide<6>(p, rows, columns, output, stream);
    constexpr auto kernel = pquant_a16_sliced_kernel<false,HeadSchedule,LinearBf16Output,
        CombineHeadParts,PquantIdentityRows,6,true,true,false,false,true>;
    kernel<<<rows/16,HeadSchedule::kThreads,0,stream>>>(p,{static_cast<__nv_bfloat16*>(output),rows},{},{},0);
    return cudaGetLastError();
}

namespace {
template<int Tokens>
using RoundedHeadBase = detail::A16SlicedKMmaSchedule<(Tokens <= 16 ? 8 : 4), Tokens, (Tokens <= 8 ? 2 : 1),
    Cache::ca, Cache::cg, detail::SlicedActivationStage::ActiveOnly, (Tokens <= 8 ? 2 : 1)>;
}

cudaError_t project_sq8_head(PackedRows bank, const void* channel_scales, const float* input, void* scratch,
                             int width, int rows, int columns, void* output, cudaStream_t stream, bool rounded) {
    using namespace detail;
    if (!bank.codes || !channel_scales || bank.tile_columns || !input || !scratch || !output ||
        width % HeadSchedule::kBlockK || rows % 128 || columns < 1 || columns > 32)
        return cudaErrorInvalidValue;
    auto* parts = static_cast<__nv_bfloat16*>(scratch);
    auto* out = static_cast<__nv_bfloat16*>(output);
    // The unpacked kernels read output scales in the M128 channel layout; compact scales are
    // honored only by the packed G4 instantiations.
    const auto* scales = static_cast<const __nv_bfloat16*>(channel_scales);
    if (rounded) {
        round_head_input<<<dim3((width+255)/256,columns),256,0,stream>>>(input,parts,width);
        PquantOperands p{parts,nullptr,bank.codes,nullptr,scales,rows,width,columns};
        const auto launch = [&]<int Tokens>() {
            using S = RoundedHeadBase<Tokens>;
            constexpr auto kernel = pquant_a16_sliced_kernel<false,S,LinearBf16Output,LinearIdentityEpilogue,PquantIdentityRows>;
            const int shared = common::prepare_shared<S::kSharedBytes,kernel>();
            kernel<<<rows/16,S::kThreads,shared,stream>>>(p,{out,rows},{},{},0);
            return cudaGetLastError();
        };
        if (columns <= 8) return launch.template operator()<8>();
        if (columns <= 16) return launch.template operator()<16>();
        return launch.template operator()<32>();
    }
    split_head_input<<<dim3((width+255)/256,columns),256,0,stream>>>(input,parts,width);
    PquantOperands p{parts,nullptr,bank.codes,nullptr,scales,rows,width,2*columns};
    if (columns > 4) {
        const auto wide = [&]<int Tokens>() {
            using S = WideHeadBase<Tokens>;
            constexpr auto kernel = pquant_a16_sliced_kernel<false,S,LinearBf16Output,CombineHeadParts,PquantIdentityRows>;
            const int shared = common::prepare_shared<S::kSharedBytes,kernel>();
            kernel<<<rows/16,S::kThreads,shared,stream>>>(p,{out,rows},{},{},0);
            return cudaGetLastError();
        };
        if (columns <= 8) return wide.template operator()<16>();
        if (columns <= 16) return wide.template operator()<32>();
        return wide.template operator()<64>();
    }
    constexpr auto kernel = pquant_a16_sliced_kernel<false,HeadBase,LinearBf16Output,CombineHeadParts,PquantIdentityRows>;
    kernel<<<rows/16,HeadBase::kThreads,0,stream>>>(p,{out,rows},{},{},0);
    return cudaGetLastError();
}

cudaError_t project_packed_a16_four(PackedRows bank, PackedRowEncoding encoding, const float* x,
                                    int width, int rows, int first, void* output, cudaStream_t stream,
                                    int columns) {
    if (!x || !output || !bank.codes || !bank.scales || width <= 0 || width % 8 || rows <= 0 || first < 0 ||
        columns < 2 || (columns > 4 && columns % 4))
        return cudaErrorInvalidValue;
    const auto launch = [&]<PackedRowEncoding E, bool AlignedSq6 = false>() {
        // Two or three columns (a short verifier window): one group of that width.
        if (columns == 2) {
            packed_four_columns<E, AlignedSq6, 2><<<dim3((rows+3)/4,1),128,0,stream>>>(bank,x,width,rows,first,static_cast<__nv_bfloat16*>(output));
            return cudaGetLastError();
        }
        if (columns == 3) {
            packed_four_columns<E, AlignedSq6, 3><<<dim3((rows+3)/4,1),128,0,stream>>>(bank,x,width,rows,first,static_cast<__nv_bfloat16*>(output));
            return cudaGetLastError();
        }
        if (width >= 4096 && rows <= 1024)
            packed_four_columns_split<E, AlignedSq6><<<dim3(rows,columns/4),256,0,stream>>>(bank,x,width,rows,first,static_cast<__nv_bfloat16*>(output));
        else
            packed_four_columns<E, AlignedSq6><<<dim3((rows+3)/4,columns/4),128,0,stream>>>(bank,x,width,rows,first,static_cast<__nv_bfloat16*>(output));
        return cudaGetLastError();
    };
    switch (encoding) {
    case PackedRowEncoding::SQ4: return launch.template operator()<PackedRowEncoding::SQ4>();
    case PackedRowEncoding::SQ5: return launch.template operator()<PackedRowEncoding::SQ5>();
    case PackedRowEncoding::SQ6:
        if (!bank.tile_columns && width % 16 == 0 &&
            reinterpret_cast<std::uintptr_t>(bank.codes) % alignof(std::uint16_t) == 0)
            return launch.template operator()<PackedRowEncoding::SQ6, true>();
        return launch.template operator()<PackedRowEncoding::SQ6>();
    case PackedRowEncoding::SQ8: return launch.template operator()<PackedRowEncoding::SQ8>();
    case PackedRowEncoding::SIQ425: return launch.template operator()<PackedRowEncoding::SIQ425>();
    case PackedRowEncoding::SIQ300: return launch.template operator()<PackedRowEncoding::SIQ300>();
    case PackedRowEncoding::SIQ350: return launch.template operator()<PackedRowEncoding::SIQ350>();
    default: return cudaErrorInvalidValue;
    }
}

cudaError_t project_packed_a16(PackedRows bank, PackedRowEncoding encoding, const float* input,
                               int width, int rows, int first, int paths, const int* experts,
                               bool broadcast_input, void* output, cudaStream_t stream,
                               bool dependent) {
    if (!input || !output || !bank.codes || !bank.scales || width <= 0 || width % 8 || rows <= 0 || paths <= 0 || first < 0)
        return cudaErrorInvalidValue;
    const auto launch_dot = [&]<PackedRowEncoding E, bool AlignedSq6 = false> {
        const dim3 grid((rows + 3) / 4, paths);
        auto* dest = static_cast<__nv_bfloat16*>(output);
        if (dependent)
            return pdl::launch_dependent({grid, 128, 0, stream}, packed_dot<E, AlignedSq6, true>,
                                         bank, input, width, rows, first, experts, broadcast_input, dest);
        packed_dot<E, AlignedSq6><<<grid, 128, 0, stream>>>(
            bank, input, width, rows, first, experts, broadcast_input, dest);
        return cudaGetLastError();
    };
    switch (encoding) {
    case PackedRowEncoding::SQ4: return launch_dot.template operator()<PackedRowEncoding::SQ4>();
    case PackedRowEncoding::SQ5: return launch_dot.template operator()<PackedRowEncoding::SQ5>();
    case PackedRowEncoding::SQ6:
        if (!bank.tile_columns && width % 16 == 0 &&
            reinterpret_cast<std::uintptr_t>(bank.codes) % alignof(std::uint16_t) == 0)
            return launch_dot.template operator()<PackedRowEncoding::SQ6, true>();
        return launch_dot.template operator()<PackedRowEncoding::SQ6>();
    case PackedRowEncoding::SQ8: return launch_dot.template operator()<PackedRowEncoding::SQ8>();
    case PackedRowEncoding::SIQ425: return launch_dot.template operator()<PackedRowEncoding::SIQ425>();
    case PackedRowEncoding::SIQ300: return launch_dot.template operator()<PackedRowEncoding::SIQ300>();
    case PackedRowEncoding::SIQ350: return launch_dot.template operator()<PackedRowEncoding::SIQ350>();
    default: return cudaErrorInvalidValue;
    }
}

cudaError_t packed_hc_norm_rotate(PackedHcRead args, cudaStream_t stream) {
    hc_normalize_rotate_a16<false><<<kHcStreams, kHcThreads, 0, stream>>>(args);
    return cudaGetLastError();
}

// 2-4 columns: one warp per router row with all of its weight loads in flight (the 16-row MMA tiles give only
// 17 blocks for the 257-row router).
template <int Columns>
__global__ __launch_bounds__(256) void router_logits_vector(const __nv_bfloat16* __restrict__ w,
                                                            const __nv_bfloat16* __restrict__ x,
                                                            __nv_bfloat16* __restrict__ y, int rows) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    uint4 weights[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) weights[i] = *reinterpret_cast<const uint4*>(w + std::int64_t(row) * 2048 + (i * 32 + lane) * 8);
    float acc[Columns]{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned wp[4] = {weights[i].x, weights[i].y, weights[i].z, weights[i].w};
        #pragma unroll
        for (int c = 0; c < Columns; ++c) {
            const uint4 in = *reinterpret_cast<const uint4*>(x + c * 2048 + (i * 32 + lane) * 8);
            const unsigned xp[4] = {in.x, in.y, in.z, in.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 a = common::bf16x2_bits_to_float2(wp[j]), b = common::bf16x2_bits_to_float2(xp[j]);
                acc[c] = fmaf(a.x, b.x, acc[c]);
                acc[c] = fmaf(a.y, b.y, acc[c]);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < Columns; ++c) {
        const float v = common::warp_reduce_sum(acc[c]);
        if (!lane) y[c * rows + row] = __float2bfloat16_rn(v);
    }
}

cudaError_t router_logits_mma(const void* weights, const void* input, void* output, int rows,
                              int width, int columns, cudaStream_t stream) {
    if (width != 2048 || rows <= 0 || columns <= 0) return cudaErrorInvalidValue;
    const auto* w = static_cast<const __nv_bfloat16*>(weights);
    const auto* x = static_cast<const __nv_bfloat16*>(input);
    auto* y = static_cast<__nv_bfloat16*>(output);
    const int row_tiles = (rows + 15) / 16;
    if (columns >= 2 && columns <= 4) {
        const int blocks = (rows + 7) / 8;
        if (columns == 2) router_logits_vector<2><<<blocks, 256, 0, stream>>>(w, x, y, rows);
        else if (columns == 3) router_logits_vector<3><<<blocks, 256, 0, stream>>>(w, x, y, rows);
        else router_logits_vector<4><<<blocks, 256, 0, stream>>>(w, x, y, rows);
        return cudaGetLastError();
    }
    if (columns <= 16) {
        router_logits_kernel<2><<<dim3(row_tiles, (columns + 15) / 16), 256, 0, stream>>>(w, x, y, rows, columns);
    } else {
        router_logits_kernel<4><<<dim3(row_tiles, (columns + 31) / 32), 256, 0, stream>>>(w, x, y, rows, columns);
    }
    return cudaGetLastError();
}

// The pipeline kernels need BF16 MMA. Programmatic dependent launch overlaps their stages where the
// device supports it; elsewhere pdl::launch_dependent keeps ordinary stream order.
bool supports_packed_hc_pipeline(const DeviceCapabilities& device) {
    // The pipeline needs BF16 MMA. Programmatic dependent launch only overlaps its stages:
    // without it, launch_dependent orders them on the stream, and the column chain has a
    // non-TMA schedule.
    return device.capability >= 80;
}

cudaError_t packed_hc_pipelined(PackedHcRead args, cudaStream_t stream, int columns) {
    if (columns > kHcFusedColumns && args.rotation) return hc_columns_chain(args, stream, columns);
    if (columns <= kHcFusedColumns) {
        // The decode kernels already fuse residual update, norm, rotation and the per-stream
        // down/inject partials; one grid row per column keeps their weight rows L2-resident.
        // For multiple columns, each warp processes two rows to reduce the number of CTAs.
        // A programmatic dependent: each CTA loads its SQ8 rows while the producer finishes.
        const auto status = columns > 1
            ? pdl::launch_dependent({dim3(kHcDownBlocks / 2, columns), 256, 0, stream}, hc_stream_down<2>, args)
            : pdl::launch_dependent({dim3(kHcDownBlocks, columns), 256, 0, stream}, hc_stream_down<1>, args);
        if (status != cudaSuccess) return status;
        if (columns > 1)
            return pdl::launch_dependent({dim3(kHcWidth / 8), 256, 0, stream}, hc_up_mix_mma_cols, args, columns);
        bound_hc_read_ahead(args.read_ahead);
        return pdl::launch_dependent({dim3(kHcReadAheadTiles, columns), 256, 0, stream}, hc_up_mix_mma, args);
    }
    hc_normalize_rotate_a16<true, true><<<dim3(kHcStreams, columns), kHcThreads, 0, stream>>>(args);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    const auto grouped_down = [&]<int Columns>() {
        return pdl::launch_dependent({dim3((kHcRank + kHcStreams) / 2), 128, 0, stream},
                                     hc_down_inject_a16<false, Columns, 2>, args);
    };
    if (columns == 2) status = grouped_down.template operator()<2>();
    else if (columns == 3) status = grouped_down.template operator()<3>();
    else if (columns == 4) status = grouped_down.template operator()<4>();
    else if (columns == 5) status = grouped_down.template operator()<5>();
    else if (columns == 6) status = grouped_down.template operator()<6>();
    else if (columns == 7) status = grouped_down.template operator()<7>();
    else if (columns == 8) status = grouped_down.template operator()<8>();
    else
        status = pdl::launch_dependent({dim3(kHcRank + kHcStreams, columns), 128, 0, stream},
                                       hc_down_inject_a16<true>, args);
    if (status != cudaSuccess) return status;
    if (columns <= 8)
        return pdl::launch_dependent({kHcWidth / 4, 128, 0, stream}, hc_up_mix_small, args, columns);
    return pdl::launch_dependent({dim3(kHcWidth / 4, columns), 256, 0, stream}, hc_up_mix_half_warp<true>,
        args.up, static_cast<const __nv_bfloat16*>(args.low_rank),
        static_cast<const __nv_bfloat16*>(args.normalized), static_cast<__nv_bfloat16*>(args.output));
}

cudaError_t packed_hc_up_mix(PackedRows weights, const void* low_rank, const void* normalized,
                             void* output, cudaStream_t stream) {
    hc_up_mix_a16<<<kHcWidth / 2, kHcThreads, 0, stream>>>(weights,
        static_cast<const __nv_bfloat16*>(low_rank), static_cast<const __nv_bfloat16*>(normalized),
        static_cast<__nv_bfloat16*>(output));
    return cudaGetLastError();
}

// Kernel selection for the fused narrow MoE: every routed codec, shared experts in SQ4-SQ8.
#define SHIFTER_MOE_ROUTED_CODECS(X) X(SQ4) X(SQ5) X(SQ6) X(SQ8) X(SIQ425) X(SIQ300) X(SIQ350)
template<bool Dependent, bool Batched, PackedRowEncoding Shared>
auto moe_gate_kernel_for(PackedRowEncoding routed) {
    using Kernel = decltype(&moe_gate_up_a16<PackedRowEncoding::SQ4, Dependent, Batched, Shared>);
    switch (routed) {
#define SHIFTER_MOE_CASE(E) case PackedRowEncoding::E: return Kernel(&moe_gate_up_a16<PackedRowEncoding::E, Dependent, Batched, Shared>);
        SHIFTER_MOE_ROUTED_CODECS(SHIFTER_MOE_CASE)
#undef SHIFTER_MOE_CASE
        default: return Kernel(nullptr);
    }
}
// Output rows per down-projection CTA. A dependent launch preloads four rows per path during the gate
// projection; otherwise CTAs of two rows retire sooner and keep the weight stream fuller.
constexpr int moe_down_rows_per_cta(bool dependent, bool batched) { return dependent || batched ? 4 : 2; }
template<bool Dependent, bool Batched, PackedRowEncoding Shared>
auto moe_down_kernel_for(PackedRowEncoding routed) {
    using Kernel = decltype(&moe_down_a16<Dependent, 4, Batched, Shared, PackedRowEncoding::SQ5>);
    switch (routed) {
#define SHIFTER_MOE_CASE(E) case PackedRowEncoding::E: return Kernel(&moe_down_a16<Dependent, moe_down_rows_per_cta(Dependent, Batched), Batched, Shared, PackedRowEncoding::E>);
        SHIFTER_MOE_ROUTED_CODECS(SHIFTER_MOE_CASE)
#undef SHIFTER_MOE_CASE
        default: return Kernel(nullptr);
    }
}
#define SHIFTER_MOE_SHARED_SWITCH(SELECT)                                                        \
    switch (shared) {                                                                           \
        case PackedRowEncoding::SQ4: return SELECT<Dependent, Batched, PackedRowEncoding::SQ4>(routed); \
        case PackedRowEncoding::SQ5: return SELECT<Dependent, Batched, PackedRowEncoding::SQ5>(routed); \
        case PackedRowEncoding::SQ6: return SELECT<Dependent, Batched, PackedRowEncoding::SQ6>(routed); \
        case PackedRowEncoding::SQ8: return SELECT<Dependent, Batched, PackedRowEncoding::SQ8>(routed); \
        default: return decltype(SELECT<Dependent, Batched, PackedRowEncoding::SQ8>(routed))(nullptr); \
    }
template<bool Dependent, bool Batched>
auto moe_gate_kernel(PackedRowEncoding routed, PackedRowEncoding shared) { SHIFTER_MOE_SHARED_SWITCH(moe_gate_kernel_for) }
template<bool Dependent, bool Batched>
auto moe_down_kernel(PackedRowEncoding routed, PackedRowEncoding shared) { SHIFTER_MOE_SHARED_SWITCH(moe_down_kernel_for) }
#undef SHIFTER_MOE_SHARED_SWITCH
#undef SHIFTER_MOE_ROUTED_CODECS

cudaError_t project_packed_moe_a16(const PackedMoeDecodeWeights& weights, const void* input,
                                  const int* experts, const float* coefficients, const float* shared_coefficient,
                                  int width, int intermediate, float* gate_input, void* activated,
                                  float* down_input, void* output, cudaStream_t stream, bool dependent, int columns) {
    using Mode = PackedA16Preparation;
    if (!input || !experts || !coefficients || !shared_coefficient ||
        !gate_input || !activated || !down_input || !output ||
        columns < 1 || columns > 8 || width != 2048 || intermediate != 512)
        return cudaErrorInvalidValue;
    using GateKernel = void (*)(PackedMoeDecodeWeights, const float*, const int*, int, int, __nv_bfloat16*);
    using DownKernel = void (*)(PackedMoeDecodeWeights, const float*, const int*, const float*, const float*,
                                int, int, __nv_bfloat16*);
    // Gate/up and down are chosen independently: any routed codec for each, any shared codec.
    const auto launch = [&]<bool Dependent, bool Batched>() -> cudaError_t {
        const auto gate = moe_gate_kernel<Dependent, Batched>(weights.gate_encoding, weights.shared_encoding);
        const auto down = moe_down_kernel<Dependent, Batched>(weights.down_encoding, weights.shared_encoding);
        if (!gate || !down) return cudaErrorInvalidValue;
        const dim3 gu_prep((width + 2047) / 2048, 2, columns), dn_prep((intermediate + 2047) / 2048, 9, columns);
        const int gate_threads = columns == 1 ? 256 : 128;
        const int gate_tiles = intermediate / (gate_threads / 32);
        const dim3 gu_grid = Batched ? dim3(columns, 9, gate_tiles) : dim3(gate_tiles, 9);
        constexpr int down_rows = moe_down_rows_per_cta(Dependent, Batched);
        const dim3 dn_grid = Batched ? dim3(columns, 1, width / down_rows) : dim3(width / down_rows);
        const auto* x = static_cast<const __nv_bfloat16*>(input);
        auto* a = static_cast<__nv_bfloat16*>(activated);
        auto* out = static_cast<__nv_bfloat16*>(output);
        const auto* gate_signs = weights.routed_gate_up.signs;
        const auto* shared_gate_signs = weights.shared_gate.signs;
        const auto* down_signs = weights.routed_down.signs;
        const auto* shared_down_signs = weights.shared_down.signs;
        if constexpr (Dependent) {
            auto status = pdl::launch_dependent({gu_prep, 128, 0, stream}, prepare_a16<Mode::Independent,Batched>,
                x, gate_signs, gate_input, width, 2, shared_gate_signs, 1, true);
            if (status != cudaSuccess) return status;
            status = pdl::launch_dependent({gu_grid, gate_threads, 0, stream}, gate,
                weights, static_cast<const float*>(gate_input), experts, width, intermediate, a);
            if (status != cudaSuccess) return status;
            status = pdl::launch_dependent({dn_prep, 128, 0, stream}, prepare_a16<Mode::Dependent,Batched>,
                a, down_signs, down_input, intermediate, 9, shared_down_signs, 8, false);
            if (status != cudaSuccess) return status;
            return pdl::launch_dependent({dn_grid, 288, 0, stream}, down,
                weights, static_cast<const float*>(down_input), experts, coefficients, shared_coefficient, width, intermediate, out);
        } else {
            prepare_a16<Mode::Serial,Batched><<<gu_prep, 128, 0, stream>>>(
                x, gate_signs, gate_input, width, 2, shared_gate_signs, 1, true);
            gate<<<gu_grid, gate_threads, 0, stream>>>(weights, gate_input, experts, width, intermediate, a);
            prepare_a16<Mode::Serial,Batched><<<dn_prep, 128, 0, stream>>>(
                a, down_signs, down_input, intermediate, 9, shared_down_signs, 8, false);
            down<<<dn_grid, 288, 0, stream>>>(
                weights, down_input, experts, coefficients, shared_coefficient, width, intermediate, out);
            return cudaGetLastError();
        }
    };
    if (columns > 1) return dependent ? launch.template operator()<true, true>() : launch.template operator()<false, true>();
    return dependent ? launch.template operator()<true, false>() : launch.template operator()<false, false>();
}

// Kernel selection for the INT8 narrow MoE: every routed codec, shared experts in SQ4-SQ8.
#define SHIFTER_MOE_A8N_ROUTED(X) X(SQ4) X(SQ5) X(SQ6) X(SQ8) X(SIQ425) X(SIQ300) X(SIQ350)
#define SHIFTER_MOE_A8N_SELECT(NAME, KERNEL)                                                        \
    template<PackedRowEncoding Shared, bool Dependent>                                              \
    auto NAME##_for(PackedRowEncoding routed) {                                                     \
        using Kernel = decltype(&KERNEL<PackedRowEncoding::SQ4, Shared, Dependent>);                \
        switch (routed) {                                                                           \
            SHIFTER_MOE_A8N_ROUTED(SHIFTER_MOE_A8N_CASE_##NAME)                                     \
            default: return Kernel(nullptr);                                                        \
        }                                                                                           \
    }                                                                                               \
    template<bool Dependent>                                                                        \
    auto NAME(PackedRowEncoding routed, PackedRowEncoding shared) {                                 \
        switch (shared) {                                                                           \
            case PackedRowEncoding::SQ4: return NAME##_for<PackedRowEncoding::SQ4, Dependent>(routed); \
            case PackedRowEncoding::SQ5: return NAME##_for<PackedRowEncoding::SQ5, Dependent>(routed); \
            case PackedRowEncoding::SQ6: return NAME##_for<PackedRowEncoding::SQ6, Dependent>(routed); \
            case PackedRowEncoding::SQ8: return NAME##_for<PackedRowEncoding::SQ8, Dependent>(routed); \
            default: return decltype(NAME##_for<PackedRowEncoding::SQ8, Dependent>(routed))(nullptr); \
        }                                                                                           \
    }
#define SHIFTER_MOE_A8N_CASE_moe_a8n_gate(E) \
    case PackedRowEncoding::E: return Kernel(&moe_a8n::gate_up<PackedRowEncoding::E, Shared, Dependent>);
#define SHIFTER_MOE_A8N_CASE_moe_a8n_down(E) \
    case PackedRowEncoding::E: return Kernel(&moe_a8n::down<PackedRowEncoding::E, Shared, Dependent>);
SHIFTER_MOE_A8N_SELECT(moe_a8n_gate, moe_a8n::gate_up)
SHIFTER_MOE_A8N_SELECT(moe_a8n_down, moe_a8n::down)
#undef SHIFTER_MOE_A8N_CASE_moe_a8n_gate
#undef SHIFTER_MOE_A8N_CASE_moe_a8n_down
#undef SHIFTER_MOE_A8N_SELECT
#undef SHIFTER_MOE_A8N_ROUTED

cudaError_t project_packed_moe_a8n(const PackedMoeDecodeWeights& weights, const void* input,
                                   const int* experts, const float* coefficients, const float* shared_coefficient,
                                   int width, int intermediate, void* gate_input, void* activated,
                                   void* down_input, void* output, cudaStream_t stream, bool dependent, int columns,
                                   bool prepared) {
    using Mode = PackedA16Preparation;
    if (!input || !experts || !coefficients || !shared_coefficient || !gate_input || !activated || !down_input ||
        !output || columns < 1 || columns > 8 || width != moe_a8n::kWidth || intermediate != moe_a8n::kIntermediate)
        return cudaErrorInvalidValue;
    const auto gate_x = group::channel_quant_storage(gate_input, 2 * columns, width);
    const auto down_x = group::channel_quant_storage(down_input, 9 * columns, intermediate);
    const auto* x = static_cast<const __nv_bfloat16*>(input);
    auto* a = static_cast<__nv_bfloat16*>(activated);
    auto* out = static_cast<__nv_bfloat16*>(output);
    const auto* gate_signs = weights.routed_gate_up.signs;
    const auto* shared_gate_signs = weights.shared_gate.signs;
    const auto* down_signs = weights.routed_down.signs;
    const auto* shared_down_signs = weights.shared_down.signs;
    const int slots = 9 * columns;
    const dim3 gu_prep(columns, 2), gu_grid(8 * columns + 1, intermediate / 8), dn_prep((slots + 3) / 4), dn_grid(width / 8);
    const auto launch = [&]<bool Dependent>() -> cudaError_t {
        const auto gate = moe_a8n_gate<Dependent>(weights.gate_encoding, weights.shared_encoding);
        const auto down = moe_a8n_down<Dependent>(weights.down_encoding, weights.shared_encoding);
        if (!gate || !down) return cudaErrorInvalidValue;
        if constexpr (Dependent) {
            auto status = prepared ? cudaSuccess : pdl::launch_dependent({gu_prep, 256, 0, stream},
                moe_a8n::prepare_gate<Mode::Independent>, x, gate_signs, shared_gate_signs, gate_x, columns);
            if (status != cudaSuccess) return status;
            status = pdl::launch_dependent({gu_grid, 128, 0, stream}, gate, weights, gate_x, experts, columns, a);
            if (status != cudaSuccess) return status;
            status = pdl::launch_dependent({dn_prep, 128, 0, stream}, moe_a8n::prepare_down<true>,
                static_cast<const __nv_bfloat16*>(a), down_signs, shared_down_signs, down_x, slots);
            if (status != cudaSuccess) return status;
            return pdl::launch_dependent({dn_grid, 288, 0, stream}, down,
                weights, down_x, experts, coefficients, shared_coefficient, columns, out);
        } else {
            if (!prepared)
                moe_a8n::prepare_gate<Mode::Serial><<<gu_prep, 256, 0, stream>>>(
                    x, gate_signs, shared_gate_signs, gate_x, columns);
            gate<<<gu_grid, 128, 0, stream>>>(weights, gate_x, experts, columns, a);
            moe_a8n::prepare_down<false><<<dn_prep, 128, 0, stream>>>(a, down_signs, shared_down_signs, down_x, slots);
            down<<<dn_grid, 288, 0, stream>>>(weights, down_x, experts, coefficients, shared_coefficient, columns, out);
            return cudaGetLastError();
        }
    };
    return dependent ? launch.template operator()<true>() : launch.template operator()<false>();
}

cudaError_t prepare_packed_moe_a8n(const PackedMoeDecodeWeights& weights, const void* input, void* gate_input,
                                   int width, int columns, cudaStream_t stream) {
    if (!input || !gate_input || columns < 1 || columns > 8 || width != moe_a8n::kWidth) return cudaErrorInvalidValue;
    moe_a8n::prepare_gate<PackedA16Preparation::Serial><<<dim3(columns, 2), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input), weights.routed_gate_up.signs, weights.shared_gate.signs,
        group::channel_quant_storage(gate_input, 2 * columns, width), columns);
    return cudaGetLastError();
}

cudaError_t prepare_routed_swiglu_a8(const void* both, const std::int8_t* signs, void* scratch,
                                     int count, cudaStream_t stream,bool swiglu,bool fragment) {
    const auto output = group::channel_quant_storage(scratch,count,512);
    const auto* source = static_cast<const __nv_bfloat16*>(both);
    const auto run = [&]<bool SwiGLU, bool Fragment>() {
        if (signs) prepare_expert_warps<true,SwiGLU,Fragment><<<(count+3)/4,128,0,stream>>>(source,signs,output,count);
        else prepare_expert_warps<false,SwiGLU,Fragment><<<(count+3)/4,128,0,stream>>>(source,nullptr,output,count);
    };
    if (swiglu) { if (fragment) run.template operator()<true,true>(); else run.template operator()<true,false>(); }
    else { if (fragment) run.template operator()<false,true>(); else run.template operator()<false,false>(); }
    return cudaGetLastError();
}

cudaError_t prepare_packed_a8(const void* input, const std::int8_t* signs, void* scratch_a8,
                              float* scratch_a16, int width, int columns, cudaStream_t stream, bool fragment) {
    if (!input || !scratch_a8 || width <= 0 || columns <= 0 || (signs && width % 512 != 0))
        return cudaErrorInvalidValue;
    const auto output = group::channel_quant_storage(scratch_a8, columns, width);
    const auto launch = [&]<int Width>() {
        const auto* source = static_cast<const __nv_bfloat16*>(input);
        if constexpr (Width % 512 == 0) {
            if (signs) {
                if (fragment) prepare_and_quantize_packed<Width, true, false, true><<<columns, 256, 0, stream>>>(
                    source, signs, output, scratch_a16);
                else prepare_and_quantize_packed<Width, true><<<columns, 256, 0, stream>>>(
                    source, signs, output, scratch_a16);
                return;
            }
        }
        if (fragment) {
            prepare_and_quantize_packed<Width, false, false, true><<<columns, 256, 0, stream>>>(
                source, nullptr, output, scratch_a16);
            return;
        }
        prepare_and_quantize_packed<Width, false><<<columns, 256, 0, stream>>>(
            source, nullptr, output, scratch_a16);
    };
    switch (width) {
        case 256: launch.template operator()<256>(); break;
        case 512: launch.template operator()<512>(); break;
        case 2048: launch.template operator()<2048>(); break;
        case 4096: launch.template operator()<4096>(); break;
        case 8192: launch.template operator()<8192>(); break;
        default: return cudaErrorNotSupported;
    }
    return cudaGetLastError();
}

cudaError_t project_packed_a8(PackedRows bank, PackedRowEncoding encoding, const void* input_a8,
                               int width, int rows, int first, int paths, const int* experts,
                               bool broadcast_input, void* output, cudaStream_t stream) {
    auto activation = group::channel_quant_storage(const_cast<void*>(input_a8), broadcast_input ? 1 : paths, width);
    auto* dest = static_cast<__nv_bfloat16*>(output);
    const auto run = [&]<PackedRowEncoding Format>() {
        constexpr int threads = 128;
        const auto launch = [&]<int Lanes>() {
            const dim3 grid((rows + threads / Lanes - 1) / (threads / Lanes), paths);
            packed_dp4a<Format, Lanes><<<grid, threads, 0, stream>>>(
                bank, activation, width, rows, first, experts, broadcast_input, dest);
        };
        if (width <= 1024) launch.template operator()<16>();
        else launch.template operator()<32>();
    };
    switch (encoding) {
        case PackedRowEncoding::SQ4: run.template operator()<PackedRowEncoding::SQ4>(); break;
        case PackedRowEncoding::SQ5: run.template operator()<PackedRowEncoding::SQ5>(); break;
        case PackedRowEncoding::SQ6: run.template operator()<PackedRowEncoding::SQ6>(); break;
        case PackedRowEncoding::SQ8: run.template operator()<PackedRowEncoding::SQ8>(); break;
        case PackedRowEncoding::SIQ425: run.template operator()<PackedRowEncoding::SIQ425>(); break;
        case PackedRowEncoding::SIQ300: run.template operator()<PackedRowEncoding::SIQ300>(); break;
        case PackedRowEncoding::SIQ350: run.template operator()<PackedRowEncoding::SIQ350>(); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t project_packed_a8_four_stream_mix(PackedRows bank, const void* input_a8, int rank, int width,
                                              const void* normalized, void* output, cudaStream_t stream) {
    if (rank < 1 || rank > 1024 || rank % 8 || width < 1) return cudaErrorInvalidValue;
    constexpr int threads = 128, warps = threads / 32;
    auto activation = group::channel_quant_storage(const_cast<void*>(input_a8), 1, rank);
    packed_a8_four_stream_mix<<<(width + warps - 1) / warps, threads, 0, stream>>>(
        bank, activation, rank, width, static_cast<const __nv_bfloat16*>(normalized),
        static_cast<__nv_bfloat16*>(output));
    return cudaGetLastError();
}

cudaError_t project_packed_bf16_vector(PackedRows bank, PackedRowEncoding encoding, const void* input,
                                      int width, int rows, int first, void* output, cudaStream_t stream) {
    if (bank.signs || width % 8 || rows < 1) return cudaErrorInvalidValue;
    constexpr int threads = 128;
    const auto run = [&]<PackedRowEncoding Format>() {
        packed_dot_bf16<Format><<<(rows + threads / 32 - 1) / (threads / 32), threads, 0, stream>>>(
            bank, static_cast<const __nv_bfloat16*>(input), width, rows, first,
            static_cast<__nv_bfloat16*>(output));
    };
    switch (encoding) {
        case PackedRowEncoding::SQ4: run.template operator()<PackedRowEncoding::SQ4>(); break;
        case PackedRowEncoding::SQ5: run.template operator()<PackedRowEncoding::SQ5>(); break;
        case PackedRowEncoding::SQ6: run.template operator()<PackedRowEncoding::SQ6>(); break;
        case PackedRowEncoding::SQ8: run.template operator()<PackedRowEncoding::SQ8>(); break;
        case PackedRowEncoding::SIQ425: run.template operator()<PackedRowEncoding::SIQ425>(); break;
        case PackedRowEncoding::SIQ300: run.template operator()<PackedRowEncoding::SIQ300>(); break;
        case PackedRowEncoding::SIQ350: run.template operator()<PackedRowEncoding::SIQ350>(); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t project_packed_a16_set(const PackedProjectionSet& set, PackedRowEncoding encoding, const float* input,
                                   int width, cudaStream_t stream, float first_silu_scale) {
    if (set.count < 1 || set.count > 4) return cudaErrorInvalidValue;
    int rows = 0;
    for (int i = 0; i < set.count; ++i) rows += set.rows[i];
    const bool fuse_silu = first_silu_scale != 0.f;
    constexpr int threads = 128;
    const int blocks = (rows + threads / 32 - 1) / (threads / 32);
    const auto run = [&]<PackedRowEncoding Format>() {
        if (fuse_silu) {
            if constexpr (Format == PackedRowEncoding::SQ8) {
                // A CTA cooperates on each wide row to shorten the serial dot product.
                if (width >= 4096 && rows <= 512) {
                    packed_dot_set<Format, true, threads / 32><<<rows, threads, 0, stream>>>(
                        set, input, width, rows, first_silu_scale);
                    return;
                }
            }
            packed_dot_set<Format, true><<<blocks, threads, 0, stream>>>(set, input, width, rows, first_silu_scale);
        } else
            packed_dot_set<Format><<<blocks, threads, 0, stream>>>(set, input, width, rows, 0.f);
    };
    switch (encoding) {
        case PackedRowEncoding::SQ4: run.template operator()<PackedRowEncoding::SQ4>(); break;
        case PackedRowEncoding::SQ5: run.template operator()<PackedRowEncoding::SQ5>(); break;
        case PackedRowEncoding::SQ6: run.template operator()<PackedRowEncoding::SQ6>(); break;
        case PackedRowEncoding::SQ8: run.template operator()<PackedRowEncoding::SQ8>(); break;
        case PackedRowEncoding::SIQ425: run.template operator()<PackedRowEncoding::SIQ425>(); break;
        case PackedRowEncoding::SIQ300: run.template operator()<PackedRowEncoding::SIQ300>(); break;
        case PackedRowEncoding::SIQ350: run.template operator()<PackedRowEncoding::SIQ350>(); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t project_packed_a8_set(const PackedProjectionSet& set, PackedRowEncoding encoding, const void* input,
                                  const float* unquantized, int width, cudaStream_t stream) {
    if (set.count < 1 || set.count > 4) return cudaErrorInvalidValue;
    int rows = 0;
    for (int i = 0; i < set.count; ++i) rows += set.rows[i];
    constexpr int threads = 128;
    const int blocks = (rows + threads / 32 - 1) / (threads / 32);
    const auto activation = group::channel_quant_storage(const_cast<void*>(input), 1, width);
    const auto run = [&]<PackedRowEncoding Format>() {
        packed_dp4a_set<Format><<<blocks, threads, 0, stream>>>(set, activation, unquantized, width, rows);
    };
    switch (encoding) {
        case PackedRowEncoding::SQ4: run.template operator()<PackedRowEncoding::SQ4>(); break;
        case PackedRowEncoding::SQ5: run.template operator()<PackedRowEncoding::SQ5>(); break;
        case PackedRowEncoding::SQ6: run.template operator()<PackedRowEncoding::SQ6>(); break;
        case PackedRowEncoding::SQ8: run.template operator()<PackedRowEncoding::SQ8>(); break;
        case PackedRowEncoding::SIQ425: run.template operator()<PackedRowEncoding::SIQ425>(); break;
        case PackedRowEncoding::SIQ300: run.template operator()<PackedRowEncoding::SIQ300>(); break;
        case PackedRowEncoding::SIQ350: run.template operator()<PackedRowEncoding::SIQ350>(); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t unpack_channel_rows(PackedRows weights, PackedRowEncoding encoding, int rows, int columns,
                                void* codes, cudaStream_t stream) {
    constexpr int threads = 256, stride = threads * 8;
    const int blocks = (std::int64_t(rows) * columns + stride - 1) / stride;
    const auto run = [&]<PackedRowEncoding Format>() {
        unpack_channel<Format><<<blocks, threads, 0, stream>>>(
            weights, rows, columns, static_cast<std::int8_t*>(codes));
    };
    switch (encoding) {
        case PackedRowEncoding::SQ4: run.template operator()<PackedRowEncoding::SQ4>(); break;
        case PackedRowEncoding::SQ5: run.template operator()<PackedRowEncoding::SQ5>(); break;
        case PackedRowEncoding::SQ6: run.template operator()<PackedRowEncoding::SQ6>(); break;
        case PackedRowEncoding::SIQ425: run.template operator()<PackedRowEncoding::SIQ425>(); break;
        case PackedRowEncoding::SIQ300: run.template operator()<PackedRowEncoding::SIQ300>(); break;
        case PackedRowEncoding::SIQ350: run.template operator()<PackedRowEncoding::SIQ350>(); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t prepare_sq8_channel_metadata(PackedRows source, int rows, int columns,
                                         void* scales, void* signs, cudaStream_t stream) {
    // rows == 0 builds only the BF16 sign transform.
    const int count = std::max(rows / 128 * (128 + columns), source.signs ? columns : 0);
    if (!count) return cudaSuccess;
    channel_metadata<<<(count + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(source.scales), source.signs, rows, columns,
        static_cast<__nv_bfloat16*>(scales), static_cast<__nv_bfloat16*>(signs));
    return cudaGetLastError();
}

} // namespace shifter_native::ops
