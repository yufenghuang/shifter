#include "hip/hip_runtime.h"
#include "shifter_quant/hip/mma.cuh"
// SPDX-License-Identifier: Apache-2.0

// One warp computes 16 activation rows by 8 output channels. The fragment
// mapping is shared with the unpadded signed SHI4 baseline.
template<int Columns, int Terms, bool Compact = false>
__global__ void signed_product_mma(
        const unsigned char* activations, const unsigned char* weights, const float* activation_scales,
        const float* weight_scales, float* pair, bf* output, int stride, int begin, int mode,
        int rows, int tokens, int correction_columns, const bf* compact_scales) {
#if SHIFTER_HIP_CUDA_ARCH >= 800 && SHIFTER_HIP_CUDA_ARCH < 900
    const int lane = threadIdx.x, group = lane / 4, fragment = lane % 4;
    const int first_row = blockIdx.x * 8, first_token = blockIdx.y * 16;
    const int padded_columns = Columns + (Terms - 1) * correction_columns;
    float accumulated[4]{};
    for (int term = 0; term < Terms; ++term) {
        int dot[4]{};
        const int width = term == 0 ? Columns : Columns / 8;
        const int a_offset = term == 0 ? 0 : Columns + (term - 1) * correction_columns;
        const auto* w = Compact ? weights : term == 0
            ? weights + std::size_t(first_row + group) * Columns / 2
            : weights + std::size_t(rows) * Columns / 2
                + std::size_t(first_row + group) * (Terms - 1) * correction_columns / 2
                + (term - 1) * correction_columns / 2;
        for (int col = 0; col < width; col += 64) {
            unsigned a_fragments[4], w_fragments[2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int token = first_token + group + i % 2 * 8;
                const int offset = a_offset + col + fragment * 8 + i / 2 * 32;
                a_fragments[i] = token < tokens ? *reinterpret_cast<const unsigned*>(
                    activations + std::size_t(token) * padded_columns / 2 + offset / 2) : 0;
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                if constexpr (Compact) {
                    const auto decoded = term == 0
                        ? compact_products::load_interleaved_main<Columns>(weights, first_row + group, col / 32 + i)
                        : compact_products::load_interleaved_correction<Columns>(weights, first_row + group, col / 32 + i);
                    w_fragments[i] = fragment < 2 ? (fragment == 0 ? decoded.x : decoded.y)
                                                  : (fragment == 2 ? decoded.z : decoded.w);
                } else {
                    w_fragments[i] = *reinterpret_cast<const unsigned*>(w + (col + fragment * 8 + i * 32) / 2);
                }
            }
            common::mma_s4(dot[0], dot[1], dot[2], dot[3], a_fragments[0], a_fragments[1], a_fragments[2],
                           a_fragments[3], w_fragments[0], w_fragments[1]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int token = first_token + group + i / 2 * 8;
            const int row = first_row + fragment * 2 + i % 2;
            if (token < tokens) {
                const float weight_scale = Compact
                    ? (term == 0 ? 1.f : __bfloat162float(compact_scales[std::size_t(row / 128) * (128 + Columns) + row % 128]))
                    : weight_scales[term * rows + row];
                const float ratio = activation_scales[term * tokens + token] * weight_scale;
                accumulated[i] = __fmul_rn(__fadd_rn(accumulated[i], float(dot[i])), ratio);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int token = first_token + group + i / 2 * 8;
        const int row = begin + first_row + fragment * 2 + i % 2;
        if (token >= tokens) continue;
        float value = accumulated[i];
        if (!output) {
            pair[std::size_t(token) * stride + row] = value / (1.f + expf(-value));
        } else {
            const auto index = mode == 2 ? std::size_t(token) * (stride / 2) + row - stride / 2
                                         : std::size_t(token) * stride + row;
            if (mode == 1) value += __bfloat162float(output[index]);
            if (mode == 2) value *= pair[std::size_t(token) * stride + row - stride / 2];
            output[index] = __float2bfloat16_rn(value);
        }
    }
#endif
}

template<int Columns, int Terms, bool Compact = false>
void launch_signed_mma(const unsigned char* a, const unsigned char* w, const float* sa, const float* sw,
                       float* pair, bf* output, int stride, int begin, int mode, int rows, int tokens,
                       int correction_columns, hipStream_t stream, const bf* compact_scales = nullptr) {
    signed_product_mma<Columns, Terms, Compact><<<dim3(rows / 8, (tokens + 15) / 16), 32, 0, stream>>>(
        a, w, sa, sw, pair, output, stride, begin, mode, rows, tokens, correction_columns, compact_scales);
    CUDA_CHECK(hipGetLastError());
}
