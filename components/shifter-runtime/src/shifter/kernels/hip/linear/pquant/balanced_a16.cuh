#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shifter/kernels/hip/common/numeric/hadamard.cuh"
#include "shifter/kernels/hip/linear/pquant/a8.h"
#include "shifter/kernels/hip/linear/pquant/a16.cuh"
#include "shifter/kernels/hip/linear/pquant/balanced_tile.cuh"
#include "shifter/kernels/hip/linear/pquant/packed_channel.cuh"

namespace shifter_native::ops::detail {

enum class BalancedWeightStorage { Int8, PackedPanels, Shi4 };

__global__ void prepare_balanced_a16(PquantOperands p, PquantDomains domains,
                                     const __hip_bfloat16* signs, const __hip_bfloat16* pre,
                                     int compact_rows, __hip_bfloat16* output) {
    const int col = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 512;
    if (col >= p.k) return;
    const int token = blockIdx.y, domain = blockIdx.z, lane = threadIdx.x % 32;
    const int row = domains.begin[domain];
    pre += (compact_rows ? 2LL * (row / compact_rows) : std::int64_t(row / 128)) * p.k;
    const auto* post = compact_rows ? pre - p.k : p.scales + std::int64_t(row / 128) * (128 + p.k) + 128;
    const auto* x = p.x + std::int64_t(token) * p.k + col;
    float rotated[16];
    signed_h512_warp<512>([&](int i) {
        return __bfloat162float(x[i]) * __bfloat162float(pre[col + i]);
    }, signs + col, rotated);
    auto* y = output + (std::int64_t(domain) * p.tokens + token) * p.k + col;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int at = i * 32 + lane;
        const float z = __bfloat162float(__float2bfloat16_rn(rotated[i]));
        y[at] = __float2bfloat16_rn(z * __bfloat162float(post[col + at]));
    }
}

template<BalancedWeightStorage Storage, class Output, class Epilogue, class Rows>
__global__ __launch_bounds__(256, 2) void balanced_bf16_projection(
        PquantOperands p, PquantDomains domains, const __hip_bfloat16* activation,
        Output out, Epilogue ep, Rows rows) {
    constexpr int Branches = Rows::kPaired ? 2 : 1;
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32, token = blockIdx.y;
    float value[Branches];
#pragma unroll
    for (int branch = 0; branch < Branches; ++branch) {
        const int weight_row = rows.weight_row(row, branch, p.rows);
        const int domain = domains.index(weight_row);
        const auto* x = activation + (std::int64_t(domain) * p.tokens + token) * p.k;
        auto* panel = p.codes;
        unsigned tag = 0;
        if constexpr (Storage == BalancedWeightStorage::PackedPanels) {
            const unsigned descriptor = reinterpret_cast<const unsigned*>(p.high)[weight_row / 128];
            panel += descriptor >> 2;
            tag = descriptor & 3;
        }
        float sums[4]{};
        for (int col = lane * 4; col < p.k; col += 128) {
            unsigned weights;
            if constexpr (Storage == BalancedWeightStorage::PackedPanels) {
                weights = packed_channel_panel_four(panel, tag, p.k, weight_row % 128, col, p.balanced_tiled);
            } else if constexpr (Storage == BalancedWeightStorage::Shi4) {
                const auto index = p.balanced_tiled ? BalancedTile::index(weight_row, col, p.k)
                                                   : std::int64_t(weight_row) * p.k + col;
                const auto word = *reinterpret_cast<const unsigned short*>(p.codes + index / 2);
                const int state = (p.high[index / 16] >> ((col / 8 % 2) * 4)) & 15;
                weights = shi4_decode_four(word, (state ^ 8) - 8);
            } else {
                weights = *reinterpret_cast<const unsigned*>(p.codes + std::int64_t(weight_row) * p.k + col);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const signed char code = (weights >> (8 * i)) & 255u;
                sums[i] = fmaf(float(code), __bfloat162float(x[col + i]), sums[i]);
            }
        }
        const float dot = common::warp_reduce_sum(((sums[0] + sums[1]) + sums[2]) + sums[3]);
        if (lane == 0)
            value[branch] = dot * __bfloat162float(*pquant_output_scales<true>(p, weight_row));
    }
    if (lane == 0) {
        if constexpr (Rows::kPaired) ep.apply_pair(out, row, token, value[0], value[1]);
        else linear_finish_row(out, ep, row, token, value, 1);
    }
}

} // namespace shifter_native::ops::detail
