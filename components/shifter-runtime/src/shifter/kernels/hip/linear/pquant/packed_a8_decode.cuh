#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shifter_quant/hip/packed_a8_decode.cuh"
#include "shifter/kernels/hip/common/cuda/mma.cuh"
#include "shifter/kernels/hip/linear/pquant/a16.cuh"
#include "shifter/kernels/hip/linear/pquant/a8.h"
#include "shifter/kernels/hip/linear/pquant/packed_channel.cuh"
#include "shifter/kernels/hip/linear/pquant/products/products.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/platform.h"

#include <type_traits>

namespace shifter_native::ops::detail {

struct PackedA8DecodeSlice {
    PquantOperands weights;
    PquantA8Workspace activations;
    PquantDomains domains;
    LinearBf16StridedOutput output;
    int end_tile;
};

template<int Pieces>
struct PackedA8DecodeSlices {
    PackedA8DecodeSlice values[Pieces];
};

template<int Warps, int Pieces>
__global__ __launch_bounds__(32 * Warps) void packed_a8_decode_group_mma(PackedA8DecodeSlices<Pieces> slices) {
    int group = 0;
    int first_tile = 0;
#pragma unroll
    for (int i = 0; i < Pieces - 1; ++i) {
        if (blockIdx.x >= slices.values[i].end_tile) {
            group = i + 1;
            first_tile = slices.values[i].end_tile;
        }
    }
    const auto& selected = slices.values[group];
    packed_a8_decode_mma_tile<Warps, false>(blockIdx.x - first_tile, selected.weights, selected.activations,
                                           selected.domains, selected.output, LinearIdentityEpilogue{});
}

template<class Output, class Epilogue, class RowPolicy>
bool launch_packed_a8_decode_mma(PquantOperands p, PquantA8Workspace a, PquantDomains domains,
                                 Output out, Epilogue ep, hipStream_t stream, RowPolicy) {
    constexpr bool Paired = RowPolicy::kPaired;
    if constexpr (!std::is_same_v<RowPolicy, PquantIdentityRows> &&
                  !std::is_same_v<RowPolicy, SwiGluBranchRows<1>>) {
        return false;
    } else {
        constexpr int Rows = kPackedA8DecodeRows, Warps = 16;
        const int output_rows = Paired ? p.rows / 2 : p.rows;
        if (p.tokens < 2 || p.tokens > 4 || p.k % (p.balanced_tiled ? 256 : 32) || output_rows % Rows)
            return false;
        for (int domain = 1; domain < domains.count; ++domain)
            if (domains.begin[domain] % Rows) return false;

        if constexpr (SHIFTER_NATIVE_HAS_SM8X_TARGET &&
                      std::is_same_v<Epilogue, LinearResidualAddEpilogue>) {
            if (p.tokens == 4 && output_rows <= 8192 &&
                (p.k == 6144 || (p.k == 17408 && p.balanced_tiled)) &&
                current_cuda_capability() == 89) {
                if (p.k == 6144) {
                    constexpr int ShortWarps = 8;
                    packed_a8_decode_mma<ShortWarps, false><<<output_rows / Rows, ShortWarps * 32, 0, stream>>>(
                        p, a, domains, out, ep);
                    return true;
                }
                // Keep three CTAs resident when streaming long interleaved
                // panels. The arithmetic and output epilogue are shared.
                if (p.k == 17408 && p.balanced_tiled) {
                    packed_a8_decode_mma<Warps, false, 3><<<output_rows / Rows, Warps * 32, 0, stream>>>(
                        p, a, domains, out, ep);
                    return true;
                }
            }
        }

        if constexpr (SHIFTER_NATIVE_HAS_SM8X_TARGET && !Paired &&
                      std::is_same_v<Epilogue, LinearIdentityEpilogue>) {
            // Select the five-bit decoder before contraction on wide output matrices.
            // SM89 benefits from a larger split-K block. SM86 retains the base size.
            if (p.tokens == 4 && p.k == 5120 && output_rows >= 131072) {
                const auto capability = current_cuda_capability();
                if (capability == 89) {
                    constexpr int WideWarps = 20;
                    packed_a8_decode_mma<WideWarps, false, 1, true><<<output_rows / Rows, WideWarps * 32, 0, stream>>>(
                        p, a, domains, out, ep);
                    return true;
                }
                if (capability == 86) {
                    packed_a8_decode_mma<Warps, false, 1, true><<<output_rows / Rows, Warps * 32, 0, stream>>>(
                        p, a, domains, out, ep);
                    return true;
                }
            }
        }

        packed_a8_decode_mma<Warps, Paired><<<output_rows / Rows, Warps * 32, 0, stream>>>(
            p, a, domains, out, ep);
        return true;
    }
}
} // namespace shifter_native::ops::detail
