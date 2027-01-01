// The quantized input of a window's gate/up projections: one column for the routed experts and one for the shared expert a token.
// The body of moe_a8n::prepare_gate, and of the blocks a router launch adds for the same work.
#pragma once
#include "shifter/kernels/cuda/linear/pquant/channel_quant.cuh"
#include "shifter/kernels/cuda/linear/pquant/packed_moe_decode.h"
#include "shifter_quant/cuda/hadamard.cuh"

#include <cuda_bf16.h>

namespace shifter_native::ops {
namespace {

// The BF16 activations of an SQ9 (rotated) or BF16 shared expert follow the storage of the INT8 ones.
__host__ __device__ inline __nv_bfloat16* moe_shared_values(const ::shifter_native::ops::detail::PquantA8Workspace& x, int assignments) {
    const auto end = reinterpret_cast<std::uintptr_t>(x.outliers.values + std::size_t(assignments) * 32);
    return reinterpret_cast<__nv_bfloat16*>((end + 15) & ~std::uintptr_t(15));
}

// One block of 256 threads for one token; `rotation` (Width values) and `scratch` are shared memory of the kernel.
template<int Width>
__device__ __forceinline__ void prepare_moe_gate_column(const __nv_bfloat16* input, const PackedMoeGateInput& to, int token,
                                                        bool shared, float* rotation,
                                                        detail::moe_cuda::groupwise_int::ChannelQuantShared& scratch) {
    namespace group = detail::moe_cuda::groupwise_int;
    const auto* x = input + std::int64_t(token) * Width;
    const auto* signs = shared ? to.shared_signs : to.routed_signs;
    const auto read = [&](int i) { return __bfloat162float(x[i]); };
    if (signs) ::shifter_native::ops::detail::signed_h512_block<Width>(read, signs, rotation);
    if (shared && to.shared_float) {
        auto* values = moe_shared_values(to.output, 2 * to.columns) + std::int64_t(token) * Width;
        for (int i = threadIdx.x; i < Width; i += blockDim.x) values[i] = signs ? __float2bfloat16_rn(rotation[i]) : x[i];
    } else if (signs) {
        group::channel_quantize_values<Width>([&](int i) { return rotation[i]; }, to.output, int(shared) * to.columns + token, scratch);
    } else {
        group::channel_quantize_values<Width>(read, to.output, int(shared) * to.columns + token, scratch);
    }
}

} // namespace
} // namespace shifter_native::ops
