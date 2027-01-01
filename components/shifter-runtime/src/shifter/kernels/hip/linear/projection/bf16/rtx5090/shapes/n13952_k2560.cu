#include "shifter/kernels/hip/linear/projection/bf16/bf16_shapes.h"
#include "shifter/kernels/hip/linear/projection/bf16/shapes/contiguous_routes.cuh"
#include "shifter/kernels/hip/linear/projection/bf16/rtx5090/shapes/n13952_k2560.cuh"

namespace shifter_native::ops::detail {

Bf16Launch select_bf16_n13952_k2560(std::int32_t tokens) {
    return bf16_n13952_k2560::select(tokens, Bf16ContiguousRoutes{});
}

} // namespace shifter_native::ops::detail
