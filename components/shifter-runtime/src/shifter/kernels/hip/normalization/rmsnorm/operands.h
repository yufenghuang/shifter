#pragma once
#include "shifter/recipes/types/hip/native/core/tensor.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/kernels/hip/normalization/rmsnorm/types.h"

namespace shifter_native::ops::detail::rmsnorm {
struct Operands {
    std::int32_t dimension;
    std::int64_t rows;
    bool aligned_pairs;
};

Operands validate(const Tensor& x, const Tensor& weight, const Tensor* gate, float eps,
                  const Tensor& out, Epilogue kind, CudaExecutionView execution, const char* op);
} // namespace shifter_native::ops::detail::rmsnorm
