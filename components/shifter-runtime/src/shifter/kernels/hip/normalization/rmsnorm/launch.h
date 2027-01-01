#pragma once
#include "shifter/kernels/hip/normalization/rmsnorm/operands.h"
#include <hip/hip_runtime.h>

namespace shifter_native::ops::detail::rmsnorm {
enum class Instance {
    D128Block128,
    D128Block256,
    D128Block512,
    D256,
    D2048,
    D5120,
    D10240,
    Warp,
    WarpPrefetch,
    CtaMedium,
    CtaWide,
    CtaWidePrefetch,
    Generic
};

void launch(const Tensor& x, const Tensor& weight, const Tensor* gate, float eps, Epilogue kind,
            Tensor& out, Operands operands, Instance instance, hipStream_t stream);
} // namespace shifter_native::ops::detail::rmsnorm
