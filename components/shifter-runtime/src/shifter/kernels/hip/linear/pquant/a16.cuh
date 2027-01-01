#include "hip/hip_runtime.h"
#pragma once
// Integer-code adaptation of NInfer's FP8 A16 SIMT row-warp contraction.
// Output/epilogue policies are the native projection, residual, SwiGLU and GDN
// policies. Input-channel multiplication rounds once to BF16, before the dot.
#include "shifter_quant/hip/packed_a16.cuh"
#include "shifter/recipes/types/hip/native/core/weight.h"
#include "shifter/recipes/types/hip/native/core/tensor.h"
#include "shifter/kernels/hip/common/cuda/reduce.cuh"
#include "shifter/kernels/hip/linear/common/epilogue.cuh"
#include "shifter/kernels/hip/linear/swiglu/paired_output.cuh"
#include "shifter/kernels/hip/common/quant/channel_int.cuh"
#include <hip/hip_bf16.h>

namespace shifter_native::ops::detail {
inline PquantOperands pquant_operands(const Tensor& x, const Weight& w, const float* rotated=nullptr) {
    PquantOperands p{static_cast<const __hip_bfloat16*>(x.data), rotated,
            static_cast<const unsigned char*>(w.qdata),static_cast<const unsigned char*>(w.qhigh),
            static_cast<const __hip_bfloat16*>(w.scales),w.n,w.k,x.ne[1],static_cast<const __hip_bfloat16*>(w.a4_correction_scales),static_cast<const __hip_bfloat16*>(w.a4_offsets),w.qtype==QType::PQ_INT4_G8_INT4_BF16};
    p.tiled = w.layout == QuantLayout::PquantChannelM128Tiles;
    return p;
}
} // namespace shifter_native::ops::detail
