// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace shifter_native::ops::detail {
// Scheduling only: all candidates retain SHI reconstruction, A8, INT32
// accumulation and the same epilogue. No GPU names or model dimensions.
// Conservative default, not an autotuning result: small batches consume packed
// weights directly; large batches amortize transient expansion across GEMM rows.
// Keep this finite catalog separate from profile/recipe and numerical policy.
// Small token tiles reuse the existing warp-sliced S8 reduction. Its legal
// tile widths (8/16/32) avoid padding verification to 32 tokens; the selector
// depends on workload geometry, not a GPU model. Qualification is separate.
enum class BalancedSchedule { Gemv, SlicedS8, Mma32x128, DenseGemm };
inline BalancedSchedule balanced_schedule(int tokens) {
    if(tokens==1)return BalancedSchedule::Gemv;
    if(tokens<=32)return BalancedSchedule::SlicedS8;
    return tokens<128 ? BalancedSchedule::Mma32x128 : BalancedSchedule::DenseGemm;
}
}
