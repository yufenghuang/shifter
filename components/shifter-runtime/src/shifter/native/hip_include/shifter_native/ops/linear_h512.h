// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shifter/native/hip_include/shifter_native/ops/linear.h"

namespace shifter_native::ops {

struct H512InputLayout {
    bool independent_rows = false;
    // The artifact proves the last weight block repeats its first 256 codes
    // and uses unit input scales. The logical input omits the zero tail.
    bool repeated_weight_tail = false;
};

void linear_h512(const Tensor& input, const Weight& weight, Tensor& output,
                 LinearPolicy policy, MemoryArena& workspace, const DeviceContext& device,
                 CudaExecutionView execution, H512InputLayout layout = {});

} // namespace shifter_native::ops
