#pragma once

#include "shifter/native/hip_include/shifter_native/ops/moe.h"

namespace shifter_native::models::moe {

struct Parameters {
    ops::MoeProfile profile;
    Weight control;
    ops::SwiGLUWeights shared;
    ExpertBankId bank;
    ExpertBankDeviceView resident;
    ops::ExpertSubset subset;
};

[[nodiscard]] std::size_t
workspace_bytes(const ops::MoeProfile& profile, ops::MoeEpilogue epilogue, std::int32_t first,
                std::int32_t last, ops::ExpertSubsetKind subset = ops::ExpertSubsetKind::All);
// BF16 [H,T] output. Write overwrites it; AddResidual adds to its existing value.
// The complete GPU path preserves the fused Op and supports CUDA Graph execution.
void execute(const Tensor& hidden, const Parameters& parameters,
             const ExpertBankDeviceView& experts, ops::MoeEpilogue epilogue, Tensor& output,
             MemoryArena& workspace, CudaExecutionView execution,
             const ops::MoeExecutionHints& hints = {});
void execute_per_token(const Tensor& hidden, const Parameters& parameters,
             const ExpertBankDeviceView& experts, ops::MoeEpilogue epilogue, Tensor& output,
             MemoryArena& workspace, CudaExecutionView execution,
             const ops::MoeExecutionHints& hints = {});

} // namespace shifter_native::models::moe
