#include "shifter/regions/shared/cuda/moe_execution.h"

namespace shifter_native::models::moe {

std::size_t workspace_bytes(const ops::MoeProfile& profile, ops::MoeEpilogue epilogue,
                            std::int32_t first, std::int32_t last, ops::ExpertSubsetKind subset) {
    return ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(profile, subset, epilogue, first,
                                                                 last);
}

static void execute_with_schedule(const Tensor& hidden, const Parameters& parameters,
             const ExpertBankDeviceView& experts, ops::MoeEpilogue epilogue, Tensor& output,
             MemoryArena& workspace, CudaExecutionView execution,
             const ops::MoeExecutionHints& hints, bool expert_reuse) {
    auto scope         = workspace.scope();
    const auto columns = hidden.ne[1];
    const auto storage = workspace.alloc_bytes(
        workspace_bytes(parameters.profile, epilogue, columns, columns, parameters.subset.kind));
    MemoryArena scratch(storage);
    const ops::MoeWeights weights{
        parameters.control, {experts}, parameters.shared};
    ops::topk_softmax_swiglu_moe(hidden, parameters.profile, weights, parameters.subset, epilogue,
                                 output, scratch, execution, hints, expert_reuse);
}

void execute(const Tensor& hidden, const Parameters& parameters,
             const ExpertBankDeviceView& experts, ops::MoeEpilogue epilogue, Tensor& output,
             MemoryArena& workspace, CudaExecutionView execution,
             const ops::MoeExecutionHints& hints) {
    execute_with_schedule(hidden, parameters, experts, epilogue, output, workspace, execution,
                          hints, true);
}

void execute_per_token(const Tensor& hidden, const Parameters& parameters,
             const ExpertBankDeviceView& experts, ops::MoeEpilogue epilogue, Tensor& output,
             MemoryArena& workspace, CudaExecutionView execution,
             const ops::MoeExecutionHints& hints) {
    execute_with_schedule(hidden, parameters, experts, epilogue, output, workspace, execution,
                          hints, false);
}

} // namespace shifter_native::models::moe
