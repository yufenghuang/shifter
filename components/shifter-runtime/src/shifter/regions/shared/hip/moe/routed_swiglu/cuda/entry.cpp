#include "hip/hip_runtime.h"
#include "shifter/recipes/types/hip/native/core/nvtx.h"
#include "shifter/recipes/types/hip/native/core/platform.h"
#include "shifter/native/hip_include/shifter_native/ops/moe.h"
#include "shifter/regions/shared/hip/moe/operands.h"
#include "shifter/regions/shared/hip/moe/routed_swiglu/cuda/dispatch.h"
#include "shifter/regions/shared/hip/moe/workspace.h"
#include "shifter/regions/shared/hip/moe/kernels/cuda/groupwise_int/workspace.h"

namespace shifter_native::ops {
namespace {
namespace kernel       = detail::moe_cuda;
namespace integer      = kernel::groupwise_int;
namespace impl         = detail::moe_routed;

struct CallStorage {
    integer::ExpertStorage integer;
};

template <class Arena>
CallStorage allocate(Arena& arena, const impl::Plan& plan, int tokens, ExpertSubsetKind subset,
                     int shared_intermediate, bool channel_a16) {
    const bool shared = shared_intermediate != 0;
    if (subset == ExpertSubsetKind::None) {
        if (!shared) { return {}; }
        return {.integer = integer::allocate_shared(arena, tokens)};
    }
    return {.integer = plan.integer.grouped
                           ? integer::allocate_grouped(arena, tokens, plan.integer.group, shared)
                           : integer::allocate_token(arena, tokens, shared,true,plan.integer.token.channel,true,channel_a16)};
}

std::size_t capacity(const RoutedSwiGLUProfile& profile, const SwiGLUProfile* shared,
                     ExpertSubsetKind subset, DType type, MoeEpilogue mode, int first, int last) {
    const auto& shape = impl::shape_dispatch(profile);
    detail::validate_interval(first, last);
    detail::validate_subset_kind(subset);
    detail::validate_output(type, mode);
    if (shared && !shape.scaled_shared)
        throw std::invalid_argument("routed_swiglu: this geometry has no scaled shared term");
    if (mode != MoeEpilogue::Write && !shape.accumulate)
        throw std::invalid_argument("routed_swiglu: this geometry requires Write");
    if (shared) { detail::validate_shared_profile(*shared, profile.ffn.hidden); }
    const int shared_intermediate = shared ? shared->intermediate : 0;
    return detail::interval_capacity(
        first, last, shape.allocation_boundaries, shape.slice_tokens(subset), [&](int tokens) {
            WorkspaceLayoutBuilder layout;
            (void)allocate(layout, shape.select(profile.ffn, tokens, shared_intermediate), tokens,
                           subset, shared_intermediate,
                           profile.ffn.gate_up_type == QType::PQ_INT8_CHANNEL_BF16);
            return layout.peak_bytes(1);
        });
}

void execute(const Tensor& x, const RoutedSwiGLUProfile& profile, const CudaSwiGLUExperts& experts,
             const ExpertRoutes& routes, ExpertSubset subset, const ScaledSwiGLUTerm* shared,
             MoeEpilogue mode, Tensor& destination, MemoryArena& workspace,
             CudaExecutionView execution) {
    const auto& shape = impl::shape_dispatch(profile);
    detail::MoeOperands operands("routed_swiglu", execution);
    const int tokens = operands.input(x, profile.ffn.hidden);
    operands.output(destination, profile.ffn.hidden, tokens, mode);
    operands.subset(subset, profile.experts);
    if (subset.kind != ExpertSubsetKind::None) {
        operands.routes(routes, profile.top_k, tokens, false);
        operands.experts(experts, profile);
    }
    std::optional<SwiGLUProfile> shared_profile;
    if (shared) {
        shared_profile = swiglu_profile(shared->weights);
        operands.shared(shared->weights, *shared_profile);
        operands.coefficient(shared->coefficients, tokens, false);
    }
    auto workspace_scope = workspace.scope();
    const auto bytes = capacity(profile, shared_profile ? &*shared_profile : nullptr, subset.kind,
                                destination.dtype, mode, tokens, tokens);
    MemoryArena scratch(bytes ? workspace.alloc_bytes(bytes)
                              : MemorySpan{nullptr, 0, workspace.device()});
    operands.workspace(scratch.storage());
    operands.finish();
    nvtx::ScopedRange range(nvtx::Name::RoutedSwiGLU, nvtx::Category::Moe, tokens);
    if (subset.kind == ExpertSubsetKind::None && !shared) {
        if (mode == MoeEpilogue::Write) { kernel::launch_zero(destination, execution); }
        return;
    }
    const int shared_intermediate = shared_profile ? shared_profile->intermediate : 0;
    const int slice               = shape.slice_tokens(subset.kind);
    for (std::int64_t start = 0; start < tokens; start += slice) {
        const int offset = static_cast<int>(start);
        const int count  = std::min(tokens - offset, slice);
        const auto input = x.slice(1, offset, count);
        auto output      = destination.slice(1, offset, count);
        const ExpertRoutes selection =
            subset.kind == ExpertSubsetKind::None
                ? ExpertRoutes{}
                : ExpertRoutes{routes.ids.slice(1, offset, count),
                               routes.coefficients.slice(1, offset, count)};
        std::optional<ScaledSwiGLUTerm> term;
        if (shared) {
            term = ScaledSwiGLUTerm{shared->weights, shared->coefficients.slice(0, offset, count)};
        }
        auto scope      = scratch.scope();
        const auto plan = shape.select(profile.ffn, count, shared_intermediate);
        auto buffers =
            allocate(scratch, plan, count, subset.kind, shared_intermediate,
                     profile.ffn.gate_up_type == QType::PQ_INT8_CHANNEL_BF16);
        const auto& storage = buffers.integer;
        if (subset.kind == ExpertSubsetKind::None) {
            integer::launch_shared_swiglu(input, *term, mode, output, storage, plan.integer.shared,
                                          execution);
            continue;
        }
        if (plan.integer.grouped) {
            integer::launch_group_count(selection, subset, storage.groups, execution);
            integer::launch_group_scan(selection, plan.integer.group, storage.groups, execution);
            if (plan.integer.group.adaptive) {
                integer::launch_token_swiglu(input, profile, experts, selection, subset,
                                             term ? &*term : nullptr, mode, output,
                                             plan.integer.token, storage, {}, execution, true);
            }
            integer::launch_group_index(selection, storage.groups, execution);
            integer::launch_grouped_swiglu(input, profile, experts, selection,
                                           term ? &*term : nullptr, mode, output,
                                           plan.integer.group, storage, execution);
        } else {
            integer::launch_token_swiglu(input, profile, experts, selection, subset,
                                         term ? &*term : nullptr, mode, output, plan.integer.token,
                                         storage, {}, execution);
        }
    }
}
} // namespace

std::size_t routed_swiglu_workspace_capacity_bytes(const RoutedSwiGLUProfile& profile,
                                                   ExpertSubsetKind subset, DType type,
                                                   MoeEpilogue mode, int first, int last) {
    return capacity(profile, nullptr, subset, type, mode, first, last);
}

std::size_t routed_swiglu_workspace_capacity_bytes(const RoutedSwiGLUProfile& profile,
                                                   const SwiGLUProfile& shared,
                                                   ExpertSubsetKind subset, DType type,
                                                   MoeEpilogue mode, int first, int last) {
    return capacity(profile, &shared, subset, type, mode, first, last);
}

void routed_swiglu(const Tensor& x, const RoutedSwiGLUProfile& profile,
                   const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                   ExpertSubset subset, MoeEpilogue mode, Tensor& destination,
                   MemoryArena& workspace, CudaExecutionView execution) {
    execute(x, profile, experts, routes, subset, nullptr, mode, destination, workspace, execution);
}

void routed_swiglu(const Tensor& x, const RoutedSwiGLUProfile& profile,
                   const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                   ExpertSubset subset, const ScaledSwiGLUTerm& shared, MoeEpilogue mode,
                   Tensor& destination, MemoryArena& workspace, CudaExecutionView execution) {
    execute(x, profile, experts, routes, subset, &shared, mode, destination, workspace, execution);
}

} // namespace shifter_native::ops
