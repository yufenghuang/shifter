#include "shifter/native/hip_include/shifter_native/ops/linear_split.h"
#include "shifter/kernels/hip/linear/library/region.h"
#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/kernels/hip/linear/pquant/products/products.h"
#include "shifter/kernels/hip/linear/split/dispatch.h"

#include <stdexcept>

namespace shifter_native::ops {
namespace {
namespace split = detail::linear_split;

std::size_t workspace_bytes(const split::SplitShape& shape, const ProjectionProfile& weights,
                            std::int32_t first, std::int32_t last) {
    if (!shape.capacity) return 0;
    auto bytes = shape.capacity(weights.first.policy, first, last);
    if (weights.second) {
        // Both row-major views can stay live during the paired fallback. The
        // startup profile precedes device tiling, so size for either layout.
        for (const auto* bank : {&weights.first, &*weights.second})
            bytes += detail::pquant_pair_repack_capacity(bank->qtype, bank->n, bank->k, first, last);
    }
    return bytes;
}

void execute(const Tensor& x, split::Weights weights, std::span<const Tensor> outputs,
             MemoryArena* workspace, CudaExecutionView execution) {
    if(quant_library::is_type(weights.first.qtype)){
        if(weights.second&&!quant_library::is_type(weights.second->qtype))throw std::invalid_argument("generic split requires library plans for both banks");
        library::execute(x,weights.first,outputs,weights.policy,execution.stream(),0,0,weights.second?0:-1);
        if(weights.second)library::execute(x,*weights.second,outputs,weights.second_policy,execution.stream(),0,0,weights.first.n);
        return;
    }
    const ProjectionProfile profile{linear_profile({weights.first, weights.policy}),
        weights.second ? std::optional{linear_profile({*weights.second,weights.second_policy})} : std::nullopt};
    const auto& shape = split::select_split_shape(profile, outputs);
    split::validate_operands(x, weights, outputs, shape, execution);
    auto bytes = workspace_bytes(shape, profile, x.ne[1], x.ne[1]);
    const bool use_a4 = detail::signed_products_use_a4(weights.first, x.ne[1]) &&
        (!weights.second || detail::signed_products_use_a4(*weights.second, x.ne[1]));
    const auto product_scratch = use_a4
        ? detail::signed_product_a4_weight_scratch : detail::signed_product_a8_scratch;
    bytes += product_scratch(weights.first);
    if (weights.second)
        bytes += product_scratch(*weights.second);
    if (!bytes) {
        shape.launch(x, weights, outputs, nullptr, execution.stream());
        return;
    }
    if (!workspace) throw std::logic_error("linear_split: A16 route requested workspace");
    auto scope         = workspace->scope();
    const auto backing = workspace->alloc_bytes(bytes, 256);
    split::validate_scratch(x, weights, outputs, backing);
    MemoryArena local(backing);
    shape.launch(x, weights, outputs, &local, execution.stream());
}
} // namespace

void linear_split(const Tensor& x, const ProjectionWeights& weights,
                  std::span<const Tensor> outputs, MemoryArena& workspace,
                  CudaExecutionView execution) {
    if (workspace.device() != execution.device()) {
        throw std::invalid_argument("linear_split: workspace belongs to another device");
    }
    execute(x, split::describe_weights(weights), outputs, &workspace, execution);
}

void linear_split(const Tensor& x, const Weight& weight, std::span<const Tensor> outputs,
                  CudaExecutionView execution) {
    execute(x, {weight}, outputs, nullptr, execution);
}

std::size_t linear_split_workspace_capacity_bytes(const ProjectionProfile& weights,
                                                  std::span<const std::int32_t> output_rows,
                                                  std::int32_t first, std::int32_t last) {
    if(quant_library::is_type(weights.first.qtype)){
        split::validate_interval(first,last);int total=0;for(auto n:output_rows){if(n<=0)throw std::invalid_argument("invalid split output rows");total+=n;}
        if(total!=weights.first.n+(weights.second?weights.second->n:0)||(weights.second&&(!quant_library::is_type(weights.second->qtype)||weights.second->k!=weights.first.k)))throw std::invalid_argument("generic split geometry mismatch");
        return 0;
    }
    const auto& shape = split::select_split_shape(weights, output_rows);
    split::validate_interval(first, last);
    return workspace_bytes(shape, weights, first, last);
}
} // namespace shifter_native::ops
