#include "shifter/recipes/types/hip/native/core/platform.h"
#include "shifter/kernels/hip/linear/library/region.h"
#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/regions/shared/hip/gdn_input/pquant.h"
#include "shifter/regions/shared/hip/gdn_input/execute.h"
#include "shifter/regions/shared/hip/gdn_input/projected_conv.h"
#include "shifter/regions/shared/hip/gdn_input/workspace.h"
#include <stdexcept>

namespace shifter_native::ops::detail::gdn_input {

void launch_projection(const Tensor& x, const WeightOperands& weights, ProjectedOutputs out,
                       ProjectionPlan plan, const Scratch& scratch, hipStream_t stream) {
    const auto& w = *weights.first;
    switch (weights.format) {
    case Format::Library: case Format::LibraryPair: {
        const std::array<Tensor,2> outputs{out.qkv,out.z};
        library::execute(x,w,outputs,weights.policy,stream,0,0,weights.second?0:-1);
        if(weights.second)library::execute(x,*weights.second,outputs,weights.second_policy,stream,0,0,w.n);
        break;
    }
    case Format::PquantPair: {
        MemoryArena arena(scratch.pair_backing);const std::array<Tensor,2> outputs{out.qkv,out.z};
        pquant_pair_split(x,w,*weights.second,outputs,arena,stream,weights.policy,weights.second_policy);break;
    }
    case Format::PquantInt8: {
        if (weights.signed_h512) {
            MemoryArena arena(scratch.pair_backing);
            const std::array<Tensor,2> outputs{out.qkv,out.z};
            pquant_split(x,w,outputs,&arena,stream,plan.compute==Compute::A8);
            break;
        }
        validate_pquant_weight(w);
        // Retain the native materialized QKV/Z boundary for this token extent.
        pquant_gdn_projection(x,w,out.qkv,out.z,stream,scratch.integer);
        break;
    }
    }
}

void launch_snapshot(const Tensor& x, const WeightOperands& weights, const Tensor& conv,
                     ConstStateFieldView state, HistoryDestination destination, const Tensor& valid,
                     GdnConvOutputs out, Batch batch, ConvPlan plan, const Scratch& scratch,
                     hipStream_t stream) {
    const auto& w = *weights.first;
    switch (plan.kernel) {
    case ConvKernel::PquantFused:
        launch_pquant_gdn_snapshot_fused(x,w,conv,state,valid,destination,out.query,out.key,out.value,out.z,stream,reinterpret_cast<std::uint8_t*>(scratch.integer.codes),scratch.integer.scales,scratch.integer.residual);
        return;
    case ConvKernel::Materialized:
        break;
    }
    const Tensor flat_x = x.view({weights.geometry.input_rows, batch.columns()});
    Tensor flat_z       = out.z.view({weights.geometry.value_rows, batch.columns()});
    launch_projection(flat_x, weights, {scratch.projected, flat_z}, plan.projection, scratch,
                      stream);
    const Tensor projected =
        scratch.projected.view({weights.geometry.channels(), batch.tokens, batch.rows});
    if (plan.post != ProjectedConvKernel::Sequential)
        launch_gdn_projected_conv_parallel_snapshot(projected, conv, state, valid, destination,
                                                    out.query, out.key, out.value, plan.post,
                                                    stream);
    else
        launch_gdn_projected_conv_snapshot(projected, conv, state, valid, destination, out.query,
                                           out.key, out.value, stream);
}

void launch_record(const Tensor& x, const WeightOperands& weights, const Tensor& conv,
                   ConstStateFieldView state, const Tensor& valid, GdnConvOutputs out,
                   Tensor& record, Batch batch, ConvPlan plan, const Scratch& scratch,
                   hipStream_t stream) {
    const auto& w = *weights.first;
    switch (plan.kernel) {
    case ConvKernel::PquantFused:
        launch_pquant_gdn_record_fused(x,w,conv,state,valid,record,out.query,out.key,out.value,out.z,stream);
        return;
    case ConvKernel::Materialized:
        break;
    }
    const Tensor flat_x = x.view({weights.geometry.input_rows, batch.columns()});
    const ProjectedOutputs projected{record.view({weights.geometry.channels(), batch.columns()}),
                                     out.z.view({weights.geometry.value_rows, batch.columns()})};
    launch_projection(flat_x, weights, projected, plan.projection, scratch, stream);
    if (plan.post != ProjectedConvKernel::Sequential)
        launch_gdn_projected_conv_parallel_record(record, conv, state, valid, out.query, out.key,
                                                  out.value, plan.post, stream);
    else
        launch_gdn_projected_conv_record(record, conv, state, valid, out.query, out.key, out.value,
                                         stream);
}

} // namespace shifter_native::ops::detail::gdn_input
