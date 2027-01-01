#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/linear/bindings.h"
#include "shifter/kernels/hip/linear/pquant/a4.h"
#include "shifter/kernels/hip/linear/pquant/balanced_three.h"
#include "shifter/kernels/hip/linear/library/region.h"
#include "shifter/native/hip_include/shifter_native/ops/rmsnorm.h"
#include "shifter/kernels/hip/normalization/rmsnorm/operands.h"
#include "shifter/kernels/hip/linear/pquant/rmsnorm_swiglu.h"
#include "shifter/recipes/types/hip/native/core/platform.h"
#include "shifter/recipes/types/hip/native/core/weight.h"
#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/native/hip_include/shifter_native/ops/linear_swiglu.h"

#include "shifter/kernels/hip/linear/swiglu/dispatch.h"
#include "shifter/kernels/hip/linear/common/operands.h"
#include "shifter/kernels/hip/common/host/operands.h"

#include <cstdint>
#include <cmath>
#include <stdexcept>

namespace shifter_native::ops {

bool supports_static_three_product(const Weight& w, LinearPolicy policy, int operation) {
    return allows_a4(policy) && w.shi_three_aux && (w.shi_three_plane || w.pre_rotation_scales)
        && w.shi_three_base_clip[0] > 0 && w.shi_three_sum_clip[0] > 0
        && (operation != 2 || (w.shi_three_base_clip[1] > 0 && w.shi_three_sum_clip[1] > 0));
}

namespace {

void validate_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
        return;
    }
    throw std::invalid_argument("linear_swiglu: invalid compute policy");
}

} // namespace

std::size_t linear_swiglu_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                                   std::int32_t input_rows, LinearPolicy policy,
                                                   std::int32_t min_tokens,
                                                   std::int32_t max_tokens) {
    validate_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens || (gate_up_rows % 2) != 0) {
        throw std::invalid_argument("linear_swiglu workspace: invalid profile or token interval");
    }
    if(quant_library::is_type(qtype))return 0;
    detail::validate_swiglu_geometry(qtype, gate_up_rows, input_rows);
    if (detail::is_pquant(qtype)) return detail::pquant_capacity(qtype,gate_up_rows,input_rows,min_tokens,max_tokens,allows_a4(policy));
    if (qtype == QType::BF16) return 0;
    throw std::invalid_argument("linear_swiglu workspace: unsupported weight format");
}

std::size_t linear_swiglu_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                                   std::int32_t input_rows, std::int32_t min_tokens,
                                                   std::int32_t max_tokens) {
    return linear_swiglu_workspace_capacity_bytes(qtype, gate_up_rows, input_rows,
                                                  LinearPolicy::A16Only, min_tokens, max_tokens);
}

static void execute_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, float limit,
                           bool clamped, LinearPolicy policy, MemoryArena& ws,
                           CudaExecutionView execution,const Tensor* norm=nullptr,Tensor* normalized=nullptr,float eps=0,
                           bool static_shi4_a4=false) {
    validate_policy(policy);
    if (x.device != execution.device() || out.device != execution.device() ||
        gate_up_weight.device != execution.device() || ws.device() != execution.device()) {
        throw std::invalid_argument(
            "linear_swiglu: operands and workspace must belong to execution");
    }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("linear_swiglu: x/out must be BF16");
    }
    const auto& w = gate_up_weight;
    if (clamped && (!std::isfinite(limit) || limit <= 0.0f))
        throw std::invalid_argument("linear_swiglu: clamp limit must be finite and positive");
    if(!quant_library::is_type(w.qtype))detail::validate_swiglu_geometry(w.qtype, w.n, w.k, clamped);
    const int t = x.ne[1];
    if (t <= 0 || x.ne[0] != w.k || out.ne[0] != w.n / 2 || x.ne[2] != 1 || x.ne[3] != 1 ||
        out.ne[1] != t || out.ne[2] != 1 || out.ne[3] != 1 || w.padded_shape[0] != w.n ||
        w.padded_shape[1] != w.k)
        throw std::invalid_argument("linear_swiglu: expected [K,T] and [M,T] for weight [2*M,K]");
    if (!x.is_contiguous() || !out.is_contiguous() || !common::operand::aligned(x.data, 16) ||
        !common::operand::aligned(out.data, 16))
        throw std::invalid_argument("linear_swiglu: x/out must be contiguous and 16-byte aligned");

    if(norm){
        (void)detail::rmsnorm::validate(x,*norm,nullptr,eps,*normalized,detail::rmsnorm::Epilogue::Offset,execution,"linear_swiglu_rmsnorm");
        for(const Tensor* source:{&x,norm,static_cast<const Tensor*>(normalized)})common::operand::disjoint(common::operand::range(source->data,source->bytes(),"linear_swiglu_rmsnorm"),common::operand::range(out.data,out.bytes(),"linear_swiglu_rmsnorm"),"linear_swiglu_rmsnorm");
        if(!quant_library::is_type(w.qtype)&&detail::pquant_rmsnorm_swiglu(x,*norm,eps,w,out,ws,execution.stream(),allows_a8(policy)))return;
        rmsnorm(x,*norm,eps,true,*normalized,execution);
        return execute_swiglu(*normalized,w,out,limit,clamped,policy,ws,execution,
                              nullptr,nullptr,0,static_shi4_a4);
    }

if(quant_library::is_type(w.qtype))return library::execute(x,w,{&out,1},policy,execution.stream(),2,clamped?limit:0);
#if SHIFTER_NATIVE_TARGET_SPARK
    if (w.qtype == QType::BF16) {
        detail::validate_bf16_projection(x, w, {&out, 1}, nullptr, execution, "linear_swiglu");
        detail::bf16_linear_swiglu_dispatch(x, w, out, limit, clamped, execution.stream());
        return;
    }
#endif
    if (detail::is_pquant(w.qtype)) {
        if (clamped) throw std::invalid_argument("pquant SwiGLU: clamping unsupported");
        if (static_shi4_a4 && supports_static_three_product(w, policy, 2)) {
            if (w.shi_three_plane)
                return detail::shi4_three_projection(x, w, out, ws, execution.stream(), 2);
            return detail::balanced_three_projection(x, w, out, ws, execution.stream(), 2);
        }
        return detail::pquant_swiglu(x,w,out,ws,execution.stream(),allows_a8(policy),allows_a4(policy));
    }
    throw std::invalid_argument("linear_swiglu: unsupported weight format");

}

void linear_swiglu(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   MemoryArena& ws, CudaExecutionView execution) {
    execute_swiglu(x, weight, out, 0.0f, false, policy, ws, execution);
}

void linear_swiglu(const Tensor& x, const Weight& weight, Tensor& out, float limit,
                   LinearPolicy policy, MemoryArena& ws, CudaExecutionView execution) {
    execute_swiglu(x, weight, out, limit, true, policy, ws, execution);
}

void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, MemoryArena& ws,
                   CudaExecutionView execution) {
    linear_swiglu(x, gate_up_weight, out, LinearPolicy::A16Only, ws, execution);
}

void linear_swiglu_rmsnorm(const Tensor& x,const Tensor& norm,float eps,const Weight& w,Tensor& out,Tensor& normalized,LinearPolicy policy,MemoryArena& ws,CudaExecutionView execution){
    execute_swiglu(x,w,out,0,false,policy,ws,execution,&norm,&normalized,eps);
}

ProjectionKernels static_shi4_a4_projection_kernels() {
    ProjectionKernels kernels;
    kernels.add = [](const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                     MemoryArena& ws, CudaExecutionView execution) {
        if (supports_static_three_product(w, policy, 1)) {
            if (w.shi_three_plane)
                return detail::shi4_three_projection(x, w, out, ws, execution.stream(), 1);
            return detail::balanced_three_projection(x, w, out, ws, execution.stream(), 1);
        }
        linear_add(x, w, out, policy, ws, execution);
    };
    kernels.swiglu = [](const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                        MemoryArena& ws, CudaExecutionView execution) {
        execute_swiglu(x, w, out, 0, false, policy, ws, execution, nullptr, nullptr, 0, true);
    };
    kernels.norm_swiglu = [](const Tensor& x, const Tensor& norm, float eps, const Weight& w,
                             Tensor& out, Tensor& normalized, LinearPolicy policy,
                             MemoryArena& ws, CudaExecutionView execution) {
        execute_swiglu(x, w, out, 0, false, policy, ws, execution, &norm, &normalized, eps, true);
    };
    return kernels;
}

} // namespace shifter_native::ops
