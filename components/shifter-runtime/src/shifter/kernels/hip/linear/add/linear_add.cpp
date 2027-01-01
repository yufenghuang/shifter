#include "shifter/kernels/hip/linear/library/region.h"
#include "shifter/native/hip_include/shifter_native/ops/linear_add.h"
#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/kernels/hip/common/host/operands.h"
#include "shifter/kernels/hip/linear/add/dispatch.h"

#include <stdexcept>

namespace shifter_native::ops {
namespace {
namespace operand = common::operand;

void validate_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
        return;
    }
    throw std::invalid_argument("linear_add: invalid compute policy");
}

detail::LinearAddLaunch select_a16(QType type, int rows, int k, int tokens) {
    switch (type) {
    case QType::BF16:
        return detail::select_bf16_linear_add(rows, k, tokens);
    default:
        throw std::invalid_argument("linear_add: unsupported weight format");
    }
}

void validate_operands(const Tensor& x, const Weight& w, const Tensor& residual,
                       CudaExecutionView execution) {
    if (x.device != execution.device() || w.device != execution.device() ||
        residual.device != execution.device()) {
        throw std::invalid_argument("linear_add: operands must belong to the execution device");
    }
    const auto valid = [](const Tensor& tensor, int rows, int tokens) {
        return tensor.dtype == DType::BF16 && tensor.ne[0] == rows && tensor.ne[1] == tokens &&
               tensor.ne[2] == 1 && tensor.ne[3] == 1 && tensor.is_contiguous() &&
               operand::aligned(tensor.data, 16);
    };
    if (w.n <= 0 || w.k <= 0 || x.ne[1] <= 0 || !valid(x, w.k, x.ne[1]) ||
        !valid(residual, w.n, x.ne[1]))
        throw std::invalid_argument("linear_add: expected aligned contiguous BF16 [K,T] and [N,T]");
    operand::disjoint(operand::range(x.data, x.bytes(), "linear_add"),
                      operand::range(residual.data, residual.bytes(), "linear_add"), "linear_add");

    if(quant_library::is_type(w.qtype)){library::validate(w);return;}
    if (detail::is_pquant(w.qtype)) { detail::validate_pquant_weight(w); return; }
    if (!operand::aligned(w.qdata, 16))
        throw std::invalid_argument("linear_add: weight codes must be 16-byte aligned");
    if (w.qtype == QType::BF16) {
        if (w.layout != QuantLayout::Contiguous)
            throw std::invalid_argument("linear_add: BF16 weight must be contiguous");
        return;
    }
    throw std::invalid_argument("linear_add: unsupported weight format");
}
} // namespace

std::size_t linear_add_workspace_capacity_bytes(QType type, std::int32_t rows, std::int32_t k,
                                                LinearPolicy policy, std::int32_t first,
                                                std::int32_t last) {
    validate_policy(policy);
    if (first <= 0 || last < first)
        throw std::invalid_argument("linear_add: invalid token interval");
    if(quant_library::is_type(type))return 0;
    if (detail::is_pquant(type)) return detail::pquant_capacity(type,rows,k,first,last,allows_a4(policy));
    (void)select_a16(type, rows, k, first);
    (void)select_a16(type, rows, k, last);
    return 0;
}

std::size_t linear_add_workspace_capacity_bytes(QType type, std::int32_t rows, std::int32_t k,
                                                std::int32_t first, std::int32_t last) {
    return linear_add_workspace_capacity_bytes(type, rows, k, LinearPolicy::A16Only, first, last);
}

void linear_add(const Tensor& x, const Weight& w, Tensor& residual, LinearPolicy policy,
                MemoryArena& workspace, CudaExecutionView execution) {
    validate_policy(policy);
    validate_operands(x, w, residual, execution);
    if (workspace.device() != execution.device()) {
        throw std::invalid_argument("linear_add: workspace belongs to another device");
    }
    if(quant_library::is_type(w.qtype))return library::execute(x,w,{&residual,1},policy,execution.stream(),1);
    if (detail::is_pquant(w.qtype)) return detail::pquant_add(x,w,residual,workspace,execution.stream(),allows_a8(policy),allows_a4(policy));
    select_a16(w.qtype, w.n, w.k, x.ne[1])(x, w, residual, execution.stream());
}

void linear_add(const Tensor& x, const Weight& w, Tensor& residual, MemoryArena& workspace,
                CudaExecutionView execution) {
    linear_add(x, w, residual, LinearPolicy::A16Only, workspace, execution);
}
} // namespace shifter_native::ops
