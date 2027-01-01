#include "hip/hip_runtime.h"
#include "shifter/native/hip_include/shifter_native/ops/activation_policy.h"
#include "shifter/native/include/shifter_native/ops/projection_phase.h"
#include "shifter/native/hip_include/shifter_native/ops/linear_h512.h"
#include "shifter/kernels/hip/linear/library/region.h"
#include "shifter/recipes/types/hip/native/core/weight.h"
#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/kernels/hip/linear/pquant/a16_matrix.h"
#include "shifter/native/hip_include/shifter_native/ops/linear.h"

#include "shifter/kernels/hip/linear/projection/bf16/bf16_dispatch.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace shifter_native::ops {
namespace {
thread_local ProjectionPhase projection_phase = ProjectionPhase::Decode;

std::int64_t checked_numel(const Tensor& tensor, const char* label) {
    std::int64_t total = 1;
    for (const std::int32_t extent : tensor.ne) {
        if (extent <= 0) {
            throw std::invalid_argument(std::string("linear: ") + label +
                                        " dimensions must be positive");
        }
        if (total > std::numeric_limits<std::int64_t>::max() / extent) {
            throw std::overflow_error("linear: tensor size overflows int64");
        }
        total *= extent;
    }
    return total;
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void validate_linear_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
        return;
    }
    throw std::invalid_argument("linear: invalid compute policy");
}

void validate_linear_semantics(const Tensor& x, const Weight& w, const Tensor& out,
                               LinearPolicy policy, CudaExecutionView execution, bool zero_padding = false) {
    if (x.device != execution.device() || w.device != execution.device() ||
        out.device != execution.device()) {
        throw std::invalid_argument("linear: operands must belong to the execution device");
    }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("linear: x/out must be BF16");
    }
    (void)checked_numel(x, "x");
    (void)checked_numel(out, "out");
    if (x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("linear: x must have shape [K,T]");
    }
    if (out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("linear: out must have shape [N,T]");
    }
    if (w.n <= 0 || w.k <= 0) {
        throw std::invalid_argument("linear: weight n/k must be positive");
    }
    if ((zero_padding ? x.ne[0] > w.k : x.ne[0] != w.k) ||
        out.ne[0] != w.n || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("linear: expected [K,T] x [N,K] -> [N,T]");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear: x/out must be contiguous");
    }
    if (!aligned_to(x.data, 16) || !aligned_to(out.data, 16)) {
        throw std::invalid_argument("linear: x/out must be non-null and 16-byte aligned");
    }
    validate_linear_policy(policy);
}

void dispatch_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                     MemoryArena* workspace, hipStream_t stream) {
    if (quant_library::is_type(w.qtype)) return library::execute(x,w,{&out,1},policy,stream);
    if (detail::is_pquant(w.qtype)) return detail::pquant_linear(x,w,out,workspace,stream,allows_a8(policy),allows_a4(policy));
    switch (w.qtype) {
    case QType::BF16:
        detail::bf16_dispatch(x, w, out, policy, stream);
        return;
    case QType::FP32:
    case QType::INT32:
        break;
    }
    throw std::invalid_argument("linear: unsupported weight qtype");
}

} // namespace

std::size_t linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                            std::int32_t input_rows, LinearPolicy policy,
                                            std::int32_t min_tokens, std::int32_t max_tokens) {
    validate_linear_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("linear workspace: invalid token interval");
    }

    if(quant_library::is_type(qtype))return 0;
    if (detail::is_pquant(qtype)) {
        return detail::pquant_capacity(qtype, output_rows, input_rows, min_tokens, max_tokens,
                                       allows_a4(policy));
    }
    switch (qtype) {
    case QType::BF16:
        (void)detail::select_bf16_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_bf16_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::FP32:
    case QType::INT32:
        break;
    }
    throw std::invalid_argument("linear workspace: unsupported weight qtype");
}

std::size_t linear_workspace_capacity_bytes(const Weight& weight, LinearPolicy policy,
                                            std::int32_t min_tokens, std::int32_t max_tokens) {
    // Wide A1S1 heads dispatch to packed A8 GEMV for one column and packed
    // A16 for 2–32 columns. Only an actually tiled weight needs repacking.
    if (weight.qtype == QType::PQ_INT6_G8_A1S1_BF16 && weight.k == 2048 &&
        weight.n > 16384 && weight.n % 128 == 0 &&
        !weight.pre_rotation_scales && !weight.a4_offsets && weight.shi_clipping[0] == 0 &&
        min_tokens > 0 && max_tokens >= min_tokens && max_tokens <= 32 &&
        valid_linear_policy(policy) &&
        (min_tokens > 1 || (allows_a8(policy) && detail::pquant_int8_outlier_protection()))) {
        const auto repack = detail::a1s1_tiled(weight)
            ? std::size_t(weight.n) * weight.k * 25 / 32 + 256 : 0;
        const auto gemv = min_tokens == 1
            ? detail::pquant_a8_bytes(weight.n, weight.k, 1, true) + 2 * weight.k : 0;
        return repack + std::max(gemv, detail::pquant_a16_matrix_bytes(
            weight.n, weight.k, max_tokens));
    }
    return linear_workspace_capacity_bytes(weight.qtype, weight.n, weight.k, policy,
                                           min_tokens, max_tokens);
}

void linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
            MemoryArena& workspace, CudaExecutionView execution) {
    validate_linear_semantics(x, w, out, policy, execution);
    if (workspace.device() != execution.device()) {
        throw std::invalid_argument("linear: workspace belongs to another device");
    }
    dispatch_linear(x, w, out, policy, &workspace, execution.stream());
}

ProjectionPhaseScope::ProjectionPhaseScope(ProjectionPhase phase) noexcept : previous_(projection_phase) {
    projection_phase = phase;
}

ProjectionPhaseScope::~ProjectionPhaseScope() {
    projection_phase = previous_;
}

ProjectionPhase ProjectionPhaseScope::current() noexcept {
    return projection_phase;
}

void linear_h512(const Tensor& input, const Weight& weight, Tensor& output,
                 LinearPolicy policy, MemoryArena& workspace, const DeviceContext& device,
                 CudaExecutionView execution, H512InputLayout layout) {
    validate_linear_semantics(input, weight, output, policy, execution, true);
    if (!weight.rotation_signs || weight.k % 512 != 0 || weight.k - input.ne[0] >= 512)
        throw std::invalid_argument("invalid H512 projection geometry");
    if (workspace.device() != execution.device() || device.device() != execution.device())
        throw std::invalid_argument("H512 projection operands belong to different devices");

    const int columns = input.ne[1];
    // Single-column and independent narrow-row routes have qualified A8
    // implementations. Each implementation still checks its own geometry.
    if (select_projection_activation(policy, columns, 1) == ProjectionActivation::A8) {
        if (layout.repeated_weight_tail && execution.stream() == device.stream() &&
            detail::try_repeated_tail_h512_a8(input, weight, output, workspace, device))
            return;
        if (layout.independent_rows &&
            detail::try_narrow_h512_a8(input, weight, output, workspace, execution))
            return;
        if (columns == 1 && input.ne[0] != weight.k &&
            detail::try_flat_h512_a8(input, weight, output, workspace, execution.stream()))
            return;
    }

    if (input.ne[0] == weight.k)
        return dispatch_linear(input, weight, output, policy, &workspace, execution.stream());

    auto scope = workspace.scope();
    auto padded = workspace.alloc(DType::BF16, {weight.k, columns}, 256);
    CUDA_CHECK(hipMemsetAsync(padded.data, 0, padded.bytes(), execution.stream()));
    CUDA_CHECK(hipMemcpy2DAsync(padded.data, padded.nb[1], input.data, input.nb[1],
                               input.ne[0] * sizeof(std::uint16_t), columns,
                               hipMemcpyDeviceToDevice, execution.stream()));
    dispatch_linear(padded, weight, output, policy, &workspace, execution.stream());
}

void linear(const Tensor& x, const Weight& w, Tensor& out, CudaExecutionView execution) {
    validate_linear_semantics(x, w, out, LinearPolicy::A16Only, execution);
    dispatch_linear(x, w, out, LinearPolicy::A16Only, nullptr, execution.stream());
}

} // namespace shifter_native::ops
