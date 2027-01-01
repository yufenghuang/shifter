#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include <cstdint>

namespace shifter_native::models::qwen4_moe::sycl_backend {

// Logits are [token, stride] with the shared expert gate in column experts.
// Results are [token, path] in ascending expert-ID order.
sycl::event select_routes(sycl::queue& queue, const std::uint16_t* logits, int tokens, int stride,
                          int experts, int paths, int* ids, float* coefficients, float* shared,
                          const sycl::event& dependency = {});

sycl::event project_and_select_routes(sycl::queue& queue, const std::uint16_t* input,
    const std::uint16_t* weights, const std::uint16_t* shared_weights, int tokens, int width,
    int experts, int paths, int* ids, float* coefficients, float* shared,
    const sycl::event& dependency = {}, bool split_projection = false);
sycl::event select_routes_parallel(sycl::queue& queue, const std::uint16_t* logits, int tokens, int stride,
    int experts, int paths, int* ids, float* coefficients, float* shared, const sycl::event& dependency = {});
// Decode windows (at most four tokens, eight paths, at most 256 experts): one sub-group per token selects its paths
// without barriers and the kernel also emits `route_info` for the expert kernels (see expert_decode.h).
sycl::event select_routes_window(sycl::queue& queue, const std::uint16_t* logits, int tokens, int stride,
    int experts, int paths, int* ids, float* coefficients, float* shared, int* route_info,
    const sycl::event& dependency = {});
// Prefill-sized selection (any token count, eight paths, at most 256 experts): one sub-group per token.
sycl::event select_routes_subgroup(sycl::queue& queue, const std::uint16_t* logits, int tokens, int stride,
    int experts, int paths, int* ids, float* coefficients, float* shared, const sycl::event& dependency = {});
// Router logits with one sub-group per row, 16-byte loads and at most four tokens (width a multiple of 128).
// Faster than the four-part kernel below; the reduction order differs, so results may differ by one BF16 ulp.
sycl::event project_router_rows(sycl::queue& queue, const std::uint16_t* input,
    const std::uint16_t* weights, const std::uint16_t* shared_weights, int tokens, int width,
    int experts, std::uint16_t* logits, const sycl::event& dependency = {});
sycl::event project_router_split4(sycl::queue& queue, const std::uint16_t* input,
    const std::uint16_t* weights, const std::uint16_t* shared_weights, int tokens, int width,
    int experts, std::uint16_t* logits, const sycl::event& dependency = {});
sycl::event project_router_xmx(sycl::queue& queue, const std::uint16_t* input,
    const std::uint16_t* weights, const std::uint16_t* shared_weights, int tokens, int width,
    int experts, sycl::ext::oneapi::bfloat16* packed, std::uint16_t* logits,
    const sycl::event& dependency = {});
sycl::event expert_swiglu(sycl::queue& queue, const std::uint16_t* gate, const std::uint16_t* up,
                          std::uint16_t* output, std::size_t elements, const sycl::event& dependency = {});

sycl::event expert_swiglu_interleaved(sycl::queue& queue, const std::uint16_t* gate_up,
                                      std::uint16_t* output, int paths, int width,
                                      const sycl::event& dependency = {});

// Routed values are [token, path, channel] in logical route order unless
// order maps logical routes to physical rows. Shared values are [token, channel].
sycl::event reduce_experts(sycl::queue& queue, const std::uint16_t* routed, const float* coefficients,
                           const std::uint16_t* shared, const float* shared_coefficients,
                           int tokens, int paths, int width, std::uint16_t* output,
                           const int* order = nullptr, const sycl::event& dependency = {});

// Finishes an expert reduction that moe_gemm_lanes_scatter accumulated in fp32: output = bf16(accumulator + bf16(shared *
// bf16(shared coefficient))) per element, and the accumulator is cleared for the next user.
sycl::event moe_scatter_finalize(sycl::queue& queue, float* accumulator, const std::uint16_t* shared,
                                 const float* shared_coefficients, int tokens, int width, std::uint16_t* output,
                                 const sycl::event& dependency = {});

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
