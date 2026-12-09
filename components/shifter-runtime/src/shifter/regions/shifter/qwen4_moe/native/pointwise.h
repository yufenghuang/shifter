#pragma once

#include <cstddef>
#include <cstdint>

#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"
#include "shifter/recipes/types/cuda/native/core/arena.h"

namespace shifter_native::models::qwen4_moe {

// Zero several independent device ranges with one launch.
struct ClearRange { void* data; std::size_t bytes; };
inline constexpr int kMaxClearRanges = 128;
void clear_ranges(const ClearRange* ranges, int count, CudaExecutionView execution);
// Softmax probability of the argmax row winner[0], written as FP32 bits into winner[1].
void draft_confidence(const Tensor& scores, Tensor& winner, CudaExecutionView execution);
void convert_bf16(const Tensor& source, Tensor& destination, CudaExecutionView execution);
void transpose_bf16(const Tensor& source, Tensor& destination, CudaExecutionView execution);
void normalize_segments(const Tensor& input, const Tensor& weights, Tensor& output,
                        int groups, float epsilon, CudaExecutionView execution);
void inject_and_normalize_segments(Tensor& residual, const Tensor& value, const Tensor& gates,
                                  const Tensor& weights, Tensor& output, float epsilon,
                                  CudaExecutionView execution);
void prefill_up_mix(const Tensor& low, const Tensor& weights, const Tensor& norm, Tensor& out, CudaExecutionView exec);
// Large-window hyperconnection stages (see hc_large_prepare in pointwise.cu). The prepare stage updates the
// residual in place, writes per-token INT8 rotated activations and scales for the down GEMM, the inverse RMS
// of every stream and the four injection logits. The up-mix rebuilds the normalized streams from them.
void hc_large_prepare(Tensor& residual, const Tensor* pending_value, const Tensor* pending_gates, const float* norm,
                      const std::int8_t* signs, const std::int8_t* inject_codes, const void* inject_scales,
                      std::int8_t* codes, float* code_scales, Tensor& inverse, Tensor& injection, float epsilon,
                      CudaExecutionView exec);
bool supports_hc_large_up_mix_int8(const DeviceCapabilities&);
// INT8 up-mix (large windows): low is coded per token (amax / 127), the SQ8 up codes/scales are used directly.
void hc_large_up_mix_int8(const Tensor& low, const std::int8_t* codes, const void* code_scales, const Tensor& residual,
                          const Tensor& inverse, const float* gain, Tensor& out, MemoryArena& work, CudaExecutionView exec);
void hc_large_up_mix(const Tensor& low, const Tensor& weights, const Tensor& residual, const Tensor& inverse,
                     const float* gain, Tensor& out, CudaExecutionView exec);

void stream_expand(const Tensor& embedding, Tensor& residual, int streams, CudaExecutionView execution);
void stream_mix(const Tensor& normalized, const Tensor& gates, Tensor& output,
                int streams, CudaExecutionView execution);
void stream_inject(Tensor& residual, const Tensor& output, const Tensor& gates,
                   CudaExecutionView execution);
void scale_silu(Tensor& tensor, float multiplier, CudaExecutionView execution);
void scale_sigmoid(Tensor& output, const Tensor& gate, CudaExecutionView execution);
void gdn_control(const Tensor& a, const Tensor& b, const Tensor& a_log, const Tensor& bias,
                 Tensor& decay, Tensor& beta, CudaExecutionView execution);
void split_attention_query(const Tensor& combined, Tensor& query, Tensor& gate, int head_dim,
                           CudaExecutionView execution);
bool supports_engram_projection_window(const DeviceCapabilities&, int input_width, int rows);
void engram_project_four(const Tensor& input, const Tensor& weight, Tensor& output,
                         CudaExecutionView exec);
void add_ple(const Tensor& key, const Tensor& query, const Tensor& value, Tensor& update,
             int columns, CudaExecutionView execution);
void dilated_silu(const Tensor& x, const Tensor& weights, const Tensor& previous, Tensor& next,
                  Tensor& output, int dilation, CudaExecutionView execution);
void add_rows(Tensor& output, const Tensor& addend, CudaExecutionView execution);
void add_shared_expert(Tensor& output, const Tensor& shared, const Tensor& coefficients,
                       CudaExecutionView execution);
void gather_columns(const Tensor& source, const Tensor& positions, Tensor& output, CudaExecutionView execution);
void rounded_swiglu(const Tensor& gate, const Tensor& up, Tensor& output, CudaExecutionView execution,
                    bool dependent = false);
inline constexpr bool supports_specialized_router(int experts, int paths) {
    return experts == 256 && paths == 8;
}
bool supports_rounded_route_overlap(const DeviceCapabilities&);
// Rows [0, experts) of each logits column score the routed experts and row experts gates the
// shared expert; logits.ne[0] >= experts + 1 is the column stride.
void select_rounded_routes(const Tensor& logits, int experts, Tensor& ids, Tensor& coefficients,
                           Tensor& shared, CudaExecutionView execution, bool overlap = false);
void reduce_routes(const Tensor& source, const Tensor& ids, const Tensor& coefficients,
                   Tensor& output, CudaExecutionView execution, const int* order = nullptr);

} // namespace shifter_native::models::qwen4_moe
