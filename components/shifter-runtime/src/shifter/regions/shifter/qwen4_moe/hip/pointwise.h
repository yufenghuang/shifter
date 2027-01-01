#include "hip/hip_runtime.h"
#pragma once

#include <span>

#include "shifter/kernels/hip/linear/pquant/materialize.h"
#include <cstddef>
#include <cstdint>

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/tensor.h"
#include "shifter/recipes/types/hip/native/core/arena.h"


namespace shifter_native::models::qwen4_moe {

// Zero several independent device ranges with one launch. More of them would not fit the 768 bytes that a queue of our own holds for
// a kernel's arguments (256 are HIP's): the kernel would go through HIP, and the host would wait for the queue.
struct ClearRange { void* data; std::size_t bytes; };
inline constexpr int kMaxClearRanges = 32;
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
// residual in place, writes the activations of the down GEMM (rotated INT8 with a scale per token for SQ8 rows, rotated BF16
// for SQ9, normalized BF16 for BF16 rows; the four rows of `inject` have that encoding), the inverse RMS
// of every stream and the four injection logits. The up-mix rebuilds the normalized streams from them.
void hc_large_prepare(Tensor& residual, const Tensor* pending_value, const Tensor* pending_gates, const float* norm,
                      const ops::PackedRows& inject, ops::PackedRowEncoding encoding,
                      void* codes, float* code_scales, Tensor& inverse, Tensor& injection, float epsilon,
                      CudaExecutionView exec);
bool supports_hc_large_up_mix_int8(const DeviceCapabilities&);
// INT8 up-mix (large windows): low is coded per token (amax / 127), the SQ8 up codes/scales are used directly.
void hc_large_up_mix_int8(const Tensor& low, const std::int8_t* codes, const void* code_scales, const Tensor& residual,
                          const Tensor& inverse, const float* gain, Tensor& out, MemoryArena& work, CudaExecutionView exec);
inline constexpr std::size_t kHcSigmoidTableBytes = (1u << 16) * sizeof(std::uint16_t);
void prepare_hc_sigmoid_table(std::uint16_t* table, CudaExecutionView exec);
// The same up-mix when the low-rank vector is already coded (hc_down_a8_encoded): `codes_x`/`scales_x` hold the
// per-token INT8 values and scales that hc_large_up_mix_int8 would have produced.
void hc_large_up_mix_int8_encoded(const std::int8_t* codes_x, const float* scales_x, int tokens, const std::int8_t* codes,
                                  const void* code_scales, const Tensor& residual, const Tensor& inverse, const float* gain,
                                  Tensor& out, const std::uint16_t* sigmoid_table, CudaExecutionView exec);
// BF16 low rank and weights. `sigmoid_table` as above, or null.
void hc_large_up_mix(const Tensor& low, const Tensor& weights, const Tensor& residual, const Tensor& inverse,
                     const float* gain, Tensor& out, const std::uint16_t* sigmoid_table, CudaExecutionView exec);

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
void prepare_attention_qk_prefill(const Tensor& query_gate, const Tensor& keys,
                                  const Tensor& query_weight, const Tensor& key_weight,
                                  const Tensor& positions, float eps, Tensor& query, Tensor& key,
                                  Tensor& gate, CudaExecutionView exec, int first_query = 0);
bool supports_engram_projection_window(const DeviceCapabilities&, int input_width, int rows);
void engram_project_window(const Tensor& input, const Tensor& weight, Tensor& output,
                           CudaExecutionView exec);
// Tensor-core form of the window projection for consistent execution (one to eight columns of width 2048, 16-row tiles).
void engram_project_window_mma(const Tensor& input, const Tensor& weight, Tensor& output, CudaExecutionView exec);
void add_ple(const Tensor& key, const Tensor& query, const Tensor& value, Tensor& update,
             int columns, CudaExecutionView execution);
// The Engram update of up to 32 columns, `sequences` windows of columns / sequences each, in two kernels: the same values as
// normalize_segments, add_ple, dilated_silu and add_rows one after another. `histories[s]` is the sequence's convolution
// history [full width][history]; `records[s]`, if set, receives the history after each column, else the history advances.
struct EngramStep {
    Tensor key, value, residual;                    // [full][columns], [width][columns], [full][columns]
    Tensor key_gain, query_gain, conv_gain;         // FP32 [full]
    Tensor convolution;                             // BF16 [taps][full]
    Tensor gate, norm;                              // scratch like residual
    std::span<const Tensor> histories;
    std::span<void* const> records;
    int dilation = 1;
    float epsilon = 0.f;
    const std::uint32_t* tree = nullptr;            // windows with records: on the card, five words each, of which the first is the draft tree (native/host/window_tree.h)
};
bool engram_step_supported(const EngramStep& step);
void launch_engram_step(EngramStep& step, CudaExecutionView execution);
// Prefill windows of 512 rows and more (from dev04): normalisations with the gate, and the convolution on the live state.
void ple_rms_gate(const Tensor& key, const Tensor& query, const Tensor& value, const Tensor& key_gain,
                  const Tensor& query_gain, float epsilon, Tensor& gate, int streams, CudaExecutionView execution);
void ple_convolve_in_place(const Tensor& x, const Tensor& weights, Tensor& state, const Tensor& gate,
                           Tensor& residual, int dilation, CudaExecutionView execution);
void dilated_silu(const Tensor& x, const Tensor& weights, const Tensor& previous, Tensor& next,
                  Tensor& output, int dilation, CudaExecutionView execution);
void apply_ple_verifier(const Tensor& x, const Tensor& w, const Tensor& previous, Tensor& next,
                    const Tensor& gate, Tensor& residual, int dilation, CudaExecutionView exec);
// The Engram update of every row of a verification window (key/residual norms, gate, gated-value norm, dilated convolution,
// residual update, prefix states) in two launches; bit-identical to ple()'s one-row chain. `prefixes` is the first prefix
// slot; slot c holds the convolution state after row c.
void ple_verify_window(const Tensor& key, const Tensor& value, Tensor& residual, const Tensor& key_gain,
                       const Tensor& query_gain, const Tensor& conv_gain, float epsilon, const Tensor& convolution,
                       const Tensor& live_state, Tensor& prefixes, Tensor& gated, Tensor& normalized, int streams,
                       int dilation, CudaExecutionView exec);
void add_rows(Tensor& output, const Tensor& addend, CudaExecutionView execution);
// Copies each column of `x` (bf16 [2048][count]) to row (pos[i] mod `ring_rows`) of tap `tap` of a bf16 ring
// [taps][ring_rows][2048] (device-visible memory, such as mapped pinned host memory).
void record_taps(const Tensor& x, const Tensor& pos, void* ring, int tap, int ring_rows, CudaExecutionView execution);
// Several sequences: column c belongs to sequence slots.slot[c / slots.width], whose ring follows the rings of the
// slots before it (`taps` rings of `ring_rows` rows each per slot).
struct TapColumns { int slot[32]; int width = 1; int taps = 5; };
void record_taps_batch(const Tensor& x, const Tensor& pos, void* ring, int tap, int ring_rows, const TapColumns& slots,
                       CudaExecutionView execution);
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
