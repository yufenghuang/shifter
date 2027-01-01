#pragma once
#include "shifter/native/hip_include/shifter_native/ops/linear.h"
#include <functional>
#include <span>

namespace shifter_native::ops::detail {

bool try_narrow_h512_a8(const Tensor& input, const Weight& weight, Tensor& output,
                        MemoryArena& workspace, CudaExecutionView execution);
bool try_repeated_tail_h512_a8(const Tensor& input, const Weight& weight, Tensor& output,
                               MemoryArena& workspace, const DeviceContext& device);

inline bool is_pquant(QType type) {
    return type == QType::PQ_INT4_G8_INT4_BF16 || type == QType::PQ_INT4_G16_A2S2_MSB_BF16 || type == QType::PQ_INT5_G16_A2S2_MSB_BF16 || type == QType::PQ_INT4_G8_A1S1_BF16 || type == QType::PQ_INT5_G8_A1S1_BF16 || type == QType::PQ_INT6_G8_A1S1_BF16 || type == QType::PQ_INT4_G4_INT2_H512_BF16 || type == QType::PQ_INT8_CHANNEL_BF16 ||
           type == QType::PQ_INT4_G8_INT2_BF16 || type == QType::PQ_INT5_G8_INT2_BF16 || type == QType::PQ_INT6_G8_INT2_BF16;
}
// Internal prepared layout. Artifact readers continue to use row-major planes.
inline constexpr QuantLayout kA1s1TiledLayout = static_cast<QuantLayout>(15);
inline bool a1s1_tiled(const Weight& weight) { return weight.layout == kA1s1TiledLayout; }
bool supports_direct_packed_a1s1_projection(const Weight&, int columns);
void validate_pquant_weight(const Weight& weight, bool reads_tiles = false);
inline constexpr QuantLayout kBalancedTiledLayout = static_cast<QuantLayout>(16);
inline constexpr int kPackedBalancedDenseMinTokens = 128;
// Called before the model publishes its immutable weights. Scratch is separate
// from the source and remains live until the stream has finished.
void prepare_a1s1_tiled_weight(Weight&, void* scratch, std::size_t scratch_bytes, hipStream_t);
std::size_t pquant_capacity(QType type, int rows, int k, int first, int last, bool allow_a4=false);
bool try_flat_h512_a8(const Tensor&, const Weight&, Tensor&, MemoryArena&, hipStream_t);
// Apply the weight's signed H512 transform into caller-owned BF16 storage.
void rotate_pquant_bf16_input(const Tensor&, const Weight&, Tensor&, hipStream_t);
void pquant_linear(const Tensor&, const Weight&, Tensor&, MemoryArena*, hipStream_t, bool allow_a8=false, bool allow_a4=false);
void pquant_add(const Tensor&, const Weight&, Tensor&, MemoryArena&, hipStream_t, bool allow_a8=false, bool allow_a4=false);
void pquant_swiglu(const Tensor&, const Weight&, Tensor&, MemoryArena&, hipStream_t, bool allow_a8=false, bool allow_a4=false);
void pquant_split(const Tensor&, const Weight&, std::span<const Tensor>, MemoryArena*, hipStream_t, bool allow_a8=false);
std::size_t pquant_vocabulary_workspace_bytes(int rows, int columns);
std::size_t pquant_pair_capacity(int first_rows,int second_rows,int k,int first,int last,bool allow_a4=false);
std::size_t pquant_pair_repack_capacity(QType type, int rows, int columns, int first, int last);
void pquant_pair_split(const Tensor&,const Weight&,const Weight&,std::span<const Tensor>,MemoryArena&,hipStream_t,LinearPolicy first_policy=LinearPolicy::A16Only,LinearPolicy second_policy=LinearPolicy::A16Only);
void pquant_embedding(const Tensor&, const Weight&, Tensor&, hipStream_t);
// Whether INT8 activation outliers are protected (selects a different A8 contraction).
bool pquant_int8_outlier_protection();
// Down projection of a SQ8 H512 bank whose per-token INT8 activations and scales are produced by a fused kernel
// (`prepare` receives their storage). The epilogue applies the hyperconnection's scale-and-SiLU: with
// a = bf16(bf16(dot) * 0.25), the stored value is bf16(a * sigmoid(a)).
void hc_down_a8(const Weight& w, int tokens, MemoryArena& workspace, Tensor& out, hipStream_t stream,
                const std::function<void(std::int8_t* codes, float* scales)>& prepare);
// The same projection with the hyperconnection's per-token INT8 encoding of the 256 results fused in (gfx12 only):
// `codes` receives tokens x 256 INT8 values and `scales` one FP32 scale a token. Returns false, launching nothing and
// never calling `prepare`, when the weight or device is unsupported; the caller then uses hc_down_a8.
bool hc_down_a8_encoded(const Weight& w, int tokens, MemoryArena& workspace, std::int8_t* codes, float* scales,
                        hipStream_t stream, const std::function<void(std::int8_t* codes, float* scales)>& prepare);
} // namespace shifter_native::ops::detail
