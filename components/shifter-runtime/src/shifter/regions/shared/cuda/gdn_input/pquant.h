#pragma once
#include <array>
#include "shifter/kernels/cuda/linear/pquant/a8.h"
#include "shifter/kernels/cuda/linear/pquant/materialize.h"
#include "shifter/regions/shared/cuda/gdn_input/operands.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
namespace shifter_native::ops::detail {
constexpr bool supports_gdn_projection_geometry(int key_dim, int value_dim, int key_heads,
                                                int value_heads) {
    return key_dim == 128 && value_dim == 128 && key_heads == 16 && value_heads == 32;
}
inline bool supports_gdn_decode_projections(const DeviceCapabilities& device) {
    return device.capability >= 80;
}
void gdn_decode_output_4096(const Tensor& rotated, const Weight& w, Tensor& out, CudaExecutionView execution);
bool try_protected_prefill_linear(const Tensor& input, const Weight& weight, Tensor& out,
                                  MemoryArena& work, cudaStream_t stream);
bool try_attention_prefill_qkv(const Tensor& input, const Weight& weight,
                               std::array<Tensor, 3>& outputs, MemoryArena& work, cudaStream_t stream);
bool try_gdn_prefill_input(const Tensor& x,const Weight& w,Tensor& qkv,Tensor& z,MemoryArena& work,cudaStream_t stream);
bool try_gdn_prefill_output(const Tensor& y, const Tensor& gain, const Tensor& z, const Weight& w,
                            float eps, bool sigmoid, Tensor& out, MemoryArena& workspace, cudaStream_t stream);
void gdn_decode_norm_rotate(const Tensor& y, const Tensor& gain, const Tensor& z, const void* signs,
                            float eps, bool sigmoid, Tensor& rotated, const void* output_weights, cudaStream_t stream);
void gdn_decode_input_2048(const Tensor& rotated, const Weight& weights, const void* controls,
                           const Tensor& log_a, const Tensor& bias, Tensor& decay, Tensor& beta,
                           const Tensor& conv, Tensor& history, const void* recurrent_state, Tensor& q, Tensor& k, Tensor& v,
                           Tensor& z, cudaStream_t stream);
void gdn_decode_packed_input_2048(PackedRows qkv, PackedRows z, PackedRowEncoding encoding,
                                  const float* transformed, const void* controls,
                                  const Tensor& log_a, const Tensor& bias, Tensor& decay, Tensor& beta,
                                  const Tensor& conv, Tensor& history, Tensor& q, Tensor& k, Tensor& v,
                                  Tensor& z_out, cudaStream_t stream);
void pquant_gdn_projection(const Tensor&,const Weight&,Tensor&,Tensor&,cudaStream_t,PquantA8Workspace={});
void launch_pquant_gdn_snapshot_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                   const ConstStateFieldView& conv_states,
                                   const Tensor& valid_columns,
                                   const gdn_input::HistoryDestination& destination, Tensor& query,
                                   Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream, void* prepared = nullptr, float* activation_scales = nullptr, signed char* activation_residual = nullptr);

void launch_pquant_gdn_record_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                 const ConstStateFieldView& conv_states,
                                 const Tensor& valid_columns, Tensor& conv_record, Tensor& query,
                                 Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream);

}
