// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/recipes/types/hip/native/core/buffer.h"
namespace shifter_native::ops::detail {
void prepare_balanced_tiled_weight(Weight&, void* scratch, std::size_t bytes, hipStream_t);
bool supports_balanced_three_stage_wide(const Weight&, int operation, int max_tokens, const hipDeviceProp_t&);
DeviceBuffer balanced_three_prepare(const Weight&,hipStream_t);
std::size_t balanced_three_workspace_bytes(int,int,int);
void balanced_three_projection(const Tensor&,const Weight&,Tensor&,MemoryArena&,hipStream_t,int);
}
