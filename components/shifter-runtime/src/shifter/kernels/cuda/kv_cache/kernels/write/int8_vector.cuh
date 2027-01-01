// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter/kernels/cuda/kv_cache/kernels/layout.cuh"
#include "shifter/kernels/cuda/kv_cache/kernels/hadamard.cuh"
#include "shifter/kernels/cuda/common/quant/integer.cuh"
#include "shifter/kernels/cuda/common/cuda/reduce.cuh"
#include "shifter/recipes/types/cuda/native/core/pdl.cuh"
namespace shifter_native::ops::detail::kv {
// One warp per complete token/head vector. Q receives the same basis transform
// in attention; rotated V is restored after PV normalization, before its consumer.
template<class Geometry,class Metadata,bool MultiBatch=false,bool Page=false>
__global__ __launch_bounds__(256) void write_i8_vector_kernel(
 const __nv_bfloat16* k,const __nv_bfloat16* v,const std::int32_t* positions,Metadata metadata,
 std::int8_t* cache_k,std::int8_t* cache_v,__half* scale_k,__half* scale_v,std::int32_t width){
 pdl::wait_for_dependencies();
 if(!threadIdx.x)pdl::trigger_dependents();
 if constexpr(MultiBatch){const int batch=blockIdx.z;metadata.table_rows+=batch;
  if(metadata.valid_columns)metadata.valid_columns+=batch;
  k+=std::int64_t(batch)*width*256*Geometry::KVHeads;v+=std::int64_t(batch)*width*256*Geometry::KVHeads;
  positions+=batch*width;}
 const int warp=threadIdx.x/32,lane=threadIdx.x%32,unit=blockIdx.x*8+warp;
 const int head=Page?int(blockIdx.y):unit%Geometry::KVHeads;
 const int token=Page?unit:unit/Geometry::KVHeads;
 if(token>=metadata.valid_tokens(width))return;
 const int position=positions[0]+token;
 const auto* table=metadata.block_table();std::int64_t page=lane==0?lookup_page(table,position):0;
 page=__shfl_sync(0xffffffffu,page,0);
 float key[8],value[8];
 #pragma unroll
 for(int r=0;r<8;++r){const auto src=source_offset<Geometry>(head,lane+32*r,token);
  key[r]=__bfloat162float(k[src]);value[r]=__bfloat162float(v[src]);}
 normalized_hadamard_d256_inplace(key,lane);normalized_hadamard_d256_inplace(value,lane);
 float km=0,vm=0;
 #pragma unroll
 for(int r=0;r<8;++r){km=fmaxf(km,fabsf(key[r]));vm=fmaxf(vm,fabsf(value[r]));}
 const auto kq=common::int8_fp16_scale(common::warp_max(km));
 const auto vq=common::int8_fp16_scale(common::warp_max(vm));
 #pragma unroll
 for(int r=0;r<8;++r){const auto at=Int8VectorLayout::code_offset(page,head,lane+32*r,position&kPageMask);
  cache_k[at]=common::int8_quant_code(key[r],kq.inverse_scale);
  cache_v[at]=common::int8_quant_code(value[r],vq.inverse_scale);}
 if(!lane){const auto at=Int8VectorLayout::scale_offset(page,head,position&kPageMask);
  scale_k[at]=kq.scale;scale_v[at]=vq.scale;}
}
}
