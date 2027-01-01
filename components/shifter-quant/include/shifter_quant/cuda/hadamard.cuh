#pragma once
#include <cuda_bf16.h>
namespace shifter_native::ops::detail {
// Lane-striped signed normalized H512. Each warp owns one complete vector. h512_warp is its butterflies and
// normalization alone, on values already multiplied by their signs.
template<int K>
__device__ inline void h512_warp(float (&v)[K/32]) {
 const int lane=threadIdx.x&31;
 #pragma unroll
 for(int stride=1;stride<32;stride*=2){
  #pragma unroll
  for(int i=0;i<K/32;++i){const float other=__shfl_xor_sync(0xffffffffu,v[i],stride);v[i]=(lane&stride)?other-v[i]:v[i]+other;}
 }
 #pragma unroll
 for(int stride=1;stride<16;stride*=2){
  #pragma unroll
  for(int i=0;i<K/32;++i)if(!(i&stride)){const float a=v[i],b=v[i+stride];v[i]=a+b;v[i+stride]=a-b;}
 }
 #pragma unroll
 for(int i=0;i<K/32;++i)v[i]*=0.04419417382415922f;
}
template<int K,class Value,class Sign>
__device__ inline void signed_h512_warp(Value value,const Sign* signs,float (&v)[K/32]) {
 const int lane=threadIdx.x&31;
 #pragma unroll
 for(int i=0;i<K/32;++i)v[i]=value(i*32+lane)*static_cast<float>(signs[i*32+lane]);
 h512_warp<K>(v);
}
template<int K,class Value,class Sign>
__device__ inline const float* signed_h512_block(Value value,const Sign* signs,float* shared) {
 if(!signs)return nullptr;
 const int warp=threadIdx.x/32,lane=threadIdx.x&31;
 for(int group=warp;group<K/512;group+=blockDim.x/32){
  const int base=group*512;float v[16];
  signed_h512_warp<512>([&](int c){return value(base+c);},signs+base,v);
  #pragma unroll
  for(int i=0;i<16;++i)shared[base+i*32+lane]=v[i];
 }
 __syncthreads();return shared;
}
}
