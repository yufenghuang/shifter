#include "hip/hip_runtime.h"
#pragma once
#include "shifter/kernels/hip/common/numeric/hadamard.cuh"
#include "shifter/kernels/hip/common/quant/channel_int.cuh"
#include <type_traits>
namespace shifter_native::ops::detail::moe_cuda::groupwise_int {
template<class T>
__device__ inline float channel_input(T x) {
 if constexpr(std::is_same_v<T,__hip_bfloat16>)return __bfloat162float(x);
 else return float(x);
}
// Dynamic RMS threshold; every excluded outlier is accumulated exactly in FP32.
// The regular contraction uses native signed INT8 dot products.
template<int K,int Rows,class Matrix,class Input>
__device__ inline void channel_a8_dot(Matrix m,int row,const Input* x,int bits,float (&result)[Rows]) {
 const int lane=threadIdx.x&31;const auto* scales=m.scales+std::int64_t(row/128)*(128+K);
 if(m.signs){
  float v[K/32];signed_h512_warp<K>([&](int c){return channel_input(x[c]);},m.signs,v);
  float energy=0;for(int i=0;i<K/32;++i){v[i]*=__bfloat162float(scales[128+i*32+lane]);energy=fmaf(v[i],v[i],energy);}
  for(int d=16;d;d>>=1)energy+=__shfl_xor_sync(0xffffffffu,energy,d);
  const float threshold=6.f*sqrtf(energy/K);float peak=0;
  for(int i=0;i<K/32;++i)if(fabsf(v[i])<=threshold)peak=fmaxf(peak,fabsf(v[i]));
  for(int d=16;d;d>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,d));
  const float scale=fmaxf(peak/127.f,1.e-30f);int accum[Rows]={};float sparse[Rows]={};
  for(int i=0;i<K/32;++i){const bool out=fabsf(v[i])>threshold;const int code=out?0:max(-127,min(127,__float2int_rn(v[i]/scale)));
   for(int r=0;r<Rows;++r){const int w=m.code(row+r,i*32+lane,K,bits,m.append,m.g16);accum[r]+=w*code;if(out)sparse[r]=fmaf(float(w),v[i],sparse[r]);}
  }
  for(int r=0;r<Rows;++r){for(int d=16;d;d>>=1){accum[r]+=__shfl_down_sync(0xffffffffu,accum[r],d);sparse[r]+=__shfl_down_sync(0xffffffffu,sparse[r],d);}result[r]=(accum[r]*scale+sparse[r])*__bfloat162float(scales[(row+r)%128]);}
  return;
 }
 float energy=0;
 for(int col=lane;col<K;col+=32){const float v=channel_input(x[col])*__bfloat162float(scales[128+col]);energy=fmaf(v,v,energy);}
 for(int d=16;d;d>>=1)energy+=__shfl_xor_sync(0xffffffffu,energy,d);
 const float threshold=6.f*sqrtf(energy/K);
 float peak=0;
 for(int col=lane;col<K;col+=32){const float v=fabsf(channel_input(x[col])*__bfloat162float(scales[128+col]));if(v<=threshold)peak=fmaxf(peak,v);}
 for(int d=16;d;d>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,d));
 const float scale=fmaxf(peak/127.f,1.e-30f),inverse=1.f/scale;
 int accum[Rows]={};float outliers[Rows]={};
 for(int col=lane*4;col<K;col+=128){unsigned activation=0;float residual[4];
  #pragma unroll
  for(int j=0;j<4;++j){const float v=channel_input(x[col+j])*__bfloat162float(scales[128+col+j]);const bool out=fabsf(v)>threshold;const int q=out?0:max(-127,min(127,__float2int_rn(v*inverse)));activation|=unsigned(q&255)<<(j*8);residual[j]=out?v:0.f;}
  #pragma unroll
  for(int r=0;r<Rows;++r){unsigned weight=0;
   #pragma unroll
   for(int j=0;j<4;++j){const int q=m.code(row+r,col+j,K,bits,m.append,m.g16);weight|=unsigned(q&255)<<(j*8);outliers[r]=fmaf(float(q),residual[j],outliers[r]);}
   accum[r]=__dp4a(int(weight),int(activation),accum[r]);
  }
 }
 #pragma unroll
 for(int r=0;r<Rows;++r){for(int d=16;d;d>>=1){accum[r]+=__shfl_down_sync(0xffffffffu,accum[r],d);outliers[r]+=__shfl_down_sync(0xffffffffu,outliers[r],d);}result[r]=(float(accum[r])*scale+outliers[r])*__bfloat162float(scales[(row+r)%128]);}
}
}
