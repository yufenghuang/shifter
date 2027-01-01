#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/hip/packed_projection_operands.cuh"

namespace shifter_native::ops::detail {
struct DoubleScratch { float *sa,*sw,*v0,*fine,*rotated; unsigned char *a,*w; };
// The immutable base codes are decoded in MMA registers. Only the smaller
// correction plane is expanded in explicit per-call workspace.
// Expand eight signed INT2 correction codes per word, eight rows per CTA.
__global__ void double_pack_correction(PquantOperands p,DoubleScratch s,int begin,int rows,int kc){
 const int row=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32,global=begin+row;
 if(row>=rows)return;
 if(!lane){float co=__bfloat162float(p.scales[std::int64_t(global/128)*(128+p.k)+global%128]);s.sw[row]=co;s.sw[rows+row]=co;}
 for(int word=lane;word<kc/8;word+=32){
  unsigned v=word<p.k/32?reinterpret_cast<const unsigned short*>(p.high+std::int64_t(global)*p.k/16)[word]:0u;
  v=(v|(v<<8))&0x00ff00ffu;
  v=(v|(v<<4))&0x0f0f0f0fu;
  v=(v|(v<<2))&0x33333333u;
  const unsigned lo=v&0x11111111u,hi=v&0x22222222u;
  v=lo|(hi&~(lo<<1))|(hi<<2);
  reinterpret_cast<unsigned*>(s.w)[std::int64_t(row)*(kc/8)+word]=v;
 }
}
struct DoubleFloatOutput {float* data;int rows;};
struct DoubleFloatFinish {
 template<class S> static constexpr int kSharedBytes=0;
 template<class S,bool Full,class Output> __device__ void finish_tile(Output output,unsigned char*,float(&v)[S::kMmaTokens][S::kMmaRows][4],int rb,int tb,int,int tokens)const{
  const int tid=threadIdx.x-S::kProducerThreads,warp=tid/32,lane=tid&31;
#pragma unroll
  for(int mt=0;mt<S::kMmaTokens;++mt)
#pragma unroll
  for(int mr=0;mr<S::kMmaRows;++mr)
#pragma unroll
  for(int j=0;j<4;j+=2){
   const int t=tb+(warp/S::kWarpsRows)*S::kWarpTokens+mt*16+(lane>>2)+(j>=2?8:0);
   const int r=rb+(warp%S::kWarpsRows)*S::kWarpRows+mr*8+2*(lane&3);
   if(t<tokens){
    const float a=v[mt][mr][j],b=v[mt][mr][j+1];
    *reinterpret_cast<float2*>(output.data+std::int64_t(t)*output.rows+r)=make_float2(a/(1.f+expf(-a)),b/(1.f+expf(-b)));
   }
  }
 }
};
struct DoubleOutputFinish {
 const float* gate;
 __hip_bfloat16* output;
 int rows,mode;
 template<class S> static constexpr int kSharedBytes=0;
 template<class S,bool Full,class Output> __device__ void finish_tile(Output,unsigned char*,float(&v)[S::kMmaTokens][S::kMmaRows][4],int rb,int tb,int,int tokens)const{
  const int tid=threadIdx.x-S::kProducerThreads,warp=tid/32,lane=tid&31;
#pragma unroll
  for(int mt=0;mt<S::kMmaTokens;++mt)
#pragma unroll
  for(int mr=0;mr<S::kMmaRows;++mr)
#pragma unroll
  for(int j=0;j<4;j+=2){
   const int t=tb+(warp/S::kWarpsRows)*S::kWarpTokens+mt*16+(lane>>2)+(j>=2?8:0);
   const int r=rb+(warp%S::kWarpsRows)*S::kWarpRows+mr*8+2*(lane&3);
   if(t<tokens){
    const auto i=std::int64_t(t)*rows+r;
    float a=v[mt][mr][j],b=v[mt][mr][j+1];
    if(mode==2){const float2 g=*reinterpret_cast<const float2*>(gate+i);a=g.x*a;b=g.y*b;}
    else if(mode==1){const float2 z=__bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(output+i));a+=z.x;b+=z.y;}
    *reinterpret_cast<__hip_bfloat162*>(output+i)=__floats2bfloat162_rn(a,b);
   }
  }
 }
};
// Short batches use smaller token/row tiles to occupy more SMs. Large
// contractions retain weight reuse; a partial final tile is handled separately.
}
