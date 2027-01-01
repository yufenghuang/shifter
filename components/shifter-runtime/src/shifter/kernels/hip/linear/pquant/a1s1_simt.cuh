#include "hip/hip_runtime.h"
#pragma once
#include "shifter/kernels/hip/linear/pquant/a16_sliced.cuh"
namespace shifter_native::ops::detail {
template<int Bits,int T,int W,int K=0,bool DomainInput=false,class Output,class Epilogue>
__device__ __forceinline__ void a1s1_a16_simt_body(PquantOperands p,Output out,Epilogue ep,PquantDomains ds,int tile,float* shared){
 const int lane=threadIdx.x&31,warp=threadIdx.x/32,split=warp%W,local=warp/W,row=tile*(4/W)+local;
 float acc[T][2]={};
 const int hidden=K?K:p.k;
 #pragma unroll (K?K/(256*W):2)
 for(int col=(split*32+lane)*8;col<hidden;col+=256*W){
  const auto w=channel_eight(p.codes,p.high,row,col,p.k,Bits,true,false);const unsigned ww[2]={w.x,w.y};
  float weights[8];
  #pragma unroll
  for(int j=0;j<8;++j)weights[j]=float(static_cast<signed char>(ww[j/4]>>((j%4)*8)));
  #pragma unroll
  for(int t=0;t<T;++t)if(t<p.tokens){const auto x=*reinterpret_cast<const uint4*>(p.x+(std::int64_t(DomainInput?ds.index(row)*p.tokens:0)+t)*p.k+col);const unsigned xx[4]={x.x,x.y,x.z,x.w};
   #pragma unroll
   for(int j=0;j<4;++j){const auto a=common::bf16x2_bits_to_float2(xx[j]);acc[t][0]=fmaf(weights[j*2],a.x,acc[t][0]);acc[t][1]=fmaf(weights[j*2+1],a.y,acc[t][1]);}
  }
 }
 #pragma unroll
 for(int t=0;t<T;++t){acc[t][0]+=acc[t][1];for(int d=16;d;d/=2)acc[t][0]+=__shfl_down_sync(0xffffffffu,acc[t][0],d);}
 if constexpr(W>1){auto& partial=*reinterpret_cast<float(*)[4/W][W][T]>(shared);if(!lane)for(int t=0;t<T;++t)partial[local][split][t]=acc[t][0];__syncthreads();
  if(!lane&&!split)for(int t=0;t<T;++t)for(int s=1;s<W;++s)acc[t][0]+=partial[local][s][t];
 }
 if(!lane&&!split){const float co=__bfloat162float(p.scales[std::int64_t(row/128)*(128+p.k)+row%128]);
  for(int t=0;t<T;++t)if(t<p.tokens)out.store(row,t,ep.apply(row,t,acc[t][0]*co));
 }
}
template<int Bits,int T,int W,int K=0,bool DomainInput=false,class Output,class Epilogue>
__global__ __launch_bounds__(128,4) void a1s1_a16_simt(PquantOperands p,Output out,Epilogue ep,PquantDomains ds={}){__shared__ float shared[4*T];a1s1_a16_simt_body<Bits,T,W,K,DomainInput>(p,out,ep,ds,blockIdx.x,shared);}

}
