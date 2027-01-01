#include "hip/hip_runtime.h"
#pragma once
#include "shifter/kernels/hip/linear/pquant/g16_pair.cuh"
#include "shifter/kernels/hip/linear/pquant/a16_matrix.h"
namespace shifter_native::ops::detail {
// Reuse each decoded weight vector across a small batch, following NInfer's
// direct-SIMT route. Input preparation and output storage stay caller-owned.
template<int Bits,int W,int T,int StaticK=0,int Unroll=1,class Output,class Ep>
__device__ __forceinline__ void g16_small_bf16_body(PquantOperands p,const __hip_bfloat16* input,PquantDomains ds,Output out,Ep ep,int block){
 const int k=StaticK?StaticK:p.k;
 const int lane=threadIdx.x&31,warp=threadIdx.x>>5,split=warp%W,local=warp/W,row=block*(8/W)+local;
 const auto* x=input+std::int64_t(ds.index(row))*p.tokens*k;float acc[T][4]={};
 #pragma unroll Unroll
 for(int tile=0;tile<(k+256*W-1)/(256*W);++tile){const int col=tile*256*W+(split*32+lane)*8;if constexpr(!StaticK){if(col>=k)continue;}
  const auto w=channel_eight(p.codes,p.high,row,col,k,Bits,true,true);const unsigned ww[4]={w.x&65535u,w.x>>16,w.y&65535u,w.y>>16};
  #pragma unroll
  for(int t=0;t<T;++t)if(t<p.tokens){const auto a=*reinterpret_cast<const uint4*>(x+std::int64_t(t)*k+col);const unsigned xx[4]={a.x,a.y,a.z,a.w};
   #pragma unroll
   for(int j=0;j<4;++j){const auto v=common::bf16x2_bits_to_float2(xx[j]);acc[t][j]=fmaf(float(static_cast<signed char>(ww[j])),v.x,acc[t][j]);acc[t][j]=fmaf(float(static_cast<signed char>(ww[j]>>8)),v.y,acc[t][j]);}
  }
 }
 float sum[T];
 #pragma unroll
 for(int t=0;t<T;++t){sum[t]=acc[t][0]+acc[t][1]+acc[t][2]+acc[t][3];for(int d=16;d;d>>=1)sum[t]+=__shfl_down_sync(0xffffffffu,sum[t],d);}
 if constexpr(W>1){__shared__ float partial[8/W][W][T];if(!lane)for(int t=0;t<T;++t)partial[local][split][t]=sum[t];__syncthreads();if(!lane&&!split)for(int s=1;s<W;++s)for(int t=0;t<T;++t)sum[t]+=partial[local][s][t];}
 if(!lane&&!split){const float co=__bfloat162float(p.scales[std::int64_t(row/128)*(128+k)+row%128]);for(int t=0;t<T;++t)if(t<p.tokens){const float v[1]={sum[t]*co};linear_finish_row(out,ep,row,t,v,1);}}
}
template<int Bits,int W,int T,int StaticK=0,int Unroll=1,class Output,class Ep>
__global__ __launch_bounds__(256,2) void g16_small_bf16_kernel(PquantOperands p,const __hip_bfloat16* input,PquantDomains ds,Output out,Ep ep){g16_small_bf16_body<Bits,W,T,StaticK,Unroll>(p,input,ds,out,ep,blockIdx.x);}
inline void pquant_g16_small_add(const Tensor& x,const Weight& w,Tensor& out,MemoryArena& ws,hipStream_t stream){
 validate_pquant_weight(w);auto scope=ws.scope();auto p=pquant_operands(x,w);auto* input=static_cast<__hip_bfloat16*>(ws.alloc_bytes(std::size_t(pquant_domain_count(w.n))*x.ne[1]*w.k*2,256).data);prepare_pquant_a16_input(x,w,input,stream);
 auto* y=static_cast<__hip_bfloat16*>(out.data);
 if(w.k==17408)g16_small_bf16_kernel<5,2,2,17408,4><<<w.n/4,256,0,stream>>>(p,input,pquant_domains(w.n),LinearBf16Output{y,w.n},LinearResidualAddEpilogue{{y,w.n}});
 else if(w.k==6144)g16_small_bf16_kernel<5,4,2,6144,4><<<w.n/2,256,0,stream>>>(p,input,pquant_domains(w.n),LinearBf16Output{y,w.n},LinearResidualAddEpilogue{{y,w.n}});
 else if(w.k>=8192)g16_small_bf16_kernel<5,2,2><<<w.n/4,256,0,stream>>>(p,input,pquant_domains(w.n),LinearBf16Output{y,w.n},LinearResidualAddEpilogue{{y,w.n}});
 else g16_small_bf16_kernel<5,1,2><<<w.n/8,256,0,stream>>>(p,input,pquant_domains(w.n),LinearBf16Output{y,w.n},LinearResidualAddEpilogue{{y,w.n}});
 CUDA_CHECK(hipGetLastError());
}
}
