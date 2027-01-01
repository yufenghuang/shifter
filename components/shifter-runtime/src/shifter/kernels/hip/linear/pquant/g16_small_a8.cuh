#include "hip/hip_runtime.h"
#pragma once
#include "shifter/kernels/hip/linear/pquant/g16_gemv.cuh"
namespace shifter_native::ops::detail {
void quantize_pquant_outliers_with_group_sums(PquantOperands,PquantA8Workspace,PquantDomains,short*,hipStream_t);
// Group sums depend only on activations. Prepare once, reuse across all rows.
template<int T>
__global__ __launch_bounds__(256,4) void g16_small_a8_swiglu(PquantOperands p,PquantA8Workspace a,PquantDomains ds,const short* sums,__hip_bfloat16* out){
 constexpr int W=1,R=4;
 __shared__ int partial[R][2][W][T];
 __shared__ float sparse[R][2][T];
 const int lane=threadIdx.x%32,warp=threadIdx.x/32,branch=(warp/W)%2,kw=warp%W,local=warp/(2*W);
 const int row0=blockIdx.x*R+local,row=row0+branch*(p.rows/2),domain=ds.index(row);int acc[T]={};
 for(int col=(kw*32+lane)*16;col<p.k;col+=512*W){
  const auto idx=std::int64_t(row)*p.k+col;const auto v=*reinterpret_cast<const uint2*>(p.codes+idx/2);
  const unsigned chunks[4]={v.x&65535u,v.x>>16,v.y&65535u,v.y>>16};unsigned weights[4];
  #pragma unroll
  for(int j=0;j<4;++j)weights[j]=g16_raw_four(chunks[j],4);
  const int state=(p.high[idx/32]>>((col%32)/16*4))&15,s=state>>2,gain=1<<(1+s),offset=(((state&3)<<s)>>1)-8*gain;
  #pragma unroll
  for(int t=0;t<T;++t){const auto at=std::int64_t(domain)*p.tokens+t;const auto x=*reinterpret_cast<const int4*>(a.codes+at*p.k+col);int dot=0;
   dot=__dp4a(int(weights[0]),x.x,dot);dot=__dp4a(int(weights[1]),x.y,dot);dot=__dp4a(int(weights[2]),x.z,dot);dot=__dp4a(int(weights[3]),x.w,dot);
   acc[t]+=dot*gain+int(sums[at*(p.k/16)+col/16])*offset;
  }
 }
 #pragma unroll
 for(int t=0;t<T;++t){
  for(int off=16;off;off/=2)acc[t]+=__shfl_down_sync(0xffffffffu,acc[t],off);
  if(!lane)partial[local][branch][kw][t]=acc[t];
  if(kw==0){const int at=domain*p.tokens+t;float value=0;
   if(lane<a.outliers.counts[at]){const int pos=at*kPquantOutlierSlots+lane;value=float(channel_code(p.codes,p.high,row,a.outliers.columns[pos],p.k,4,true,true))*a.outliers.values[pos];}
   for(int off=16;off;off/=2)value+=__shfl_down_sync(0xffffffffu,value,off);
   if(!lane)sparse[local][branch][t]=value;
  }
 }
 __syncthreads();
 if(!lane&&branch==0&&kw==0){
  #pragma unroll
  for(int t=0;t<T;++t){float value[2];
   #pragma unroll
   for(int b=0;b<2;++b){int dot=0;for(int w=0;w<W;++w)dot+=partial[local][b][w][t];const int r=row0+b*(p.rows/2),at=ds.index(r)*p.tokens+t;
    const float co=__bfloat162float(p.scales[std::int64_t(r/128)*(128+p.k)+r%128]);value[b]=(float(dot)*a.scales[at]+sparse[local][b][t])*co;
   }
   out[std::int64_t(t)*(p.rows/2)+row0]=__float2bfloat16_rn(common::silu(value[0])*value[1]);
  }
 }
}
template<int T>
inline void pquant_g16_small_swiglu_a8(const Tensor& x,const Weight& w,Tensor& out,MemoryArena& ws,hipStream_t stream){
 validate_pquant_weight(w);auto scope=ws.scope();const auto p=pquant_operands(x,w);const auto ds=pquant_domains(w.n);auto a=allocate_pquant_a8(ws,w.n,w.k,T,true);
 auto* sums=static_cast<short*>(ws.alloc_bytes(std::size_t(ds.count)*T*(w.k/16)*sizeof(short),256).data);
 quantize_pquant_outliers_with_group_sums(p,a,ds,sums,stream);
 g16_small_a8_swiglu<T><<<w.n/8,256,0,stream>>>(p,a,ds,sums,static_cast<__hip_bfloat16*>(out.data));
 CUDA_CHECK(hipGetLastError());
}
}
