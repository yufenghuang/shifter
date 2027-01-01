#include "hip/hip_runtime.h"
#pragma once
#include "shifter/kernels/hip/linear/pquant/a8.cuh"
namespace shifter_native::ops::detail {
// BF16 channel products are prepared once per input, before this compressed
// SIMT consumer. Vector loads and one row per warp follow NInfer GEMV ownership.
template<int Bits,int W=1,int StaticK=0,int Unroll=2,class Output,class Epilogue>
__device__ __forceinline__ void g16_a16_gemv_body(PquantOperands p,const __hip_bfloat16* input,PquantDomains ds,Output out,Epilogue ep,int block){
 const int k=StaticK?StaticK:p.k;
 const int lane=threadIdx.x&31,warp=threadIdx.x>>5,split=warp%W,local=warp/W,row=block*(8/W)+local;
 const auto* x=input+std::int64_t(ds.index(row))*k;float acc[4]={};
 #pragma unroll Unroll
 for(int tile=0;tile<(k+256*W-1)/(256*W);++tile){const int col=tile*256*W+(split*32+lane)*8;if constexpr(!StaticK){if(col>=k)continue;}
  const auto a=*reinterpret_cast<const uint4*>(x+col);const unsigned xx[4]={a.x,a.y,a.z,a.w};
  const auto w=channel_eight(p.codes,p.high,row,col,k,Bits,true,true);const unsigned ww[4]={w.x&65535u,w.x>>16,w.y&65535u,w.y>>16};
  #pragma unroll
  for(int j=0;j<4;++j){const auto v=common::bf16x2_bits_to_float2(xx[j]);acc[j]=fmaf(float(static_cast<signed char>(ww[j])),v.x,acc[j]);acc[j]=fmaf(float(static_cast<signed char>(ww[j]>>8)),v.y,acc[j]);}
 }
 float sum=acc[0]+acc[1]+acc[2]+acc[3];for(int d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffffu,sum,d);
 if constexpr(W>1){__shared__ float partial[8/W][W];if(!lane)partial[local][split]=sum;__syncthreads();if(!lane&&!split)for(int s=1;s<W;++s)sum+=partial[local][s];}
 if(!lane&&!split){const float co=__bfloat162float(p.scales[std::int64_t(row/128)*(128+k)+row%128]);const float v[1]={sum*co};linear_finish_row(out,ep,row,0,v,1);}
}
template<int Bits,int W=1,class Output,class Epilogue>
__global__ __launch_bounds__(256,4) void g16_a16_gemv(PquantOperands p,const __hip_bfloat16* input,PquantDomains ds,Output out,Epilogue ep){g16_a16_gemv_body<Bits,W>(p,input,ds,out,ep,blockIdx.x);}
// Apply the shared affine integer reconstruction to a 16-element group dot.
// This keeps the variable gain out of the per-byte unpacking instructions.
__device__ __forceinline__ unsigned g16_raw_four(unsigned packed,int bits){
 const unsigned mask=(1u<<bits)-1;
 const unsigned e=bits==4?(__byte_perm(packed,packed>>4,0x5140)&0x0f0f0f0fu):
 (packed&mask)|(((packed>>bits)&mask)<<8)|(((packed>>(2*bits))&mask)<<16)|(((packed>>(3*bits))&mask)<<24);
 const unsigned sign=(1u<<(bits-1))*0x01010101u;
 return e^sign;
}
template<int Bits,bool Paired,class Output,class Epilogue,class Rows>
__global__ __launch_bounds__(256,4) void g16_a8_gemv(PquantOperands p,PquantA8Workspace a,PquantDomains ds,Output out,Epilogue ep,Rows rows){
 const int lane=threadIdx.x&31,warp=threadIdx.x>>5,begin=(blockIdx.x*8+warp)*(Paired?1:2);int acc[2]={};
 #pragma unroll 2
 for(int col=lane*16;col<p.k;col+=512){
  #pragma unroll
  for(int lr=0;lr<2;++lr){const int row=rows.weight_row(begin,lr,p.rows),domain=ds.index(row);const auto idx=std::int64_t(row)*p.k+col;
   const auto qidx=idx*Bits/8;const auto* q=reinterpret_cast<const unsigned short*>(p.codes+qidx);
   unsigned chunks[4];
   if constexpr(Bits==4){const auto z=*reinterpret_cast<const uint2*>(p.codes+qidx);chunks[0]=z.x&65535u;chunks[1]=z.x>>16;chunks[2]=z.y&65535u;chunks[3]=z.y>>16;}
   else {const unsigned q0=q[0],q1=q[1],q2=q[2],q3=q[3],q4=q[4];chunks[0]=q0|(q1<<16);chunks[1]=(q1|(q2<<16))>>4;chunks[2]=(q2|(q3<<16))>>8;chunks[3]=(q3|(q4<<16))>>12;}
   const auto xv=*reinterpret_cast<const int4*>(a.codes+std::int64_t(domain)*p.k+col);const int x[4]={xv.x,xv.y,xv.z,xv.w};int dot=0,sum=0;
   #pragma unroll
   for(int j=0;j<4;++j){dot=__dp4a(int(g16_raw_four(chunks[j],Bits)),x[j],dot);sum=__dp4a(int(0x01010101),x[j],sum);}
   const int state=(p.high[idx/32]>>((col%32)/16*4))&15,shift=state>>2,drop=Bits-3;
   const int gain=1<<(2+shift-drop),offset=(((state&3)<<shift)>>drop)-(1<<(Bits-1))*gain;
   acc[lr]+=dot*gain+sum*offset;
  }
 }
 float sparse[2]={};
 #pragma unroll
 for(int lr=0;lr<2;++lr){const int row=rows.weight_row(begin,lr,p.rows),d=ds.index(row);for(int off=16;off;off>>=1)acc[lr]+=__shfl_down_sync(0xffffffffu,acc[lr],off);
  if(a.outliers.counts&&lane<a.outliers.counts[d]){const int at=d*kPquantOutlierSlots+lane;sparse[lr]=float(channel_code(p.codes,p.high,row,a.outliers.columns[at],p.k,Bits,true,true))*a.outliers.values[at];}
  for(int off=16;off;off>>=1)sparse[lr]+=__shfl_down_sync(0xffffffffu,sparse[lr],off);
 }
 if(!lane){float v[2];for(int lr=0;lr<2;++lr){const int row=rows.weight_row(begin,lr,p.rows);const float co=__bfloat162float(p.scales[std::int64_t(row/128)*(128+p.k)+row%128]);v[lr]=(float(acc[lr])*a.scales[ds.index(row)]+sparse[lr])*co;}
  if constexpr(Paired)ep.apply_pair(out,begin,0,v[0],v[1]);else for(int lr=0;lr<2;++lr){const float z[1]={v[lr]};linear_finish_row(out,ep,begin+lr,0,z,1);}}
}
}
