#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/linear/pquant/balanced_tile.cuh"
#pragma once
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/kernels/hip/common/quant/channel_int.cuh"
#include "shifter/kernels/hip/linear/pquant/a16.cuh"
namespace shifter_native::ops::detail {
// Direct compressed reference contraction; decode remains inside the consuming Op.
static __global__ void channel_projection(PquantOperands p,__hip_bfloat16* out,int bits,bool append=false,bool g16=false) {
 const int row=blockIdx.x*4+(threadIdx.x>>5),lane=threadIdx.x&31,token=blockIdx.y;
 if(row>=p.rows)return;
 float sum=0;
 for(int col=lane;col<p.k;col+=32)sum=fmaf(__bfloat162float(p.x[std::int64_t(token)*p.k+col]),channel_value(p.codes,p.high,p.scales,row,col,p.k,bits,append,g16),sum);
 for(int d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffffu,sum,d);
 if(!lane)out[std::int64_t(token)*p.rows+row]=__float2bfloat16_rn(sum);
}
static __global__ void channel_decode(PquantOperands p,signed char* out,int bits,bool append=false,bool g16=false) {
 const auto i=(std::int64_t(blockIdx.x)*256+threadIdx.x)*4;
 if(i<std::int64_t(p.rows)*p.k)reinterpret_cast<unsigned*>(out)[i/4]=channel_four(p.codes,p.high,i/p.k,i%p.k,p.k,bits,append,g16);
}
static __global__ void channel_decode_g8_int4(PquantOperands p,signed char* out){
 const auto i=(std::int64_t(blockIdx.x)*256+threadIdx.x)*4;
 if(i>=std::int64_t(p.rows)*p.k)return;
 const int row=i/p.k, col=i%p.k;
 const auto index=p.balanced_tiled?BalancedTile::index(row,col,p.k):i;
 unsigned word=0;
 for(int j=0;j<4;++j)word|=unsigned(channel_g8_int4(p.codes+(index/16)*8,p.high+index/16,0,
     (index%16)+j,16)&255)<<(8*j);
 reinterpret_cast<unsigned*>(out)[i/4]=word;
}
template<int Bits>
__global__ void channel_decode_g16(PquantOperands p,signed char* out){
 const auto i=(std::int64_t(blockIdx.x)*256+threadIdx.x)*16;
 if(i>=std::int64_t(p.rows)*p.k)return;
 *reinterpret_cast<uint4*>(out+i)=channel_g16_sixteen<Bits>(p.codes,p.high,i/p.k,i%p.k,p.k);
}
template<int Bits>
__global__ void channel_decode_a1s1(PquantOperands p,signed char* out){
 const auto i=(std::int64_t(blockIdx.x)*256+threadIdx.x)*8;
 if(i>=std::int64_t(p.rows)*p.k)return;
 *reinterpret_cast<uint2*>(out+i)=channel_eight(p.codes,p.high,i/p.k,i%p.k,p.k,Bits,true,false);
}
inline void channel_linear(const Tensor& x,const Weight& w,Tensor& out,hipStream_t stream) {
 channel_projection<<<dim3((w.n+3)/4,x.ne[1]),128,0,stream>>>(pquant_operands(x,w),static_cast<__hip_bfloat16*>(out.data),channel_bits(w.qtype),appended_channel(w.qtype),g16_channel(w.qtype));
 CUDA_CHECK(hipGetLastError());
}
}
