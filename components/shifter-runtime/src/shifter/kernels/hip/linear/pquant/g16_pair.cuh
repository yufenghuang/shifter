#include "hip/hip_runtime.h"
#pragma once
#include "shifter/kernels/hip/linear/pquant/g16_gemv.cuh"
#include "shifter/recipes/types/hip/native/core/arena.h"
namespace shifter_native::ops::detail {
// Four logical projections retain independent CI domains and output strides.
// The combined launch follows native paired-projection ownership, with all
// prepared activation storage supplied by the caller's Op workspace.
struct G16PairGemv {
 PquantOperands p[4];PquantDomains ds[4];LinearBf16StridedOutput output[4];
 int blocks[4],input_offset[4],domains;
 const __hip_bfloat16* ci[8];
};
inline G16PairGemv g16_pair_plan(const Tensor& x,const Weight& a,const Weight& b,std::span<const Tensor> out){
 G16PairGemv v{};int slot=0;
 const auto add=[&](int i,const Weight& parent,int offset,int width,Tensor dst,int dst_offset){
  auto p=pquant_operands(x,parent);const int bits=i<2?4:5;p.rows=width;p.codes+=std::int64_t(offset)*p.k*bits/8;p.high+=std::int64_t(offset)*p.k/32;p.scales+=std::int64_t(offset/128)*(128+p.k);
  v.p[i]=p;v.ds[i]=pquant_domains(width);v.output[i]={static_cast<__hip_bfloat16*>(dst.data),dst.ne[0],dst_offset};v.blocks[i]=width;v.input_offset[i]=slot;
  for(int d=0;d<v.ds[i].count;++d)v.ci[slot++]=p.scales+std::int64_t(v.ds[i].begin[d]/128)*(128+p.k)+128;
 };
 if(a.n==4096){add(0,a,0,2048,out[0],0);add(1,a,2048,2048,out[0],2048);add(2,b,0,6144,out[0],4096);add(3,b,6144,6144,out[1],0);}
 else {add(0,a,0,6144,out[0],0);add(1,a,6144,1024,out[1],0);add(2,b,0,6144,out[2],0);add(3,b,6144,1024,out[3],0);}
 v.domains=slot;return v;
}
__global__ void g16_pair_prepare(const __hip_bfloat16* x,__hip_bfloat16* out,int k,const __grid_constant__ G16PairGemv v){
 const int col=(blockIdx.x*256+threadIdx.x)*8;if(col>=k)return;const int token=blockIdx.z,tokens=v.p[0].tokens;
 const auto a=*reinterpret_cast<const uint4*>(x+std::int64_t(token)*k+col),b=*reinterpret_cast<const uint4*>(v.ci[blockIdx.y]+col);
 const unsigned aa[4]={a.x,a.y,a.z,a.w},bb[4]={b.x,b.y,b.z,b.w};unsigned z[4];
 #pragma unroll
 for(int j=0;j<4;++j){const auto av=common::bf16x2_bits_to_float2(aa[j]),bv=common::bf16x2_bits_to_float2(bb[j]);const auto pair=__floats2bfloat162_rn(av.x*bv.x,av.y*bv.y);z[j]=*reinterpret_cast<const unsigned*>(&pair);}
 *reinterpret_cast<uint4*>(out+(std::int64_t(blockIdx.y)*tokens+token)*k+col)=make_uint4(z[0],z[1],z[2],z[3]);
}
template<int StaticK>
__global__ __launch_bounds__(256,4) void g16_pair_gemv_kernel(const __grid_constant__ G16PairGemv v,const __hip_bfloat16* input){
 int block=blockIdx.x,projection=0;for(int i=0;i<3;++i){if(block<v.blocks[projection])break;block-=v.blocks[projection];++projection;}
 const auto p=v.p[projection];const auto* x=input+std::int64_t(v.input_offset[projection])*p.k;const auto out=v.output[projection];const auto ds=v.ds[projection];
 if(projection<2){if(p.rows>=6144)g16_a16_gemv_body<4,4,StaticK,5>(p,x,ds,out,LinearIdentityEpilogue{},block);else g16_a16_gemv_body<4,2,StaticK,10>(p,x,ds,out,LinearIdentityEpilogue{},block);}
 else {if(p.rows>=6144)g16_a16_gemv_body<5,4,StaticK,5>(p,x,ds,out,LinearIdentityEpilogue{},block);else g16_a16_gemv_body<5,2,StaticK,10>(p,x,ds,out,LinearIdentityEpilogue{},block);}
}
inline void pquant_g16_pair_gemv(const Tensor& x,const Weight& a,const Weight& b,std::span<const Tensor> out,MemoryArena& ws,hipStream_t stream){
 validate_pquant_weight(a);validate_pquant_weight(b);auto scope=ws.scope();auto v=g16_pair_plan(x,a,b,out);
 int blocks=0;for(int i=0;i<4;++i){v.blocks[i]=v.p[i].rows/(v.p[i].rows>=6144?2:4);blocks+=v.blocks[i];}
 auto* input=static_cast<__hip_bfloat16*>(ws.alloc_bytes(std::size_t(v.domains)*a.k*2,256).data);
 g16_pair_prepare<<<dim3((a.k+2047)/2048,v.domains),256,0,stream>>>(static_cast<const __hip_bfloat16*>(x.data),input,a.k,v);
 if(a.k==5120)g16_pair_gemv_kernel<5120><<<blocks,256,0,stream>>>(v,input);
 else g16_pair_gemv_kernel<0><<<blocks,256,0,stream>>>(v,input);
 CUDA_CHECK(hipGetLastError());
}
}
