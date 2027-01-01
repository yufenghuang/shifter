#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
// Fused small-token contractions adapted from the retained NInfer matched region.
// Called only for real G8 signed-INT4 correction storage.
#pragma once

// Fused gate/up: independent channel-scaled BF16 inputs, original eight-way K reduction.
__global__ __launch_bounds__(256,2) void shi4_paired_bf16_tc(PquantOperands p,__hip_bfloat16* output){
 constexpr int K=5120,WK=64,BK=512,Stages=2,Groups=K/BK;
 union Storage{struct {unsigned char codes[Stages][2][16][BK];__hip_bfloat16 x[Stages][2][8][4*WK];} s;float partial[2][8][32][4];};
 static_assert(sizeof(Storage)==48*1024);
 auto& sh=*reinterpret_cast<Storage*>(common::shared_storage<sizeof(Storage)>());
 int warp=threadIdx.x/32,lane=threadIdx.x%32,gid=lane/4,lid=lane%4,rb=blockIdx.x*16,nr=p.rows/2;float acc[2][4]={};
 auto load=[&](int stage,int group){
#pragma unroll
  for(int d=0;d<2;++d){
#pragma unroll
   for(int ri=0;ri<2;++ri){int row=warp*2+ri;if(lane<32){auto idx=std::uint64_t(d*nr+rb+row)*K+group*BK+lane*16;uint2 q=common::load_vec<uint2>(p.codes+idx/2);unsigned r=p.high[idx/16];int r0=(int(r&15)^8)-8,r1=(int(r>>4)^8)-8;
    uint4 v=make_uint4(shi4_decode_four(q.x&65535,r0),shi4_decode_four(q.x>>16,r0),shi4_decode_four(q.y&65535,r1),shi4_decode_four(q.y>>16,r1));common::store_vec(sh.s.codes[stage][d][row]+((lane^(row&7))*16),v);}}
   int token=lane/8,k8=lane%8;
   common::cp_async_zfill<16,Cache::ca>(sh.s.x[stage][d][warp]+token*WK+common::swizzle_xor_64(token,k8*8),p.x+(std::uint64_t(d)*p.tokens+min(token,p.tokens-1))*K+group*BK+warp*WK+k8*8,token<p.tokens?16:0);
  }
  common::cp_commit();
 };
#pragma unroll
 for(int i=0;i<Stages;++i)load(i,i);
#pragma unroll 2
 for(int g=0;g<Groups;++g){int st=g%Stages;if(g+1<Groups)common::cp_wait<1>();else common::cp_wait<0>();__syncthreads();
#pragma unroll
  for(int step=0;step<4;++step){
#pragma unroll
   for(int d=0;d<2;++d){
    auto a=[&](int row,int col){int chunk=(warp*WK+col)>>4;return pquant_s8_pair_to_bf16(*reinterpret_cast<const unsigned short*>(sh.s.codes[st][d][row]+((chunk^(row&7))*16)+(col&15)));};
    int col=step*16+lid*2;unsigned a0=a(gid,col),a1=a(gid+8,col),a2=a(gid,col+8),a3=a(gid+8,col+8),b0,b1;
    int r=(lane&7)<4?(lane&7):0,bcol=step*16+((lane>>3&1)*8);
    common::ldmatrix_x2(b0,b1,common::smem_addr(sh.s.x[st][d][warp]+r*WK+common::swizzle_xor_64(r,bcol)));
    if(gid>=4)b0=b1=0;
    common::mma_bf16(acc[d][0],acc[d][1],acc[d][2],acc[d][3],a0,a1,a2,a3,b0,b1);
   }
  }
  __syncthreads();if(g+Stages<Groups)load(st,g+Stages);
 }
 __syncthreads();
#pragma unroll
 for(int d=0;d<2;++d)*reinterpret_cast<float4*>(sh.partial[d][warp][lane])=make_float4(acc[d][0],acc[d][1],acc[d][2],acc[d][3]);
 __syncthreads();
 if((warp&1)==0){
#pragma unroll
  for(int d=0;d<2;++d){auto v=*reinterpret_cast<float4*>(sh.partial[d][warp+1][lane]);acc[d][0]+=v.x;acc[d][1]+=v.y;acc[d][2]+=v.z;acc[d][3]+=v.w;*reinterpret_cast<float4*>(sh.partial[d][warp][lane])=make_float4(acc[d][0],acc[d][1],acc[d][2],acc[d][3]);}
 }__syncthreads();
 if(warp==0){
#pragma unroll
  for(int d=0;d<2;++d){
#pragma unroll
   for(int w=2;w<8;w+=2){auto v=*reinterpret_cast<float4*>(sh.partial[d][w][lane]);acc[d][0]+=v.x;acc[d][1]+=v.y;acc[d][2]+=v.z;acc[d][3]+=v.w;}
   int r0=d*nr+rb+gid,r1=r0+8;float s0=__bfloat162float(p.scales[std::uint64_t(r0/128)*(128+K)+r0%128]),s1=__bfloat162float(p.scales[std::uint64_t(r1/128)*(128+K)+r1%128]);acc[d][0]*=s0;acc[d][1]*=s0;acc[d][2]*=s1;acc[d][3]*=s1;
  }
  if(2*lid<p.tokens){output[std::uint64_t(2*lid)*nr+rb+gid]=__float2bfloat16_rn(common::silu(acc[0][0])*acc[1][0]);output[std::uint64_t(2*lid)*nr+rb+gid+8]=__float2bfloat16_rn(common::silu(acc[0][2])*acc[1][2]);}
  if(2*lid+1<p.tokens){output[std::uint64_t(2*lid+1)*nr+rb+gid]=__float2bfloat16_rn(common::silu(acc[0][1])*acc[1][1]);output[std::uint64_t(2*lid+1)*nr+rb+gid+8]=__float2bfloat16_rn(common::silu(acc[0][3])*acc[1][3]);}
 }
}
