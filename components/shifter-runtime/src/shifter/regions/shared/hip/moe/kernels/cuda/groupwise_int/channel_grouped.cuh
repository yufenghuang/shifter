#include "hip/hip_runtime.h"
#pragma once
#include <algorithm>
#include <string_view>
#include "shifter/regions/shared/hip/moe/kernels/cuda/groupwise_int/channel.cuh"
#include "shifter/kernels/hip/linear/pquant/a8.h"
#include "shifter/kernels/hip/common/cuda/mma.cuh"
#include "shifter/kernels/hip/common/cuda/pipeline.cuh"
#include "shifter/recipes/types/hip/native/core/platform.h"
namespace shifter_native::ops::detail::moe_cuda::groupwise_int {
template<bool Down>
__global__ void channel_group_quantize_block(const __hip_bfloat16* input,const float* activation,ExpertMatrixDeviceView bank,GroupedStorage groups,PquantA8Workspace a) {
 constexpr int K=Down?512:2048;const int assignment=blockIdx.x;
 if(assignment>=groups.offsets[256])return;
 int low=0,high=256;while(low+1<high){const int mid=(low+high)/2;if(groups.offsets[mid]<=assignment)low=mid;else high=mid;}
 const auto m=channel_matrix(bank,low);const auto* ci=m.scales+128;
 const int token=Down?assignment:groups.tokens[assignment];
 const auto raw=[&](int c){return Down?activation[std::int64_t(token)*K+c]:__bfloat162float(input[std::int64_t(token)*K+c]);};
 __shared__ float rotated[K];const auto* transformed=signed_h512_block<K>(raw,m.signs,rotated);
 const auto value=[&](int c){return (transformed?transformed[c]:raw(c))*__bfloat162float(ci[c]);};
 channel_quantize_values<K>(value,a,assignment);
}

template<bool Down>
__global__ void channel_group_quantize(const __hip_bfloat16* input,const float* activation,ExpertMatrixDeviceView bank,GroupedStorage groups,PquantA8Workspace a) {
 constexpr int K=Down?512:2048;const int assignment=blockIdx.x*4+threadIdx.x/32;
 if(assignment>=groups.offsets[256])return;
 int low=0,high=256;while(low+1<high){const int mid=(low+high)/2;if(groups.offsets[mid]<=assignment)low=mid;else high=mid;}
 const auto m=channel_matrix(bank,low);const auto* ci=m.scales+128;
 const int token=Down?assignment:groups.tokens[assignment];
 const auto raw=[&](int c){return Down?activation[std::int64_t(token)*K+c]:__bfloat162float(input[std::int64_t(token)*K+c]);};
 float v[K/32];if(m.signs)signed_h512_warp<K>(raw,m.signs,v);else {for(int i=0;i<K/32;++i)v[i]=raw(i*32+(threadIdx.x&31));}
 for(int i=0;i<K/32;++i)v[i]*=__bfloat162float(ci[i*32+(threadIdx.x&31)]);
 channel_quantize_warp<K>(v,a,assignment);
}

__device__ inline int channel_swizzle(int r,int c){return c^((r&3)<<4);}
__device__ inline float channel_group_outlier(ChannelMatrix m,int row,int assignment,int k,int bits,PquantA8Workspace a) {
 float result=0;for(int j=0;j<a.outliers.counts[assignment];++j){const int at=assignment*32+j;result=fmaf(float(m.code(row,a.outliers.columns[at],k,bits,m.append,m.g16)),a.outliers.values[at],result);}return result;
}
// G8 append/shift specializes decoding. Compact down staging uses K tiles of
// 128 and fetches sparse correction columns directly, instead of caching K=512.
template<bool Gate,int Bits,int BT=32,bool StaticAppend=false,bool CacheDownWeights=true,bool DirectPacked=false,bool SparseGate=false>
__global__ __launch_bounds__((BT/8)*32,(BT>=64?2:4)) void channel_group_mma(ExpertMatrixDeviceView bank,GroupedStorage groups,PquantA8Workspace a,float* activation,__hip_bfloat16* values) {
 constexpr bool FixW=true,FixX=true;
 constexpr int BR=64,BK=(!Gate&&BT>=64&&CacheDownWeights)?64:128,K=Gate?2048:512;
 const int job=blockIdx.y;if(job>=groups.info->jobs)return;
 const int expert=groups.job_experts[job],base=groups.offsets[expert]+groups.job_columns[job];
 const int count=min(BT,groups.offsets[expert+1]-base),rb=blockIdx.x*(Gate?32:64);
 const auto m=channel_matrix(bank,expert);const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
 constexpr bool CacheWeights=!Gate&&BT>=64&&CacheDownWeights;
 static_assert(!DirectPacked || (!Gate && Bits == 5 && BT == 32 && StaticAppend));
 static_assert(!SparseGate || (Gate && Bits == 4 && BT == 32 && StaticAppend));
 constexpr int WK=CacheWeights?K:BK;
 constexpr int QB=BK*Bits/8,RB=4,Copy=QB%16?8:16,Threads=(BT/8)*32;
 constexpr int XP=FixX&&BK==64&&Bits==5?80:BK;
 const auto xindex=[&](int r,int c){return r*XP+(FixX?(XP==80?c:c^((r&(BK==128?7:3))<<4)):channel_swizzle(r,c));};
 const auto windex=[&](int r,int c){return r*WK+(FixW?(c^((r&(WK>=128?7:3))<<4)):channel_swizzle(r,c));};
 __shared__ __align__(16) signed char xs[2][BT*XP],ws[DirectPacked ? 1 : BR*WK];
 __shared__ __align__(16) unsigned char qs[2][BR*QB],rs[2][BR*RB];
 int acc[2][2][4]={};
 const auto parent_row=[&](int r){return Gate?rb+r%32+(r>=32?512:0):rb+r;};
 const int am=lane>>3,ar=(lane&7)+((am&1)<<3),ac=(am>>1)*16;
 const int first_column = (warp / 2) * 16;
 const int xr=first_column+(lane&7),xc=((lane>>3)&1)*16;
 constexpr bool SkipEmpty = DirectPacked || SparseGate;
 const int staged_rows = SkipEmpty ? ((count + 7) / 8) * 8 : BT;
 const auto stage_inputs=[&](int stage,int kt){
  for(int i=tid;i<staged_rows*(BK/16);i+=Threads){const int r=i/(BK/16),c=i%(BK/16)*16;
   common::cp_async_zfill<16,Cache::cg>(&xs[stage][xindex(r,c)],a.codes+std::int64_t(base+(r<count?r:0))*K+kt*BK+c,r<count?16:0);
  }
  for(int i=tid;i<BR*(QB/Copy);i+=Threads){const int r=i/(QB/Copy),c=i%(QB/Copy)*Copy;
   common::cp_async<Copy,Copy==16?Cache::cg:Cache::ca>(&qs[stage][r*QB+c],m.q+std::int64_t(m.element(parent_row(r),kt*BK,K))*Bits/8+c);
  }
  for(int r=tid;r<BR;r+=Threads)common::cp_async<4>(&rs[stage][r*RB],m.r+m.element(parent_row(r),(kt*BK/128)*128,K)/32);
 };
 stage_inputs(0,0);common::cp_commit();stage_inputs(1,1);common::cp_commit();
 for(int kt=0;kt<K/BK;++kt){
  const int stage=kt%2;
  if(kt+1<K/BK)common::cp_wait<1>();else common::cp_wait<0>();
  __syncthreads();
  if constexpr (!DirectPacked) {
   constexpr int Unpack = Gate && SkipEmpty ? 16 : 8;
   for (int i = tid; i < BR * (BK / Unpack); i += Threads) {
    const int r = i / (BK / Unpack), c = (i % (BK / Unpack)) * Unpack;
    auto* dst = reinterpret_cast<unsigned*>(&ws[windex(r, (CacheWeights ? kt * BK : 0) + c)]);
    const auto* codes = qs[stage] + r * QB;
    const auto* states = rs[stage] + r * RB + (kt * BK % 128) / 32;
    const auto word = channel_eight(codes, states, 0, c, BK, Bits,
                                    StaticAppend || m.append, !StaticAppend && m.g16);
    if constexpr (Unpack == 16) {
     const auto next = channel_eight(codes, states, 0, c + 8, BK, Bits,
                                     StaticAppend || m.append, !StaticAppend && m.g16);
     common::store_vec(dst, make_uint4(word.x, word.y, next.x, next.y));
    } else {
     dst[0] = word.x;
     dst[1] = word.y;
    }
   }
   __syncthreads();
   if constexpr (SparseGate) {
    if (count > first_column) {
     #pragma unroll
     for (int kk = 0; kk < BK; kk += 32) {
      unsigned af[2][4];
      #pragma unroll
      for(int mi=0;mi<2;++mi){const int row=(Gate?(warp%2)*16+mi*32:(warp%2)*32+mi*16)+ar;
       common::ldmatrix_x4(af[mi][0],af[mi][1],af[mi][2],af[mi][3],common::smem_addr(&ws[windex(row,(CacheWeights?kt*BK:0)+kk+ac)]));
      }
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
       if (count <= first_column + nt * 8) continue;
       unsigned b0, b1;
       common::ldmatrix_x2(b0,b1,common::smem_addr(&xs[stage][xindex(xr+nt*8,kk+xc)]));
       #pragma unroll
       for (int mi = 0; mi < 2; ++mi)
        common::mma_s8(acc[mi][nt][0],acc[mi][nt][1],acc[mi][nt][2],acc[mi][nt][3],af[mi][0],af[mi][1],af[mi][2],af[mi][3],b0,b1);
      }
     }
    }
   } else {
    #pragma unroll
    for(int kk=0;kk<BK;kk+=32){unsigned af[2][4],bf[2][2];
     #pragma unroll
     for(int mi=0;mi<2;++mi){const int row=(Gate?(warp%2)*16+mi*32:(warp%2)*32+mi*16)+ar;
      common::ldmatrix_x4(af[mi][0],af[mi][1],af[mi][2],af[mi][3],common::smem_addr(&ws[windex(row,(CacheWeights?kt*BK:0)+kk+ac)]));
     }
     #pragma unroll
     for(int nt=0;nt<2;++nt)common::ldmatrix_x2(bf[nt][0],bf[nt][1],common::smem_addr(&xs[stage][xindex(xr+nt*8,kk+xc)]));
     #pragma unroll
     for(int mi=0;mi<2;++mi){
      #pragma unroll
      for(int nt=0;nt<2;++nt)common::mma_s8(acc[mi][nt][0],acc[mi][nt][1],acc[mi][nt][2],acc[mi][nt][3],af[mi][0],af[mi][1],af[mi][2],af[mi][3],bf[nt][0],bf[nt][1]);
     }
    }
   }
  } else if (count > first_column) {
   // Decode each four-weight INT8 MMA fragment in registers. Every warp
   // still participates in staging and the CTA barriers.
   #pragma unroll
   for (int kk = 0; kk < BK; kk += 32) {
    unsigned af[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
     const int r = (warp % 2) * 32 + mi * 16 + lane / 4;
     const int c = kk + (lane % 4) * 4;
     const auto* q = qs[stage];
     const auto* high = rs[stage];
     af[mi][0] = channel_four(q + r * QB, high + r * RB, 0, c, BK, Bits, true);
     af[mi][1] = channel_four(q + (r + 8) * QB, high + (r + 8) * RB, 0, c, BK, Bits, true);
     af[mi][2] = channel_four(q + r * QB, high + r * RB, 0, c + 16, BK, Bits, true);
     af[mi][3] = channel_four(q + (r + 8) * QB, high + (r + 8) * RB, 0, c + 16, BK, Bits, true);
    }
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
     if (count > first_column + nt * 8) {
      unsigned b0, b1;
      common::ldmatrix_x2(b0, b1, common::smem_addr(&xs[stage][xindex(xr + nt * 8, kk + xc)]));
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
       auto& tile = acc[mi][nt];
       common::mma_s8(tile[0], tile[1], tile[2], tile[3],
                      af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1);
      }
     }
    }
   }
  }
  __syncthreads();
  if(kt+2<K/BK){stage_inputs(stage,kt+2);common::cp_commit();}
 }
 common::cp_wait<0>();__syncthreads();
 const int gid=lane>>2,lid=lane&3;
 #pragma unroll
 for(int nt=0;nt<2;++nt){
 #pragma unroll
 for(int mi=0;mi<(Gate?1:2);++mi){
  #pragma unroll
  for(int j=0;j<2;++j){
   const int t=(warp/2)*16+nt*8+2*lid+j,r=rb+(warp%2)*(Gate?16:32)+mi*16+gid;
   if(t<count){
    const int assignment=base+t;const float scale=a.scales[assignment];
    float sparse[Gate?4:2]={};
    for(int o=0;o<a.outliers.counts[assignment];++o){
     const int at=assignment*32+o,col=a.outliers.columns[at];const float value=a.outliers.values[at];
     #pragma unroll
     for(int v=0;v<(Gate?4:2);++v){const int row=r+(v%2)*8+(v>=2?512:0);const int weight=CacheWeights?int(ws[windex(row-rb,col)]):m.code(row,col,K,Bits,(StaticAppend||m.append),(!StaticAppend&&m.g16));sparse[v]=fmaf(float(weight),value,sparse[v]);}
    }
    #pragma unroll
    for(int v=0;v<2;++v){
     const int row=r+v*8;const auto* co=m.scales+std::int64_t(row/128)*(128+K);
     const float result=(float(acc[mi][nt][j+v*2])*scale+sparse[v])*__bfloat162float(co[row%128]);
     if constexpr(Gate){const int up=row+512;const auto* uco=m.scales+std::int64_t(up/128)*(128+K);
      const float u=(float(acc[mi+1][nt][j+v*2])*scale+sparse[v+2])*__bfloat162float(uco[up%128]);
      activation[std::int64_t(assignment)*512+row]=common::silu(result)*u;
     }else values[std::int64_t(assignment)*2048+row]=__float2bfloat16_rn(result);
    }
   }
  }
 }

 }
}

__device__ inline int channel_wide_swizzle(int r,int c){return c^((r&7)<<4);}
template<int BT,bool StaticAppend=false>
__global__ __launch_bounds__((BT/8)*32,(BT>=64?2:4)) void channel_group_mma_wide(ExpertMatrixDeviceView bank,GroupedStorage groups,PquantA8Workspace a,float* activation,__hip_bfloat16* values) {
 constexpr bool Gate=true;constexpr int Bits=4,BR=128,BK=128,K=2048;
 const int job=blockIdx.y;if(job>=groups.info->jobs)return;
 const int expert=groups.job_experts[job],base=groups.offsets[expert]+groups.job_columns[job];
 const int count=min(BT,groups.offsets[expert+1]-base),rb=blockIdx.x*(Gate?BR/2:BR);
 const auto m=channel_matrix(bank,expert);const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
 constexpr bool CacheWeights=false;
 constexpr int WK=CacheWeights?K:BK;
 constexpr int QB=BK*Bits/8,RB=4,Copy=QB%16?8:16,Threads=(BT/8)*32;
 extern __shared__ __align__(16) unsigned char buffer[];
 auto* xs=reinterpret_cast<signed char (*)[BT*BK]>(buffer);
 auto* ws=reinterpret_cast<signed char*>(buffer+2*BT*BK);
 auto* qs=reinterpret_cast<unsigned char (*)[BR*QB]>(buffer+2*BT*BK+BR*WK);
 auto* rs=reinterpret_cast<unsigned char (*)[BR*RB]>(buffer+2*BT*BK+BR*WK+2*BR*QB);
 int acc[BR/32][2][4]={};
 const auto parent_row=[&](int r){return Gate?rb+r%(BR/2)+(r>=BR/2?512:0):rb+r;};
 const int am=lane>>3,ar=(lane&7)+((am&1)<<3),ac=(am>>1)*16;
 const int xr=(warp/2)*16+(lane&7),xc=((lane>>3)&1)*16;
 const auto stage_inputs=[&](int stage,int kt){
  for(int i=tid;i<BT*(BK/16);i+=Threads){const int r=i/(BK/16),c=i%(BK/16)*16;
   common::cp_async_zfill<16,Cache::cg>(&xs[stage][r*BK+channel_wide_swizzle(r,c)],a.codes+std::int64_t(base+(r<count?r:0))*K+kt*BK+c,r<count?16:0);
  }
  for(int i=tid;i<BR*(QB/Copy);i+=Threads){const int r=i/(QB/Copy),c=i%(QB/Copy)*Copy;
   common::cp_async<Copy,Copy==16?Cache::cg:Cache::ca>(&qs[stage][r*QB+c],m.q+std::int64_t(m.element(parent_row(r),kt*BK,K))*Bits/8+c);
  }
  for(int r=tid;r<BR;r+=Threads)common::cp_async<4>(&rs[stage][r*RB],m.r+m.element(parent_row(r),(kt*BK/128)*128,K)/32);
 };
 stage_inputs(0,0);common::cp_commit();stage_inputs(1,1);common::cp_commit();
 for(int kt=0;kt<K/BK;++kt){
  const int stage=kt%2;
  if(kt+1<K/BK)common::cp_wait<1>();else common::cp_wait<0>();
  __syncthreads();
  for(int i=tid;i<BR*(BK/8);i+=Threads){const int r=i/(BK/8),c=i%(BK/8)*8;
   auto* dst=reinterpret_cast<unsigned*>(&ws[r*WK+(CacheWeights?kt*BK:0)+channel_wide_swizzle(r,c)]);
   const auto word=channel_eight(qs[stage]+r*QB,rs[stage]+r*RB+(kt*BK%128)/32,0,c,BK,Bits,(StaticAppend||m.append),(!StaticAppend&&m.g16));
   dst[0]=word.x;dst[1]=word.y;
  }
  __syncthreads();
  #pragma unroll
  for(int kk=0;kk<BK;kk+=32){unsigned af[BR/32][4],bf[2][2];
   #pragma unroll
   for(int mi=0;mi<BR/32;++mi){const int row=(Gate?(warp%2)*(BR/4)+(mi%(BR/64))*16+(mi/(BR/64))*(BR/2):(warp%2)*(BR/2)+mi*16)+ar;
    common::ldmatrix_x4(af[mi][0],af[mi][1],af[mi][2],af[mi][3],common::smem_addr(&ws[row*WK+(CacheWeights?kt*BK:0)+channel_wide_swizzle(row,kk+ac)]));
   }
   #pragma unroll
   for(int nt=0;nt<2;++nt)common::ldmatrix_x2(bf[nt][0],bf[nt][1],common::smem_addr(&xs[stage][(xr+nt*8)*BK+channel_wide_swizzle(xr+nt*8,kk+xc)]));
   #pragma unroll
   for(int mi=0;mi<BR/32;++mi){
    #pragma unroll
    for(int nt=0;nt<2;++nt)common::mma_s8(acc[mi][nt][0],acc[mi][nt][1],acc[mi][nt][2],acc[mi][nt][3],af[mi][0],af[mi][1],af[mi][2],af[mi][3],bf[nt][0],bf[nt][1]);
   }
  }
  __syncthreads();
  if(kt+2<K/BK){stage_inputs(stage,kt+2);common::cp_commit();}
 }
 common::cp_wait<0>();__syncthreads();
 const int gid=lane>>2,lid=lane&3;
 #pragma unroll
 for(int nt=0;nt<2;++nt){
 #pragma unroll
 for(int mi=0;mi<(Gate?BR/64:BR/32);++mi){
  #pragma unroll
  for(int j=0;j<2;++j){
   const int t=(warp/2)*16+nt*8+2*lid+j,r=rb+(warp%2)*(Gate?BR/4:BR/2)+mi*16+gid;
   if(t<count){
    const int assignment=base+t;const float scale=a.scales[assignment];
    float sparse[Gate?4:2]={};
    for(int o=0;o<a.outliers.counts[assignment];++o){
     const int at=assignment*32+o,col=a.outliers.columns[at];const float value=a.outliers.values[at];
     #pragma unroll
     for(int v=0;v<(Gate?4:2);++v){const int row=r+(v%2)*8+(v>=2?512:0);const int weight=CacheWeights?int(ws[(row-rb)*WK+channel_wide_swizzle(row-rb,col)]):m.code(row,col,K,Bits,(StaticAppend||m.append),(!StaticAppend&&m.g16));sparse[v]=fmaf(float(weight),value,sparse[v]);}
    }
    #pragma unroll
    for(int v=0;v<2;++v){
     const int row=r+v*8;const auto* co=m.scales+std::int64_t(row/128)*(128+K);
     const float result=(float(acc[mi][nt][j+v*2])*scale+sparse[v])*__bfloat162float(co[row%128]);
     if constexpr(Gate){const int up=row+512;const auto* uco=m.scales+std::int64_t(up/128)*(128+K);
      const float u=(float(acc[mi+BR/64][nt][j+v*2])*scale+sparse[v+2])*__bfloat162float(uco[up%128]);
      activation[std::int64_t(assignment)*512+row]=common::silu(result)*u;
     }else values[std::int64_t(assignment)*2048+row]=__float2bfloat16_rn(result);
    }
   }
  }
 }

 }
}

template<int BT,bool StaticAppend=false,bool CacheDownWeights=true,bool DirectDown=false>
inline void channel_group_products_tiled(const Tensor& x,const RoutedSwiGLUProfile& p,const CudaSwiGLUExperts& experts,const ExpertStorage& storage,CudaExecutionView execution) {
 const int assignments=8*x.ne[1],jobs=std::min(assignments,assignments/BT+256);const auto stream=execution.stream();
 auto gu=channel_quant_storage(storage.grouped_io,assignments,2048),dn=channel_quant_storage(storage.channel_down,assignments,512);
 auto* act=static_cast<float*>(storage.grouped_activation);auto* values=static_cast<__hip_bfloat16*>(storage.grouped_io);
 if(x.ne[1]>128)channel_group_quantize<false><<<(assignments+3)/4,128,0,stream>>>(static_cast<const __hip_bfloat16*>(x.data),nullptr,experts.bank.gate_up,storage.groups,gu);
 else channel_group_quantize_block<false><<<assignments,256,0,stream>>>(static_cast<const __hip_bfloat16*>(x.data),nullptr,experts.bank.gate_up,storage.groups,gu);
 if constexpr(BT==64) {
  constexpr int bytes=50176;
  CUDA_CHECK(hipFuncSetAttribute(reinterpret_cast<const void*>(channel_group_mma_wide<BT,StaticAppend>),hipFuncAttributeMaxDynamicSharedMemorySize,bytes));
  channel_group_mma_wide<BT,StaticAppend><<<dim3(8,jobs),256,bytes,stream>>>(experts.bank.gate_up,storage.groups,gu,act,nullptr);
 } else {
  const auto launch_gate = [&]<bool Sparse>() {
   channel_group_mma<true,4,BT,StaticAppend,true,false,Sparse>
       <<<dim3(16,jobs),(BT/8)*32,0,stream>>>(experts.bank.gate_up,storage.groups,gu,act,nullptr);
  };
  if constexpr (BT == 32 && StaticAppend) {
   if (verifier_schedule().sparse_expert_gate) launch_gate.template operator()<true>();
   else launch_gate.template operator()<false>();
  } else launch_gate.template operator()<false>();
 }
 if(x.ne[1]>128)channel_group_quantize<true><<<(assignments+3)/4,128,0,stream>>>(nullptr,act,experts.bank.down,storage.groups,dn);
 else channel_group_quantize_block<true><<<assignments,256,0,stream>>>(nullptr,act,experts.bank.down,storage.groups,dn);
 if(channel_bits(p.ffn.down_type)==5)channel_group_mma<false,5,BT,StaticAppend,CacheDownWeights,DirectDown><<<dim3(32,jobs),(BT/8)*32,0,stream>>>(experts.bank.down,storage.groups,dn,nullptr,values);
 else channel_group_mma<false,6,BT,StaticAppend,CacheDownWeights><<<dim3(32,jobs),(BT/8)*32,0,stream>>>(experts.bank.down,storage.groups,dn,nullptr,values);
 CUDA_CHECK(hipGetLastError());
}
inline void channel_group_products(const Tensor& x,const RoutedSwiGLUProfile& p,const CudaSwiGLUExperts& e,const ExpertStorage& s,CudaExecutionView v) {
    const bool appended = p.ffn.gate_up_type == QType::PQ_INT4_G8_A1S1_BF16 &&
        (p.ffn.down_type == QType::PQ_INT5_G8_A1S1_BF16 ||
         p.ffn.down_type == QType::PQ_INT6_G8_A1S1_BF16);
    if (channel_group_columns(x.ne[1]) == 32) {
        if constexpr (SHIFTER_NATIVE_HAS_SM8X_TARGET) {
            if (x.ne[1] <= 32 && appended && v.capabilities().capability == 86) {
                channel_group_products_tiled<32, true, false, true>(x, p, e, s, v);
                return;
            }
        }
        channel_group_products_tiled<32>(x, p, e, s, v);
    } else if (appended) {
        channel_group_products_tiled<64, true, false>(x, p, e, s, v);
    } else {
        channel_group_products_tiled<64>(x, p, e, s, v);
    }
}
template<class Output>
__global__ void channel_group_combine(const __hip_bfloat16* shared,const float* beta,const float* routed,Output out,int tokens) {
 const auto i=std::int64_t(blockIdx.x)*256+threadIdx.x;
 if(i<std::int64_t(tokens)*2048)out.store(i,out.initial(i)+routed[i]+beta[i/2048]*__bfloat162float(shared[i]));
}
inline void channel_group_shared(const Tensor& x,const ScaledSwiGLUTerm& shared,MoeEpilogue ep,Tensor& output,const ExpertStorage& storage,CudaExecutionView execution) {
 Tensor act(storage.shared_activation,x.device,DType::BF16,{512,x.ne[1]});
 Tensor result(storage.channel_shared_result,x.device,DType::BF16,{2048,x.ne[1]});
 MemoryArena work(storage.channel_shared_work);
 pquant_swiglu(x,shared.weights.gate_up.weight,act,work,execution.stream(),true,false);
 pquant_linear(act,shared.weights.down.weight,result,&work,execution.stream(),true,false);
 with_output(output,ep,[&](auto out){channel_group_combine<<<(std::int64_t(x.ne[1])*2048+255)/256,256,0,execution.stream()>>>(static_cast<const __hip_bfloat16*>(result.data),static_cast<const float*>(shared.coefficients.data),storage.routed_sum,out,x.ne[1]);});
 CUDA_CHECK(hipGetLastError());
}

}
