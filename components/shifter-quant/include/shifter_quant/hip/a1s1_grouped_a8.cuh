#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/hip/channel_int.cuh"
#include "shifter_quant/hip/convert.cuh"
#include "shifter_quant/hip/linear_epilogue.cuh"
#include "shifter_quant/hip/packed_activation_operands.h"
#include "shifter_quant/hip/packed_projection_operands.cuh"

namespace shifter_native::ops::detail {
// Each H512 block retains its own A8 scale and bounded sparse correction.
// At a 6*RMS threshold, at most floor(512/36)=14 finite values can be outliers.
template<int Warps,bool DirectGrid=false,int NormKind=0>
static __global__ __launch_bounds__(Warps*32,4) void quantize_a1s1_warp_a8(PquantOperands p,PquantA8Workspace a,PquantDomains ds,const __hip_bfloat16* signs,const __hip_bfloat16* norm=nullptr,const __hip_bfloat16* gate=nullptr,float eps=0){
 const int lane=threadIdx.x&31,flat=blockIdx.x*Warps+threadIdx.x/32,groups=p.k/512;
 float rms_inverse=0;
 if constexpr(NormKind==2){static_assert(DirectGrid);__shared__ float rms_partial[Warps],inverse;
  // The fused MLP capability is K=5120. Vector loads and independent sums
  // avoid a serialized scalar-load/FMA loop in each preparation block.
  static_assert(Warps==2||Warps==4);float squares[4]={};
  #pragma unroll
  for(int i=0;i<5120/(Warps*32*8);++i){const int c=(i*Warps*32+threadIdx.x)*8;
   const auto values=*reinterpret_cast<const uint4*>(p.x+std::int64_t(blockIdx.y)*5120+c);const unsigned packed[4]={values.x,values.y,values.z,values.w};
   #pragma unroll
   for(int j=0;j<4;++j){const auto v=common::bf16x2_bits_to_float2(packed[j]);squares[j]=fmaf(v.x,v.x,squares[j]);squares[j]=fmaf(v.y,v.y,squares[j]);}
  }
  float sum=(squares[0]+squares[1])+(squares[2]+squares[3]);
  for(int off=16;off;off/=2)sum+=__shfl_down_sync(0xffffffffu,sum,off);if(!lane)rms_partial[threadIdx.x/32]=sum;
  __syncthreads();if(threadIdx.x==0){float total=0;for(int w=0;w<Warps;++w)total+=rms_partial[w];inverse=rsqrtf(total/float(p.k)+eps);}__syncthreads();rms_inverse=inverse;
 }
 if(flat>=(DirectGrid?groups:groups*p.tokens*ds.count))return;
 const int g=DirectGrid?flat:flat%groups,t=DirectGrid?blockIdx.y:(flat/groups)%p.tokens,d=DirectGrid?blockIdx.z:flat/(groups*p.tokens);
 const int at=(d*p.tokens+t)*groups+g;
 const auto* ci=p.scales+std::int64_t(ds.begin[d]/128)*(128+p.k)+128;float v[16];
 #pragma unroll
 for(int j=0;j<16;++j){const int c=g*512+j*32+lane;v[j]=__bfloat162float(p.x[std::int64_t(t)*p.k+c]);if constexpr(NormKind==0)v[j]*=__bfloat162float(signs[c]);}
 if constexpr(NormKind==2){
  #pragma unroll
  for(int j=0;j<16;++j){const int c=g*512+j*32+lane;const float value=v[j]*rms_inverse*(1.f+__bfloat162float(norm[c]));v[j]=__bfloat162float(__float2bfloat16_rn(value))*__bfloat162float(signs[c]);}
 }
 #pragma unroll
 for(int stride=1;stride<32;stride*=2){
  #pragma unroll
  for(int j=0;j<16;++j){const float z=__shfl_xor_sync(0xffffffffu,v[j],stride);v[j]=(lane&stride)?z-v[j]:v[j]+z;}
 }
 #pragma unroll
 for(int stride=1;stride<16;stride*=2){
  #pragma unroll
  for(int j=0;j<16;++j)if(!(j&stride)){const float x=v[j],y=v[j+stride];v[j]=x+y;v[j+stride]=x-y;}
 }
 float energy=0;
 #pragma unroll
 for(int j=0;j<16;++j){v[j]=__bfloat162float(__float2bfloat16_rn(v[j]*0.04419417382415922f))*__bfloat162float(ci[g*512+j*32+lane]);energy=fmaf(v[j],v[j],energy);}
 for(int off=16;off;off/=2)energy+=__shfl_down_sync(0xffffffffu,energy,off);
 energy=__shfl_sync(0xffffffffu,energy,0);const float threshold=energy>=0x1p-117f?6.f*sqrtf(energy/512.f):__int_as_float(0x7f800000);
 float peak=0;bool has_outlier=false;
 #pragma unroll
 for(int j=0;j<16;++j){const bool out=fabsf(v[j])>threshold;has_outlier|=out;if(!out)peak=fmaxf(peak,fabsf(v[j]));}
 for(int off=16;off;off/=2)peak=fmaxf(peak,__shfl_down_sync(0xffffffffu,peak,off));
 const float scale=fmaxf(__shfl_sync(0xffffffffu,peak,0)/127.f,1.e-30f),inverse=1.f/scale;
 if(!lane)a.scales[at]=scale;int slots=0;
 if(__any_sync(0xffffffffu,has_outlier)){
  #pragma unroll
  for(int j=0;j<16;++j){const int c=g*512+j*32+lane;const bool out=fabsf(v[j])>threshold;const unsigned mask=__ballot_sync(0xffffffffu,out);
   a.codes[(std::int64_t(d)*p.tokens+t)*p.k+c]=out?0:max(-127,min(127,__float2int_rn(v[j]*inverse)));
   if(out){const int pos=at*32+slots+__popc(mask&((1u<<lane)-1u));a.outliers.columns[pos]=c;a.outliers.values[pos]=v[j];}slots+=__popc(mask);
  }
 }else{
  #pragma unroll
  for(int j=0;j<16;++j)a.codes[(std::int64_t(d)*p.tokens+t)*p.k+g*512+j*32+lane]=max(-127,min(127,__float2int_rn(v[j]*inverse)));
 }
 if(!lane)a.outliers.counts[at]=slots;
}
template<int Bits,int T,int RowsPerWarp,int Unroll,class Output,class Epilogue,class Rows,int MinBlocks=4,bool Streaming=false,int Split=1,int Group=512,bool Permute=false,int StaticK=0>
__global__ __launch_bounds__(128,MinBlocks) void a1s1_grouped_a8_gemv(PquantOperands p,PquantA8Workspace a,PquantDomains ds,Output out,Epilogue ep,Rows rows){
 if constexpr(StaticK)p.k=StaticK;
 constexpr int R=Rows::kPaired?2:RowsPerWarp;const int lane=threadIdx.x&31,warp=threadIdx.x/32,split=warp%Split,begin=((blockIdx.x*4+warp)/Split)*(Rows::kPaired?1:R),groups=p.k/Group;float acc[R][T]={};
 #pragma unroll Unroll
 for(int g=split;g<groups;g+=Split){int sums[R][T]={};
  #pragma unroll
  for(int phase=0;phase<Group/256;++phase){const int col=g*Group+(phase*32+lane)*8;
   #pragma unroll
   for(int r=0;r<R;++r){const int row=rows.weight_row(begin,r,p.rows),domain=ds.index(row);const auto w=channel_eight(p.codes,p.high,row,col,p.k,Bits,true,false,Streaming);
    #pragma unroll
    for(int t=0;t<T;++t){const auto x=*reinterpret_cast<const int2*>(a.codes+(std::int64_t(domain)*T+t)*p.k+col);sums[r][t]=__dp4a(int(w.x),x.x,sums[r][t]);sums[r][t]=__dp4a(int(w.y),x.y,sums[r][t]);}
   }
  }
  #pragma unroll
  for(int r=0;r<R;++r){const int row=rows.weight_row(begin,r,p.rows),domain=ds.index(row);
   #pragma unroll
   for(int t=0;t<T;++t){const int at=(domain*T+t)*groups+g;acc[r][t]=fmaf(float(sums[r][t]),a.scales[at],acc[r][t]);if(lane<a.outliers.counts[at]){const int pos=at*32+lane;acc[r][t]=fmaf(float(channel_code(p.codes,p.high,row,a.outliers.columns[pos],p.k,Bits,true,false)),a.outliers.values[pos],acc[r][t]);}}
  }
 }
 #pragma unroll
 for(int r=0;r<R;++r){const int row=rows.weight_row(begin,r,p.rows);const float co=__bfloat162float(p.scales[std::int64_t(row/128)*(128+p.k)+row%128]);for(int t=0;t<T;++t){for(int off=16;off;off/=2)acc[r][t]+=__shfl_down_sync(0xffffffffu,acc[r][t],off);acc[r][t]*=co;}}
 if constexpr(Split>1){
  __shared__ float partial[4][R][T];
  if(!lane)for(int r=0;r<R;++r)for(int t=0;t<T;++t)partial[warp][r][t]=acc[r][t];
  __syncthreads();
  if(!lane&&!split)for(int r=0;r<R;++r)for(int t=0;t<T;++t)for(int w=1;w<Split;++w)acc[r][t]+=partial[warp+w][r][t];
 }
 if(!lane&&!split){if constexpr(Rows::kPaired){for(int t=0;t<T;++t)ep.apply_pair(out,begin,t,acc[0][t],acc[1][t]);}else for(int r=0;r<R;++r)linear_finish_row(out,ep,begin+r,0,acc[r],T);}
}
template<int Bits,int T,int Unroll,class Output,class Epilogue,class Rows>
__global__ __launch_bounds__(128,4) void a1s1_grouped_halfwarp(PquantOperands p,PquantA8Workspace a,PquantDomains ds,Output out,Epilogue ep,Rows rows){
 const int lane=threadIdx.x&15,half=(threadIdx.x&31)/16,warp=threadIdx.x/32;
 const int base=Rows::kPaired?blockIdx.x*4+warp:blockIdx.x*8+threadIdx.x/16;
 const int row=Rows::kPaired?rows.weight_row(base,half,p.rows):base,domain=ds.index(row),groups=p.k/512;
 float acc[T]={};
 #pragma unroll Unroll
 for(int g=0;g<groups;++g){int sum[T]={};
  #pragma unroll
  for(int phase=0;phase<4;++phase){const int col=g*512+(phase*16+lane)*8;const auto w=channel_eight(p.codes,p.high,row,col,p.k,Bits,true,false,true);
   #pragma unroll
   for(int t=0;t<T;++t){const auto x=*reinterpret_cast<const int2*>(a.codes+(std::int64_t(domain)*T+t)*p.k+col);sum[t]=__dp4a(int(w.x),x.x,sum[t]);sum[t]=__dp4a(int(w.y),x.y,sum[t]);}
  }
  #pragma unroll
  for(int t=0;t<T;++t){const int at=(domain*T+t)*groups+g;acc[t]=fmaf(float(sum[t]),a.scales[at],acc[t]);
   // Six-RMS protection admits at most 14 outliers per H512 group.
   if(lane<a.outliers.counts[at]){const int pos=at*32+lane;acc[t]=fmaf(float(channel_code(p.codes,p.high,row,a.outliers.columns[pos],p.k,Bits,true,false)),a.outliers.values[pos],acc[t]);}
  }
 }
 const float co=__bfloat162float(p.scales[std::int64_t(row/128)*(128+p.k)+row%128]);
 #pragma unroll
 for(int t=0;t<T;++t){for(int off=8;off;off/=2)acc[t]+=__shfl_down_sync(0xffffffffu,acc[t],off,16);acc[t]*=co;}
 if constexpr(Rows::kPaired){for(int t=0;t<T;++t){const float up=__shfl_sync(0xffffffffu,acc[t],16);if(!lane&&!half)ep.apply_pair(out,base,t,acc[t],up);}}
 else if(!lane)linear_finish_row(out,ep,row,0,acc,T);
}
}
