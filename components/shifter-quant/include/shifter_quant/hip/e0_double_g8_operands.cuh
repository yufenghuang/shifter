#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/hip/packed_projection_operands.cuh"
#include "shifter_quant/hip/channel_int.cuh"
#include "shifter_quant/hip/e0_folded_product.cuh"

namespace shifter_native::ops::detail::g8_double {
struct DoubleScratch { float *sa,*sw,*v0,*fine,*rotated,*activation_sum,*activation_offset,*weight_sum; unsigned char *a,*w; int* outlier_columns; float* outlier_values; };
// The immutable base codes are decoded in MMA registers. Only the smaller
// correction plane is expanded in explicit per-call workspace.
// Expand eight signed INT2 correction codes per word, eight rows per CTA.
__device__ int e0_word_sum(unsigned word){int sum=0;
 #pragma unroll
 for(int j=0;j<8;++j){const int q=(word>>(4*j))&15;sum+=(q&8)?-(q&7):q;}return sum;
}
__global__ void double_pack_correction(PquantOperands p,DoubleScratch s,int begin,int rows,int kc,bool wide){
 const int row=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32,global=begin+row;
 if(row>=rows)return;
 int main_sum=0,correction_sum=0;
 for(int word=lane;word<p.k/8;word+=32)main_sum+=e0_word_sum(double_e0_signed_word(reinterpret_cast<const unsigned*>(p.codes+std::int64_t(global)*p.k/2)[word]));
 if(!lane){float co=__bfloat162float(p.scales[std::int64_t(global/128)*(128+p.k)+global%128]);s.sw[row]=co;s.sw[rows+row]=p.correction_scales?__bfloat162float(p.correction_scales[global]):co;}
 for(int word=lane;word<kc/8;word+=32){
  if(wide){const unsigned v=word<p.k/64?reinterpret_cast<const unsigned*>(p.high+std::int64_t(global)*p.k/16)[word]:0u;const unsigned encoded=double_e0_signed_word(v);reinterpret_cast<unsigned*>(s.w)[std::int64_t(row)*(kc/8)+word]=encoded;correction_sum+=e0_word_sum(encoded);continue;}
  unsigned v=word<p.k/64?reinterpret_cast<const unsigned short*>(p.high+std::int64_t(global)*p.k/32)[word]:0u;
  v=(v|(v<<8))&0x00ff00ffu;
  v=(v|(v<<4))&0x0f0f0f0fu;
  v=(v|(v<<2))&0x33333333u;
  const unsigned lo=v&0x11111111u,hi=v&0x22222222u;
  v=lo|(hi&~(lo<<1))|(hi<<2);
  reinterpret_cast<unsigned*>(s.w)[std::int64_t(row)*(kc/8)+word]=v;correction_sum+=e0_word_sum(v);
 }
 for(int d=16;d;d>>=1){main_sum+=__shfl_down_sync(0xffffffffu,main_sum,d);correction_sum+=__shfl_down_sync(0xffffffffu,correction_sum,d);}
 if(!lane){const float main=__bfloat162float(p.scales[std::int64_t(global/128)*(128+p.k)+global%128]);const float corr=p.correction_scales?__bfloat162float(p.correction_scales[global]):main;s.weight_sum[row]=(wide?16.f:4.f)*main*float(main_sum)+8.f*corr*float(correction_sum);}
}
struct DoubleFloatOutput {float* data;int rows;};
// Sparse activations are in the rotated, CI-scaled basis. Decode only their
// selected columns, using the exact stored additive INT8 reconstruction.
struct SparseCorrection {
 PquantOperands p;int begin,slots;bool wide;const int* columns;const float* values;const float* activation_sum;const float* activation_offset;const float* weight_sum;
 __device__ float value(int token,int row) const {
  const float dense=activation_offset[token]*weight_sum[row];
  if(p.offsets)return dense+__bfloat162float(p.offsets[begin+row])*activation_sum[token];
  if(!slots)return dense;
  const int global=begin+row;float sum=0.f,removed_offset=0.f;
  for(int slot=0;slot<slots;++slot){
   const auto at=std::int64_t(token)*32+slot;const int col=columns[at];
   const int uq=(p.codes[std::int64_t(global)*p.k/2+col/2]>>((col&1)*4))&15;
   const int ur=(p.high[std::int64_t(global)*p.k/32+col/32]>>(((col/8)&3)*2))&3;
   const int q=(uq^8)-8,r=(ur^2)-2,weight=wide?channel_g8_int4(p.codes,p.high,global,col,p.k):max(-32,min(31,4*q+r));
   sum=fmaf(float(weight),values[at],sum);
   const int group=col/8,rb=wide?4:2,raw=(p.high[std::int64_t(global)*p.k/(wide?16:32)+group/(8/rb)]>>(rb*(group%(8/rb))))&((1<<rb)-1),signed_r=(raw^(1<<(rb-1)))-(1<<(rb-1));
   removed_offset+=float((wide?16:4)*max(-7,q)+max(-7,signed_r));
  }
  const auto* scale=p.scales+std::int64_t(global/128)*(128+p.k);
  return dense+(sum-activation_offset[token]*removed_offset)*__bfloat162float(scale[global%128]);
 }
};
struct DoubleFloatFinish {
 SparseCorrection correction;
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
    const float a=v[mt][mr][j]+correction.value(t,r),b=v[mt][mr][j+1]+correction.value(t,r+1);
    *reinterpret_cast<float2*>(output.data+std::int64_t(t)*output.rows+r)=make_float2(a/(1.f+expf(-a)),b/(1.f+expf(-b)));
   }
  }
 }
};
struct DoubleOutputFinish {
 const float* gate;
 __hip_bfloat16* output;
 int rows,mode;
 SparseCorrection correction;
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
    float a=v[mt][mr][j]+correction.value(t,r),b=v[mt][mr][j+1]+correction.value(t,r+1);
    if(mode==2){const float2 g=*reinterpret_cast<const float2*>(gate+i);a=g.x*a;b=g.y*b;}
    else if(mode==1){const float2 z=__bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(output+i));a+=z.x;b+=z.y;}
    *reinterpret_cast<__hip_bfloat162*>(output+i)=__floats2bfloat162_rn(a,b);
   }
  }
 }
};
// Short batches use smaller token/row tiles to occupy more SMs. Large
// contractions retain weight reuse; a partial final tile is handled separately.
template<bool Maximum>
__device__ float g8_reduce(float v,float* shared) {
 const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
 for(int d=16;d;d>>=1){const float other=__shfl_down_sync(0xffffffffu,v,d);v=Maximum?fmaxf(v,other):v+other;}
 if(!lane)shared[warp]=v;
 __syncthreads();
 if(!warp){v=lane<16?shared[lane]:(Maximum?-INFINITY:0.f);
  for(int d=16;d;d>>=1){const float other=__shfl_down_sync(0xffffffffu,v,d);v=Maximum?fmaxf(v,other):v+other;}
  if(!lane)shared[0]=v;
 }
 __syncthreads();const float result=shared[0];
 __syncthreads();return result;
}
// Deterministic block argmax: larger magnitude, then lower column index.
__device__ int g8_argmax(float v,int col,float* magnitudes,int* indices) {
 const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
 for(int d=16;d;d>>=1){const float ov=__shfl_down_sync(0xffffffffu,v,d);const int oi=__shfl_down_sync(0xffffffffu,col,d);if(ov>v||(ov==v&&oi<col)){v=ov;col=oi;}}
 if(!lane){magnitudes[warp]=v;indices[warp]=col;}__syncthreads();
 if(!warp){v=lane<16?magnitudes[lane]:-1.f;col=lane<16?indices[lane]:0x7fffffff;
  for(int d=16;d;d>>=1){const float ov=__shfl_down_sync(0xffffffffu,v,d);const int oi=__shfl_down_sync(0xffffffffu,col,d);if(ov>v||(ov==v&&oi<col)){v=ov;col=oi;}}
  if(!lane)indices[0]=col;
 }
 __syncthreads();const int selected=indices[0];__syncthreads();return selected;
}
__global__ __launch_bounds__(512) void prepare_g8(PquantOperands p,DoubleScratch a,int begin,int kt,int slots,bool wide,bool affine) {
 constexpr int K=5120,Items=10;
 __shared__ float shared[16];
 __shared__ int indices[16];
 const int row=blockIdx.x,j=threadIdx.x;
 const auto* ci=p.scales+std::int64_t(begin/128)*(128+K)+128;
 float v[Items],groups[Items],peak=0;
 #pragma unroll
 for(int i=0;i<Items;++i){const int c=i*512+j;v[i]=__bfloat162float(p.x[std::int64_t(row)*K+c])*__bfloat162float(ci[c]);peak=fmaxf(peak,fabsf(v[i]));}
 unsigned selected_mask=0;
 for(int slot=0;slot<slots;++slot){float best=-1.f;int col=0x7fffffff;
  #pragma unroll
  for(int i=0;i<Items;++i)if(!(selected_mask&(1u<<i))){const int c=i*512+j;const float z=fabsf(v[i]);if(z>best||(z==best&&c<col)){best=z;col=c;}}
  const int selected=g8_argmax(best,col,shared,indices);
  if(selected%512==j){const int i=selected/512;a.outlier_columns[std::int64_t(row)*32+slot]=selected;a.outlier_values[std::int64_t(row)*32+slot]=v[i];v[i]=0.f;selected_mask|=1u<<i;}
 }
 peak=0.f;
 #pragma unroll
 for(int i=0;i<Items;++i)peak=fmaxf(peak,fabsf(v[i]));
 peak=g8_reduce<true>(peak,shared);
 float best=INFINITY,scale=1.e-30f,alpha=.5f,offset=0.f;
 for(int trial=0;trial<5;++trial){
  const float candidate_alpha=.5f+.125f*trial,s=fmaxf(peak*candidate_alpha/7.f,1.e-30f);
  float loss=0;
  #pragma unroll
  for(int i=0;i<Items;++i){const float z=fabsf(v[i]);const int q=min(7,__float2int_rn(z/s));const float e=z-float(q)*s;loss+=e*e;}
  loss=g8_reduce<false>(loss,shared);
  if(loss<best){best=loss;scale=s;alpha=candidate_alpha;}
 }
 if(affine){
  float lo=INFINITY,hi=-INFINITY,total_v=0.f;
  #pragma unroll
  for(int i=0;i<Items;++i)if(!(selected_mask&(1u<<i))){lo=fminf(lo,v[i]);hi=fmaxf(hi,v[i]);total_v+=v[i];}
  lo=-g8_reduce<true>(-lo,shared);hi=g8_reduce<true>(hi,shared);total_v=g8_reduce<false>(total_v,shared);
  const float center=.5f*(lo+hi),half=.5f*(hi-lo);
  for(int lower=0;lower<5;++lower)for(int upper=0;upper<5;++upper){
   const float a=center-half*(.5f+.125f*lower),b=center+half*(.5f+.125f*upper),ss=fmaxf((b-a)/14.f,1.e-30f),bb=.5f*(a+b);float loss=0.f;
   #pragma unroll
   for(int i=0;i<Items;++i)if(!(selected_mask&(1u<<i))){const int q=max(-7,min(7,__float2int_rn((v[i]-bb)/ss)));const float e=v[i]-(float(q)*ss+bb);loss+=e*e;}
   loss=g8_reduce<false>(loss,shared);if(loss<best){best=loss;scale=ss;offset=bb;alpha=1.f;}
  }
  // Refine the selected affine grid against this token's current values.
  for(int iteration=0;iteration<3;++iteration){float qsum=0.f,qqsum=0.f,vqsum=0.f;
   #pragma unroll
   for(int i=0;i<Items;++i)if(!(selected_mask&(1u<<i))){const float q=float(max(-7,min(7,__float2int_rn((v[i]-offset)/scale))));qsum+=q;qqsum+=q*q;vqsum+=v[i]*q;}
   qsum=g8_reduce<false>(qsum,shared);qqsum=g8_reduce<false>(qqsum,shared);vqsum=g8_reduce<false>(vqsum,shared);const float count=float(K-slots),den=qqsum-qsum*qsum/count;
   const float ss=den>1.e-20f?fmaxf((vqsum-total_v*qsum/count)/den,1.e-30f):scale,bb=(total_v-ss*qsum)/count;float loss=0.f;
   #pragma unroll
   for(int i=0;i<Items;++i)if(!(selected_mask&(1u<<i))){const int q=max(-7,min(7,__float2int_rn((v[i]-bb)/ss)));const float e=v[i]-(float(q)*ss+bb);loss+=e*e;}
   loss=g8_reduce<false>(loss,shared);if(loss<best){best=loss;scale=ss;offset=bb;}else break;
  }
 }
 float group_peak=0,activation_sum=0;
 #pragma unroll
 for(int i=0;i<Items;++i){
  const int q=(selected_mask&(1u<<i))?0:max(-7,min(7,__float2int_rn((v[i]-offset)/scale)));const int neighbor=__shfl_xor_sync(0xffffffffu,q,1);
  const unsigned code=unsigned(abs(q))|(q<0?8u:0u),other=unsigned(abs(neighbor))|(neighbor<0?8u:0u);
  if(!(j&1))a.a[std::int64_t(row)*kt/2+i*256+j/2]=code|(other<<4);
  activation_sum+=float(q)*scale;
  // The correction branch gets one quantization of the original centered sum;
  // it does not inherit the main branch's per-element rounding/clipping.
  float sum=(selected_mask&(1u<<i))?0.f:v[i]-offset;
  for(int d=1;d<8;d*=2)sum+=__shfl_xor_sync(0xffffffffu,sum,d);
  groups[i]=sum;group_peak=fmaxf(group_peak,fabsf(groups[i]));
 }
 const float total=g8_reduce<false>(activation_sum,shared);if(!j){a.activation_sum[row]=total+float(K)*offset;a.activation_offset[row]=offset;}
 const float sg=fmaxf(g8_reduce<true>(group_peak,shared)/7.f,1.e-30f);
 #pragma unroll
 for(int i=0;i<Items;++i){
  const int q=max(-7,min(7,__float2int_rn(groups[i]/sg))),neighbor=__shfl_xor_sync(0xffffffffu,q,8);
  const unsigned code=unsigned(abs(q))|(q<0?8u:0u),other=unsigned(abs(neighbor))|(neighbor<0?8u:0u);
  if(!(j&15))a.a[std::int64_t(row)*kt/2+K/2+i*32+j/16]=code|(other<<4);
 }
 for(int b=K/16+j;b<(kt-K)/2;b+=512)a.a[std::int64_t(row)*kt/2+K/2+b]=0;
 if(!j){a.sa[row]=scale*(wide?16.f:4.f);a.sa[p.tokens+row]=sg;a.fine[row]=alpha;}
}

}
