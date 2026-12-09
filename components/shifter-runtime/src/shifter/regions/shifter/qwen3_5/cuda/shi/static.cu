// SPDX-License-Identifier: Apache-2.0
// Folded MMA with fused SHI4 output epilogues; attribution is retained in NOTICE.
// Stored static thresholds; preserves the native fused output boundary.
#include "shifter/kernels/cuda/linear/pquant/a16.cuh"
#include "shifter/kernels/cuda/linear/pquant/a4.h"
#include "shifter/kernels/cuda/linear/kernels/e0m3/e0m3_tma.cuh"
#include "fold.cuh"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include <stdexcept>
#include "shifter_quant/cuda/folded_a4_prepare.cuh"
namespace shifter_native::ops::detail::shi4_static {
using namespace ::shifter_native::ops::detail;
struct DoubleScratch { float *sa,*sw,*v0,*fine,*rotated,*partials; unsigned char *a,*w; };
template<class Arena> DoubleScratch double_allocate(Arena& arena,int n,int k,int t,int mode=2) {
 const int rows=mode==2?n/2:n,kc=((k/8+255)/256)*256,kt=k+kc;
 const auto bytes=[&](std::size_t n){return arena.alloc_bytes(n,256).data;};
 DoubleScratch s{};
 s.rotated=(float*)bytes(std::size_t(t)*k*4);
 s.fine=(float*)bytes(std::size_t(t)*4);
 s.sa=(float*)bytes(((mode==2 && k==5120)?4ULL:2ULL)*t*4);
 // Small down projections use four base partitions and a correction partition.
 s.partials = k == 17408 && mode == 1 && t <= 32
     ? static_cast<float*>(bytes(std::size_t(t)*n*5*sizeof(float))) : nullptr;
 s.sw=nullptr;
 // Only the one-full-tile plus short-tail interval uses the FP32 gate
 // scratch above255 tokens. A monotonic capped reservation covers that
 // interval even when capacity is queried for a larger token extent.
 s.v0=mode==2?(float*)bytes(std::size_t(std::min(t,256+128))*rows*4):nullptr;
 s.a=(unsigned char*)bytes(std::size_t((mode==2 && k==5120)?2:1)*t*kt/2);
 s.w=nullptr;
 return s;
}
std::size_t pquant_double_bytes(int n,int k,int t){
 WorkspaceLayoutBuilder linear,paired,split;
 double_allocate(linear,n,k,t,0);
 double_allocate(paired,n,k,t,2);
 if(k==17408)double_allocate(split,n,k,std::min(t,32),1);
 return std::max({linear.peak_bytes(),paired.peak_bytes(),split.peak_bytes()})+256;
}
// The immutable base codes are decoded in MMA registers. Only the smaller
// correction plane is expanded in explicit per-call workspace.
// Expand eight signed INT2 correction codes per word, eight rows per CTA.
struct DoubleFloatOutput {float* data;int rows;};
struct DoubleFloatFinish {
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
    const float a=v[mt][mr][j],b=v[mt][mr][j+1];
    *reinterpret_cast<float2*>(output.data+std::int64_t(t)*output.rows+r)=make_float2(a/(1.f+expf(-a)),b/(1.f+expf(-b)));
   }
  }
 }
};
struct DoubleOutputFinish {
 const float* gate;
 __nv_bfloat16* output;
 int rows,mode;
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
    float a=v[mt][mr][j],b=v[mt][mr][j+1];
    if(mode==2){const float2 g=*reinterpret_cast<const float2*>(gate+i);a=g.x*a;b=g.y*b;}
    else if(mode==1){const float2 z=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(output+i));a+=z.x;b+=z.y;}
    *reinterpret_cast<__nv_bfloat162*>(output+i)=__floats2bfloat162_rn(a,b);
   }
  }
 }
};
// Short batches use smaller token/row tiles to occupy more SMs. Large
// contractions retain weight reuse; a partial final tile is handled separately.
template<int T,bool SmallK> struct DoubleSchedule : E0m3TmaMmaSchedule<T==256?256:128,T<256?3:(SmallK?4:3),T<=32?4:(T==64?3:(T==128?2:1))> {
 static constexpr int kMainK=SmallK?5120:17408;
 static constexpr int kStaticK=kMainK+((kMainK/8+255)/256)*256;
 static constexpr int kBlockTokens=T;
 static constexpr int kWarpsTokens=T<128?(T<32?1:T/32):4;
 static constexpr int kWarpTokens=T/kWarpsTokens;
 static constexpr int kMmaTokens=kWarpTokens/16;
 static constexpr int kWarpsRows=T<=16?4:2;
 static constexpr int kConsumerWarps=kWarpsTokens*kWarpsRows;
 static constexpr int kConsumerThreads=kConsumerWarps*32;
 static constexpr int kProducerThreads=T==256?128:32;
 static constexpr int kThreads=kConsumerThreads+kProducerThreads;
 static constexpr int kBlockRows=(!SmallK && T<=16)?32:((SmallK||T<=128)?64:128);
 static constexpr int kWarpRows=kBlockRows/kWarpsRows;
 static constexpr int kMmaRows=kWarpRows/8;
};

struct RegisterGateFinish {
 float* gate;
 template<class S> static constexpr int kSharedBytes=0;
 template<class S,bool Full,class Output> __device__ __forceinline__ void finish_tile(Output,unsigned char*,float(&v)[S::kMmaTokens][S::kMmaRows][4],int,int,int,int)const{
#pragma unroll
  for(int mt=0;mt<S::kMmaTokens;++mt)
#pragma unroll
   for(int mr=0;mr<S::kMmaRows;++mr)
#pragma unroll
    for(int j=0;j<4;++j){float x=v[mt][mr][j];gate[(mt*S::kMmaRows+mr)*4+j]=x/(1.f+expf(-x));}
 }
};
struct RegisterUpFinish {
 const float* gate; __nv_bfloat16* output; int rows;
 template<class S> static constexpr int kSharedBytes=0;
 template<class S,bool Full,class Output> __device__ __forceinline__ void finish_tile(Output,unsigned char*,float(&v)[S::kMmaTokens][S::kMmaRows][4],int rb,int tb,int,int tokens)const{
  const int tid=threadIdx.x-S::kProducerThreads,warp=tid/32,lane=tid&31;
#pragma unroll
  for(int mt=0;mt<S::kMmaTokens;++mt)
#pragma unroll
   for(int mr=0;mr<S::kMmaRows;++mr)
#pragma unroll
    for(int j=0;j<4;j+=2){
     const int t=tb+(warp/S::kWarpsRows)*S::kWarpTokens+mt*16+(lane>>2)+(j>=2?8:0);
     const int r=rb+(warp%S::kWarpsRows)*S::kWarpRows+mr*8+2*(lane&3);
     if(t<tokens){const int i=(mt*S::kMmaRows+mr)*4+j;*reinterpret_cast<__nv_bfloat162*>(output+std::int64_t(t)*rows+r)=__floats2bfloat162_rn(gate[i]*v[mt][mr][j],gate[i+1]*v[mt][mr][j+1]);}
    }
 }
};
template<class S> __global__ __launch_bounds__(S::kThreads,1)
void paired_fold(const __grid_constant__ E0m3TmaDescriptors gate_desc,const __grid_constant__ E0m3TmaDescriptors up_desc,const float* sa,const __nv_bfloat16* ws,__nv_bfloat16* out,int t,int rows,int kt,int kc){
 float gate[S::kMmaTokens*S::kMmaRows*4];
 pq_double_fold_compute<S,RegisterGateFinish,LinearBf16Output,E0m3IdentityRows>(gate_desc,1.f,RegisterGateFinish{gate},LinearBf16Output{out,rows},t,rows,kt,0,sa,kc,5120,ws);
 __syncthreads();
 pq_double_fold_compute<S,RegisterUpFinish,LinearBf16Output,E0m3IdentityRows>(up_desc,1.f,RegisterUpFinish{gate,out,rows},LinearBf16Output{out,rows},t,rows,kt,0,sa+2*t,kc,5120,ws+std::int64_t(rows/128)*(128+5120));
}
template<int T> void paired_core(DoubleScratch s,PquantOperands p,__nv_bfloat16* out,int rows,int kc,int kt,int t,cudaStream_t stream){
 using S=DoubleSchedule<T,true>;E0m3TmaDescriptors desc[2]{};
 for(int domain=0;domain<2;++domain){
  auto& d=desc[domain];
  d.a_codes=make_tma_2d(s.a+std::int64_t(domain)*t*kt/2,CU_TENSOR_MAP_DATA_TYPE_UINT8,kt/2,t,kt/2,64,S::kBlockTokens,CU_TENSOR_MAP_SWIZZLE_64B,"paired a");
  d.b_codes=make_tma_2d(const_cast<unsigned char*>(p.codes)+std::int64_t(domain)*rows*p.k/2,CU_TENSOR_MAP_DATA_TYPE_UINT8,p.k/2,rows,p.k/2,64,S::kBlockRows,CU_TENSOR_MAP_SWIZZLE_64B,"paired b",CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  d.b_scales=make_tma_2d(const_cast<unsigned char*>(p.high)+std::int64_t(domain)*rows*p.k/16,CU_TENSOR_MAP_DATA_TYPE_UINT8,p.k/16,rows,p.k/16,64,S::kBlockRows,CU_TENSOR_MAP_SWIZZLE_64B,"paired correction");
 }
 constexpr int bytes=sizeof(E0m3TmaSharedStorage<S,E0m3IdentityRows,RegisterGateFinish>);
 CUDA_CHECK(cudaFuncSetAttribute(paired_fold<S>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
 paired_fold<S><<<dim3(rows/S::kBlockRows,(t+S::kBlockTokens-1)/S::kBlockTokens),S::kThreads,bytes,stream>>>(desc[0],desc[1],s.sa,p.scales,out,t,rows,kt,kc);
}
struct SplitDotFinish {
 template<class S> static constexpr int kSharedBytes=0;
 static constexpr int kBaseSplits = 4;
 float* partials;
 template<class S> __device__ void store(float (&v)[S::kMmaTokens][S::kMmaRows][4],
                                         int rb, int tb, int rows, int tokens) const {
  const int thread = threadIdx.x - S::kProducerThreads, warp = thread / 32, lane = thread % 32;
  float* plane = partials + std::int64_t(blockIdx.z)*tokens*rows;
#pragma unroll
  for(int mt=0; mt<S::kMmaTokens; ++mt)
#pragma unroll
   for(int mr=0; mr<S::kMmaRows; ++mr)
#pragma unroll
    for(int j=0; j<4; j+=2) {
     const int t=tb+(warp/S::kWarpsRows)*S::kWarpTokens+mt*16+lane/4+(j==2?8:0);
     const int r=rb+(warp%S::kWarpsRows)*S::kWarpRows+mr*8+2*(lane%4);
     if(t<tokens) *reinterpret_cast<float2*>(plane+std::int64_t(t)*rows+r)=make_float2(v[mt][mr][j],v[mt][mr][j+1]);
    }
 }
};
__global__ void finish_split_down(const float* partials,const float* scales,const __nv_bfloat16* channels,
                                   __nv_bfloat16* residual,int rows,int k,int tokens) {
 const int i=blockIdx.x*blockDim.x+threadIdx.x, plane=rows*tokens;
 if(i>=plane)return;
 float base=partials[i];
#pragma unroll
 for(int split=1;split<SplitDotFinish::kBaseSplits;++split)base+=partials[split*plane+i];
 const int row=i%rows, token=i/rows;
 const float w=__bfloat162float(channels[(row/128)*(128+k)+row%128]);
 const float sum=fmaf(partials[SplitDotFinish::kBaseSplits*plane+i],scales[tokens+token]*w,
                      base*(scales[token]*w));
 residual[i]=__float2bfloat16_rn(sum+__bfloat162float(residual[i]));
}
template<int BlockTokens,bool SmallK,class Finish,class Output>
void double_core_impl(DoubleScratch s,PquantOperands p,int begin,Finish finish,Output output,
                      int rows,int k,int kc,int kt,int t,cudaStream_t stream,int offset=0,int count=0){
 if(!count)count=t;
 using S=DoubleSchedule<BlockTokens,SmallK>;
 E0m3TmaDescriptors d{};
 d.a_codes=make_tma_2d(s.a,CU_TENSOR_MAP_DATA_TYPE_UINT8,kt/2,t,kt/2,64,BlockTokens,CU_TENSOR_MAP_SWIZZLE_64B,"double activation TMA");
 d.b_codes=make_tma_2d(const_cast<unsigned char*>(p.codes)+std::int64_t(begin)*k/2,CU_TENSOR_MAP_DATA_TYPE_UINT8,k/2,rows,k/2,64,S::kBlockRows,CU_TENSOR_MAP_SWIZZLE_64B,"double compact base TMA",CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
 // b_scales is the correction-code descriptor here. Hardware scale operands
 // are literal one in this kernel; no scale maps or unit-filled buffers needed.
 d.b_scales=make_tma_2d(const_cast<unsigned char*>(p.high)+std::int64_t(begin)*k/16,CU_TENSOR_MAP_DATA_TYPE_UINT8,k/16,rows,k/16,64,S::kBlockRows,CU_TENSOR_MAP_SWIZZLE_64B,"double correction TMA");
 constexpr auto fn=pq_double_fold_kernel<S,Finish,Output,E0m3IdentityRows>;
 constexpr int bytes=sizeof(E0m3TmaSharedStorage<S,E0m3IdentityRows,Finish>);
 CUDA_CHECK(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
 constexpr int planes=std::is_same_v<Finish,SplitDotFinish>?SplitDotFinish::kBaseSplits+1:1;
 fn<<<dim3(rows/S::kBlockRows,(count+BlockTokens-1)/BlockTokens,planes),S::kThreads,bytes,stream>>>(d,1.f,finish,output,t,rows,kt,offset,s.sa,kc,k,p.scales+std::int64_t(begin/128)*(128+k));
}
template<class Finish,class Output>
void double_core(DoubleScratch s,PquantOperands p,int begin,Finish finish,Output output,
                 int rows,int k,int kc,int kt,int t,cudaStream_t stream) {
 if(t<=16) {
  if(k==5120)double_core_impl<16,true>(s,p,begin,finish,output,rows,k,kc,kt,t,stream);
  else double_core_impl<16,false>(s,p,begin,finish,output,rows,k,kc,kt,t,stream);
  return;
 }
 if(t<=64) {
  if(k==5120) {
   if(t<=32)double_core_impl<32,true>(s,p,begin,finish,output,rows,k,kc,kt,t,stream);
   else double_core_impl<64,true>(s,p,begin,finish,output,rows,k,kc,kt,t,stream);
  }else {
   if(t<=32)double_core_impl<32,false>(s,p,begin,finish,output,rows,k,kc,kt,t,stream);
   else double_core_impl<64,false>(s,p,begin,finish,output,rows,k,kc,kt,t,stream);
  }
  return;
 }
 // These broad geometry-dependent ranges balance parallelism and weight reuse.
 const bool large=k==5120 ? t>=256 : t>512;
 const int remainder=t%256;
 const int prefix=k==5120&&large&&remainder>0&&remainder<=128?t-remainder:t;
 if(k==5120) {
  if(large)double_core_impl<256,true>(s,p,begin,finish,output,rows,k,kc,kt,t,stream,0,prefix);
  else double_core_impl<128,true>(s,p,begin,finish,output,rows,k,kc,kt,t,stream);
  if(prefix<t)double_core_impl<128,true>(s,p,begin,finish,output,rows,k,kc,kt,t,stream,prefix,remainder);
 }else {
  if(large)double_core_impl<256,false>(s,p,begin,finish,output,rows,k,kc,kt,t,stream,0,prefix);
  else double_core_impl<128,false>(s,p,begin,finish,output,rows,k,kc,kt,t,stream);
 }
}

void run(const Tensor& x,const Weight& w,Tensor& out,MemoryArena& arena,cudaStream_t stream,int mode){
 if(w.qtype!=QType::PQ_INT4_G8_INT4_BF16||!w.rotation_signs||w.shi_clipping[0]<=0||mode<0||mode>2||(w.k!=5120&&w.k!=17408))throw std::invalid_argument("SHI4 static: incompatible operands");
 auto scope=arena.scope();int n=w.n,k=w.k,t=x.ne[1],rows=mode==2?n/2:n,kc=((k/8+255)/256)*256,kt=k+kc;
 auto s=double_allocate(arena,n,k,t,mode);auto p=pquant_operands(x,w);
 const auto* signs = static_cast<const __nv_bfloat16*>(w.rotation_signs);
 const int domains = mode==2 ? 2 : 1;
 if (mode==2 && k==5120) {
  const auto* ci0 = p.scales+128;
  const auto* ci1 = p.scales+std::int64_t(rows/128)*(128+k)+128;
  const float c0 = w.shi_clipping[0], c1 = w.shi_clipping[1];
  constexpr int threads = folded_a4::warp_count<5120>*32;
  if (t <= 64)
   folded_a4::prepare_pair<false, true><<<dim3(t,2),threads,0,stream>>>(
       p.x,signs,ci0,ci1,s.a,s.sa,s.fine,c0,c1,t);
  else
   folded_a4::prepare_pair<false, false><<<t,threads,0,stream>>>(
       p.x,signs,ci0,ci1,s.a,s.sa,s.fine,c0,c1,t);
 } else for (int d=0; d<domains; ++d) {
  const auto* ci = p.scales+std::int64_t(d*rows/128)*(128+k)+128;
  auto* codes = s.a + std::size_t(d)*t*kt/2;
  auto* scales = s.sa + 2*d*t;
  const float clip = w.shi_clipping[d];
  if (k == 5120)
   folded_a4::prepare<5120,false><<<t,folded_a4::warp_count<5120>*32,0,stream>>>(
       p.x,signs,ci,codes,scales,s.fine,clip,t);
  else
   folded_a4::prepare<17408,false><<<t,folded_a4::warp_count<17408>*32,0,stream>>>(
       p.x,signs,ci,codes,scales,s.fine,clip,t);
 }
 if(mode==1 && k==17408 && t<=32) {
  SplitDotFinish finish{};finish.partials=s.partials;
  auto output=LinearBf16Output{static_cast<__nv_bfloat16*>(out.data),rows};
  if(t<=16)double_core_impl<16,false>(s,p,0,finish,output,rows,k,kc,kt,t,stream);
  else double_core_impl<32,false>(s,p,0,finish,output,rows,k,kc,kt,t,stream);
  finish_split_down<<<(rows*t+255)/256,256,0,stream>>>(s.partials,s.sa,p.scales,static_cast<__nv_bfloat16*>(out.data),rows,k,t);
  CUDA_CHECK(cudaGetLastError());return;
 }
 if(mode==2&&t>=5){
  if(t<=16){paired_core<16>(s,p,(__nv_bfloat16*)out.data,rows,kc,kt,t,stream);CUDA_CHECK(cudaGetLastError());return;}
  if(t<=32){paired_core<32>(s,p,(__nv_bfloat16*)out.data,rows,kc,kt,t,stream);CUDA_CHECK(cudaGetLastError());return;}
  if(t>=256&&!(t<512&&t%256>0&&t%256<=128)){paired_core<256>(s,p,(__nv_bfloat16*)out.data,rows,kc,kt,t,stream);CUDA_CHECK(cudaGetLastError());return;}
 }
 for(int d=0;d<domains;++d){auto domain=s;domain.a+=std::size_t(d)*t*kt/2;domain.sa+=2*d*t;
  if(mode==2&&!d)double_core(domain,p,0,DoubleFloatFinish{},DoubleFloatOutput{s.v0,rows},rows,k,kc,kt,t,stream);
  else double_core(domain,p,d*rows,DoubleOutputFinish{s.v0,(__nv_bfloat16*)out.data,rows,mode},LinearBf16Output{(__nv_bfloat16*)out.data,rows},rows,k,kc,kt,t,stream);
 }
 CUDA_CHECK(cudaGetLastError());
}
} // namespace shi4_static
namespace shifter_native::ops::detail {
std::size_t shi4_static_workspace_bytes(int n,int k,int t){return shi4_static::pquant_double_bytes(n,k,t);}
void shi4_static_projection(const Tensor& x,const Weight& w,Tensor& y,MemoryArena& arena,cudaStream_t stream,int operation){shi4_static::run(x,w,y,arena,stream,operation);}
}
