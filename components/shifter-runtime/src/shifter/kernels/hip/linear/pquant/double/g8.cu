#include "hip/hip_runtime.h"
// Additive INT4-G8-INT2 double E0M3; bank-basis input, per-token clipping search.
#include "shifter/kernels/hip/linear/pquant/a16.cuh"
#include "shifter/kernels/hip/linear/pquant/a4.h"
#include "shifter/kernels/hip/linear/kernels/e0m3/e0m3_tma.cuh"
#include "shifter/kernels/hip/linear/pquant/double/fold.cuh"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter_quant/hip/e0_double_g8_operands.cuh"
#include <stdexcept>
#include <cstdlib>
namespace shifter_native::ops::detail {
namespace g8_double {
template<class Arena> DoubleScratch double_allocate(Arena& arena,int n,int k,int t,int mode=2) {
 const int rows=mode==2?n/2:n,kc=((k/8+255)/256)*256,kt=k+kc;
 const auto bytes=[&](std::size_t n){return arena.alloc_bytes(n,256).data;};
 DoubleScratch s{};
 s.rotated=nullptr;
 s.outlier_columns=(int*)bytes(std::size_t(t)*32*sizeof(int));
 s.outlier_values=(float*)bytes(std::size_t(t)*32*sizeof(float));
 s.activation_offset=(float*)bytes(std::size_t(t)*4);
 s.weight_sum=(float*)bytes(std::size_t(rows)*4);
 s.activation_sum=(float*)bytes(std::size_t(t)*4);
 s.fine=(float*)bytes(std::size_t(t)*4);
 s.sa=(float*)bytes((s.rotated?4ULL:2ULL)*t*4);
 s.sw=(float*)bytes(2ULL*rows*4);
 s.v0=mode==2?(float*)bytes(std::size_t(t)*rows*4):nullptr;
 s.a=(unsigned char*)bytes(std::size_t(s.rotated?2:1)*t*kt/2);
 s.w=(unsigned char*)bytes(std::size_t(rows)*kc/2);
 return s;
}
std::size_t pquant_double_bytes(int n,int k,int t){WorkspaceLayoutBuilder a,b;double_allocate(a,n,k,t,0);double_allocate(b,n,k,t,2);return std::max(a.peak_bytes(),b.peak_bytes())+256;}
template<int T,bool SmallK> struct DoubleSchedule : E0m3TmaMmaSchedule<T==256?256:128,T<256?3:(SmallK?4:3),T==32?4:(T==64?3:1)> {
 static constexpr int kMainK=SmallK?5120:17408;
 static constexpr int kStaticK=kMainK+((kMainK/8+255)/256)*256;
 static constexpr int kBlockTokens=T;
 static constexpr int kWarpsTokens=T<128?T/32:4;
 static constexpr int kWarpTokens=T/kWarpsTokens;
 static constexpr int kMmaTokens=kWarpTokens/16;
 static constexpr int kConsumerWarps=kWarpsTokens*2;
 static constexpr int kConsumerThreads=kConsumerWarps*32;
 static constexpr int kProducerThreads=T==256?128:32;
 static constexpr int kThreads=kConsumerThreads+kProducerThreads;
 static constexpr int kBlockRows=(SmallK||T<=128)?64:128;
 static constexpr int kWarpRows=kBlockRows/2;
 static constexpr int kMmaRows=kWarpRows/8;
};
template<int BlockTokens,bool SmallK,class Finish,class Output>
void double_core_impl(DoubleScratch s,PquantOperands p,int begin,Finish finish,Output output,
                      int rows,int k,int kc,int kt,int t,hipStream_t stream,int offset=0,int count=0){
 if(!count)count=t;
 using S=DoubleSchedule<BlockTokens,SmallK>;
 E0m3TmaDescriptors d{};
 d.a_codes=make_tma_2d(s.a,CU_TENSOR_MAP_DATA_TYPE_UINT8,kt/2,t,kt/2,64,BlockTokens,CU_TENSOR_MAP_SWIZZLE_64B,"double activation TMA");
 d.b_codes=make_tma_2d(const_cast<unsigned char*>(p.codes)+std::int64_t(begin)*k/2,CU_TENSOR_MAP_DATA_TYPE_UINT8,k/2,rows,k/2,64,S::kBlockRows,CU_TENSOR_MAP_SWIZZLE_64B,"double compact base TMA",CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
 // b_scales is the correction-code descriptor here. Hardware scale operands
 // are literal one in this kernel; no scale maps or unit-filled buffers needed.
 d.b_scales=make_tma_2d(s.w,CU_TENSOR_MAP_DATA_TYPE_UINT8,kc/2,rows,kc/2,64,S::kBlockRows,CU_TENSOR_MAP_SWIZZLE_64B,"double correction TMA");
 constexpr auto fn=pq_double_fold_kernel<S,Finish,Output,E0m3IdentityRows>;
 constexpr int bytes=sizeof(E0m3TmaSharedStorage<S,E0m3IdentityRows,Finish>);
 CUDA_CHECK(hipFuncSetAttribute(reinterpret_cast<const void*>(fn),hipFuncAttributeMaxDynamicSharedMemorySize,bytes));
 fn<<<dim3(rows/S::kBlockRows,(count+BlockTokens-1)/BlockTokens),S::kThreads,bytes,stream>>>(d,1.f,finish,output,t,rows,kt,offset,s.sa,kc,k,s.sw);
}
template<class Finish,class Output>
void double_core(DoubleScratch s,PquantOperands p,int begin,Finish finish,Output output,
                 int rows,int k,int kc,int kt,int t,hipStream_t stream) {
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
void run(const Tensor& x,const Weight& w,Tensor& out,MemoryArena& arena,hipStream_t stream,int mode){
 if((w.qtype!=QType::PQ_INT4_G8_INT2_BF16 && w.qtype!=QType::PQ_INT4_G8_INT4_BF16) || w.k!=5120 || mode<0 || mode>2 || w.n%(mode==2?256:128))
  throw std::invalid_argument("G8 double E0M3: unsupported weight/geometry");
 auto scope=arena.scope();
 const int n=w.n,k=w.k,t=x.ne[1],rows=mode==2?n/2:n,kc=((k/8+255)/256)*256,kt=k+kc;
 auto s=double_allocate(arena,n,k,t,mode);auto p=pquant_operands(x,w);const int slots=w.a4_outlier_count;const bool wide=w.qtype==QType::PQ_INT4_G8_INT4_BF16;
 if(w.a4_offsets && slots)throw std::invalid_argument("double-S4 affine outlier correction is not supported");
 for(int d=0;d<(mode==2?2:1);++d){
  double_pack_correction<<<(rows+7)/8,256,0,stream>>>(p,s,d*rows,rows,kc,wide);
  prepare_g8<<<t,512,0,stream>>>(p,s,d*rows,kt,slots,wide,w.a4_affine);
  const SparseCorrection correction{p,d*rows,slots,wide,s.outlier_columns,s.outlier_values,s.activation_sum,s.activation_offset,s.weight_sum};
  if(mode==2 && d==0)double_core(s,p,0,DoubleFloatFinish{correction},DoubleFloatOutput{s.v0,rows},rows,k,kc,kt,t,stream);
  else double_core(s,p,d*rows,DoubleOutputFinish{s.v0,(__hip_bfloat16*)out.data,rows,mode,correction},LinearBf16Output{(__hip_bfloat16*)out.data,rows},rows,k,kc,kt,t,stream);
 }
 CUDA_CHECK(hipGetLastError());
}
} // namespace g8_double
std::size_t pquant_g8_double_bytes(int n,int k,int t){return g8_double::pquant_double_bytes(n,k,t);}
void pquant_g8_double(const Tensor& x,const Weight& w,Tensor& out,MemoryArena& arena,hipStream_t stream,int mode){g8_double::run(x,w,out,arena,stream,mode);}
} // namespace shifter_native::ops::detail
