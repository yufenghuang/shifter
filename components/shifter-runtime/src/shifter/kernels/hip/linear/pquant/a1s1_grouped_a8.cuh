#include "hip/hip_runtime.h"
#pragma once
#include "shifter/kernels/hip/linear/pquant/a8.cuh"
#include "shifter_quant/hip/a1s1_grouped_a8.cuh"
namespace shifter_native::ops::detail {
inline int a1s1_activation_group(){return 512;}
template<class Arena>PquantA8Workspace allocate_a1s1_grouped_a8(Arena& ws,int rows,int k,int tokens,int domain_count=-1){
 const auto count=std::size_t(domain_count<0?pquant_domain_count(rows):domain_count)*tokens*(k/a1s1_activation_group());PquantA8Workspace a{};
 a.codes=static_cast<signed char*>(ws.alloc_bytes(count*a1s1_activation_group(),256).data);a.scales=static_cast<float*>(ws.alloc_bytes(count*4,256).data);
 a.outliers.counts=static_cast<int*>(ws.alloc_bytes(count*4,256).data);a.outliers.columns=static_cast<int*>(ws.alloc_bytes(count*32*4,256).data);a.outliers.values=static_cast<float*>(ws.alloc_bytes(count*32*4,256).data);return a;
}
inline std::size_t a1s1_grouped_a8_bytes(int rows,int k,int tokens){WorkspaceLayoutBuilder b;allocate_a1s1_grouped_a8(b,rows,k,tokens);return b.peak_bytes();}
inline bool a1s1_grouped_a8_supported(const Weight& w,int t,bool allow){return (w.k==5120||w.k==6144||w.k==17408)&&allow&&pquant_int8_outlier_protection()&&t>=1&&t<=2&&w.rotation_signs&&appended_channel(w.qtype)&&!g16_channel(w.qtype);}
template<class Output,class Epilogue,class Rows=PquantIdentityRows>
void launch_a1s1_grouped_a8(const Tensor& x,const Weight& w,Output out,Epilogue ep,MemoryArena& ws,hipStream_t stream,Rows rows={},const Tensor* norm=nullptr,float eps=0){
 validate_pquant_weight(w);auto scope=ws.scope();auto p=pquant_operands(x,w);auto a=allocate_a1s1_grouped_a8(ws,w.n,w.k,x.ne[1]);auto ds=pquant_domains(w.n);
 if(norm)quantize_a1s1_warp_a8<4,true,2><<<dim3((w.k/512+3)/4,x.ne[1],ds.count),128,0,stream>>>(p,a,ds,static_cast<const __hip_bfloat16*>(w.rotation_signs),static_cast<const __hip_bfloat16*>(norm->data),nullptr,eps);
 else quantize_a1s1_warp_a8<4><<<((w.k/512)*x.ne[1]*ds.count+3)/4,128,0,stream>>>(p,a,ds,static_cast<const __hip_bfloat16*>(w.rotation_signs));
 const auto bits=[&]<int B>(){
  if constexpr(B==4){
   if(x.ne[1]==1)a1s1_grouped_halfwarp<B,1,1><<<w.n/8,128,0,stream>>>(p,a,ds,out,ep,rows);
   else a1s1_grouped_halfwarp<B,2,2><<<w.n/8,128,0,stream>>>(p,a,ds,out,ep,rows);
  }else{
   if(x.ne[1]==1){
    const auto run=[&]<int K>(){a1s1_grouped_a8_gemv<B,1,2,2,Output,Epilogue,Rows,4,true,1,512,false,K><<<w.n/8,128,0,stream>>>(p,a,ds,out,ep,rows);};
    if(w.k==17408)run.template operator()<17408>();else if(w.k==6144)run.template operator()<6144>();else run.template operator()<5120>();
   }
   else a1s1_grouped_a8_gemv<B,2,2,2,Output,Epilogue,Rows,4,true><<<w.n/8,128,0,stream>>>(p,a,ds,out,ep,rows);
  }
 };
 if(channel_bits(w.qtype)==4)bits.template operator()<4>();else if(channel_bits(w.qtype)==5)bits.template operator()<5>();else bits.template operator()<6>();CUDA_CHECK(hipGetLastError());
}
}
