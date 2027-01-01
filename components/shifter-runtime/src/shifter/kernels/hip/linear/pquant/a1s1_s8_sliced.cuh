#pragma once
#include "shifter/kernels/hip/linear/pquant/verifier_schedule.h"
#include "shifter/kernels/hip/linear/pquant/a8.cuh"
#include "shifter_quant/hip/a1s1_s8_sliced.cuh"
namespace shifter_native::ops::detail {
inline constexpr int kA1s1S8TokenLimit=128;
template<class Output,class Epilogue,class Rows>
void launch_balanced_s8_sliced(PquantOperands p,PquantA8Workspace a,PquantDomains ds,Output out,Epilogue ep,Rows,hipStream_t stream){
 const auto run=[&]<int BT,int BR,int KW,bool Pipelined=false>(){
  constexpr int W=8,Stages=Pipelined?2:1;
  using Storage = SlicedS8Storage<8,BT,W,Stages,KW,BR,true,Pipelined>;
  constexpr auto fn=a1s1_s8_sliced<8,BT,W,Stages,KW,!Rows::kPaired,Output,Epilogue,BR,true,Pipelined>;
  const int shared=common::prepare_shared<sizeof(Storage),fn>();
  fn<<<dim3(p.rows/BR,(p.tokens+BT-1)/BT),W*32,shared,stream>>>(p,a,ds,out,ep,0);
 };
 if(p.tokens<=8) {
  // Deepen K for narrow token tiles when it fits exactly. The same packed
  // operands are reduced in INT32, regardless of the K tile depth.
  if (p.k % 1024 == 0)
   run.template operator()<8,16,128>();
  else
   run.template operator()<8,16,64>();
 } else if(p.tokens<=16)run.template operator()<16,16,64>();
 else if(p.k%256==0 && p.rows%32==0 && !SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH)
     run.template operator()<32,32,64,true>();
 else if(p.tokens<=24)run.template operator()<32,16,64>();
 else run.template operator()<32,32,128>();
 if constexpr(Rows::kPaired) {
  const auto grid=(std::int64_t(p.rows/2)*p.tokens+1023)/1024;
  pquant_s8_blas_finish<true,false,false,0,true><<<grid,256,0,stream>>>(p,a,ds,out,ep);
 }
}
struct S8GateOutput{float* data;int rows;__device__ void store(int r,int t,float v)const{data[std::int64_t(t)*rows+r]=v;}};
struct S8UpEpilogue{const float* gates;int rows;__device__ float apply(int r,int t,float v)const{return common::silu(gates[std::int64_t(t)*rows+r])*v;}};
template<int Bits,bool Direct,class Output,class Epilogue>
void launch_a1s1_s8_tile(PquantOperands p,PquantA8Workspace a,Output out,Epilogue ep,int row_offset,int count,hipStream_t stream,PquantDomains ds={0,{0,0,0,0}}){
 if(!ds.count)ds=pquant_domains(p.rows);
 // Wider output tiles reuse the activation stage across two row warps.
 // Keep the established small-token schedule; select the K depth by the
 // contraction/epilogue rather than introducing model-level dispatch policy.
 const auto run=[&]<int BT,int BR,int KW,bool Pipelined=false,int W=8,bool RegisterUnpack=false,bool Tiled=false>(){
  constexpr int Stages=Pipelined?2:1;
  using Storage = SlicedS8Storage<Bits,BT,W,Stages,KW,BR,false,Pipelined,RegisterUnpack>;
  constexpr auto fn=a1s1_s8_sliced<Bits,BT,W,Stages,KW,Direct,Output,Epilogue,BR,false,Pipelined,RegisterUnpack,Tiled>;
  const int shared=common::prepare_shared<sizeof(Storage),fn>();
  fn<<<dim3(count/BR,(p.tokens+BT-1)/BT),W*32,shared,stream>>>(p,a,ds,out,ep,row_offset);
 };
 if constexpr(Bits==8){run.template operator()<24,16,128>();return;}
 if constexpr (Bits == 4 || Bits == 5) {
  if (p.tokens == 32 && !p.high && verifier_schedule().wide_tiled) {
   run.template operator()<32,32,64,true,8,true,true>();
   return;
  }
  const bool preferred_shape = Bits == 4
      ? p.k == 5120 && (count == 4096 || count == 17408)
      : p.k == 6144 && count == 5120;
  if (p.tokens == 16 && p.high && preferred_shape && verifier_schedule().register_unpack) {
   run.template operator()<16,16,64,true,4,true>();
   return;
  }
 }
 if(p.tokens>32){
  if constexpr(std::is_same_v<Epilogue,LinearResidualAddEpilogue>){run.template operator()<64,32,128>();}
  else if constexpr(Bits==5&&std::is_same_v<Epilogue,LinearIdentityEpilogue>){run.template operator()<64,32,64>();}
  else if(p.tokens<=64){run.template operator()<64,32,128>();}
  else {run.template operator()<64,32,64>();}
 }else if(p.tokens<=8)run.template operator()<8,16,64>();
 else if(p.tokens<=16)run.template operator()<16,16,64>();
 else if(p.tokens<=24)run.template operator()<24,16,64>();
 else if constexpr(Bits<8) {
  if(count%32==0 && p.k%256==0 && !SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH)
      run.template operator()<32,32,64,true>();
  else run.template operator()<32,16,64>();
 }
}
template<int Bits,class Output,class Epilogue,class Rows>
void launch_a1s1_s8_sliced(PquantOperands p,PquantA8Workspace a,Output out,Epilogue ep,Rows,hipStream_t stream){
 if constexpr(Rows::kPaired){const int rows=p.rows/2;auto* gates=reinterpret_cast<float*>(a.accum);
  launch_a1s1_s8_tile<Bits,true>(p,a,S8GateOutput{gates,rows},LinearIdentityEpilogue{},0,rows,stream);
  launch_a1s1_s8_tile<Bits,true>(p,a,out,S8UpEpilogue{gates,rows},rows,rows,stream);
 }else launch_a1s1_s8_tile<Bits,true>(p,a,out,ep,0,p.rows,stream);
}
}
