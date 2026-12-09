// SPDX-License-Identifier: Apache-2.0
#include "fold.cuh"
#include <cuda_bf16.h>
#include <cstdio>
using bf=__nv_bfloat16;
namespace shifter_native::ops::detail::shi_down {
using namespace ::shifter_native::ops::detail;
#include "epilogues.cuh"
constexpr int NK=17408,NR=5120;
__device__ unsigned enc(int q){return abs(q)|(q<0?8:0);}
__device__ int dec(unsigned q){return (q&8)?-int(q&7):int(q&7);}
#include "rotate_xor.cuh"
#include "batched_prep.cuh"
#include "group_fused_prep.cuh"
#include "packed_prep.cuh"
template<int T,int BR,int G,int Stages=3,int BK=128> struct Sched:E0m3TmaMmaSchedule<BK,Stages,T<=32?4:T==64?3:(T==128&&Stages==2?2:1)>{
 static constexpr int kMainK=NK,kCorrectionK=NK/G,kCorrPad=(kCorrectionK+BK-1)/BK*BK,kStaticK=NK+2*kCorrPad,kBlockTokens=T,kWarpsTokens=T<32?1:(T<128?T/32:4),kWarpTokens=T/kWarpsTokens,kMmaTokens=kWarpTokens/16,kConsumerWarps=kWarpsTokens*2,kConsumerThreads=kConsumerWarps*32,kProducerThreads=T==256?128:32,kThreads=kConsumerThreads+kProducerThreads,kBlockRows=BR,kWarpRows=BR/2,kMmaRows=kWarpRows/8;
};
template<int T,int BR,int G,int ST=3,int BK=128,class F,class O> void core(const unsigned char* a,const unsigned char* w,const unsigned char* wc,const float* sa,const float* sw,F finish,O output,int tokens,int kc,cudaStream_t stream,bool tiled){
 using S=Sched<T,BR,G,ST,BK>;ShiTmaDescriptors desc{};desc.tiled_base=tiled;int kt=NK+2*kc;
 desc.a_codes=make_tma_2d((void*)a,CU_TENSOR_MAP_DATA_TYPE_UINT8,kt/2,tokens,kt/2,64,T,CU_TENSOR_MAP_SWIZZLE_64B,"activation");
 desc.b_codes=shi_weight_tma(w,NK,NR,BR,"weight",tiled);
 desc.b_scales=make_tma_2d((void*)wc,CU_TENSOR_MAP_DATA_TYPE_UINT8,kc,NR,kc,64,BR,CU_TENSOR_MAP_SWIZZLE_64B,"correction");
 constexpr auto fn=pq_double_fold_kernel<S,F,O,E0m3IdentityRows>;constexpr int bytes=sizeof(E0m3TmaSharedStorage<S,E0m3IdentityRows,F>);CUDA_CHECK(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
 fn<<<dim3(NR/BR,(tokens+T-1)/T),S::kThreads,bytes,stream>>>(desc,1.f,finish,output,tokens,NR,kt,0,sa,kc,NK,sw,nullptr,0);
}
template<int G,class F,class O> void dispatch(const unsigned char* a,const unsigned char* w,const unsigned char* wc,const float* sa,const float* sw,F f,O o,int tokens,int kc,int tile,int rows,int stages,int bk,cudaStream_t stream,bool tiled){
#define C(T,R,S) core<T,R,G,S,128>(a,w,wc,sa,sw,f,o,tokens,kc,stream,tiled)
if(tile==16){C(16,32,3);}else if(tile==32){C(32,64,3);}else if(tile==64){C(64,64,3);}else if(tile==256){C(256,128,3);}else if(rows==64){C(128,64,3);}else if(stages==2){C(128,128,2);}else{C(128,128,3);}
#undef C
}
extern "C" int shi_down(const bf* x,const bf* signs,const bf* ci,const unsigned char* w,const unsigned char* wc,const float* sw,bf* rot,unsigned char* a,float* scales,float* dense,float* gate,bf* out,int tokens,int group,int tile,int rows,int stages,int bk,int stage,float* peak,float* losses,signed char* codes,int debug,int prep_threads,cudaStream_t stream,float base_clip,float sum_clip,bool prepared_rotation,bool tiled){
 try{int kc=((NK/group+bk-1)/bk)*bk,kt=NK+2*kc;
 if(!prepared_rotation&&(stage==1||((stage==0||stage==2)&&tokens<256)))rotate_input<<<dim3((NK/512+7)/8,tokens,1),256,0,stream>>>(x,signs,rot,tokens);
 if(stage==0||stage==2){
#define PREP(G,B) if(prepared_rotation||tokens<256)packed_prepare<G,B><<<dim3(tokens,1),B,0,stream>>>(rot,ci,a,scales,debug?dense:nullptr,tokens,kc,debug&2,base_clip,sum_clip);else group_prepare<G,B><<<dim3(tokens,1),B,0,stream>>>(x,ci,a,scales,debug?dense:nullptr,tokens,kc,signs,debug&2,base_clip,sum_clip)
 if(group==8){if(prep_threads==256){PREP(8,256);}else if(prep_threads==1024){PREP(8,1024);}else{PREP(8,512);}}
 else{if(prep_threads==256){PREP(16,256);}else if(prep_threads==1024){PREP(16,1024);}else{PREP(16,512);}}
#undef PREP
 }

 if(stage==0||stage==3){for(int d=0;d<1;d++){
#define DISPATCH(G,F,O) dispatch<G>(a+std::int64_t(d)*tokens*kt/2,w+std::int64_t(d)*NR*NK/2,wc+std::int64_t(d)*NR*kc,scales+d*5*tokens,sw+d*4*NR,F,O,tokens,kc,tile,rows,stages,bk,stream,tiled)
 DoubleOutputFinish f{nullptr,out,NR,1,nullptr};LinearBf16Output o{out,NR};if(group==8){DISPATCH(8,f,o);}else{DISPATCH(16,f,o);}
#undef DISPATCH
 }}return cudaGetLastError();}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return -1;}
}
}
