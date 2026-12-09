// SPDX-License-Identifier: Apache-2.0
#include "fold.cuh"
#include <cuda_bf16.h>
#include <cstdio>
using bf=__nv_bfloat16;
namespace shifter_native::ops::detail::shi_gate {
using namespace ::shifter_native::ops::detail;
#include "epilogues.cuh"
constexpr int NK=5120,NR=17408;
__device__ unsigned enc(int q){return abs(q)|(q<0?8:0);}
__device__ int dec(unsigned q){return (q&8)?-int(q&7):int(q&7);}
__global__ void rotate_input(const bf* x,const bf* signs,bf* out,int T){__shared__ float s[512];int j=threadIdx.x,b=blockIdx.x,t=blockIdx.y,d=blockIdx.z;float v=__bfloat162float(x[t*NK+b*512+j])*__bfloat162float(signs[d*NK+b*512+j]);for(int k=1;k<32;k*=2){float q=__shfl_xor_sync(-1,v,k);v=(j&k)?q-v:v+q;}for(int k=32;k<512;k*=2){s[j]=v;__syncthreads();float q=s[j^k];v=(j&k)?q-v:v+q;__syncthreads();}out[(d*T+t)*NK+b*512+j]=__float2bfloat16_rn(v*.04419417382415922f);}
template<bool Max> __device__ float reduce(float v,float* sh){int j=threadIdx.x,l=j&31,w=j/32;for(int d=16;d;d/=2){float q=__shfl_down_sync(-1,v,d);v=Max?fmaxf(v,q):v+q;}if(!l)sh[w]=v;__syncthreads();if(!w){v=l<16?sh[l]:0;for(int d=16;d;d/=2){float q=__shfl_down_sync(-1,v,d);v=Max?fmaxf(v,q):v+q;}if(!l)sh[0]=v;}__syncthreads();v=sh[0];__syncthreads();return v;}
template<int G> __global__ void prepare(const bf* rot,const bf* ci,unsigned char* packed,float* scales,float* dense,int T,int kc){
 __shared__ float sh[16],sums[NK/G];int j=threadIdx.x,t=blockIdx.x,d=blockIdx.y,dt=d*T+t,kt=NK+2*kc;float z[10],peak=0;int qb[10],cb[10];float best=INFINITY,bs=0;
 #pragma unroll
 for(int i=0;i<10;i++){int k=j+i*512;z[i]=__bfloat162float(rot[dt*NK+k])*__bfloat162float(ci[d*NK+k]);peak=fmaxf(peak,fabsf(z[i]));}
 peak=reduce<true>(peak,sh);
 for(int a=0;a<5;a++){float sc=fmaxf(peak*((.5f+.125f*a)/119.f),1e-30f),loss=0;int qc[10],cc[10];
 #pragma unroll
 for(int i=0;i<10;i++){float v=z[i]/sc,be=INFINITY;int bq=0,bc=0;
 #pragma unroll
 for(int c=-7;c<=7;c++){int q=max(-7,min(7,__float2int_rn((v-c)*(1.f/16))));float e=v-(16*q+c);e=e*e;
 #pragma unroll
 for(int shf=1;shf<G;shf*=2)e+=__shfl_xor_sync(-1,e,shf);
 if(e<be){be=e;bq=q;bc=c;}}
 qc[i]=bq;cc[i]=bc;if(!(j&(G-1)))loss+=be;}
 loss=reduce<false>(loss,sh)*sc*sc;if(loss<best){best=loss;bs=sc;
 #pragma unroll
 for(int i=0;i<10;i++){qb[i]=qc[i];cb[i]=cc[i];}}}
 #pragma unroll
 for(int i=0;i<10;i++){int k=j+i*512,q=qb[i],neighbor=__shfl_xor_sync(-1,q,1),sum=q;
 if(!(j&1))packed[std::int64_t(dt)*kt/2+k/2]=enc(q)|(enc(neighbor)<<4);
 dense[std::int64_t(dt)*kt+k]=q;
 #pragma unroll
 for(int s=1;s<G;s*=2)sum+=__shfl_xor_sync(-1,sum,s);
 if(!(j&(G-1))){int g=k/G;sums[g]=sum*(16*bs);dense[std::int64_t(dt)*kt+NK+kc+g]=cb[i];}}
 __syncthreads();peak=0;for(int g=j;g<NK/G;g+=512)peak=fmaxf(peak,fabsf(sums[g]));peak=reduce<true>(peak,sh);float cs=0;best=INFINITY;
 for(int a=0;a<5;a++){float sc=fmaxf(peak*((.5f+.125f*a)/7),1e-30f),loss=0;for(int g=j;g<NK/G;g+=512){int q=max(-7,min(7,__float2int_rn(sums[g]/sc)));float e=sums[g]-q*sc;loss+=e*e;}loss=reduce<false>(loss,sh);if(loss<best){best=loss;cs=sc;}}
 for(int g=j;g<kc;g+=512){int q=g<NK/G?max(-7,min(7,__float2int_rn(sums[g]/cs))):0;int c=g<NK/G?int(dense[std::int64_t(dt)*kt+NK+kc+g]):0;int nq=__shfl_xor_sync(-1,q,1),nc=__shfl_xor_sync(-1,c,1);if(!(g&1)){packed[std::int64_t(dt)*kt/2+(NK+g)/2]=enc(q)|(enc(nq)<<4);packed[std::int64_t(dt)*kt/2+(NK+kc+g)/2]=enc(c)|(enc(nc)<<4);}dense[std::int64_t(dt)*kt+NK+g]=q;dense[std::int64_t(dt)*kt+NK+kc+g]=c;}
 if(!j){scales[d*3*T+t]=256*bs;scales[d*3*T+T+t]=cs;scales[d*3*T+2*T+t]=bs;}
}
#include "parallel_prep.cuh"
#include "batched_prep.cuh"
#include "group_prep.cuh"
#include "sorted_candidate.cuh"
#include "hist_candidate.cuh"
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
#include "paired.cuh"
#include "dual.cuh"
template<int G,class F,class O> void dispatch(const unsigned char* a,const unsigned char* w,const unsigned char* wc,const float* sa,const float* sw,F f,O o,int tokens,int kc,int tile,int rows,int stages,int bk,cudaStream_t stream,bool tiled){
#define C(T,R,S) core<T,R,G,S,128>(a,w,wc,sa,sw,f,o,tokens,kc,stream,tiled)
if(tile==16){C(16,64,3);}else if(tile==32){C(32,64,3);}else if(tile==64){C(64,64,3);}else if(tile==256){C(256,128,3);}else if(rows==64){C(128,64,3);}else if(stages==2){C(128,128,2);}else{C(128,128,3);}
#undef C
}
extern "C" int shi_gate(const bf* x,const bf* signs,const bf* ci,const unsigned char* w,const unsigned char* wc,const float* sw,bf* rot,unsigned char* a,float* scales,float* dense,float* gate,bf* out,int tokens,int group,int tile,int rows,int stages,int bk,int stage,float* peak,float* losses,signed char* codes,int debug,int prep_threads,cudaStream_t stream,const bf* pre,float gate_base,float gate_sum,float up_base,float up_sum,bool tiled){
 try{int kc=((NK/group+bk-1)/bk)*bk,kt=NK+2*kc;
 if(!pre&&(stage==0||stage==1))rotate_input<<<dim3(10,tokens,1),512,0,stream>>>(x,signs,rot,tokens);
 if(stage==0||stage==2){
#define PREP(G,B) prepare_group_owned<G,B><<<dim3(tokens,2),B,0,stream>>>(rot,ci,a,scales,debug?dense:nullptr,tokens,kc,debug&2,pre!=nullptr,gate_base,gate_sum,up_base,up_sum)
 if(group==8){if(prep_threads==256){PREP(8,256);}else if(prep_threads==1024){PREP(8,1024);}else{PREP(8,512);}}
 else{if(prep_threads==256){PREP(16,256);}else if(prep_threads==1024){PREP(16,1024);}else{PREP(16,512);}}
#undef PREP
 }

 if((stage==0||stage==3)&&(tokens<=64||tokens>=256)){
#define PAIR(G) if(tokens>=512)dual_core<G>(a,w,wc,scales,sw,out,tokens,kc,stream,tiled);else paired_core<G>(a,w,wc,scales,sw,out,tokens,kc,stream,tiled)
if(group==8){PAIR(8);}else{PAIR(16);}
#undef PAIR
return cudaGetLastError();}

 if(stage==0||stage==3){for(int d=0;d<2;d++){
#define DISPATCH(G,F,O) dispatch<G>(a+std::int64_t(d)*tokens*kt/2,w+std::int64_t(d)*NR*NK/2,wc+std::int64_t(d)*NR*kc,scales+d*5*tokens,sw+d*4*NR,F,O,tokens,kc,tile,rows,stages,bk,stream,tiled)
 if(d==0){DoubleFloatFinish f{nullptr};DoubleFloatOutput o{gate,NR};if(group==8){DISPATCH(8,f,o);}else{DISPATCH(16,f,o);}}
 else{DoubleOutputFinish f{gate,out,NR,2,nullptr};LinearBf16Output o{out,NR};if(group==8){DISPATCH(8,f,o);}else{DISPATCH(16,f,o);}}
#undef DISPATCH
 }}return cudaGetLastError();}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return -1;}
}
}
