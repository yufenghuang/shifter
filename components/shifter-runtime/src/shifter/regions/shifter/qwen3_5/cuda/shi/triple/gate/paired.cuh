// SPDX-License-Identifier: Apache-2.0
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
 template<class S> static constexpr int kSharedBytes=S::kBlockTokens*(S::kBlockRows+8)*2;
 template<class S,bool Full,class Output> __device__ __forceinline__ void finish_tile(Output,unsigned char* scratch,float(&v)[S::kMmaTokens][S::kMmaRows][4],int rb,int tb,int,int tokens)const{
  const int tid=threadIdx.x-S::kProducerThreads,warp=tid/32,lane=tid&31;
  constexpr int stride=S::kBlockRows+8;
  auto* tile=reinterpret_cast<__nv_bfloat16*>(scratch);
#pragma unroll
  for(int mt=0;mt<S::kMmaTokens;++mt)
#pragma unroll
   for(int mr=0;mr<S::kMmaRows;++mr)
#pragma unroll
    for(int j=0;j<4;j+=2){
     const int t=(warp/S::kWarpsRows)*S::kWarpTokens+mt*16+(lane>>2)+(j>=2?8:0);
     const int r=(warp%S::kWarpsRows)*S::kWarpRows+mr*8+2*(lane&3);
     const int i=(mt*S::kMmaRows+mr)*4+j;
     *reinterpret_cast<__nv_bfloat162*>(tile+t*stride+r)=__floats2bfloat162_rn(gate[i]*v[mt][mr][j],gate[i+1]*v[mt][mr][j+1]);
    }
  asm volatile("bar.sync 1, %0;"::"r"(S::kConsumerThreads):"memory");
  for(int i=tid;i<S::kBlockTokens*(S::kBlockRows/8);i+=S::kConsumerThreads){
   const int t=i/(S::kBlockRows/8),r=(i%(S::kBlockRows/8))*8;
   if(tb+t<tokens)*reinterpret_cast<uint4*>(output+std::int64_t(tb+t)*rows+rb+r)=*reinterpret_cast<const uint4*>(tile+t*stride+r);
  }
 }
};

template<class S> __global__ __launch_bounds__(S::kThreads,1)
void paired_fold(const __grid_constant__ ShiTmaDescriptors gd,const __grid_constant__ ShiTmaDescriptors ud,const float* sa,const float* sw,bf* out,int t,int kc){
 float gate[S::kMmaTokens*S::kMmaRows*4];
 pq_double_fold_compute<S,RegisterGateFinish,LinearBf16Output,E0m3IdentityRows>(gd,1.f,RegisterGateFinish{gate},LinearBf16Output{out,NR},t,NR,NK+2*kc,0,sa,kc,NK,sw,nullptr,0);
 __syncthreads();
 pq_double_fold_compute<S,RegisterUpFinish,LinearBf16Output,E0m3IdentityRows>(ud,1.f,RegisterUpFinish{gate,out,NR},LinearBf16Output{out,NR},t,NR,NK+2*kc,0,sa+5*t,kc,NK,sw+4*NR,nullptr,0);
}
template<class S> void paired_launch(const unsigned char* a,const unsigned char* w,const unsigned char* wc,const float* sa,const float* sw,bf* out,int t,int kc,cudaStream_t stream,bool tiled){
 ShiTmaDescriptors ds[2]{};int kt=NK+2*kc;
 for(int d=0;d<2;d++){
 ds[d].tiled_base=tiled;
 ds[d].a_codes=make_tma_2d((void*)(a+std::int64_t(d)*t*kt/2),CU_TENSOR_MAP_DATA_TYPE_UINT8,kt/2,t,kt/2,64,S::kBlockTokens,CU_TENSOR_MAP_SWIZZLE_64B,"paired a");
 ds[d].b_codes=shi_weight_tma(w+std::int64_t(d)*NR*NK/2,NK,NR,S::kBlockRows,"paired w",tiled);
 ds[d].b_scales=make_tma_2d((void*)(wc+std::int64_t(d)*NR*kc),CU_TENSOR_MAP_DATA_TYPE_UINT8,kc,NR,kc,64,S::kBlockRows,CU_TENSOR_MAP_SWIZZLE_64B,"paired corrections");
 }
 constexpr int bytes=std::max(sizeof(E0m3TmaSharedStorage<S,E0m3IdentityRows,RegisterGateFinish>),sizeof(E0m3TmaSharedStorage<S,E0m3IdentityRows,RegisterUpFinish>));
 CUDA_CHECK(cudaFuncSetAttribute(paired_fold<S>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
 paired_fold<S><<<dim3(NR/S::kBlockRows,(t+S::kBlockTokens-1)/S::kBlockTokens),S::kThreads,bytes,stream>>>(ds[0],ds[1],sa,sw,out,t,kc);
}

template<int G> void paired_core(const unsigned char* a,const unsigned char* w,const unsigned char* wc,const float* sa,const float* sw,bf* out,int t,int kc,cudaStream_t stream,bool tiled){
#define RUN(T,R,ST) paired_launch<Sched<T,R,G,ST,128>>(a,w,wc,sa,sw,out,t,kc,stream,tiled)
if(t<=16){RUN(16,64,3);}else if(t<=32){RUN(32,64,3);}else if(t<=64){RUN(64,64,3);}else if(t<256){RUN(128,64,3);}else{RUN(256,64,4);}
#undef RUN
}
