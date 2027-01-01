#include "hip/hip_runtime.h"
#include "shifter/recipes/types/hip/native/core/pdl.cuh"
#include "shifter/kernels/hip/common/numeric/hadamard.cuh"
#include "shifter/kernels/hip/linear/pquant/a16.cuh"
#include "shifter/kernels/hip/linear/pquant/a8.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/kernels/hip/common/host/launch.h"
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#define SHQ_CUDA_ENABLE_PDL SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH
#include "shifter_quant/hip/packed_a8_protection.cuh"
#undef SHQ_CUDA_ENABLE_PDL
namespace shifter_native::ops::detail {
namespace { thread_local bool prepared_protection=false; }
void set_pquant_int8_outlier_protection(bool value){prepared_protection=value;}
bool pquant_int8_outlier_protection(){return prepared_protection;}

namespace {
// One warp per token for the rotated K=512 and K=2048 quantizers. The block-per-token kernel gives each H512 segment to
// one warp and then needs several barriers (seven when K=512, which has no peak shortcut), which makes it
// latency-bound: 1 ms for K=512 when it shares the GPU with the routed MoE kernels. Here lane L holds column 32c+L
// in z[c], which is where the block kernel's thread 32w+L keeps its elements c=w+8g (g=0..K/256-1), and every
// reduction keeps its order, so the outputs are bit-identical: the per-thread fma chain over g, the shfl_down tree
// of each of the eight warp partials, their sequential sum, the doubling of the outlier threshold and the column
// order of the outlier list. The block kernel's peak shortcut gives the same scale as the first pass of the loop.
template<int K>
__global__ __launch_bounds__(256) void quantize_a8_rotated_warp(PquantOperands p,PquantA8Workspace a,PquantDomains domains,const __hip_bfloat16* signs){
 constexpr int J=K/32,G=J/8,Segments=K/512;
 const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
 const int token=blockIdx.x*8+warp,d=blockIdx.y;
 __shared__ __align__(16) signed char rows[8][K];
 if(token>=p.tokens)return;
 const int at=d*p.tokens+token;
 const auto* ci=p.scales+std::int64_t(domains.begin[d]/128)*(128+K)+128;
 float z[J];
 #pragma unroll
 for(int segment=0;segment<Segments;++segment){
  float v[16];
  signed_h512_warp<512>([&](int c){return __bfloat162float(p.x[std::int64_t(token)*K+segment*512+c]);},signs+segment*512,v);
  #pragma unroll
  for(int i=0;i<16;++i){
   const int col=segment*512+i*32+lane;
   z[segment*16+i]=__bfloat162float(__float2bfloat16_rn(v[i]))*__bfloat162float(ci[col]);
  }
 }
 float energy[8];
 #pragma unroll
 for(int w=0;w<8;++w){
  float e=0.f;
  #pragma unroll
  for(int g=0;g<G;++g)e=fmaf(z[w+8*g],z[w+8*g],e);
  #pragma unroll
  for(int off=16;off;off/=2)e+=__shfl_down_sync(0xffffffffu,e,off);
  energy[w]=e;
 }
 float sum=0;
 #pragma unroll
 for(int w=0;w<8;++w)sum+=energy[w];
 float threshold=sum>=0x1p-117f?6.f*sqrtf(sum/K):__int_as_float(0x7f800000);
 threshold=__shfl_sync(0xffffffffu,threshold,0);
 float scale=1.e-30f;
 for(int iteration=0;iteration<32;++iteration){
  int count=0;float peak=0.f;
  #pragma unroll
  for(int c=0;c<J;++c){const float az=fabsf(z[c]);if(az>threshold)++count;else peak=fmaxf(peak,az);}
  #pragma unroll
  for(int off=16;off;off/=2){count+=__shfl_xor_sync(0xffffffffu,count,off);peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,off));}
  scale=fmaxf(peak/127.f,1.e-30f);
  if(count>kPquantOutlierSlots)threshold*=2.f;
  if(count<=kPquantOutlierSlots)break;
 }
 const float inverse=1.f/scale;
 int slots=0;
 #pragma unroll
 for(int c=0;c<J;++c){
  const bool out=fabsf(z[c])>threshold;
  const int code=out?0:max(-127,min(127,__float2int_rn(z[c]*inverse)));
  rows[warp][c*32+lane]=static_cast<signed char>(code);
  const unsigned mask=unsigned(__ballot(out));
  if(mask){
   if(out){
    const int slot=slots+__popc(mask&((1u<<lane)-1u));
    if(slot<kPquantOutlierSlots){a.outliers.columns[at*kPquantOutlierSlots+slot]=c*32+lane;a.outliers.values[at*kPquantOutlierSlots+slot]=z[c];}
   }
   slots+=__popc(mask);
  }
 }
 __syncwarp(0xffffffffu);
 #pragma unroll
 for(int i=0;i<K/512;++i)
  *reinterpret_cast<uint4*>(a.codes+std::int64_t(at)*K+(i*32+lane)*16)=*reinterpret_cast<const uint4*>(&rows[warp][(i*32+lane)*16]);
 if(!lane){a.outliers.counts[at]=slots;a.scales[at]=scale;}
}
}

void quantize_a1s1_pair(PquantOperands pa,PquantOperands pb,PquantA8Workspace aa,PquantA8Workspace ab,PquantDomains da,PquantDomains db,const __hip_bfloat16* sa,const __hip_bfloat16* sb,hipStream_t stream){
 const int bytes=common::prepare_shared<sizeof(OutlierShared<5120,true>),quantize_a1s1_pair_kernel,true>();
 quantize_a1s1_pair_kernel<<<dim3(pa.tokens,da.count+db.count),256,bytes,stream>>>(pa,pb,aa,ab,da,db,sa,sb);CUDA_CHECK(hipGetLastError());
}
void quantize_pquant_outliers(PquantOperands p,PquantA8Workspace a,PquantDomains domains,hipStream_t stream) {
 const auto launch=[&]<int K>(){constexpr auto fn=quantize_a8_outliers<K>;const int bytes=common::prepare_shared<sizeof(OutlierShared<K,false>),fn,true>();fn<<<dim3(p.tokens,domains.count),256,bytes,stream>>>(p,a,domains,nullptr,nullptr);};
 switch(p.k){case 5120:launch.template operator()<5120>();break;case 6144:launch.template operator()<6144>();break;case 17408:launch.template operator()<17408>();break;
 default:launch.template operator()<0>();}
 CUDA_CHECK(hipGetLastError());
}
void quantize_pquant_rotated_outliers(PquantOperands p,PquantA8Workspace a,PquantDomains domains,const __hip_bfloat16* signs,hipStream_t stream){
 if(p.k==512||p.k==2048){
  const dim3 grid((p.tokens+7)/8,domains.count);
  if(p.k==512)quantize_a8_rotated_warp<512><<<grid,256,0,stream>>>(p,a,domains,signs);
  else quantize_a8_rotated_warp<2048><<<grid,256,0,stream>>>(p,a,domains,signs);
  CUDA_CHECK(hipGetLastError());
  return;
 }
 const auto launch=[&]<int K>(){constexpr auto fn=quantize_a8_outliers<K,false,true>;const int bytes=common::prepare_shared<sizeof(OutlierShared<K,true>),fn,true>();fn<<<dim3(p.tokens,domains.count),256,bytes,stream>>>(p,a,domains,nullptr,signs);};
 switch(p.k){case 512:launch.template operator()<512>();break;case 2048:launch.template operator()<2048>();break;case 4096:launch.template operator()<4096>();break;case 5120:launch.template operator()<5120>();break;case 6144:launch.template operator()<6144>();break;case 17408:launch.template operator()<17408>();break;default:throw std::invalid_argument("unsupported fused H512 extent");}
 CUDA_CHECK(hipGetLastError());
}
void quantize_pquant_outliers_with_group_sums(PquantOperands p,PquantA8Workspace a,PquantDomains domains,short* sums,hipStream_t stream){
 const auto launch=[&]<int K>(){constexpr auto fn=quantize_a8_outliers<K,true>;const int bytes=common::prepare_shared<sizeof(OutlierShared<K,false>),fn,true>();fn<<<dim3(p.tokens,domains.count),256,bytes,stream>>>(p,a,domains,sums,nullptr);};
 if(p.k==5120)launch.template operator()<5120>();else launch.template operator()<0>();
 CUDA_CHECK(hipGetLastError());
}

}
