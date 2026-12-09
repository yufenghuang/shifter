// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/cuda/packed_projection_operands.cuh"
#include "shifter_quant/cuda/packed_activation_operands.h"
#include "shifter_quant/cuda/convert.cuh"
#include "shifter_quant/cuda/hadamard.cuh"
#include "shifter_quant/cuda/reduce.cuh"

namespace shifter_native::ops::detail {
namespace {
template<int K,bool Rotate>
struct OutlierShared {
    float sums[8],peaks[8],threshold,scale;
    int counts[8],total,slots;
    __nv_bfloat16 rotated[Rotate?K:1];
};
// Bounded ELL correction for token outliers; the dense product remains S8.
template<int K,bool GroupSums=false,bool Rotate=false,bool TriggerPdl=false>
__device__ __forceinline__ void quantize_a8_outliers_body(PquantOperands p,PquantA8Workspace a,PquantDomains domains,short* group_sums,const __nv_bfloat16* signs,int token,int d,const __nv_bfloat16* prepared_row=nullptr) {
#if SHQ_CUDA_ENABLE_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr(TriggerPdl) if(!threadIdx.x) cudaTriggerProgrammaticLaunchCompletion();
#endif
    extern __shared__ __align__(16) unsigned char outlier_shared[];
    auto& shared=*reinterpret_cast<OutlierShared<K,Rotate>*>(outlier_shared);
    auto& sums=shared.sums;auto& peaks=shared.peaks;
    auto& threshold=shared.threshold;auto& scale=shared.scale;
    auto& counts=shared.counts;auto& total=shared.total;auto& slots=shared.slots;
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    const int k=K?K:p.k;
    const int at=d*p.tokens+token;
    const auto* ci=p.scales+std::int64_t(domains.begin[d]/128)*(128+k)+128;
    auto* rotated=shared.rotated;
    if constexpr(Rotate){
        static_assert(K>0);
        for(int base=warp*512;base<K;base+=4096){
            float values[16];
            signed_h512_warp<512>([&](int c){return __bfloat162float(p.x[std::int64_t(token)*K+base+c]);},signs+base,values);
            #pragma unroll
            for(int j=0;j<16;++j)rotated[base+j*32+lane]=__float2bfloat16_rn(values[j]);
        }
        __syncthreads();
    }
    const auto* input=Rotate?rotated:(prepared_row?prepared_row:p.x+std::int64_t(token)*k);
    float cached[K?K/256:1];
    #pragma unroll
    for(int j=0;j<(K?K/256:0);++j){const int col=tid+j*256;cached[j]=__bfloat162float(input[col])*__bfloat162float(ci[col]);}
    const auto value=[&](int j){if constexpr(K)return cached[j];else {const int col=tid+j*256;return __bfloat162float(input[col])*__bfloat162float(ci[col]);}};
    constexpr bool check_peak = !GroupSums && (K == 2048 || K == 4096);
    float energy=0.f, maximum=0.f;
    #pragma unroll
    for(int j=0;j<(K?K/256:(k+255)/256);++j){
        const int col=tid+j*256;
        if(col>=k) continue;
        const float z=value(j);
        energy=fmaf(z,z,energy);
        if constexpr(check_peak) maximum=fmaxf(maximum,fabsf(z));
    }
    for(int off=16;off;off/=2){
        energy+=__shfl_down_sync(0xffffffffu,energy,off);
        if constexpr(check_peak) maximum=fmaxf(maximum,__shfl_down_sync(0xffffffffu,maximum,off));
    }
    if(!lane){
        sums[warp]=energy;
        if constexpr(check_peak) peaks[warp]=maximum;
    }
    __syncthreads();
    if(!tid){
        float sum=0;
        for(int i=0;i<8;++i) sum+=sums[i];
        threshold=sum>=0x1p-117f?6.f*sqrtf(sum/k):__int_as_float(0x7f800000);
        if constexpr(check_peak){
            float peak=0;
            for(int i=0;i<8;++i) peak=fmaxf(peak,peaks[i]);
            total=peak<=threshold?0:1;
            if(!total) scale=fmaxf(peak/127.f,1.e-30f);
        }
    }
    __syncthreads();
    // A peak below the protection threshold proves that the correction list is empty.
    if constexpr(check_peak){
        if(!total){
            const float inv=1.f/scale;
            #pragma unroll
            for(int j=0;j<K/256;++j){
                const int code=max(-127,min(127,__float2int_rn(value(j)*inv)));
                a.codes[std::int64_t(at)*K+tid+j*256]=static_cast<signed char>(code);
            }
            if(!tid){a.outliers.counts[at]=0;a.scales[at]=scale;}
            return;
        }
        // All warps must have consumed the predicate before the slow path reuses total.
        __syncthreads();
    }
    // Raising the threshold bounds the list without dropping any selected term.
    for(int iteration=0;iteration<32;++iteration) {
        int count=0;float peak=0.f;
        #pragma unroll
        for(int j=0;j<(K?K/256:(k+255)/256);++j){const int col=tid+j*256;if(col>=k)continue;float z=fabsf(value(j));if(z>threshold)++count;else peak=fmaxf(peak,z);}
        for(int off=16;off;off/=2){count+=__shfl_down_sync(0xffffffffu,count,off);peak=fmaxf(peak,__shfl_down_sync(0xffffffffu,peak,off));}
        if(!lane){counts[warp]=count;peaks[warp]=peak;}__syncthreads();
        if(!tid){total=0;float peak=0;for(int i=0;i<8;++i){total+=counts[i];peak=fmaxf(peak,peaks[i]);}scale=fmaxf(peak/127.f,1.e-30f);if(total>kPquantOutlierSlots)threshold*=2.f;slots=0;}
        __syncthreads();if(total<=kPquantOutlierSlots)break;
    }
    #pragma unroll
    for(int j=0;j<(K?K/256:(k+255)/256);++j){const int col=tid+j*256;if(col>=k)continue;const float z=value(j);const bool out=fabsf(z)>threshold;
        const int code=out?0:max(-127,min(127,__float2int_rn(z*(1.f/scale))));
        a.codes[std::int64_t(at)*k+col]=static_cast<signed char>(code);
        if constexpr(GroupSums){int sum=code;for(int off=8;off;off/=2)sum+=__shfl_down_sync(0xffffffffu,sum,off,16);if((lane&15)==0)group_sums[(std::int64_t(at)*k+col)/16]=static_cast<short>(sum);}
        if(out){int slot=atomicAdd(&slots,1);a.outliers.columns[at*kPquantOutlierSlots+slot]=col;a.outliers.values[at*kPquantOutlierSlots+slot]=z;}
    }
    __syncthreads();
    if constexpr(check_peak){
        if(slots<=1){
            if(!tid){a.outliers.counts[at]=slots;a.scales[at]=scale;}
            return;
        }
    }
    // The bounded list has at most one entry per lane. Sort it in registers
    // across one warp instead of serial insertion through global memory.
    if(slots<=kPquantOutlierSlots){
        if(warp==0){
            int col=lane<slots?a.outliers.columns[at*kPquantOutlierSlots+lane]:0x7fffffff;
            float val=lane<slots?a.outliers.values[at*kPquantOutlierSlots+lane]:0.f;
            #pragma unroll
            for(int width=2;width<=32;width*=2){
                #pragma unroll
                for(int stride=width/2;stride;stride/=2){
                    const int other_col=__shfl_xor_sync(0xffffffffu,col,stride);
                    const float other_val=__shfl_xor_sync(0xffffffffu,val,stride);
                    const bool lower=((lane&width)==0)==((lane&stride)==0);
                    if(lower?other_col<col:other_col>col){col=other_col;val=other_val;}
                }
            }
            if(lane<slots){a.outliers.columns[at*kPquantOutlierSlots+lane]=col;a.outliers.values[at*kPquantOutlierSlots+lane]=val;}
            if(!lane){a.outliers.counts[at]=slots;a.scales[at]=scale;}
        }
    }else{
    if(!tid){for(int i=1;i<slots;++i){int c=a.outliers.columns[at*kPquantOutlierSlots+i];float v=a.outliers.values[at*kPquantOutlierSlots+i];int j=i;while(j>0&&a.outliers.columns[at*kPquantOutlierSlots+j-1]>c){a.outliers.columns[at*kPquantOutlierSlots+j]=a.outliers.columns[at*kPquantOutlierSlots+j-1];a.outliers.values[at*kPquantOutlierSlots+j]=a.outliers.values[at*kPquantOutlierSlots+j-1];--j;}a.outliers.columns[at*kPquantOutlierSlots+j]=c;a.outliers.values[at*kPquantOutlierSlots+j]=v;}a.outliers.counts[at]=slots;a.scales[at]=scale;}
    }
}
template<int K,bool GroupSums=false,bool Rotate=false,bool TriggerPdl=false>
__global__ __launch_bounds__(256,2) void quantize_a8_outliers(PquantOperands p,PquantA8Workspace a,PquantDomains ds,short* sums,const __nv_bfloat16* signs=nullptr){quantize_a8_outliers_body<K,GroupSums,Rotate,TriggerPdl>(p,a,ds,sums,signs,blockIdx.x,blockIdx.y);}
__global__ __launch_bounds__(256,2) void quantize_a1s1_pair_kernel(PquantOperands pa,PquantOperands pb,PquantA8Workspace aa,PquantA8Workspace ab,PquantDomains da,PquantDomains db,const __nv_bfloat16* sa,const __nv_bfloat16* sb){
 if(blockIdx.y<unsigned(da.count))quantize_a8_outliers_body<5120,false,true>(pa,aa,da,nullptr,sa,blockIdx.x,blockIdx.y);
 else quantize_a8_outliers_body<5120,false,true>(pb,ab,db,nullptr,sb,blockIdx.x,blockIdx.y-da.count);
}
}
}
