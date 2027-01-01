#include "hip/hip_runtime.h"
#pragma once

#include "shifter/recipes/types/hip/native/core/pdl.cuh"
#include <hip/hip_bf16.h>
#include <cstdint>

namespace shifter_native::ops::routed_h512 {
using Bf16 = __hip_bfloat16;
using I8 = std::int8_t;
inline constexpr int block = 512;
inline constexpr int fused_max_width = 8192;

// Prefer the smallest feature index for tied magnitudes, as a row-order scan would.
struct Outlier {
    float magnitude;
    int index;
};

__device__ inline Outlier earlier_outlier(Outlier a, Outlier b) {
    return (b.magnitude > a.magnitude || (b.magnitude == a.magnitude && b.index < a.index)) ? b : a;
}

__device__ inline Outlier warp_outlier(Outlier choice) {
    for (int offset = 16; offset; offset /= 2) {
        const Outlier other{__shfl_xor_sync(0xffffffff, choice.magnitude, offset),
                            __shfl_xor_sync(0xffffffff, choice.index, offset)};
        choice = earlier_outlier(choice, other);
    }
    return choice;
}

__device__ inline Outlier block_outlier(const float* values, int k, Outlier* peaks) {
    Outlier choice{0.f, k};
    for (int i = threadIdx.x; i < k; i += block)
        choice = earlier_outlier(choice, {fabsf(values[i]), i});
    choice = warp_outlier(choice);
    if (threadIdx.x % 32 == 0) peaks[threadIdx.x / 32] = choice;
    __syncthreads();
    if (threadIdx.x < 32) {
        const auto local = threadIdx.x < block / 32 ? peaks[threadIdx.x] : Outlier{0.f, k};
        choice = warp_outlier(local);
        if (threadIdx.x == 0) peaks[0] = choice;
    }
    __syncthreads();
    return peaks[0];
}

__device__ inline void quantize_row(float* input, I8* result, float* scale, int* indices, float* outliers,
                            int k, int protect, float* work) {
    const int j=threadIdx.x;
    const auto row=std::int64_t(blockIdx.x);
    float final_peak=-1.f;
    if(protect) {
        float square=0;
        for(int i=j;i<k;i+=block) square=fmaf(input[i],input[i],square);
        work[j]=square;
        __syncthreads();
        for(int s=block/2;s;s/=2) {
            if(j<s) work[j]+=work[j+s];
            __syncthreads();
        }
        const float threshold=6.f*sqrtf(work[0]/k);
        {
            __shared__ Outlier peaks[block / 32];
            for (int p = 0; p < protect; ++p) {
                const auto peak = block_outlier(input, k, peaks);
                if (peak.magnitude > threshold) {
                    if (j == 0) {
                        indices[row*protect+p] = peak.index;
                        outliers[row*protect+p] = input[peak.index];
                        input[peak.index] = 0.f;
                    }
                    __syncthreads();
                } else {
                    final_peak=peak.magnitude;
                    if (j + p < protect) {
                        indices[row*protect+p+j] = 0;
                        outliers[row*protect+p+j] = 0.f;
                    }
                    break;
                }
            }
        }
        __syncthreads();
    }
    if (final_peak < 0.f) {
        float peak=0;
        for(int i=j;i<k;i+=block) peak=fmaxf(peak,fabsf(input[i]));
        work[j]=peak;
        __syncthreads();
        for(int s=block/2;s;s/=2) {
            if(j<s) work[j]=fmaxf(work[j],work[j+s]);
            __syncthreads();
        }
        final_peak=work[0];
    }
    const float step=fmaxf(final_peak/127.f,1e-30f);
    if(j==0) scale[row]=step;
    for(int i=j;i<k;i+=block)
        result[row*k+i]=static_cast<I8>(max(-127,min(127,__float2int_rn(input[i]/step))));
}

static __global__ void quantize(float* rotated, I8* result, float* scale, int* indices, float* outliers,
                         int k, int protect) {
    __shared__ float work[block];
    quantize_row(rotated+std::int64_t(blockIdx.x)*k,result,scale,indices,outliers,k,protect,work);
}

__device__ inline void rotate_group(const Bf16* x, const I8* signs, int logical,
                                    int group, int lane, float (&v)[16]) {
    const int base=group*block;
    #pragma unroll
    for(int i=0;i<16;++i) {
        const int k=base+i*32+lane;
        v[i]=k<logical ? __bfloat162float(x[k])*signs[k] : 0.f;
    }
    #pragma unroll
    for(int stride=1;stride<32;stride*=2) {
        #pragma unroll
        for(int i=0;i<16;++i) {
            const float other=__shfl_xor_sync(0xffffffff,v[i],stride);
            v[i]=(lane&stride) ? other-v[i] : v[i]+other;
        }
    }
    #pragma unroll
    for(int stride=1;stride<16;stride*=2) {
        #pragma unroll
        for(int i=0;i<16;++i) if(!(i&stride)) {
            const float a=v[i],b=v[i+stride];
            v[i]=a+b;v[i+stride]=a-b;
        }
    }
    #pragma unroll
    for (int i=0;i<16;++i) v[i]*=0.04419417382415922f;
}

static __global__ void fused_rotation_quantize(const Bf16* x, const I8* signs, I8* result,
                                       float* scale, int* indices, float* outliers,
                                       int logical, int padded, int protect) {
    extern __shared__ float rotated[];
    __shared__ float reduce[block];
    const int warp=threadIdx.x/32,lane=threadIdx.x%32;
    x+=std::int64_t(blockIdx.x)*logical;
    for(int group=warp;group<padded/block;group+=block/32) {
        float v[16];
        rotate_group(x,signs,logical,group,lane,v);
        #pragma unroll
        for(int i=0;i<16;++i) rotated[group*block+i*32+lane]=v[i];
    }
    __syncthreads();
    quantize_row(rotated,result,scale,indices,outliers,padded,protect,reduce);
}

template<int Warps>
__global__ __launch_bounds__(Warps*32) void flat_warp_quantize(const Bf16* x, const I8* signs,
                                    I8* result, float* scale, int logical, int padded,
                                    bool overlap = false) {
    if (overlap && !threadIdx.x) shifter_native::pdl::trigger_dependents();
    const int group=threadIdx.x/32, lane=threadIdx.x%32;
    const auto row=std::int64_t(blockIdx.x);
    const bool active=group<padded/block;
    float v[16]{}, peak=0.f;
    x += row*logical;
    if (active) {
        rotate_group(x,signs,logical,group,lane,v);
        #pragma unroll
        for(int i=0;i<16;++i) {
            peak=fmaxf(peak,fabsf(v[i]));
        }
        for(int offset=16;offset;offset/=2)
            peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,offset));
    }
    __shared__ float maxima[Warps];
    if(lane==0) maxima[group]=peak;
    __syncthreads();
    peak=0.f;
    #pragma unroll
    for(int i=0;i<Warps;++i) peak=fmaxf(peak,maxima[i]);
    const float step=fmaxf(peak/127.f,1e-30f);
    if(threadIdx.x==0) scale[row]=step;
    if(active) {
        result+=row*padded+group*block+lane;
        #pragma unroll
        for(int i=0;i<16;++i)
            result[i*32]=static_cast<I8>(max(-127,min(127,__float2int_rn(v[i]/step))));
    }
}

} // namespace shifter_native::ops::routed_h512
