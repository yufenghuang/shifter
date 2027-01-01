// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/cuda/packed_projection_operands.cuh"
#include "shifter_quant/cuda/packed_activation_operands.h"
#include "shifter_quant/cuda/convert.cuh"
#include "shifter_quant/cuda/hadamard.cuh"
#include "shifter_quant/cuda/reduce.cuh"

namespace shifter_native::ops::detail {
namespace {
// Adapt NInfer's register-resident pair quantizer: one read, block amax,
// one reciprocal, packed pair writes. Existing channel/H512 operands only.
template<int K,bool Refined,int Threads=256>
__global__ __launch_bounds__(Threads,2) void quantize_integer_pairs(PquantOperands p,PquantA8Workspace a,PquantDomains domains) {
    constexpr int Items=K/(Threads*2),Warps=Threads/32;
    __shared__ float maxima[Warps],token_scale;
    const int token=blockIdx.x,d=blockIdx.y,tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    const auto* ci=reinterpret_cast<const unsigned*>(p.scales+std::int64_t(domains.begin[d]/128)*(128+K)+128);
    const auto* bf=reinterpret_cast<const unsigned*>(p.x+std::int64_t(token)*K);
    const auto* rotated=reinterpret_cast<const float2*>(p.rotated?p.rotated+std::int64_t(token)*K:nullptr);
    float2 values[Items];float maximum=0.f;
#pragma unroll
    for(int item=0;item<Items;++item) {
        const int pair=tid+item*Threads;
        const float2 x=rotated?rotated[pair]:common::bf16x2_bits_to_float2(bf[pair]);
        const float2 c=common::bf16x2_bits_to_float2(ci[pair]);
        float2 z=make_float2(x.x*c.x,x.y*c.y);
        if constexpr(Refined) {
            const auto rounded=__floats2bfloat162_rn(z.x,z.y);
            z=__bfloat1622float2(rounded);
        }
        values[item]=z;maximum=fmaxf(maximum,fmaxf(fabsf(z.x),fabsf(z.y)));
    }
    maximum=common::warp_max(maximum);
    if(!lane)maxima[warp]=maximum;
    __syncthreads();
    if(!warp) {
        maximum=lane<Warps?maxima[lane]:0.f;maximum=common::warp_max(maximum);
        if(!lane)token_scale=fmaxf(maximum/127.f,1.e-30f);
    }
    __syncthreads();
    const float scale=token_scale,inverse=1.f/scale;
    auto* output=reinterpret_cast<unsigned short*>(a.codes+(std::int64_t(d)*p.tokens+token)*K);
    auto* residual=reinterpret_cast<unsigned short*>(Refined?a.residual+(std::int64_t(d)*p.tokens+token)*K:nullptr);
#pragma unroll
    for(int item=0;item<Items;++item) {
        const int pair=tid+item*Threads;
        const float2 z=make_float2(values[item].x*inverse,values[item].y*inverse);
        const int x=max(-127,min(127,__float2int_rn(z.x))),y=max(-127,min(127,__float2int_rn(z.y)));
        output[pair]=unsigned(x&255)|(unsigned(y&255)<<8);
        if constexpr(Refined) {
            const int l=max(-127,min(127,__float2int_rn((z.x-x)*128.f))),h=max(-127,min(127,__float2int_rn((z.y-y)*128.f)));
            residual[pair]=unsigned(l&255)|(unsigned(h&255)<<8);
        }
    }
    if(!tid)a.scales[d*p.tokens+token]=scale;
}
__global__ void quantize_a8_kernel(PquantOperands p,PquantA8Workspace a,PquantDomains domains) {
    __shared__ float warps[16];
    __shared__ float scale;
    const int domain=blockIdx.y,token=blockIdx.x,lane=threadIdx.x&31,warp=threadIdx.x>>5;
    const auto* ci=p.scales+std::int64_t(domains.begin[domain]/128)*(128+p.k)+128;
    float peak=0;
    for(int col=threadIdx.x;col<p.k;col+=512) {
        const float x=p.rotated ? p.rotated[std::int64_t(token)*p.k+col] : __bfloat162float(p.x[std::int64_t(token)*p.k+col]);
        const float z=x*__bfloat162float(ci[col]);
        peak=fmaxf(peak,fabsf(a.residual?__bfloat162float(__float2bfloat16_rn(z)):z));
    }
    for(int offset=16;offset;offset/=2)peak=fmaxf(peak,__shfl_down_sync(0xffffffffu,peak,offset));
    if(!lane)warps[warp]=peak;
    __syncthreads();
    if(!warp) {
        peak=lane<16?warps[lane]:0;
        for(int offset=16;offset;offset/=2)peak=fmaxf(peak,__shfl_down_sync(0xffffffffu,peak,offset));
        if(!lane) {scale=fmaxf(peak/127.f,1.e-30f);a.scales[domain*p.tokens+token]=scale;}
    }
    __syncthreads();
    for(int col=threadIdx.x;col<p.k;col+=512) {
        const float x=p.rotated ? p.rotated[std::int64_t(token)*p.k+col] : __bfloat162float(p.x[std::int64_t(token)*p.k+col]);
        const float z=x*__bfloat162float(ci[col]);
        const float normalized=(a.residual?__bfloat162float(__float2bfloat16_rn(z)):z)/scale;
        const int code=max(-127,min(127,__float2int_rn(normalized)));
        const auto index=(std::int64_t(domain)*p.tokens+token)*p.k+col;
        a.codes[index]=static_cast<signed char>(code);
        if(a.residual)a.residual[index]=static_cast<signed char>(max(-127,min(127,__float2int_rn((normalized-code)*128.f))));
    }
}
__global__ void rotate_h512(const __nv_bfloat16* x,const __nv_bfloat16* signs,float* out,int k) {
    __shared__ float exchange[512];
    const int j=threadIdx.x,col=blockIdx.x*512+j;
    float v=__bfloat162float(x[std::int64_t(blockIdx.y)*k+col])*__bfloat162float(signs[col]);
#pragma unroll
    for(int stride=1;stride<32;stride*=2) {
        const float partner=__shfl_xor_sync(0xffffffffu,v,stride);
        v=(j&stride)?partner-v:v+partner;
    }
#pragma unroll
    for(int stride=32;stride<512;stride*=2) {
        exchange[j]=v;__syncthreads();const float partner=exchange[j^stride];
        v=(j&stride)?partner-v:v+partner;__syncthreads();
    }
    out[std::int64_t(blockIdx.y)*k+col]=v*0.04419417382415922f;
}
__global__ void rotate_h512_bf16(const __nv_bfloat16* x,const __nv_bfloat16* signs,__nv_bfloat16* out,int k) {
    // Dependents start before this kernel's own wait: a projection behind the rotation loads its weights meanwhile, and waits for
    // the end of this kernel, which comes after the end of the one before.
#if SHQ_CUDA_ENABLE_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (!threadIdx.x) cudaTriggerProgrammaticLaunchCompletion();
    cudaGridDependencySynchronize();
#endif
    __shared__ float exchange[512];
    const int j=threadIdx.x,col=blockIdx.x*512+j;
    float v=__bfloat162float(x[std::int64_t(blockIdx.y)*k+col])*__bfloat162float(signs[col]);
    for(int stride=1;stride<32;stride*=2) {const float other=__shfl_xor_sync(0xffffffffu,v,stride);v=(j&stride)?other-v:v+other;}
    // The last four stages in one exchange: a thread repeats the additions its value goes through, in their order.
    exchange[j]=v;
    __syncthreads();
    float a[16];
    #pragma unroll
    for(int i=0;i<16;++i)a[i]=exchange[i*32+(j&31)];
    #pragma unroll
    for(int step=0;step<4;++step) {
        const bool minus=j&(32<<step);
        #pragma unroll
        for(int i=0;i<(8>>step);++i)a[i]=minus?a[2*i]-a[2*i+1]:a[2*i]+a[2*i+1];
    }
    v=a[0];
    out[std::int64_t(blockIdx.y)*k+col]=__float2bfloat16_rn(v*0.04419417382415922f);
}
__global__ void rotate_h512_warp_bf16(const __nv_bfloat16* x,const __nv_bfloat16* signs,__nv_bfloat16* out,int k,int tokens) {
 const int group=blockIdx.x*(blockDim.x/32)+(threadIdx.x>>5),groups=k/512;
 if(group>=tokens*groups)return;
 const int token=group/groups,base=(group%groups)*512,lane=threadIdx.x&31;
 float values[16];
 signed_h512_warp<512>([&](int c){return __bfloat162float(x[std::int64_t(token)*k+base+c]);},signs+base,values);
 #pragma unroll
 for(int i=0;i<16;++i)out[std::int64_t(token)*k+base+i*32+lane]=__float2bfloat16_rn(values[i]);
}
// One warp rotates one H512 block and keeps its rounded activation values
// until the shared token scale is known. The BF16 transform boundary and
// signed INT8 rounding match the separately dispatched operations.
__global__ void quantize_flat_h512_a8(PquantOperands p, PquantA8Workspace a,
                                      const __nv_bfloat16* signs, int input_width, bool overlap) {
#if SHQ_CUDA_ENABLE_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (overlap && !threadIdx.x) cudaTriggerProgrammaticLaunchCompletion();
#endif
    const int warps = blockDim.x / 32;
    const int lane = threadIdx.x % 32, group = threadIdx.x / 32;
    const int base = group * 512, token = blockIdx.x;
    float values[16], peak = 0.f;
    if (base < p.k) {
        signed_h512_warp<512>([&](int i) {
            const int column = base + i;
            return column < input_width ? __bfloat162float(p.x[std::int64_t(token) * input_width + column]) : 0.f;
        }, signs + base, values);
        const auto* ci = p.scales + 128 + base;
        #pragma unroll
        for (int i=0; i<16; ++i) {
            values[i] = __bfloat162float(__float2bfloat16_rn(values[i])) *
                        __bfloat162float(ci[i*32+lane]);
            peak = fmaxf(peak, fabsf(values[i]));
        }
    }
    for (int offset=16; offset; offset/=2)
        peak=fmaxf(peak,__shfl_down_sync(0xffffffff,peak,offset));
    __shared__ float peaks[32];
    if (!lane) peaks[group]=peak;
    __syncthreads();
    peak=lane<warps?peaks[lane]:0.f;
    for (int offset=16; offset; offset/=2)
        peak=fmaxf(peak,__shfl_down_sync(0xffffffff,peak,offset));
    const float scale=fmaxf(__shfl_sync(0xffffffff,peak,0)/127.f,1.e-30f);
    if (!threadIdx.x) a.scales[token]=scale;
    if (base<p.k) {
        #pragma unroll
        for (int i=0;i<16;++i)
            a.codes[std::int64_t(token)*p.k+base+i*32+lane]=static_cast<signed char>(
                max(-127,min(127,__float2int_rn(values[i]/scale))));
    }
}

}
}
