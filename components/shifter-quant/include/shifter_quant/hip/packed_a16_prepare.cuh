#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/hip/packed_projection_operands.cuh"
#include "shifter_quant/hip/packed_activation_operands.h"
#include "shifter_quant/hip/convert.cuh"
#include "shifter_quant/hip/hadamard.cuh"
#include "shifter_quant/hip/reduce.cuh"

namespace shifter_native::ops::detail {
namespace {
// Exchange axes once so each half warp completes the four cross-warp
// Hadamard stages in registers, in the original butterfly order.
__device__ __forceinline__ float hadamard_upper_stages(float value, float* exchange) {
    const int j = threadIdx.x;
    const int transposed = (j % 16) * 32 + j / 16;
    const int source = j ^ (j / 32);
    const int dest = transposed ^ (transposed / 32);
    exchange[source] = value;
    __syncthreads();
    value = exchange[dest];
#pragma unroll
    for (int stride = 1; stride < 16; stride *= 2) {
        const float partner = __shfl_xor_sync(0xffffffffu, value, stride, 16);
        value = (j & stride) ? partner - value : value + partner;
    }
    __syncthreads();
    exchange[dest] = value;
    __syncthreads();
    return exchange[source];
}
__global__ void rotate_prepare(PquantOperands p,PquantDomains domains,const __hip_bfloat16* signs,__hip_bfloat16* out) {
    __shared__ float exchange[512];
    const int j=threadIdx.x,col=blockIdx.x*512+j,token=blockIdx.y;
    float v=__bfloat162float(p.x[std::int64_t(token)*p.k+col])*__bfloat162float(signs[col]);
#pragma unroll
    for(int stride=1;stride<32;stride*=2) {
        const float partner=__shfl_xor_sync(0xffffffffu,v,stride);
        v=(j&stride)?partner-v:v+partner;
    }
    v = hadamard_upper_stages(v, exchange);
    v*=0.04419417382415922f;
    for(int d=0;d<domains.count;++d) {
        const auto* ci=p.scales+std::int64_t(domains.begin[d]/128)*(128+p.k)+128;
        out[(std::int64_t(d)*p.tokens+token)*p.k+col]=__float2bfloat16_rn(v*__bfloat162float(ci[col]));
    }
}
__device__ __forceinline__ void rotate_prepare_a1s1_body(PquantOperands p,PquantDomains domains,const __hip_bfloat16* signs,__hip_bfloat16* out) {
    __shared__ float exchange[512];
    const int j=threadIdx.x,col=blockIdx.x*512+j,token=blockIdx.y;
    float v=__bfloat162float(p.x[std::int64_t(token)*p.k+col])*__bfloat162float(signs[col]);
#pragma unroll
    for(int stride=1;stride<32;stride*=2) {
        const float partner=__shfl_xor_sync(0xffffffffu,v,stride);
        v=(j&stride)?partner-v:v+partner;
    }
    v = hadamard_upper_stages(v, exchange);
    v=__bfloat162float(__float2bfloat16_rn(v*0.04419417382415922f));
    for(int d=0;d<domains.count;++d) {
        const auto* ci=p.scales+std::int64_t(domains.begin[d]/128)*(128+p.k)+128;
        out[(std::int64_t(d)*p.tokens+token)*p.k+col]=__float2bfloat16_rn(v*__bfloat162float(ci[col]));
    }
}
__global__ void rotate_prepare_a1s1(PquantOperands p,PquantDomains domains,const __hip_bfloat16* signs,__hip_bfloat16* out){rotate_prepare_a1s1_body(p,domains,signs,out);}
__global__ void rotate_prepare_a1s1_pair(PquantOperands a,PquantOperands b,PquantDomains ad,PquantDomains bd,const __hip_bfloat16* as,const __hip_bfloat16* bs,__hip_bfloat16* ax,__hip_bfloat16* bx){
 if(blockIdx.z==0)rotate_prepare_a1s1_body(a,ad,as,ax);else rotate_prepare_a1s1_body(b,bd,bs,bx);
}

__global__ void prepare(PquantOperands p,PquantDomains domains,__hip_bfloat16* out) {
    const auto i=(std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x)*8;
    if(i>=std::int64_t(p.tokens)*p.k)return;
    const int domain=blockIdx.y,col=i%p.k;
    const auto* ci=p.scales+std::int64_t(domains.begin[domain]/128)*(128+p.k)+128;
    if(p.rotated){for(int j=0;j<8;++j)out[std::int64_t(domain)*p.tokens*p.k+i+j]=__float2bfloat16_rn(p.rotated[i+j]*__bfloat162float(ci[col+j]));return;}
    const auto x=*reinterpret_cast<const uint4*>(p.x+i),c=*reinterpret_cast<const uint4*>(ci+col);
    const unsigned xx[4]={x.x,x.y,x.z,x.w},cc[4]={c.x,c.y,c.z,c.w};unsigned result[4];
    #pragma unroll
    for(int j=0;j<4;++j){const auto a=common::bf16x2_bits_to_float2(xx[j]),b=common::bf16x2_bits_to_float2(cc[j]);const auto pair=__floats2bfloat162_rn(a.x*b.x,a.y*b.y);result[j]=*reinterpret_cast<const unsigned*>(&pair);}
    *reinterpret_cast<uint4*>(out+std::int64_t(domain)*p.tokens*p.k+i)=make_uint4(result[0],result[1],result[2],result[3]);
}


}
}
