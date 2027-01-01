#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include "shifter_quant/hip/convert.cuh"
// Balanced 3P numerical preparation from research/shi4_nvfp4_refit/selected_3p.cuh.
// Only the code representation (S4 two's complement) and shared storage change.
#include "shifter_quant/hip/hadamard.cuh"
namespace shifter_native::ops::detail::balanced_three {
using bf=__hip_bfloat16;
// Arithmetic and MMA schedule from the measured layer-31 SHI4-3P path.
static __device__ unsigned enc(int q){return unsigned(q)&15u;}
static __device__ int dec(unsigned q){return max(-7,(int(q&15)^8)-8);}
template<bool Max> __device__ float reduce(float v,float* sh){int lane=threadIdx.x&31,warp=threadIdx.x>>5;for(int d=16;d;d/=2){float a=__shfl_down_sync(0xffffffffu,v,d);v=Max?fmaxf(v,a):v+a;}if(!lane)sh[warp]=v;__syncthreads();if(!warp){v=lane<16?sh[lane]:0.f;for(int d=16;d;d/=2){float a=__shfl_down_sync(0xffffffffu,v,d);v=Max?fmaxf(v,a):v+a;}if(!lane)sh[0]=v;}__syncthreads();v=sh[0];__syncthreads();return v;}
// The large down projection's H512 buffer would otherwise consume over
// half the shared memory on SM86. Smaller widths keep the original schedule.
template<int K, bool Triple, bool StaticClip, bool GroupOwned = false>
inline constexpr bool compact_preparation = K == 17408 && Triple && (!StaticClip || GroupOwned);

template<int K, bool Triple = true, bool StaticClip = false, bool GroupOwned = false>
inline constexpr int preparation_shared_bytes = compact_preparation<K, Triple, StaticClip, GroupOwned>
    ? 2 * K + (StaticClip ? 7 : 12) * 16 * int(sizeof(float))
    : 3 * K + 16 * int(sizeof(float));

// Separate warp-total storage for each reduction allows the next reduction
// to start without a barrier protecting the previous readers.
template<bool Max>
__device__ __forceinline__ float reduce_warps(float value,float* totals) {
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    for(int d=16;d;d/=2) {
        const float other=__shfl_down_sync(0xffffffffu,value,d);
        value=Max?fmaxf(value,other):value+other;
    }
    if(lane==0)totals[warp]=value;
    __syncthreads();
    value=lane<16?totals[lane]:0.f;
    for(int d=16;d;d/=2) {
        const float other=__shfl_down_sync(0xffffffffu,value,d);
        value=Max?fmaxf(value,other):value+other;
    }
    return __shfl_sync(0xffffffffu,value,0);
}

__device__ __forceinline__ float fit_reciprocal(float scale) {
    // All scales are floored at 1e-30. Keep the reciprocal in the normal
    // range and send exceptional or extremely large scales to division.
    return scale<0x1p120f ? __frcp_rn(scale) : __int_as_float(0x7fc00000);
}

__device__ __forceinline__ int fit_code(float value,float scale,float inverse) {
    const float quotient=value*inverse;
    int code=__float2int_rn(quotient);
    // For |quotient| <= 16, rounding the reciprocal and the product can
    // differ from RN division by less than 4e-6. Use division wherever
    // that difference could affect the subsequent ties-to-even INT32 round.
    if (!(fabsf(quotient)<=16.f && fabsf(quotient-float(code))<0.49998f))
        code=__float2int_rn(value/scale);
    return max(-7,min(7,code));
}

// Match the XOR butterfly's FP32 association for eight lanes.
__device__ __forceinline__ float g8_sum(const float (&value)[8]) {
    return ((value[0] + value[1]) + (value[2] + value[3])) +
           ((value[4] + value[5]) + (value[6] + value[7]));
}

template<int K, bool MatchWarpRounding>
__device__ void group_owned_refit(const bf* rotated, const bf* ci, unsigned char* packed,
                                  float* sums, int* corrections, float base_scale) {
    constexpr int Groups = K / 8;
    constexpr int Local = (Groups + 511) / 512;
    const int thread = threadIdx.x;
    float local_sum[Local];
    int local_correction[Local];
#pragma unroll
    for (int i = 0; i < Local; ++i) {
        const int group = i * 512 + thread;
        if (group >= Groups) continue;
        const auto x = *reinterpret_cast<const uint4*>(rotated + group * 8);
        const auto scale = *reinterpret_cast<const uint4*>(ci + group * 8);
        const unsigned a[4] = {x.x, x.y, x.z, x.w}, b[4] = {scale.x, scale.y, scale.z, scale.w};
        float v[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto xv = common::bf16x2_bits_to_float2(a[j]);
            const auto sv = common::bf16x2_bits_to_float2(b[j]);
            v[j * 2] = (xv.x * sv.x) / base_scale;
            v[j * 2+1] = (xv.y * sv.y) / base_scale;
        }
        float best = INFINITY;
        int chosen_correction = 0, chosen_sum = 0;
        unsigned chosen_word = 0;
#pragma unroll
        for (int start = 0; start < 2; ++start) {
            float residual[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q = max(-7, min(7, __float2int_rn((v[j] - (start ? 7 : 0)) / 16.f)));
                residual[j] = v[j] - 16*q;
            }
            const int c0 = max(-7, min(7, __float2int_rn(g8_sum(residual) / 8.f)));
            unsigned word = 0;
            int total = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q = max(-7, min(7, __float2int_rn((v[j] - c0) / 16.f)));
                residual[j] = v[j] - 16*q;
                word |= enc(q) << (j * 4);
                total += q;
            }
            const int c1 = max(-7, min(7, __float2int_rn(g8_sum(residual) / 8.f)));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float error = residual[j] - c1;
                // The warp fit rounds the square before exchanging it between lanes.
                if constexpr (MatchWarpRounding)
                    residual[j] = __fmul_rn(error, error);
                else
                    residual[j] = error * error;
            }
            const float loss = g8_sum(residual);
            if (loss < best) {
                best = loss;
                chosen_word = word;
                chosen_sum = total;
                chosen_correction = c1;
            }
        }
        reinterpret_cast<unsigned*>(packed)[group] = chosen_word;
        local_sum[i] = chosen_sum * 16.f * base_scale;
        local_correction[i] = chosen_correction;
    }

    // The rotated array can alias the group-sum output in the wide K case.
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Local; ++i) {
        const int group = i * 512 + thread;
        if (group < Groups) {
            sums[group] = local_sum[i];
            corrections[group] = local_correction[i];
        }
    }
}
template<int K, bool Triple, bool StaticClip, bool GroupOwned>
__device__ void prepare_body(const bf*source,const bf*ci,unsigned char*a,float*scales,int t,int kc,const bf*signs,const bf*pre,float base_clip,float sum_clip,int columns){
 constexpr bool Reuse=compact_preparation<K,Triple,StaticClip,GroupOwned>;
 constexpr int MaxItems = K ? K / 512 : 64;
 const int k = K ? K : columns;
 const int items = k / 512;
 extern __shared__ __align__(16) unsigned char storage[];bf* rotated=reinterpret_cast<bf*>(storage);int warp=threadIdx.x/32,lane=threadIdx.x%32;
 for(int group=warp;group<items;group+=blockDim.x/32){int base=group*512;float v[16];signed_h512_warp<512>([&](int c){return __bfloat162float(source[long(blockIdx.x)*k+base+c])*__bfloat162float(pre[base+c]);},signs+base,v);
 #pragma unroll
 for(int i=0;i<16;++i)rotated[base+i*32+lane]=__float2bfloat16_rn(v[i]);}
 __syncthreads();const bf*rot=rotated;

 float* sh=reinterpret_cast<float*>(storage+2*k);float* sums=Reuse?reinterpret_cast<float*>(storage):sh+16;int* corr=reinterpret_cast<int*>(sums+k/8);int j=threadIdx.x,row=blockIdx.x,kt=Triple?k+2*kc:k;float z[MaxItems],peak=0;
 #pragma unroll
 for(int i=0;i<items;++i){z[i]=__bfloat162float(rot[j+i*512])*__bfloat162float(ci[j+i*512]);peak=fmaxf(peak,fabsf(z[i]));}
 // The first reduction's barrier completes all reads of rotated. The
 // large shape can then reuse those bytes for the compact G8 group outputs.
 peak=Reuse?reduce_warps<true>(peak,sh):reduce<true>(peak,sh);float best=INFINITY,S=StaticClip?fmaxf(peak*base_clip/7.f,1.e-30f):1.f;
 if constexpr(!StaticClip) for(int trial=0;trial<5;++trial){float s=fmaxf(peak*(.5f+.125f*trial)/7.f,1e-30f),loss=0;const float inverse=Reuse?fit_reciprocal(s):0.f;
 #pragma unroll
 for(int i=0;i<items;++i){int q=Reuse?fit_code(z[i],s,inverse):max(-7,min(7,__float2int_rn(z[i]/s)));float e=z[i]-q*s;loss+=e*e;}
 loss=Reuse?reduce_warps<false>(loss,sh+16*(1+trial)):reduce<false>(loss,sh);if(loss<best){best=loss;S=s;}}
 float total=0,bs=S/16.f;
 if constexpr (GroupOwned) {
     static_assert(Triple && K);
     group_owned_refit<K, StaticClip>(rot, ci, a + std::int64_t(row) * kt / 2, sums, corr, bs);
 } else {
 #pragma unroll
 for(int i=0;i<items;++i){int q=0,c=0;
 if constexpr(Triple){float v=z[i]/bs,be=INFINITY;
 #pragma unroll
 for(int start=0;start<2;++start){int q0=max(-7,min(7,__float2int_rn((v-(start?7:0))/16.f)));float residual=v-16*q0;
 #pragma unroll
 for(int d=1;d<8;d*=2)residual+=__shfl_xor_sync(0xffffffffu,residual,d);
 int c0=max(-7,min(7,__float2int_rn(residual/8.f)));int q1=max(-7,min(7,__float2int_rn((v-c0)/16.f)));residual=v-16*q1;
 #pragma unroll
 for(int d=1;d<8;d*=2)residual+=__shfl_xor_sync(0xffffffffu,residual,d);
 int c1=max(-7,min(7,__float2int_rn(residual/8.f)));float e=v-16*q1-c1,loss=e*e;
 #pragma unroll
 for(int d=1;d<8;d*=2)loss+=__shfl_xor_sync(0xffffffffu,loss,d);
 if(loss<be){be=loss;q=q1;c=c1;}}
 int sum=q;
 #pragma unroll
 for(int d=1;d<8;d*=2)sum+=__shfl_xor_sync(0xffffffffu,sum,d);
 if(!(j&7)){int g=(j+i*512)/8;sums[g]=sum*16.f*bs;corr[g]=c;}}
 else{q=max(-7,min(7,__float2int_rn(z[i]/S)));total+=q*S;}
 int other=__shfl_xor_sync(0xffffffffu,q,1);if(!(j&1))a[std::int64_t(row)*kt/2+(j+i*512)/2]=enc(q)|(enc(other)<<4);}
 }
 if constexpr(Triple){__syncthreads();float pk=0;for(int g=j;g<k/8;g+=512)pk=fmaxf(pk,fabsf(sums[g]));pk=Reuse?reduce_warps<true>(pk,sh+16*6):reduce<true>(pk,sh);float sg=StaticClip?fmaxf(pk*sum_clip/7.f,1.e-30f):1.f;best=INFINITY;
 if constexpr(!StaticClip) for(int trial=0;trial<5;++trial){float s=fmaxf(pk*(.5f+.125f*trial)/7.f,1e-30f),loss=0;const float inverse=Reuse?fit_reciprocal(s):0.f;for(int g=j;g<k/8;g+=512){int q=Reuse?fit_code(sums[g],s,inverse):max(-7,min(7,__float2int_rn(sums[g]/s)));float e=sums[g]-q*s;loss+=e*e;}loss=Reuse?reduce_warps<false>(loss,sh+16*(7+trial)):reduce<false>(loss,sh);if(loss<best){best=loss;sg=s;}}
 for(int g=j;g<kc;g+=512){int b=g<k/8?max(-7,min(7,__float2int_rn(sums[g]/sg))):0;int c=g<k/8?corr[g]:0;int nb=__shfl_xor_sync(0xffffffffu,b,1),nc=__shfl_xor_sync(0xffffffffu,c,1);if(!(g&1)){a[std::int64_t(row)*kt/2+(k+g)/2]=enc(b)|(enc(nb)<<4);a[std::int64_t(row)*kt/2+(k+kc+g)/2]=enc(c)|(enc(nc)<<4);}}
 if(!j){scales[row]=256.f*bs;scales[t+row]=sg;scales[2*t+row]=bs;}}
 else{total=reduce<false>(total,sh);if(!j){scales[row]=S;scales[3*t+row]=total;}}
}
template<int K, bool Triple, bool StaticClip = false, bool GroupOwned = false>
__global__ void prepare(const bf* x, const bf* ci, unsigned char* a, float* sa,
                        int t, int kc, const bf* signs, const bf* pre, float base_clip, float sum_clip, int columns) {
    prepare_body<K, Triple, StaticClip, GroupOwned>(x, ci, a, sa, t, kc, signs, pre, base_clip, sum_clip, columns);
}
static __device__ int main_code(const unsigned char*q,long index,int bits){long bit=index*bits;unsigned word=q[bit/8];if(bit%8+bits>8)word|=unsigned(q[bit/8+1])<<8;int sign=1<<(bits-1);return max(-7,(int((word>>(bit%8))&((1<<bits)-1))^sign)-sign);}
static __global__ void full_weight_sum(const unsigned char*q,const unsigned char*r,unsigned char*aux,int n,int k,int bits){int row=blockIdx.x,tid=threadIdx.x;extern __shared__ float sums[];__shared__ float sh[16];int groups=k/8;float peak=0;
 for(int g=tid;g<groups;g+=512){int v=0;for(int j=0;j<8;j++)v+=main_code(q,long(row)*k+g*8+j,bits);int correction=dec(r[long(row)*k/16+g/2]>>(4*(g&1)));float sum=16.f*v+8.f*correction;sums[g]=sum;peak=fmaxf(peak,fabsf(sum));}peak=reduce<true>(peak,sh);float best=INFINITY,scale=1;
 for(int trial=0;trial<5;trial++){float step=fmaxf(peak*(.5f+.125f*trial)/7.f,1e-30f),loss=0;for(int g=tid;g<groups;g+=512){float v=sums[g];int code=max(-7,min(7,__float2int_rn(v/step)));float d=v-code*step;loss+=d*d;}loss=reduce<false>(loss,sh);if(loss<best){best=loss;scale=step;}}
 for(int pair=tid;pair<groups/2;pair+=512){int lo=max(-7,min(7,__float2int_rn(sums[pair*2]/scale))),hi=max(-7,min(7,__float2int_rn(sums[pair*2+1]/scale)));aux[long(row)*k/16+pair]=(lo&15)|((hi&15)<<4);}if(!tid)reinterpret_cast<float*>(aux+long(n)*k/16)[row]=scale;}

}
