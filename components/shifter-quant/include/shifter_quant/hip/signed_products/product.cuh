#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
__device__ unsigned enc(int q) {
#if SHQ_CUDA_ENABLE_E0M3
    return unsigned(abs(q)) | (q < 0 ? 8u : 0u);
#else
    return unsigned(q) & 15;
#endif
}
template<bool Max> __device__ float reduce(float v,float* sh){int lane=threadIdx.x&31,warp=threadIdx.x>>5;for(int d=16;d;d/=2){float a=__shfl_down_sync(0xffffffffu,v,d);v=Max?fmaxf(v,a):v+a;}if(!lane)sh[warp]=v;__syncthreads();if(!warp){v=lane<16?sh[lane]:0.f;for(int d=16;d;d/=2){float a=__shfl_down_sync(0xffffffffu,v,d);v=Max?fmaxf(v,a):v+a;}if(!lane)sh[0]=v;}__syncthreads();v=sh[0];__syncthreads();return v;}
template<int K>
__device__ void signed_group_owned_refit(const bf* rotated, const bf* ci, unsigned char* packed,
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
                const int q = max(minimum_a4, min(7, __float2int_rn((v[j] - (start ? 7 : 0)) / 16.f)));
                residual[j] = v[j] - 16*q;
            }
            const int c0 = max(minimum_a4, min(7, __float2int_rn(balanced_three::g8_sum(residual) / 8.f)));
            unsigned word = 0;
            int total = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q = max(minimum_a4, min(7, __float2int_rn((v[j] - c0) / 16.f)));
                residual[j] = v[j] - 16*q;
                word |= enc(q) << (j * 4);
                total += q;
            }
            const int c1 = max(minimum_a4, min(7, __float2int_rn(balanced_three::g8_sum(residual) / 8.f)));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float error = residual[j] - c1;
                residual[j] = __fmul_rn(error, error);
            }
            const float loss = balanced_three::g8_sum(residual);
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
template<int K,bool Triple,bool StaticClip,bool Vectorized> __device__ void prepare_body(const bf*source,const bf*ci,unsigned char*a,float*scales,int t,int kc,const bf*signs,const bf*pre,float clip,int radix=0){
#if SHQ_CUDA_ENABLE_E0M3
 __shared__ bf rotated[K];
 __shared__ float sums[K/8];
 __shared__ int corr[K/8];
#else
 // All lanes load their rotated values into registers before the peak
 // reduction's block barrier. The grouped phase can then reuse this space.
 union PreparationStorage {
     bf rotated[K];
     struct { float sums[K/8]; int corr[K/8]; } groups;
 };
 __shared__ __align__(16) PreparationStorage temporary;
 auto* rotated = temporary.rotated;
 auto* sums = temporary.groups.sums;
 auto* corr = temporary.groups.corr;
#endif
 int warp=threadIdx.x/32,lane=threadIdx.x%32;
 for(int group=warp;group<K/512;group+=blockDim.x/32){int base=group*512;float v[16];signed_h512_warp<512>([&](int c){return __bfloat162float(source[long(blockIdx.x)*K+base+c])*__bfloat162float(pre[base+c]);},signs+base,v);
 #pragma unroll
 for(int i=0;i<16;++i)rotated[base+i*32+lane]=__float2bfloat16_rn(v[i]);}
 __syncthreads();const bf*rot=rotated;

 constexpr int Items=K/512;__shared__ float sh[32];int j=threadIdx.x,row=blockIdx.x,kt=Triple?K+2*kc:K;float z[Items],peak=0;
 #pragma unroll
 for(int i=0;i<Items;++i){z[i]=__bfloat162float(rot[j+i*512])*__bfloat162float(ci[j+i*512]);peak=fmaxf(peak,fabsf(z[i]));}
 if constexpr (Triple && StaticClip && Vectorized) peak=balanced_three::reduce_warps<true>(peak,sh);
 else peak=reduce<true>(peak,sh);
 float best=INFINITY,S=StaticClip?fmaxf(peak*clip/7.f,1.e-30f):1.f;
 if constexpr(!StaticClip) for(int trial=0;trial<5;++trial){float s=fmaxf(peak*(.5f+.125f*trial)/7.f,1e-30f),loss=0;
 #pragma unroll
 for(int i=0;i<Items;++i){int q=max(minimum_a4,min(7,__float2int_rn(z[i]/s)));float e=z[i]-q*s;loss+=e*e;}
 loss=reduce<false>(loss,sh);if(loss<best){best=loss;S=s;}}
 float total=0,bs=S/16.f;
 if constexpr (Triple && StaticClip && Vectorized) {
     signed_group_owned_refit<K>(rot, ci, a + std::int64_t(row) * kt / 2, sums, corr, bs);
 } else {
 #pragma unroll
 for(int i=0;i<Items;++i){int q=0,c=0;
 if constexpr(Triple){float v=z[i]/bs,be=INFINITY;
 #pragma unroll
 for(int start=0;start<2;++start){int q0=max(minimum_a4,min(7,__float2int_rn((v-(start?7:0))/16.f)));float residual=v-16*q0;
 #pragma unroll
 for(int d=1;d<8;d*=2)residual+=__shfl_xor_sync(0xffffffffu,residual,d);
 int c0=max(minimum_a4,min(7,__float2int_rn(residual/8.f)));int q1=max(minimum_a4,min(7,__float2int_rn((v-c0)/16.f)));residual=v-16*q1;
 #pragma unroll
 for(int d=1;d<8;d*=2)residual+=__shfl_xor_sync(0xffffffffu,residual,d);
 int c1=max(minimum_a4,min(7,__float2int_rn(residual/8.f)));float e=v-16*q1-c1,loss=e*e;
 #pragma unroll
 for(int d=1;d<8;d*=2)loss+=__shfl_xor_sync(0xffffffffu,loss,d);
 if(loss<be){be=loss;q=q1;c=c1;}}
 int sum=q;
 #pragma unroll
 for(int d=1;d<8;d*=2)sum+=__shfl_xor_sync(0xffffffffu,sum,d);
 if(!(j&7)){int g=(j+i*512)/8;sums[g]=sum*16.f*bs;corr[g]=c;}}
 else{q=max(minimum_a4,min(7,__float2int_rn(z[i]/S)));total+=q*S;}
 int other=__shfl_xor_sync(0xffffffffu,q,1);if(!(j&1))a[std::int64_t(row)*kt/2+(j+i*512)/2]=enc(q)|(enc(other)<<4);}
 }
 if constexpr(Triple){__syncthreads();float pk=0;for(int g=j;g<K/8;g+=512)pk=fmaxf(pk,fabsf(sums[g]));if constexpr (StaticClip && Vectorized) pk=balanced_three::reduce_warps<true>(pk,sh+16);
 else pk=reduce<true>(pk,sh);
 float sg=StaticClip?fmaxf(pk*.75f/7.f,1.e-30f):1.f;best=INFINITY;
 if constexpr(!StaticClip) for(int trial=0;trial<5;++trial){float s=fmaxf(pk*(.5f+.125f*trial)/7.f,1e-30f),loss=0;for(int g=j;g<K/8;g+=512){int q=max(minimum_a4,min(7,__float2int_rn(sums[g]/s)));float e=sums[g]-q*s;loss+=e*e;}loss=reduce<false>(loss,sh);if(loss<best){best=loss;sg=s;}}
 for(int g=j;g<kc;g+=512){int b=g<K/8?max(minimum_a4,min(7,__float2int_rn(sums[g]/sg))):0;int c=g<K/8?corr[g]:0;int nb=__shfl_xor_sync(0xffffffffu,b,1),nc=__shfl_xor_sync(0xffffffffu,c,1);if(!(g&1)){a[std::int64_t(row)*kt/2+(K+g)/2]=enc(b)|(enc(nb)<<4);a[std::int64_t(row)*kt/2+(K+kc+g)/2]=enc(c)|(enc(nc)<<4);}}
 if (!j) {
     const float main = 256.f * bs;
     scales[row] = radix ? __fmul_rn(main, radix / 16.f) / sg : main;
     scales[t + row] = radix ? sg / bs : sg;
     scales[2*t + row] = bs;
 }}
 else{total=reduce<false>(total,sh);if(!j){scales[row]=S;scales[3*t+row]=total;}}
}
template<int K,bool Triple,bool StaticClip=false,bool Vectorized=false>__global__ void prepare(const bf*x,const bf*ci,unsigned char*a,float*sa,int t,int kc,const bf*signs,const bf*pre,float clip,int radix=0){prepare_body<K,Triple,StaticClip,Vectorized>(x,ci,a,sa,t,kc,signs,pre,clip,radix);}
#if SHQ_CUDA_ENABLE_E0M3
struct Output {float*data;int stride,begin;bf*final=nullptr;int mode=0;__device__ void store(int row,int token,float value)const{data[std::int64_t(token)*stride+begin+row]=value;}};
struct Finish {const float*bias,*sum;bool affine;
 template<class S>static constexpr int kSharedBytes=0;
 template<class S,bool Full,class O>__device__ void finish_tile(O out,unsigned char*,float(&v)[S::kMmaTokens][S::kMmaRows][4],int rb,int tb,int,int tokens)const{
 int tid=threadIdx.x-S::kProducerThreads,warp=tid/32,lane=tid&31;
 #pragma unroll
 for(int mt=0;mt<S::kMmaTokens;++mt){
 #pragma unroll
 for(int mr=0;mr<S::kMmaRows;++mr){
 #pragma unroll
 for(int j=0;j<4;j+=2){int t=tb+(warp/S::kWarpsRows)*S::kWarpTokens+mt*16+(lane>>2)+(j>=2?8:0),r=rb+(warp%S::kWarpsRows)*S::kWarpRows+mr*8+2*(lane&3);
 if(t<tokens){float a=v[mt][mr][j],b=v[mt][mr][j+1];if(affine){a=fmaf(bias[r],sum[t],a);b=fmaf(bias[r+1],sum[t],b);}
 int row=out.begin+r,rows=out.stride;
 if(!out.final){if(out.mode==2){a=a/(1.f+expf(-a));b=b/(1.f+expf(-b));}*reinterpret_cast<float2*>(out.data+long(t)*rows+row)=make_float2(a,b);}
 else{if(out.mode==2){rows/=2;row-=rows;float2 gate=*reinterpret_cast<const float2*>(out.data+long(t)*out.stride+row);a=gate.x*a;b=gate.y*b;}else if(out.mode==1){float2 old=__bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(out.final+long(t)*rows+row));a+=old.x;b+=old.y;}*reinterpret_cast<__hip_bfloat162*>(out.final+long(t)*rows+row)=__floats2bfloat162_rn(a,b);}
 }}}}
 }
};

template<int K,int Terms,int T>struct ProductSchedule:E0m3TmaMmaSchedule<T,2,1>{static constexpr int kMainK=K,kCorrectionK=K/8,kCorrPad=(K/8+255)/256*256,kStaticK=K+(Terms-1)*kCorrPad;};
template<int K,int Terms,int T,class F,class O>void launch_product(unsigned char*a,unsigned char*codes,float*sa,float*sw,int n,int t,int kc,F finish,O out,hipStream_t stream){using S=ProductSchedule<K,Terms,T>;int kt=K+(Terms-1)*kc;E0m3TmaDescriptors desc{};
 desc.a_codes=make_tma_2d(a,CU_TENSOR_MAP_DATA_TYPE_UINT8,kt/2,t,kt/2,64,T,CU_TENSOR_MAP_SWIZZLE_64B,"packed product activation");
 desc.b_codes=make_tma_2d(codes,CU_TENSOR_MAP_DATA_TYPE_UINT8,K/2,n,K/2,64,S::kBlockRows,CU_TENSOR_MAP_SWIZZLE_64B,"packed product main",CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
 if constexpr (Terms > 1) desc.b_scales=make_tma_2d(codes+long(n)*K/2,CU_TENSOR_MAP_DATA_TYPE_UINT8,(Terms-1)*kc/2,n,(Terms-1)*kc/2,64,S::kBlockRows,CU_TENSOR_MAP_SWIZZLE_64B,"packed product corrections");
 constexpr auto fn=folded_g8_product_kernel<S,F,O,E0m3IdentityRows,Terms>;constexpr int bytes=sizeof(E0m3TmaSharedStorage<S,E0m3IdentityRows,F>);CUDA_CHECK(hipFuncSetAttribute(reinterpret_cast<const void*>(fn),hipFuncAttributeMaxDynamicSharedMemorySize,bytes));fn<<<dim3(n/S::kBlockRows,(t+T-1)/T),S::kThreads,bytes,stream>>>(desc,1.f,finish,out,t,n,kt,0,sa,kc,K,sw,nullptr,0);CUDA_CHECK(hipGetLastError());}
#endif
