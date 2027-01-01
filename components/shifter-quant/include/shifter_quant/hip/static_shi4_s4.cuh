#include "hip/hip_runtime.h"
#include "shifter_quant/hip/mma.cuh"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <array>
#include <cstddef>
namespace shifter_native::ops::detail::ampere_shi4 {
struct Scratch { float *rot,*scale,*result; unsigned char *codes; };
__global__ void rotate(const __hip_bfloat16* x,const __hip_bfloat16* signs,float* y,int k){
 __shared__ float shared[512];int j=threadIdx.x,c=blockIdx.x*512+j,t=blockIdx.y;
 float v=__bfloat162float(x[size_t(t)*k+c])*__bfloat162float(signs[c]);
 for(int d=1;d<32;d*=2){float other=__shfl_xor_sync(0xffffffff,v,d);v=(j&d)?other-v:v+other;}
 for(int d=32;d<512;d*=2){shared[j]=v;__syncthreads();float other=shared[j^d];v=(j&d)?other-v:v+other;__syncthreads();}
 y[size_t(t)*k+c]=v*0.04419417382415922f;
}
__device__ float peak(float v,float* shared){
 for(int d=16;d;d/=2)v=fmaxf(v,__shfl_down_sync(0xffffffff,v,d));
 int lane=threadIdx.x%32,warp=threadIdx.x/32;if(!lane)shared[warp]=v;__syncthreads();
 v=threadIdx.x<8?shared[threadIdx.x]:0;
 if(!warp){for(int d=16;d;d/=2)v=fmaxf(v,__shfl_down_sync(0xffffffff,v,d));if(!lane)shared[0]=v;}
 __syncthreads();v=shared[0];__syncthreads();return v;
}
__device__ int quant(float v,float s){return max(-7,min(7,__float2int_rn(__fdiv_rn(v,s))));}
__global__ void prepare(Scratch s,const __hip_bfloat16* panels,int n,int k,int t,float clip0,float clip1){
 __shared__ float shared[8];int token=blockIdx.x,d=blockIdx.y,j=threadIdx.x;
 const int nr=n/gridDim.y,kt=k+k/8;const auto* ci=panels+size_t(d*nr/128)*(128+k)+128;
 auto* a=s.codes+(size_t(d)*t+token)*kt/2;float maximum=0;
 for(int c=j;c<k;c+=256)maximum=fmaxf(maximum,fabsf(s.rot[size_t(token)*k+c]*__bfloat162float(ci[c])));
 float scale=fmaxf(peak(maximum,shared)*(d?clip1:clip0)/7.f,1.e-30f);
 for(int c=j*2;c<k;c+=512){int lo=quant(s.rot[size_t(token)*k+c]*__bfloat162float(ci[c]),scale);int hi=quant(s.rot[size_t(token)*k+c+1]*__bfloat162float(ci[c+1]),scale);a[c/2]=(lo&15)|((hi&15)<<4);}
 __syncthreads();maximum=0;
 for(int g=j;g<k/8;g+=256){int sum=0;for(int h=0;h<8;++h){int q=(a[g*4+h/2]>>((h&1)*4))&15;sum+=(q^8)-8;}maximum=fmaxf(maximum,fabsf(sum*scale));}
 float group_scale=fmaxf(peak(maximum,shared)/7.f,1.e-30f);
 for(int g=j*2;g<k/8;g+=512){unsigned packed=0;for(int i=0;i<2;++i){int sum=0;for(int h=0;h<8;++h){int q=(a[(g+i)*4+h/2]>>((h&1)*4))&15;sum+=(q^8)-8;}packed|=(quant(sum*scale,group_scale)&15)<<(i*4);}a[k/2+g/2]=packed;}
 if(!j){s.scale[(d*2)*t+token]=16*scale;s.scale[(d*2+1)*t+token]=group_scale;}
}
__device__ unsigned load8(const unsigned char* p,int row,int col,int stride,int limit){
 if(row>=limit)return 0;return *reinterpret_cast<const unsigned*>(p+size_t(row)*stride/2+col/2);
}
// One warp computes 16 tokens by 8 output rows. The baseline favors transparent
// layout and exact INT32 accumulation; Ampere tiling can be optimized separately.
__global__ void product(Scratch s,const unsigned char* weights,const unsigned char* correction,const __hip_bfloat16* panels,int n,int k,int t,int domains){
 int lane=threadIdx.x,group=lane/4,part=lane%4,rb=blockIdx.x*8,tb=blockIdx.y*16,d=rb/(n/domains),kt=k+k/8;
 auto* a=s.codes+size_t(d)*t*kt/2;int base[4]={},tail[4]={};
 for(int pass=0;pass<2;++pass){int width=pass?k/8:k;const auto* w=pass?correction:weights;int* acc=pass?tail:base;
  for(int col=0;col<width;col+=64){unsigned ar[4],br[2];
   for(int i=0;i<4;++i)ar[i]=load8(a,tb+group+(i%2)*8,(pass?k:0)+col+part*8+(i/2)*32,kt,t);
   for(int i=0;i<2;++i){ unsigned raw=load8(w,rb+group,col+part*8+i*32,width,n), value=0; for(int nibble=0;nibble<8;++nibble){unsigned q=(raw>>(4*nibble))&15;value|=(q==8?9:q)<<(4*nibble);} br[i]=value;}
   shifter_native::ops::common::mma_s4(acc[0],acc[1],acc[2],acc[3],ar[0],ar[1],ar[2],ar[3],br[0],br[1]);
  }
 }
 for(int i=0;i<4;++i){int token=tb+group+(i/2)*8,row=rb+part*2+i%2;if(token<t){float co=__bfloat162float(panels[size_t(row/128)*(128+k)+row%128]);s.result[size_t(token)*n+row]=(base[i]*s.scale[d*2*t+token]+tail[i]*s.scale[(d*2+1)*t+token])*co;}}
}
__global__ void finish(const float* result,__hip_bfloat16* output,int n,int t,int op){
 size_t i=size_t(blockIdx.x)*256+threadIdx.x;int width=op==2?n/2:n;if(i>=size_t(width)*t)return;
 float v=result[(i/width)*n+i%width];if(op==1)v+=__bfloat162float(output[i]);if(op==2)v=v/(1.f+expf(-v))*result[(i/width)*n+width+i%width];output[i]=__float2bfloat16_rn(v);
}

// Each buffer starts at the caller's normal scratch alignment. The packed
// weight planes and BF16 panels are borrowed for the duration of the launch.
inline std::array<std::size_t, 4> scratch_sizes(int n, int k, int tokens, int domains) {
    const int packed_columns = k + k / 8;
    return {std::size_t(tokens) * k * sizeof(float),
            std::size_t(domains) * tokens * 2 * sizeof(float),
            std::size_t(n) * tokens * sizeof(float),
            std::size_t(domains) * tokens * packed_columns / 2};
}

inline hipError_t launch(const __hip_bfloat16* input, const __hip_bfloat16* signs,
                          const unsigned char* base, const unsigned char* correction,
                          const __hip_bfloat16* panels, __hip_bfloat16* output, Scratch scratch,
                          int n, int k, int tokens, int domains, float clip0, float clip1,
                          int operation, hipStream_t stream) {
    rotate<<<dim3(k / 512, tokens), 512, 0, stream>>>(input, signs, scratch.rot, k);
    prepare<<<dim3(tokens, domains), 256, 0, stream>>>(scratch, panels, n, k, tokens, clip0, clip1);
    product<<<dim3(n / 8, (tokens + 15) / 16), 32, 0, stream>>>(
        scratch, base, correction, panels, n, k, tokens, domains);
    finish<<<(std::size_t(operation == 2 ? n / 2 : n) * tokens + 255) / 256, 256, 0, stream>>>(
        scratch.result, output, n, tokens, operation);
    return hipGetLastError();
}
}
