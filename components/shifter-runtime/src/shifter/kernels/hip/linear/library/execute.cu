#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#include "shifter/native/hip_include/shifter_native/ops/activation_policy.h"
#include "shifter/kernels/hip/linear/library/state.h"
#include <hip/hip_bf16.h>
#include <stdexcept>
#include <algorithm>
namespace shifter_native::ops::library {
namespace {
__global__ void rotate_input(const __hip_bfloat16* input, __hip_bfloat16* output, int width) {
    extern __shared__ float values[];
    const auto offset = std::size_t(blockIdx.x) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        values[i] = __bfloat162float(input[offset+i]);
    for (int step = 1; step < width; step *= 2) {
        __syncthreads();
        for (int i = threadIdx.x; i < width/2; i += blockDim.x) {
            const int low = ((i / step)*2)*step + i%step;
            const auto a = values[low], b = values[low+step];
            values[low] = a+b;
            values[low+step] = a-b;
        }
    }
    __syncthreads();
    const float scale = rsqrtf(float(width));
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        output[offset+i] = __float2bfloat16_rn(values[i]*scale);
}
__global__ void finish(const float* y,__hip_bfloat16* out,int width,int start,int n,int tokens,int epilogue,float limit,int output_stride,int output_start){
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=size_t(width)*tokens)return;
    int row=i%width,t=i/width;float v=y[size_t(t)*n+start+row];
    if(epilogue==1)v+=__bfloat162float(out[size_t(t)*output_stride+output_start+row]);
    if(epilogue==2){float u=y[size_t(t)*n+n/2+row];if(limit>0){v=fminf(v,limit);u=fmaxf(-limit,fminf(u,limit));}v=v/(1.f+expf(-v))*u;}
    out[size_t(t)*output_stride+output_start+row]=__float2bfloat16_rn(v);
}
}
void execute(const Tensor& x,const Weight& w,std::span<const Tensor> outputs,LinearPolicy policy,hipStream_t stream,int epilogue,float clamp,int row_origin){
    validate(w);auto& p=*static_cast<Plan*>(w.library_plan);auto& owner=*p.owner;
    if(x.ne[1]<1||x.ne[1]>p.max_columns||x.ne[0]!=w.k||x.dtype!=DType::BF16||!x.is_contiguous()||x.device!=w.device||outputs.empty())throw std::invalid_argument("invalid generic projection input");
    if (p.bounded && policy != p.prepared_policy)
        throw std::invalid_argument("bounded generic projection activation policy changed");
    int total=0;for(const auto& out:outputs){if(out.dtype!=DType::BF16||out.device!=w.device||out.ne[1]!=x.ne[1]||!out.is_contiguous()||out.ne[2]!=1||out.ne[3]!=1)throw std::invalid_argument("invalid generic projection output");total+=out.ne[0];}
    if((row_origin<0?total!=(epilogue==2?w.n/2:w.n):(epilogue!=0||row_origin+w.n>total))||(epilogue==2&&outputs.size()!=1))throw std::invalid_argument("generic projection output row mismatch");
    const auto mode = select_projection_activation(
        policy, x.ne[1], p.a8 ? p.policy.a8_min_tokens : 0, p.a4 ? p.policy.a4_min_tokens : 0);
    const auto phase = mode == ProjectionActivation::A4 ? SHQ_ACTIVATION_A4 :
                       mode == ProjectionActivation::A8 ? SHQ_ACTIVATION_A8 : SHQ_ACTIVATION_A16;
    auto* result=static_cast<float*>(owner.output.span().data);
    const void* input = x.data;
    if (const int block = p.policy.reserved[0]) {
        auto* rotated = static_cast<__hip_bfloat16*>(owner.rotated_input.span().data);
        rotate_input<<<x.ne[1]*(p.k/block),256,block*sizeof(float),stream>>>(
            static_cast<const __hip_bfloat16*>(x.data), rotated, block);
        input = rotated;
    }
    auto status=quant_library::api().run(p.handle,phase,input,SHQ_BF16,x.ne[1],result,owner.scratch.span().data,owner.scratch.span().bytes,stream);
    if(status!=SHQ_OK)throw std::runtime_error("generic CUDA projection failed: "+std::to_string(int(status)));
    int start=0;for(const auto& out:outputs){
        int origin=row_origin<0?0:row_origin;
        int lo=std::max(start,origin),hi=std::min(start+out.ne[0],origin+(epilogue==2?w.n/2:w.n));
        if(hi>lo){auto count=size_t(hi-lo)*x.ne[1];finish<<<(count+255)/256,256,0,stream>>>(result,static_cast<__hip_bfloat16*>(out.data),hi-lo,lo-origin,w.n,x.ne[1],epilogue,clamp,out.ne[0],lo-start);}
        start+=out.ne[0];
    }
    auto error=hipPeekAtLastError();if(error!=hipSuccess)throw std::runtime_error(hipGetErrorString(error));
}
}
