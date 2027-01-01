#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace shifter_native::ops::detail::moe_cuda::groupwise_int {
template<int K, int Bits, int Rows, int RowStride, int Tokens, bool Append, bool G16,
         int Width = 32, class Matrix>
__device__ __forceinline__ void cached_expert_group(Matrix matrix, int row, const int* assignments,
                                                  PquantA8Workspace workspace, float (&value)[Tokens][Rows]) {
    static_assert(Width == 16 || Width == 32);
    const int lane=threadIdx.x&(Width-1);
    int accum[Tokens][Rows]{};
#pragma unroll 2
    for (int col=lane*8; col<K; col+=Width*8) {
        int2 x[Tokens];
#pragma unroll
        for (int i=0; i<Tokens; ++i)
            x[i]=*reinterpret_cast<const int2*>(workspace.codes+std::int64_t(assignments[i])*K+col);
#pragma unroll
        for (int r=0; r<Rows; ++r) {
            const auto w=matrix.eight(row+r*RowStride,col,K,Bits,Append,G16);
#pragma unroll
            for (int i=0; i<Tokens; ++i)
                accum[i][r]=__dp4a(int(w.x),x[i].x,__dp4a(int(w.y),x[i].y,accum[i][r]));
        }
    }
#pragma unroll
    for (int r=0; r<Rows; ++r) {
        const int output_row=row+r*RowStride;
#pragma unroll
        for (int i=0; i<Tokens; ++i) {
            if constexpr (Width == 32) {
                accum[i][r]=__reduce_add_sync(0xffffffffu,accum[i][r]);
            } else {
#pragma unroll
                for (int d=Width/2; d; d>>=1)
                    accum[i][r]+=__shfl_down_sync(0xffffffffu,accum[i][r],d,Width);
            }
            const int assignment=assignments[i], count=workspace.outliers.counts[assignment];
            const auto contribution = [&](int index) {
                if (index>=count) return 0.f;
                const int at=assignment*32+index;
                const int w=matrix.code(output_row,workspace.outliers.columns[at],K,Bits,Append,G16);
                return float(w)*workspace.outliers.values[at];
            };
            float sparse=contribution(lane);
            if (count>1) {
                // Both subwarps use the same assignment. Fold the upper
                // outliers first to match the 32-lane FP32 reduction tree.
                if constexpr (Width == 16) sparse+=contribution(lane+16);
                for (int d=Width/2; d; d>>=1)
                    sparse+=__shfl_down_sync(0xffffffffu,sparse,d,Width);
            }
            if (!lane) {
                const auto* co=matrix.scales+std::int64_t(output_row/128)*(128+K);
                value[i][r]=(float(accum[i][r])*workspace.scales[assignment]+sparse)*
                            __bfloat162float(co[output_row%128]);
            }
        }
    }
}


// Group consecutive routes within each expert in token/slot order. The
// leader owns all outputs for its group. A zero count marks follower CTAs.
__device__ inline void group_expert_assignments(const int* ids, int4* groups, int count) {
    using Shape = SwiGLUH2048I512E256K8;
    constexpr int Paths = Shape::top_k + 1;
    __shared__ int expert_keys[kGroupedExpertTokenLimit * Paths];
    const int index = threadIdx.x;
    if (index < count) {
        const int token = index / Paths;
        const int route = index % Paths;
        expert_keys[index] = route < Shape::top_k ? ids[token * Shape::top_k + route] : Shape::experts;
    }
    __syncthreads();
    if (index >= count) return;
    const int key = expert_keys[index];
    int preceding = 0;
    for (int i = 0; i < index; ++i) preceding += expert_keys[i] == key;
    if (preceding % 4 != 0) {
        groups[index] = {};
        return;
    }
    int peers[4] = {index,index,index,index};
    int live = 1;
    for (int i = index + 1; i < count && live < 4; ++i)
        if (expert_keys[i] == key) peers[live++] = i;
    groups[index] = make_int4(live,peers[1],peers[2],peers[3]);
}

template<int K, int Bits, int Rows, int Stride, bool Append, int Width = 32>
__device__ void cached_expert_outputs(ChannelMatrix matrix, int row, const int (&at)[4], int tokens,
                              PquantA8Workspace workspace, float (&values)[4][Rows]) {
    if (tokens == 1) {
        if constexpr (Width == 32) {
            channel_cached_dot_bits<K,Rows,Bits,Stride,32,Append,false,Append>(
                matrix,row,at[0],workspace,values[0]);
        } else {
            float single[1][Rows];
            cached_expert_group<K,Bits,Rows,Stride,1,Append,false,Width>(matrix,row,at,workspace,single);
#pragma unroll
            for (int j=0;j<Rows;++j) values[0][j]=single[0][j];
        }
    } else if (tokens == 2) {
        float pair[2][Rows];
        cached_expert_group<K,Bits,Rows,Stride,2,Append,false,Width>(matrix,row,at,workspace,pair);
#pragma unroll
        for (int i=0;i<2;++i)
#pragma unroll
            for (int j=0;j<Rows;++j) values[i][j]=pair[i][j];
    } else {
        cached_expert_group<K,Bits,Rows,Stride,4,Append,false,Width>(matrix,row,at,workspace,values);
    }
}

template<int Width = 32>
static __global__ __launch_bounds__(128,8)
void expert_group_gate_up(const int* ids, const int4* groups, ExpertMatrixDeviceView bank,
                       ChannelMatrix shared, PquantA8Workspace workspace, float* output) {
    using Shape = SwiGLUH2048I512E256K8;
    constexpr int K = Shape::hidden, I = Shape::intermediate;
    constexpr int Routed = Shape::top_k, Paths = Routed + 1, Quantized = Paths + 1;
    const int first = blockIdx.y;
    const auto group = groups[first];
    if (group.x == 0) return;
    const int count = group.x;
    const int row = blockIdx.x * (128 / Width) + threadIdx.x / Width;
    const int lane = threadIdx.x % Width;
    const int leaders[4]={first,group.y,group.z,group.w};
    const int token = first / Paths, path = first % Paths;
    const bool routed = path < Routed;
    const auto matrix = routed?channel_matrix(bank,ids[token*Routed+path]):shared;
    int at[4], other[4];
#pragma unroll
    for (int i=0;i<4;++i) {
        at[i]=(leaders[i] / Paths) * Quantized + leaders[i] % Paths;
        other[i]=(leaders[i] / Paths) * Quantized + Paths;
    }
    float gu[4][2]{};
    if (routed) {
        cached_expert_outputs<K,4,2,I,true,Width>(matrix,row,at,count,workspace,gu);
    } else {
        float g[4][1]{},u[4][1]{};
        cached_expert_outputs<K,8,1,1,false,Width>(matrix,row,at,count,workspace,g);
        cached_expert_outputs<K,8,1,1,false,Width>(matrix,row+I,other,count,workspace,u);
#pragma unroll
        for (int i=0;i<4;++i){gu[i][0]=g[i][0];gu[i][1]=u[i][0];}
    }
    if (!lane)
#pragma unroll
        for (int i=0;i<4;++i) if (i<count)
            output[std::int64_t(leaders[i])*I+row]=common::silu(gu[i][0])*gu[i][1];
}

template<int Bits,int Warps,int Width = 32>
__global__ __launch_bounds__(Warps*32,4)
void expert_group_down(const int* ids, const int4* groups, ExpertMatrixDeviceView bank,
                         ChannelMatrix shared, PquantA8Workspace workspace,
                         const float* coefficients,const float* beta,float* partial) {
    using Shape = SwiGLUH2048I512E256K8;
    constexpr int K = Shape::intermediate, N = Shape::hidden, Rows = Width/8;
    constexpr int Routed = Shape::top_k, Paths = Routed + 1;
    const int first=blockIdx.y;
    const auto group=groups[first];
    if (group.x == 0) return;
    const int count=group.x;
    const int at[4]={first,group.y,group.z,group.w};
    const int row=(blockIdx.x*Warps*(32/Width)+threadIdx.x/Width)*Rows;
    const int lane=threadIdx.x&(Width-1);
    const int token=first / Paths,path=first % Paths;
    const bool routed=path < Routed;
    const auto matrix=routed?channel_matrix(bank,ids[token*Routed+path]):shared;
    float down[4][Rows]{};
    if (routed) cached_expert_outputs<K,Bits,Rows,1,true,Width>(matrix,row,at,count,workspace,down);
    else cached_expert_outputs<K,8,Rows,1,false,Width>(matrix,row,at,count,workspace,down);
    if (!lane)
#pragma unroll
        for (int i=0;i<4;++i) if (i<count) {
            const int token=at[i] / Paths,path=at[i] % Paths;
            const float scale=routed?coefficients[token*Routed+path]:beta[token];
#pragma unroll
            for (int r=0;r<Rows;++r)
                partial[std::int64_t(at[i])*N+row+r]=down[i][r]*scale;
        }
}

template<class Output>
__global__ void expert_group_down_sum(const float* partial, Output output, MoeExecutionHints hints) {
    using Shape = SwiGLUH2048I512E256K8;
    constexpr int Paths = Shape::top_k + 1;
    const int token = blockIdx.y;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0;
#pragma unroll
    for (int path = 0; path < Paths; ++path)
        sum += partial[(std::int64_t(token) * Paths + path) * Shape::hidden + row];
    const auto index = std::int64_t(token) * Shape::hidden + row;
    output.store(index, output.initial(index) + sum + 0.0f);

    if (token == 0)
        for (std::size_t offset = std::size_t(row) * 128; offset < hints.read_ahead_bytes;
             offset += std::size_t(Shape::hidden) * 128)
            common::prefetch_l2(hints.read_ahead, hints.read_ahead_bytes, offset);
}

} // namespace shifter_native::ops::detail::moe_cuda::groupwise_int
