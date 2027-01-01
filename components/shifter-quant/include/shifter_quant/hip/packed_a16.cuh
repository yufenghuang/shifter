#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/hip/packed_projection_operands.cuh"
#include "shifter_quant/hip/channel_int.cuh"
#include "shifter_quant/hip/reduce.cuh"
#include "shifter_quant/hip/linear_epilogue.cuh"

namespace shifter_native::ops::detail {
struct PquantIdentityRows {
    static constexpr bool kPaired=false;
    __device__ int weight_row(int begin,int row,int) const { return begin+row; }
};
// The same rows from tiles (channel_code_offset). Kernels that ask pquant_tiled_rows take it; it must not reach the others.
struct PquantTiledRows : PquantIdentityRows { static constexpr bool kTiled=true; };
template<class Rows> inline constexpr bool pquant_tiled_rows=requires { requires Rows::kTiled; };

template<bool Compact, int Tokens, int ChannelBits=0, bool Append=false, bool G16=false, class Output, class Epilogue, class RowPolicy=PquantIdentityRows>
__global__ __launch_bounds__(256, 2) void pquant_a16_kernel(
    PquantOperands p, Output output, Epilogue epilogue, RowPolicy row_policy={}) {
    constexpr bool Paired=RowPolicy::kPaired;
    constexpr int StoredPerWarp=Paired ? 1 : 2;
    constexpr int StoredPerCta=8*StoredPerWarp;
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    const int begin=blockIdx.x*StoredPerCta+warp*StoredPerWarp;
    const int token0=blockIdx.y*Tokens;
    float accum[2][Tokens][4]={};
    // Native mainloop organization: two rows per warp, packed code loads,
    // independent FMA chains, then warp reduction and the owning fused epilogue.
    for(int phase=0;phase<p.k/(32*8);++phase) {
        const int col=phase*256+lane*8;
        float xv[Tokens][8];
#pragma unroll
        for(int t=0;t<Tokens;++t)
#pragma unroll
            for(int j=0;j<8;++j) {
                const int token=min(token0+t,p.tokens-1);
                xv[t][j]=Compact ? p.rotated[std::int64_t(token)*p.k+col+j]
                                 : __bfloat162float(p.x[std::int64_t(token)*p.k+col+j]);
            }
#pragma unroll
        for(int lr=0;lr<2;++lr) {
            const int row=row_policy.weight_row(begin,lr,p.rows);
            if(row>=p.rows) continue;
            const auto* scale=p.scales+std::int64_t(row/128)*(128+p.k);
            const auto* ci=scale+128+col;
            const auto base=std::int64_t(row)*p.k+col;
            unsigned words[2];
            unsigned ref=0;
            if constexpr(Compact) {
                words[0]=*reinterpret_cast<const unsigned*>(p.codes+base/2);
                ref=p.high[base/16];
            } else if constexpr(ChannelBits>0) {
                const auto pack=channel_eight(p.codes,p.high,row,col,p.k,ChannelBits,Append,G16);
                words[0]=pack.x;words[1]=pack.y;
            } else {
                const uint2 pack=*reinterpret_cast<const uint2*>(p.codes+base);
                words[0]=pack.x;words[1]=pack.y;
            }
#pragma unroll
            for(int j=0;j<8;++j) {
                int w;
                if constexpr(Compact) {
                    const int q=int((words[0]>>(4*j))&15); const int r=int((ref>>((col%16/4+j/4)*2))&3);
                    w=max(-32,min(31,4*((q^8)-8)+((r^2)-2)));
                } else w=int(static_cast<signed char>((words[j/4]>>(8*(j%4)))&255));
                const float channel=__bfloat162float(ci[j]);
#pragma unroll
                for(int t=0;t<Tokens;++t) {
                    const float a=__bfloat162float(__float2bfloat16_rn(xv[t][j]*channel));
                    accum[lr][t][j&3]=fmaf(float(w),a,accum[lr][t][j&3]);
                }
            }
        }
    }
    float totals[2][Tokens];
#pragma unroll
    for(int lr=0;lr<2;++lr)
#pragma unroll
        for(int t=0;t<Tokens;++t) {
            float value=0;
#pragma unroll
            for(int c=0;c<4;++c)value+=accum[lr][t][c];
            totals[lr][t]=common::warp_reduce_sum(value);
        }
    if(lane==0) {
        if constexpr(Paired) {
            const int gate=row_policy.weight_row(begin,0,p.rows),up=row_policy.weight_row(begin,1,p.rows);
            if(gate>=p.rows/2)return;
            const float cg=__bfloat162float(p.scales[std::int64_t(gate/128)*(128+p.k)+gate%128]);
            const float cu=__bfloat162float(p.scales[std::int64_t(up/128)*(128+p.k)+up%128]);
#pragma unroll
            for(int t=0;t<Tokens;++t)if(token0+t<p.tokens)
                epilogue.apply_pair(output,begin,token0+t,totals[0][t]*cg,totals[1][t]*cu);
        } else {
#pragma unroll
            for(int lr=0;lr<2;++lr) {
                const int row=row_policy.weight_row(begin,lr,p.rows);
                if(row>=p.rows)continue;
                const float co=__bfloat162float(p.scales[std::int64_t(row/128)*(128+p.k)+row%128]);
                float values[Tokens];
#pragma unroll
                for(int t=0;t<Tokens;++t)values[t]=totals[lr][t]*co;
                linear_finish_row(output,epilogue,row,token0,values,min(Tokens,p.tokens-token0));
            }
        }
    }
}

template<bool Compact,int Tokens,class Output,class Epilogue,class RowPolicy=PquantIdentityRows>
void launch_pquant_a16(PquantOperands p,Output out,Epilogue ep,hipStream_t stream,RowPolicy rows={}) {
    constexpr int TileRows=RowPolicy::kPaired ? 8 : 16;
    const int stored=RowPolicy::kPaired ? p.rows/2 : p.rows;
    pquant_a16_kernel<Compact,Tokens><<<dim3((stored+TileRows-1)/TileRows,(p.tokens+Tokens-1)/Tokens),256,0,stream>>>(p,out,ep,rows);
}
} // namespace shifter_native::ops::detail
