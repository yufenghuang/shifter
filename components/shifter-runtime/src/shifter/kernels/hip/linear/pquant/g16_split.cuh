#include "hip/hip_runtime.h"
#pragma once
#include "shifter/kernels/hip/linear/pquant/a8.cuh"
namespace shifter_native::ops::detail {
template<bool Compact,bool Paired,int BT,int BR=128,int BK=128,int Stages=2,int ChannelBits=0,int Split=1,class Output,class Epilogue>
__global__ __launch_bounds__((BT/8)*32,1) void pquant_g16_split_kernel(
    PquantOperands p,PquantA8Workspace a,PquantDomains domains,Output output,Epilogue epilogue,int* partial) {
    constexpr int Threads=BT/8*32,Branches=Paired?2:1;
    union alignas(16) Shared {
        struct {
            signed char xs[Stages][Branches][BT*BK],ws[Stages][BR*BK];
        } mma;
        unsigned char outlier_bytes[BT*(4+8*kPquantOutlierSlots)];
    };
    __shared__ Shared shared;
    auto& xs=shared.mma.xs;
    auto& ws=shared.mma.ws;
    const int tid=threadIdx.x,warp=tid/32,lane=tid%32;
    const int tb=blockIdx.y*BT,rb=blockIdx.x*(Paired?BR/2:BR);
    const auto parent_row=[&](int local){return Paired ? rb+local%(BR/2)+(local>=BR/2?p.rows/2:0) : rb+local;};
    const int tiles=p.k/BK/Split;
    const auto load=[&](int stage,int kt) {
        kt+=blockIdx.z*tiles;
#pragma unroll
        for(int branch=0;branch<Branches;++branch) {
            const int domain=domains.index(parent_row(branch*(BR/2)));
            for(int i=tid;i<BT*(BK/16);i+=Threads) {
                const int r=i/(BK/16),col=i%(BK/16)*16,token=tb+r;
                common::cp_async_zfill<16,Cache::cg>(
                    &xs[stage][branch][r*BK+pquant_s8_swizzle(r,col)],
                    a.codes+(std::int64_t(domain)*p.tokens+(token<p.tokens?token:0))*p.k+kt*BK+col,
                    token<p.tokens?16:0);
            }
        }
        if constexpr(Compact) {
            for(int i=tid;i<BR*(BK/8);i+=Threads) {
                const int r=i/(BK/8),col=i%(BK/8)*8;
                const auto idx=std::int64_t(parent_row(r))*p.k+kt*BK+col;
                const unsigned q=*reinterpret_cast<const unsigned*>(p.codes+idx/2);
                const unsigned m=p.high[idx/16];
                int r0=(m>>(((idx/4)&3)*2))&3,r1=(m>>((((idx/4)+1)&3)*2))&3;
                r0=(r0^2)-2;r1=(r1^2)-2;
                auto* dst=reinterpret_cast<unsigned*>(&ws[stage][r*BK+pquant_s8_swizzle(r,col)]);
                dst[0]=pquant_decode_s6_four(q&65535u,r0);dst[1]=pquant_decode_s6_four(q>>16,r1);
            }
        } else if constexpr(ChannelBits>0) {
            for(int i=tid;i<BR*(BK/16);i+=Threads){
                const int r=i/(BK/16),col=i%(BK/16)*16,row=parent_row(r),kcol=kt*BK+col;
                *reinterpret_cast<uint4*>(&ws[stage][r*BK+pquant_s8_swizzle(r,col)])=channel_g16_sixteen<ChannelBits>(p.codes,p.high,row,kcol,p.k);
            }
        } else {
            for(int i=tid;i<BR*(BK/16);i+=Threads) {
                const int r=i/(BK/16),col=i%(BK/16)*16;
                common::cp_async<16,Cache::cg>(&ws[stage][r*BK+pquant_s8_swizzle(r,col)],
                    p.codes+std::int64_t(parent_row(r))*p.k+kt*BK+col);
            }
        }
        common::cp_commit();
    };
#pragma unroll
    for(int stage=0;stage<Stages;++stage)load(stage,stage);
    int acc[BR/16][4]={};
    const int am=lane>>3,ar=(lane&7)+((am&1)<<3),ac=(am>>1)*16;
    const int xr=warp*8+(lane&7),xc=((lane>>3)&1)*16;
    for(int kt=0;kt<tiles;++kt) {
        const int stage=kt%Stages;
        if(kt+Stages<=tiles)common::cp_wait<Stages-1>();else common::cp_wait<0>();
        __syncthreads();
#pragma unroll
        for(int kk=0;kk<BK;kk+=32) {
            unsigned af[BR/16][4],bf[Branches][2];
#pragma unroll
            for(int mi=0;mi<BR/16;++mi) {
                const int r=mi*16+ar;
                common::ldmatrix_x4(af[mi][0],af[mi][1],af[mi][2],af[mi][3],
                    common::smem_addr(&ws[stage][r*BK+pquant_s8_swizzle(r,kk+ac)]));
            }
#pragma unroll
            for(int branch=0;branch<Branches;++branch)
                common::ldmatrix_x2(bf[branch][0],bf[branch][1],
                    common::smem_addr(&xs[stage][branch][xr*BK+pquant_s8_swizzle(xr,kk+xc)]));
#pragma unroll
            for(int mi=0;mi<BR/16;++mi) {
                const int b=Paired&&mi>=BR/32?1:0;
                common::mma_s8(acc[mi][0],acc[mi][1],acc[mi][2],acc[mi][3],
                    af[mi][0],af[mi][1],af[mi][2],af[mi][3],bf[b][0],bf[b][1]);
            }
        }
        __syncthreads();if(kt+Stages<tiles)load(stage,kt+Stages);
    }
    common::cp_wait<0>();__syncthreads();
    const int gid=lane>>2,lid=lane&3;
#pragma unroll
    for(int mi=0;mi<BR/16;++mi){
#pragma unroll
      for(int j=0;j<4;++j){const int local=mi*16+gid+(j>=2?8:0),row=parent_row(local),t=tb+warp*8+2*lid+(j&1);
        if(t<p.tokens)partial[(std::int64_t(blockIdx.z)*p.rows+row)*p.tokens+t]=acc[mi][j];
      }
    }
}

template<int Bits,int Lanes>
__device__ float pquant_g16_parallel_outlier(PquantOperands p,PquantA8Workspace a,int domain,int row,int t){
 float sum=0.f;const int lane=threadIdx.x%Lanes,at=domain*p.tokens+t;
 if(a.outliers.counts)for(int j=lane;j<a.outliers.counts[at];j+=Lanes){const int pos=at*kPquantOutlierSlots+j;sum=fmaf(float(channel_code(p.codes,p.high,row,a.outliers.columns[pos],p.k,Bits,true,true)),a.outliers.values[pos],sum);}
 const unsigned mask=__activemask();
#pragma unroll
 for(int d=Lanes/2;d;d/=2)sum+=__shfl_down_sync(mask,sum,d,Lanes);
 return sum;
}
template<int Bits,int Split,bool Paired,int Lanes,class Output,class Ep>
__global__ void pquant_g16_split_finish(PquantOperands p,PquantA8Workspace a,PquantDomains domains,const int* partial,Output out,Ep ep){
 const int i=(blockIdx.x*blockDim.x+threadIdx.x)/Lanes,rows=Paired?p.rows/2:p.rows,lane=threadIdx.x%Lanes;
 if(i>=rows*p.tokens)return;const int row=i/p.tokens,t=i%p.tokens;int g=0,u=0;
 if(!lane){
#pragma unroll
 for(int z=0;z<Split;++z){g+=partial[(std::int64_t(z)*p.rows+row)*p.tokens+t];if constexpr(Paired)u+=partial[(std::int64_t(z)*p.rows+row+p.rows/2)*p.tokens+t];}}
 const int d=domains.index(row);const float corr=pquant_g16_parallel_outlier<Bits,Lanes>(p,a,d,row,t);
 float ucorr=0.f;if constexpr(Paired)ucorr=pquant_g16_parallel_outlier<Bits,Lanes>(p,a,domains.index(row+p.rows/2),row+p.rows/2,t);
 if(lane)return;
 const float co=__bfloat162float(p.scales[std::int64_t(row/128)*(128+p.k)+row%128]);const float v=(float(g)*a.scales[d*p.tokens+t]+corr)*co;
 if constexpr(Paired){const int ur=row+p.rows/2,ud=domains.index(ur);const float uc=__bfloat162float(p.scales[std::int64_t(ur/128)*(128+p.k)+ur%128]);ep.apply_pair(out,row,t,v,(float(u)*a.scales[ud*p.tokens+t]+ucorr)*uc);}
 else {const float values[1]={v};linear_finish_row(out,ep,row,t,values,1);}
}
}
