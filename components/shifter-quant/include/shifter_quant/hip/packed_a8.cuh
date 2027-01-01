#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/hip/packed_projection_operands.cuh"
#include "shifter_quant/hip/packed_activation_operands.h"
#include "shifter_quant/hip/channel_int.cuh"
#include "shifter_quant/hip/convert.cuh"
#include "shifter_quant/hip/a8_outliers.cuh"
#include "shifter_quant/hip/balanced_tile.cuh"
#include "shifter_quant/hip/packed_channel.cuh"
#include "shifter_quant/hip/linear_epilogue.cuh"
#include "shifter_quant/hip/mma.cuh"
#include "shifter_quant/hip/pipeline.cuh"

namespace shifter_native::ops::detail {
__device__ __forceinline__ unsigned pquant_decode_s6_four(unsigned p,int r) {
    // Exact packed signed INT4/G4-INT2 assembly, including lower-end clamp.
    const unsigned rr=unsigned(static_cast<unsigned char>(r))*0x01010101u;
    const unsigned a=__vadd4(0x0c080400u,rr),b=__vadd4(0x1c181410u,rr);
    unsigned c=__vadd4(0xece8e4e0u,rr),d=__vadd4(0xfcf8f4f0u,rr);
    if(r<0)c=(c&0xffffff00u)|0xe0u;
    const unsigned sel=p&0x7777u,pos=__byte_perm(a,b,sel),neg=__byte_perm(c,d,sel);
    const unsigned signs=((p&8u)<<4)|((p&128u)<<8)|((p&2048u)<<12)|((p&32768u)<<16);
    const unsigned mask=__vsub4(0u,signs>>7);
    return (pos&~mask)|(neg&mask);
}
__device__ __forceinline__ unsigned pquant_refine_interleaved(unsigned v,unsigned r) {
    const unsigned rb=(((r&3)^2)*0x00000101u)|((((r>>2)&3)^2)*0x01010000u);
    unsigned u=((v^0x08080808u)<<2)|rb;
    u=__vmaxu4(u,0x02020202u);
    return (u+0x5e5e5e5eu)^0x80808080u;
}
// Compact DP4A decode, adapted from resident_a8_gemv.cu. Two native
// projection rows per warp; paired gate/up retain independent input scales and
// apply the native fused epilogue before the only BF16 output rounding.
template<bool Compact,bool Paired,bool Refined,int ChannelBits=0,bool Append=false,bool G16=false,bool JoinPdl=false,bool PackedShi=false,class Output,class Epilogue,class RowPolicy,bool PackedChannel=false>
__global__ __launch_bounds__(256,2) void pquant_a8_gemv_kernel(
    PquantOperands p,PquantA8Workspace a,PquantDomains domains,Output output,
    Epilogue epilogue,RowPolicy rows) {
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    constexpr int LocalRows=Paired||!Compact?2:1;
    const int begin=(blockIdx.x*(blockDim.x/32)+warp)*(Paired?1:LocalRows);
    // Channel domains have 128-row-aligned boundaries. Adjacent nonpaired
    // rows share activation codes, including the low activation digit.
    const int first_domain=domains.index(rows.weight_row(begin,0,p.rows));
    if constexpr(JoinPdl){
      #pragma unroll
      for(int lr=0;lr<LocalRows;++lr){const int row=rows.weight_row(begin,lr,p.rows);const auto bytes=std::int64_t(p.k)*ChannelBits/8;
       (void)row;(void)bytes;  // no L2 prefetch instruction on gfx12
      }
#if SHQ_CUDA_ENABLE_PDL && defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 900
      cudaGridDependencySynchronize();
#endif
    }
    int accum[2]={},second[2]={},low[2]={},low_second[2]={};
#pragma unroll 2
    for(int chunk=lane;chunk<p.k/8;chunk+=32) {
#pragma unroll
        for(int lr=0;lr<LocalRows;++lr) {
            const int row=rows.weight_row(begin,lr,p.rows),domain=Paired?domains.index(row):first_domain;
            const auto* activation=a.codes+std::int64_t(domain)*p.k;
            const auto idx=std::int64_t(row)*p.k+chunk*8;
            if constexpr(Compact) {
            const unsigned q=*reinterpret_cast<const unsigned*>(p.codes+idx/2);
            const unsigned rr=(p.high[idx/16]>>((chunk&1)*4))&15;
            const unsigned w0=pquant_refine_interleaved(q&0x0f0f0f0fu,rr);
            const unsigned w1=pquant_refine_interleaved((q>>4)&0x0f0f0f0fu,rr);
            const auto* x=reinterpret_cast<const unsigned*>(activation+chunk*8);
            const unsigned aa=x[0],bb=x[1];
            const unsigned even=__byte_perm(aa,bb,0x6420);
            const unsigned odd=__byte_perm(aa,bb,0x7531);
            accum[lr]=__dp4a(int(w0),int(even),accum[lr]);
            second[lr]=__dp4a(int(w1),int(odd),second[lr]);
            } else {
                const auto* w=reinterpret_cast<const int*>(p.codes+idx);
                const auto* x=reinterpret_cast<const int*>(activation+chunk*8);
                if constexpr(PackedShi) {
                    const auto index = p.balanced_tiled ? BalancedTile::index(row, chunk*8, p.k) : idx;
                    const unsigned q=*reinterpret_cast<const unsigned*>(p.codes+index/2);
                    const int raw=(p.high[index/16]>>((chunk&1)*4))&15;
                    const int correction=(raw^8)-8;
                    accum[lr]=__dp4a(int(shi4_decode_four(q&65535u,correction)),x[0],accum[lr]);
                    second[lr]=__dp4a(int(shi4_decode_four(q>>16,correction)),x[1],second[lr]);
                } else if constexpr(PackedChannel) {
                    const auto* table = reinterpret_cast<const unsigned*>(p.high);
                    const auto lo = packed_channel_four(p.codes, table, p.k, row, chunk*8, p.balanced_tiled);
                    const auto hi = packed_channel_four(p.codes, table, p.k, row, chunk*8+4, p.balanced_tiled);
                    accum[lr]=__dp4a(int(lo),x[0],accum[lr]);
                    second[lr]=__dp4a(int(hi),x[1],second[lr]);
                } else if constexpr(ChannelBits>0) {
                    const auto decoded=channel_eight(p.codes,p.high,row,chunk*8,p.k,ChannelBits,Append,G16);
                    accum[lr]=__dp4a(int(decoded.x),x[0],accum[lr]);
                    second[lr]=__dp4a(int(decoded.y),x[1],second[lr]);
                } else {
                    accum[lr]=__dp4a(w[0],x[0],accum[lr]);
                    second[lr]=__dp4a(w[1],x[1],second[lr]);
                }
                if constexpr(Refined) {
                    const auto* l=reinterpret_cast<const int*>(a.residual+std::int64_t(domain)*p.k+chunk*8);
                    low[lr]=__dp4a(w[0],l[0],low[lr]);low_second[lr]=__dp4a(w[1],l[1],low_second[lr]);
                }
            }
        }
    }
#pragma unroll
    for(int lr=0;lr<LocalRows;++lr) {
        accum[lr]+=second[lr];if constexpr(Refined)low[lr]+=low_second[lr];
        for(int d=16;d;d>>=1) {accum[lr]+=__shfl_down_sync(0xffffffffu,accum[lr],d);if constexpr(Refined)low[lr]+=__shfl_down_sync(0xffffffffu,low[lr],d);}
    }
    float sparse[2]={};
    if constexpr(!Compact){
        if(a.outliers.counts){
#pragma unroll
            for(int lr=0;lr<LocalRows;++lr){
                const int row=rows.weight_row(begin,lr,p.rows),domain=domains.index(row);
                if(lane<a.outliers.counts[domain]){
                    const int pos=domain*kPquantOutlierSlots+lane,col=a.outliers.columns[pos];
                    const int code=ChannelBits>0?channel_code(p.codes,p.high,row,col,p.k,ChannelBits,Append,G16):reinterpret_cast<const signed char*>(p.codes)[std::int64_t(row)*p.k+col];
                    sparse[lr]=float(code)*a.outliers.values[pos];
                }
                for(int d=16;d;d>>=1)sparse[lr]+=__shfl_down_sync(0xffffffffu,sparse[lr],d);
            }
        }
    }
    if(!lane) {
        float value[2];
#pragma unroll
        for(int lr=0;lr<LocalRows;++lr) {
            const int row=rows.weight_row(begin,lr,p.rows);
            const float co=__bfloat162float(*pquant_output_scales<PackedShi>(p,row));
            value[lr]=((float(accum[lr])+(Refined?float(low[lr])*(1.f/128.f):0.f))*a.scales[domains.index(row)]+sparse[lr])*co;
        }
        if constexpr(Paired)epilogue.apply_pair(output,begin,0,value[0],value[1]);
        else {
#pragma unroll
            for(int lr=0;lr<LocalRows;++lr) {const float v[1]={value[lr]};linear_finish_row(output,epilogue,begin+lr,0,v,1);}
        }
    }
}

__device__ __forceinline__ int pquant_s8_swizzle(int row,int col) {return col^((row&3)<<4);}

template<bool Paired,int BT,int BR,int BK,int Stages>
union alignas(16) PquantA8MmaShared {
    struct { signed char xs[Stages][Paired?2:1][BT*BK],ws[Stages][BR*BK]; } mma;
    unsigned char outlier_bytes[(Paired?2:1)*BT*(4+8*kPquantOutlierSlots)];
};

template<bool Compact,bool Paired,int BT,int BR=128,int BK=128,int Stages=2,int ChannelBits=0,class Output,class Epilogue,bool PackedShi=false,bool PackedChannel=false>
__global__ __launch_bounds__((BT/8)*32,1) void pquant_a8_mma_kernel(
    PquantOperands p,PquantA8Workspace a,PquantDomains domains,Output output,Epilogue epilogue) {
    constexpr int Threads=BT/8*32,Branches=Paired?2:1;
    extern __shared__ __align__(16) unsigned char shared_raw[];
    auto& shared=*reinterpret_cast<PquantA8MmaShared<Paired,BT,BR,BK,Stages>*>(shared_raw);
    auto& xs=shared.mma.xs;
    auto& ws=shared.mma.ws;
    const int tid=threadIdx.x,warp=tid/32,lane=tid%32;
    const int tb=blockIdx.y*BT,rb=blockIdx.x*(Paired?BR/2:BR);
    const auto parent_row=[&](int local){return Paired ? rb+local%(BR/2)+(local>=BR/2?p.rows/2:0) : rb+local;};
    const auto load=[&](int stage,int kt) {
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
        } else if constexpr(PackedShi) {
            // Reconstruct exactly in the consumer tile; never materialize N*K
            // INT8 weights in global memory. Works with the shared S8 MMA path.
            for(int i=tid;i<BR*(BK/8);i+=Threads) {
                const int r=i/(BK/8),col=i%(BK/8)*8;
                const int row = parent_row(r), column = kt*BK+col;
                const auto idx = p.balanced_tiled ? BalancedTile::index(row, column, p.k)
                                                  : std::int64_t(row)*p.k+column;
                const unsigned q=*reinterpret_cast<const unsigned*>(p.codes+idx/2);
                const int raw=(p.high[idx/16]>>(((idx/8)&1)*4))&15;
                const int correction=(raw^8)-8;
                auto* dst=reinterpret_cast<unsigned*>(&ws[stage][r*BK+pquant_s8_swizzle(r,col)]);
                dst[0]=shi4_decode_four(q&65535u,correction);
                dst[1]=shi4_decode_four(q>>16,correction);
            }
        } else if constexpr(PackedChannel) {
            const auto* table = reinterpret_cast<const unsigned*>(p.high);
            for (int i=tid;i<BR*(BK/4);i+=Threads) {
                const int r=i/(BK/4),col=i%(BK/4)*4;
                auto* dst=reinterpret_cast<unsigned*>(&ws[stage][r*BK+pquant_s8_swizzle(r,col)]);
                *dst=packed_channel_four(p.codes,table,p.k,parent_row(r),kt*BK+col,p.balanced_tiled);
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
    for(int kt=0;kt<p.k/BK;++kt) {
        const int stage=kt%Stages;
        if(kt+Stages<=p.k/BK)common::cp_wait<Stages-1>();else common::cp_wait<0>();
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
        __syncthreads();if(kt+Stages<p.k/BK)load(stage,kt+Stages);
    }
    common::cp_wait<0>();__syncthreads();
    // All MMA reads have completed at the barrier above. Reuse that storage
    // for the token correction lists instead of rereading them for each row.
    PquantOutlierTile outlier_tile{},up_tile{};
    if constexpr(!Compact) {
        if(a.outliers.counts)
            outlier_tile=pquant_stage_outliers<BT,Threads>(
                p,a,shared.outlier_bytes,tb,domains.index(rb),tid);
        if constexpr(Paired)if(a.outliers.counts)up_tile=pquant_stage_outliers<BT,Threads>(p,a,shared.outlier_bytes+BT*(4+8*kPquantOutlierSlots),tb,domains.index(rb+p.rows/2),tid);
    }
    const int gid=lane>>2,lid=lane&3;
    if constexpr(Paired) {
#pragma unroll
        for(int mi=0;mi<BR/32;++mi) {
            const int row=rb+mi*16+gid,up=row+p.rows/2;
            const float cg=__bfloat162float(*pquant_output_scales<PackedShi>(p,row));
            const float cu=__bfloat162float(*pquant_output_scales<PackedShi>(p,up));
#pragma unroll
            for(int j=0;j<4;++j) {
                const int t=tb+warp*8+2*lid+(j&1),r=row+(j>=2?8:0);
                if(t<p.tokens) {
                    const float gscale=a.scales[domains.index(r)*p.tokens+t];
                    const float uscale=a.scales[domains.index(r+p.rows/2)*p.tokens+t];
                    const float gco=j>=2?__bfloat162float(*pquant_output_scales<PackedShi>(p,r)):cg;
                    const float uco=j>=2?__bfloat162float(*pquant_output_scales<PackedShi>(p,r+p.rows/2)):cu;
                    epilogue.apply_pair(output,r,t,(float(acc[mi][j])*gscale+(Compact?0.f:(a.outliers.counts?pquant_tile_outlier_dot<ChannelBits>(p,outlier_tile,r,t-tb):0.f)))*gco,
                        (float(acc[mi+BR/32][j])*uscale+(Compact?0.f:(a.outliers.counts?pquant_tile_outlier_dot<ChannelBits>(p,up_tile,r+p.rows/2,t-tb):0.f)))*uco);
                }
            }
        }
    } else {
#pragma unroll
        for(int mi=0;mi<BR/16;++mi) {
#pragma unroll
            for(int j=0;j<4;++j) {
                const int row=rb+mi*16+gid+(j>=2?8:0),t=tb+warp*8+2*lid+(j&1);
                if(t<p.tokens) {
                    const float co=__bfloat162float(*pquant_output_scales<PackedShi>(p,row));
                    const float value[1]={(float(acc[mi][j])*a.scales[domains.index(row)*p.tokens+t]+(Compact||!a.outliers.counts?0.f:pquant_tile_outlier_dot<ChannelBits>(p,outlier_tile,row,t-tb)))*co};
                    linear_finish_row(output,epilogue,row,t,value,1);
                }
            }
        }
    }
}

template<bool Paired,bool Protected,bool Transposed=true,int ChannelBits=0,bool CompactScales=false,
         class Output,class Epilogue>
__global__ void pquant_s8_blas_finish(PquantOperands p,PquantA8Workspace a,PquantDomains domains,Output output,Epilogue epilogue) {
    const int rows=Paired?p.rows/2:p.rows;
    const auto i=(std::int64_t(blockIdx.x)*256+threadIdx.x)*4;
    if(i>=std::int64_t(rows)*p.tokens)return;
    const int row=i%rows,token=i/rows;
    float values[Paired?2:1][4];
#pragma unroll
    for(int d=0;d<(Paired?2:1);++d) {
        const int base=row+d*rows,domain=domains.index(base),at=domain*p.tokens+token;
        float correction[4]={};
        if constexpr(Protected) {
            for(int j=0;j<a.outliers.counts[at];++j) {
                const int pos=at*kPquantOutlierSlots+j,col=a.outliers.columns[pos];
                const float v=a.outliers.values[pos];
                if constexpr(Transposed){
                const auto w=*reinterpret_cast<const char4*>(a.transposed+std::int64_t(col)*p.rows+base);
                correction[0]=fmaf(float(w.x),v,correction[0]);correction[1]=fmaf(float(w.y),v,correction[1]);
                correction[2]=fmaf(float(w.z),v,correction[2]);correction[3]=fmaf(float(w.w),v,correction[3]);
                } else {
                    #pragma unroll
                    for(int r=0;r<4;++r){const int code=ChannelBits?channel_code(p.codes,p.high,base+r,col,p.k,ChannelBits,true,false):reinterpret_cast<const signed char*>(p.codes)[std::int64_t(base+r)*p.k+col];correction[r]=fmaf(float(code),v,correction[r]);}
                }
            }
        }
        const float scale=a.scales[at];
#pragma unroll
        for(int j=0;j<4;++j) {
            const int r=base+j;
            const float co=__bfloat162float(*pquant_output_scales<CompactScales>(p,r));
            float value=__fmul_rn(float(a.accum[std::int64_t(token)*p.rows+r]),scale);
            if constexpr(Protected)value=__fadd_rn(value,correction[j]);
            values[d][j]=value*co;
        }
    }
#pragma unroll
    for(int j=0;j<4;++j) {
        if constexpr(Paired)epilogue.apply_pair(output,row+j,token,values[0][j],values[1][j]);
        else {const float v[1]={values[0][j]};linear_finish_row(output,epilogue,row+j,token,v,1);}
    }
}

template<bool CompactScales=false, bool Protected=false, bool DirectColumns=false,class Output,class Ep>
__global__ void pquant_s8_flat_vector_finish(PquantOperands p,PquantA8Workspace a,PquantDomains ds,Output out,Ep ep) {
 static_assert(!DirectColumns || Protected);
 const auto i=(std::int64_t(blockIdx.x)*128+threadIdx.x)*8;if(i>=std::int64_t(p.rows)*p.tokens)return;
 const int r=i%p.rows,t=i/p.rows;const float scale=a.scales[ds.index(r)*p.tokens+t];
 int4 acc[2]={reinterpret_cast<const int4*>(a.accum+i)[0],reinterpret_cast<const int4*>(a.accum+i)[1]};
 float correction[8]{};
 if constexpr (Protected) {
     const int token=ds.index(r)*p.tokens+t;
     for (int slot=0; slot<a.outliers.counts[token]; ++slot) {
         const int index=token*kPquantOutlierSlots+slot;
         const int col=a.outliers.columns[index];
         const float val=a.outliers.values[index];
         uint2 pair;
         if constexpr (DirectColumns) {
             auto* values = reinterpret_cast<signed char*>(&pair);
             const auto* codes = reinterpret_cast<const signed char*>(p.codes) + std::int64_t(r) * p.k + col;
             #pragma unroll
             for (int j = 0; j < 8; ++j) values[j] = codes[std::int64_t(j) * p.k];
         } else {
             pair = *reinterpret_cast<const uint2*>(a.transposed + std::int64_t(col) * p.rows + r);
         }
         const auto* weights=reinterpret_cast<const signed char*>(&pair);
         #pragma unroll
         for (int j=0;j<8;++j) correction[j]=fmaf(float(weights[j]), val, correction[j]);
     }
 }
 const uint4 c=*reinterpret_cast<const uint4*>(pquant_output_scales<CompactScales>(p,r));
 const unsigned cc[4]={c.x,c.y,c.z,c.w};unsigned packed[4];
 #pragma unroll
 for(int j=0;j<4;++j){
 const float2 co=common::bf16x2_bits_to_float2(cc[j]);
 const int* vals=reinterpret_cast<const int*>(acc);
 float lo=__fmul_rn(float(vals[2*j]),scale);
 float hi=__fmul_rn(float(vals[2*j+1]),scale);
 if constexpr (Protected) {
     lo=__fadd_rn(lo,correction[2*j]); hi=__fadd_rn(hi,correction[2*j+1]);
 }
 const float x=ep.apply(r+2*j,t,lo*co.x);
 const float y=ep.apply(r+2*j+1,t,hi*co.y);
 const auto b=__floats2bfloat162_rn(x,y);packed[j]=*reinterpret_cast<const unsigned*>(&b);
 }
 out.store_vector(r,t,make_uint4(packed[0],packed[1],packed[2],packed[3]));
}

// Share each decoded weight quad across the active activation columns.
// A warp owns one output row, with a separate scale domain for each SwiGLU branch.
template<int Columns, class Output, class Epilogue, class RowPolicy>
__global__ void pquant_packed_a8_narrow(
        PquantOperands p, PquantA8Workspace a, PquantDomains domains,
        Output out, Epilogue ep, RowPolicy rows) {
    const int lane = threadIdx.x % 32;
    const int output_row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    constexpr int Branches = RowPolicy::kPaired ? 2 : 1;
    float values[Branches][Columns];

    #pragma unroll
    for (int branch = 0; branch < Branches; ++branch) {
        const int row = rows.weight_row(output_row, branch, p.rows);
        const auto descriptor = reinterpret_cast<const unsigned*>(p.high)[row / 128];
        const auto* panel = p.codes + (descriptor >> 2);
        const unsigned encoding = descriptor & 3;
        const int domain = domains.index(row);
        int acc[Columns]{};

        for (int k = 4 * lane; k < p.k; k += 128) {
            const unsigned weight = packed_channel_panel_four(
                panel, encoding, p.k, row % 128, k, p.balanced_tiled);
            #pragma unroll
            for (int column = 0; column < Columns; ++column) {
                if (column < p.tokens) {
                    const auto* activation = a.codes +
                        (std::int64_t(domain) * p.tokens + column) * p.k;
                    const auto codes = *reinterpret_cast<const int*>(activation + k);
                    acc[column] = __dp4a(int(weight), codes, acc[column]);
                }
            }
        }
        #pragma unroll
        for (int column = 0; column < Columns; ++column) {
            for (int offset = 16; offset; offset /= 2)
                acc[column] += __shfl_down_sync(0xffffffff, acc[column], offset);
            if (lane == 0 && column < p.tokens) {
                const float scale = a.scales[domain * p.tokens + column];
                const float weight_scale = __bfloat162float(*pquant_output_scales(p, row));
                const float scaled = __fmul_rn(float(acc[column]), scale);
                if constexpr (RowPolicy::kPaired) {
                    values[branch][column] = scaled * weight_scale;
                } else if constexpr (std::is_same_v<Epilogue, LinearResidualAddEpilogue>) {
                    // Match the weighted residual add used by the wider MMA.
                    out.store(output_row, column,
                              __fmaf_rn(scaled, weight_scale, ep.residual.load(output_row, column)));
                } else {
                    const float value[] = {scaled * weight_scale};
                    linear_finish_row(out, ep, output_row, column, value, 1);
                }
            }
        }
    }
    if constexpr (RowPolicy::kPaired) {
        if (lane == 0) {
            #pragma unroll
            for (int column = 0; column < Columns; ++column) {
                if (column < p.tokens)
                    ep.apply_pair(out, output_row, column, values[0][column], values[1][column]);
            }
        }
    }
}
}
