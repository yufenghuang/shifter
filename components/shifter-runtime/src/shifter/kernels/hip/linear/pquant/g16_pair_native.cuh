#include "hip/hip_runtime.h"
#pragma once
#include "shifter/kernels/hip/linear/pquant/a16_sliced.cuh"
#include "shifter/kernels/hip/common/quant/channel_bf16.cuh"
#include "shifter/kernels/hip/linear/pquant/g16_small_bf16.cuh"
#include "shifter/kernels/hip/linear/common/gemm_config.cuh"
namespace shifter_native::ops::detail {
// NInfer grouped projection schedule, adapted to exact G16 integer decoding.
// Prepared CI-scaled BF16 activations and all scratch remain caller-owned.
template<class Cfg,bool FullTiles>
__global__ __launch_bounds__(Cfg::THREADS,Cfg::MIN_BLOCKS) void g16_pair_native_mma(const __grid_constant__ G16PairGemv v,const __hip_bfloat16* input){
 constexpr int BM=Cfg::BM,BN=Cfg::BN,BK=Cfg::BK,WM=Cfg::WM,WN=Cfg::WN,MT=Cfg::MT,NT=Cfg::NT,KSUB=BK/16,S=Cfg::STAGES;
 static_assert(BK==64);
 __shared__ __align__(16) __hip_bfloat16 As[BM*BK],Bs[S][BN*BK];
 __shared__ __align__(16) unsigned char Cr[S][BM*40],Hr[S][BM*2];
 int tile=blockIdx.x,projection=0;for(int i=0;i<3;++i){if(tile<v.blocks[projection])break;tile-=v.blocks[projection];++projection;}
 const auto p=v.p[projection];const auto output=v.output[projection];const int k=p.k,t=p.tokens;
 const int tid=threadIdx.x,warp=tid/32,lane=tid%32,wm=warp/Cfg::WARPS_N,wn=warp%Cfg::WARPS_N,gid=lane>>2,lid=lane&3,m0=tile*BM,t0=blockIdx.y*BN;
 const auto* x=input+std::int64_t(v.input_offset[projection]+v.ds[projection].index(m0))*t*k;
    float acc[MT][NT][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int NKT      = k / BK;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    const auto stage_load_x=[&](int st,int kt){
      for(int c=tid;c<BN*(BK/8);c+=Cfg::THREADS){const int token=c/(BK/8),col=c%(BK/8)*8,src=t0+token;
        common::cp_async_zfill<16,Cache::cg>(&Bs[st][token*BK+common::swizzle_xor_64(token,col)],x+std::int64_t(src<t?src:0)*k+kt*BK+col,src<t?16:0);
      }
    };
    const auto stage_load_quant=[&](int st,int kt){
      const int bytes=projection<2?32:40;
      for(int i=tid;i<BM*(bytes/8);i+=Cfg::THREADS){const int row=i/(bytes/8),part=i%(bytes/8);common::cp_async<8,Cache::ca>(&Cr[st][row*bytes+part*8],p.codes+std::int64_t(m0+row)*k*(projection<2?4:5)/8+kt*bytes+part*8);}
      for(int row=tid;row<BM;row+=Cfg::THREADS)*reinterpret_cast<unsigned short*>(&Hr[st][row*2])=*reinterpret_cast<const unsigned short*>(p.high+std::int64_t(m0+row)*k/32+kt*2);
    };
    const auto stage_load=[&](int st,int kt){stage_load_x(st,kt);stage_load_quant(st,kt);};
    const auto dequant_to_As=[&](int st,int kt){
      for(int item=tid;item<BM*8;item+=Cfg::THREADS){const int row=item/8,col=item%8*8;
        const uint4 values=projection<2?channel_g16_bf16_eight<4>(Cr[st],Hr[st],row,col,64):channel_g16_bf16_eight<5>(Cr[st],Hr[st],row,col,64);
        common::store_vec(&As[row*BK+common::swizzle_xor_64(row,col)],values);
      }
    };

#pragma unroll
    for (int s = 0; s < S; ++s) {
        if (s < NKT) { stage_load(s, s); }
        common::cp_commit();
    }

    for (int it = 0; it < NKT; ++it) {
        const int stage = it % S;
        common::cp_wait<S - 1>();
        __syncthreads();
        dequant_to_As(stage, it);
        __syncthreads();

        unsigned af[MT][4];
        unsigned bf[NT][2];
#pragma unroll
        for (int ki = 0; ki < KSUB; ++ki) {
            const int ks = ki * 16;
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int arow = wm * WM + mi * 16 + a_rowoff;
                common::ldmatrix_x4(
                    af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                    common::smem_addr(
                        &As[arow * BK + common::swizzle_xor_64(arow, ks + a_coloff)]));
            }
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int brow = wn * WN + ni * 8 + b_rin;
                common::ldmatrix_x2(
                    bf[ni][0], bf[ni][1],
                    common::smem_addr(
                        &Bs[stage][brow * BK + common::swizzle_xor_64(brow, ks + b_koff)]));
            }
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                     af[mi][0], af[mi][1], af[mi][2], af[mi][3], bf[ni][0],
                                     bf[ni][1]);
                }
            }
        }
        __syncthreads();
        const int next = it + S;
        if (next < NKT) { stage_load(stage, next); }
        common::cp_commit();
    }

#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        const int r0 = m0 + wm * WM + mi * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            const int cc0 = t0 + wn * WN + ni * 8 + 2 * lid;
            const int cc1 = cc0 + 1;
            auto store    = [&](int col, int row, float value) {
                output.store(row,col,value*__bfloat162float(p.scales[std::int64_t(row/128)*(128+k)+row%128]));
            };
            if constexpr (FullTiles) {
                store(cc0, r0, acc[mi][ni][0]);
                store(cc1, r0, acc[mi][ni][1]);
                store(cc0, r1, acc[mi][ni][2]);
                store(cc1, r1, acc[mi][ni][3]);
            } else {
                if (r0 < p.rows) {
                    if (cc0 < t) { store(cc0, r0, acc[mi][ni][0]); }
                    if (cc1 < t) { store(cc1, r0, acc[mi][ni][1]); }
                }
                if (r1 < p.rows) {
                    if (cc0 < t) { store(cc0, r1, acc[mi][ni][2]); }
                    if (cc1 < t) { store(cc1, r1, acc[mi][ni][3]); }
                }
            }
        }
    }
}
}
namespace shifter_native::ops::detail {
template<int T,int W=8>
__global__ __launch_bounds__(W*32,1) void g16_pair_sliced_mma(const __grid_constant__ G16PairGemv v,const __hip_bfloat16* input){
 int block=blockIdx.x,projection=0;for(int i=0;i<3;++i){if(block<v.blocks[projection])break;block-=v.blocks[projection];++projection;}
 auto p=v.p[projection];p.x=input+std::int64_t(v.input_offset[projection]+v.ds[projection].index(block*16))*p.tokens*p.k;
 using S=A16SlicedKMmaSchedule<W,T,1>;
 if(projection<2)pquant_a16_sliced_body<false,S,LinearBf16StridedOutput,LinearIdentityEpilogue,PquantIdentityRows,4>(p,v.output[projection],{},PquantIdentityRows{},0,block);
 else pquant_a16_sliced_body<false,S,LinearBf16StridedOutput,LinearIdentityEpilogue,PquantIdentityRows,5>(p,v.output[projection],{},PquantIdentityRows{},0,block);
}
inline void pquant_g16_pair_native(const Tensor& x,const Weight& a,const Weight& b,std::span<const Tensor> out,MemoryArena& ws,hipStream_t stream){
 validate_pquant_weight(a);validate_pquant_weight(b);auto scope=ws.scope();auto v=g16_pair_plan(x,a,b,out);
 auto* input=static_cast<__hip_bfloat16*>(ws.alloc_bytes(std::size_t(v.domains)*a.k*x.ne[1]*2,256).data);
 g16_pair_prepare<<<dim3((a.k+2047)/2048,v.domains,x.ne[1]),256,0,stream>>>(static_cast<const __hip_bfloat16*>(x.data),input,a.k,v);
 if(x.ne[1]<=48){int blocks=0;for(int i=0;i<4;++i){v.blocks[i]=v.p[i].rows/16;blocks+=v.blocks[i];}
   if(x.ne[1]<=8)g16_pair_sliced_mma<8><<<blocks,256,0,stream>>>(v,input);
   else if(x.ne[1]<=16)g16_pair_sliced_mma<16><<<blocks,256,0,stream>>>(v,input);
   else if(x.ne[1]<=24)g16_pair_sliced_mma<24><<<blocks,256,0,stream>>>(v,input);
   else if(x.ne[1]<=32)g16_pair_sliced_mma<32><<<blocks,256,0,stream>>>(v,input);
   else g16_pair_sliced_mma<48,4><<<blocks,128,0,stream>>>(v,input);
   CUDA_CHECK(hipGetLastError());return;
 }
 const auto launch=[&]<class Cfg>(){int blocks=0;for(int i=0;i<4;++i){v.blocks[i]=v.p[i].rows/Cfg::BM;blocks+=v.blocks[i];}
   if(x.ne[1]%Cfg::BN==0)g16_pair_native_mma<Cfg,true><<<dim3(blocks,(x.ne[1]+Cfg::BN-1)/Cfg::BN),Cfg::THREADS,0,stream>>>(v,input);
   else g16_pair_native_mma<Cfg,false><<<dim3(blocks,(x.ne[1]+Cfg::BN-1)/Cfg::BN),Cfg::THREADS,0,stream>>>(v,input);
 };
 if(x.ne[1]<=64)launch.template operator()<GemmCfg<64,64,64,32,16,2,1,false,true,true>>();
 else if(x.ne[1]<=80)launch.template operator()<GemmCfg<64,80,64,16,40,2,1,false,true,true>>();
 else if(x.ne[1]<=96)launch.template operator()<GemmCfg<64,96,64,32,16,2,1,false,true,true>>();
 else if(a.n==b.n)launch.template operator()<GemmCfg<64,64,64,16,32,2,1,false,true,true>>();
 else launch.template operator()<GemmCfg<64,128,64,64,16,2,1,false,true,true>>();
 CUDA_CHECK(hipGetLastError());
}

}
