#include "hip/hip_runtime.h"
#pragma once
#include "shifter/recipes/types/hip/native/core/pdl.cuh"
#include "shifter/kernels/hip/linear/pquant/a16.cuh"
#include "shifter/kernels/hip/common/numeric/convert.cuh"
#include "shifter/kernels/hip/common/cuda/mma.cuh"
#include "shifter/kernels/hip/linear/pquant/window_stream.cuh"
namespace shifter_native::ops::detail {
// A weight takes the tensor-core window kernel at every width from one to 32 columns, or at none.
inline bool channel_window_mma_supported(const Weight& w,int tokens){
 return w.narrow_window_mma && w.qtype==QType::PQ_INT8_CHANNEL_BF16 && w.unit_pquant_input_scales &&
        tokens>=1 && tokens<=32 && w.n%16==0 && w.n<=16384 && (w.k==2048 || w.k==4096);
}
// NInfer Q8 GEMV structure with channel scales folded into the input product.
// At one token this avoids a separate activation-quantization launch.
inline bool channel_bf16_gemv_supported(const Weight& w,int tokens){
 if(w.qtype!=QType::PQ_INT8_CHANNEL_BF16 || tokens<1 || w.n>16384)return false;
 if(channel_window_mma_supported(w,tokens))return true;
 if(tokens==1)return w.k==512 || w.k==2048 || w.k==4096;
 if(w.n==9216 && w.k==2048)return tokens<=8;
 if(w.n==2048 && w.k==4096)return tokens<=8;
 return w.n==12288 && w.k==2048 && (tokens==2 || (tokens>=3 && tokens<=8 && w.unit_pquant_input_scales));
}
template<int K,bool Paired,bool UnitInputScales,class Output,class Epilogue,class RowPolicy>
__global__ __launch_bounds__(256,4) void channel_bf16_gemv(PquantOperands p,Output out,Epilogue ep,RowPolicy rows){
 const int lane=threadIdx.x&31,begin=blockIdx.x*8+(threadIdx.x>>5);
 constexpr int R=Paired?2:1;float acc[R]={};
 if constexpr (UnitInputScales) {
  // Weight codes are immutable. Request the first line before waiting on the rotated input.
  const auto* codes=p.codes+std::int64_t(rows.weight_row(begin,0,p.rows))*K+lane*8;
  ((void)(codes));
  pdl::wait_for_dependencies();
 }
 #pragma unroll 2
 for(int col=lane*8;col<K;col+=256){
  const auto xv=*reinterpret_cast<const uint4*>(p.x+col);
  const unsigned xx[4]={xv.x,xv.y,xv.z,xv.w};
  #pragma unroll
  for(int r=0;r<R;++r){const int row=rows.weight_row(begin,r,p.rows);
   const auto w=*reinterpret_cast<const uint2*>(p.codes+std::int64_t(row)*K+col);
   float2 activation[4];
   #pragma unroll
   for(int j=0;j<4;++j)
    activation[j]=common::bf16x2_bits_to_float2(xx[j]);
   if constexpr (!UnitInputScales) {
    const auto* ci=p.scales+std::int64_t(row/128)*(128+K)+128;
    const auto cv=*reinterpret_cast<const uint4*>(ci+col);
    const unsigned cc[4]={cv.x,cv.y,cv.z,cv.w};
    #pragma unroll
    for(int j=0;j<4;++j) {
     const auto c=common::bf16x2_bits_to_float2(cc[j]);
     activation[j].x*=c.x;
     activation[j].y*=c.y;
    }
   }
   #pragma unroll
   for(int j=0;j<4;++j) {
    const unsigned word=j<2?w.x:w.y;
    acc[r]=fmaf(float(static_cast<signed char>(word>>((j%2)*16))),activation[j].x,acc[r]);
    acc[r]=fmaf(float(static_cast<signed char>(word>>((j%2)*16+8))),activation[j].y,acc[r]);
   }
  }
 }
 #pragma unroll
 for(int r=0;r<R;++r){for(int d=16;d;d>>=1)acc[r]+=__shfl_down_sync(0xffffffffu,acc[r],d);
  const int row=rows.weight_row(begin,r,p.rows);acc[r]*=__bfloat162float(p.scales[std::int64_t(row/128)*(128+K)+row%128]);
 }
 if(!lane){if constexpr(Paired)ep.apply_pair(out,begin,0,acc[0],acc[1]);else linear_finish_row(out,ep,begin,0,acc,1);}
}
template<int K,int T,bool Paired,int W,bool UnitInputScales=false,class Output,class Epilogue,class RowPolicy>
__global__ __launch_bounds__(256,(T<=4?4:2)) void channel_bf16_tile(PquantOperands p,Output out,Epilogue ep,RowPolicy rows){
 const int lane=threadIdx.x&31,warp=threadIdx.x>>5,split=warp%W,local_row=warp/W,begin=blockIdx.x*(8/W)+local_row;
 constexpr int R=Paired?2:1;float acc[R][T]={};
 #pragma unroll 2
 for(int col=(split*32+lane)*8;col<K;col+=256*W){
  #pragma unroll
  for(int r=0;r<R;++r){const int row=rows.weight_row(begin,r,p.rows);
   const auto w=*reinterpret_cast<const uint2*>(p.codes+std::int64_t(row)*K+col);float weights[8];
   #pragma unroll
   for(int j=0;j<8;++j){
    const unsigned word=j<4?w.x:w.y;
    weights[j]=float(static_cast<signed char>(word>>(8*(j%4))));
   }
   if constexpr(!UnitInputScales){
    const auto* ci=p.scales+std::int64_t(row/128)*(128+K)+128;
    const auto cv=*reinterpret_cast<const uint4*>(ci+col);
    const unsigned cc[4]={cv.x,cv.y,cv.z,cv.w};
    #pragma unroll
    for(int j=0;j<4;++j){
     const auto c=common::bf16x2_bits_to_float2(cc[j]);
     weights[2*j]*=c.x;
     weights[2*j+1]*=c.y;
    }
   }
#if SHIFTER_HIP_CUDA_ARCH >= 1000
   if constexpr (T == 4 && !Paired) {
    // Process two independent verification columns per FP32x2 instruction.
    // Both accumulators retain the scalar channel order and FP32 rounding.
    #pragma unroll
    for(int t=0;t<4;t+=2) {
     const auto first=*reinterpret_cast<const uint4*>(p.x+std::int64_t(t)*K+col);
     const int second_token=t+1<p.tokens?t+1:t;
     const auto second=*reinterpret_cast<const uint4*>(p.x+std::int64_t(second_token)*K+col);
     const unsigned a[4]={first.x,first.y,first.z,first.w};
     const unsigned b[4]={second.x,second.y,second.z,second.w};
     float2 sum=make_float2(acc[r][t],acc[r][t+1]);
     #pragma unroll
     for(int j=0;j<4;++j){
      const float2 u=common::bf16x2_bits_to_float2(a[j]);
      const float2 v=common::bf16x2_bits_to_float2(b[j]);
      sum=__ffma2_rn(make_float2(weights[2*j],weights[2*j]),make_float2(u.x,v.x),sum);
      sum=__ffma2_rn(make_float2(weights[2*j+1],weights[2*j+1]),make_float2(u.y,v.y),sum);
     }
     acc[r][t]=sum.x;
     acc[r][t+1]=sum.y;
    }
   } else
#endif
   #pragma unroll
   for(int t=0;t<T;++t)if(t<p.tokens){
    const auto xv=*reinterpret_cast<const uint4*>(p.x+std::int64_t(t)*K+col);const unsigned xx[4]={xv.x,xv.y,xv.z,xv.w};
    #pragma unroll
    for(int j=0;j<4;++j){const auto x=common::bf16x2_bits_to_float2(xx[j]);acc[r][t]=fmaf(weights[2*j],x.x,acc[r][t]);acc[r][t]=fmaf(weights[2*j+1],x.y,acc[r][t]);}
   }
  }
 }
 #pragma unroll
 for(int r=0;r<R;++r){const int row=rows.weight_row(begin,r,p.rows);const float co=__bfloat162float(p.scales[std::int64_t(row/128)*(128+K)+row%128]);
  #pragma unroll
  for(int t=0;t<T;++t){for(int d=16;d;d>>=1)acc[r][t]+=__shfl_down_sync(0xffffffffu,acc[r][t],d);acc[r][t]*=co;}
 }
 if constexpr(W>1){
  __shared__ float partial[8/W][W][R][T];
  if(!lane)for(int r=0;r<R;++r)for(int t=0;t<T;++t)partial[local_row][split][r][t]=acc[r][t];
  __syncthreads();
  if(!lane&&!split)for(int r=0;r<R;++r)for(int t=0;t<T;++t)for(int s=1;s<W;++s)acc[r][t]+=partial[local_row][s][r][t];
 }
 if(!lane&&!split){if constexpr(Paired){for(int t=0;t<T;++t)if(t<p.tokens)ep.apply_pair(out,begin,t,acc[0][t],acc[1][t]);}else linear_finish_row(out,ep,begin,0,acc[0],p.tokens);}
}
// Window projection on tensor cores: INT8 channel codes against up to 32 BF16 columns. A block owns a
// 16-row tile and splits K across its warps, 256 columns each; the codes feed m16n8k16 BF16 MMAs as the
// A operand and the window's columns are the N dimension. Each output is one dot product that depends only
// on its own column, accumulated in FP32 in an order fixed by the tile, so a row computes the same value
// at every window width. Inside a 64-column step both operands share one K permutation: the lane at
// position t of a quad reads 16 contiguous codes of its two rows and 16 contiguous activations of its column.
// A block takes the window's columns in passes of eight over the codes it holds. Blocks of the same rows and the next
// columns are neighbours in the grid (columns / kChannelWindowColumns, rows / 16): they run together and share one read of
// the codes from memory. A block of 512 threads has no registers to keep the codes for a second pass.
template<int K> constexpr int kChannelWindowColumns = K==4096 ? 8 : 32;
template<int K,class Output,class Epilogue,class RowPolicy>
__global__ __launch_bounds__(K/8,2) void channel_bf16_window(PquantOperands p,Output out,Epilogue ep,RowPolicy rows){
 constexpr int Warps=K/256,Steps=4;
 const int lane=threadIdx.x&31,warp=threadIdx.x>>5,g=lane>>2,t=lane&3,tile=blockIdx.y*16,first=blockIdx.x*kChannelWindowColumns<K>;
 const int row_a=rows.weight_row(tile+g,0,p.rows),row_b=rows.weight_row(tile+g+8,0,p.rows);
 const int k0=warp*256+16*t;
 if(!threadIdx.x)pdl::trigger_dependents();
 const auto* ca=p.codes+std::int64_t(row_a)*K+k0;
 const auto* cb=p.codes+std::int64_t(row_b)*K+k0;
 uint4 wa[Steps],wb[Steps];
 #pragma unroll
 for(int s=0;s<Steps;++s){
  if constexpr(pquant_tiled_rows<RowPolicy>){
   wa[s]=__ldg(reinterpret_cast<const uint4*>(p.codes+channel_code_offset<true>(row_a,k0+64*s,K)));
   wb[s]=__ldg(reinterpret_cast<const uint4*>(p.codes+channel_code_offset<true>(row_b,k0+64*s,K)));
  }else{
   wa[s]=__ldg(reinterpret_cast<const uint4*>(ca+64*s));
   wb[s]=__ldg(reinterpret_cast<const uint4*>(cb+64*s));
  }
 }
 pdl::wait_for_dependencies();   // the codes do not depend on the kernel before this one, the activations do
 __shared__ float partial[Warps][16][8];
 const int end=min(p.tokens,first+kChannelWindowColumns<K>);
 const auto pass=[&](int base){
 const bool live=base+g<p.tokens;
 const auto* xs=p.x+std::int64_t(live?base+g:0)*K+k0;
 float c[4]={};
 #pragma unroll
 for(int s=0;s<Steps;++s){
  uint4 x0=make_uint4(0,0,0,0),x1=x0;
  if(live){
   x0=*reinterpret_cast<const uint4*>(xs+64*s);
   x1=*reinterpret_cast<const uint4*>(xs+64*s+8);
  }
  const unsigned a[4]={wa[s].x,wa[s].y,wa[s].z,wa[s].w},b[4]={wb[s].x,wb[s].y,wb[s].z,wb[s].w};
  const unsigned x[8]={x0.x,x0.y,x0.z,x0.w,x1.x,x1.y,x1.z,x1.w};
  #pragma unroll
  for(int m=0;m<4;++m)
   common::mma_bf16(c[0],c[1],c[2],c[3],channel_codes_bf16x2(a[m]),channel_codes_bf16x2(b[m]),
                    channel_codes_bf16x2(a[m]>>16),channel_codes_bf16x2(b[m]>>16),x[2*m],x[2*m+1]);
 }
 *reinterpret_cast<float2*>(&partial[warp][g][2*t])=make_float2(c[0],c[1]);
 *reinterpret_cast<float2*>(&partial[warp][g+8][2*t])=make_float2(c[2],c[3]);
 __syncthreads();
 if(threadIdx.x<16){
  const int r=threadIdx.x,row=rows.weight_row(tile+r,0,p.rows);
  const float co=__bfloat162float(p.scales[std::int64_t(row/128)*(128+K)+row%128]);
  float v[8];
  #pragma unroll
  for(int j=0;j<8;++j){
   float sum=0.f;
   #pragma unroll
   for(int w=0;w<Warps;++w)sum+=partial[w][r][j];
   v[j]=sum*co;
  }
  linear_finish_row(out,ep,tile+r,base,v,min(8,p.tokens-base));
 }
 };
 if constexpr(kChannelWindowColumns<K> ==8)pass(first);
 else {
  #pragma unroll 1
  for(int base=first;base<end;base+=8){
   if(base>first)__syncthreads();     // this pass writes the partial sums again
   pass(base);
  }
 }
}
// gfx12 form of channel_bf16_tile<K,T,false,1,true> (unit input scales, 2-4 verifier tokens).
// Each warp owns R rows and loads all of its weight words before the products, so K/32 bytes per
// lane and row are in flight instead of two 8-byte loads. The activations (T x K BF16, the same for
// every row) are staged in LDS once per block when Stage is set: read from global per warp they were
// 2-3x the weight bytes in cache traffic (4 tokens, 2048 x 4096: 30.3 -> 25.8 us). Each weight converts
// to float once per column group and serves every token (the compiler left the conversion inside the
// per-token guard, four conversions per weight), and all T tokens run: inactive tokens stage zeros and
// the epilogue ignores them. Every (row, token) keeps channel_bf16_tile's order: lane columns
// lane*8 + 256*i in i order, eight products per column group, then the same butterfly and output
// scale, so the results are bitwise identical.
// The activations are staged in phases of at most 16 KB of LDS (a power of two of them, so a phase is whole column
// groups): four blocks of eight warps then fit a compute unit's 64 KB, and a layer whose weights all fit in the registers
// of the resident waves (the 2,048 x 4,096 output projection: one row a warp, 2,048 warps) loads them before the wait.
// Staged whole, four tokens take 32 KB and eight 64 KB: two blocks, or one, to a unit, and the rest of the grid
// started only when the first ones finished. A phase's activations are fetched into registers while the previous
// phase computes. The products of every (row, token) keep their order (column groups in i order), so the results
// are bitwise those of the one-phase kernel.
#ifndef SHIFTER_CHANNEL_ROWS_PHASE_BYTES
#define SHIFTER_CHANNEL_ROWS_PHASE_BYTES 1073741824   // b40: one phase (the old kernel); 16384 selects the phased, all-resident kernel
#endif
constexpr int channel_rows_phases(int K, int T, bool Stage) {
 int phases = 1;
 while (Stage && T * K * 2 / phases > SHIFTER_CHANNEL_ROWS_PHASE_BYTES && K / 256 % (phases * 2) == 0) phases *= 2;
 return phases;
}
// 16 waves a SIMD (96 registers) when the phases split the staging: 8-warp blocks, four to a compute unit.
#ifndef SHIFTER_CHANNEL_ROWS_WAVES
#define SHIFTER_CHANNEL_ROWS_WAVES 16
#endif
constexpr int channel_rows_waves(int K, int T, int Warps, bool Stage) {
 return Stage && Warps == 8 && channel_rows_phases(K, T, Stage) > 1 ? SHIFTER_CHANNEL_ROWS_WAVES : 1;
}
template<int K,int T,int R,int Warps,bool Stage,class Output,class Epilogue,class RowPolicy>
__global__ __launch_bounds__(Warps*32, channel_rows_waves(K,T,Warps,Stage)) void channel_bf16_rows(PquantOperands p,Output out,Epilogue ep,RowPolicy rows,pdl::ChainToken chain){
 constexpr int I=K/256;
 constexpr int Phases=channel_rows_phases(K,T,Stage);
 constexpr int Ip=I/Phases;                       // column groups one phase consumes
 constexpr int Row=K/8/Phases;                    // staged uint4 of one token in one phase
 constexpr int Chunk=T*Row;                       // staged uint4 of one phase
 constexpr int Mine=(Chunk+Warps*32-1)/(Warps*32); // of them one thread stages
 const int lane=threadIdx.x&31,first=(blockIdx.x*Warps+(threadIdx.x>>5))*R;
 uint2 w[R][I];
 #pragma unroll
 for(int r=0;r<R;++r){
  const auto* codes=p.codes+std::int64_t(rows.weight_row(first+r,0,p.rows))*K+lane*8;
  #pragma unroll
  for(int i=0;i<I;++i)w[r][i]=*reinterpret_cast<const uint2*>(codes+i*256);
 }
 // The weight loads are in flight while the block waits for the activations' producer (a link of a
 // chain) and gathers them.
 pdl::chain_wait(chain);
 __shared__ uint4 staged[Stage?Chunk:1];
 uint4 pending[Stage?Mine:1];
 // Phase `ph` of the activations, global memory to registers.
 const auto fetch=[&](int ph){
  if constexpr(Stage){
   #pragma unroll
   for(int n=0;n<Mine;++n){
    const int idx=threadIdx.x+n*Warps*32;
    if(Chunk%(Warps*32)==0||idx<Chunk){
     const int t=idx/Row;
     pending[n]=t<p.tokens?*reinterpret_cast<const uint4*>(p.x+std::int64_t(t)*K+ph*(K/Phases)+(idx%Row)*8):make_uint4(0,0,0,0);
    }
   }
  }
 };
 if constexpr(Stage)fetch(0);
 float acc[R][T]={};
 #pragma unroll
 for(int ph=0;ph<Phases;++ph){
  if constexpr(Stage){
   #pragma unroll
   for(int n=0;n<Mine;++n){
    const int idx=threadIdx.x+n*Warps*32;
    if(Chunk%(Warps*32)==0||idx<Chunk)staged[idx]=pending[n];
   }
   __syncthreads();
   if(ph+1<Phases)fetch(ph+1);
  }
  #pragma unroll
  for(int ii=0;ii<Ip;++ii){
   const int i=ph*Ip+ii;
   float wf[R][8];
   #pragma unroll
   for(int r=0;r<R;++r){
    #pragma unroll
    for(int j=0;j<4;++j){
     const unsigned word=j<2?w[r][i].x:w[r][i].y;
     wf[r][2*j]=float(static_cast<signed char>(word>>(16*(j%2))));
     wf[r][2*j+1]=float(static_cast<signed char>(word>>(16*(j%2)+8)));
    }
   }
   #pragma unroll
   for(int t=0;t<T;++t){
    uint4 xv;
    if constexpr(Stage)xv=staged[t*Row+ii*32+lane];
    else xv=t<p.tokens?*reinterpret_cast<const uint4*>(p.x+std::int64_t(t)*K+i*256+lane*8):make_uint4(0,0,0,0);
    const unsigned xx[4]={xv.x,xv.y,xv.z,xv.w};
    #pragma unroll
    for(int j=0;j<4;++j){
     const auto x=common::bf16x2_bits_to_float2(xx[j]);
     #pragma unroll
     for(int r=0;r<R;++r){
      acc[r][t]=fmaf(wf[r][2*j],x.x,acc[r][t]);
      acc[r][t]=fmaf(wf[r][2*j+1],x.y,acc[r][t]);
     }
    }
   }
  }
  if constexpr(Stage){ if(ph+1<Phases)__syncthreads(); }
 }
 #pragma unroll
 for(int r=0;r<R;++r){
  const int row=rows.weight_row(first+r,0,p.rows);
  const float co=__bfloat162float(p.scales[std::int64_t(row/128)*(128+K)+row%128]);
  #pragma unroll
  for(int t=0;t<T;++t){for(int d=16;d;d>>=1)acc[r][t]+=__shfl_down_sync(0xffffffffu,acc[r][t],d);acc[r][t]*=co;}
  if(!lane)linear_finish_row(out,ep,first+r,0,acc[r],p.tokens);
 }
 pdl::chain_signal(chain);
}
// One row per warp with the activations staged in LDS (cold weights, native bench, bitwise equal to the
// tile kernel). Hoisting the weight conversion on top of the staging, 4 tokens:
//   2048 x 4096   27.98 -> 23.97 us (8 warps)    12288 x 2048  50.33 -> 47.69 us (4 warps)
//   9216 x 2048   40.62 -> 37.69 us (4 warps)
// and, 2 tokens, 2048 x 4096: 25.83 -> 19.94 us with 4 warps (8 warps keep 25.8). Two or four rows
// per warp spill and run 2-6x slower.
template<int K,int T,class Output,class Epilogue,class RowPolicy>
void launch_channel_bf16_rows(PquantOperands p,Output out,Epilogue ep,RowPolicy rows,hipStream_t stream){
 // Eight warps from five tokens up: the 5-8 token kernels are issue-bound, and at four warps a block's
 // LDS-staged window leaves too few waves in flight (12288 x 2048, 8 tokens: 114.7 -> 68.3 us; 6: 77.4 -> 53.2; 5: 60.2 -> 50.0).
 constexpr int R=1,Warps=(K>=4096&&T>=3)||T>=5?8:4;
 CUDA_CHECK(pdl::launch_dependent({dim3(p.rows/(Warps*R)),dim3(Warps*32),0,stream},
  channel_bf16_rows<K,T,R,Warps,true,Output,Epilogue,RowPolicy>,p,out,ep,rows));
}
template<class Output,class Epilogue,class RowPolicy=PquantIdentityRows>
void launch_channel_bf16_gemv(PquantOperands p,Output out,Epilogue ep,hipStream_t stream,RowPolicy rows={},bool unit_input_scales=false,bool window_mma=false){
 const auto launch=[&]<int K>(){
  if constexpr((K==2048 || K==4096) && !RowPolicy::kPaired) {
   if(window_mma && p.tokens<=32 && p.rows%16==0) {
    if constexpr(K==2048 && std::is_same_v<RowPolicy,PquantIdentityRows>)
     if(launch_channel_window_stream<K>(p,out,ep,stream))return;
    CUDA_CHECK(pdl::launch_overlapped({dim3((p.tokens+kChannelWindowColumns<K>-1)/kChannelWindowColumns<K>,p.rows/16),dim3(K/8),0,stream},
         channel_bf16_window<K,Output,Epilogue,RowPolicy>,p,out,ep,rows));
    return;
   }
  }
  if(p.tokens==1) {
   pdl::chain::begin(stream);
   const int blocks=p.rows/(RowPolicy::kPaired?16:8);
   if(unit_input_scales) {
    int device, major;
    CUDA_CHECK(hipGetDevice(&device));
    major = shifter_native::current_cuda_capability() / 10;
    if(pdl::supported(major*10)) {
     CUDA_CHECK(pdl::launch_dependent({dim3(blocks),dim3(256),0,stream},
          channel_bf16_gemv<K,RowPolicy::kPaired,true,Output,Epilogue,RowPolicy>,p,out,ep,rows));
    } else channel_bf16_gemv<K,RowPolicy::kPaired,true><<<blocks,256,0,stream>>>(p,out,ep,rows);
   }
   else
    channel_bf16_gemv<K,RowPolicy::kPaired,false><<<blocks,256,0,stream>>>(p,out,ep,rows);
  }
  else if(p.tokens>=2 && p.tokens<=8 && unit_input_scales && !RowPolicy::kPaired &&
          (((p.rows==9216 || p.rows==12288) && K==2048) || (p.rows==2048 && K==4096))) {
   // Match the one-column warp reduction while reusing weights across a verifier window.
   if constexpr(!RowPolicy::kPaired) {
    if(p.tokens==2) launch_channel_bf16_rows<K,2>(p,out,ep,rows,stream);
    else if(p.tokens<=4) launch_channel_bf16_rows<K,4>(p,out,ep,rows,stream);
    else if(p.tokens==5) launch_channel_bf16_rows<K,5>(p,out,ep,rows,stream);
    else if(p.tokens==6) launch_channel_bf16_rows<K,6>(p,out,ep,rows,stream);
    else if(p.tokens==7) launch_channel_bf16_rows<K,7>(p,out,ep,rows,stream);
    else launch_channel_bf16_rows<K,8>(p,out,ep,rows,stream);
   }
  }
  else {
   pdl::chain::begin(stream);
   if(p.tokens<=2)channel_bf16_tile<K,2,RowPolicy::kPaired,2><<<p.rows/(RowPolicy::kPaired?8:4),256,0,stream>>>(p,out,ep,rows);
   else if(p.tokens<=4)channel_bf16_tile<K,4,RowPolicy::kPaired,2><<<p.rows/(RowPolicy::kPaired?8:4),256,0,stream>>>(p,out,ep,rows);
   else channel_bf16_tile<K,8,RowPolicy::kPaired,2><<<p.rows/(RowPolicy::kPaired?8:4),256,0,stream>>>(p,out,ep,rows);
  }
 };
 if(p.k==512)launch.template operator()<512>();else if(p.k==2048)launch.template operator()<2048>();else launch.template operator()<4096>();
}
}
