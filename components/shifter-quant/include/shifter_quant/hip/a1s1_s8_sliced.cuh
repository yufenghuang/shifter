#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/hip/packed_a8.cuh"
#include "shifter_quant/hip/a1s1_tile_layout.cuh"

namespace shifter_native::ops::detail {
template<bool Enabled, int Stages, int Rows, int CodeBytes, int HighBytes>
struct SlicedS8PackedTiles {};

template<int Stages, int Rows, int CodeBytes, int HighBytes>
struct SlicedS8PackedTiles<true, Stages, Rows, CodeBytes, HighBytes> {
    alignas(16) unsigned char codes[Stages][Rows][CodeBytes];
    alignas(16) unsigned char high[Stages][Rows][((HighBytes + 15) / 16) * 16];
};

template<int Bits, int Tokens, int Warps, int Stages, int WarpK, int Rows,
         bool PackedShi, bool StagePacked, bool RegisterUnpack=false>
union SlicedS8Storage {
    static constexpr int KWarps = Warps / (Rows / 16);
    static constexpr int K = KWarps * WarpK;
    static constexpr int CodeBytes = K * (PackedShi ? 4 : Bits) / 8;
    static constexpr int HighBytes = K / (PackedShi ? 16 : 32);
    struct {
        signed char weight[RegisterUnpack ? 1 : StagePacked ? 1 : Stages][RegisterUnpack ? 1 : Rows][RegisterUnpack ? 16 : K];
        signed char x[Stages][Tokens][K];
        [[no_unique_address]] SlicedS8PackedTiles<StagePacked, Stages, Rows,
                                                CodeBytes, HighBytes> packed;
    } stage;
    int partial[KWarps][Tokens][Rows];
};

template<int Bits,int BT,int W,int S,int KW,bool Direct,class Output,class Epilogue,
         int BR=16,bool PackedShi=false,bool StagePacked=false,bool RegisterUnpack=false,bool Tiled=false>
__global__ __launch_bounds__(W*32,2) void a1s1_s8_sliced(PquantOperands p,PquantA8Workspace a,PquantDomains ds,Output out,Epilogue ep,int row_offset){
 constexpr int RWarps=BR/16,KWarps=W/RWarps,BK=KWarps*KW,NT=BT/8,Threads=W*32;
 static_assert(!StagePacked || PackedShi || Bits < 8);
 static_assert(!RegisterUnpack || (StagePacked && (Bits == 4 || Bits == 5) && BK % 256 == 0));
 using Storage = SlicedS8Storage<Bits,BT,W,S,KW,BR,PackedShi,StagePacked,RegisterUnpack>;
 auto& sh=*reinterpret_cast<Storage*>(common::shared_storage<sizeof(Storage)>());
 const int tid=threadIdx.x,warp=tid/32,lane=tid%32,row_warp=warp%RWarps,k_warp=warp/RWarps,rb=row_offset+blockIdx.x*BR,tb=blockIdx.y*BT,domain=ds.index(rb);
 using Tile = A1s1TileLayout<Bits == 8 ? 4 : Bits>;
 static_assert(!Tiled || (!PackedShi && Bits < 8 && Tile::columns % BK == 0));
 const auto tile_row = [&](int row, int col) {
  return p.codes + Tile::tile_offset(row / Tile::rows, col / Tile::columns, p.k) +
         (row % Tile::rows) * Tile::stride;
 };
 const auto decode_packed = [&] (const unsigned char* codes, const unsigned char* high,
                                 int row, int col, int stride) {
  if constexpr (PackedShi) {
   const auto index = std::int64_t(row) * stride + col;
   const auto q = *reinterpret_cast<const uint2*>(codes + index / 2);
   const int raw = high[index / 16], lo = ((raw & 15) ^ 8) - 8, hi = ((raw >> 4) ^ 8) - 8;
   return make_uint4(shi4_decode_four(q.x & 65535u, lo), shi4_decode_four(q.x >> 16, lo),
                     shi4_decode_four(q.y & 65535u, hi), shi4_decode_four(q.y >> 16, hi));
  } else {
   const auto lo = channel_eight(codes, high, row, col, stride, Bits, Bits != 8, false);
   const auto hi = channel_eight(codes, high, row, col + 8, stride, Bits, Bits != 8, false);
   return make_uint4(lo.x, lo.y, hi.x, hi.y);
  }
 };
 const auto stage=[&](int slot,int tile){
  if constexpr (StagePacked) {
   constexpr int CodeBytes = Storage::CodeBytes;
   constexpr int HighBytes = Storage::HighBytes;
   constexpr int HighCopy = HighBytes % 16 ? 8 : 16;
   const int code_stride = p.k * (PackedShi ? 4 : Bits) / 8;
   const int high_stride = p.k / (PackedShi ? 16 : 32);
   for (int i = tid; i < BR * (CodeBytes / 16); i += Threads) {
    const int row = i / (CodeBytes / 16), col = (i % (CodeBytes / 16)) * 16;
    int shared_col = col;
    if constexpr (RegisterUnpack && Bits == 4) shared_col = ((col / 16) ^ (row & 7)) * 16;
    const int start = tile * BK;
    const auto* source = Tiled
        ? tile_row(rb + row, start) + (start % Tile::columns) * Bits / 8 + col
        : p.codes + std::int64_t(rb + row) * code_stride + tile * CodeBytes + col;
    common::cp_async<16,Cache::cg>(&sh.stage.packed.codes[slot][row][shared_col], source);
   }
   for (int i = tid; i < BR * (HighBytes / HighCopy); i += Threads) {
    const int row = i / (HighBytes / HighCopy), col = (i % (HighBytes / HighCopy)) * HighCopy;
    const int start = tile * BK;
    const auto* source = Tiled
        ? tile_row(rb + row, start) + Tile::code_bytes + (start % Tile::columns) / 32 + col
        : p.high + std::int64_t(rb + row) * high_stride + tile * HighBytes + col;
    common::cp_async<HighCopy,Cache::ca>(&sh.stage.packed.high[slot][row][col], source);
   }
  } else {
  for(int i=tid;i<BR*BK/16;i+=Threads){const int r=i/(BK/16),c=i%(BK/16)*16,col=tile*BK+c;
   if constexpr(Bits==8 && !PackedShi){
    common::cp_async_zfill<16,Cache::cg>(&sh.stage.weight[slot][r][pquant_s8_swizzle(r,c)],p.codes+std::int64_t(rb+r)*p.k+col,16);
   }else{
    *reinterpret_cast<uint4*>(&sh.stage.weight[slot][r][pquant_s8_swizzle(r,c)]) =
        Tiled ? decode_packed(tile_row(rb + r, col), tile_row(rb + r, col) + Tile::code_bytes,
                            0, col % Tile::columns, Tile::columns)
              : decode_packed(p.codes,p.high,rb+r,col,p.k);
   }
  }
  }
  for(int i=tid;i<BT*BK/16;i+=Threads){const int t=i/(BK/16),c=i%(BK/16)*16;const bool live=tb+t<p.tokens;
   common::cp_async_zfill<16,Cache::ca>(&sh.stage.x[slot][t][pquant_s8_swizzle(t,c)],a.codes+(std::int64_t(domain)*p.tokens+(live?tb+t:0))*p.k+tile*BK+c,live?16:0);
  }common::cp_commit();
 };
 const int tiles=p.k/BK;
 for(int s=0;s<S;++s)if(s<tiles)stage(s,s);
 int acc[NT][4]={};
 for(int tile=0;tile<tiles;++tile){const int slot=tile%S;
  if(tile+S<=tiles)common::cp_wait<S-1>();else common::cp_wait<0>();__syncthreads();
  if constexpr (StagePacked && !RegisterUnpack) {
   // Expand only the active reduction tile. The next packed tile can be
   // in flight while the current INT8 tile feeds MMA.
   for (int i = tid; i < BR * (BK / 16); i += Threads) {
    const int row = i / (BK / 16), col = (i % (BK / 16)) * 16;
    *reinterpret_cast<uint4*>(&sh.stage.weight[0][row][pquant_s8_swizzle(row,col)]) =
        decode_packed(sh.stage.packed.codes[slot][row],sh.stage.packed.high[slot][row],0,col,BK);
   }
   __syncthreads();
  }
  #pragma unroll
  for(int kk=0;kk<KW;kk+=32){unsigned aw[4];const int r=row_warp*16+(lane&7)+((lane>>3)&1)*8,c=k_warp*KW+kk+(lane>>4)*16;
   if constexpr (RegisterUnpack) {
    // Q4 K32 groups use the same row swizzle as the expanded tile.
    // Each lane reconstructs only the four INT8 fragments it feeds to MMA.
    const int row0=row_warp*16+(lane>>2), kc=k_warp*KW+kk+(lane&3)*4;
    const auto unpack=[&](int row,int col) {
     const int shift=((unsigned)col>>2)&6;
     const int state=(sh.stage.packed.high[slot][row][col/32]>>shift)&3;
     if constexpr (Bits == 4) {
      const int swizzled=(((col/32)^(row&7))*16)+(col/2%16);
      const auto v=*reinterpret_cast<const unsigned short*>(&sh.stage.packed.codes[slot][row][swizzled]);
      return channel_append_four(v,state,4);
     } else {
      const unsigned bit=unsigned(col)*5;
      const auto* ptr=reinterpret_cast<const unsigned short*>(&sh.stage.packed.codes[slot][row][(bit/16)*2]);
      const unsigned two=unsigned(ptr[0]) | (unsigned(ptr[1])<<16);
      return channel_append_four(two >> (bit%16),state,5);
     }
    };
    aw[0]=unpack(row0,kc);
    aw[1]=unpack(row0+8,kc);
    aw[2]=unpack(row0,kc+16);
    aw[3]=unpack(row0+8,kc+16);
   } else common::ldmatrix_x4(aw[0],aw[1],aw[2],aw[3],common::smem_addr(&sh.stage.weight[StagePacked?0:slot][r][pquant_s8_swizzle(r,c)]));
   #pragma unroll
   for(int mt=0;mt<NT;++mt){unsigned b0,b1;const int t=mt*8+(lane&7),xc=k_warp*KW+kk+((lane>>3)&1)*16;
    common::ldmatrix_x2(b0,b1,common::smem_addr(&sh.stage.x[slot][t][pquant_s8_swizzle(t,xc)]));
    common::mma_s8(acc[mt][0],acc[mt][1],acc[mt][2],acc[mt][3],aw[0],aw[1],aw[2],aw[3],b0,b1);
   }
  }
  __syncthreads();if(tile+S<tiles)stage(slot,tile+S);
 }
 #pragma unroll
 for(int mt=0;mt<NT;++mt)for(int j=0;j<4;++j)sh.partial[k_warp][mt*8+(lane&3)*2+(j&1)][row_warp*16+(lane>>2)+(j>=2?8:0)]=acc[mt][j];
 __syncthreads();
 for(int i=tid;i<BT*BR;i+=Threads){const int t=i/BR,r=i%BR;int value=sh.partial[0][t][r];for(int w=1;w<KWarps;++w)value+=sh.partial[w][t][r];if(tb+t<p.tokens){
  if constexpr(!Direct)a.accum[std::int64_t(tb+t)*p.rows+rb+r]=value;
  else {const int row=rb+r,token=tb+t,at=domain*p.tokens+token;float correction=0;
   if constexpr(!PackedShi)
    for (int j = 0; j < a.outliers.counts[at]; ++j) {
     const int pos = at * kPquantOutlierSlots + j, col = a.outliers.columns[pos];
     const auto* packed = Tiled ? tile_row(row, col) : nullptr;
     const auto code = Tiled
         ? channel_code(packed, packed + Tile::code_bytes, 0, col % Tile::columns, Tile::columns, Bits, true, false)
         : channel_code(p.codes, p.high, row, col, p.k, Bits, Bits != 8, false);
     correction = fmaf(float(code), a.outliers.values[pos], correction);
    }
   const float co=__bfloat162float(*pquant_output_scales<PackedShi>(p,row));
   const float scaled=__fmul_rn(float(value),a.scales[at]);
   if constexpr(PackedShi) {
    const float v[1]={scaled*co};
    linear_finish_row(out,ep,row,token,v,1);
   } else {
    out.store(row-row_offset,token,ep.apply(row-row_offset,token,__fadd_rn(scaled,correction)*co));
   }
  }
 }}
}
// Reuse the existing warp-sliced INT8 contraction for balanced packed SHI4.
// Partial products reduce in INT32 before the shared scaling/epilogue.
// The paired output needs both rows before its SwiGLU, so it stages the
// reduced token-by-row accumulators for the paired epilogue.
}
