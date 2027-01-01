#include "hip/hip_runtime.h"
#pragma once
#include "shifter/kernels/hip/common/quant/channel_int.cuh"
namespace shifter_native::ops::detail {
// Exact widening of corrected G16 integer values to BF16, without an S8
// intermediate. Base, gain, offset and result are all exactly representable.
// Eight-code callers are aligned to eight logical weights.
template<int Bits>
__device__ __forceinline__ uint4 channel_g16_bf16_eight(
    const unsigned char* codes,const unsigned char* metadata,int row,int col,int k){
 static_assert(Bits==4||Bits==5);
 const auto index=std::int64_t(row)*k+col;
 const int state=(metadata[index/32]>>((col/16%2)*4))&15,shift=state>>2;
 const unsigned gain=0x3f80u+((2+shift-(Bits-3))<<7);
 const unsigned offset=__bfloat16_as_ushort(__int2bfloat16_rn(((state&3)<<shift)>>(Bits-3)));
 const unsigned gains=gain|(gain<<16),offsets=offset|(offset<<16);
 constexpr unsigned bias=(0x4300u+(1u<<(Bits-1)))*0x00010001u;
 unsigned words[2];
 if constexpr(Bits==4){const unsigned v=*reinterpret_cast<const unsigned*>(codes+index/2);words[0]=v&65535u;words[1]=v>>16;}
 else {const auto bit=index*5;const auto* source=reinterpret_cast<const unsigned short*>(codes+(bit/16)*2);const unsigned a=source[0],b=source[1],c=source[2];words[0]=(a|(b<<16))>>(bit%16);words[1]=(b|(c<<16))>>((bit%16)+4);}
 unsigned result[4];
 #pragma unroll
 for(int i=0;i<4;++i){
  const unsigned v=words[i/2]>>((i%2)*2*Bits);
  const unsigned raw=(v&((1u<<Bits)-1))|(((v>>Bits)&((1u<<Bits)-1))<<16);
  const unsigned bits=(raw^((1u<<(Bits-1))*0x00010001u))|0x43004300u;
  const auto base=__hsub2(*reinterpret_cast<const __hip_bfloat162*>(&bits),*reinterpret_cast<const __hip_bfloat162*>(&bias));
  const auto value=__hfma2(base,*reinterpret_cast<const __hip_bfloat162*>(&gains),*reinterpret_cast<const __hip_bfloat162*>(&offsets));
  result[i]=*reinterpret_cast<const unsigned*>(&value);
 }
 return make_uint4(result[0],result[1],result[2],result[3]);
}
}
