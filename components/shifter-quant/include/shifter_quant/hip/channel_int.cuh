#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <hip/hip_bf16.h>
#include <cstdint>
namespace shifter_native::ops::detail {
__device__ __forceinline__ int channel_g8_int4(const unsigned char* q,const unsigned char* r,int row,int col,int k) {
 const int a=(q[std::int64_t(row)*k/2+col/2]>>((col&1)*4))&15;
 const int b=(r[std::int64_t(row)*k/16+col/16]>>(((col/8)&1)*4))&15;
 return max(-128,min(127,16*((a^8)-8)+((b^8)-8)));
}
__device__ __forceinline__ int channel_code(const unsigned char* q,const unsigned char* r,int row,int col,int k,int bits,bool append=false,bool g16=false) {
    if(bits==8)return reinterpret_cast<const signed char*>(q)[std::uint64_t(row)*k+col];
    if(g16){
      // G16 rows are byte-aligned (K is a multiple of 512). Separate the row
      // address from the column bit position so sparse correction uses 32-bit
      // column arithmetic, while retaining 64-bit matrix addresses.
      const auto row_base=std::uint64_t(row)*k;
      const auto* qr=q+row_base*bits/8;
      const unsigned bit=unsigned(col)*bits;
      unsigned word=qr[bit/8];if((bit%8)+bits>8)word|=unsigned(qr[bit/8+1])<<8;
      const int raw=(word>>(bit%8))&((1<<bits)-1),base=(raw^(1<<(bits-1)))-(1<<(bits-1));
      const int state=(r[row_base/32+unsigned(col)/32]>>((unsigned(col)%32)/16*4))&15;
      return ((4*base+(state&3))*(1<<(state>>2)))>>(bits-3);
    }
    const std::uint64_t bit=(std::uint64_t(row)*k+col)*bits;
    unsigned word=q[bit/8];
    if((bit%8)+bits>8)word|=unsigned(q[bit/8+1])<<8;
    const int raw=(word>>(bit%8))&((1<<bits)-1);
    const int base=(raw^(1<<(bits-1)))-(1<<(bits-1));
    const auto g=std::uint64_t(row)*(k/8)+col/8;
    const int rawr=(r[g/4]>>((g%4)*2))&3;
    if(append)return (2*base+(rawr&1))*(1<<(rawr>>1));
    const int value=4*base+((rawr^2)-2);
    return bits==4?max(-32,min(31,value)):bits==6?max(-128,min(127,value)):value;
}
// All supported codes have a shared correction in [-2,1]. Biased bytes
// avoid cross-byte carries and need only the format's lower-end clamp.
__device__ __forceinline__ unsigned channel_clamp_low_two(unsigned value,bool full_byte) {
 const unsigned guard=((full_byte?(value&0x7f7f7f7fu):value)+0x7e7e7e7eu)|(full_byte?value:0u);
 const unsigned low=(~guard&0x80808080u)>>7;
 return (value&~low)|(low<<1);
}
__device__ __forceinline__ unsigned channel_unpack_four(unsigned packed,int correction,int bits) {
 if(bits==4){
  const unsigned expanded=__byte_perm(packed,packed>>4,0x5140)&0x0f0f0f0fu;
  const unsigned biased=((expanded^0x08080808u)<<2)+unsigned(correction+2)*0x01010101u;
  return (channel_clamp_low_two(biased,false)+0x5e5e5e5eu)^0x80808080u;
 }
 const unsigned mask=(1u<<bits)-1;
 const unsigned expanded=(packed&mask)|(((packed>>bits)&mask)<<8)|(((packed>>(2*bits))&mask)<<16)|(((packed>>(3*bits))&mask)<<24);
 if(bits==5)return (((expanded^0x10101010u)<<2)+unsigned(correction+64)*0x01010101u)^0x80808080u;
 const unsigned biased=((expanded^0x20202020u)<<2)+unsigned(correction+2)*0x01010101u;
 return (channel_clamp_low_two(biased,true)-0x02020202u)^0x80808080u;
}
// Packed signed nibble expansion adapted from NInfer's PQuant G4 decoder.
__device__ __forceinline__ unsigned channel_msb_four(unsigned packed,int state,int bits) {
 const unsigned mask=(1u<<bits)-1;
 const unsigned expanded=bits==4 ? (__byte_perm(packed,packed>>4,0x5140)&0x0f0f0f0fu) :
     (packed&mask)|(((packed>>bits)&mask)<<8)|(((packed>>(2*bits))&mask)<<16)|(((packed>>(3*bits))&mask)<<24);
 const int shift=state>>2,drop=bits-3,gain_shift=2+shift-drop;
 const int offset=((state&3)*(1<<shift))>>drop;
 const unsigned sign=(1u<<(bits-1))*0x01010101u;
 // Biased lanes stay in [0,255]; neither shift nor add crosses a byte.
 const unsigned bias=unsigned(128-((1<<(bits-1))<<gain_shift)+offset)*0x01010101u;
 return (((expanded^sign)<<gain_shift)+bias)^0x80808080u;
}
template<int Bits>
__device__ __forceinline__ uint4 channel_g16_sixteen(const unsigned char* q,const unsigned char* r,int row,int col,int k){
 const auto index=std::int64_t(row)*k+col;const int state=(r[index/32]>>((col%32)/16*4))&15;
 unsigned words[4];
 if constexpr(Bits==4){const auto v=*reinterpret_cast<const uint2*>(q+index/2);words[0]=v.x&65535u;words[1]=v.x>>16;words[2]=v.y&65535u;words[3]=v.y>>16;}
 else {const auto* src=reinterpret_cast<const unsigned short*>(q+index*5/8);const unsigned a=src[0],b=src[1],c=src[2],d=src[3],e=src[4];words[0]=a|(b<<16);words[1]=(b|(c<<16))>>4;words[2]=(c|(d<<16))>>8;words[3]=(d|(e<<16))>>12;}
 return make_uint4(channel_msb_four(words[0],state,Bits),channel_msb_four(words[1],state,Bits),channel_msb_four(words[2],state,Bits),channel_msb_four(words[3],state,Bits));
}
// G8 A1S1: four independent biased byte lanes, exact append then shift.
template<int Center = 128>
__device__ __forceinline__ unsigned channel_append_four(unsigned packed,int state,int bits) {
 static_assert(Center == 64 || Center == 128);
 const unsigned mask=(1u<<bits)-1;
 const unsigned lanes=bits==4?(__byte_perm(packed,packed>>4,0x5140)&0x0f0f0f0fu):
     (packed&mask)|(((packed>>bits)&mask)<<8)|(((packed>>(2*bits))&mask)<<16)|(((packed>>(3*bits))&mask)<<24);
 const int shift=state>>1,gain=1+shift;
 const unsigned sign=(1u<<(bits-1))*0x01010101u;
 const unsigned bias=unsigned(Center-((1<<(bits-1))<<gain)+((state&1)<<shift))*0x01010101u;
 const unsigned biased = ((lanes^sign)<<gain)+bias;
 if constexpr (Center == 128) return biased ^ 0x80808080u;
 else return biased;
}
__device__ __forceinline__ unsigned channel_four(const unsigned char* q,const unsigned char* r,int row,int col,int k,int bits,bool append=false,bool g16=false) {
 if(g16 && (bits==4||bits==5)) {
  const auto group=std::int64_t(row)*(k/16)+col/16;
  const int state=(r[group/2]>>((group%2)*4))&15;
  const auto bit=(std::int64_t(row)*k+col)*bits;
  const auto* source=reinterpret_cast<const unsigned short*>(q+(bit/16)*2);
  unsigned packed=source[0];if(bits==5)packed|=unsigned(source[1])<<16;
  return channel_msb_four(packed>>(bit%16),state,bits);
 }
 if(append){
  const auto index=std::int64_t(row)*k+col,bit=index*bits;
  const int state=(r[index/32]>>((col%32)/8*2))&3;
  const auto* source=reinterpret_cast<const unsigned short*>(q+(bit/16)*2);
  unsigned packed=source[0];if(bits!=4)packed|=unsigned(source[1])<<16;
  return channel_append_four(packed>>(bit%16),state,bits);
 }
 const auto index=std::int64_t(row)*k+col;
 if(bits==8)return *reinterpret_cast<const unsigned*>(q+index);
 const auto group=std::int64_t(row)*(k/8)+col/8;
 const int rawr=(r[group/4]>>((group%4)*2))&3,correction=(rawr^2)-2;
 // Four-code callers are aligned to four logical weights. The 5/6-bit
 // window therefore fits in two aligned halfword loads, including the tail.
 const auto bit=index*bits;
 const auto* source=reinterpret_cast<const unsigned short*>(q+(bit/16)*2);
 unsigned packed=source[0];
 if(bits!=4)packed|=unsigned(source[1])<<16;
 packed>>=bit%16;
 return channel_unpack_four(packed,correction,bits);
}
// An eight-weight group is naturally aligned for a single INT4 word read.
template<int AppendCenter = 128>
__device__ __forceinline__ uint2 channel_eight(const unsigned char* q,const unsigned char* r,int row,int col,int k,int bits,bool append=false,bool g16=false,bool streaming=false) {
 if(g16&&(bits==4||bits==5)){
  const auto index=std::int64_t(row)*k+col;const int state=(r[index/32]>>((col%32)/16*4))&15;
  if(bits==4){const unsigned packed=*reinterpret_cast<const unsigned*>(q+index/2);return {channel_msb_four(packed&65535u,state,4),channel_msb_four(packed>>16,state,4)};}
  const auto bit=index*5;const auto* source=reinterpret_cast<const unsigned short*>(q+(bit/16)*2);const unsigned a=source[0],b=source[1],c=source[2];
  return {channel_msb_four((a|(b<<16))>>(bit%16),state,5),channel_msb_four((b|(c<<16))>>((bit%16)+4),state,5)};
 }
 if(append){
  const auto index=std::uint64_t(row)*k+col;
  const int state=((streaming?__ldcs(r+index/32):r[index/32])>>((unsigned(col)>>2)&6u))&3;
  if(bits==4){const auto* ptr=reinterpret_cast<const unsigned*>(q+index/2);const auto v=streaming?__ldcs(ptr):*ptr;return {channel_append_four<AppendCenter>(v&65535u,state,4),channel_append_four<AppendCenter>(v>>16,state,4)};}
  const auto bit=index*bits;const auto* ptr=reinterpret_cast<const unsigned*>(q+(bit/32)*4);
  const unsigned a=streaming?__ldcs(ptr):ptr[0],b=streaming?__ldcs(ptr+1):ptr[1];const int shift=bit%32,next=shift+4*bits;
  const unsigned lo=__funnelshift_r(a,b,shift),hi=__funnelshift_r(next<32?a:b,next<32?b:0u,next);
  return {channel_append_four<AppendCenter>(lo,state,bits),channel_append_four<AppendCenter>(hi,state,bits)};
 }
 const auto index=std::int64_t(row)*k+col;
 if(bits==8)return *reinterpret_cast<const uint2*>(q+index);
 if(bits==4){
  const unsigned packed=*reinterpret_cast<const unsigned*>(q+index/2);
  const auto group=std::int64_t(row)*(k/8)+col/8;
  const int raw=(r[group/4]>>((group%4)*2))&3,correction=(raw^2)-2;
  return {channel_unpack_four(packed&65535u,correction,4),channel_unpack_four(packed>>16,correction,4)};
 }
 const auto bit=index*bits;
 const auto* source=reinterpret_cast<const unsigned short*>(q+(bit/16)*2);
 const unsigned a=source[0],b=source[1],c=source[2];
 const auto group=std::int64_t(row)*(k/8)+col/8;
 const int raw=(r[group/4]>>((group%4)*2))&3,correction=(raw^2)-2;
 return {channel_unpack_four((a|(b<<16))>>(bit%16),correction,bits),
         channel_unpack_four((b|(c<<16))>>((bit%16)+4*bits-16),correction,bits)};
}
__device__ __forceinline__ float channel_value(const unsigned char* q,const unsigned char* r,const __hip_bfloat16* scales,int row,int col,int k,int bits,bool append=false,bool g16=false) {
    const auto* s=scales+std::int64_t(row/128)*(128+k);
    return float(channel_code(q,r,row,col,k,bits,append,g16))*__bfloat162float(s[row%128])*__bfloat162float(s[128+col]);
}
}
