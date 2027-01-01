#pragma once
#include "shifter/kernels/cuda/linear/pquant/a8.h"
namespace shifter_native::ops::detail::moe_cuda::groupwise_int {
inline PquantA8Workspace channel_quant_storage(void* base,int assignments,int k) {
 auto* bytes=static_cast<unsigned char*>(base);PquantA8Workspace a{};
 a.codes=reinterpret_cast<signed char*>(bytes);bytes+=std::size_t(assignments)*k;
 a.scales=reinterpret_cast<float*>(bytes);bytes+=std::size_t(assignments)*4;
 a.outliers.counts=reinterpret_cast<int*>(bytes);bytes+=std::size_t(assignments)*4;
 a.outliers.columns=reinterpret_cast<int*>(bytes);bytes+=std::size_t(assignments)*32*4;
 a.outliers.values=reinterpret_cast<float*>(bytes);return a;
}
// Fragment order: inside each 128-column tile, 4-column group G=8t+2s+h is stored at slot 8s+4h+t, which
// lets the direct grouped GEMM decode contiguous weight words while ldmatrix delivers matching operands.
__host__ __device__ constexpr int fragment_column(int c){const int g=(c&127)>>2,t=g>>3,j=g&7;
 return (c&~127)|(((((j>>1)<<3)|((j&1)<<2)|t))<<2)|(c&3);}
// Its shared memory. A kernel that calls it through a function template of a header passes its own: a variable of the callee can get
// external linkage there, and the device linker charges a kernel that uses one with all external shared memory of the library.
struct ChannelQuantShared { float sums[8],peaks[8],threshold,scale;int counts[8],total,slots; };
template<int K,bool Fragment=false,class Value>
__device__ __forceinline__ void channel_quantize_values(Value value,PquantA8Workspace a,int assignment,ChannelQuantShared& shared) {
 const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
 auto& [sums,peaks,threshold,scale,counts,total,slots]=shared;
 float values[K/256];float energy=0;
 #pragma unroll
 for(int i=0;i<K/256;++i){const float v=value(tid+i*256);values[i]=v;energy=fmaf(v,v,energy);}
 for(int d=16;d;d>>=1)energy+=__shfl_down_sync(0xffffffffu,energy,d);
 if(!lane)sums[warp]=energy;__syncthreads();
 if(!tid){float sum=0;for(int i=0;i<8;++i)sum+=sums[i];threshold=6.f*sqrtf(sum/K);}
 __syncthreads();
 for(int iteration=0;iteration<32;++iteration){int count=0;float peak=0;
  for(int i=0;i<K/256;++i){const float v=fabsf(values[i]);if(v>threshold)++count;else peak=fmaxf(peak,v);}
#if __CUDA_ARCH__ >= 800
  count=__reduce_add_sync(0xffffffffu,count);
  peak=__uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(peak)));
  if(!lane){counts[warp]=count;peaks[warp]=peak;}__syncthreads();
  if(!warp){
   const int n=__reduce_add_sync(0xffffffffu,lane<8?counts[lane]:0);
   const float maximum=__uint_as_float(__reduce_max_sync(0xffffffffu,lane<8?__float_as_uint(peaks[lane]):0u));
   if(!lane){total=n;scale=fmaxf(maximum/127.f,1.e-30f);if(n>32)threshold*=2.f;slots=0;}
  }
#else
  for(int d=16;d;d>>=1){count+=__shfl_down_sync(0xffffffffu,count,d);peak=fmaxf(peak,__shfl_down_sync(0xffffffffu,peak,d));}
  if(!lane){counts[warp]=count;peaks[warp]=peak;}__syncthreads();
  if(!tid){total=0;float maximum=0;for(int i=0;i<8;++i){total+=counts[i];maximum=fmaxf(maximum,peaks[i]);}scale=fmaxf(maximum/127.f,1.e-30f);if(total>32)threshold*=2.f;slots=0;}
#endif
  __syncthreads();if(total<=32)break;
 }
 for(int i=0;i<K/256;++i){const int c=tid+i*256;const float v=values[i];const bool out=fabsf(v)>threshold;
  a.codes[std::int64_t(assignment)*K+(Fragment?fragment_column(c):c)]=out?0:static_cast<signed char>(max(-127,min(127,__float2int_rn(v/scale))));
  if(out){const int slot=atomicAdd(&slots,1);a.outliers.columns[assignment*32+slot]=c;a.outliers.values[assignment*32+slot]=v;}
 }
 __syncthreads();if(!tid){
  for(int i=1;i<slots;++i){const int col=a.outliers.columns[assignment*32+i];const float val=a.outliers.values[assignment*32+i];int j=i;while(j>0&&a.outliers.columns[assignment*32+j-1]>col){a.outliers.columns[assignment*32+j]=a.outliers.columns[assignment*32+j-1];a.outliers.values[assignment*32+j]=a.outliers.values[assignment*32+j-1];--j;}a.outliers.columns[assignment*32+j]=col;a.outliers.values[assignment*32+j]=val;}
  a.outliers.counts[assignment]=slots;a.scales[assignment]=scale;
 }

}
template<int K,bool Fragment=false,class Value>
__device__ inline void channel_quantize_values(Value value,PquantA8Workspace a,int assignment) {
 __shared__ ChannelQuantShared shared;
 channel_quantize_values<K,Fragment>(value,a,assignment,shared);
}
// Preserve the eight original warp energy reductions and their final order.
template<int K,bool Fragment=false>
__device__ inline void channel_quantize_warp(float (&v)[K/32],PquantA8Workspace a,int assignment){
 const int lane=threadIdx.x&31;float energy[8]={};
 #pragma unroll
 for(int i=0;i<K/32;++i)energy[i%8]=fmaf(v[i],v[i],energy[i%8]);
 #pragma unroll
 for(int g=0;g<8;++g)for(int d=16;d;d>>=1)energy[g]+=__shfl_down_sync(0xffffffffu,energy[g],d);
 float threshold=0,scale=0; int retained=0;
 if(!lane){float sum=0;for(int g=0;g<8;++g)sum+=energy[g];threshold=6.f*sqrtf(sum/K);}
 threshold=__shfl_sync(0xffffffffu,threshold,0);
 for(int iteration=0;iteration<32;++iteration){int count=0;float peak=0;
  #pragma unroll
  for(int i=0;i<K/32;++i){const float z=fabsf(v[i]);if(z>threshold)++count;else peak=fmaxf(peak,z);}
#if __CUDA_ARCH__ >= 800
  count=__reduce_add_sync(0xffffffffu,count);
  peak=__uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(peak)));
#else
  for(int d=16;d;d>>=1){count+=__shfl_down_sync(0xffffffffu,count,d);peak=fmaxf(peak,__shfl_down_sync(0xffffffffu,peak,d));}
  count=__shfl_sync(0xffffffffu,count,0);peak=__shfl_sync(0xffffffffu,peak,0);
#endif
  retained=count;
  scale=fmaxf(peak/127.f,1.e-30f);
  if(count<=32)break;threshold*=2.f;
 }
 if(!retained) {
  #pragma unroll
  for(int i=0;i<K/32;++i)
   a.codes[std::int64_t(assignment)*K+(Fragment?fragment_column(i*32+lane):i*32+lane)]=static_cast<signed char>(max(-127,min(127,__float2int_rn(v[i]/scale))));
  if(!lane){a.outliers.counts[assignment]=0;a.scales[assignment]=scale;}
  return;
 }
 int slots=0;
 #pragma unroll
 for(int i=0;i<K/32;++i){const int c=i*32+lane;const bool out=fabsf(v[i])>threshold;
  a.codes[std::int64_t(assignment)*K+(Fragment?fragment_column(c):c)]=out?0:static_cast<signed char>(max(-127,min(127,__float2int_rn(v[i]/scale))));
  const unsigned mask=__ballot_sync(0xffffffffu,out);
  if(out){const int pos=assignment*32+slots+__popc(mask&((1u<<lane)-1u));a.outliers.columns[pos]=c;a.outliers.values[pos]=v[i];}
  slots+=__popc(mask);
 }
 if(!lane){a.outliers.counts[assignment]=slots;a.scales[assignment]=scale;}
}
// Biased unsigned base bytes: each lane is signed q + 2^(Bits-1).
template<int Bits>
__device__ __forceinline__ unsigned channel_biased_four(unsigned packed){
 constexpr unsigned mask=(1u<<Bits)-1,sign=(1u<<(Bits-1))*0x01010101u;
 const unsigned expanded=Bits==4?(__byte_perm(packed,packed>>4,0x5140)&0x0f0f0f0fu):
  (packed&mask)|(((packed>>Bits)&mask)<<8)|(((packed>>(2*Bits))&mask)<<16)|(((packed>>(3*Bits))&mask)<<24);
 return expanded^sign;
}
template<int K,int Bits,class Matrix>
__device__ __forceinline__ uint2 channel_biased_eight(Matrix m,int row,int col){
 const auto* base=m.q;
 col=m.element(row,col,K);
 if constexpr(Bits==4){const unsigned v=*reinterpret_cast<const unsigned*>(base+col/2);return {channel_biased_four<Bits>(v&65535u),channel_biased_four<Bits>(v>>16)};}
 else {const unsigned bit=unsigned(col)*Bits;const auto* ptr=reinterpret_cast<const unsigned*>(base+(bit/32)*4);
  const unsigned a=ptr[0],b=ptr[1];const int shift=bit%32,next=shift+4*Bits;
  return {channel_biased_four<Bits>(__funnelshift_r(a,b,shift)),channel_biased_four<Bits>(__funnelshift_r(next<32?a:b,next<32?b:0u,next))};
 }
}
// For W=(2*q+a)*2^s, factor the shared state outside each eight-weight
// dot product: 2^s*(2*dot(q,x)+a*sum(x)). Biased base codes keep byte lanes
// unsigned; subtract their bias using the same shared activation sum.
template<int K,int Rows,int Bits,int Stride,int Width=32,bool Append=false,bool G16=false,bool Decomposed=false,int RowPairs=1,class Matrix>
__device__ __forceinline__ void channel_cached_dot_bits(Matrix m,int row,int assignment,PquantA8Workspace a,float (&result)[Rows]) {
 const auto output_row=[&](int r){if constexpr(RowPairs>1)return row+r/2+(r%2)*Stride;else return row+r*Stride;};
 const int lane=threadIdx.x&(Width-1);const unsigned mask=__activemask();int accum[Rows]={},second[Rows]={};
 #pragma unroll 2
 for(int col=lane*8;col<K;col+=Width*8){const int2 x=*reinterpret_cast<const int2*>(a.codes+std::int64_t(assignment)*K+col);
  if constexpr(Decomposed && Append&&!G16&&Bits<8&&Rows<8){
   const int sum=__dp4a(0x01010101,x.x,__dp4a(0x01010101,x.y,0));
   #pragma unroll
   for(int r=0;r<Rows;++r){const int rr=output_row(r);const auto q=channel_biased_eight<K,Bits>(m,rr,col);
    const int state=(m.r[m.element(rr,col,K)/32]>>((unsigned(col)%32)/8*2))&3;
    const int dot=__dp4a(int(q.x),x.x,__dp4a(int(q.y),x.y,0));
    accum[r]+=(2*dot+((state&1)-(1<<Bits))*sum)*(1<<(state>>1));
   }
  }else{
  #pragma unroll
  for(int r=0;r<Rows;++r){const auto word=m.eight(output_row(r),col,K,Bits,Append,G16);
   accum[r]=__dp4a(int(word.x),x.x,accum[r]);
   second[r]=__dp4a(int(word.y),x.y,second[r]);
  }
  }
 }
 #pragma unroll
 for(int r=0;r<Rows;++r){accum[r]+=second[r];
#if __CUDA_ARCH__ >= 800
  if constexpr(Width==32)accum[r]=__reduce_add_sync(mask,accum[r]);
  else
#endif
  for(int d=Width/2;d;d>>=1)accum[r]+=__shfl_down_sync(mask,accum[r],d,Width);
  float sparse=0;
  for(int j=lane;j<32;j+=Width)if(j<a.outliers.counts[assignment]){const int at=assignment*32+j;const float v=float(m.code(output_row(r),a.outliers.columns[at],K,Bits,Append,G16))*a.outliers.values[at];if(j==lane)sparse=v;else sparse+=v;}
  // A single protected column already belongs to lane zero. For larger
  // sets retain the original FP32 summation tree and cancellation order.
  if(a.outliers.counts[assignment]>1)
   for(int d=Width/2;d;d>>=1)sparse+=__shfl_down_sync(mask,sparse,d,Width);
  if(!lane){
   const auto* co=m.scales+std::int64_t((output_row(r))/128)*(128+K);
   result[r]=(float(accum[r])*a.scales[assignment]+sparse)*__bfloat162float(co[(output_row(r))%128]);
  }
 }
}
template<int K,int Rows,int Stride=1,int Width=32,class Matrix>
__device__ inline void channel_cached_dot(Matrix m,int row,int bits,int assignment,PquantA8Workspace a,float (&result)[Rows]) {
 const auto run=[&]<bool Append,bool G16>(){
 if(bits==4)channel_cached_dot_bits<K,Rows,4,Stride,Width,Append,G16>(m,row,assignment,a,result);
 else if(bits==5)channel_cached_dot_bits<K,Rows,5,Stride,Width,Append,G16>(m,row,assignment,a,result);
 else if(bits==6)channel_cached_dot_bits<K,Rows,6,Stride,Width,Append,G16>(m,row,assignment,a,result);
 else channel_cached_dot_bits<K,Rows,8,Stride,Width,false,false>(m,row,assignment,a,result);
 };
 if(m.g16)run.template operator()<true,true>();else if(m.append)run.template operator()<true,false>();else run.template operator()<false,false>();
}

}
