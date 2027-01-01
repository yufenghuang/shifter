#include "hip/hip_runtime.h"
#pragma once
#include "shifter/kernels/hip/linear/pquant/a8.h"
namespace shifter_native::ops::detail {
inline std::size_t pquant_a16_matrix_bytes(int n,int k,int t) {
    const auto inputs=std::size_t(pquant_domain_count(n))*t*k*2;
    return ((inputs+255)/256)*256+((n==34816||n==1024)?std::size_t(t)*(n/2)*4:0);
}
inline std::size_t pquant_a16_dense_bytes(int n,int k,int t) {
    return std::size_t(n)*k*2 + std::size_t(n)*t*4 +
           std::size_t(std::max(2,pquant_domain_count(n)))*t*k*2 + (4<<20) + 1024;
}
std::size_t pquant_a1s1_pair_bytes(int,int,int,int,int);
void pquant_a1s1_pair(const Tensor&,const Weight&,const Weight&,std::span<const Tensor>,MemoryArena&,hipStream_t);
void pquant_a16_a1s1(const Tensor&,const Weight&,Tensor&,MemoryArena&,hipStream_t,int);
void pquant_a16_g16(const Tensor&,const Weight&,Tensor&,MemoryArena&,hipStream_t,int);
void pquant_a16_dense(const Tensor&,const Weight&,Tensor&,MemoryArena&,hipStream_t,int operation);
void pquant_a16_matrix(const Tensor&,const Weight&,Tensor&,MemoryArena&,hipStream_t,int operation);
void pquant_a16_split(const Tensor&,const Weight&,std::span<const Tensor>,MemoryArena&,hipStream_t);
void prepare_pquant_a16_input(const Tensor&,const Weight&,void*,hipStream_t);
void pquant_a16_gdn(const Tensor&,const Weight&,Tensor&,Tensor&,void*,hipStream_t);
void pquant_native_q4_swiglu(const Tensor&,const Weight&,Tensor&,MemoryArena&,hipStream_t);
} // namespace shifter_native::ops::detail
