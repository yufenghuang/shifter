#pragma once
#include "shifter/recipes/types/cuda/native/core/layout.h"
#include "shifter/kernels/cuda/linear/pquant/dispatch.h"
namespace shifter_native::ops::detail {
// Prepared activation/correction operands are transient, caller-owned, and included in
// the public operator capacity. Persistent fitted codes/scales are never changed.
struct PquantA4Workspace {
    std::uint8_t *activation,*correction_activation,*weights,*correction_weights;
    float *activation_scales,*correction_scales;
};
template<class Arena>
PquantA4Workspace allocate_pquant_a4(Arena& ws,int n,int k,int t) {
    const int domains=n==34816?2:1;
    const auto bytes=[&](std::size_t count){return ws.alloc_bytes(count,256).data;};
    PquantA4Workspace a{};
    a.activation=static_cast<std::uint8_t*>(bytes(std::size_t(domains)*t*k/2));
    a.correction_activation=static_cast<std::uint8_t*>(bytes(std::size_t(domains)*t*k/8));
    // Base weights borrow the immutable artifact codes; conversion is register-local.
    a.weights=nullptr;
    a.correction_weights=static_cast<std::uint8_t*>(bytes(std::size_t(n)*k/8));
    a.activation_scales=static_cast<float*>(bytes(std::size_t(domains)*t*4));
    a.correction_scales=static_cast<float*>(bytes(std::size_t(domains)*t*4));
    return a;
}
#ifdef SHIFTER_NATIVE_PQUANT_TRIPLE_A4
std::size_t pquant_triple_bytes(int,int,int);
inline std::size_t pquant_a4_bytes(int n,int k,int t){return pquant_triple_bytes(n,k,t);}
#elif defined(SHIFTER_NATIVE_PQUANT_DOUBLE_A4)
std::size_t pquant_double_bytes(int,int,int);
inline std::size_t pquant_a4_bytes(int n,int k,int t){return pquant_double_bytes(n,k,t);}
#else
inline std::size_t pquant_a4_bytes(int n,int k,int t) {
    WorkspaceLayoutBuilder b;allocate_pquant_a4(b,n,k,t);return b.peak_bytes();
}
#endif
void pquant_e0_fused(const PquantA4Workspace&,const Weight&,void*,int,int,cudaStream_t);
std::size_t pquant_g8_double_bytes(int n,int k,int tokens);
void pquant_g8_double(const Tensor&,const Weight&,Tensor&,MemoryArena&,cudaStream_t,int operation);
void pquant_a4(const Tensor&,const Weight&,Tensor&,MemoryArena&,cudaStream_t,int operation);
} // namespace shifter_native::ops::detail

namespace shifter_native::ops::detail {
std::size_t shi4_static_workspace_bytes(int,int,int);
void shi4_static_projection(const Tensor&,const Weight&,Tensor&,MemoryArena&,cudaStream_t,int);
}

namespace shifter_native::ops::detail {
bool shi4_three_plane_operands(const Weight&, int operation);
std::size_t shi4_three_workspace_bytes(int,int,int);
void shi4_three_projection(const Tensor&,const Weight&,Tensor&,MemoryArena&,cudaStream_t,int);
}
