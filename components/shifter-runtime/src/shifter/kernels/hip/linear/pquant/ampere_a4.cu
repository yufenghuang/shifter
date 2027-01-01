#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
// Ampere baseline: identical static SHI4 quantization, two native S4 products.
// E0M3 encodes integers -7..7 in sign/magnitude; MMA S4 uses two's complement.
#include "shifter/kernels/hip/linear/pquant/a4.h"
#include "shifter/recipes/types/hip/native/core/buffer.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include <stdexcept>
#include "shifter_quant/hip/static_shi4_s4.cuh"
namespace shifter_native::ops::detail {
namespace {
using namespace ampere_shi4;
template<class Arena> Scratch allocate(Arena& arena,int n,int k,int t) {
 auto bytes=[&](size_t count){return arena.alloc_bytes(count,256).data;};
 const auto sizes = scratch_sizes(n, k, t, n == 34816 ? 2 : 1);
 return {static_cast<float*>(bytes(sizes[0])), static_cast<float*>(bytes(sizes[1])),
         static_cast<float*>(bytes(sizes[2])), static_cast<unsigned char*>(bytes(sizes[3]))};
}
[[noreturn]] void unsupported(){throw std::runtime_error("Ampere: this legacy E0M3/triple projection is not implemented; select static SHI4 two-product policy");}
}
std::size_t shi4_static_workspace_bytes(int n,int k,int t){WorkspaceLayoutBuilder b;allocate(b,n,k,t);return b.peak_bytes()+256;}
void shi4_static_projection(const Tensor& x,const Weight& w,Tensor& y,MemoryArena& arena,hipStream_t stream,int op){
 if(w.qtype!=QType::PQ_INT4_G8_INT4_BF16||!w.rotation_signs||w.shi_clipping[0]<=0||op<0||op>2||w.k%512||w.n%128)throw std::invalid_argument("Ampere SHI4: incompatible operands");
 auto scope=arena.scope();int t=x.ne[1],domains=w.n==34816?2:1;auto s=allocate(arena,w.n,w.k,t);
 CUDA_CHECK(launch(static_cast<const __hip_bfloat16*>(x.data),
     static_cast<const __hip_bfloat16*>(w.rotation_signs), static_cast<const unsigned char*>(w.qdata),
     static_cast<const unsigned char*>(w.qhigh), static_cast<const __hip_bfloat16*>(w.scales),
     static_cast<__hip_bfloat16*>(y.data), s, w.n, w.k, t, domains, w.shi_clipping[0],
     w.shi_clipping[1], op, stream));
}
std::size_t pquant_g8_double_bytes(int n,int k,int t){return shi4_static_workspace_bytes(n,k,t);}
void pquant_g8_double(const Tensor&,const Weight&,Tensor&,MemoryArena&,hipStream_t,int){unsupported();}
void pquant_a4(const Tensor&,const Weight&,Tensor&,MemoryArena&,hipStream_t,int){unsupported();}
std::size_t shi4_three_workspace_bytes(int n,int k,int t){return shi4_static_workspace_bytes(n,k,t);}
void shi4_three_projection(const Tensor&,const Weight&,Tensor&,MemoryArena&,hipStream_t,int){unsupported();}
void shi4_three_projection_with_clipping(const Tensor&,const Weight&,Tensor&,MemoryArena&,hipStream_t,int,float,float){unsupported();}
bool shi4_three_plane_operands(const Weight&, int) { return false; }
DeviceBuffer shi4_three_prepare(const Weight&,hipStream_t){unsupported();}

}
