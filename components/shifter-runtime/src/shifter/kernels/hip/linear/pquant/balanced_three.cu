// SPDX-License-Identifier: Apache-2.0
#include "shifter/kernels/hip/linear/pquant/balanced_three.h"
#include "shifter_quant/hip/balanced_three_launch.cuh"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/layout.h"
#include <stdexcept>
namespace shifter_native::ops::detail {
namespace balanced_three {
template<class Arena> Scratch allocate(Arena& arena,int n,int k,int t,int domains,bool needs_gate){
 const int kc=(k/8+255)/256*256,kt=k+2*kc;
 auto bytes=[&](size_t count){return arena.alloc_bytes(count,256).data;};
 return {(unsigned char*)bytes(size_t(domains)*t*kt/2),(float*)bytes(size_t(domains)*3*t*4),needs_gate ? static_cast<float*>(bytes(size_t(n/2)*t*sizeof(float))) : nullptr};
}
void validate(const Weight& w) {
    const auto aligned = [](const void* pointer) {
        return pointer && reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0;
    };
    const bool valid_layout = w.layout == QuantLayout::PquantChannelM128 ||
                             (w.layout == kBalancedTiledLayout && w.shi_three_aux);
    if (!valid_layout || w.qtype != QType::PQ_INT4_G8_INT4_BF16 ||
        w.ndim != 2 || w.n <= 0 || w.n % 128 || w.k <= 0 || w.k % 512 || w.k > 32768 ||
        w.shape[0] != w.n || w.shape[1] != w.k ||
        w.padded_shape[0] != w.n || w.padded_shape[1] != w.k ||
        w.scale_dtype != DType::BF16 || (w.scale_nb[1] != 256 && w.scale_nb[1] != 2LL * (128 + w.k)) ||
        !aligned(w.qdata) || !aligned(w.qhigh) || !aligned(w.scales) ||
        !aligned(w.pre_rotation_scales) || !aligned(w.rotation_signs))
        throw std::invalid_argument("balanced 3P requires packed SHI4 G8 H512 operands");
}
}
bool supports_balanced_three_stage_wide(const Weight& w, int operation, int max_tokens,
                                        const hipDeviceProp_t& device) {
    using namespace balanced_three;
    if (device.major < 8 || max_tokens < wide_min_tokens ||
        w.qtype != QType::PQ_INT4_G8_INT4_BF16 || w.layout != QuantLayout::PquantChannelM128 ||
        !w.pre_rotation_scales || w.scale_nb[1] != 256 || w.n <= 0 || w.n % BalancedTile::Rows)
        return false;
    if (operation == 2)
        return w.k == 5120 && (w.n / 2) % BalancedTile::Rows == 0 && w.scale_ne[3] == w.n / 2 &&
               device.sharedMemPerBlockOptin >= sizeof(PairedSwiGluShared<ThreeStageWideSchedule>);
    return operation == 1 && w.k == 17408 && w.scale_ne[3] == w.n &&
           device.sharedMemPerBlock >= sizeof(ProductOperands<ThreeStageWideSchedule, 1>);
}
void prepare_balanced_tiled_weight(Weight& w, void* scratch, std::size_t bytes, hipStream_t stream) {
    balanced_three::validate(w);
    const auto elements = std::size_t(w.n)*w.k;
    const auto base_bytes = elements/2, high_bytes = elements/16;
    const auto* base = static_cast<const unsigned char*>(w.qdata);
    const auto* high = static_cast<const unsigned char*>(w.qhigh);
    if (w.layout != QuantLayout::PquantChannelM128 || !w.shi_three_aux ||
        base != w.payload || high != base+base_bytes || w.payload_bytes < base_bytes+high_bytes ||
        !scratch || bytes < base_bytes+high_bytes)
        throw std::invalid_argument("balanced tiling requires complete, prepared packed planes");
    const dim3 grid(w.n/BalancedTile::Rows,w.k/BalancedTile::Columns);
    auto* dest = static_cast<unsigned char*>(scratch);
    pack_balanced_tiles<2><<<grid,128,0,stream>>>(base,dest,w.k);
    pack_balanced_tiles<16><<<grid,128,0,stream>>>(high,dest+base_bytes,w.k);
    CUDA_CHECK(hipGetLastError());
    CUDA_CHECK(hipMemcpyAsync(const_cast<unsigned char*>(base), dest, base_bytes+high_bytes,
                               hipMemcpyDeviceToDevice,stream));
    w.layout = kBalancedTiledLayout;
}
DeviceBuffer balanced_three_prepare(const Weight& w,hipStream_t stream){
 balanced_three::validate(w);
 int device;CUDA_CHECK(hipGetDevice(&device));
 DeviceBuffer aux(Device::cuda(device),size_t(w.n)*w.k/16+size_t(w.n)*sizeof(float));
 balanced_three::full_weight_sum<<<w.n,512,size_t(w.k/8)*sizeof(float),stream>>>((const unsigned char*)w.qdata,(const unsigned char*)w.qhigh,(unsigned char*)aux.data(),w.n,w.k,4);
 CUDA_CHECK(hipGetLastError());return aux;
}
std::size_t balanced_three_workspace_bytes(int n,int k,int t){WorkspaceLayoutBuilder b;balanced_three::allocate(b,n,k,t,2,true);return b.peak_bytes()+256;}
void balanced_three_projection(const Tensor& x,const Weight& w,Tensor& y,MemoryArena& arena,hipStream_t stream,int op){
 using namespace balanced_three;validate(w);
 if(!w.shi_three_aux||op<0||op>2)throw std::invalid_argument("balanced 3P requires prepared model-owned auxiliary");
 const bool compact=w.scale_nb[1]==256;
 // The compact layout carries the row extent of a scale domain. An
 // expanded gate/up view receives the domain boundary from its fused role.
 const int domain_rows=compact?w.scale_ne[3]:(op==2?w.n/2:w.n);
 if(domain_rows<=0||w.n%domain_rows||w.n/domain_rows>2||domain_rows%128)throw std::invalid_argument("balanced 3P domain geometry");
 auto scope = arena.scope();
 const ProjectionOperands operands{w.qdata, w.qhigh, w.shi_three_aux, w.scales,
     w.pre_rotation_scales, w.rotation_signs, w.shi_three_base_clip, w.shi_three_sum_clip,
     w.n, w.k, w.layout == kBalancedTiledLayout, w.shi_three_stage_wide};
 launch_projection(static_cast<const bf*>(x.data), operands, static_cast<bf*>(y.data),
     x.ne[1], domain_rows, compact, op, stream, [&](bool needs_gate) {
         return allocate(arena, w.n, w.k, x.ne[1], w.n / domain_rows, needs_gate);
     });
}
}
