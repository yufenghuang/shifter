#pragma once
#include "shifter_quant/cuda/packed_activation_operands.h"
#include "shifter/kernels/cuda/linear/pquant/dispatch.h"
#include "shifter/recipes/types/cuda/native/core/layout.h"
#include <cstdlib>
namespace shifter_native::ops::detail {
inline int pquant_domain_count(int rows) { return rows==34816||rows==16384||rows==12288||rows==1024 ? 2 : rows==14336||rows==9216 ? 4 : 1; }
inline PquantDomains pquant_domains(int rows, bool shared_input_scales = false) {
    if (shared_input_scales) return {};
    if(rows==1024)return {2,{0,512,0,0}};
    if(rows==12288)return {2,{0,8192,0,0}};
    if(rows==9216)return {4,{0,4096,4608,8704}};
    if(rows==34816)return {2,{0,17408,0,0}};
    if(rows==16384)return {2,{0,10240,0,0}};
    if(rows==14336)return {4,{0,6144,7168,13312}};
    return {};
}
// Prepared execution selects this policy on its host thread before dispatch.
// Capacity planning and graph preparation use the same value.
bool pquant_int8_outlier_protection();
// Shared activation-precision policy for scoring and top-k.
// Complete-Op crossover for raw INT8 projections. This selector owns both
// workspace planning and execution: a non-null accumulator selects dense GEMM.
inline bool pquant_a8_dense_product(int rows,int k,int tokens) {
    // Large-K dense projections cross over earlier than the compact expert shapes.
    if(tokens>=128 || (k>=5120 && tokens>=33))return true;
    if((k==2048 || k==512 || k==4096) && tokens>=17)return true;
    if(rows==5120 && (k==6144 || k==17408))return tokens>=17;
    if(rows==16384 && k==5120)return tokens>=32;
    if(rows==34816 && k==5120)return tokens>32;
    return false;
}
// Both modes share dense products, dispatch, and native output boundaries.
// Protection adds only explicit sparse-list and coalesced correction workspace.
enum class A8Protection { Eligible, Disabled };

template<class Arena>
PquantA8Workspace allocate_pquant_a8(Arena& ws,int rows,int k,int tokens,bool dense=false,int domain_count=-1,bool native=false,
                                    A8Protection protection=A8Protection::Eligible, bool staged_weights=false) {
    const int domains=domain_count<0?pquant_domain_count(rows):domain_count;
    auto codes=ws.alloc_bytes(std::size_t(domains)*tokens*k,256);
    auto scales=ws.alloc_bytes(std::size_t(domains)*tokens*sizeof(float),256);
    PquantA8Workspace a{static_cast<signed char*>(codes.data),static_cast<float*>(scales.data)};
    const bool protect=protection == A8Protection::Eligible && dense && (pquant_int8_outlier_protection() || k==2048 || k==512 || k==4096);
    if(protect) {
        const auto count=std::size_t(domains)*tokens;
        a.outliers.counts=static_cast<int*>(ws.alloc_bytes(count*sizeof(int),256).data);
        a.outliers.columns=static_cast<int*>(ws.alloc_bytes(count*kPquantOutlierSlots*sizeof(int),256).data);
        a.outliers.values=static_cast<float*>(ws.alloc_bytes(count*kPquantOutlierSlots*sizeof(float),256).data);
    }
    if(dense && (native || pquant_a8_dense_product(rows,k,tokens))) {
        a.accum=static_cast<int*>(ws.alloc_bytes(std::size_t(rows)*tokens*sizeof(int),256).data);
        if(!native)a.blas_workspace=ws.alloc_bytes(4*1024*1024,256).data;
        // Large-K weights already expanded into scratch favor direct gathers
        // on portable CUDA. Resident INT8 keeps the coalesced correction path.
        const bool transpose = (k < 5120 && tokens >= 32) ||
                               (tokens >= 128 && (!staged_weights || SHIFTER_NATIVE_HAS_TMA));
        if (protect && transpose)
            a.transposed = static_cast<signed char*>(ws.alloc_bytes(std::size_t(rows) * k, 256).data);
    }
    return a;
}
inline std::size_t pquant_a8_bytes(int rows,int k,int tokens,bool dense=false,
                                    A8Protection protection=A8Protection::Eligible) {
    WorkspaceLayoutBuilder b;allocate_pquant_a8(b,rows,k,tokens,dense,-1,false,protection);return b.peak_bytes();
}
void quantize_pquant_a8(const Tensor&,const Weight&,const float*,PquantA8Workspace,cudaStream_t);

}
