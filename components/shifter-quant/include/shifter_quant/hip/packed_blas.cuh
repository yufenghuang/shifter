#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/hip/blas_gemm.h"
#include "shifter_quant/hip/packed_activation_operands.h"
#include "shifter_quant/hip/packed_projection_operands.cuh"
#include <hipblaslt/hipblaslt.h>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>

namespace shifter_native::ops::detail::packed_blas {
inline void check(hipblasStatus_t status) {
    if(status!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error("pquant INT8 cuBLAS failed: "+std::to_string(int(status)));
}
// Host-only descriptor cache; operand and library scratch remain caller-owned.
// Prefer measured tile families, falling back to the established GEMM when a
// library/device does not offer the requested tile. No data-dependent tuning.
struct S8Choice { int n,k,t,ld,tile,stages,splitk,swizzle,reduction,custom; };
// Complete-Op candidates from repeated cold-cache product measurements.
// Resolve against the installed library's offered algorithms; otherwise retain GEMM.
inline const S8Choice* preferred_s8(bool use_presets, int n,int k,int t,int ld) {
    if (!use_presets) return nullptr;
    int bucket=t<=17?17:32;while(bucket<t&&bucket<2048)bucket*=2;
    if(t<17||t>2048)return nullptr;
    static constexpr S8Choice choices[]={
        {8192,2048,64,12288,16,36,1,0,0,142},
        {8192,2048,256,12288,20,18,1,0,0,0},
        {8192,2048,2048,12288,20,18,1,0,0,0},
        {4096,2048,64,12288,394,36,1,0,0,142},
        {4096,2048,128,12288,396,36,1,0,0,142},
        {4096,2048,64,9216,394,36,1,0,0,142},
        {4096,2048,128,9216,16,36,1,0,0,142},
        {2048,4096,17,2048,18,18,3,0,2,0},
        {2048,4096,32,2048,18,18,3,0,2,0},
        {2048,4096,64,2048,18,18,3,0,2,0},
        {2048,2048,17,2048,10,36,1,0,0,142},
        {2048,2048,1024,2048,20,18,1,0,0,0},
    };
    for(const auto& c:choices)if(c.n==n&&c.k==k&&c.t==bucket&&c.ld==ld)return &c;
    return nullptr;
}
// hipBLASLt exposes no tile-configuration attributes; the CUDA presets above cannot be
// matched, so HIP takes the first algorithm the heuristic offers within the workspace.
inline bool matches_s8(const hipblasLtMatmulAlgo_t&, const S8Choice&) { return true; }
struct LtPlan {
    hipblasLtMatmulDesc_t op{};
    hipblasLtMatrixLayout_t weight{},activation{},output{};
    hipblasLtMatmulAlgo_t algo{};bool valid=false;
    ~LtPlan(){if(op)hipblasLtMatmulDescDestroy(op);if(weight)hipblasLtMatrixLayoutDestroy(weight);if(activation)hipblasLtMatrixLayoutDestroy(activation);if(output)hipblasLtMatrixLayoutDestroy(output);}
};
class LtPlans {
    std::map<std::tuple<int,int,int,int,bool>,std::unique_ptr<LtPlan>> plans;
public:
    void clear() noexcept { plans.clear(); }
    LtPlan& get(hipblasLtHandle_t handle, bool use_presets, int n,int k,int t,int ld) {
        auto key=std::make_tuple(n,k,t,ld,use_presets);auto found=plans.find(key);if(found!=plans.end())return *found->second;
        auto p=std::make_unique<LtPlan>();
        check(hipblasLtMatmulDescCreate(&p->op,HIPBLAS_COMPUTE_32I,HIP_R_32I));
        hipblasOperation_t trans=HIPBLAS_OP_T;check(hipblasLtMatmulDescSetAttribute(p->op,HIPBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
        check(hipblasLtMatrixLayoutCreate(&p->weight,HIP_R_8I,k,n,k));
        check(hipblasLtMatrixLayoutCreate(&p->activation,HIP_R_8I,k,t,k));
        check(hipblasLtMatrixLayoutCreate(&p->output,HIP_R_32I,n,t,ld));
        hipblasLtMatmulPreference_t pref{};check(hipblasLtMatmulPreferenceCreate(&pref));
        const size_t bytes=4*1024*1024;auto status=hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes));
        hipblasLtMatmulHeuristicResult_t choices[128];int count=0;
        if(status==HIPBLAS_STATUS_SUCCESS)status=hipblasLtMatmulAlgoGetHeuristic(handle,p->op,p->weight,p->activation,p->output,p->output,pref,128,choices,&count);
        hipblasLtMatmulPreferenceDestroy(pref);
        const auto* preferred=preferred_s8(use_presets,n,k,t,ld);
        (void)preferred;
        if(status==HIPBLAS_STATUS_SUCCESS)for(int i=0;i<count;++i){
            if(choices[i].state==HIPBLAS_STATUS_SUCCESS && choices[i].workspaceSize<=bytes){p->algo=choices[i].algo;p->valid=true;break;}
        }
        auto& result=*p;plans.emplace(key,std::move(p));return result;
    }
};
struct LtResources {
    hipblasLtHandle_t handle;
    LtPlans& plans;
};
template<class AcquireLt>
bool tuned_s8_product(bool use_presets, AcquireLt acquire_lt, PquantOperands p,PquantA8Workspace a,int lo,int hi,int domain,hipStream_t stream) {
    const int n=hi-lo;
    if(!preferred_s8(use_presets,n,p.k,p.tokens,p.rows) && (p.tokens<768 || p.k!=5120 || !((p.rows==16384&&n==6144)||(p.rows==34816&&n==17408))))return false;
    const LtResources cache=acquire_lt();auto& plan=cache.plans.get(cache.handle,use_presets,n,p.k,p.tokens,p.rows);if(!plan.valid)return false;
    const int alpha=1,beta=0;
    check(hipblasLtMatmul(cache.handle,plan.op,&alpha,p.codes+std::int64_t(lo)*p.k,plan.weight,
        a.codes+std::int64_t(domain)*p.tokens*p.k,plan.activation,&beta,a.accum+lo,plan.output,
        a.accum+lo,plan.output,&plan.algo,a.blas_workspace,4*1024*1024,stream));
    return true;
}

// Select only the weight columns referenced by the protected epilogue.
static __global__ void mark_outlier_columns(PquantA8Outliers outliers, int tokens, unsigned* mask) {
    const int token = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int slot = threadIdx.x % 32;
    if (token >= tokens || slot >= outliers.counts[token]) return;
    const unsigned col = outliers.columns[token * 32 + slot];
    atomicOr(mask + col / 32, 1u << (col % 32));
}

static __global__ void collect_outlier_columns(PquantA8Outliers outliers, int tokens,
                                               int words, unsigned* mask) {
    extern __shared__ unsigned selected[];
    for (int word = threadIdx.x; word < words; word += blockDim.x) selected[word] = 0;
    __syncthreads();
    for (int token = threadIdx.x; token < tokens; token += blockDim.x) {
        const int count = outliers.counts[token];
        for (int slot = 0; slot < count; ++slot) {
            const unsigned col = outliers.columns[token * kPquantOutlierSlots + slot];
            atomicOr(selected + col / 32, 1u << (col % 32));
        }
    }
    __syncthreads();
    for (int word = threadIdx.x; word < words; word += blockDim.x) mask[word] = selected[word];
}

// Vectorized 128x128 transpose: sixteen times fewer CTAs than byte32 tiles.
static __global__ void transpose_s8(const signed char* x,signed char* y,int n,int k) {
    __shared__ unsigned tile[128][32];
    const int lane = threadIdx.x % 32;
    const int row_base = blockIdx.y * 128, col_base = blockIdx.x * 128;
    for (int row = threadIdx.x / 32; row < 128; row += 8) {
        tile[row][lane ^ (row / 4)] = *reinterpret_cast<const unsigned*>(
            x + std::int64_t(row_base + row) * k + col_base + 4 * lane);
    }
    __syncthreads();
    for (int row = threadIdx.x / 32; row < 128; row += 8) {
        const int bank = (row / 4) ^ lane;
        const unsigned low = __byte_perm(tile[4 * lane][bank], tile[4 * lane + 1][bank],
                                         0x0040 + (row % 4) * 0x11);
        const unsigned high = __byte_perm(tile[4 * lane + 2][bank], tile[4 * lane + 3][bank],
                                          0x0040 + (row % 4) * 0x11);
        *reinterpret_cast<unsigned*>(y + std::int64_t(col_base + row) * n + row_base + 4 * lane) =
            __byte_perm(low, high, 0x5410);
    }
}

// Most columns have no corrections. Each warp handles a 32-row stripe,
// walking only the set bits in its mask word.
static __global__ void gather_columns_s8(const signed char* input, signed char* output,
                                         const unsigned* mask, int rows, int columns) {
    unsigned selected = mask[blockIdx.x];
    const int row = blockIdx.y * blockDim.x + threadIdx.x;
    while (selected) {
        const int bit = __ffs(selected)-1;
        const int col = blockIdx.x * 32 + bit;
        output[std::int64_t(col)*rows+row] = input[std::int64_t(row)*columns+col];
        selected &= selected-1;
    }
}

inline void gather_outlier_columns_s8(PquantOperands p, PquantA8Workspace a, hipStream_t stream) {
    auto* mask = static_cast<unsigned*>(a.blas_workspace);
    if (p.tokens <= 4096 && p.k <= 32768) {
        collect_outlier_columns<<<1, 256, p.k / 8, stream>>>(a.outliers, p.tokens, p.k / 32, mask);
    } else {
        if (hipMemsetAsync(mask, 0, p.k / 8, stream) != hipSuccess)
            throw std::runtime_error("could not clear INT8 outlier mask");
        mark_outlier_columns<<<(p.tokens + 7) / 8, 256, 0, stream>>>(a.outliers, p.tokens, mask);
    }
    gather_columns_s8<<<dim3(p.k / 32, p.rows / 128), 128, 0, stream>>>(
        reinterpret_cast<const signed char*>(p.codes), a.transposed, mask, p.rows, p.k);
}

inline void prepare_correction_rows(PquantOperands p, PquantA8Workspace a, hipStream_t stream) {
    if (!a.transposed) return;
    // The finish kernels read transposed weights only at protected (outlier) columns, so gathering the
    // marked columns is equivalent to the full transpose and far cheaper for every shape.
    if (a.blas_workspace && a.outliers.counts && a.shared_input_scales && p.k % 32 == 0 && p.rows % 128 == 0) {
        gather_outlier_columns_s8(p, a, stream);
        return;
    }
    transpose_s8<<<dim3(p.k/128,p.rows/128),256,0,stream>>>(
        reinterpret_cast<const signed char*>(p.codes),a.transposed,p.rows,p.k);
}
inline void begin_s8(hipblasHandle_t handle, PquantOperands p, PquantA8Workspace a,
                      hipStream_t stream) {
    check(hipblasSetStream(handle,stream));
    check(hipblasSetWorkspace(handle,a.blas_workspace,4*1024*1024));
    prepare_correction_rows(p, a, stream);
}

// `output` is FP32, or BF16 rounded once from the FP32 sums.
template<class Output>
void bf16_product(hipblasHandle_t handle, const __hip_bfloat16* weight,const __hip_bfloat16* input,Output* output,
                     int n,int k,int t,int ld,void* workspace,hipStream_t stream) {
    check(hipblasSetStream(handle,stream));
    check(hipblasSetWorkspace(handle,workspace,4*1024*1024));
    check(bf16_gemm(handle, weight, input, output, std::is_same_v<Output, float> ? HIP_R_32F : HIP_R_16BF, n, k, t, ld));
}
template<class AcquireLt>
void s8_product(hipblasHandle_t handle, bool use_presets, AcquireLt acquire_lt,
                PquantOperands p, PquantA8Workspace a, PquantDomains domains, hipStream_t stream) {
    const int alpha=1,beta=0;
    for(int d=0;d<domains.count;++d) {
        const int lo=domains.begin[d],hi=d+1<domains.count?domains.begin[d+1]:p.rows;
        if(tuned_s8_product(use_presets,acquire_lt,p,a,lo,hi,d,stream))continue;
        check(hipblasGemmEx(handle,HIPBLAS_OP_T,HIPBLAS_OP_N,hi-lo,p.tokens,p.k,&alpha,
            p.codes+std::int64_t(lo)*p.k,HIP_R_8I,p.k,
            a.codes+std::int64_t(d)*p.tokens*p.k,HIP_R_8I,p.k,&beta,
            a.accum+lo,HIP_R_32I,p.rows,HIPBLAS_COMPUTE_32I,HIPBLAS_GEMM_DEFAULT));
    }
}

} // namespace shifter_native::ops::detail::packed_blas
