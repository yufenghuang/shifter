// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/cuda/blas_gemm.h"
#include "shifter_quant/cuda/packed_activation_operands.h"
#include "shifter_quant/cuda/packed_projection_operands.cuh"
#include <cublasLt.h>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>

namespace shifter_native::ops::detail::packed_blas {
inline void check(cublasStatus_t status) {
    if(status!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("pquant INT8 cuBLAS failed: "+std::to_string(int(status)));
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
inline bool matches_s8(const cublasLtMatmulAlgo_t& algo,const S8Choice& choice) {
    const cublasLtMatmulAlgoConfigAttributes_t keys[]={CUBLASLT_ALGO_CONFIG_TILE_ID,CUBLASLT_ALGO_CONFIG_STAGES_ID,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION};
    const int expected[]={choice.tile,choice.stages,choice.splitk,choice.swizzle,choice.reduction,choice.custom};
    for(int j=0;j<6;++j){int value=0;size_t written=0;if(cublasLtMatmulAlgoConfigGetAttribute(&algo,keys[j],&value,sizeof(value),&written)!=CUBLAS_STATUS_SUCCESS||value!=expected[j])return false;}
    return true;
}
struct LtPlan {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t weight{},activation{},output{};
    cublasLtMatmulAlgo_t algo{};bool valid=false;
    ~LtPlan(){if(op)cublasLtMatmulDescDestroy(op);if(weight)cublasLtMatrixLayoutDestroy(weight);if(activation)cublasLtMatrixLayoutDestroy(activation);if(output)cublasLtMatrixLayoutDestroy(output);}
};
class LtPlans {
    std::map<std::tuple<int,int,int,int,bool>,std::unique_ptr<LtPlan>> plans;
public:
    void clear() noexcept { plans.clear(); }
    LtPlan& get(cublasLtHandle_t handle, bool use_presets, int n,int k,int t,int ld) {
        auto key=std::make_tuple(n,k,t,ld,use_presets);auto found=plans.find(key);if(found!=plans.end())return *found->second;
        auto p=std::make_unique<LtPlan>();
        check(cublasLtMatmulDescCreate(&p->op,CUBLAS_COMPUTE_32I,CUDA_R_32I));
        cublasOperation_t trans=CUBLAS_OP_T;check(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
        check(cublasLtMatrixLayoutCreate(&p->weight,CUDA_R_8I,k,n,k));
        check(cublasLtMatrixLayoutCreate(&p->activation,CUDA_R_8I,k,t,k));
        check(cublasLtMatrixLayoutCreate(&p->output,CUDA_R_32I,n,t,ld));
        cublasLtMatmulPreference_t pref{};check(cublasLtMatmulPreferenceCreate(&pref));
        const size_t bytes=4*1024*1024;auto status=cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes));
        cublasLtMatmulHeuristicResult_t choices[128];int count=0;
        if(status==CUBLAS_STATUS_SUCCESS)status=cublasLtMatmulAlgoGetHeuristic(handle,p->op,p->weight,p->activation,p->output,p->output,pref,128,choices,&count);
        cublasLtMatmulPreferenceDestroy(pref);
        const auto* preferred=preferred_s8(use_presets,n,k,t,ld);
        const int tile=n==6144 ? CUBLASLT_MATMUL_TILE_128x80 : CUBLASLT_MATMUL_TILE_256x128;
        if(status==CUBLAS_STATUS_SUCCESS)for(int i=0;i<count;++i){
            int candidate=0;size_t written=0;
            if(choices[i].state==CUBLAS_STATUS_SUCCESS && choices[i].workspaceSize<=bytes &&
               (preferred ? matches_s8(choices[i].algo,*preferred) : cublasLtMatmulAlgoConfigGetAttribute(&choices[i].algo,CUBLASLT_ALGO_CONFIG_TILE_ID,&candidate,sizeof(candidate),&written)==CUBLAS_STATUS_SUCCESS && candidate==tile)){p->algo=choices[i].algo;p->valid=true;break;}
        }
        auto& result=*p;plans.emplace(key,std::move(p));return result;
    }
};
struct LtResources {
    cublasLtHandle_t handle;
    LtPlans& plans;
};
template<class AcquireLt>
bool tuned_s8_product(bool use_presets, AcquireLt acquire_lt, PquantOperands p,PquantA8Workspace a,int lo,int hi,int domain,cudaStream_t stream) {
    const int n=hi-lo;
    if(!preferred_s8(use_presets,n,p.k,p.tokens,p.rows) && (p.tokens<768 || p.k!=5120 || !((p.rows==16384&&n==6144)||(p.rows==34816&&n==17408))))return false;
    const LtResources cache=acquire_lt();auto& plan=cache.plans.get(cache.handle,use_presets,n,p.k,p.tokens,p.rows);if(!plan.valid)return false;
    const int alpha=1,beta=0;
    check(cublasLtMatmul(cache.handle,plan.op,&alpha,p.codes+std::int64_t(lo)*p.k,plan.weight,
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

inline void begin_s8(cublasHandle_t handle, PquantOperands p, PquantA8Workspace a,
                      cudaStream_t stream) {
    check(cublasSetStream(handle,stream));
    check(cublasSetWorkspace(handle,a.blas_workspace,4*1024*1024));
    if (!a.transposed) return;
    // The finish kernels read transposed weights only at protected (outlier) columns, so gathering the
    // marked columns is equivalent to the full transpose and far cheaper for every shape.
    if (a.blas_workspace && a.outliers.counts && a.shared_input_scales && p.k % 32 == 0 && p.rows % 128 == 0) {
        auto* mask = static_cast<unsigned*>(a.blas_workspace);
        if (cudaMemsetAsync(mask, 0, p.k / 8, stream) != cudaSuccess)
            throw std::runtime_error("could not clear INT8 outlier mask");
        mark_outlier_columns<<<(p.tokens + 7) / 8, 256, 0, stream>>>(a.outliers, p.tokens, mask);
        gather_columns_s8<<<dim3(p.k/32,p.rows/128),128,0,stream>>>(
            reinterpret_cast<const signed char*>(p.codes),a.transposed,mask,p.rows,p.k);
        return;
    }
    transpose_s8<<<dim3(p.k/128,p.rows/128),256,0,stream>>>(
        reinterpret_cast<const signed char*>(p.codes),a.transposed,p.rows,p.k);
}

// `output` is FP32, or BF16 rounded once from the FP32 sums.
template<class Output>
void bf16_product(cublasHandle_t handle, const __nv_bfloat16* weight,const __nv_bfloat16* input,Output* output,
                     int n,int k,int t,int ld,void* workspace,cudaStream_t stream) {
    check(cublasSetStream(handle,stream));
    check(cublasSetWorkspace(handle,workspace,4*1024*1024));
    check(bf16_gemm(handle, weight, input, output, std::is_same_v<Output, float> ? CUDA_R_32F : CUDA_R_16BF, n, k, t, ld));
}
template<class AcquireLt>
void s8_product(cublasHandle_t handle, bool use_presets, AcquireLt acquire_lt,
                PquantOperands p, PquantA8Workspace a, PquantDomains domains, cudaStream_t stream) {
    const int alpha=1,beta=0;
    for(int d=0;d<domains.count;++d) {
        const int lo=domains.begin[d],hi=d+1<domains.count?domains.begin[d+1]:p.rows;
        if(tuned_s8_product(use_presets,acquire_lt,p,a,lo,hi,d,stream))continue;
        check(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,hi-lo,p.tokens,p.k,&alpha,
            p.codes+std::int64_t(lo)*p.k,CUDA_R_8I,p.k,
            a.codes+std::int64_t(d)*p.tokens*p.k,CUDA_R_8I,p.k,&beta,
            a.accum+lo,CUDA_R_32I,p.rows,CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

} // namespace shifter_native::ops::detail::packed_blas
