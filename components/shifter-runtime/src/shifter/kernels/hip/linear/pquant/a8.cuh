#include "hip/hip_runtime.h"
#include "shifter/recipes/types/hip/native/core/pdl.cuh"
#pragma once
// Adapted from the proven q4_q8_uint_runtime S8 MMA kernel (Apache-2.0),
// itself using NInfer staging/fragment helpers. Native output/epilogue policies
// preserve fused projection, residual and SwiGLU boundaries. No resident repack.
#include "shifter/kernels/hip/linear/pquant/a16.cuh"
#define SHQ_CUDA_ENABLE_PDL SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH
#include "shifter_quant/hip/packed_a8.cuh"
#undef SHQ_CUDA_ENABLE_PDL
#include "shifter/kernels/hip/linear/pquant/balanced_tile.cuh"
#include "shifter/kernels/hip/linear/pquant/a8.h"
#include "shifter/kernels/hip/linear/pquant/blas.h"
#include "shifter/kernels/hip/linear/pquant/a8_short.cuh"
#include "shifter/kernels/hip/linear/pquant/a8_tma.cuh"
#include "shifter/kernels/hip/linear/pquant/packed_channel.cuh"
#include "shifter/kernels/hip/linear/pquant/packed_a8_decode.cuh"
#include "shifter/kernels/hip/common/cuda/pipeline.cuh"
#include "shifter/kernels/hip/common/cuda/memory.cuh"
#include "shifter/kernels/hip/common/cuda/mma.cuh"
#include "shifter/kernels/hip/linear/swiglu/product_epilogue.cuh"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/kernels/hip/common/quant/channel_int.cuh"

#include <type_traits>

namespace shifter_native::ops::detail {
// Exact dense INT8 products followed by the existing native output boundary.
void pquant_s8_blas(PquantOperands,PquantA8Workspace,hipStream_t,const PquantDomains* explicit_domains=nullptr);
bool pquant_try_s8_lt(PquantOperands p, PquantA8Workspace a, hipStream_t stream);
template<class Output,class Epilogue,class Rows>
void launch_packed_channel_a8(PquantOperands p, PquantA8Workspace a, PquantDomains domains,
                             Output out, Epilogue ep, hipStream_t stream, Rows rows) {
    constexpr bool paired = Rows::kPaired;
    if (p.tokens == 1) {
        pquant_a8_gemv_kernel<false,paired,false,0,false,false,false,false,Output,Epilogue,Rows,true>
            <<<p.rows/16,256,0,stream>>>(p,a,domains,out,ep,rows);
        return;
    }
    if (p.tokens <= 4) {
        if (launch_packed_a8_decode_mma(p, a, domains, out, ep, stream, rows)) return;
        constexpr int threads = 256, rows_per_block = threads / 32;
        const int output_rows = paired ? p.rows / 2 : p.rows;
        pquant_packed_a8_narrow<4><<<output_rows / rows_per_block, threads, 0, stream>>>(
            p, a, domains, out, ep, rows);
        return;
    }
    constexpr int token_tile = 64, row_tile = 64, k_tile = 128, stages = 2;
    constexpr auto kernel = pquant_a8_mma_kernel<false, paired, token_tile, row_tile,
                                                 k_tile, stages, 0, Output, Epilogue, false, true>;
    using Shared = PquantA8MmaShared<paired, token_tile, row_tile, k_tile, stages>;
    const int bytes = common::prepare_shared<sizeof(Shared), kernel, true>();
    kernel<<<dim3(p.rows / row_tile, (p.tokens + token_tile - 1) / token_tile),
             token_tile / 8 * 32, bytes, stream>>>(p, a, domains, out, ep);
}

template<bool Compact,class Output,class Epilogue,class RowPolicy=PquantIdentityRows>
void launch_pquant_a8(PquantOperands p,PquantA8Workspace a,Output out,Epilogue ep,hipStream_t stream,RowPolicy={}) {
    constexpr bool Paired=RowPolicy::kPaired;
    const auto domains = pquant_domains(p.rows, a.shared_input_scales);
    if(p.tokens==1) {
        if constexpr(!Compact) {
            if(a.residual)pquant_a8_gemv_kernel<Compact,Paired,true><<<p.rows/((Paired||!Compact)?16:8),256,0,stream>>>(p,a,domains,out,ep,RowPolicy{});
            else pquant_a8_gemv_kernel<Compact,Paired,false><<<p.rows/((Paired||!Compact)?16:8),256,0,stream>>>(p,a,domains,out,ep,RowPolicy{});
        } else pquant_a8_gemv_kernel<Compact,Paired,false><<<p.rows/((Paired||!Compact)?16:8),256,0,stream>>>(p,a,domains,out,ep,RowPolicy{});
        CUDA_CHECK(hipGetLastError());return;
    }
    if constexpr(!Compact) {
        if constexpr (!Paired && !SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH) {
            if (launch_short_s8(p,a,out,ep,stream)) {
                CUDA_CHECK(hipGetLastError());
                return;
            }
        }
        if(a.accum) {
            pquant_s8_blas(p,a,stream);
            // The GEMM uses the original codes; the correction gathers indexed columns.
            if (auto* prepared = pquant_vocabulary_transpose(p.codes, p.tokens))
                a.transposed = prepared;
            const auto grid=(std::int64_t(Paired?p.rows/2:p.rows)*p.tokens+1023)/1024;
            if(a.outliers.counts){
                if constexpr (!Paired && requires { out.store_vector(0,0,uint4{}); ep.apply(0,0,0.f); }) {
                    if(a.transposed && p.tokens>=64) {
                        pquant_s8_flat_vector_finish<false,true><<<grid,128,0,stream>>>(p,a,domains,out,ep);
                        CUDA_CHECK(hipGetLastError()); return;
                    }
                }
                if(a.transposed)pquant_s8_blas_finish<Paired,true,true><<<grid,256,0,stream>>>(p,a,domains,out,ep);
                else pquant_s8_blas_finish<Paired,true,false><<<grid,256,0,stream>>>(p,a,domains,out,ep);
            }
            else if constexpr(!Paired && requires { out.store_vector(0,0,uint4{}); ep.apply(0,0,0.f); })
                pquant_s8_flat_vector_finish<<<grid,128,0,stream>>>(p,a,domains,out,ep);
            else pquant_s8_blas_finish<Paired,false><<<grid,256,0,stream>>>(p,a,domains,out,ep);
            CUDA_CHECK(hipGetLastError());return;
        }
    }
    // The raw S8 TMA adaptation fails exact-operand repeatability on the
    // native segmented GDN Z output. Keep the established cooperative S8
    // consumer until that path passes the same independent arithmetic checks.
    // This retains the public Op and its native fused epilogue boundaries.
    if constexpr(!Compact) {
        if(p.tokens>=128) {
            constexpr int BT=64,BR=64,BK=128,Stages=2;
            constexpr auto fn=pquant_a8_mma_kernel<Compact,Paired,BT,BR,BK,Stages,0,Output,Epilogue>;
            const int bytes=common::prepare_shared<sizeof(PquantA8MmaShared<Paired,BT,BR,BK,Stages>),fn,true>();
            fn<<<dim3(p.rows/BR,(p.tokens+BT-1)/BT),BT/8*32,bytes,stream>>>(
                p,a,domains,out,ep);
            CUDA_CHECK(hipGetLastError());return;
        }
    }
    const auto launch=[&]<int BT,int BK,int Stages>() {
        constexpr int BR=128;
        constexpr auto fn=pquant_a8_mma_kernel<Compact,Paired,BT,BR,BK,Stages,0,Output,Epilogue>;
        const int bytes=common::prepare_shared<sizeof(PquantA8MmaShared<Paired,BT,BR,BK,Stages>),fn,true>();
        fn<<<dim3(p.rows/BR,(p.tokens+BT-1)/BT),BT/8*32,bytes,stream>>>(p,a,domains,out,ep);
    };
    // gfx12: 64 KiB LDS. A paired 128-token tile stages 65 KiB of outlier records; use 64 tokens.
    if(p.tokens>=128)launch.template operator()<(Paired?64:128),128,1>();
    else launch.template operator()<32,128,2>();
    CUDA_CHECK(hipGetLastError());
}
} // namespace shifter_native::ops::detail
