#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
// Adapted from NInfer's fp8_a8_tma_mma_kernel (85ccbb8) for signed INT8.
// TMA builds stage the operands with a producer warp (protected_gdn_mma). Builds without TMA stage the same
// tiles through registers in every warp (protected_gdn_mma_staged). Both run pquant_s8_compute_stage on
// exact INT32 products and share the protected epilogue, so they publish identical BF16 results.
#pragma once
#if !SHIFTER_NATIVE_HAS_TMA
#include "shifter_quant/hip/packed_blas.cuh"
#include "protected_igemm.cuh"
#endif
namespace shifter_native::ops::detail {
namespace {
// Publish the INT32 tile through shared memory, then each thread finishes eight rows of one token: the outlier
// corrections, the token and channel scales, and one BF16 vector store. `sync` orders the participating threads.
// Transposed reads the eight correction weights of an outlier column as one vector from a.transposed (the marked
// columns gathered column-major), with the first Schedule::kListSlots entries of each outlier list staged in shared
// memory after the INT32 tile, so a thread keeps one weight vector per token in flight; otherwise they are eight
// row-strided bytes of the codes. Both accumulate the corrections in slot order, so the results are identical.
template<class Schedule>
constexpr int protected_gdn_list_bytes() {
    return Schedule::kBlockTokens * (int(sizeof(int)) + Schedule::kListSlots * int(sizeof(int2)));
}

template<class Schedule,int K,bool Transposed,class Output,class Sync>
__device__ __forceinline__ void protected_gdn_finish(
        const int (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4], unsigned char* shared,
        const PquantOperands& p,const PquantA8Workspace& a,const Output& output,int row_begin,int token_begin,
        int tid,int threads,int warp,int lane,Sync sync) {
    constexpr int BT=Schedule::kBlockTokens, BR=Schedule::kBlockRows;
    sync();
    auto* acc=reinterpret_cast<int*>(shared);
    #pragma unroll
    for(int m=0;m<Schedule::kMmaTokens;++m){
        #pragma unroll
        for(int n=0;n<Schedule::kMmaRows;++n){
            const int t=warp/Schedule::kWarpsRows*Schedule::kWarpTokens+m*16+lane/4;
            const int r=warp%Schedule::kWarpsRows*Schedule::kWarpRows+n*8+2*(lane%4);
            const int col=r^((t%8)*8);
            *reinterpret_cast<int2*>(acc+t*BR+col)=make_int2(accumulators[m][n][0],accumulators[m][n][1]);
            *reinterpret_cast<int2*>(acc+(t+8)*BR+col)=make_int2(accumulators[m][n][2],accumulators[m][n][3]);
        }
    }
    auto* counts=reinterpret_cast<int*>(shared+BT*BR*int(sizeof(int)));
    auto* lists=reinterpret_cast<int2*>(counts+BT);
    if constexpr (Transposed) {
        constexpr int kSlots=Schedule::kListSlots;
        for(int i=tid;i<BT*kSlots;i+=threads){
            const int t=i/kSlots, slot=i%kSlots, token=token_begin+t;
            const int count=token<p.tokens?a.outliers.counts[token]:0;
            if(!slot) counts[t]=count;
            if(slot<count){
                const int pos=token*kPquantOutlierSlots+slot;
                lists[i]=make_int2(a.outliers.columns[pos],__float_as_int(a.outliers.values[pos]));
            }
        }
    }
    sync();
    const auto out=linear_output_tile<BR>(output,row_begin);
    const auto finish=[&](int t,int r,const float (&corr)[8]){
        const int token=token_begin+t,row=row_begin+r;
        const int* sums=acc+t*BR+(r^((t%8)*8));
        const auto* scales=p.scales+std::int64_t(row/128)*(128+K)+row%128;
        unsigned result[4];
        #pragma unroll
        for(int j=0;j<4;++j){
            const auto convert=[&](int b){return __fadd_rn(__fmul_rn(float(sums[b]),a.scales[token]),corr[b])*float(scales[b]);};
            result[j]=common::pack_bf16x2(convert(2*j),convert(2*j+1));
        }
        out.store_vector(row,token,make_uint4(result[0],result[1],result[2],result[3]));
    };
    if constexpr (Transposed) {
        // Each thread owns eight rows of kTasks tokens. Walking the outlier slots outermost keeps one correction
        // vector per token in flight at once; every token still accumulates its slots in order.
        constexpr int kSegments=BR/8, kTokenStep=Schedule::kThreads/kSegments, kTasks=BT/kTokenStep;
        constexpr int kSlots=Schedule::kListSlots;
        static_assert(Schedule::kThreads%kSegments==0 && BT%kTokenStep==0);
        const int r=8*(tid%kSegments),t0=tid/kSegments,row=row_begin+r;
        float corr[kTasks][8]{};
        int count[kTasks],most=0;
        #pragma unroll
        for(int i=0;i<kTasks;++i){count[i]=counts[t0+i*kTokenStep];most=max(most,count[i]);}
        for(int j=0;j<most;++j){
            uint2 pairs[kTasks];
            float values[kTasks];
            #pragma unroll
            for(int i=0;i<kTasks;++i) if(j<count[i]){
                const int t=t0+i*kTokenStep;
                const int pos=(token_begin+t)*kPquantOutlierSlots+j;
                const int2 entry=j<kSlots?lists[t*kSlots+j]:
                    make_int2(a.outliers.columns[pos],__float_as_int(a.outliers.values[pos]));
                pairs[i]=*reinterpret_cast<const uint2*>(a.transposed+std::int64_t(entry.x)*p.rows+row);
                values[i]=__int_as_float(entry.y);
            }
            #pragma unroll
            for(int i=0;i<kTasks;++i) if(j<count[i]){
                const auto* weights=reinterpret_cast<const signed char*>(&pairs[i]);
                #pragma unroll
                for(int b=0;b<8;++b) corr[i][b]=fmaf(float(weights[b]),values[i],corr[i][b]);
            }
        }
        #pragma unroll
        for(int i=0;i<kTasks;++i){
            const int t=t0+i*kTokenStep;
            if(token_begin+t<p.tokens) finish(t,r,corr[i]);
        }
    } else {
        for(int task=tid;task<BT*BR/8;task+=threads){
            const int t=task/(BR/8),token=token_begin+t;
            if(token>=p.tokens) continue;
            const int r=8*(task%(BR/8)),row=row_begin+r;
            float corr[8]{};
            for(int j=0;j<a.outliers.counts[token];++j){
                const int pos=token*kPquantOutlierSlots+j,col=a.outliers.columns[pos];
                const float value=a.outliers.values[pos];
                #pragma unroll
                for(int b=0;b<8;++b)
                    corr[b]=fmaf(float(reinterpret_cast<const signed char*>(p.codes)[std::int64_t(row+b)*K+col]),value,corr[b]);
            }
            finish(t,r,corr);
        }
    }
}

template<class Schedule>
__host__ __device__ constexpr int protected_gdn_shared_bytes() {
    constexpr int tile=Schedule::kBlockTokens*Schedule::kBlockRows*int(sizeof(int));
    return tile > Schedule::kStorageBytes ? tile : Schedule::kStorageBytes;
}

#if SHIFTER_NATIVE_HAS_TMA
template<class Schedule,int K,class Output>
__global__ __launch_bounds__(Schedule::kThreads,Schedule::kMinBlocksPerSm)
void protected_gdn_mma(const __grid_constant__ PquantS8TmaDescriptors descriptors,
                       PquantOperands p,PquantA8Workspace a,Output output) {
    constexpr int BT=Schedule::kBlockTokens, BR=Schedule::kBlockRows;
    constexpr int BK=Schedule::kBlockK, S=Schedule::kStages, tiles_k=K/BK;
    constexpr int scratch_bytes=protected_gdn_shared_bytes<Schedule>();
    int rt,tt;
    mma_tile_coordinates<Schedule>(blockIdx.x,p.rows/BR,(p.tokens+BT-1)/BT,rt,tt);
    const int row_begin=rt*BR, token_begin=tt*BT;
    extern __shared__ __align__(128) unsigned char tma_shared[];
    auto* activation = tma_shared;
    auto* weight     = activation + S * BT * BK;
    auto* full       = reinterpret_cast<std::uint64_t*>(tma_shared +
                                                        scratch_bytes);
    auto* empty      = full + S;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < S; ++stage) {
            common::cta_mbarrier_init(full + stage, 1);
            common::cta_mbarrier_init(empty + stage, Schedule::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (threadIdx.x < Schedule::kProducerThreads) {
        if (threadIdx.x == 0) {
            for (int kt = 0; kt < tiles_k; ++kt) {
                const int stage = kt % S;
                common::cta_mbarrier_wait(empty + stage, 1U ^ ((kt / S) & 1U));
                common::cta_mbarrier_arrive_expect_tx(full + stage, (BT + BR) * BK);
                common::tma_load_2d(activation + stage * BT * BK, &descriptors.activation[0],
                                    kt * BK, token_begin, full + stage);
                common::tma_load_2d(weight + stage * BR * BK, &descriptors.weight,
                                    kt * BK, row_begin, full + stage);
            }
        }
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x) - Schedule::kProducerThreads;
    const int warp = tid >> 5, lane = tid & 31;
    int accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int stage = kt % S;
        common::cta_mbarrier_wait(full + stage, (kt / S) & 1U);
        pquant_s8_compute_stage<Schedule>(activation + stage * BT * BK, weight + stage * BR * BK,
                                        accumulators, warp, lane);
        // LDMATRIX reads use the generic proxy; the next TMA write uses the async proxy. ptxas may
        // otherwise hoist the elected release above in-flight reads, letting TMA overwrite a stage
        // that is still being read. Order every lane's reads across that boundary first.
        ((void)0);
        __syncwarp();
        if (lane == 0) common::cta_mbarrier_arrive(empty + stage);
    }

    constexpr int threads=Schedule::kConsumerWarps*32;
    pquant_s8_publish<Schedule>(accumulators,lane);
    protected_gdn_finish<Schedule,K,false>(accumulators,tma_shared,p,a,output,row_begin,token_begin,tid,threads,warp,lane,
        [=] { shifter_named_barrier(1, (threads)); });
}

template<class S,int K,class Output>
void launch_gdn_mma(PquantOperands p,PquantA8Workspace a,Output out,hipStream_t stream){
    PquantS8TmaDescriptors descriptors{};
    descriptors.activation[0]=tma_map_u8(reinterpret_cast<const std::uint8_t*>(a.codes),p.tokens,K,S::kBlockTokens,S::kBlockK);
    descriptors.weight=tma_map_u8(p.codes,p.rows,K,S::kBlockRows,S::kBlockK);
    constexpr auto fn=protected_gdn_mma<S,K,Output>;
    constexpr int bytes=protected_gdn_shared_bytes<S>()+S::kBarrierBytes;
    common::prepare_shared<bytes,fn,true>();
    fn<<<p.rows/S::kBlockRows*((p.tokens+S::kBlockTokens-1)/S::kBlockTokens),S::kThreads,bytes,stream>>>(descriptors,p,a,out);
    CUDA_CHECK(hipGetLastError());
}
#else
// The staged schedule uses 64x128
// tiles with 128-byte K rows (XOR layout), 64x32 warp tiles (native WMMA tiles on gfx12), two register-staged
// stages and 16-row raster groups. At 48 KB two CTAs share a CU, so one CTA's epilogue (the BF16 stores) overlaps
// the other's products; outlier slots past the eighth are read from global memory.
template<int BT,int BR,int WT,int WR,int Stages,int MinBlocks,int ListSlots>
struct StagedGdnScheduleT : A8MmaSchedule<BT, BR, 128, WT, WR, Stages, MinBlocks, Cache::cg, Cache::cg,
                                          MmaFragmentPipeline::PingPong, MmaRaster::Grouped, 16> {
    static constexpr int kStorageBytes = Stages * (BT + BR) * 128;
    static constexpr int kListSlots = ListSlots;
};
using StagedGdnSchedule = StagedGdnScheduleT<64, 128, 1, 4, 2, 2, 8>;

// The pipeline stages, or the INT32 tile followed by the staged outlier lists.
template<class Schedule>
constexpr int staged_gdn_shared_bytes() {
    constexpr int finish=Schedule::kBlockTokens*Schedule::kBlockRows*int(sizeof(int))+protected_gdn_list_bytes<Schedule>();
    return finish > Schedule::kStorageBytes ? finish : Schedule::kStorageBytes;
}
static_assert(staged_gdn_shared_bytes<StagedGdnSchedule>() <= 48 * 1024, "two CTAs per SM");

template<class Schedule,int K,bool Transposed,class Output>
__global__ __launch_bounds__(Schedule::kThreads,Schedule::kMinBlocksPerSm)
void protected_gdn_mma_staged(PquantOperands p,PquantA8Workspace a,Output output) {
    constexpr int BT=Schedule::kBlockTokens, BR=Schedule::kBlockRows;
    constexpr int BK=Schedule::kBlockK, tiles_k=K/BK, segments=BK/16;
    constexpr int token_copies=BT*segments/Schedule::kThreads, row_copies=BR*segments/Schedule::kThreads;
    static_assert(Schedule::kStages == 2 && segments == Schedule::kSegmentsPerRow);
    static_assert(token_copies*Schedule::kThreads == BT*segments && row_copies*Schedule::kThreads == BR*segments);
    int rt,tt;
    mma_tile_coordinates<Schedule>(blockIdx.x,p.rows/BR,(p.tokens+BT-1)/BT,rt,tt);
    const int row_begin=rt*BR, token_begin=tt*BT;
    extern __shared__ __align__(128) unsigned char staged_shared[];
    auto* activation=staged_shared;
    auto* weight=activation+2*BT*BK;
    const int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
    const auto* x=reinterpret_cast<const unsigned char*>(a.codes);
    // HIP has no asynchronous global-to-shared copy: each thread loads its 16-byte segments of the next K tile
    // into registers before the current tile's products and writes them to the other stage after them, so one
    // barrier per tile orders both. Segment s of row r sits at segment s ^ (r % segments), the layout
    // pquant_s8_compute_stage reads; tokens past the window are zero.
    uint4 staged_tokens[token_copies], staged_rows[row_copies];
    const auto fetch=[&](int kt) {
        #pragma unroll
        for(int i=0;i<token_copies;++i){
            const int c=tid+i*Schedule::kThreads, t=c/segments, s=c%segments, token=token_begin+t;
            staged_tokens[i]=token<p.tokens?*reinterpret_cast<const uint4*>(x+std::int64_t(token)*K+kt*BK+s*16)
                                           :make_uint4(0,0,0,0);
        }
        #pragma unroll
        for(int i=0;i<row_copies;++i){
            const int c=tid+i*Schedule::kThreads, r=c/segments, s=c%segments;
            staged_rows[i]=*reinterpret_cast<const uint4*>(p.codes+std::int64_t(row_begin+r)*K+kt*BK+s*16);
        }
    };
    const auto commit=[&](int stage) {
        #pragma unroll
        for(int i=0;i<token_copies;++i){
            const int c=tid+i*Schedule::kThreads, t=c/segments, s=c%segments;
            *reinterpret_cast<uint4*>(activation+stage*BT*BK+t*BK+((s^(t%segments))<<4))=staged_tokens[i];
        }
        #pragma unroll
        for(int i=0;i<row_copies;++i){
            const int c=tid+i*Schedule::kThreads, r=c/segments, s=c%segments;
            *reinterpret_cast<uint4*>(weight+stage*BR*BK+r*BK+((s^(r%segments))<<4))=staged_rows[i];
        }
    };
    fetch(0);
    commit(0);
    __syncthreads();
    int accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};
    for(int kt=0;kt<tiles_k;++kt){
        if(kt+1<tiles_k) fetch(kt+1);
        pquant_s8_compute_stage<Schedule>(activation+(kt&1)*BT*BK,weight+(kt&1)*BR*BK,accumulators,warp,lane);
        if(kt+1<tiles_k) commit((kt+1)&1);
        __syncthreads();
    }
    pquant_s8_publish<Schedule>(accumulators,lane);
    protected_gdn_finish<Schedule,K,Transposed>(accumulators,staged_shared,p,a,output,row_begin,token_begin,tid,
        Schedule::kThreads,warp,lane,[] { __syncthreads(); });
}

// Tiled codes have this one kernel for every batch. It multiplies and finishes as the others do, so the results are theirs.
template<int K,class Output>
void launch_tiled_products(PquantOperands p,PquantA8Workspace a,Output out,hipStream_t stream){
    static_assert(K==2048 || K==4096);
    using S=std::conditional_t<K==2048,ProtectedIgemmShape,ProtectedIgemmWideShape>;
    if (!p.tiled || p.k!=K || !a.shared_input_scales || !a.outliers.counts || p.rows%128)
        throw std::invalid_argument("tiled INT8 products need shared activation scales and outlier lists");
    const int blocks=(p.rows/S::kRows)*((p.tokens+S::kTokens-1)/S::kTokens);
    protected_gdn_igemm<K,S,Output,false,true><<<blocks,S::kThreads,0,stream>>>(p,a,out,K==2048?16:8);
    CUDA_CHECK(hipGetLastError());
}

// Row-strided correction gathers are cheap only when the weights stay in a large L2. When the dense workspace
// carries the transposed buffer, gather the marked outlier columns column-major first (as the cuBLAS finish does).
template<class Tma,int K,class Output>
void launch_gdn_mma(PquantOperands p,PquantA8Workspace a,Output out,hipStream_t stream){
    // The protected epilogue consumes the same INT32 products and applies
    // corrections in outlier-list order for either product implementation.
    // Read the sparse correction columns in the epilogue and avoid a
    // separate column mask and weight gather on the LT path.
    // gfx12 builds fuse the product and the protected finish when the shared-scale workspace carries outlier lists:
    // the INT32 tile never reaches memory, which removes the finish pass and its DRAM round trip.
    if (p.tiled) throw std::invalid_argument("these INT8 products read plain rows");
    if constexpr (K == 2048) {
        if (a.shared_input_scales && a.outliers.counts && p.rows % 128 == 0 && p.tokens > 0) {
            using S = ProtectedIgemmShape;
            const int blocks = (p.rows / S::kRows) * ((p.tokens + S::kTokens - 1) / S::kTokens);
            protected_gdn_igemm<K><<<blocks, S::kThreads, 0, stream>>>(p, a, out, 16);
            CUDA_CHECK(hipGetLastError());
            return;
        }
    }
    if constexpr (K == 4096) {
        if (a.shared_input_scales && a.outliers.counts && p.rows % 128 == 0 && p.tokens >= 1024) {
            using S = ProtectedIgemmWideShape;
            const int blocks = (p.rows / S::kRows) * ((p.tokens + S::kTokens - 1) / S::kTokens);
            protected_gdn_igemm<K, S><<<blocks, S::kThreads, 0, stream>>>(p, a, out, 8);
            CUDA_CHECK(hipGetLastError());
            return;
        }
    }
    auto dense = a;
    dense.transposed = nullptr;
    if (a.transposed && a.outliers.counts && pquant_try_s8_lt(p, dense, stream)) {
        const auto domains = pquant_domains(p.rows, a.shared_input_scales);
        const auto blocks = (std::int64_t(p.rows) * p.tokens + 1023) / 1024;
        pquant_s8_flat_vector_finish<false, true, true><<<blocks, 128, 0, stream>>>(
            p, a, domains, out, LinearIdentityEpilogue{});
        CUDA_CHECK(hipGetLastError());
        return;
    }
    using S=StagedGdnSchedule;
    const auto run=[&]<bool Transposed>() {
        constexpr auto fn=protected_gdn_mma_staged<S,K,Transposed,Output>;
        constexpr int bytes=staged_gdn_shared_bytes<S>();
        common::prepare_shared<bytes,fn,true>();
        fn<<<p.rows/S::kBlockRows*((p.tokens+S::kBlockTokens-1)/S::kBlockTokens),S::kThreads,bytes,stream>>>(p,a,out);
    };
    if(a.transposed && a.blas_workspace && a.outliers.counts && p.rows%128==0) {
        packed_blas::gather_outlier_columns_s8(p, a, stream);
        run.template operator()<true>();
    } else {
        run.template operator()<false>();
    }
    CUDA_CHECK(hipGetLastError());
}
#endif
}
}
