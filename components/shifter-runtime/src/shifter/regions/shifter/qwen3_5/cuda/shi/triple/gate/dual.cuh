// SPDX-License-Identifier: Apache-2.0
// Paired-row adaptation of NInfer's TMA pipeline, with separate A domains.
struct DualRows{static constexpr bool kPaired=true;};
template<class S> struct DualShared{
 union alignas(128) Scratch{
  struct Tensors{alignas(128) unsigned char a_codes[S::kStages][2*S::kBlockTokens*S::kCodeRowBytes];alignas(128) unsigned char b_codes[S::kStages][S::kBlockRows*S::kCodeRowBytes];}tensors;
  bf output[S::kBlockTokens*(S::kBlockRows+8)];
 }scratch;
 alignas(8) std::uint64_t full[S::kStages],empty[S::kStages];
};
template <class Schedule, class Epilogue, class OutputPolicy, class Rows>
__device__ __forceinline__ void dual_compute(
    const ShiTmaDescriptors& descriptors, float alpha,
    const Epilogue epilogue, const OutputPolicy output,
    int token_count, int output_rows, int input_rows, int token_offset, const float* software_scales, int group, int main_k_unused, const float* weight_scales,const float* group_scales,int activation_group) {
    constexpr int main_k=Schedule::kMainK;
    const int K               = Schedule::kStaticK ? Schedule::kStaticK : input_rows;
    constexpr int branches    = Rows::kPaired ? 2 : 1;
    constexpr int loaded_rows = Schedule::kBlockRows / branches;
    static_assert(Schedule::kStages >= 2, "the activation-scale buffer needs two slots");

    extern __shared__ __align__(128) unsigned char shared_bytes[];
    auto& shared =
        *reinterpret_cast<DualShared<Schedule>*>(shared_bytes);
    int block_x = 0;
    int block_y = 0;
    tma_raster_blocks(block_x, block_y);
    const int token_begin = token_offset + block_y * Schedule::kBlockTokens;
    const int row_begin   = block_x * loaded_rows;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < Schedule::kStages; ++stage) {
            common::cta_mbarrier_init(&shared.full[stage], 1);
            common::cta_mbarrier_init(&shared.empty[stage], Schedule::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    const int kKTiles = K / Schedule::kBlockK;

    if (threadIdx.x < Schedule::kProducerThreads) {
        if constexpr (Schedule::kProducerThreads == 128) {
            asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" : : : "memory");
        }
        if (threadIdx.x == 0) {
#pragma unroll 1
            for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
                const int stage                 = k_tile % Schedule::kStages;
                const std::uint32_t empty_phase = 1U ^ ((k_tile / Schedule::kStages) & 1U);
                common::cta_mbarrier_wait(&shared.empty[stage], empty_phase);
                constexpr std::uint32_t kTransactionBytes =
                    (2*Schedule::kBlockTokens + Schedule::kBlockRows) * Schedule::kCodeRowBytes;
                common::cta_mbarrier_arrive_expect_tx(&shared.full[stage],kTransactionBytes);

                auto& tensors = shared.scratch.tensors;
                for(int ad=0;ad<2;++ad)common::tma_load_2d(tensors.a_codes[stage]+ad*Schedule::kBlockTokens*Schedule::kCodeRowBytes,ad?&descriptors.a_scales:&descriptors.a_codes,k_tile*Schedule::kCodeRowBytes,token_begin,&shared.full[stage]);
#pragma unroll
                for (int branch = 0; branch < branches; ++branch)
                    shi_load_weight<Schedule>(
                        tensors.b_codes[stage] + branch * loaded_rows * Schedule::kCodeRowBytes,
                        descriptors, k_tile, row_begin + branch * (output_rows / 2),
                        &shared.full[stage]);
            }
        }
        return;
    }

    if constexpr (Schedule::kProducerThreads == 128) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" : : : "memory");
    }
    auto& tensors             = shared.scratch.tensors;
    const int consumer_thread = static_cast<int>(threadIdx.x) - Schedule::kProducerThreads;
    const int lane            = consumer_thread & 31;
    const int warp            = consumer_thread >> 5;
    const int warp_m          = warp / Schedule::kWarpsRows;
    const int warp_n          = warp - warp_m * Schedule::kWarpsRows;

    const int a_matrix      = lane >> 3;
    const int a_row_offset  = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_row_offset  = lane & 7;
    const int b_column_byte = ((lane >> 3) & 1) * 16;

    // Keep only the base accumulator live throughout the long base phase.
    // The second accumulator becomes live only during the short G4 phase.
    float accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};
#pragma unroll 1
    for (int k_tile = 0; k_tile < main_k / Schedule::kBlockK; ++k_tile) {
        const int stage                = k_tile % Schedule::kStages;
        const std::uint32_t full_phase = (k_tile / Schedule::kStages) & 1U;
        common::cta_mbarrier_wait(&shared.full[stage], full_phase);

#pragma unroll
        for (int local_k64 = 0; local_k64 < Schedule::kK64PerStage; ++local_k64) {
            unsigned a_fragments[2][Schedule::kMmaTokens][4];
            unsigned b_fragments[Schedule::kMmaRows][2];
            unsigned a_scales[Schedule::kMmaTokens];
            unsigned b_scales[Schedule::kMmaRows];

#pragma unroll
            for(int ad=0;ad<2;++ad)
#pragma unroll
            for (int mma_m = 0; mma_m < Schedule::kMmaTokens; ++mma_m) {
                const int row          = warp_m * Schedule::kWarpTokens + mma_m * 16 + a_row_offset;
                const int logical_byte = local_k64 * 32 + a_column_byte;
                const int physical_byte =
                    ((logical_byte >> 4) ^ ((row >> 1) & 3)) * 16 + (logical_byte & 15);
                const auto* address =
                    tensors.a_codes[stage] + (ad*Schedule::kBlockTokens+row) * Schedule::kCodeRowBytes + physical_byte;
                common::ldmatrix_x4(a_fragments[ad][mma_m][0], a_fragments[ad][mma_m][1],
                                    a_fragments[ad][mma_m][2], a_fragments[ad][mma_m][3],
                                    common::smem_addr(address));
                a_scales[mma_m] = 0x38383838u; // constant E4M3 1.0
            }

#pragma unroll
            for (int mma_n = 0; mma_n < Schedule::kMmaRows; ++mma_n) {
                constexpr int per_branch = Schedule::kMmaRows / branches;
                const int branch = mma_n / per_branch, fragment = mma_n % per_branch;
                const int pair_row     = warp_n * (Schedule::kWarpRows / branches) + fragment * 8;
                const int row          = branch * loaded_rows + pair_row + b_row_offset;
                const int logical_byte = local_k64 * 32 + b_column_byte;
                const int physical_byte =
                    ((logical_byte >> 4) ^ ((row >> 1) & 3)) * 16 + (logical_byte & 15);
                const auto* address =
                    tensors.b_codes[stage] + row * Schedule::kCodeRowBytes + physical_byte;
                common::ldmatrix_x2(b_fragments[mma_n][0], b_fragments[mma_n][1],
                                    common::smem_addr(address));
                b_fragments[mma_n][0]=double_e0_signed_word(b_fragments[mma_n][0]);
                b_fragments[mma_n][1]=double_e0_signed_word(b_fragments[mma_n][1]);


                b_scales[mma_n] = 0x38383838u; // constant E4M3 1.0
            }

#pragma unroll
            for (int mma_m = 0; mma_m < Schedule::kMmaTokens; ++mma_m) {
#pragma unroll
                for (int mma_n = 0; mma_n < Schedule::kMmaRows; ++mma_n) {
                    common::mma_e0m3(
                        accumulators[mma_m][mma_n][0], accumulators[mma_m][mma_n][1],
                        accumulators[mma_m][mma_n][2], accumulators[mma_m][mma_n][3],
                        a_fragments[mma_n/(Schedule::kMmaRows/2)][mma_m][0], a_fragments[mma_n/(Schedule::kMmaRows/2)][mma_m][1], a_fragments[mma_n/(Schedule::kMmaRows/2)][mma_m][2],
                        a_fragments[mma_n/(Schedule::kMmaRows/2)][mma_m][3], b_fragments[mma_n][0], b_fragments[mma_n][1],
                        a_scales[mma_m], b_scales[mma_n]);
                }
            }
        }
        // Synchronize all consumers before any warp releases the stage to the
        // TMA producer. Warp-only synchronization failed extended replay checks.
        asm volatile("bar.sync 2, %0;" : : "r"(Schedule::kConsumerThreads) : "memory");
        if (lane == 0) { common::cta_mbarrier_arrive(&shared.empty[stage]); }
    }

    for(int plane=0;plane<2;++plane){
#pragma unroll
    for(int mt=0;mt<Schedule::kMmaTokens;++mt){
      int t0=token_begin+warp_m*Schedule::kWarpTokens+mt*16+(lane>>2);
#pragma unroll
      for(int mr=0;mr<Schedule::kMmaRows;++mr){
        constexpr int per=Schedule::kMmaRows/2;int d=mr/per;
        int r0=row_begin+warp_n*(Schedule::kWarpRows/2)+(mr%per)*8+2*(lane&3),nr=output_rows/2;
        float a0=t0<token_count?software_scales[d*5*token_count+(3+plane)*token_count+t0]:1.f;
        float a1=t0+8<token_count?software_scales[d*5*token_count+(3+plane)*token_count+t0+8]:1.f;
        float w0=plane==0?1.f:weight_scales[d*4*nr+3*nr+r0];
        float w1=plane==0?1.f:weight_scales[d*4*nr+3*nr+r0+1];
#pragma unroll
        for(int v=0;v<4;++v)accumulators[mt][mr][v]*=(v<2?a0:a1)*(v&1?w1:w0);
      }
    }
#pragma unroll 1
    for (int k_tile = main_k / Schedule::kBlockK + plane*group/Schedule::kBlockK; k_tile < main_k/ Schedule::kBlockK+(plane+1)*group/Schedule::kBlockK; ++k_tile) {
        const int stage                = k_tile % Schedule::kStages;
        const std::uint32_t full_phase = (k_tile / Schedule::kStages) & 1U;
        common::cta_mbarrier_wait(&shared.full[stage], full_phase);

#pragma unroll
        for (int local_k64 = 0; local_k64 < Schedule::kK64PerStage; ++local_k64) {
            if((k_tile-main_k/Schedule::kBlockK-plane*group/Schedule::kBlockK)*Schedule::kBlockK+local_k64*64>=Schedule::kCorrectionK)continue;
            unsigned a_fragments[2][Schedule::kMmaTokens][4];
            unsigned b_fragments[Schedule::kMmaRows][2];
            unsigned a_scales[Schedule::kMmaTokens];
            unsigned b_scales[Schedule::kMmaRows];

#pragma unroll
            for(int ad=0;ad<2;++ad)
#pragma unroll
            for (int mma_m = 0; mma_m < Schedule::kMmaTokens; ++mma_m) {
                const int row          = warp_m * Schedule::kWarpTokens + mma_m * 16 + a_row_offset;
                const int logical_byte = local_k64 * 32 + a_column_byte;
                const int physical_byte =
                    ((logical_byte >> 4) ^ ((row >> 1) & 3)) * 16 + (logical_byte & 15);
                const auto* address =
                    tensors.a_codes[stage] + (ad*Schedule::kBlockTokens+row) * Schedule::kCodeRowBytes + physical_byte;
                common::ldmatrix_x4(a_fragments[ad][mma_m][0], a_fragments[ad][mma_m][1],
                                    a_fragments[ad][mma_m][2], a_fragments[ad][mma_m][3],
                                    common::smem_addr(address));
                a_scales[mma_m] = 0x38383838u; // constant E4M3 1.0
            }

#pragma unroll
            for (int mma_n = 0; mma_n < Schedule::kMmaRows; ++mma_n) {
                constexpr int per_branch = Schedule::kMmaRows / branches;
                const int branch = mma_n / per_branch, fragment = mma_n % per_branch;
                const int pair_row     = warp_n * (Schedule::kWarpRows / branches) + fragment * 8;
                const int row          = branch * loaded_rows + pair_row + b_row_offset;
                const int logical_byte = local_k64 * 32 + b_column_byte;
                const int physical_byte =
                    ((logical_byte >> 4) ^ ((row >> 1) & 3)) * 16 + (logical_byte & 15);
                const auto* address =
                    tensors.b_codes[stage] + row * Schedule::kCodeRowBytes + physical_byte;
                common::ldmatrix_x2(b_fragments[mma_n][0], b_fragments[mma_n][1],
                                    common::smem_addr(address));
                b_scales[mma_n] = 0x38383838u; // constant E4M3 1.0
            }

#pragma unroll
            for (int mma_m = 0; mma_m < Schedule::kMmaTokens; ++mma_m) {
#pragma unroll
                for (int mma_n = 0; mma_n < Schedule::kMmaRows; ++mma_n) {
                    common::mma_e0m3(
                        accumulators[mma_m][mma_n][0], accumulators[mma_m][mma_n][1],
                        accumulators[mma_m][mma_n][2], accumulators[mma_m][mma_n][3],
                        a_fragments[mma_n/(Schedule::kMmaRows/2)][mma_m][0], a_fragments[mma_n/(Schedule::kMmaRows/2)][mma_m][1], a_fragments[mma_n/(Schedule::kMmaRows/2)][mma_m][2],
                        a_fragments[mma_n/(Schedule::kMmaRows/2)][mma_m][3], b_fragments[mma_n][0], b_fragments[mma_n][1],
                        a_scales[mma_m], b_scales[mma_n]);
                }
            }
        }
        // Synchronize all consumers before any warp releases the stage to the
        // TMA producer. Warp-only synchronization failed extended replay checks.
        asm volatile("bar.sync 2, %0;" : : "r"(Schedule::kConsumerThreads) : "memory");
        if (lane == 0) { common::cta_mbarrier_arrive(&shared.empty[stage]); }
    }

    }

#pragma unroll
    for(int mt=0;mt<Schedule::kMmaTokens;++mt){
      int t0=token_begin+warp_m*Schedule::kWarpTokens+mt*16+(lane>>2);
#pragma unroll
      for(int mr=0;mr<Schedule::kMmaRows;++mr){
        constexpr int per=Schedule::kMmaRows/2;int d=mr/per;
        int r0=row_begin+warp_n*(Schedule::kWarpRows/2)+(mr%per)*8+2*(lane&3),nr=output_rows/2;
        float a0=t0<token_count?software_scales[d*5*token_count+2*token_count+t0]:0.f;
        float a1=t0+8<token_count?software_scales[d*5*token_count+2*token_count+t0+8]:0.f;
        float w0=weight_scales[d*4*nr+2*nr+r0],w1=weight_scales[d*4*nr+2*nr+r0+1];
#pragma unroll
        for(int v=0;v<4;++v)accumulators[mt][mr][v]*=(v<2?a0:a1)*(v&1?w1:w0);
      }
    }
    // The epilogue reuses the tensor pipeline's shared-memory storage. All consumer
    // warps must finish their final tensor reads before any warp starts overwriting it.
    asm volatile("bar.sync 1, %0;" : : "r"(Schedule::kConsumerThreads) : "memory");

    constexpr bool collective = requires {
        epilogue.template finish_tile<Schedule, false>(
            output, shared_bytes, accumulators, row_begin, token_begin, output_rows, token_count);
    };
    static_assert(!Rows::kPaired || collective, "paired TMA rows require a collective epilogue");
    if constexpr (collective) {
#pragma unroll
        for (int mt = 0; mt < Schedule::kMmaTokens; ++mt)
#pragma unroll
            for (int mr = 0; mr < Schedule::kMmaRows; ++mr)
#pragma unroll
                for (int v = 0; v < 4; ++v) accumulators[mt][mr][v] *= alpha;
        epilogue.template finish_tile<Schedule, false>(
            output, shared_bytes, accumulators, row_begin, token_begin, output_rows, token_count);
    } else {
        constexpr int stride = Schedule::kBlockRows + 8;
        auto* tile           = shared.scratch.output;
        const int ar = lane >> 2, ac = 2 * (lane & 3);
#pragma unroll
        for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
            const int t0 = warp_m * Schedule::kWarpTokens + mt * 16 + ar, t1 = t0 + 8;
#pragma unroll
            for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                const int row = warp_n * Schedule::kWarpRows + mr * 8 + ac;
                float a = accumulators[mt][mr][0] * alpha, b = accumulators[mt][mr][1] * alpha;
                float c = accumulators[mt][mr][2] * alpha, d = accumulators[mt][mr][3] * alpha;
                if (token_begin + t0 < token_count) {
                    a = epilogue.apply(row_begin + row, token_begin + t0, a);
                    b = epilogue.apply(row_begin + row + 1, token_begin + t0, b);
                }
                if (token_begin + t1 < token_count) {
                    c = epilogue.apply(row_begin + row, token_begin + t1, c);
                    d = epilogue.apply(row_begin + row + 1, token_begin + t1, d);
                }
                *reinterpret_cast<__nv_bfloat162*>(tile + t0 * stride + row) =
                    __floats2bfloat162_rn(a, b);
                *reinterpret_cast<__nv_bfloat162*>(tile + t1 * stride + row) =
                    __floats2bfloat162_rn(c, d);
            }
        }
        asm volatile("bar.sync 1, %0;" ::"r"(Schedule::kConsumerThreads) : "memory");
        for (int item = consumer_thread; item < Schedule::kBlockTokens * (Schedule::kBlockRows / 8);
             item += Schedule::kConsumerThreads) {
            const int t = item / (Schedule::kBlockRows / 8),
                      r = (item % (Schedule::kBlockRows / 8)) * 8;
            if (token_begin + t < token_count)
                linear_store_bf16_vector(output, row_begin + r, token_begin + t,
                                         common::load_vec<uint4>(tile + t * stride + r));
        }
    }
}

struct DualFinish{
 bf* output;int rows;
 template<class S> static constexpr int kSharedBytes=0;
 template<class S,bool Full,class O> __device__ void finish_tile(O,unsigned char* scratch,float(&v)[S::kMmaTokens][S::kMmaRows][4],int rb,int tb,int,int tokens)const{
  int tid=threadIdx.x-S::kProducerThreads,warp=tid/32,lane=tid&31;constexpr int half=S::kMmaRows/2,cols=S::kBlockRows/2,stride=cols+8;
  bf* tile=(bf*)scratch;
#pragma unroll
  for(int mt=0;mt<S::kMmaTokens;++mt)
#pragma unroll
  for(int mr=0;mr<half;++mr)
#pragma unroll
  for(int j=0;j<4;j+=2){int t=(warp/S::kWarpsRows)*S::kWarpTokens+mt*16+(lane>>2)+(j>=2?8:0);int r=(warp%S::kWarpsRows)*(S::kWarpRows/2)+mr*8+2*(lane&3);float a=v[mt][mr][j],b=v[mt][mr][j+1];a=(a/(1.f+expf(-a)))*v[mt][mr+half][j];b=(b/(1.f+expf(-b)))*v[mt][mr+half][j+1];*reinterpret_cast<__nv_bfloat162*>(tile+t*stride+r)=__floats2bfloat162_rn(a,b);}
  asm volatile("bar.sync 1, %0;"::"r"(S::kConsumerThreads):"memory");
  for(int i=tid;i<S::kBlockTokens*(cols/8);i+=S::kConsumerThreads){int t=i/(cols/8),r=(i%(cols/8))*8;if(tb+t<tokens)*reinterpret_cast<uint4*>(output+std::int64_t(tb+t)*rows+rb+r)=*reinterpret_cast<uint4*>(tile+t*stride+r);}
 }
};
template<class S> __global__ __launch_bounds__(S::kThreads,1)
void dual_kernel(const __grid_constant__ ShiTmaDescriptors desc,const float* sa,const float* sw,bf* out,int t,int kc){
 dual_compute<S,DualFinish,LinearBf16Output,DualRows>(desc,1.f,DualFinish{out,NR},LinearBf16Output{out,NR},t,2*NR,NK+2*kc,0,sa,kc,NK,sw,nullptr,0);
}
template<int G> void dual_core(const unsigned char* a,const unsigned char* w,const unsigned char* wc,const float* sa,const float* sw,bf* out,int t,int kc,cudaStream_t stream,bool tiled){
 using S=Sched<256,128,G,2,128>;ShiTmaDescriptors d{};d.tiled_base=tiled;int kt=NK+2*kc;
 d.a_codes=make_tma_2d((void*)a,CU_TENSOR_MAP_DATA_TYPE_UINT8,kt/2,t,kt/2,64,S::kBlockTokens,CU_TENSOR_MAP_SWIZZLE_64B,"dual A gate");
 d.a_scales=make_tma_2d((void*)(a+std::int64_t(t)*kt/2),CU_TENSOR_MAP_DATA_TYPE_UINT8,kt/2,t,kt/2,64,S::kBlockTokens,CU_TENSOR_MAP_SWIZZLE_64B,"dual A up");
 d.b_codes=shi_weight_tma(w,NK,2*NR,S::kBlockRows/2,"dual W",tiled);
 d.b_scales=make_tma_2d((void*)wc,CU_TENSOR_MAP_DATA_TYPE_UINT8,kc,2*NR,kc,64,S::kBlockRows/2,CU_TENSOR_MAP_SWIZZLE_64B,"dual WC");
 CUDA_CHECK(cudaFuncSetAttribute(dual_kernel<S>,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(DualShared<S>)));
 dual_kernel<S><<<dim3(NR/(S::kBlockRows/2),(t+S::kBlockTokens-1)/S::kBlockTokens),S::kThreads,sizeof(DualShared<S>),stream>>>(d,sa,sw,out,t,kc);
}
