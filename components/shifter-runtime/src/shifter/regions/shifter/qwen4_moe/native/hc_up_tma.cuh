// Large-window hyperconnection up-mix, ported from NInfer's RTX 5090 up_tma (gated_residual/mix/fp8/rtx5090/
// tma_up.cuh with the normalizing PackedGateOutput epilogue of fused_h2048). Kept: the 64-token x 128-row schedule
// (8 warps, BK 128), two stages covering K = 256 with four per-stream weight slices, and the packed gate layout
// in shared memory. Changed: INT8 tensor-core stage (pquant_s8_compute_stage) over INT8 low-rank codes with one
// scale per token (amax / 127) instead of E4M3; Qwen4's rebuilt normalization and BF16 gate/product rounding.
// TMA builds stage the operands with TMA (up_tma); builds without TMA stage the same tiles with cp.async
// (up_staged). For BK 128 the TMA 128-byte swizzle and the ldmatrix XOR layout are the same permutation, so
// both kernels share the compute stage and the epilogue and produce identical results.
// Included inside shifter_native::models::qwen4_moe::{anon} after up_mix.cuh.
namespace up_tma_port {
namespace od = shifter_native::ops::detail;
namespace oc = shifter_native::ops::common;
using S = od::A8MmaSchedule<64, 128, 128, 2, 4, 2, 1, shifter_native::ops::Cache::cg, shifter_native::ops::Cache::ca,
                            od::MmaFragmentPipeline::PingPong, od::MmaRaster::RowFast>;
struct Schedule : S {
    static constexpr bool kTmaSwizzle = true;
    static constexpr int kOperandBytes = S::kStages * (S::kBlockRows + S::kBlockTokens) * S::kBlockK;
    static constexpr int kSharedBytes = kOperandBytes + S::kStages * 8;
};
// cp.async staging writes the XOR layout that pquant_s8_compute_stage reads when kTmaSwizzle is false.
struct StagedSchedule : S {
    static constexpr int kOperandBytes = Schedule::kOperandBytes;
    static constexpr int kSharedBytes = kOperandBytes;
};
constexpr int Rows = Schedule::kBlockRows, Tokens = Schedule::kBlockTokens, K = Schedule::kBlockK, F = Rows / HC;
static_assert(K * 2 == LR && Rows * Tokens * 4 <= Schedule::kOperandBytes);
static_assert(K == 128 && S::kSegmentsPerRow == 8, "TMA 128-byte swizzle equals the XOR layout only for 128-byte rows");

__device__ __forceinline__ int gate_at(int row, int token) {
    return ((row / 8) * (Tokens / 8) + token / 8) * 64 + ((token % 8) ^ ((row / 8) % 4)) * 8 + row % 8;
}

// One warp per token: x = scale * code, scale = max|x| / 127.
__global__ void encode_low(const B* __restrict__ low, std::int8_t* __restrict__ codes, float* __restrict__ scales, int tokens) {
    const int token = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (token >= tokens) return;
    struct alignas(16) Pack { B v[8]; };
    const Pack p = reinterpret_cast<const Pack*>(low + std::int64_t(token) * LR)[lane];
    float x[8], peak = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { x[i] = f(p.v[i]); peak = fmaxf(peak, fabsf(x[i])); }
    peak = __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(peak)));
    const float scale = peak > 0.f ? peak / 127.f : 0.f, inverse = scale > 0.f ? 1.f / scale : 0.f;
    unsigned packed[2] = {};
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        packed[i / 4] |= unsigned(int(fminf(fmaxf(rintf(x[i] * inverse), -127.f), 127.f)) & 255) << (8 * (i % 4));
    reinterpret_cast<uint2*>(codes + std::int64_t(token) * LR)[lane] = make_uint2(packed[0], packed[1]);
    if (!lane) scales[token] = scale;
}

struct Args {
    const float* x_scales; const B* w_scales; const B* residual; const float* inverse; const float* gain; B* mixed; int tokens;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
struct alignas(16) Pack { B v[8]; };
constexpr int Vectors = F / 8;
// One (token, eight columns) item per thread: its four stream vectors of the residual can load ahead of the GEMM.
constexpr bool kOneItem = Tokens * Vectors == S::kThreads;
__device__ __forceinline__ void load_residual(const Args& a, int row_tile, int token0, Pack (&r)[HC]) {
    const int t = threadIdx.x / Vectors, d = row_tile * F + threadIdx.x % Vectors * 8;
    const std::int64_t token = token0 + t;
    #pragma unroll
    for (int c = 0; c < HC; ++c)
        if (token < a.tokens) r[c] = *reinterpret_cast<const Pack*>(a.residual + token * D + c * N + d);
}
// The gates go to shared memory (the operand tiles are free by now), then each thread mixes eight columns of a token.
// `prefetched` holds the thread's residual vectors when kOneItem (else null: loaded here).
template<class Sum>
__device__ __forceinline__ void finish(const Sum (&acc)[S::kMmaTokens][S::kMmaRows][4], unsigned char* shared,
                                       const Args& a, int row_tile, int token0, const Pack* prefetched = nullptr) {
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    auto* gates = reinterpret_cast<float*>(shared);
    const int warp_token = warp / S::kWarpsRows, warp_row = warp % S::kWarpsRows;
    // rounded_gate in phases: the logits of all the thread's gates first, then the fast sigmoid without a branch
    // per gate (so the exponentials interleave), then the accurate form for logits below -86 only when some
    // logit needs it. This preserves the rounded_gate result.
    float logit[S::kMmaTokens][S::kMmaRows][4];
    bool far = false;
    #pragma unroll
    for (int mt = 0; mt < S::kMmaTokens; ++mt) {
        const int t = warp_token * S::kWarpTokens + mt * 16 + lane / 4;
        const float s0 = a.x_scales && token0 + t < a.tokens ? a.x_scales[token0 + t] : 0.f;
        const float s1 = a.x_scales && token0 + t + 8 < a.tokens ? a.x_scales[token0 + t + 8] : 0.f;
        #pragma unroll
        for (int mr = 0; mr < S::kMmaRows; ++mr) {
            const int r = warp_row * S::kWarpRows + mr * 8 + 2 * (lane % 4);
            const int parent = r / F * N + row_tile * F + r % F;
            const auto& v = acc[mt][mr];
            if constexpr (std::is_same_v<Sum, float>) {   // BF16 operands carry their scales
                #pragma unroll
                for (int j = 0; j < 4; ++j) logit[mt][mr][j] = f(b(v[j]));
            } else {
                const float2 ws = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a.w_scales + parent));
                logit[mt][mr][0] = f(b(float(v[0]) * s0 * ws.x));
                logit[mt][mr][1] = f(b(float(v[1]) * s0 * ws.y));
                logit[mt][mr][2] = f(b(float(v[2]) * s1 * ws.x));
                logit[mt][mr][3] = f(b(float(v[3]) * s1 * ws.y));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) far |= logit[mt][mr][j] < -86.f;
        }
    }
    float gate[S::kMmaTokens][S::kMmaRows][4];
    #pragma unroll
    for (int mt = 0; mt < S::kMmaTokens; ++mt)
        #pragma unroll
        for (int mr = 0; mr < S::kMmaRows; ++mr)
            #pragma unroll
            for (int j = 0; j < 4; ++j) gate[mt][mr][j] = __fdividef(1.f, 1.f + __expf(-logit[mt][mr][j]));
    if (far) {
        #pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt)
            #pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (logit[mt][mr][j] < -86.f) gate[mt][mr][j] = sigmoid(logit[mt][mr][j]);
    }
    #pragma unroll
    for (int mt = 0; mt < S::kMmaTokens; ++mt) {
        const int t = warp_token * S::kWarpTokens + mt * 16 + lane / 4;
        #pragma unroll
        for (int mr = 0; mr < S::kMmaRows; ++mr) {
            const int r = warp_row * S::kWarpRows + mr * 8 + 2 * (lane % 4);
            const auto& g = gate[mt][mr];
            *reinterpret_cast<float2*>(gates + gate_at(r, t)) = make_float2(f(b(g[0])), f(b(g[1])));
            *reinterpret_cast<float2*>(gates + gate_at(r, t + 8)) = make_float2(f(b(g[2])), f(b(g[3])));
        }
    }
    __syncthreads();
    for (int i = tid; i < Tokens * Vectors; i += S::kThreads) {
        const int t = i / Vectors, d = row_tile * F + i % Vectors * 8;
        const std::int64_t token = token0 + t;
        if (token >= a.tokens) continue;
        float sum[8] = {};
        #pragma unroll
        for (int c = 0; c < HC; ++c) {
            const Pack r = prefetched ? prefetched[c] : *reinterpret_cast<const Pack*>(a.residual + token * D + c * N + d);
            const float inv = a.inverse[token * HC + c];
            const float* g = gates + gate_at(c * F + (d - row_tile * F), t);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float x = f(b(f(r.v[j]) * inv * (1.f + a.gain[c * N + d + j])));
                sum[j] += f(b(x * g[j]));
            }
        }
        Pack out;
        #pragma unroll
        for (int j = 0; j < 8; ++j) out.v[j] = b(sum[j] / (float) HC);
        *reinterpret_cast<Pack*>(a.mixed + token * N + d) = out;
    }
}
#endif

#if SHIFTER_NATIVE_HAS_TMA
__global__ __launch_bounds__(Schedule::kThreads, 1) void up_tma(const __grid_constant__ od::PquantS8TmaDescriptors maps, Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    constexpr int row_tiles = D / Rows;
    const int row_tile = blockIdx.x % row_tiles, token0 = blockIdx.x / row_tiles * Tokens;
    extern __shared__ __align__(128) unsigned char shared[];
    auto* weights = shared + Schedule::kStages * Tokens * K;
    auto* barriers = reinterpret_cast<std::uint64_t*>(shared + Schedule::kOperandBytes);
    if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < Schedule::kStages; ++k) oc::cta_mbarrier_init(barriers + k, 1);
        oc::cta_mbarrier_fence_init();
        #pragma unroll
        for (int k = 0; k < Schedule::kStages; ++k) {
            oc::cta_mbarrier_arrive_expect_tx(barriers + k, (Rows + Tokens) * K);
            #pragma unroll
            for (int stream = 0; stream < HC; ++stream)
                oc::tma_load_2d(weights + (k * Rows + stream * F) * K, &maps.weight, k * K, stream * N + row_tile * F, barriers + k);
            oc::tma_load_2d(shared + k * Tokens * K, &maps.activation[0], k * K, token0, barriers + k);
        }
    }
    __syncthreads();
    int acc[Schedule::kMmaTokens][Schedule::kMmaRows][4]{};
    #pragma unroll
    for (int k = 0; k < Schedule::kStages; ++k) {
        oc::cta_mbarrier_wait(barriers + k, 0U);
        od::pquant_s8_compute_stage<Schedule>(shared + k * Tokens * K, weights + k * Rows * K, acc, warp, lane);
    }
    __syncthreads();   // the operand tiles become the gate storage
    finish(acc, shared, a, row_tile, token0);
#endif
}
#endif

// SM80 staging: every thread issues its 16-byte copies of both K halves up front (one commit group per half), so
// the second half lands while the first is multiplied. Tokens past the window are zero-filled, as TMA does.
__global__ __launch_bounds__(StagedSchedule::kThreads, 2) void up_staged(const std::int8_t* __restrict__ codes_x,
                                                                         const std::int8_t* __restrict__ codes_w, Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    constexpr int row_tiles = D / Rows, segments = K / 16;
    const int row_tile = blockIdx.x % row_tiles, token0 = blockIdx.x / row_tiles * Tokens;
    extern __shared__ __align__(128) unsigned char shared[];
    auto* weights = shared + StagedSchedule::kStages * Tokens * K;
    #pragma unroll
    for (int k = 0; k < StagedSchedule::kStages; ++k) {
        #pragma unroll
        for (int i = tid; i < Tokens * segments; i += StagedSchedule::kThreads) {
            const int t = i / segments, segment = i % segments;
            const bool valid = token0 + t < a.tokens;
            const auto* source = codes_x + (valid ? std::int64_t(token0 + t) * LR : 0) + k * K + segment * 16;
            oc::cp_async_zfill<16, shifter_native::ops::Cache::cg>(
                shared + k * Tokens * K + t * K + ((segment ^ (t & 7)) << 4), source, valid ? 16 : 0);
        }
        #pragma unroll
        for (int i = tid; i < Rows * segments; i += StagedSchedule::kThreads) {
            const int r = i / segments, segment = i % segments;
            const std::int64_t row = std::int64_t(r / F) * N + row_tile * F + r % F;
            oc::cp_async<16, shifter_native::ops::Cache::cg>(
                weights + k * Rows * K + r * K + ((segment ^ (r & 7)) << 4), codes_w + row * LR + k * K + segment * 16);
        }
        oc::cp_commit();
    }
    // The residual is read only by the epilogue: its loads overlap the operand copies and the GEMM.
    static_assert(kOneItem);
    Pack residual[HC];
    load_residual(a, row_tile, token0, residual);
    int acc[StagedSchedule::kMmaTokens][StagedSchedule::kMmaRows][4]{};
    oc::cp_wait<1>();
    __syncthreads();
    od::pquant_s8_compute_stage<StagedSchedule>(shared, weights, acc, warp, lane);
    oc::cp_wait<0>();
    __syncthreads();
    od::pquant_s8_compute_stage<StagedSchedule>(shared + Tokens * K, weights + Rows * K, acc, warp, lane);
    __syncthreads();   // the operand tiles become the gate storage
    finish(acc, shared, a, row_tile, token0, residual);
#endif
}

// BF16 rows and low-rank inputs on the same tiles: K = 256 is four slices of 128 bytes through the two stages.
__global__ __launch_bounds__(StagedSchedule::kThreads, 2) void up_bf16(const B* __restrict__ low, const B* __restrict__ weights_in, Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    constexpr int row_tiles = D / Rows, segments = K / 16, slices = LR * 2 / K, stages = StagedSchedule::kStages;
    static_assert(stages == 2);
    const int row_tile = blockIdx.x % row_tiles, token0 = blockIdx.x / row_tiles * Tokens;
    extern __shared__ __align__(128) unsigned char shared[];
    auto* weights = shared + stages * Tokens * K;
    const auto load = [&](int slice) {
        const int k = slice % stages;
        #pragma unroll
        for (int i = tid; i < Tokens * segments; i += StagedSchedule::kThreads) {
            const int t = i / segments, segment = i % segments;
            const bool valid = token0 + t < a.tokens;
            const auto* source = low + (valid ? std::int64_t(token0 + t) * LR : 0) + (slice * K + segment * 16) / 2;
            oc::cp_async_zfill<16, shifter_native::ops::Cache::cg>(
                shared + k * Tokens * K + t * K + ((segment ^ (t & 7)) << 4), source, valid ? 16 : 0);
        }
        #pragma unroll
        for (int i = tid; i < Rows * segments; i += StagedSchedule::kThreads) {
            const int r = i / segments, segment = i % segments;
            const std::int64_t row = std::int64_t(r / F) * N + row_tile * F + r % F;
            oc::cp_async<16, shifter_native::ops::Cache::cg>(
                weights + k * Rows * K + r * K + ((segment ^ (r & 7)) << 4), weights_in + row * LR + (slice * K + segment * 16) / 2);
        }
        oc::cp_commit();
    };
    load(0);
    load(1);
    Pack residual[HC];
    load_residual(a, row_tile, token0, residual);
    float acc[StagedSchedule::kMmaTokens][StagedSchedule::kMmaRows][4]{};
    #pragma unroll
    for (int slice = 0; slice < slices; ++slice) {
        if (slice + 1 < slices) oc::cp_wait<1>();
        else oc::cp_wait<0>();
        __syncthreads();
        const int k = slice % stages;
        od::pquant_s8_compute_stage<StagedSchedule>(shared + k * Tokens * K, weights + k * Rows * K, acc, warp, lane);
        __syncthreads();   // the stage takes a later slice, or the gates
        if (slice + stages < slices) load(slice + stages);
    }
    finish(acc, shared, a, row_tile, token0, residual);
#endif
}
}  // namespace up_tma_port
