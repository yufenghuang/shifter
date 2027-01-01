// The mixer of up to eight columns as one persistent kernel, for cards without programmatic dependent launch: there every
// kernel boundary drains the card, and the four kernels of hc_float_chain lose more time to that than to their work. Here all
// blocks request their weights first and the phases hand over through flags in global memory. The operations and their order
// are those of hc_float_chain on SQ8 rows, so the results are the same bits.
// Included from materialize.cu.
#pragma once

namespace hc_persistent {
using B = __nv_bfloat16;
constexpr int kTotal = kHcWidth * kHcStreams, kColumns = 8, kFeatures = 8, kSlice = kHcRank / 4, kStride = kSlice + 16;
constexpr int kRowTiles = (kHcRows + 15) / 16, kParts = kHcStreams * kHcFloatSplit;
constexpr int kDownBlocks = kRowTiles * kParts, kBlocks = kHcWidth / kFeatures;
// Blocks below this wait for blocks after them, so this many must run at the same time.
constexpr int kResident = kDownBlocks + kHcStreams * kColumns;
static_assert(kResident <= kBlocks);
// Flags, each in a sector of its own: columns ready per stream, partial sums per row tile, finished row tiles, finished blocks.
constexpr int kApart = 16, kPartFlag = kHcStreams, kReadyFlag = kPartFlag + kRowTiles, kDoneFlag = kReadyFlag + 1, kFlags = kDoneFlag + 1;
static_assert(kFlags * kApart * sizeof(unsigned) <= kPackedHcFlagBytes);

struct Shared {
    alignas(16) std::int8_t up[8][16][kStride];
    union {
        struct { alignas(16) B z[kHcWidth]; alignas(16) float rotated[kHcWidth]; float sums[8]; float inverse; } norm;
        float partial[8][16][kColumns];
        alignas(16) B latent[kColumns][kHcRank + 8];
        float dots[4][32][kColumns + 1];
    };
    int last;
};

__device__ __forceinline__ void request(void* to, const void* from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(to))), "l"(from));
}
__device__ __forceinline__ void close_requests() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void await_requests() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ unsigned acquire(const unsigned* word) {
    unsigned value;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(word) : "memory");
    return value;
}
// The block waits for a count. A hand-over that never comes is a fault, not a hang.
__device__ __forceinline__ void await(const unsigned* word, unsigned count) {
    if (!threadIdx.x) {
        for (unsigned tries = 0; acquire(word) < count; ++tries)
            if (tries > 200000000u) __trap();
    }
    __syncthreads();
}
// The writes of the whole block, then one arrival; returns the arrivals before it (thread 0 only). The barrier hands the
// block's writes to thread 0, whose atomic releases them and acquires those of the blocks before it: cheaper than full fences.
__device__ __forceinline__ unsigned arrive(unsigned* word) {
    __syncthreads();
    unsigned before = 0;
    if (!threadIdx.x) asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(before) : "l"(word) : "memory");
    return before;
}
// Asks for this block's share of the weights that the next kernels read, 32 bytes a load, so that they come into L2 while the
// mixer waits for itself. (The prefetch instruction does nothing on these cards.) The words are used only when the block ends:
// taking their registers again would wait for the loads.
constexpr unsigned kAheadLoads = 2, kAheadBytes = kAheadLoads * 256 * 32;
struct Ahead {
    unsigned word[kAheadLoads]{};
    __device__ __forceinline__ void request(const ProjectionReadAhead& from, unsigned block) {
        const std::uint8_t* at = nullptr;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const unsigned blocks = from.bytes[i] / kAheadBytes;
            if (!at && block < blocks) at = from.codes[i] + std::size_t(block) * kAheadBytes + threadIdx.x * 32;
            block -= blocks;     // wraps past the last range that is taken
        }
        if (at)
            #pragma unroll
            for (unsigned k = 0; k < kAheadLoads; ++k) asm volatile("ld.global.u32 %0, [%1];" : "=r"(word[k]) : "l"(at + k * 256 * 32));
    }
    __device__ __forceinline__ void finish(unsigned* never) const {
        unsigned loaded = 0;
        #pragma unroll
        for (const unsigned w : word) loaded ^= w;
        if (loaded == 0x9e3779b9u && gridDim.y > 1) *never = loaded;       // the grid has one row
    }
};

// hc_norm_rotate_cols<SQ9>.
template<class Request>
__device__ __forceinline__ void norm(const PackedHcRead& args, Shared& s, int stream, int column, Request then) {
    struct alignas(16) Pack { B v[8]; };
    const int tid = threadIdx.x, base = stream * kHcWidth, offset = tid * 8, index = base + offset;
    const uint2 signs = reinterpret_cast<const uint2*>(args.down.signs + base)[tid];
    const float4 gain[2] = {*reinterpret_cast<const float4*>(args.norm + index), *reinterpret_cast<const float4*>(args.norm + index + 4)};
    auto* residual = static_cast<B*>(args.residual) + column * kTotal;
    Pack values = reinterpret_cast<const Pack*>(residual + base)[tid], block{};
    B pending{};
    if (args.previous) {
        block = reinterpret_cast<const Pack*>(static_cast<const B*>(args.previous) + column * kHcWidth)[tid];
        pending = static_cast<const B*>(args.previous_gates)[column * kHcStreams + stream];
    }
    then();     // every phase waits for this one: its loads come before the block's weights
    float sum = 0.f;
    if (args.previous) {
        const float gate = round_bf16(float(pending) / kHcStreams);
        const float factor = 2.f * round_bf16(1.f / (1.f + expf(-gate)));
        #pragma unroll
        for (int i = 0; i < 8; ++i) values.v[i] = __float2bfloat16_rn(float(values.v[i]) + round_bf16(factor * float(block.v[i])));
        *reinterpret_cast<Pack*>(residual + index) = values;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = float(values.v[i]), b = float(values.v[i + 1]);
        sum += a * a + b * b;
    }
    sum = common::block_reduce_sum<256>(sum, s.norm.sums);
    if (!tid) s.norm.inverse = rsqrtf(sum / kHcWidth + args.epsilon);
    __syncthreads();
    const float inverse = s.norm.inverse;
    Pack normalized;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        normalized.v[i] = __float2bfloat16_rn(float(values.v[i]) * inverse * (1.f + (&gain[i / 4].x)[i % 4]));
    *reinterpret_cast<Pack*>(static_cast<B*>(args.normalized) + column * kTotal + index) = normalized;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        normalized.v[i] = __ushort_as_bfloat16(__bfloat16_as_ushort(normalized.v[i]) ^
                                               ((((i < 4 ? signs.x : signs.y) >> (8 * (i % 4))) & 128u) << 8));
    *reinterpret_cast<Pack*>(s.norm.z + offset) = normalized;
    __syncthreads();
    hc_rotate_signed_stream(s.norm.z, s.norm.rotated);
    __syncthreads();
    auto* halves = reinterpret_cast<B*>(args.rotation) + std::size_t(column) * 2 * kTotal;
    Pack high, low;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = offset + i;
        const float v = s.norm.rotated[j ^ (((j >> 5) & 3) << 2)];
        high.v[i] = __float2bfloat16_rn(v);
        low.v[i] = __float2bfloat16_rn(v - __bfloat162float(high.v[i]));
    }
    *reinterpret_cast<Pack*>(halves + index) = high;
    *reinterpret_cast<Pack*>(halves + kTotal + index) = low;
}

__global__ __launch_bounds__(256, 4) void mixer(const PackedHcRead args, int columns) {
    __shared__ Shared s;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int feature = blockIdx.x * kFeatures, tile = warp / 4, part = warp % 4;
    auto* flags = args.flags;
    const int norms = kHcStreams * columns, down = int(blockIdx.x) - norms;
    const bool projects = down >= 0 && down < kDownBlocks;
    const int split = down % kHcFloatSplit, stream = down % kParts / kHcFloatSplit, row0 = down / kParts * 16;
    const int k0 = split * (kHcWidth / kHcFloatSplit) + warp * 128 + 32 * t;
    float_rows::Codes<PackedRowEncoding::SQ8> codes[2];
    if (projects) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = row0 + g + 8 * h;
            const bool low = row < kHcRank;
            const int at = low ? row : min(row - kHcRank, kHcStreams - 1);
            codes[h].load((low ? args.down.codes : args.inject.codes) + std::size_t(at) * kTotal + stream * kHcWidth + k0);
        }
    }
    const auto request_up = [&] {
        const int load_row = tile * 16 + lane / 2;
        const int row = load_row / kFeatures * kHcWidth + feature + load_row % kFeatures;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int k = half * 32 + (lane % 2) * 16;
            request(&s.up[warp][lane / 2][k], args.up.codes + std::size_t(row) * kHcRank + part * kSlice + k);
        }
        close_requests();
    };
    Ahead ahead;
    if (down >= 0) request_up();
    if (down < 0) {
        const int from = blockIdx.x % kHcStreams;
        norm(args, s, from, blockIdx.x / kHcStreams, request_up);
        ahead.request(args.read_ahead, blockIdx.x);
        arrive(flags + from * kApart);
        __syncthreads();
    } else if (projects) {
        await(flags + stream * kApart, columns);
        float acc[4]{};
        const auto* x = reinterpret_cast<const B*>(args.rotation) + std::size_t(min(g, columns - 1)) * 2 * kTotal + stream * kHcWidth + k0;
        float_rows::Values high, low;
        high.load(x);
        low.load(x + kTotal);
        ahead.request(args.read_ahead, blockIdx.x);
        float_rows::multiply(acc, codes[0], codes[1], high);
        float_rows::multiply(acc, codes[0], codes[1], low);
        *reinterpret_cast<float2*>(&s.partial[warp][g][2 * t]) = make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(&s.partial[warp][g + 8][2 * t]) = make_float2(acc[2], acc[3]);
        __syncthreads();
        const int r = tid / kColumns, c = tid % kColumns, row = row0 + r;
        const bool mine = r < 16 && row < kHcRows && c < columns;
        const auto at = [&](int p) { return args.rotated + c * kTotal + p * kHcRows + row; };
        if (mine) {
            float sum = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s.partial[w][r][c];
            *at(stream * kHcFloatSplit + split) = sum;
        }
        const unsigned before = arrive(flags + (kPartFlag + row0 / 16) * kApart);
        if (!tid) s.last = before == kParts - 1;
        __syncthreads();
        if (s.last) {
            // The last of a row tile's blocks adds the partial sums, as hc_finish_down does.
            __threadfence();
            if (mine) {
                float v = 0.f;
                #pragma unroll
                for (int p = 0; p < kHcStreams; ++p) {
                    const float both = *at(p * kHcFloatSplit) + *at(p * kHcFloatSplit + 1);
                    v = p ? v + both : both;
                }
                if (row < kHcRank) {
                    const float a = round_bf16(round_bf16(v * float_rows::scale(args.down.scales, row)) / kHcStreams);
                    static_cast<B*>(args.low_rank)[c * kHcRank + row] = __float2bfloat16_rn(a * (1.f / (1.f + expf(-a))));
                } else {
                    static_cast<B*>(args.injection)[c * kHcStreams + row - kHcRank] =
                        __float2bfloat16_rn(v * float_rows::scale(args.inject.scales, row - kHcRank));
                }
            }
            if (row0 < kHcRank) arrive(flags + kReadyFlag * kApart);
            __syncthreads();
        }
    }
    // hc_up_mix_cols<1, SQ8>, its codes converted ahead of the wait.
    const int out_index = lane / kFeatures * kHcWidth + feature + lane % kFeatures;
    const float out_scale = float_rows::scale(args.up.scales, out_index);
    await_requests();
    __syncthreads();
    if (down >= kDownBlocks) ahead.request(args.read_ahead, blockIdx.x);
    unsigned fragment[kSlice / 16][4], converted = 0;
    #pragma unroll
    for (int k = 0; k < kSlice / 16; ++k) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const auto* v = reinterpret_cast<const unsigned*>(&s.up[warp][g + 8 * h][16 * k]);
            const unsigned four = __byte_perm(v[t / 2], v[2 + t / 2], t & 1 ? 0x7632 : 0x5410);
            float_rows::s8x4_to_bf16(four, fragment[k][h], fragment[k][2 + h]);
            converted ^= fragment[k][h] ^ fragment[k][2 + h];
        }
    }
    if (converted | unsigned(columns)) await(flags + kReadyFlag * kApart, kHcRank / 16);
    #pragma unroll
    for (int c = 0; c < kColumns; ++c)
        s.latent[c][tid] = c < columns ? static_cast<const B*>(args.low_rank)[c * kHcRank + tid] : __float2bfloat16_rn(0.f);
    const B stream_value = warp < columns ? static_cast<const B*>(args.normalized)[warp * kTotal + out_index] : __float2bfloat16_rn(0.f);
    __syncthreads();
    float acc[4]{};
    #pragma unroll
    for (int k = 0; k < kSlice; k += 16) {
        const auto* b = &s.latent[g][part * kSlice + k + 2 * t];
        const auto& a = fragment[k / 16];
        common::mma_bf16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], *reinterpret_cast<const unsigned*>(b),
                         *reinterpret_cast<const unsigned*>(b + 8));
    }
    __syncthreads();
    const int d = g + tile * 16;
    s.dots[part][d][2 * t] = acc[0];
    s.dots[part][d][2 * t + 1] = acc[1];
    s.dots[part][d + 8][2 * t] = acc[2];
    s.dots[part][d + 8][2 * t + 1] = acc[3];
    __syncthreads();
    if (warp < columns) {
        const float dot = s.dots[0][lane][warp] + s.dots[1][lane][warp] + s.dots[2][lane][warp] + s.dots[3][lane][warp];
        const float v = hc_weighted_value(dot * out_scale, stream_value);
        const float v1 = __shfl_down_sync(0xffffffffu, v, 8);
        const float v2 = __shfl_down_sync(0xffffffffu, v, 16);
        const float v3 = __shfl_down_sync(0xffffffffu, v, 24);
        if (lane < kFeatures) static_cast<B*>(args.output)[warp * kHcWidth + feature + lane] = __float2bfloat16_rn((v + v1 + v2 + v3) / kHcStreams);
    }
    ahead.finish(flags);
    // Every block is past its waits when it counts itself out; the last one clears the flags for the next launch.
    if (!tid && atomicAdd(flags + kDoneFlag * kApart, 1u) == gridDim.x - 1)
        for (int i = 0; i < kFlags; ++i) flags[i * kApart] = 0;
}

inline bool supported(int columns) {
    int device = 0, major = 0, units = 0;
    if (columns > kColumns || cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return false;
    return !pdl::supported(major * 10) && units * 2 >= kResident;
}

inline cudaError_t launch(const PackedHcRead& args, int columns, cudaStream_t stream) {
    mixer<<<kBlocks, 256, 0, stream>>>(args, columns);
    return cudaGetLastError();
}
}  // namespace hc_persistent
