#include "shifter/regions/shared/cuda/gdn_input/window_chain.h"
#include "shifter/kernels/cuda/common/cuda/mma.cuh"
#include "shifter/kernels/cuda/common/host/operands.h"
#include "shifter/kernels/cuda/linear/pquant/a16_gemv.cuh"
#include "shifter/kernels/cuda/linear/pquant/dispatch.h"
#include "shifter/kernels/cuda/linear/pquant/float_rows.cuh"
#include "shifter/kernels/cuda/linear/pquant/window_stream.cuh"
#include "shifter/kernels/cuda/linear_attention/gated_delta_net/kernels/transition.cuh"
#include "shifter/kernels/cuda/linear_attention/kernels/causal_conv.cuh"
#include "shifter/kernels/cuda/normalization/rmsnorm/kernel/epilogue.cuh"
#include "shifter/recipes/types/cuda/native/core/pdl.cuh"
#include "shifter/recipes/types/cuda/native/core/platform.h"
#include "shifter_quant/cuda/hadamard.cuh"
#include "shifter_quant/cuda/pipeline.cuh"
#include <algorithm>
#include <stdexcept>

#ifndef GDN_CHAIN_STAMP
#define GDN_CHAIN_STAMP(point)       // a bench that includes this file records phase times here
#define GDN_TILE_STAMP(tile, point)
#endif

namespace shifter_native::ops::detail {
namespace {
using B = __nv_bfloat16;
namespace gdn = gated_delta_net;
// Bulk copies bring the weights where a card has them, else every thread copies its share of a tile. A copy to L2 alone
// exists only as a bulk copy.
#if SHIFTER_NATIVE_HAS_TMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
constexpr bool kBulk = true;
#else
constexpr bool kBulk = false;
#endif
constexpr int kWidth = 2048, kInner = 4096, kChannels = 8192, kHeads = 32, kState = gdn::kStateDim;
constexpr int kTileRows = kWindowTileRows, kThreads = 512, kWarps = kThreads / 32, kSlots = 2;
constexpr int kInputTiles = kChannels / kTileRows, kGateTiles = kInner / kTileRows, kOutputTiles = kWidth / kTileRows;
constexpr int kControlTiles = 2 * kHeads / kTileRows, kParts = 4, kPartRows = kState / kParts, kReads = kParts * kHeads, kGroups = kInner / 512;
// Weight rows are SQ8 codes, or SQ9 codes decoded to BF16 in the registers that multiply them. A tile is kTileRows rows.
constexpr auto kSq8 = PackedRowEncoding::SQ8, kSq9 = PackedRowEncoding::SQ9;
template<PackedRowEncoding R> constexpr int kTileBytes = kTileRows * int(float_rows::bytes<R>(kWidth));
template<PackedRowEncoding R> constexpr int kOutputBytes = kTileRows * int(float_rows::bytes<R>(kInner));
// Hand-off flags of one launch: a word a tile, then counters.
constexpr int kGateFlag = kInputTiles, kControlFlag = kGateFlag + kGateTiles, kReadFlag = kControlFlag + kControlTiles;
constexpr int kNormFlag = kReadFlag + kGroups, kNextTile = kNormFlag + 1, kFlags = kNextTile + 1;

struct ChainOperands {
    const B *x, *input_signs, *controls, *conv, *history, *gain, *output_signs, *input_scales, *output_scales;
    const unsigned char *input_codes, *output_codes;
    const float *log_a, *bias, *states;
    const std::int64_t* offsets;
    B *projected, *key_record, *value_record, *z, *y, *rotated, *out;
    uint2* gate_record;
    float *decay, *beta;
    unsigned* flags;                 // two sets of kFlags, then the arrival counter
    float eps, scale;
    int tokens, set, ordinal;
    const WindowTreeRows* tree;      // the window's rows, where they are a draft tree
};

// A recurrence job keeps eight warps busy. Cards with bulk copies have more SMs than jobs and give each job a block of its own;
// elsewhere a block takes two jobs side by side, for up to eight columns (the shared memory of more is taken).
template<int N> constexpr int kJobs = kBulk || N > kWindowColumns ? 1 : 2;
template<int N> constexpr int kJobThreads = kThreads / kJobs<N>;
template<int N>
struct ChainJob {
    float q[N][kState], k[N][kState];           // unit length
    B v[N][kPartRows];
    float2 gates[N];
};
// What the phases after the input projection keep, in the space of its activations. N: columns there is room for, 8 or 16.
template<int N>
struct ChainTail {
    union {
        struct {
            ChainJob<N> job[kJobs<N>];
            float2 exchange[4][2][128];
        };
        WindowPartial<N> partial[kWarps];       // of the output projection, the last phase
    };
};
// A row of x is padded by 16 B: the lanes that load the same piece of rows 4,096 B apart would meet in one bank.
constexpr int kRowPad = 8;
template<int N, PackedRowEncoding R>
struct ChainShared {
    // The first eight columns of x, where SQ8 rows leave room; more columns, and every column beside SQ9 rows, are read
    // from global memory (rotated by the kernel before).
    union {
        std::conditional_t<R == kSq8, B[kWindowColumns][kWidth + kRowPad], B[1]> x;
        ChainTail<N> tail;
    };
    // One slot of input codes for each half of the warps, later one output tile. A slot whose codes are spent holds
    // the partial sums until its next request.
    alignas(16) unsigned char ring[kSlots][kTileBytes<R>];
    std::uint64_t full[kSlots], output_full;
    int block, next[kSlots];
    // Static data, read before the grid dependency wait (a read after it costs a trip to DRAM on the critical path).
    unsigned input_signs[kWidth / 32], output_signs[kInner / 32];   // the rotations' signs, set: negative
    unsigned gain[kState / 2];                  // the RMS norm's weights, two BF16 a word
    float output_scales[kTileRows];             // of this block's output tile
    float tile_scales[kSlots][kTileRows];       // of the input tile in each slot
};
static_assert(sizeof(ChainTail<kGdnChainColumns>) <= sizeof(B) * kWindowColumns * (kWidth + kRowPad));
static_assert(sizeof(ChainShared<kGdnChainColumns, kSq8>) <= 101376, "the smallest shared memory of a card with grid dependencies");
static_assert(sizeof(ChainShared<kGdnChainColumns, kSq9>) <= 101376, "the smallest shared memory of a card with grid dependencies");
static_assert(kOutputBytes<kSq9> <= kSlots * kTileBytes<kSq9>, "the output tile takes both slots");

__device__ __forceinline__ void prefetch(const void* source, int bytes) {
#if SHIFTER_NATIVE_HAS_TMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(source), "r"(bytes));
#endif
}
__device__ __forceinline__ unsigned acquire(const unsigned* word) {
    unsigned value;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(word) : "memory");
    return value;
}
// By one thread, past a barrier of those whose writes it hands over.
__device__ __forceinline__ void release(unsigned* word) {
    if constexpr (kBulk) {
        __threadfence();
        atomicAdd(word, 1u);
    } else {
        unsigned before;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(before) : "l"(word) : "memory");
    }
}
__device__ __forceinline__ unsigned long long now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
#if SHIFTER_NATIVE_HAS_TMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// The same copy with an L2 evict-first policy: the weights are read once.
__device__ __forceinline__ void request_hinted(void* destination, const void* source, int bytes, std::uint64_t* barrier) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    common::cta_mbarrier_arrive_expect_tx(barrier, bytes);
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
        "r"(common::smem_addr(destination)), "l"(source), "r"(bytes), "r"(common::smem_addr(barrier)),
        "l"(common::l2_streaming_policy()) : "memory");
}
#endif
// The sign bits of eight values (set: negative), and what was loaded folded into `loaded` for the wait to depend on.
__device__ __forceinline__ unsigned char sign_byte(const B* values, unsigned& loaded) {
    unsigned byte = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned bits = __bfloat16_as_ushort(values[i]);
        loaded ^= bits;
        byte |= (bits >> 15) << i;
    }
    return static_cast<unsigned char>(byte);
}
// A prefetch of any byte range into L2 (the instruction wants 16-byte steps).
__device__ __forceinline__ void prefetch_range(const void* source, int bytes) {
    const int skew = int(reinterpret_cast<std::uintptr_t>(source) & 15);
    prefetch(static_cast<const char*>(source) - skew, (bytes + skew + 15) & ~15);
}
// signed_h512_warp with the signs as bits (set: negative), loaded before the wait.
template<class Value>
__device__ __forceinline__ void signed_h512_bits(Value value, const unsigned* bits, float (&v)[16]) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        v[i] = __uint_as_float(__float_as_uint(value(i * 32 + lane)) ^ (((bits[i] >> lane) & 1u) << 31));
    #pragma unroll
    for (int stride = 1; stride < 32; stride *= 2) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], stride);
            v[i] = (lane & stride) ? other - v[i] : v[i] + other;
        }
    }
    #pragma unroll
    for (int stride = 1; stride < 16; stride *= 2) {
        #pragma unroll
        for (int i = 0; i < 16; ++i)
            if (!(i & stride)) { const float a = v[i], b = v[i + stride]; v[i] = a + b; v[i + stride] = a - b; }
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] *= 0.04419417382415922f;
}
// window_product with the warp's activations requested before the first product: one round trip to memory.
template<int K, class Activation>
__device__ __forceinline__ void window_product_ahead(const unsigned char* codes, Activation activation, int warp, int tokens,
                                                     float (&c)[4]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, k0 = warp * 256 + 16 * t;
    uint4 xs[4][2] = {};
    if (g < tokens) {
        const B* x = activation(g) + k0;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            xs[s][0] = *reinterpret_cast<const uint4*>(x + 64 * s);
            xs[s][1] = *reinterpret_cast<const uint4*>(x + 64 * s + 8);
        }
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const auto wa = *reinterpret_cast<const uint4*>(codes + g * K + k0 + 64 * s);
        const auto wb = *reinterpret_cast<const uint4*>(codes + (g + 8) * K + k0 + 64 * s);
        const unsigned a[4] = {wa.x, wa.y, wa.z, wa.w}, b[4] = {wb.x, wb.y, wb.z, wb.w};
        const unsigned x[8] = {xs[s][0].x, xs[s][0].y, xs[s][0].z, xs[s][0].w, xs[s][1].x, xs[s][1].y, xs[s][1].z, xs[s][1].w};
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            unsigned a0, a1, a2, a3;
            channel_codes_bf16x4(a[m], a0, a2);
            channel_codes_bf16x4(b[m], a1, a3);
            common::mma_bf16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, x[2 * m], x[2 * m + 1]);
        }
    }
}
// A whole warp waits until each lane's word reached its count. A hand-off that never comes is a fault, not a hang.
// SQ9 rows in shared memory: 32 codes are nine words.
__device__ __forceinline__ void load_sq9(float_rows::Codes<kSq9>& codes, const unsigned char* from) {
    #pragma unroll
    for (int i = 0; i < 9; ++i) codes.w[i] = reinterpret_cast<const unsigned*>(from)[i];
}
// The window products with SQ9 rows: lane t of a row pair holds columns 32t..32t+31 of each 128 (float_rows::multiply).
// load_columns reads this lane's columns of activation g = lane / 4; the input phase keeps them for every tile.
template<class Activation>
__device__ __forceinline__ void load_columns(float_rows::Values (&values)[2], Activation activation, int warp, int tokens) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, k0 = warp * 256 + 32 * t;
    if (g < tokens) {
        const B* x = activation(g) + k0;
        values[0].load(x);
        values[1].load(x + 128);
    } else {
        values[0].clear();
        values[1].clear();
    }
}
template<int K>
__device__ __forceinline__ void window_product_sq9(const unsigned char* codes, const float_rows::Values (&values)[2], int warp,
                                                   float (&c)[4]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, k0 = warp * 256 + 32 * t;
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        float_rows::Codes<kSq9> a, b;
        const auto at = float_rows::bytes<kSq9>(k0 + 128 * s);
        load_sq9(a, codes + g * float_rows::bytes<kSq9>(K) + at);
        load_sq9(b, codes + (g + 8) * float_rows::bytes<kSq9>(K) + at);
        float_rows::multiply(c, a, b, values[s]);
    }
}
template<class Word>
__device__ __forceinline__ void await(Word word, unsigned mask_lanes) {
    const int lane = threadIdx.x % 32;
    const bool active = lane < int(mask_lanes);
    const auto ready = [&] {
        bool ok = true;
        if (active) { unsigned need; const unsigned* p = word(lane, need); ok = acquire(p) >= need; }
        return __all_sync(0xffffffffu, ok) != 0;
    };
    if (ready()) return;
    if constexpr (kBulk) {
        const auto start = now();
        while (!ready()) if (now() - start > 4000000000ull) __trap();
    } else {
        for (unsigned tries = 0; !ready(); ++tries) if (tries > 100000000u) __trap();
    }
}
// The control MMA's sixteen K splits and its increasing FP32 merge, for one group of eight warps.
template<int N, PackedRowEncoding R>
__device__ void control_tile(const ChainOperands& p, ChainShared<N, R>& s, int tile, int group) {
    const int id = threadIdx.x % 256, lane = id % 32, warp = id / 32, g = lane / 4, col = 2 * (lane % 4), first = tile * kTileRows;
    const auto load = [](const B* ptr) { return *reinterpret_cast<const unsigned*>(ptr); };
    auto* partial = reinterpret_cast<WindowPartial<>*>(s.ring[group]);
    // On their way during the products, and in registers: read where they are used, the compiler reads them again behind
    // every token's store (it could change them), one round trip a token.
    float log_a = 0.f, bias = 0.f;
    if (id < 16 && first < kHeads) {
        log_a = p.log_a[(first + id) % kHeads];
        bias = p.bias[(first + id) % kHeads];
    }
    #pragma unroll 1
    for (int base = 0; base < p.tokens; base += kWindowColumns) {
    float sums[kWindowColumns] = {};
    #pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        const int split = warp + 8 * half;
        float c[4]{};
        #pragma unroll
        for (int t = 0; t < 128; t += 16) {
            const int offset = split * 128 + t + col;
            const B* w = p.controls + (first + g) * kWidth + offset;
            unsigned x0 = 0, x1 = 0;
            if (base + g < p.tokens) {
                const B* x = p.x + std::int64_t(base + g) * kWidth;
                if constexpr (R == kSq8) { if (!base) x = s.x[g]; }
                x0 = load(x + offset); x1 = load(x + offset + 8);
            }
            common::mma_bf16(c[0], c[1], c[2], c[3], load(w), load(w + 8 * kWidth), load(w + 8), load(w + 8 * kWidth + 8), x0, x1);
        }
        keep(partial[warp], c);
        group_barrier(1 + group, 256);
        if (id < 16)
            #pragma unroll
            for (int t = 0; t < kWindowColumns; ++t)
                #pragma unroll
                for (int w = 0; w < 8; ++w) sums[t] += partial[w][id][t];
        group_barrier(1 + group, 256);
    }
    if (id < 16) {
        const int h = (first + id) % kHeads;
        for (int t = 0; t < min(kWindowColumns, p.tokens - base); ++t) {
            if (first < kHeads) p.decay[(base + t) * kHeads + h] = -expf(log_a) * common::softplus(sums[t] + bias);
            else p.beta[(base + t) * kHeads + h] = common::sigmoid(sums[t]);
        }
    }
    group_barrier(1 + group, 256);
    }
    if (!id) release(p.flags + p.set * kFlags + kControlFlag + tile);
}

template<rmsnorm::Epilogue Gate, int N, PackedRowEncoding R>
__device__ void norm_rotate(const ChainOperands& p, ChainShared<N, R>& s, int group, int token, int rank) {
    // gdn_norm_rotate, one H512 group of one token on four warps.
    using Pair = __nv_bfloat162;
    const auto* y = reinterpret_cast<const Pair*>(p.y) + token * kWidth;
    const auto* z = reinterpret_cast<const Pair*>(p.z) + token * kWidth;
    const auto* gain = reinterpret_cast<const Pair*>(s.gain);
    auto* out = reinterpret_cast<Pair*>(p.rotated) + token * kWidth;
    const int id = threadIdx.x % 128, lane = id % 32, warp = id / 32, pair = group * 256 + warp * 64 + lane;
    const Pair ys[2] = {y[pair], y[pair + 32]}, zs[2] = {z[pair], z[pair + 32]};
    const Pair gains[2] = {gain[lane], gain[lane + 32]};
    // The signs of elements 2 * pair and 2 * pair + 1 (and 64 further on), as bits.
    const unsigned* signs = s.output_signs + group * 16 + warp * 4 + (lane >> 4);
    const unsigned sign_words[2] = {signs[0], signs[2]};
    const int sign_at = (2 * lane) & 31;
    const auto flip = [](float v, unsigned bit) { return __uint_as_float(__float_as_uint(v) ^ (bit << 31)); };
    const float2 a = __bfloat1622float2(ys[0]), b = __bfloat1622float2(ys[1]);
    const float sum = common::warp_reduce_sum(a.x*a.x + a.y*a.y + b.x*b.x + b.y*b.y);
    float inv = lane == 0 ? rsqrtf(sum * (1.f/128.f) + p.eps) : 0.f;
    inv = __shfl_sync(0xffffffffu, inv, 0);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float2 x = i ? b : a, w = __bfloat1622float2(gains[i]);
        const float2 g = __bfloat1622float2(zs[i]);
        const float lo = flip(float(__float2bfloat16_rn(rmsnorm::apply_epilogue<Gate>(x.x,inv,w.x,g.x))), (sign_words[i] >> sign_at) & 1u);
        const float hi = flip(float(__float2bfloat16_rn(rmsnorm::apply_epilogue<Gate>(x.y,inv,w.y,g.y))), (sign_words[i] >> (sign_at + 1)) & 1u);
        float2 h = {lo + hi, lo - hi};
        #pragma unroll
        for (int stride = 1; stride < 32; stride *= 2) {
            const float2 other = {__shfl_xor_sync(0xffffffffu,h.x,stride), __shfl_xor_sync(0xffffffffu,h.y,stride)};
            h = (lane & stride) ? make_float2(other.x-h.x,other.y-h.y) : make_float2(h.x+other.x,h.y+other.y);
        }
        s.tail.exchange[rank][i][id] = h;
    }
    group_barrier(1 + rank, 128);
    // H64 over a warp's two vectors, then H128 and H256 over the four warps.
    const auto h64 = [&](int i, int w) {
        const auto lo = s.tail.exchange[rank][0][w * 32 + lane], hi = s.tail.exchange[rank][1][w * 32 + lane];
        return i ? make_float2(lo.x-hi.x,lo.y-hi.y) : make_float2(lo.x+hi.x,lo.y+hi.y);
    };
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const auto a = h64(i,0), b = h64(i,1), c = h64(i,2), d = h64(i,3);
        const float2 low = (warp & 1) ? make_float2(a.x-b.x,a.y-b.y) : make_float2(a.x+b.x,a.y+b.y);
        const float2 high = (warp & 1) ? make_float2(c.x-d.x,c.y-d.y) : make_float2(c.x+d.x,c.y+d.y);
        const float2 h = (warp & 2) ? make_float2(low.x-high.x,low.y-high.y) : make_float2(low.x+high.x,low.y+high.y);
        out[pair + i*32] = __floats2bfloat162_rn(h.x*0.04419417382415922f, h.y*0.04419417382415922f);
    }
    group_barrier(1 + rank, 128);
}

// A state row of the recurrence is kRowLanes lanes wide: lane j holds its four-element pieces j, j + kRowLanes, ..., and
// a warp owns four rows.  The pieces add in the order of a warp-wide tree over 32 lanes (offsets 16, 8, then 4, 2, 1),
// so the sums are the bits of 32 lanes a row; three shuffles instead of five make the chain of each token shorter.
constexpr int kRowLanes = 8, kRowPieces = 32 / kRowLanes, kRowsWarp = 32 / kRowLanes;
__device__ __forceinline__ float row_sum(float (&piece)[kRowPieces]) {
    #pragma unroll
    for (int stride = kRowPieces / 2; stride > 0; stride >>= 1)
        #pragma unroll
        for (int g = 0; g < stride; ++g) piece[g] += piece[g + stride];
    float x = piece[0];
    #pragma unroll
    for (int offset = kRowLanes / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}

// What a recurrence job reads and the kernel before does not write, into L2: its state rows, and its rows of the three
// columns of history and the four of convolution weights (q, k and v ranges of each). One warp.
__device__ __forceinline__ void prefetch_job(const ChainOperands& p, std::int64_t offset, int job, int lane) {
    const int head = job / kParts, row0 = job % kParts * kPartRows;
    if (!lane) prefetch(p.states + offset / 4 + std::int64_t(job) * kState * kPartRows, kState * kPartRows * int(sizeof(float)));
    else if (lane <= 21) {
        const int at = lane - 1, part = at % 3, slice = at < 9 ? at / 3 : (at - 9) / 3;
        const B* table = at < 9 ? p.history + offset / 2 : p.conv;
        const int row = part == 2 ? 4096 + head * kState + row0 : part * 2048 + head / 2 * kState;
        prefetch_range(table + slice * kChannels + row, (part == 2 ? kPartRows : kState) * int(sizeof(B)));
    }
}

// A quarter of one value head: convolution of its projected rows, the recurrence over the window and the read-out, by
// kJobThreads<N> threads.
// Tree: the rows are a draft tree, and each reads the convolution and the state as its parent row leaves them. The state goes through the rows in the
// order of window_tree::Walk, with one more copy in registers for the rows that several branches continue (after B-Line's gdn_core.hpp, TREE;
// Apache-2.0).
template<bool Tree, int N, PackedRowEncoding R, class Loaded>
__device__ void recurrence(const ChainOperands& p, ChainShared<N, R>& s, int job, std::int64_t offset, unsigned* flags, Loaded loaded) {
    const int head = job / kParts, quarter = job % kParts, key_head = head / 2, warps = kJobThreads<N> / 32;
    const int id = threadIdx.x % kJobThreads<N>, side = threadIdx.x / kJobThreads<N>, warp = id / 32, lane = id % 32;
    const int row0 = quarter * kPartRows, T = p.tokens;
    unsigned tree = 0, order = 0, save = 0, restore = 0;
    if constexpr (Tree) tree = p.tree->word, order = p.tree->order, save = p.tree->save, restore = p.tree->restore;
    auto& mine = s.tail.job[side];
    const auto barrier = [&] {
        if constexpr (kJobs<N> == 1) __syncthreads();
        else group_barrier(1 + side, kJobThreads<N>);
    };
    const B* history = p.history + offset / 2;
    const float* states = p.states + offset / 4 + std::int64_t(head) * kState * kState;
    __align__(16) float state[kRowPieces][gdn::kQkPerLane];    // of this lane's row, `own` within the job
    const int own = warp * kRowsWarp + lane / kRowLanes, piece0 = lane % kRowLanes * gdn::kQkPerLane;
    constexpr int kPieceStride = kRowLanes * gdn::kQkPerLane;
    const int dqk = lane * gdn::kQkPerLane;
    const bool owns = own < kPartRows;
    if (owns) {
        #pragma unroll
        for (int g = 0; g < kRowPieces; ++g)
            gdn::load_qk_lane(state[g], states + std::int64_t(row0 + own) * kState, piece0 + g * kPieceStride);
    }
    // The channels, then the gates, one a thread and pass.
    constexpr int kChannelRows = 2 * kState + kPartRows, kPasses = (kChannelRows + N + kJobThreads<N> - 1) / kJobThreads<N>;
    struct Channel { bool live; int part, at, row; float past[3], w[4]; } channels[kPasses];
    #pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
        auto& c = channels[pass];
        const int i = id + pass * kJobThreads<N>;
        c.live = i < kChannelRows;
        c.part = i < kState ? 0 : i < 2 * kState ? 1 : 2;
        c.at = c.part == 2 ? i - 2 * kState : i % kState;
        c.row = c.part == 2 ? 4096 + head * kState + row0 + c.at : c.part * 2048 + key_head * kState + c.at;
        #pragma unroll
        for (float& v : c.past) v = 0.f;
        #pragma unroll
        for (float& v : c.w) v = 0.f;
        if (c.live) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) c.past[j] = float(history[j * kChannels + c.row]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) c.w[j] = float(p.conv[j * kChannels + c.row]);
        }
    }
    if (!warp)
        await([&](int l, unsigned& need) -> const unsigned* {
            need = 1;
            if (l < 8) return flags + key_head * 8 + l;
            if (l < 16) return flags + (2048 / kTileRows) + key_head * 8 + l - 8;
            if (l < 16 + kPartRows / kTileRows) return flags + (4096 / kTileRows) + (head * kState + row0) / kTileRows + l - 16;
            return flags + kControlFlag + (l == 16 + kPartRows / kTileRows ? 0 : 2) + head / kTileRows;
        }, 18 + kPartRows / kTileRows);
    barrier();
    GDN_CHAIN_STAMP(4);
    // One round trip to memory for the whole window: every column's operands are requested before any is used.
    float input[kPasses][N] = {}, gate = 0.f, forget = 0.f;
    const int gate_token = id + (kPasses - 1) * kJobThreads<N> - kChannelRows;
    const bool gates = gate_token >= 0 && gate_token < T;
    #pragma unroll
    for (int pass = 0; pass < kPasses; ++pass)
        #pragma unroll
        for (int t = 0; t < N; ++t) if (channels[pass].live && t < T) input[pass][t] = float(p.projected[t * kChannels + channels[pass].row]);
    if (gates) { forget = p.decay[gate_token * kHeads + head]; gate = p.beta[gate_token * kHeads + head]; }
    #pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
        auto& [live, part, at, row, past, w] = channels[pass];
        if (!live) continue;
        const auto keep_value = [&](int t, B value) {
            if (part == 0) mine.q[t][at] = float(value);
            else if (part == 1) {
                mine.k[t][at] = float(value);
                if (!quarter && !(head & 1)) p.key_record[t * 2048 + key_head * kState + at] = value;
            } else {
                mine.v[t][at] = value;
                p.value_record[t * 4096 + head * kState + row0 + at] = value;
            }
        };
        if constexpr (Tree) {
            // The three inputs in front of each row, by its parent's.
            float before[N][3];
            #pragma unroll
            for (int t = 0; t < N; ++t) {
                if (t >= T) break;
                const int parent = t ? int(window_tree::parent(tree, t)) : -1;
                #pragma unroll
                for (int j = 0; j < 3; ++j) before[t][j] = past[j];
                #pragma unroll
                for (int up = 0; up < t; ++up)
                    if (up == parent) before[t][0] = before[up][1], before[t][1] = before[up][2], before[t][2] = input[pass][up];
                keep_value(t, causal_conv4_silu(w[0], w[1], w[2], w[3], before[t][0], before[t][1], before[t][2], input[pass][t]));
            }
            continue;
        }
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            if (t >= T) break;
            const B value = causal_conv4_silu(w[0], w[1], w[2], w[3], past[0], past[1], past[2], input[pass][t]);
            past[0] = past[1]; past[1] = past[2]; past[2] = input[pass][t];
            keep_value(t, value);
        }
    }
    if (gates) {
        mine.gates[gate_token] = make_float2(forget, gate);
        if (!quarter) p.gate_record[gate_token * kHeads + head] = make_uint2(__float_as_uint(forget), __float_as_uint(gate));
    }
    barrier();
    loaded();                                   // the last global loads of this job have arrived
    GDN_CHAIN_STAMP(12);
    // Each query and key is scaled to unit length once, by one warp.
    #pragma unroll 1
    for (int i = warp; i < 2 * N; i += warps) {
        if (i % N >= T) continue;
        auto* vector = i < N ? mine.q[i] : mine.k[i - N];
        __align__(16) float unit[gdn::kQkPerLane];
        gdn::load_qk_lane(unit, vector, dqk);
        gdn::normalize_qk_lane<true>(unit, lane);
        gdn::store_qk_lane(unit, vector, dqk);
    }
    barrier();
    GDN_CHAIN_STAMP(13);
    // apply_gdn_transition and readout_normalized_query, for the rows of this warp.
    __align__(16) float saved[Tree ? kRowPieces : 1][gdn::kQkPerLane];
    #pragma unroll 1
    for (int step = 0; step < (owns ? T : 0); ++step) {
        int t = step;
        bool aside = false;                     // nothing continues this row: its state is only read out
        if constexpr (Tree) {
            t = order >> (4 * step) & 7u, aside = order >> (4 * step) & 8u;
            if (restore >> t & 1u)
                #pragma unroll
                for (int g = 0; g < kRowPieces; ++g)
                    #pragma unroll
                    for (int c = 0; c < gdn::kQkPerLane; ++c) state[g][c] = saved[g][c];
        }
        __align__(16) float key[kRowPieces][gdn::kQkPerLane], query[kRowPieces][gdn::kQkPerLane];
        #pragma unroll
        for (int g = 0; g < kRowPieces; ++g) {
            gdn::load_qk_lane(key[g], mine.k[t], piece0 + g * kPieceStride);
            gdn::load_qk_lane(query[g], mine.q[t], piece0 + g * kPieceStride);
        }
        const float alpha = expf(mine.gates[t].x), beta = mine.gates[t].y;
        float piece[kRowPieces];
        #pragma unroll
        for (int g = 0; g < kRowPieces; ++g) {
            float sum = 0.f;
            #pragma unroll
            for (int c = 0; c < gdn::kQkPerLane; ++c) sum += state[g][c] * key[g][c];
            piece[g] = sum;
        }
        const float sum = row_sum(piece);
        const float delta = beta * (float(mine.v[t][own]) - alpha * sum);
        #pragma unroll
        for (int g = 0; g < kRowPieces; ++g) {
            float out = 0.f;
            #pragma unroll
            for (int c = 0; c < gdn::kQkPerLane; ++c) {
                if constexpr (Tree) {
                    const float after = alpha * state[g][c] + delta * key[g][c];
                    out += after * query[g][c];
                    if (!aside) state[g][c] = after;
                } else {
                    state[g][c] = alpha * state[g][c] + delta * key[g][c];
                    out += state[g][c] * query[g][c];
                }
            }
            piece[g] = out;
        }
        const float read = row_sum(piece);
        if (!(lane % kRowLanes)) p.y[t * kInner + head * kState + row0 + own] = __float2bfloat16(read * p.scale);
        if constexpr (Tree)
            if (save >> t & 1u)
                #pragma unroll
                for (int g = 0; g < kRowPieces; ++g)
                    #pragma unroll
                    for (int c = 0; c < gdn::kQkPerLane; ++c) saved[g][c] = state[g][c];
    }
    barrier();
    GDN_CHAIN_STAMP(5);
    if (!id) release(flags + kReadFlag + head / 4);
}

template<rmsnorm::Epilogue Gate, int N, PackedRowEncoding R, bool Tree>
__global__ __launch_bounds__(kThreads, 1) void gdn_window_chain(const __grid_constant__ ChainOperands p) {
    extern __shared__ __align__(128) unsigned char storage[];
    auto& s = *reinterpret_cast<ChainShared<N, R>*>(storage);
    const int id = threadIdx.x, warp = id >> 5, lane = id & 31, G = gridDim.x, T = p.tokens;
    if (!id) {
#if SHIFTER_NATIVE_HAS_TMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        #pragma unroll
        for (int i = 0; i < kSlots; ++i) common::cta_mbarrier_init(&s.full[i], 1);
        common::cta_mbarrier_init(&s.output_full, 1);
        common::cta_mbarrier_fence_init();
#endif
        // The first blocks to arrive take the rows the recurrence waits for.
        if (kBulk) s.block = atomicInc(p.flags + 2 * kFlags, unsigned(G - 1));
    }
    if (kBulk) __syncthreads();
    const int b = kBulk ? s.block : int(blockIdx.x);
    GDN_CHAIN_STAMP(0);
    auto* const flags = p.flags + p.set * kFlags;
    // Blocks take input tiles as they finish others, the recurrence's rows first.
    const int readers = kBulk ? min(kReads, G - 2 * N) : min(kReads / kJobs<N>, G - 2 * N), others = G - readers;
    constexpr int kTiles = kInputTiles + kGateTiles;
    // The threads that wait for a slot call this together; `first` is one of them.
    const auto fetch = [&](bool first, int slot, int tile) {
#if SHIFTER_NATIVE_HAS_TMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (!first) return;
        GDN_TILE_STAMP(tile, 0);
        request_hinted(s.ring[slot], p.input_codes + std::int64_t(tile) * kTileBytes<R>, kTileBytes<R>, &s.full[slot]);
#else
        if (slot == id >> 8) request_shared(s.ring[slot], p.input_codes + std::int64_t(tile) * kTileBytes<R>, kTileBytes<R>, id & 255, 256);
#endif
    };
    // Weights and state do not depend on the kernel before this one. Only the control blocks take a tile into shared
    // memory before the wait: every other weight goes to L2, where it does not hold back the producer's loads or ours of x.
    const bool controls = b < kControlTiles;          // the second half of these blocks projects controls first
    const int group = warp >> 3, gid = id & 255, gwarp = warp & 7;
    // ---- static data, which the kernel before does not write, is read before the wait and kept in shared memory: a read
    // after it costs a trip to DRAM on the critical path, and ptxas moves the wait above these reads unless it depends on
    // them.
    unsigned loaded = 0;
    if (p.input_signs && id < kWidth / 8) reinterpret_cast<unsigned char*>(s.input_signs)[id] = sign_byte(p.input_signs + 8 * id, loaded);
    if (b < others) {                                 // the blocks that take the norm
        reinterpret_cast<unsigned char*>(s.output_signs)[id] = sign_byte(p.output_signs + 8 * id, loaded);   // kThreads bytes
        if (id < kState / 2) {
            const unsigned word = reinterpret_cast<const unsigned*>(p.gain)[id];
            s.gain[id] = word;
            loaded ^= word;
        }
    }
    const auto keep_scale = [&](float& to, float scale) { to = scale; loaded ^= __float_as_uint(scale); };
    if (b < kOutputTiles && id < kTileRows) keep_scale(s.output_scales[id], output_scale<kInner>(p.output_scales, b * kTileRows + id));
    if (!(group && controls) && gid < kTileRows && 2 * b + group < kTiles)
        keep_scale(s.tile_scales[group][gid], output_scale<kWidth>(p.input_scales, (2 * b + group) * kTileRows + gid));
    std::int64_t offset = 0;                          // of this sequence's state, for the blocks of the recurrence
    if (b >= others) {
        offset = p.offsets[0];
        loaded ^= unsigned(offset) ^ unsigned(offset >> 32);
        if (!warp) for (int j = b - others; j < kReads; j += readers) prefetch_job(p, offset, j, lane);
    }
    if (controls && id == 33) {
        prefetch_range(p.log_a, kHeads * int(sizeof(float)));
        prefetch_range(p.bias, kHeads * int(sizeof(float)));
    }
    if (kBulk && controls) fetch(!id, 0, 2 * b);     // elsewhere memory serves small reads behind a tile asked for first
    const auto warm = [&](int first, int count) {      // one tile a lane into L2
        if (warp == 2 && lane < count && first + lane < kTiles)
            prefetch(p.input_codes + std::int64_t(first + lane) * kTileBytes<R>, kTileBytes<R>);
    };
    warm(2 * b + controls, kSlots - controls);        // this block's own first tiles
    if (controls && warp == 3 && lane < 2)
        prefetch(p.controls + (std::int64_t(b) * kTileRows + lane * kTileRows / 2) * kWidth, kTileRows / 2 * kWidth * 2);
    warm(2 * G + 2 * b, 6);                           // and six of those the blocks take after their first ones
    pdl::wait_for_dependencies_after(loaded, T);
    if (!id) pdl::trigger_dependents();
    __syncthreads();                                  // the static data is in place for every thread
    GDN_CHAIN_STAMP(1);
    if (!b) for (int i = id; i < kFlags; i += kThreads) p.flags[(1 - p.set) * kFlags + i] = 0;   // the next launch's set
    if constexpr (R == kSq8) {
        // The rows of x, one 512-value block a job, rotated into shared memory.
        for (int job = warp; job < min(T, kWindowColumns) * (kWidth / 512); job += kWarps) {
            const int token = job / (kWidth / 512), base = job % (kWidth / 512) * 512;
            float v[16];
            if (p.input_signs) {
                signed_h512_bits([&](int c) { return __bfloat162float(p.x[std::int64_t(token) * kWidth + base + c]); },
                                 s.input_signs + base / 32, v);
                #pragma unroll
                for (int i = 0; i < 16; ++i) s.x[token][base + i * 32 + lane] = __float2bfloat16_rn(v[i]);
            } else
                #pragma unroll
                for (int i = 0; i < 16; ++i) s.x[token][base + i * 32 + lane] = p.x[std::int64_t(token) * kWidth + base + i * 32 + lane];
        }
    }
    __syncthreads();
    GDN_CHAIN_STAMP(2);
    if (!kBulk && controls) fetch(!id, 0, 2 * b);
    if (!controls) {
        #pragma unroll
        for (int k = 0; k < kSlots; ++k) fetch(!id, k, 2 * b + k);
    }
    // ---- input rows and controls
    // The control blocks' second tile holds rows the recurrence waits for: it goes to the half that does not compute the
    // controls, and the other half takes the next tile in line.
    // SQ9: the lane's columns of the first eight activations are the same for every tile and stay in registers.
    float_rows::Values held[2];
    if constexpr (R == kSq9)
        load_columns(held, [&](int t) { return p.x + std::int64_t(t) * kWidth; }, gwarp, T);
    int tile = 2 * b + group, forced = controls && !group ? 2 * b + 1 : -1;
    if (group && controls) {
        for (int c = b; c < kControlTiles; c += G) control_tile(p, s, c, group);
        if (!gid) {
            s.next[group] = 2 * G + int(atomicAdd(flags + kNextTile, 1u));
            if (kBulk && s.next[group] < kTiles) fetch(true, group, s.next[group]);
        }
        group_barrier(1 + group, 256);
        tile = s.next[group];
        if (!kBulk && tile < kTiles) fetch(!gid, group, tile);
    }
    #pragma unroll 1
    for (unsigned round = 0; tile < kTiles; ++round) {
        const int slot = group;
        if (gid < kTileRows && (round || (group && controls)))       // the first tile's scales came before the wait
            s.tile_scales[slot][gid] = output_scale<kWidth>(p.input_scales, tile * kTileRows + gid);
        // Asked for early: the number is back before this tile is done.
        const int next = gid ? 0 : forced >= 0 ? forced : 2 * G + int(atomicAdd(flags + kNextTile, 1u));
        forced = -1;
#if SHIFTER_NATIVE_HAS_TMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        common::cta_mbarrier_wait(&s.full[slot], round & 1u);
#else
        await_requests();
        group_barrier(1 + group, 256);
#endif
        if (!gid) GDN_TILE_STAMP(tile, 1);
        float c[2][4] = {};
        const auto x_from = [&](int first) {
            return [&p, first](int t) { return p.x + std::int64_t(first + t) * kWidth; };
        };
        if constexpr (R == kSq8) {
            window_product<kWidth>(s.ring[slot], [&](int t) { return s.x[t]; }, gwarp, T, c[0]);
            if constexpr (N > kWindowColumns)
                window_product<kWidth>(s.ring[slot], x_from(kWindowColumns), gwarp, T - kWindowColumns, c[1]);
        } else {
            window_product_sq9<kWidth>(s.ring[slot], held, gwarp, c[0]);
            if constexpr (N > kWindowColumns) {
                float_rows::Values late[2];
                load_columns(late, x_from(kWindowColumns), gwarp, T - kWindowColumns);
                window_product_sq9<kWidth>(s.ring[slot], late, gwarp, c[1]);
            }
        }
        auto* partial = reinterpret_cast<WindowPartial<N>*>(s.ring[slot]);
        group_barrier(1 + group, 256);
        keep(partial[gwarp], c[0]);
        if constexpr (N > kWindowColumns) keep(partial[gwarp], c[1], kWindowColumns);
        group_barrier(1 + group, 256);
        if (gid < kTileRows * N) {
            const int r = gid / N, t = gid % N, row = tile * kTileRows + r;
            if (t < T) {
                float sum = 0.f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) sum += partial[w][r][t];
                const B value = __float2bfloat16_rn(sum * s.tile_scales[slot][r]);
                if (row < kChannels) p.projected[std::int64_t(t) * kChannels + row] = value;
                else p.z[std::int64_t(t) * kInner + row - kChannels] = value;
            }
        }
        if (!gid) s.next[group] = next;
        group_barrier(1 + group, 256);
        if (!gid) {
            if (kBulk && next < kTiles) fetch(true, slot, next);
            GDN_TILE_STAMP(tile, 2);
            release(flags + tile);
        }
        tile = s.next[group];
        if (!kBulk && tile < kTiles) fetch(!gid, slot, tile);
        group_barrier(1 + group, 256);
    }
    __syncthreads();
    GDN_CHAIN_STAMP(3);
    // ---- the output rows load behind the recurrence
    const auto fetch_output = [&](int tile) {         // by the whole block
#if SHIFTER_NATIVE_HAS_TMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (!id) request_hinted(s.ring[0], p.output_codes + std::int64_t(tile) * kOutputBytes<R>, kOutputBytes<R>, &s.output_full);
#else
        request_shared(s.ring[0], p.output_codes + std::int64_t(tile) * kOutputBytes<R>, kOutputBytes<R>, id, kThreads);
#endif
    };
    const bool late = b >= others;                    // a recurrence block: its job's loads first
    if (b < kOutputTiles && !late) fetch_output(b);
    if (b >= others)
        for (int first = (b - others) * kJobs<N> + id / kJobThreads<N>, job = first; job < kReads; job += readers * kJobs<N>)
            recurrence<Tree>(p, s, job, offset, flags, [&] { if (late && job == first && b < kOutputTiles) fetch_output(b); });
    // ---- norm and rotation: four H512 groups of one token at a time
    for (int job = b; job < 2 * T; job += others) {
        if (b >= others) break;
        const int rank = warp >> 2, h512 = 4 * (job & 1) + rank;
        if (!(warp & 3))
            await([&](int l, unsigned& need) -> const unsigned* {
                need = 1;
                return flags + kGateFlag + h512 * 32 + l;
            }, 32);
        if (!(warp & 3)) await([&](int, unsigned& need) -> const unsigned* { need = 4 * kParts; return flags + kReadFlag + h512; }, 1);
        group_barrier(1 + rank, 128);
        GDN_CHAIN_STAMP(6);
        norm_rotate<Gate>(p, s, h512, job >> 1, rank);
        __syncthreads();
        GDN_CHAIN_STAMP(7);
        if (!id) release(flags + kNormFlag);
    }
    // ---- output projection
    unsigned phase = 0;
    for (int tile = b; tile < kOutputTiles; tile += G) {
        if (!warp && !phase) await([&](int, unsigned& need) -> const unsigned* { need = 2 * T; return flags + kNormFlag; }, 1);
        __syncthreads();
        GDN_CHAIN_STAMP(8);
#if SHIFTER_NATIVE_HAS_TMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        common::cta_mbarrier_wait(&s.output_full, phase & 1u);
#else
        await_requests();
#endif
        __syncthreads();
        GDN_CHAIN_STAMP(9);
        #pragma unroll
        for (int base = 0; base < N; base += kWindowColumns) {
            float c[4] = {};
            const auto rotated = [&](int t) { return p.rotated + std::int64_t(base + t) * kInner; };
            if constexpr (R == kSq8) window_product_ahead<kInner>(s.ring[0], rotated, warp, T - base, c);
            else {
                float_rows::Values values[2];
                load_columns(values, rotated, warp, T - base);
                window_product_sq9<kInner>(s.ring[0], values, warp, c);
            }
            keep(s.tail.partial[warp], c, base);
        }
        __syncthreads();
        GDN_CHAIN_STAMP(14);
        if (tile + G < kOutputTiles) fetch_output(tile + G);
        if (id < kTileRows * N) {
            const int r = id / N, t = id % N, row = tile * kTileRows + r;
            if (t < T) {
                float sum = 0.f;
                #pragma unroll
                for (int w = 0; w < kWarps; ++w) sum += s.tail.partial[w][r][t];
                const float scale = tile == b ? s.output_scales[r] : output_scale<kInner>(p.output_scales, row);
                p.out[std::int64_t(t) * kWidth + row] = __float2bfloat16_rn(sum * scale);
            }
        }
        ++phase;
        __syncthreads();
        GDN_CHAIN_STAMP(10);
    }
}
} // namespace

std::size_t gdn_window_chain_flag_bytes() { return (2 * kFlags + 1) * sizeof(unsigned); }

bool gdn_window_chain_supported(const GdnWindowChain& c, const DeviceCapabilities& device) {
    // Both projections in the same format: SQ8 codes, or SQ9 rows.
    const QType format = c.input ? c.input->qtype : QType::PQ_INT8_CHANNEL_BF16;
    if (format != QType::PQ_INT8_CHANNEL_BF16 && format != QType::PQ_INT9_CHANNEL_BF16) return false;
    const auto rows = [&](const Weight* w, int n, int k) {
        return w && w->qtype == format && w->n == n && w->k == k && w->unit_pquant_input_scales &&
               w->narrow_window_mma && !w->pre_rotation_scales && !w->a4_offsets && w->qdata &&
               reinterpret_cast<std::uintptr_t>(w->qdata) % 16 == 0;
    };
    const bool bulk = SHIFTER_NATIVE_HAS_TMA && pdl::supported(device.capability);
    return (bulk || (device.capability >= 80 && device.capability < 90)) && device.multiprocessors >= 32 && c.x.ne[0] == kWidth && c.x.is_contiguous() &&
           c.x.ne[1] >= 1 && c.x.ne[1] <= kGdnChainColumns && rows(c.input, kChannels + kInner, kWidth) &&
           rows(c.output, kWidth, kInner) && c.output->rotation_signs && c.controls && c.out.is_contiguous();
}

void launch_gdn_window_chain(const GdnWindowChain& c, void* flags, int ordinal, CudaExecutionView execution) {
    const auto stream = execution.stream();
    const auto in = pquant_operands(c.x, *c.input), out = pquant_operands(c.rotated, *c.output);
    const auto bf = [](const Tensor& t) { return static_cast<B*>(t.data); };
    const ConstStateFieldView conv = c.state.conv, recurrent = c.state.recurrent;
    ChainOperands p{};
    p.x = bf(c.x);
    p.input_signs = static_cast<const B*>(c.input->rotation_signs);
    p.controls = static_cast<const B*>(c.controls);
    p.conv = bf(c.conv);
    p.history = common::operand::state_field_base<const B>(conv);
    p.gain = bf(c.gain);
    p.output_signs = static_cast<const B*>(c.output->rotation_signs);
    p.input_scales = in.scales;
    p.output_scales = out.scales;
    p.input_codes = in.codes;
    p.output_codes = out.codes;
    p.log_a = static_cast<const float*>(c.log_a.data);
    p.bias = static_cast<const float*>(c.bias.data);
    p.states = common::operand::state_field_base<const float>(recurrent);
    p.offsets = static_cast<const std::int64_t*>(recurrent.records.byte_offsets.data);
    p.projected = bf(c.record.conv);
    p.key_record = bf(c.record.key);
    p.value_record = bf(c.record.value);
    p.gate_record = static_cast<uint2*>(c.record.gate.data);
    p.z = bf(c.z);
    p.y = bf(c.y);
    p.rotated = bf(c.rotated);
    p.out = bf(c.out);
    p.decay = static_cast<float*>(c.decay.data);
    p.beta = static_cast<float*>(c.beta.data);
    p.flags = static_cast<unsigned*>(flags);
    p.eps = c.eps;
    p.scale = c.scale;
    p.tokens = c.x.ne[1];
    p.set = ordinal & 1;
    p.ordinal = ordinal;
    p.tree = c.tree;
    if (c.tree && p.tokens > kWindowColumns) throw std::invalid_argument("a draft tree has at most eight rows");
    // Consecutive chains alternate between two flag sets, and each clears the other's. The first starts from clean ones.
    if (!ordinal) CUDA_CHECK(cudaMemsetAsync(flags, 0, gdn_window_chain_flag_bytes(), stream));
    const bool sq9 = c.input->qtype == QType::PQ_INT9_CHANNEL_BF16;
    if ((p.tokens > kWindowColumns || sq9) && p.input_signs) {  // no room in shared memory: every block reads the rotated rows
        Tensor rotated = c.rotated_x;
        rotate_pquant_bf16_input(c.x, *c.input, rotated, stream);
        p.x = bf(rotated);
        p.input_signs = nullptr;
    }
    const auto launch = [&]<rmsnorm::Epilogue Gate, PackedRowEncoding R>() {
        constexpr int bytes = sizeof(ChainShared<kGdnChainColumns, R>);
        const auto kernel = p.tree ? gdn_window_chain<Gate, kWindowColumns, R, true>
                          : p.tokens <= kWindowColumns ? gdn_window_chain<Gate, kWindowColumns, R, false>
                                                       : gdn_window_chain<Gate, kGdnChainColumns, R, false>;
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        CUDA_CHECK(pdl::launch_dependent({dim3(execution.multiprocessor_count()), dim3(kThreads), bytes, stream}, kernel, p));
    };
    const auto by_format = [&]<rmsnorm::Epilogue Gate>() {
        if (sq9) launch.template operator()<Gate, kSq9>();
        else launch.template operator()<Gate, kSq8>();
    };
    if (c.sigmoid) by_format.template operator()<rmsnorm::Epilogue::SigmoidGated>();
    else by_format.template operator()<rmsnorm::Epilogue::SiluGated>();
}
} // namespace shifter_native::ops::detail
