#include "hip/hip_runtime.h"
// gfx12 form of the persistent direct-decode grouped GEMM (direct_gemm.cuh) for the routed MoE prefill.
//
// Same work items, metadata staging, shared-memory layout and epilogue staging as direct_persistent; the
// inner product runs on v_wmma_i32_16x16x16_iu8 instead of the SM86 mma.sync fragments:
//
//   - A wave owns 16 weight rows. Lane l supplies A row rho = l & 15 and the K half h = l >> 4. For gate/up
//     the A rows interleave gate and up rows (rho = 2j gate j, rho = 2j + 1 up j), so the result rows a lane
//     holds (8h .. 8h + 7) are four complete SwiGLU pairs.
//   - A lane decodes the 64 columns [64h, 64h + 64) of its row in each 128-column tile: 16 fields of four
//     weights. Activations are in fragment order, where 16-byte chunk q of a tile holds the real groups
//     q, q + 8, q + 16 and q + 24, so k-step s pairs fields s and s + 8 with bytes [8h, 8h + 8) of chunk s.
//     INT32 accumulation makes this K order exact.
//   - The next tile is loaded into registers before the current tile's products and written to shared
//     memory after them (HIP has no asynchronous global-to-shared copy), with one barrier per tile.
//   - Activation rows are 128 bytes, so every row starts on the same banks. The sixteen token rows one WMMA operand
//     read touches are spread over the row's sixteen 8-byte slots by XOR with the token index, which makes the
//     read free of bank conflicts.
//
// Flat selects the layouts the narrow pass (kernels/hip/pass) reads, so that prefill and decoding share one copy:
//   - SQ4 down matrices as plain rows, and SIQ4.25 gate/up as rows of 16-bit fields with the 17th bits behind them.
//     A lane's 64-column span is contiguous in both; only the distances between rows and tiles differ.
//   - SIQ3.50 gate/up in lane tiles: lane l holds columns [4l, 4l + 4) of all sixteen rows, seven words. Each lane
//     expands its sixteen fields while the tile is staged and the wave turns them over in shared memory.
#pragma once

#include "shifter/regions/shared/hip/moe/kernels/cuda/groupwise_int/direct_gemm.cuh"

namespace direct {

typedef int v2i_t __attribute__((ext_vector_type(2)));
typedef int v8i_t __attribute__((ext_vector_type(8)));
constexpr int kSignedSiq300Entries = 256 * 16;
constexpr int kSqDecodeEntries = 1024;

// A number rounded to BF16 as __float2bfloat16_rn rounds it, in the upper half of the word.
__device__ __forceinline__ unsigned rounded_upper(float x) {
    const unsigned bits = __float_as_uint(x);
    return bits + 0x7fffu + ((bits >> 16) & 1u);
}
__device__ __forceinline__ float rounded(float x) { return __uint_as_float(rounded_upper(x) & 0xffff0000u); }
__device__ __forceinline__ unsigned two_rounded(float low, float high) {
    return __builtin_amdgcn_perm(rounded_upper(high), rounded_upper(low), 0x07060302u);
}
// SiLU of a BF16 gate, rounded to BF16.
__device__ __forceinline__ float rounded_silu(float gate) {
    // One unit more than 1, and no BF16 gate rounds differently from g / (1 + expf(-g)) down to results of 1e-30 (all of them were compared).
    return rounded(gate * __builtin_amdgcn_rcpf(1.00000011920928955f + __builtin_amdgcn_exp2f(gate * -1.44269504088896340736f)));
}

// Keeps the eight reads that fill v together: all are issued before the first is waited for. The compiler, left to itself,
// waits for each one in turn.
__device__ __forceinline__ void together(unsigned (&v)[8]) {
    asm volatile("" : "+v"(v[0]), "+v"(v[1]), "+v"(v[2]), "+v"(v[3]), "+v"(v[4]), "+v"(v[5]), "+v"(v[6]), "+v"(v[7]));
}

template<PackedRowEncoding Format>
struct WmmaLane {
    using Cfg = Config<Format, false, 1, 16>;
    static constexpr int qb = Cfg::qb;
    static constexpr bool book = Cfg::book;
    static constexpr int bits = Cfg::bits;
    // Bytes of one lane's 64-column span, and the 32-bit words read for it from its aligned start.
    static constexpr int span = Format == PackedRowEncoding::SQ8 ? 64 : book ? 16 * qb / 8 : 8 * bits;
    static constexpr int misalign = span % 4;                       // second half's start within its word
    static constexpr int words = (8 * misalign + 8 * span + 31) / 32;
};

template<PackedRowEncoding Format, bool Down>
constexpr bool kFlatLayout = Down ? Format == PackedRowEncoding::SQ4 : packed::kHasWaveTiles<Format>;

template<PackedRowEncoding Format, bool Down, int Warps, int Tokens, bool SlotBacked, bool Flat>
struct WmmaPipeline {
    static_assert(!Flat || (kFlatLayout<Format, Down> && !SlotBacked), "no flat layout for this bank");
    using Cfg = PConfig<Format, Down, Warps, Tokens>;
    static constexpr bool siq300_gate = !Down && Format == PackedRowEncoding::SIQ300 && Tokens >= 96;
    static constexpr bool lane_tiles = Flat && Format == PackedRowEncoding::SIQ350;
    static constexpr int turned_bytes = lane_tiles ? 16 * kTile : 0;       // a wave's expanded tile
    // Weights that a wave holds in registers do not pass through shared memory: 45 to 85% of the time of the staged form.
    static constexpr bool compact_weights = Flat || (!SlotBacked && Tokens >= 96 && Format != PackedRowEncoding::SIQ300);
    static constexpr bool register_weights = compact_weights || siq300_gate;
    static constexpr bool static_jobs = compact_weights && Cfg::state && Tokens >= 96;
    static constexpr bool sq4_decode_table = compact_weights && Format == PackedRowEncoding::SQ4;
    static constexpr bool sq5_decode_table = compact_weights && Format == PackedRowEncoding::SQ5;
    static constexpr int decode_table_bytes =
        sq4_decode_table || sq5_decode_table ? kSqDecodeEntries * sizeof(unsigned short) : 0;
    static constexpr bool store_gate = compact_weights && !Down;
    static constexpr int epilogue_bytes = store_gate ? 0 : Cfg::epi_bytes;
    static constexpr bool single_slot = compact_weights ? (!Down && !static_jobs) : Cfg::single_slot;
};

template<PackedRowEncoding Format, bool Down, int Warps, int Tokens, int CTAS, bool SlotBacked, bool SignedBook,
         bool Flat>
__global__ __launch_bounds__(Warps * 32, CTAS)
void direct_persistent_wmma(PackedRows weights, group::GroupedStorage groups, const int* __restrict__ job_meta,
                            PquantA8Workspace activations, B* result, int* __restrict__ work_counter, int rb_first,
                            int rb_count, const unsigned* signed_codebook) {
    using Cfg = PConfig<Format, Down, Warps, Tokens>;
    using Lane = WmmaLane<Format>;
    constexpr int K = Cfg::K, N = Cfg::N, bits = Cfg::bits;
    constexpr int kThreads = Cfg::threads, TT = Tokens / 16, kXPer = Tokens * 8 / kThreads;
    constexpr bool pair = !Down;
    // Stage each wide wave's packed weights and SQ group states in registers to leave LDS for activations.
    using Pipeline = WmmaPipeline<Format, Down, Warps, Tokens, SlotBacked, Flat>;
    constexpr bool compact_weights = Pipeline::compact_weights;
    constexpr bool register_weights = Pipeline::register_weights;
    constexpr bool single_slot = Pipeline::single_slot;
    static_assert(!SignedBook || (!Down && Format == PackedRowEncoding::SIQ300 && Tokens == 128 && single_slot));
    // Four passes leave enough shared memory for the expanded sign table and three resident workgroups.
    constexpr int epilogue_parts = SignedBook ? 4 : Cfg::epi_parts;
    constexpr int epilogue_tiles = (TT + epilogue_parts - 1) / epilogue_parts;
    constexpr int extra_epilogue = single_slot ? (SignedBook ? Cfg::epi_bytes / 2 : Pipeline::epilogue_bytes) : 0;
    static_assert(Tokens % 16 == 0 && Tokens * 8 % kThreads == 0 && kThreads >= Tokens, "geometry");
    const int thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
    const int rho = lane & 15, half = lane >> 4;
    // Slab row of A row rho: gate/up slabs hold 8 gate rows, then 8 up rows.
    const int slab_row = pair ? (rho & 1) * 8 + (rho >> 1) : rho;

    extern __shared__ __align__(16) unsigned char direct_smem[];
    constexpr int slot_stride = Cfg::x_bytes + (register_weights ? Warps * Pipeline::turned_bytes : Cfg::w_bytes);
    int* meta_smem = reinterpret_cast<int*>(direct_smem + (single_slot ? 1 : 2) * slot_stride + extra_epilogue);
    const auto src_of = [&](int buf) { return meta_smem + buf * 3 * Tokens; };
    const auto scl_of = [&](int buf) { return reinterpret_cast<float*>(meta_smem + buf * 3 * Tokens + Tokens); };
    const auto cnt_of = [&](int buf) { return meta_smem + buf * 3 * Tokens + 2 * Tokens; };
    int* claim_smem = meta_smem + 2 * 3 * Tokens;
    [[maybe_unused]] const unsigned short* book0 = reinterpret_cast<const unsigned short*>(claim_smem + 4);
    [[maybe_unused]] const unsigned short* book1 = book0 + 256;
    [[maybe_unused]] const unsigned* quad_book = reinterpret_cast<const unsigned*>(claim_smem + 4);
    auto* sq_decode_table = reinterpret_cast<unsigned short*>(claim_smem + 4);
    if constexpr (Pipeline::sq4_decode_table) {
        for (int i = thread; i < kSqDecodeEntries; i += kThreads) {
            sq_decode_table[i] = static_cast<unsigned short>(packed::packed_group<4, true>(i & 255u, i >> 8));
        }
    } else if constexpr (Pipeline::sq5_decode_table) {
        // Store signed pairs at state zero. Apply the low bit and scale after the lookup
        // so the table fits in 2 KiB and leaves room for three workgroups.
        for (int i = thread; i < kSqDecodeEntries; i += kThreads) {
            sq_decode_table[i] = static_cast<unsigned short>(packed::packed_group<5>(i & 1023u, 0));
        }
    } else if constexpr (SignedBook) {
        auto* destination = reinterpret_cast<uint4*>(claim_smem + 4);
        const auto* source = reinterpret_cast<const uint4*>(signed_codebook);
        for (int i = thread; i < kSignedSiq300Entries / 4; i += kThreads) destination[i] = source[i];
    } else if constexpr (Format == PackedRowEncoding::SIQ425) {
        auto* books = reinterpret_cast<unsigned*>(claim_smem + 4);
        for (int i = thread; i < 384; i += kThreads)
            books[i] = i < 128 ? reinterpret_cast<const unsigned*>(weights.first_book)[i]
                               : reinterpret_cast<const unsigned*>(weights.second_book)[i - 128];
    } else if constexpr (Cfg::book) {
        auto* books = reinterpret_cast<unsigned*>(claim_smem + 4);
        for (int i = thread; i < Cfg::book_bytes / 4; i += kThreads)
            books[i] = reinterpret_cast<const unsigned*>(weights.first_book)[i];
    }

    const int total = groups.info->jobs * rb_count;
    int item = blockIdx.x;
    if (item >= total) return;
    if constexpr (!Pipeline::static_jobs) {
        if (thread == 0) *claim_smem = int(gridDim.x) + atomicAdd(work_counter, 1);
    }

    int p_meta = 0, p_expert = 0, p_token = 0, p_ocount = 0;
    float p_scale = 0.f;
    // What every thread of the block agrees on belongs in scalar registers, and branches on it are scalar branches.
    const auto uniform = [](int v) { return __builtin_amdgcn_readfirstlane(v); };
    const auto s1 = [&](int it) { const int job = it / rb_count; p_meta = job_meta[job]; p_expert = groups.job_experts[job]; };
    const auto s2 = [&]() {
        const int meta = uniform(p_meta), first = meta >> 8, count = meta & 255;
        p_token = 0;
        if (thread < count) p_token = Down ? first + thread : groups.tokens[first + thread];
    };
    const auto s3 = [&](int nb) {
        const int count = uniform(p_meta) & 255;
        if (thread < count) {
            src_of(nb)[thread] = p_token;
            p_scale = activations.scales[p_token];
            p_ocount = activations.outliers.counts[p_token];
        }
    };
    const auto s4 = [&](int nb) {
        const int count = uniform(p_meta) & 255;
        if (thread < count) { scl_of(nb)[thread] = p_scale; cnt_of(nb)[thread] = p_ocount; }
    };

    // ---- per-item copy descriptors and the register stage of one tile ----
    struct Desc {
        int x_src[kXPer];
        const std::uint8_t* codes;
        const std::uint8_t* states;
        int code0, code1, state0, state1;
    };
    // Rows of a bank in tiles of 16 rows by 128 columns, or one after another as in the file (reads_file_rows): the distance from a row to the
    // next one and from 128 columns to the next 128.
    const bool tiled = SlotBacked || !reads_file_rows(Format) || weights.tile_columns;
    const int row_code_step = tiled ? Cfg::row_bytes : Cfg::tiles * Cfg::row_bytes, row_state_step = tiled ? kTile / 16 : K / 16;
    const int tile_code_bytes = tiled ? 16 * Cfg::row_bytes : Cfg::row_bytes, tile_state_bytes = tiled ? 2048 / 16 : kTile / 16;
    constexpr int code_chunks = (pair ? 8 : 16) * Cfg::row_bytes / 16;   // per slab half (pair) or slab
    constexpr int code_per_lane = (code_chunks + 31) / 32;
    // The words a lane stages: its span of one row, or its strip of a lane tile.
    constexpr int kLaneWords = Flat && !Down ? (Pipeline::lane_tiles ? 7 : 8) : Lane::words;
    struct Stage {
        uint4 x[kXPer];
        uint4 c0[code_per_lane], c1[pair ? code_per_lane : 1];
        uint4 st;
        uint2 weights[pair && register_weights ? 3 : 1];
        unsigned compact_words[compact_weights ? kLaneWords : 1];
        unsigned lane_states;
    };
    uint2 resident_weight[pair && register_weights ? 3 : 1];
    unsigned resident_words[compact_weights ? kLaneWords : 1];
    unsigned resident_states;
    // 8-byte slot ^ (token & 15): the sixteen token rows of a WMMA operand read sixteen distinct slots. A 16-byte
    // chunk therefore moves to chunk ^ ((token & 15) >> 1), with its two halves swapped for odd tokens (see store).
    // A lane's chunks lie kThreads / 8 rows apart, a multiple of 16: they share the slot.
    static_assert((kThreads / 8) % 16 == 0, "token parity must not depend on the chunk");
    const unsigned chunk_lane = unsigned((thread >> 3) * kTile + (((thread & 7) ^ ((thread >> 3 & 15) >> 1)) << 4));
    const auto make_desc = [&](Desc& d, int expert, int rb, int count, int buf) {
        const int* src = src_of(buf);
        #pragma unroll
        for (int n = 0; n < kXPer; ++n) {
            const int c = thread + n * kThreads, token = c >> 3, chunk = c & 7;
            // Rows past the job's tokens read its first one: their products are never used, and the loads need no branch.
            d.x_src[n] = src[token < count ? token : 0] * K + chunk * 16;
        }
        const int row_base = rb * Cfg::rows_per_cta + warp * (Down ? 16 : 8);
        int physical = expert;
        d.codes = weights.codes;
        d.states = weights.groups;
        if constexpr (SlotBacked) {
            auto bank = weights;
            physical = resolve_packed_expert(bank, expert);
            d.codes = bank.codes;
            d.states = bank.groups;
        }
        if constexpr (Flat) {
            // One matrix after another; code0 is the first row (or lane tile) of the wave, code1 the first up row.
            const std::int64_t matrix = std::int64_t(expert) * N * K / 32 * Cfg::qb;
            if constexpr (Pipeline::lane_tiles) d.code0 = int(matrix + std::int64_t(row_base / 8) * Cfg::tiles * tile_code_bytes);
            else if constexpr (!Down) {
                d.code0 = int(matrix + row_base * (K / 2));
                d.code1 = d.code0 + S::intermediate * (K / 2);
                d.state0 = int(matrix + std::int64_t(N) * (K / 2) + row_base * (K / 32));
                d.state1 = d.state0 + S::intermediate * (K / 32);
            } else {
                d.code0 = int(matrix + row_base * (K / 32 * Cfg::qb));
                d.state0 = int((std::int64_t(expert) * N + row_base) * (K / 16));
            }
            return;
        }
        const std::int64_t r0 = std::int64_t(physical) * N + row_base, r1 = pair ? r0 + S::intermediate : r0 + 8;
        const auto tb = [&](std::int64_t row) { return tiled ? (row & ~std::int64_t(15)) * K + (row & 15) * kTile : row * K; };
        const std::int64_t e0 = tb(r0), e1 = tb(r1);
        d.code0 = int(e0 / 32 * Cfg::qb); d.code1 = int(e1 / 32 * Cfg::qb); d.state0 = int(e0 / 16); d.state1 = int(e1 / 16);
    };
    const auto load = [&](Stage& g, const Desc& d, int tile) {
        #pragma unroll
        for (int n = 0; n < kXPer; ++n)
            g.x[n] = *reinterpret_cast<const uint4*>(activations.codes + d.x_src[n] + tile * kTile);
        if constexpr (Pipeline::lane_tiles) {
            const auto* strip = reinterpret_cast<const unsigned*>(d.codes + unsigned(d.code0) + tile * tile_code_bytes) + lane;
            #pragma unroll
            for (int i = 0; i < 7; ++i) g.compact_words[i] = strip[32 * i];
        } else if constexpr (Flat) {
            const bool up = pair && (rho & 1);
            const int row_index = pair ? rho >> 1 : rho;
            constexpr int plane_bits = Down ? Cfg::qb : 16;      // the bits of four weights in the row plane
            constexpr int row_stride = K / 32 * plane_bits, span = 2 * plane_bits;
            static_assert(span == 32);
            const auto* row = reinterpret_cast<const uint4*>(d.codes + unsigned(up ? d.code1 : d.code0) +
                row_index * row_stride + tile * (2 * span) + half * span);
            const uint4 low = row[0], high = row[1];
            g.compact_words[0] = low.x;  g.compact_words[1] = low.y;  g.compact_words[2] = low.z;  g.compact_words[3] = low.w;
            g.compact_words[4] = high.x; g.compact_words[5] = high.y; g.compact_words[6] = high.z; g.compact_words[7] = high.w;
            if constexpr (Down)
                g.lane_states = *reinterpret_cast<const unsigned*>(d.states + unsigned(d.state0) + row_index * (K / 16) + tile * 8 + half * 4);
            else
                g.lane_states = *reinterpret_cast<const unsigned short*>(d.codes + unsigned(up ? d.state1 : d.state0) +
                    row_index * (K / 32) + tile * 4 + half * 2);
        } else if constexpr (compact_weights) {
            const bool up = pair && (rho & 1);
            const int row_index = pair ? rho >> 1 : rho;
            const auto code_start = up ? d.code1 : d.code0;
            const auto* row = reinterpret_cast<const unsigned*>(d.codes + unsigned(code_start) + tile * tile_code_bytes +
                row_index * row_code_step + ((half * Lane::span) & ~3));
            #pragma unroll
            for (int i = 0; i < Lane::words; ++i) g.compact_words[i] = row[i];
            if constexpr (Cfg::state) {
                const auto state_start = up ? d.state1 : d.state0;
                g.lane_states = *reinterpret_cast<const unsigned*>(d.states + unsigned(state_start) +
                    tile * tile_state_bytes + row_index * row_state_step + half * 4);
            }
        } else if constexpr (register_weights) {
            static_assert(Lane::span == 24);
            const auto start = (rho & 1) ? d.code1 : d.code0;
            const auto* row = reinterpret_cast<const uint2*>(
                d.codes + unsigned(start) + tile * tile_code_bytes +
                (rho >> 1) * row_code_step + half * Lane::span);
            #pragma unroll
            for (int i = 0; i < 3; ++i) g.weights[i] = row[i];
        } else {
            #pragma unroll
            for (int i = 0; i < code_per_lane; ++i) {
                const int chunk = lane + 32 * i;
                if (chunk < code_chunks) {
                    const int at = tiled ? chunk * 16 : chunk * 16 / Cfg::row_bytes * row_code_step + chunk * 16 % Cfg::row_bytes;
                    g.c0[i] = *reinterpret_cast<const uint4*>(d.codes + unsigned(d.code0) + tile * tile_code_bytes + at);
                    if constexpr (pair)
                        g.c1[i] = *reinterpret_cast<const uint4*>(d.codes + unsigned(d.code1) + tile * tile_code_bytes + at);
                }
            }
        }
        if constexpr (Cfg::state && !compact_weights) {
            if (lane < 8) {
                const unsigned base = pair ? (lane < 4 ? unsigned(d.state0) : unsigned(d.state1)) : unsigned(d.state0);
                const int part = pair ? (lane & 3) : lane;
                const auto* pair_of_rows = d.states + base + tile * tile_state_bytes + 2 * part * row_state_step;
                const uint2 even = *reinterpret_cast<const uint2*>(pair_of_rows), odd = *reinterpret_cast<const uint2*>(pair_of_rows + row_state_step);
                g.st = make_uint4(even.x, even.y, odd.x, odd.y);
            }
        }
    };
    // Each sign controls bit 2 of its byte selector, choosing that byte from the negated word.
    const auto signed_magnitudes = [](unsigned magnitudes, unsigned signs) -> unsigned {
        const unsigned selectors = 0x03020100u | ((signs * 0x00810204u) & 0x04040404u);
        const unsigned negated = (0x80808080u - magnitudes) ^ 0x80808080u;
        return __builtin_amdgcn_perm(negated, magnitudes, selectors);
    };
    const auto store = [&](const Stage& g, int slot) {
        unsigned char* base = direct_smem + slot * slot_stride;
        #pragma unroll
        for (int n = 0; n < kXPer; ++n) {
            const uint4 v = g.x[n];
            *reinterpret_cast<uint4*>(base + chunk_lane + n * (kThreads / 8) * kTile) = ((thread >> 3) & 1) ? make_uint4(v.z, v.w, v.x, v.y) : v;
        }
        unsigned char* slab = base + Cfg::x_bytes + warp * Cfg::slab_bytes;
        if constexpr (Pipeline::lane_tiles) {
            // Row k of the strip is A row 2k (gate) or 2(k - 8) + 1 (up). Fields s and s + 8 of a lane's K half lie side by side,
            // and the eight-byte slot is XORed with the row, as for the activations.
            const int field_half = lane >> 4, s = lane & 7, second = (lane >> 3) & 1;
            const unsigned turned = unsigned(Cfg::x_bytes + warp * Pipeline::turned_bytes + (((2 * s + field_half) << 3) | second << 2));
            #pragma unroll
            for (int first = 0; first < 16; first += 8) {
                unsigned f[8], magnitudes[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int bit = 14 * (first + i), index = bit >> 5, shift = bit & 31;
                    f[i] = shift > 18 ? __funnelshift_r(g.compact_words[index], g.compact_words[index + 1], shift)
                                      : g.compact_words[index] >> shift;
                    magnitudes[i] = quad_book[f[i] & 1023u];
                }
                together(magnitudes);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int k = first + i, row = k < 8 ? 2 * k : 2 * k - 15;
                    *reinterpret_cast<unsigned*>(base + (turned ^ unsigned(row << 3)) + row * kTile) = signed_magnitudes(magnitudes[i], (f[i] >> 10) & 15u);
                }
            }
        } else if constexpr (compact_weights) {
            #pragma unroll
            for (int i = 0; i < kLaneWords; ++i) resident_words[i] = g.compact_words[i];
            if constexpr (Cfg::state || Flat) resident_states = g.lane_states;
        } else if constexpr (register_weights) {
            #pragma unroll
            for (int i = 0; i < 3; ++i) resident_weight[i] = g.weights[i];
        } else {
            #pragma unroll
            for (int i = 0; i < code_per_lane; ++i) {
                const int chunk = lane + 32 * i;
                if (chunk < code_chunks) {
                    *reinterpret_cast<uint4*>(slab + chunk * 16) = g.c0[i];
                    if constexpr (pair) *reinterpret_cast<uint4*>(slab + 8 * Cfg::row_bytes + chunk * 16) = g.c1[i];
                }
            }
        }
        if constexpr (Cfg::state && !compact_weights) {
            if (lane < 8) {
                const int offset = pair ? (lane < 4 ? lane * 16 : 64 + (lane - 4) * 16) : lane * 16;
                *reinterpret_cast<uint4*>(slab + Cfg::codes_bytes + offset) = g.st;
            }
        }
    };

    // ---- lane constants ----
    const int lane_start = half * Lane::span;                        // byte of the lane's span within its row
    const unsigned slab_lane = unsigned(slab_row * Cfg::row_bytes + (lane_start & ~3));
    [[maybe_unused]] const int lane_bit = 8 * (lane_start & 3);
    const unsigned state_lane = unsigned(Cfg::codes_bytes + slab_row * 8 + half * 4);
    const unsigned row_lane = unsigned(rho * kTile + ((half ^ rho) << 3));   // k-step s: chunk s, bytes [8h, 8h + 8), at row_lane ^ (s << 4)

    // The gains of the eight rows a lane's sums belong to: eight neighbours, or for gate/up four and their up rows.
    constexpr bool direct_store = Pipeline::store_gate || (Down && (Tokens >= 96 || compact_weights));
    uint2 gains[2];
    const auto load_gains = [&](int expert, int rb) {
        auto bank = weights;
        int physical = expert;
        if constexpr (SlotBacked) physical = resolve_packed_expert(bank, expert);
        const auto* at = static_cast<const B*>(bank.scales) + std::int64_t(physical) * N + rb * Cfg::rows_per_cta +
            warp * (Down ? 16 : 8) + (pair ? 4 : 8) * half;
        if constexpr (pair) {
            gains[0] = *reinterpret_cast<const uint2*>(at);
            gains[1] = *reinterpret_cast<const uint2*>(at + S::intermediate);
        } else {
            const uint4 all = *reinterpret_cast<const uint4*>(at);
            gains[0] = make_uint2(all.x, all.y);
            gains[1] = make_uint2(all.z, all.w);
        }
    };
    const auto bf_low = [](unsigned word) { return __uint_as_float(word << 16); };
    const auto bf_high = [](unsigned word) { return __uint_as_float(word & 0xffff0000u); };

    v8i_t acc[TT];
    // The sums of sixteen tokens, picked by scalar branches, so that one epilogue serves all of a job's tokens.
    const auto sums_of = [&]<int First, int Last>(const auto& self, int p) -> v8i_t {
        if constexpr (Last - First == 1) {
            v8i_t v = acc[First];
            asm volatile("" : "+v"(v));        // a branch, not eight selects a level
            return v;
        } else {
            constexpr int middle = (First + Last) / 2;
            if (p < middle) return self.template operator()<First, middle>(self, p);
            return self.template operator()<middle, Last>(self, p);
        }
    };
    const auto compute = [&]<int TP>(int slot) {
        const unsigned char* base = direct_smem + slot * slot_stride;
        const unsigned char* slab = base + Cfg::x_bytes + warp * Cfg::slab_bytes;
        unsigned w[Lane::words];
        if constexpr (!Pipeline::lane_tiles)
        #pragma unroll
        for (int i = 0; i < Lane::words; ++i) {
            if constexpr (Flat) w[i] = i < kLaneWords ? resident_words[i] : 0u;
            else if constexpr (compact_weights) w[i] = resident_words[i];
            else if constexpr (register_weights) w[i] = i % 2 ? resident_weight[i / 2].y : resident_weight[i / 2].x;
            else w[i] = reinterpret_cast<const unsigned*>(slab + slab_lane)[i];
        }
        if constexpr (Lane::misalign != 0 && !Flat) {
            #pragma unroll
            for (int i = 0; i < Lane::words; ++i) w[i] = __funnelshift_r(w[i], i + 1 < Lane::words ? w[i + 1] : 0u, lane_bit);
        }
        const unsigned states = Cfg::state || Flat
            ? (compact_weights ? resident_states : *reinterpret_cast<const unsigned*>(slab + state_lane)) : 0u;
        // Field j (four weights) of the lane's span, as four INT8 bytes.
        const auto field = [&](int j) -> unsigned {
            if constexpr (Format == PackedRowEncoding::SQ8) {
                return w[j];
            } else if constexpr (Format == PackedRowEncoding::SIQ425) {
                const int bit = 17 * j, index = bit >> 5;
                const unsigned f = Flat ? ((w[j >> 1] >> (16 * (j & 1))) & 0xffffu) | ((states >> j) & 1u) << 16
                                        : __funnelshift_r(w[index], index + 1 < Lane::words ? w[index + 1] : 0u, bit & 31);
                return unsigned(book0[f & 255]) | unsigned(book1[(f >> 8) & 511]) << 16;
            } else if constexpr (Cfg::book) {
                constexpr int index_bits = magnitude_index_bits(Format);
                const int bit = Cfg::qb * j, index = bit >> 5;
                const unsigned f = __funnelshift_r(w[index], index + 1 < Lane::words ? w[index + 1] : 0u, bit & 31);
                if constexpr (SignedBook) return quad_book[f & (kSignedSiq300Entries - 1)];
                const unsigned magnitudes = quad_book[f & ((1u << index_bits) - 1)];
                return signed_magnitudes(magnitudes, (f >> index_bits) & 15u);
            } else if constexpr (bits == 4) {
                const unsigned data = w[j >> 1] >> (16 * (j & 1));
                const unsigned state = (states >> (2 * j)) & 3u;
                if constexpr (Pipeline::sq4_decode_table) {
                    const unsigned offset = state << 8;
                    return unsigned(sq_decode_table[offset | (data & 255u)]) |
                           (unsigned(sq_decode_table[offset | ((data >> 8) & 255u)]) << 16);
                } else {
                    return packed::packed_group<4, true>(data, state);
                }
            } else {
                const int bit = 4 * bits * j, index = bit >> 5;
                const unsigned d = __funnelshift_r(w[index], index + 1 < Lane::words ? w[index + 1] : 0u, bit & 31);
                const unsigned state = (states >> (2 * j)) & 3u;
                if constexpr (Pipeline::sq5_decode_table) {
                    const unsigned unpacked = unsigned(sq_decode_table[d & 1023u]) |
                        (unsigned(sq_decode_table[(d >> 10) & 1023u]) << 16);
                    const unsigned shift = state >> 1;
                    const unsigned byte_mask = 0xffffffffu ^ (shift * 0x01010101u);
                    return ((unpacked | ((state & 1u) * 0x01010101u)) << shift) & byte_mask;
                } else {
                    return packed::packed_group_spread<bits>(d, state);
                }
            }
        };
        const unsigned turned_at = unsigned(Cfg::x_bytes + warp * Pipeline::turned_bytes) + row_lane;
        unsigned rows[2][8];        // the wave's weights for the eight steps, where they come from registers
        if constexpr (Flat && !Pipeline::lane_tiles) {
            #pragma unroll
            for (int half8 = 0; half8 < 2; ++half8) {
                #pragma unroll
                for (int s = 0; s < 8; ++s) rows[half8][s] = field(8 * half8 + s);
                together(rows[half8]);
            }
        }
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            v2i_t a;
            if constexpr (Flat && !Pipeline::lane_tiles) {
                a.x = int(rows[0][s]);
                a.y = int(rows[1][s]);
            } else if constexpr (Pipeline::lane_tiles) {
                const uint2 fields = *reinterpret_cast<const uint2*>(base + (turned_at ^ unsigned(s << 4)));
                a.x = int(fields.x);
                a.y = int(fields.y);
            } else {
                a.x = int(field(s));
                a.y = int(field(s + 8));
            }
            #pragma unroll
            for (int p = 0; p < TP; ++p) {
                const uint2 x = *reinterpret_cast<const uint2*>(base + (row_lane ^ unsigned(s << 4)) + 16 * p * kTile);
                v2i_t b;
                b.x = int(x.x);
                b.y = int(x.y);
                acc[p] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acc[p], false);
            }
        }
    };

    int buf = 0;
    int cur_expert, cur_first, cur_count;
    s1(item); s2(); s3(0); s4(0);
    cur_expert = uniform(p_expert); cur_first = uniform(p_meta) >> 8; cur_count = uniform(p_meta) & 255;
    __syncthreads();
    Desc desc;
    Stage stage;
    make_desc(desc, cur_expert, rb_first + item % rb_count, cur_count, 0);
    load(stage, desc, 0);
    store(stage, 0);

    for (;;) {
        const int rb = rb_first + item % rb_count;
        int claimed = 0;
        int next_item = 0; bool next_valid = false;
        #pragma unroll
        for (int p = 0; p < TT; ++p) acc[p] = v8i_t{0, 0, 0, 0, 0, 0, 0, 0};
        if constexpr (direct_store) load_gains(cur_expert, rb);     // the epilogue does not wait for them
        const int tiles16 = min(TT, (cur_count + 15) / 16);
        const int nb = buf ^ 1;
        int nxt_expert = 0, nxt_count = 0;
        for (int tile = 0; tile < Cfg::tiles; ++tile) {
            const int slot = single_slot ? 0 : (tile & 1);
            __syncthreads();
            if (!Pipeline::static_jobs && tile == 0) {
                next_item = uniform(*claim_smem);
                next_valid = next_item < total;
                if (thread == 0 && next_valid) claimed = int(gridDim.x) + atomicAdd(work_counter, 1);
            }
            bool staged = false;
            if (tile + 1 < Cfg::tiles) { load(stage, desc, tile + 1); staged = true; }
            else if (next_valid) {
                nxt_expert = uniform(p_expert); nxt_count = uniform(p_meta) & 255;
                make_desc(desc, nxt_expert, rb_first + next_item % rb_count, nxt_count, nb);
                load(stage, desc, 0);
                staged = true;
            }
            [&]<int... P>(std::integer_sequence<int, P...>) {
                ((tiles16 == P + 1 ? (compute.template operator()<P + 1>(slot), 0) : 0), ...);
            }(std::make_integer_sequence<int, TT>{});
            if (staged) {
                // With one slot, every wave must be done reading the current tile before it is replaced.
                if constexpr (single_slot) { __syncthreads(); store(stage, 0); }
                else store(stage, slot ^ 1);
            }
            if (next_valid) {
                if (tile == 0) s1(next_item);
                else if (tile == 1) s2();
                else if (tile == 2) s3(nb);
                else if (tile == 3) s4(nb);
            }
        }

        if (thread == 0 && next_valid) *claim_smem = claimed;
        const int row_base = rb * Cfg::rows_per_cta + warp * (Down ? 16 : 8);
        auto epilogue_bank = weights;
        int physical = cur_expert;
        // Result element e of this lane is A row 8h + e: weight row (gate/up: pair (8h+e)/2, gate if even).
        const auto weight_row = [&](int first, int e) {
            return std::int64_t(physical) * N + first + (pair ? (e >> 1) + (e & 1) * S::intermediate : e);
        };
        const int lane_row = row_base + (pair ? 4 : 8) * half;
        const int* tsrc = src_of(buf);
        const float* tscl = scl_of(buf);
        const int* tcnt = cnt_of(buf);
        const auto add_outliers = [&](int token, int count, float (&sums)[8]) {
            const int index = tsrc[token];
            int first = lane_row;
            asm volatile("" : "+v"(first));        // few tokens have outliers: nothing of this is prepared for the others
            for (int i = 0; i < count; ++i) {
                const int at = index * 32 + i;
                const int column = activations.outliers.columns[at];
                const float value = activations.outliers.values[at];
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    sums[e] = fmaf(float(packed::packed_code<Format>(epilogue_bank, weight_row(first, e), column, K)), value, sums[e]);
            }
        };
        if constexpr (direct_store) {
            // A lane owns eight adjacent output channels of a token, or four SwiGLU values after pairing gate and up:
            // they go out as one vector, without shared memory.
            static_assert(pair || (N % 8 == 0 && Cfg::rows_per_cta % 8 == 0), "aligned vector stores");
            float gain[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 words = gains[pair ? 0 : j >> 1], others = gains[1];
                if constexpr (pair) {
                    const unsigned gate = j & 2 ? words.y : words.x, up = j & 2 ? others.y : others.x;
                    gain[2 * j] = j & 1 ? bf_high(gate) : bf_low(gate);
                    gain[2 * j + 1] = j & 1 ? bf_high(up) : bf_low(up);
                } else {
                    const unsigned two = j & 1 ? words.y : words.x;
                    gain[2 * j] = bf_low(two);
                    gain[2 * j + 1] = bf_high(two);
                }
            }
            auto* dst = result + std::int64_t(cur_first + rho) * (pair ? S::intermediate : N) + lane_row;
            float next_scale = tscl[rho];
            int next_outliers = tcnt[rho];
            for (int p = 0; 16 * p < cur_count; ++p) {
                const int token = 16 * p + rho;
                const float scale = next_scale;
                const int outliers = next_outliers;
                const int ahead = 16 * min(p + 1, TT - 1) + rho;
                next_scale = tscl[ahead];
                next_outliers = tcnt[ahead];
                const v8i_t dots = sums_of.template operator()<0, TT>(sums_of, p);
                if (token < cur_count) {
                    float sums[8];
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) sums[e] = float(dots[e]) * scale;
                    if (outliers > 0) {
                        if constexpr (SlotBacked) physical = resolve_packed_expert(epilogue_bank, cur_expert);
                        add_outliers(token, outliers, sums);
                    }
                    auto* to = dst + std::int64_t(16 * p) * (pair ? S::intermediate : N);
                    if constexpr (pair) {
                        float values[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float gate = rounded(sums[2 * j] * gain[2 * j]), up = rounded(sums[2 * j + 1] * gain[2 * j + 1]);
                            values[j] = rounded_silu(gate) * up;
                        }
                        *reinterpret_cast<uint2*>(to) = make_uint2(two_rounded(values[0], values[1]), two_rounded(values[2], values[3]));
                    } else {
                        unsigned words[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) words[j] = two_rounded(sums[2 * j] * gain[2 * j], sums[2 * j + 1] * gain[2 * j + 1]);
                        *reinterpret_cast<uint4*>(to) = make_uint4(words[0], words[1], words[2], words[3]);
                    }
                }
            }
        } else {
            // Cfg::tiles is even, so the last tile computed from slot 1 and the next item's first tile was
            // stored to slot 0; stage the epilogue in slot 1 once every wave has finished its products.
            static_assert(single_slot || Cfg::tiles % 2 == 0, "the epilogue stages in slot 1");
            constexpr int half_tiles = epilogue_tiles;
            if constexpr (SlotBacked) physical = resolve_packed_expert(epilogue_bank, cur_expert);
            const auto* scales = static_cast<const B*>(epilogue_bank.scales);
            float gain[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) gain[e] = __bfloat162float(scales[weight_row(lane_row, e)]);
            static_assert(half_tiles * 16 * Cfg::stage_pitch * 2 <= (single_slot ? extra_epilogue : slot_stride),
                          "epilogue staging must fit its area");
            #pragma unroll
            for (int hh = 0; hh < epilogue_parts; ++hh) {
                __syncthreads();
                auto* st = reinterpret_cast<B*>(direct_smem + slot_stride);
                #pragma unroll
                for (int pp = 0; pp < half_tiles; ++pp) {
                    const int p = hh * half_tiles + pp;
                    if (p >= TT) break;
                    const int token = 16 * p + rho;
                    if (16 * p >= cur_count) break;
                    if (token < cur_count) {
                        float sums[8];
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) sums[e] = float(acc[p][e]) * tscl[token];
                        if (tcnt[token] > 0) add_outliers(token, tcnt[token], sums);
                        const int lt = token - hh * half_tiles * 16;
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const B value = __float2bfloat16_rn(sums[e] * gain[e]);
                            if constexpr (pair) {
                                if (e & 1) {
                                    const float gt = __bfloat162float(__float2bfloat16_rn(sums[e - 1] * gain[e - 1]));
                                    const B silu = __float2bfloat16_rn(gt / (1.f + expf(-gt)));
                                    st[lt * Cfg::stage_pitch + warp * 8 + 4 * half + (e >> 1)] =
                                        __float2bfloat16_rn(__bfloat162float(silu) * __bfloat162float(value));
                                }
                            } else {
                                st[lt * Cfg::stage_pitch + warp * 16 + 8 * half + e] = value;
                            }
                        }
                    }
                }
                __syncthreads();
                constexpr int chunks_per_token = Cfg::rows_per_cta * 2 / 16;
                constexpr int out_n = Down ? N : S::intermediate;
                for (int c = thread; c < half_tiles * 16 * chunks_per_token; c += kThreads) {
                    const int lt = c / chunks_per_token, ch = c % chunks_per_token;
                    const int token = hh * half_tiles * 16 + lt;
                    if (token < cur_count) {
                        const uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(st) + lt * Cfg::stage_pitch * 2 + ch * 16);
                        *reinterpret_cast<uint4*>(result + std::int64_t(cur_first + token) * out_n + rb * Cfg::rows_per_cta + ch * 8) = v;
                    }
                }
            }
        }

        if (!next_valid) break;
        item = next_item; buf = nb;
        cur_expert = nxt_expert; cur_count = nxt_count; cur_first = uniform(p_meta) >> 8;
    }
}

}  // namespace direct
