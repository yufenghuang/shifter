#include "hip/hip_runtime.h"
// Direct-decode grouped GEMM for the routed MoE prefill path.
//
// Activations are stored in "fragment order": inside each 128-column tile the real 4-column group
// G = 8t + 2s + h sits at slot V = 8s + 4h + t (t = lane % 4, s = k-step, h = half).  A k-step's two
// ldmatrix chunks (2s, 2s+1) then hand lane quad t exactly the groups that lane decodes from the
// weights: the 32 consecutive columns [32t, 32t+32) of its two rows.  The weights keep the shared
// tiled bank layout, so decode kernels are unaffected.  INT32 accumulation makes the permuted K order
// bitwise-neutral.
//
// A warp owns 16 weight rows (8 gate + 8 up rows for gate/up, 16 consecutive rows for down) and all 64
// tokens of the job; the weights never visit a shared "unpacked" tile.
#pragma once

__host__ __device__ constexpr int fragment_slot(int group) {  // group in [0, 32)
    const int t = group >> 3, j = group & 7;
    return ((j >> 1) << 3) | ((j & 1) << 2) | t;
}


namespace direct {

template<PackedRowEncoding Format> struct Bits { static constexpr int value = static_cast<int>(Format); };

constexpr int kTile = 128;

template<PackedRowEncoding Format, bool Down, int Warps, int Tokens>
struct Config {
    static constexpr int bits = Bits<Format>::value;
    static constexpr int K = Down ? S::intermediate : S::hidden;
    static constexpr int N = Down ? S::hidden : 2 * S::intermediate;
    // Codebook codecs (SIQ4.25, SIQ3.00, SIQ3.50) store one field of quad_bits per 4 weights; SQ4-SQ6 store
    // bits per weight plus a 2-bit state per 4 weights (one state byte per 16); SQ8 stores raw INT8 codes.
    static constexpr bool book = codebook_encoding(Format);
    static constexpr int qb = quad_bits(Format);
    static constexpr bool state = !book && Format != PackedRowEncoding::SQ8;
    static constexpr int row_bytes = kTile / 4 * qb / 8;              // per row per 128-column tile
    // Words a lane reads for its 32 columns (8 fields): from the aligned word holding its first field.
    static constexpr int lane_misalign = qb % 2 ? 3 : qb % 4 ? 2 : 0;   // max over t of (qb * t) & 3
    static constexpr int words = (8 * lane_misalign + 8 * qb + 31) / 32;
    // Shared-memory codebook bytes: SIQ4.25 two pair books (256 + 512 entries), SIQ3 one quad book.
    static constexpr int book_bytes = Format == PackedRowEncoding::SIQ425 ? 1536
        : Format == PackedRowEncoding::SIQ300 ? 1024 : Format == PackedRowEncoding::SIQ350 ? 4096 : 0;
    static constexpr int codes_bytes = 16 * row_bytes;                 // 16 rows
    static constexpr int slab_bytes = codes_bytes + 16 * 8;            // + one state byte per 16 weights
    static constexpr int rows_per_cta = Warps * (Down ? 16 : 8);       // output rows (intermediate columns for gate/up)
    static constexpr int tiles = K / kTile;
    static constexpr int threads = Warps * 32;
    static constexpr int x_bytes = Tokens * kTile;                     // one stage of activations
    static constexpr int w_bytes = Warps * slab_bytes;                 // one stage of weights
    static constexpr int smem_bytes = 2 * (x_bytes + w_bytes) + Tokens * 4;
};

// Decode the two groups (even, odd) held in one 32-bit word of SQ4 codes.
__device__ __forceinline__ void decode_sq4_pair(unsigned word, unsigned nibble, unsigned& even, unsigned& odd) {
    even = packed::packed_group<4, true>(word, nibble & 3);
    odd = packed::packed_group<4, true>(word >> 16, (nibble >> 2) & 3);
}

// Cheaper SQ4 decode of the two groups (even, odd) held in one 32-bit word: byte-spread both groups from one shifted copy.
__device__ __forceinline__ void decode_sq4_pair_fast(unsigned word, unsigned nibble, unsigned& even, unsigned& odd) {
    constexpr unsigned kOffsets = 112u | (113u << 8) | (96u << 16) | (98u << 24);
    const unsigned shifted = word >> 4;
    const unsigned xe = (__byte_perm(word, shifted, 0x5140) & 0x0f0f0f0fu) ^ 0x08080808u;
    const unsigned xo = (__byte_perm(word, shifted, 0x7362) & 0x0f0f0f0fu) ^ 0x08080808u;
    const unsigned se = nibble & 3u, so = (nibble >> 2) & 3u;
    const unsigned offe = __byte_perm(kOffsets, 0, se * 0x1111u), offo = __byte_perm(kOffsets, 0, so * 0x1111u);
    even = (xe * (2u + (se & 2u)) + offe) ^ 0x80808080u;
    odd = (xo * (2u + (so & 2u)) + offo) ^ 0x80808080u;
}

}  // namespace direct
// Persistent direct-decode grouped GEMM (see direct2.cuh for the fragment-order activation layout).
// Each CTA walks a strided list of (job, row-block) items.  While one item computes, the next item's
// job metadata is fetched in stages and its first tile is already in flight, so CTA startup latency is
// hidden; the epilogue is staged through shared memory and written with 16-byte stores.

namespace direct {

template<PackedRowEncoding Format, bool Down, int Warps, int Tokens>
struct PConfig : Config<Format, Down, Warps, Tokens> {
    using Base = Config<Format, Down, Warps, Tokens>;
    static constexpr int row_blocks = (Down ? S::hidden : S::intermediate) / Base::rows_per_cta;
    static constexpr int meta_bytes = 2 * 3 * Tokens * 4 + 16 + Base::book_bytes;   // + claim slot (+ codebooks)
    // On gfx12, jobs of 96 or more tokens keep one pipeline slot when that lets three CTAs share a WGP's 128 KiB
    // of shared memory instead of two: the next tile is staged through registers and published after a barrier, and
    // the epilogue staging area follows the slot (jobs that publish straight from registers need none). Other jobs
    // keep two slots and stage the epilogue in the second.
    static constexpr int epi_parts = 2;                                            // passes of the epilogue
    static constexpr int epi_tiles = (Tokens / 16 + epi_parts - 1) / epi_parts;    // 16-token tiles staged per pass
    static constexpr int slot_bytes = Base::x_bytes + Base::w_bytes;
    static constexpr int epi_bytes_single = Down ? 0 : epi_tiles * 16 * (Base::rows_per_cta + 8) * 2;
    static constexpr int psmem_single = slot_bytes + epi_bytes_single + meta_bytes;
    static constexpr bool single_slot = Tokens >= 96 && 3 * psmem_single <= 128 * 1024;
    static constexpr int epi_bytes = single_slot ? epi_bytes_single : 0;
    static constexpr int psmem = single_slot ? psmem_single : 2 * slot_bytes + meta_bytes;
    static constexpr int stage_pitch = Base::rows_per_cta + 8;               // bf16 elements per staged token row
    static constexpr int stage_bytes = Tokens / 2 * stage_pitch * 2;
    static_assert(stage_bytes <= Base::x_bytes + Base::w_bytes, "epilogue staging must fit in one pipeline slot");
};

template<PackedRowEncoding Format, bool Down, int Warps, int Tokens, int CTAS, bool SlotBacked>
__global__ __launch_bounds__(Warps * 32, CTAS)
void direct_persistent(PackedRows weights, group::GroupedStorage groups, const int* __restrict__ job_meta,
                       PquantA8Workspace activations, B* result, int* __restrict__ work_counter, int rb_first, int rb_count) {
#if SHIFTER_HIP_CUDA_ARCH >= 800
    using Cfg = PConfig<Format, Down, Warps, Tokens>;
    constexpr int K = Cfg::K, N = Cfg::N, bits = Cfg::bits, RB = Cfg::row_blocks;
    constexpr int kThreads = Cfg::threads, NT = Tokens / 8, kXPer = Tokens * 8 / kThreads;
    constexpr bool pair = !Down;
    static_assert(Tokens * 8 % kThreads == 0 && kThreads >= Tokens, "geometry");
    const int thread = threadIdx.x, lane = thread & 31, warp = thread >> 5, g = lane >> 2, t = lane & 3;

    extern __shared__ __align__(16) unsigned char direct_smem[];
    const unsigned smem_base = common::smem_addr(direct_smem);
    constexpr int slot_stride = Cfg::x_bytes + Cfg::w_bytes;     // slot s: [x tile | per-warp weight slabs]
    const unsigned x_smem = smem_base, w_smem = smem_base + Cfg::x_bytes;
    int* meta_smem = reinterpret_cast<int*>(direct_smem + 2 * slot_stride);
    const auto src_of = [&](int buf) { return meta_smem + buf * 3 * Tokens; };
    const auto scl_of = [&](int buf) { return reinterpret_cast<float*>(meta_smem + buf * 3 * Tokens + Tokens); };
    const auto cnt_of = [&](int buf) { return meta_smem + buf * 3 * Tokens + 2 * Tokens; };
    int* claim_smem = meta_smem + 2 * 3 * Tokens;
    [[maybe_unused]] const unsigned short* book0 = reinterpret_cast<const unsigned short*>(claim_smem + 4);
    [[maybe_unused]] const unsigned short* book1 = book0 + 256;
    [[maybe_unused]] const unsigned* quad_book = reinterpret_cast<const unsigned*>(claim_smem + 4);
    if constexpr (Format == PackedRowEncoding::SIQ425) {   // 256 + 512 entries of two int8 weights; visible after the first barrier
        auto* books = reinterpret_cast<unsigned*>(claim_smem + 4);
        for (int i = thread; i < 384; i += kThreads)
            books[i] = i < 128 ? reinterpret_cast<const unsigned*>(weights.first_book)[i]
                               : reinterpret_cast<const unsigned*>(weights.second_book)[i - 128];
    } else if constexpr (Cfg::book) {   // SIQ3: entries of four int8 magnitudes
        auto* books = reinterpret_cast<unsigned*>(claim_smem + 4);
        for (int i = thread; i < Cfg::book_bytes / 4; i += kThreads)
            books[i] = reinterpret_cast<const unsigned*>(weights.first_book)[i];
    }

    const int total = groups.info->jobs * rb_count;
    int item = blockIdx.x;
    if (item >= total) return;
    if (thread == 0) *claim_smem = int(gridDim.x) + atomicAdd(work_counter, 1);   // item after the first one

    // ---- staged metadata fetch for one item (S1..S4); results land in smem buffer `nb` ----
    int p_meta = 0, p_expert = 0, p_token = 0, p_ocount = 0;
    float p_scale = 0.f;
    const auto s1 = [&](int it) { const int job = it / rb_count; p_meta = job_meta[job]; p_expert = groups.job_experts[job]; };
    const auto s2 = [&]() {
        const int first = p_meta >> 8, count = p_meta & 255;
        p_token = 0;
        if (thread < count) p_token = Down ? first + thread : groups.tokens[first + thread];
    };
    const auto s3 = [&](int nb) {
        const int count = p_meta & 255;
        if (thread < count) {
            src_of(nb)[thread] = p_token;
            p_scale = activations.scales[p_token];
            p_ocount = activations.outliers.counts[p_token];
        }
    };
    const auto s4 = [&](int nb) {
        const int count = p_meta & 255;
        if (thread < count) { scl_of(nb)[thread] = p_scale; cnt_of(nb)[thread] = p_ocount; }
    };

    // ---- per-item copy descriptors ----
    struct Desc {
        int x_src[kXPer];            // element offset in the activation matrix; negative = zero-filled
        const std::uint8_t* codes;
        const std::uint8_t* states;
        int code0, code1, state0, state1;   // byte offsets (banks are < 2 GiB)
    };
    unsigned x_dst[kXPer];           // item independent
    #pragma unroll
    for (int n = 0; n < kXPer; ++n) {
        const int c = thread + n * kThreads, token = c >> 3, chunk = c & 7;
        x_dst[n] = x_smem + token * kTile + ((chunk ^ (token & 7)) << 4);
    }
    const auto make_desc = [&](Desc& d, int expert, int rb, int count, int buf) {
        const int* src = src_of(buf);
        #pragma unroll
        for (int n = 0; n < kXPer; ++n) {
            const int c = thread + n * kThreads, token = c >> 3, chunk = c & 7;
            const bool valid = token < count;
            d.x_src[n] = valid ? src[token] * K + chunk * 16 : -1;
        }
        const int row_base = rb * Cfg::rows_per_cta + warp * (Down ? 16 : 8);
        int physical = expert;
        if constexpr (SlotBacked) {
            auto bank = weights;
            physical = resolve_packed_expert(bank, expert);
            d.codes = bank.codes;
            d.states = bank.groups;
        }
        const std::int64_t r0 = std::int64_t(physical) * N + row_base, r1 = pair ? r0 + S::intermediate : r0 + 8;
        const auto tb = [&](std::int64_t row) { return (row & ~std::int64_t(15)) * K + (row & 15) * kTile; };
        const std::int64_t e0 = tb(r0), e1 = tb(r1);
        d.code0 = int(e0 / 32 * Cfg::qb); d.code1 = int(e1 / 32 * Cfg::qb); d.state0 = int(e0 / 16); d.state1 = int(e1 / 16);
    };
    constexpr int tile_code_bytes = 16 * Cfg::row_bytes, tile_state_bytes = 2048 / 16;
    const unsigned w_dst = w_smem + warp * Cfg::slab_bytes;
    const auto issue = [&](const Desc& d, int tile, int slot) {
        const auto* codes = weights.codes;
        const auto* states = weights.groups;
        if constexpr (SlotBacked) {
            codes = d.codes;
            states = d.states;
        }
        #pragma unroll
        for (int n = 0; n < kXPer; ++n) {
            const bool ok = d.x_src[n] >= 0;
            const auto* src = activations.codes + (ok ? d.x_src[n] + tile * kTile : 0);
            shifter_hip_compat::cp_async((x_dst[n] + slot * slot_stride), (src), 16, (ok ? 16 : 0));
        }
        const unsigned slab = w_dst + slot * slot_stride;
        if constexpr (pair) {
            constexpr int chunks = 8 * Cfg::row_bytes / 16;
            #pragma unroll
            for (int i = lane; i < chunks; i += 32) {
                const int o = i * 16;
                shifter_hip_compat::cp_async((slab + o), (codes + (unsigned(d.code0) + tile * tile_code_bytes + o)), 16, 16);
                shifter_hip_compat::cp_async((slab + 8 * Cfg::row_bytes + o), (codes + (unsigned(d.code1) + tile * tile_code_bytes + o)), 16, 16);
            }
            if (!Cfg::state) {}
            else if (lane < 4)
                shifter_hip_compat::cp_async((slab + Cfg::codes_bytes + lane * 16), (states + (unsigned(d.state0) + tile * tile_state_bytes + lane * 16)), 16, 16);
            else if (lane < 8)
                shifter_hip_compat::cp_async((slab + Cfg::codes_bytes + 64 + (lane - 4) * 16), (states + (unsigned(d.state1) + tile * tile_state_bytes + (lane - 4) * 16)), 16, 16);
        } else {
            constexpr int chunks = 16 * Cfg::row_bytes / 16;
            for (int i = lane; i < chunks; i += 32) {
                const int o = i * 16;
                shifter_hip_compat::cp_async((slab + o), (codes + (unsigned(d.code0) + tile * tile_code_bytes + o)), 16, 16);
            }
            if (Cfg::state && lane < 8)
                shifter_hip_compat::cp_async((slab + Cfg::codes_bytes + lane * 16), (states + (unsigned(d.state0) + tile * tile_state_bytes + lane * 16)), 16, 16);
        }
        common::cp_commit();
    };

    // ---- lane constants ----
    const unsigned ld_lane = unsigned(((lane & 7) + ((lane >> 4) << 3)) * kTile);
    const int ld_sel = (lane >> 3) & 1, ld_xor = lane & 7;
    unsigned ld_chunk[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) ld_chunk[s] = unsigned(((2 * s + ld_sel) ^ ld_xor) << 4);
    // SIQ4.25: a lane's 8 fields start at byte 17t of its row; read the five aligned words around them.
    // Codebook codecs: a lane's 8 fields start at bit qb * 8t of its row; read the aligned words around them.
    const unsigned slab_lane_a = unsigned(g * Cfg::row_bytes + ((Cfg::qb * t) & ~3));
    const unsigned slab_lane_b = unsigned((g + 8) * Cfg::row_bytes + ((Cfg::qb * t) & ~3));
    [[maybe_unused]] const int lane_bit = 8 * ((Cfg::qb * t) & 3);
    const unsigned state_lane_a = unsigned(Cfg::codes_bytes + g * 8 + t * 2);
    const unsigned state_lane_b = unsigned(Cfg::codes_bytes + (g + 8) * 8 + t * 2);

    int acc[NT][4];
    const auto compute = [&]<int NP>(int slot) {
        const std::uint8_t* slab = direct_smem + slot * slot_stride + Cfg::x_bytes + warp * Cfg::slab_bytes;
        unsigned wa[Cfg::words], wb[Cfg::words];
        if constexpr (bits == 4) {
            const uint4 va = *reinterpret_cast<const uint4*>(slab + slab_lane_a), vb = *reinterpret_cast<const uint4*>(slab + slab_lane_b);
            wa[0] = va.x; wa[1] = va.y; wa[2] = va.z; wa[3] = va.w;
            wb[0] = vb.x; wb[1] = vb.y; wb[2] = vb.z; wb[3] = vb.w;
        } else {
            #pragma unroll
            for (int i = 0; i < Cfg::words; ++i) {
                wa[i] = reinterpret_cast<const unsigned*>(slab + slab_lane_a)[i];
                wb[i] = reinterpret_cast<const unsigned*>(slab + slab_lane_b)[i];
            }
        }
        if constexpr (Cfg::book && Format != PackedRowEncoding::SIQ425 && Cfg::lane_misalign != 0) {
            // Align this lane's first field to bit 0 once per tile, so every field below sits at a fixed bit.
            #pragma unroll
            for (int i = 0; i < Cfg::words; ++i) {
                wa[i] = __funnelshift_r(wa[i], i + 1 < Cfg::words ? wa[i + 1] : 0u, lane_bit);
                wb[i] = __funnelshift_r(wb[i], i + 1 < Cfg::words ? wb[i + 1] : 0u, lane_bit);
            }
        }
        const unsigned sa = Cfg::state ? *reinterpret_cast<const unsigned short*>(slab + state_lane_a) : 0u;
        const unsigned sb = Cfg::state ? *reinterpret_cast<const unsigned short*>(slab + state_lane_b) : 0u;
        const unsigned x_slot = x_smem + slot * slot_stride + ld_lane;
        unsigned a[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if constexpr (Format == PackedRowEncoding::SIQ425) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * s + h;
                    const int bit = 8 * t + 17 * j, index = bit >> 5;   // index <= 4 (field ends by bit 160)
                    const auto field = [&](const unsigned (&w)[5]) {
                        unsigned lo = w[0], hi = w[1];
                        #pragma unroll
                        for (int i = 1; i < 5; ++i) if (index == i) { lo = w[i]; hi = i + 1 < 5 ? w[i + 1] : 0u; }
                        return __funnelshift_r(lo, hi, bit & 31);
                    };
                    const unsigned fa = field(wa), fb = field(wb);
                    a[2 * h] = unsigned(book0[fa & 255]) | unsigned(book1[(fa >> 8) & 511]) << 16;
                    a[2 * h + 1] = unsigned(book0[fb & 255]) | unsigned(book1[(fb >> 8) & 511]) << 16;
                }
            } else if constexpr (Cfg::book) {   // SIQ3.00 / SIQ3.50: book index, then 4 sign bits
                constexpr int index_bits = magnitude_index_bits(Format);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * s + h;
                    const int bit = Cfg::qb * j, index = bit >> 5;   // the words are lane aligned above
                    const auto field = [&](const unsigned (&w)[Cfg::words]) {
                        unsigned lo = w[0], hi = Cfg::words > 1 ? w[1] : 0u;
                        #pragma unroll
                        for (int i = 1; i < Cfg::words; ++i) if (index == i) { lo = w[i]; hi = i + 1 < Cfg::words ? w[i + 1] : 0u; }
                        return __funnelshift_r(lo, hi, bit & 31);
                    };
                    // Book bytes are magnitudes in [0, 127] (the GGUF adapter rejects others), so per-byte
                    // negation is (0x80 - m) ^ 0x80 without borrows. Sign bit i moves to bit 8i + 7 (the partial
                    // products land on distinct bits), and PRMT's sign mode spreads each byte's top bit into a
                    // byte mask.
                    const auto decode = [&](unsigned f) {
                        const unsigned magnitudes = quad_book[f & ((1u << index_bits) - 1)];
                        unsigned mask;
                        ((mask) = shifter_byte_signs((((f >> index_bits) & 15u) * 0x10204080u)));
                        const unsigned negated = (0x80808080u - magnitudes) ^ 0x80808080u;
                        return (magnitudes & ~mask) | (negated & mask);
                    };
                    a[2 * h] = decode(field(wa));
                    a[2 * h + 1] = decode(field(wb));
                }
            } else if constexpr (bits == 4) {
                decode_sq4_pair_fast(wa[s], (sa >> (4 * s)) & 15u, a[0], a[2]);
                decode_sq4_pair_fast(wb[s], (sb >> (4 * s)) & 15u, a[1], a[3]);
            } else if constexpr (Format == PackedRowEncoding::SQ8) {
                a[0] = wa[2 * s]; a[1] = wb[2 * s]; a[2] = wa[2 * s + 1]; a[3] = wb[2 * s + 1];
            } else {   // SQ5, SQ6: bits per weight, a 2-bit state per 4 weights
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * s + h, bit = 4 * bits * j, index = bit >> 5;
                    const unsigned da = __funnelshift_r(wa[index], index + 1 < Cfg::words ? wa[index + 1] : 0u, bit & 31);
                    const unsigned db = __funnelshift_r(wb[index], index + 1 < Cfg::words ? wb[index + 1] : 0u, bit & 31);
                    a[2 * h] = packed::packed_group_spread<bits>(da, (sa >> (2 * j)) & 3);
                    a[2 * h + 1] = packed::packed_group_spread<bits>(db, (sb >> (2 * j)) & 3);
                }
            }
            unsigned b[2][4];
            common::ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], x_slot + ld_chunk[s]);
            #pragma unroll
            for (int p = 0; p < NP; ++p) {
                if (p + 1 < NP)
                    common::ldmatrix_x4(b[(p + 1) & 1][0], b[(p + 1) & 1][1], b[(p + 1) & 1][2], b[(p + 1) & 1][3],
                                        x_slot + unsigned(16 * (p + 1) * kTile) + ld_chunk[s]);
                common::mma_s8(acc[2 * p][0], acc[2 * p][1], acc[2 * p][2], acc[2 * p][3], a[0], a[1], a[2], a[3], b[p & 1][0], b[p & 1][1]);
                common::mma_s8(acc[2 * p + 1][0], acc[2 * p + 1][1], acc[2 * p + 1][2], acc[2 * p + 1][3], a[0], a[1], a[2], a[3], b[p & 1][2], b[p & 1][3]);
            }
        }
    };

    // ---- first item: synchronous metadata ----
    int buf = 0;
    int cur_expert, cur_first, cur_count;
    s1(item); s2(); s3(0); s4(0);
    cur_expert = p_expert; cur_first = p_meta >> 8; cur_count = p_meta & 255;
    __syncthreads();
    Desc desc;
    make_desc(desc, cur_expert, rb_first + item % rb_count, cur_count, 0);
    issue(desc, 0, 0);

    constexpr int NPfull = NT / 2;
    for (;;) {
        const int rb = rb_first + item % rb_count;
        // Dynamic scheduling: the id of the next item was claimed one item ago; claim the one after it now
        // (thread 0 only) and publish it after the main loop, so the atomic's latency is never exposed.
        int claimed = 0;
        int next_item = 0; bool next_valid = false;
        #pragma unroll
        for (int n = 0; n < NT; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0; }
        // MMA only the 16-token pairs that hold tokens of this job (a 64-token job on a 96-token tile skips a third).
        const int pairs = min(NPfull, (cur_count + 15) / 16);
        const int nb = buf ^ 1;
        int nxt_expert = 0, nxt_count = 0;
        for (int tile = 0; tile < Cfg::tiles; ++tile) {
            const int slot = tile & 1;
            common::cp_wait<0>();
            __syncthreads();
            if (tile == 0) {
                next_item = *claim_smem;
                next_valid = next_item < total;
                if (thread == 0 && next_valid) claimed = int(gridDim.x) + atomicAdd(work_counter, 1);
            }
            if (tile + 1 < Cfg::tiles) issue(desc, tile + 1, slot ^ 1);
            else if (next_valid) {
                nxt_expert = p_expert; nxt_count = p_meta & 255;
                make_desc(desc, nxt_expert, rb_first + next_item % rb_count, nxt_count, nb);
                issue(desc, 0, slot ^ 1);
            }
            [&]<int... P>(std::integer_sequence<int, P...>) {
                ((pairs == P + 1 ? (compute.template operator()<P + 1>(slot), 0) : 0), ...);
            }(std::make_integer_sequence<int, NPfull>{});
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
        if constexpr (SlotBacked) physical = resolve_packed_expert(epilogue_bank, cur_expert);
        const auto first_row = std::int64_t(physical) * N + row_base + g;
        const auto* scales = static_cast<const B*>(epilogue_bank.scales);
        const std::int64_t wrow[2] = {first_row, first_row + (pair ? S::intermediate : 8)};
        const float gain[2] = {__bfloat162float(scales[wrow[0]]), __bfloat162float(scales[wrow[1]])};
        // ---- epilogue: stage bf16 tile in the (now idle) slot-1 region, store 16-byte vectors ----
        const int* tsrc = src_of(buf);
        const float* tscl = scl_of(buf);
        const int* tcnt = cnt_of(buf);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            __syncthreads();
            auto* st = reinterpret_cast<B*>(direct_smem + slot_stride);   // slot 1 (idle after the last tile)
            #pragma unroll
            for (int nn = 0; nn < NT / 2; ++nn) {
                const int n = h * (NT / 2) + nn;
                if (8 * n >= cur_count) break;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int token = 8 * n + 2 * t + j;
                    if (token >= cur_count) continue;
                    const float scale = tscl[token];
                    float sums[2] = {float(acc[n][j]) * scale, float(acc[n][2 + j]) * scale};
                    const int oc = tcnt[token];
                    if (oc > 0) {
                        const int index = tsrc[token];
                        for (int i = 0; i < oc; ++i) {
                            const int at = index * 32 + i;
                            const int column = activations.outliers.columns[at];
                            const float value = activations.outliers.values[at];
                            #pragma unroll
                            for (int m = 0; m < 2; ++m) {
                                const int code = packed::packed_code<Format>(epilogue_bank, wrow[m], column, K);
                                sums[m] = fmaf(float(code), value, sums[m]);
                            }
                        }
                    }
                    B values[2];
                    #pragma unroll
                    for (int m = 0; m < 2; ++m) values[m] = __float2bfloat16_rn(sums[m] * gain[m]);
                    const int lt = token - h * (Tokens / 2);
                    if constexpr (pair) {
                        const float gt = __bfloat162float(values[0]);
                        const B silu = __float2bfloat16_rn(gt / (1.f + expf(-gt)));
                        st[lt * Cfg::stage_pitch + warp * 8 + g] =
                            __float2bfloat16_rn(__bfloat162float(silu) * __bfloat162float(values[1]));
                    } else {
                        st[lt * Cfg::stage_pitch + warp * 16 + g] = values[0];
                        st[lt * Cfg::stage_pitch + warp * 16 + g + 8] = values[1];
                    }
                }
            }
            __syncthreads();
            constexpr int chunks_per_token = Cfg::rows_per_cta * 2 / 16;
            constexpr int out_n = Down ? N : S::intermediate;
            for (int c = thread; c < (Tokens / 2) * chunks_per_token; c += kThreads) {
                const int lt = c / chunks_per_token, ch = c % chunks_per_token;
                const int token = h * (Tokens / 2) + lt;
                if (token < cur_count) {
                    const uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(st) + lt * Cfg::stage_pitch * 2 + ch * 16);
                    *reinterpret_cast<uint4*>(result + std::int64_t(cur_first + token) * out_n + rb * Cfg::rows_per_cta + ch * 8) = v;
                }
            }
        }

        if (!next_valid) break;
        item = next_item; buf = nb;
        cur_expert = nxt_expert; cur_count = nxt_count; cur_first = p_meta >> 8;
    }
#endif
}

}  // namespace direct
