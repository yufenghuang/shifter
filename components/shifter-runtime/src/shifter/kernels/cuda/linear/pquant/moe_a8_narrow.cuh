// Verification-window MoE on INT8 tensor cores: one to 32 tokens, width 2048, intermediate 512,
// eight routed experts and one shared expert per token.
//
// Activations use the A8 prefill quantizer: the signed H512 rotation, one INT8 scale per input
// column, and values past the dynamic RMS threshold kept exactly in FP32. Every expert the window
// routes to is one job: the tokens that share it are the job's MMA columns, so its weights are read
// and decoded once per window. Lane quad t decodes the 32 consecutive columns [32t, 32t + 32) of
// each 128-column tile straight into m16n8k32 fragments; the activations of the same columns are read
// in natural order. Activations take coherent loads: under programmatic launch a kernel starts while
// its predecessor still writes them, at addresses an earlier layer's scratch also used. Only weights
// take the read-only path. INT32 accumulation makes the K order bitwise-neutral, and the FP32
// epilogues keep the A16 path's BF16 rounding (SwiGLU, then each route's weighted output summed in
// path order).
//
// W counts 64-bit words of routes: 1 serves up to eight tokens, 4 up to 32. A job of
// more columns than one MMA pass holds takes further passes over the fragments it already decoded.
//
// Windows of one token stay on the A16 kernels, which are faster there (no weights to share).
//
// Included from materialize.cu (needs round_bf16, PquantA8Workspace, group::, pdl::, packed::).
#pragma once

namespace moe_a8n {

constexpr int kWidth = 2048, kIntermediate = 512, kTile = 128;
constexpr int kWideTokens = 32;

// A global load issued where it is written: the compiler sinks an ordinary one to its first use, behind other stalls.
__device__ __forceinline__ uint4 request(const uint4* from) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(from));
    return v;
}
__device__ __forceinline__ float request(const float* from) { float v; asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(from)); return v; }
__device__ __forceinline__ int request(const int* from) { int v; asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(from)); return v; }

// One lane's codes of 32 consecutive weights of one row, read from the aligned word holding the first.
template<PackedRowEncoding E>
struct LaneCodes {
    static constexpr bool book = codebook_encoding(E);
    static constexpr int qb = quad_bits(E);   // bits per 4 weights = bytes per 32 weights
    static constexpr int misalign = qb % 2 ? 3 : qb % 4 ? 2 : 0;
    static constexpr int words = (8 * misalign + 8 * qb + 31) / 32;
    static constexpr bool state = grouped_encoding(E);
    unsigned w[words];
    unsigned states;   // SQ4-SQ6: a 2-bit state per 4 weights
    int shift;         // codebook codecs: bit offset of the first field in w[0]
};

// Every word a LaneCodes load read, combined (what a wait after those loads depends on).
template<PackedRowEncoding E>
__device__ __forceinline__ unsigned loaded_words(const LaneCodes<E>& c) {
    unsigned loaded = c.states;
    #pragma unroll
    for (int i = 0; i < LaneCodes<E>::words; ++i) loaded ^= c.w[i];
    return loaded;
}

// Shared-memory codebook words: SIQ4.25 two pair books (256 + 512 entries of two INT8), SIQ3 one
// book of four INT8 magnitudes (256 or 1,024 entries).
template<PackedRowEncoding E>
constexpr int book_words = E == PackedRowEncoding::SIQ425 ? 384
    : E == PackedRowEncoding::SIQ300 ? 256 : E == PackedRowEncoding::SIQ350 ? 1024 : 1;

template<PackedRowEncoding E>
__device__ __forceinline__ void stage_book(const PackedRows& bank, unsigned* book) {
    if constexpr (E == PackedRowEncoding::SIQ425) {
        for (int i = threadIdx.x; i < 384; i += blockDim.x)
            book[i] = i < 128 ? reinterpret_cast<const unsigned*>(bank.first_book)[i]
                              : reinterpret_cast<const unsigned*>(bank.second_book)[i - 128];
    } else if constexpr (codebook_encoding(E)) {
        for (int i = threadIdx.x; i < book_words<E>; i += blockDim.x)
            book[i] = reinterpret_cast<const unsigned*>(bank.first_book)[i];
    }
}

template<PackedRowEncoding E>
__device__ __forceinline__ void load_codes(const PackedRows& bank, std::int64_t row, int col, int width,
                                           LaneCodes<E>& c) {
    using L = LaneCodes<E>;
    const std::int64_t element = packed::tile_element(bank, row, col, width);
    const std::int64_t byte = element / 32 * L::qb;
    const auto* base = bank.codes + (byte & ~std::int64_t(3));
    if constexpr (E == PackedRowEncoding::SQ4 || E == PackedRowEncoding::SQ8) {
        #pragma unroll
        for (int i = 0; i < L::words / 4; ++i) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(base) + i);
            c.w[4 * i] = v.x; c.w[4 * i + 1] = v.y; c.w[4 * i + 2] = v.z; c.w[4 * i + 3] = v.w;
        }
    } else if constexpr (E == PackedRowEncoding::SQ6) {
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(base) + i);
            c.w[2 * i] = v.x; c.w[2 * i + 1] = v.y;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < L::words; ++i) c.w[i] = __ldg(reinterpret_cast<const unsigned*>(base) + i);
    }
    c.shift = L::misalign ? 8 * int(byte & 3) : 0;
    if constexpr (L::state) c.states = __ldg(reinterpret_cast<const unsigned short*>(bank.groups + element / 16));
    else c.states = 0;
}
// SQ4: both groups of one 32-bit word, byte-spread from one shifted copy.
__device__ __forceinline__ void decode_sq4_pair(unsigned word, unsigned nibble, unsigned& even, unsigned& odd) {
    constexpr unsigned kOffsets = 112u | (113u << 8) | (96u << 16) | (98u << 24);
    const unsigned shifted = word >> 4;
    const unsigned xe = (__byte_perm(word, shifted, 0x5140) & 0x0f0f0f0fu) ^ 0x08080808u;
    const unsigned xo = (__byte_perm(word, shifted, 0x7362) & 0x0f0f0f0fu) ^ 0x08080808u;
    const unsigned se = nibble & 3u, so = (nibble >> 2) & 3u;
    const unsigned offe = __byte_perm(kOffsets, 0, se * 0x1111u), offo = __byte_perm(kOffsets, 0, so * 0x1111u);
    even = (xe * (2u + (se & 2u)) + offe) ^ 0x80808080u;
    odd = (xo * (2u + (so & 2u)) + offo) ^ 0x80808080u;
}

// Columns 8s..8s+3 (lo) and 8s+4..8s+7 (hi) of a lane's 32, as four signed INT8 codes each.
template<PackedRowEncoding E>
__device__ __forceinline__ void decode_step(const LaneCodes<E>& c, int s, const unsigned* book,
                                            unsigned& lo, unsigned& hi) {
    using L = LaneCodes<E>;
    if constexpr (E == PackedRowEncoding::SQ4) {
        decode_sq4_pair(c.w[s], (c.states >> (4 * s)) & 15u, lo, hi);
    } else if constexpr (E == PackedRowEncoding::SQ8) {
        lo = c.w[2 * s];
        hi = c.w[2 * s + 1];
    } else {
        unsigned out[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int j = 2 * s + h;
            if constexpr (E == PackedRowEncoding::SQ5 || E == PackedRowEncoding::SQ6) {
                constexpr int bits = static_cast<int>(E);
                const int bit = 4 * bits * j, index = bit >> 5;
                const unsigned field = __funnelshift_r(c.w[index], index + 1 < L::words ? c.w[index + 1] : 0u, bit & 31);
                out[h] = packed::packed_group_spread<bits>(field, (c.states >> (2 * j)) & 3);
            } else {
                // The first field may start up to 24 bits into w[0]: a field crosses one more word at most.
                const int first = L::qb * j, index = first >> 5, total = (first & 31) + c.shift;
                unsigned low = c.w[index], high = index + 1 < L::words ? c.w[index + 1] : 0u;
                if ((first & 31) + 8 * L::misalign >= 32) {
                    const unsigned next = index + 2 < L::words ? c.w[index + 2] : 0u;
                    const bool up = total >= 32;
                    low = up ? high : low;
                    high = up ? next : high;
                }
                const unsigned field = __funnelshift_r(low, high, total & 31);
                if constexpr (E == PackedRowEncoding::SIQ425) {
                    const auto* pairs = reinterpret_cast<const unsigned short*>(book);
                    out[h] = unsigned(pairs[field & 255]) | unsigned(pairs[256 + ((field >> 8) & 511)]) << 16;
                } else {
                    constexpr int index_bits = magnitude_index_bits(E);
                    const unsigned magnitudes = book[field & ((1u << index_bits) - 1)];
                    // Magnitudes are in [1, 127]: ~m + 1 negates a byte without a carry.
                    const unsigned ones = (((field >> index_bits) & 15u) * 0x00204081u) & 0x01010101u;
                    out[h] = (magnitudes ^ (ones * 255u)) + ones;
                }
            }
        }
        lo = out[0];
        hi = out[1];
    }
}

// Held codes are decoded again in every pass over a window's columns. The compiler would move the decoding out of that loop and
// keep every decoded value, more than the registers hold: a window of 16 rows then took three times as long.
template<class Codes>
__device__ __forceinline__ void decode_each_pass(Codes& codes) {
    #pragma unroll
    for (auto& word : codes.w) asm volatile("" : "+r"(word));
    if constexpr (requires { codes.states; }) asm volatile("" : "+r"(codes.states));
}
template<PackedRowEncoding E>
constexpr bool kDecodeEachPass = E == PackedRowEncoding::SQ5 || E == PackedRowEncoding::SQ6;

// The routes (bit i: token i / 8, path i % 8) of one job.
template<int W>
struct Routes {
    unsigned long long word[W];
    __device__ __forceinline__ int count() const {
        int n = 0;
        #pragma unroll
        for (int i = 0; i < W; ++i) n += __popcll(word[i]);
        return n;
    }
    __device__ __forceinline__ int nth(int n) const {
        int w = 0;
        for (; w + 1 < W; ++w) {
            const int here = __popcll(word[w]);
            if (n < here) break;
            n -= here;
        }
        unsigned long long mask = word[w];
        for (int i = 0; i < n; ++i) mask &= mask - 1;
        return 64 * w + __ffsll(static_cast<long long>(mask)) - 1;
    }
    // The first route.
    __device__ __forceinline__ int first() const {
        #pragma unroll
        for (int i = 0; i + 1 < W; ++i)
            if (word[i]) return 64 * i + __ffsll(static_cast<long long>(word[i])) - 1;
        return 64 * (W - 1) + __ffsll(static_cast<long long>(word[W - 1])) - 1;
    }
};

// Each lane holds the experts of routes lane, lane + 32, ...
template<int W>
__device__ __forceinline__ Routes<W> route_mask(const int (&held)[2 * W], int expert) {
    Routes<W> routes;
    #pragma unroll
    for (int i = 0; i < W; ++i)
        routes.word[i] = __ballot_sync(0xffffffffu, held[2 * i] == expert) |
            static_cast<unsigned long long>(__ballot_sync(0xffffffffu, held[2 * i + 1] == expert)) << 32;
    return routes;
}

// A job's n-th column: the token and its path (8 for the shared expert).
template<int W>
struct Job {
    Routes<W> routes;
    bool shared;
    int count;
    __device__ __forceinline__ void member(int n, int& token, int& path) const {
        if (shared) { token = n; path = 8; return; }
        const int route = routes.nth(n);
        token = route >> 3;
        path = route & 7;
    }
};

__device__ __forceinline__ float protected_dot(PquantA8Workspace x, int assignment, int count, float sum,
                                               auto&& code) {
    for (int i = 0; i < count; ++i) {
        const int at = assignment * 32 + i;
        sum = fmaf(float(code(x.outliers.columns[at])), x.outliers.values[at], sum);
    }
    return sum;
}

__host__ __device__ inline __nv_bfloat16* shared_values(const PquantA8Workspace& x, int assignments) { return moe_shared_values(x, assignments); }

template<PackedA16Preparation Mode>
__global__ __launch_bounds__(256) void prepare_gate(const __nv_bfloat16* input, const std::int8_t* routed_signs,
                                                    const std::int8_t* shared_signs, PquantA8Workspace output,
                                                    int columns, bool shared_float) {
    if constexpr (Mode != PackedA16Preparation::Serial) {
        if (!threadIdx.x) pdl::trigger_dependents();
    }
    if constexpr (Mode == PackedA16Preparation::Dependent) pdl::wait_for_dependencies();
    __shared__ float rotation[kWidth];
    __shared__ group::ChannelQuantShared scratch;
    prepare_moe_gate_column<kWidth>(input, {routed_signs, shared_signs, output, columns, shared_float}, blockIdx.x, blockIdx.y, rotation, scratch);
    // The gate/up projection also reads router outputs. Finish after the router publishes them.
    if constexpr (Mode == PackedA16Preparation::Independent) pdl::wait_for_dependencies();
}

// Gate/up can hand its values to the preparation one by one: a value is stored as a word that is never 0, over zeros.
__device__ __forceinline__ unsigned short handed(__nv_bfloat16 v) {
    const unsigned short raw = __bfloat16_as_ushort(v);
    return (raw == 0x7fffu ? 0x7ffeu : raw) ^ 0x7fffu;      // one NaN stands for another
}
__device__ __forceinline__ __nv_bfloat16 received(unsigned short word) { return __ushort_as_bfloat16(word ^ 0x7fffu); }
__device__ __forceinline__ void put(__nv_bfloat16* to, __nv_bfloat16 v, bool hand) { *to = hand ? __ushort_as_bfloat16(handed(v)) : v; }

// One warp per (token, path) slot of the activated values. With `hand` it takes each value as soon as it is there.
template<bool Dependent>
__global__ __launch_bounds__(128) void prepare_down(const __nv_bfloat16* activated, const std::int8_t* routed_signs,
                                                    const std::int8_t* shared_signs, PquantA8Workspace output,
                                                    int slots, bool shared_float, bool hand) {
    const int slot = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    const auto* signs = slot % 9 == 8 ? shared_signs : routed_signs;
    // The signs do not come from the producer and are a DRAM read by now: they load before the wait.
    std::int8_t sign[kIntermediate / 32];
    unsigned loaded = 0;
    if (slot < slots && signs) {
        #pragma unroll
        for (int i = 0; i < kIntermediate / 32; ++i) {
            sign[i] = signs[i * 32 + lane];
            loaded ^= unsigned(sign[i]);
        }
    }
    if constexpr (Dependent) {
        if (!threadIdx.x) pdl::trigger_dependents();
        if (!hand) pdl::wait_for_dependencies_after(loaded, slots);
    }
    // Every block ends behind the kernel before it, whatever it took early: the kernel behind this one waits for this one alone.
    const auto leave = [&] { if (Dependent && hand) pdl::wait_for_dependencies(); };
    if (slot >= slots) return leave();
    const auto* x = activated + std::int64_t(slot) * kIntermediate;
    float values[kIntermediate / 32];
    if (Dependent && hand) {
        unsigned short word[kIntermediate / 32];
        constexpr int kTries = 1024;             // then the kernel before is waited for as usual, and every value is there
        for (int n = 0;; ++n) {
            bool all = true;
            #pragma unroll
            for (int i = 0; i < kIntermediate / 32; ++i) {
                asm volatile("ld.relaxed.gpu.global.u16 %0, [%1];" : "=h"(word[i]) : "l"(x + i * 32 + lane));
                all = all && word[i];
            }
            if (n > kTries || __all_sync(0xffffffffu, all)) break;
            if (n == kTries) pdl::wait_for_dependencies();
        }
        #pragma unroll
        for (int i = 0; i < kIntermediate / 32; ++i) values[i] = __bfloat162float(received(word[i]));
    } else {
        #pragma unroll
        for (int i = 0; i < kIntermediate / 32; ++i) values[i] = __bfloat162float(x[i * 32 + lane]);
    }
    if (signs) {
        #pragma unroll
        for (int i = 0; i < kIntermediate / 32; ++i) values[i] *= static_cast<float>(sign[i]);
        detail::h512_warp<kIntermediate>(values);
    }
    if (shared_float && slot % 9 == 8) {
        auto* to = shared_values(output, slots) + std::int64_t(slot / 9) * kIntermediate;
        #pragma unroll
        for (int i = 0; i < kIntermediate / 32; ++i) to[i * 32 + lane] = __float2bfloat16_rn(values[i]);
        return leave();
    }
    group::channel_quantize_warp<kIntermediate>(values, output, slot);
    leave();
}

__device__ __forceinline__ __nv_bfloat16 swiglu(float gate, float up) {
    const float a = round_bf16(gate);
    return __float2bfloat16_rn(round_bf16(a * (1.f / (1.f + expf(-a)))) * round_bf16(up));
}

// Gate/up of one job for 8 intermediate rows: fragment rows 0-7 are gate rows, 8-15 the matching up
// rows, so each lane holds both halves of its SwiGLU products. Warps split K four ways, so every CTA
// has its whole share of weights in flight at once.
template<PackedRowEncoding E, int W>
__device__ __forceinline__ void gate_up_job(const PackedRows& gate, const PackedRows& up, std::int64_t gate_row,
                                            std::int64_t up_row, const Job<W>& job, PquantA8Workspace x,
                                            int assignment_base, int block, const unsigned* book,
                                            int4* partial, __nv_bfloat16* activated, bool hand) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int k0 = warp * (kWidth / 4);
    LaneCodes<E> a[4], b[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = k0 + j * kTile + 32 * t;
        load_codes(gate, gate_row, col, kWidth, a[j]);
        load_codes(up, up_row, col, kWidth, b[j]);
    }
    const float gate_scale = __bfloat162float(static_cast<const __nv_bfloat16*>(gate.scales)[gate_row]);
    const float up_scale = __bfloat162float(static_cast<const __nv_bfloat16*>(up.scales)[up_row]);
    #pragma unroll 1
    for (int base = 0; base < (W == 1 ? 1 : job.count); base += 8) {
        if constexpr (W > 1 && kDecodeEachPass<E>) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) { decode_each_pass(a[j]); decode_each_pass(b[j]); }
        }
        uint4 xv[4][2] = {};
        if (base + g < job.count) {
            int token, path;
            job.member(base + g, token, path);
            const auto* row = reinterpret_cast<const uint4*>(x.codes + std::int64_t(assignment_base + token) * kWidth + k0 + 32 * t);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                xv[j][0] = row[j * (kTile / 16)];
                xv[j][1] = row[j * (kTile / 16) + 1];
            }
        }
        // Epilogue operands load with the weights.
        int tokens[2], paths[2];
        float scales[2] = {};
        int protected_count[2] = {};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            tokens[h] = paths[h] = 0;
            if (base + 2 * t + h < job.count) {
                job.member(base + 2 * t + h, tokens[h], paths[h]);
                scales[h] = x.scales[assignment_base + tokens[h]];
                protected_count[h] = x.outliers.counts[assignment_base + tokens[h]];
            }
        }
        int acc[4] = {};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned words[8] = {xv[j][0].x, xv[j][0].y, xv[j][0].z, xv[j][0].w,
                                       xv[j][1].x, xv[j][1].y, xv[j][1].z, xv[j][1].w};
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                unsigned glo, ghi, ulo, uhi;
                decode_step(a[j], s, book, glo, ghi);
                decode_step(b[j], s, book, ulo, uhi);
                common::mma_s8(acc[0], acc[1], acc[2], acc[3], glo, ulo, ghi, uhi, words[2 * s], words[2 * s + 1]);
            }
        }
        if (warp) partial[(warp - 1) * 32 + lane] = make_int4(acc[0], acc[1], acc[2], acc[3]);
        __syncthreads();
        if (!warp) {
            #pragma unroll
            for (int w = 0; w < 3; ++w) {
                const int4 p = partial[w * 32 + lane];
                acc[0] += p.x; acc[1] += p.y; acc[2] += p.z; acc[3] += p.w;
            }
        }
        // The next pass writes the partial sums again.
        if constexpr (W > 1) __syncthreads();
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (warp || base + 2 * t + h >= job.count) continue;
            const int token = tokens[h], path = paths[h], assignment = assignment_base + token;
            const float scale = scales[h];
            const float gate_value = protected_dot(x, assignment, protected_count[h], float(acc[h]) * scale,
                [&](int col) { return packed::packed_code<E>(gate, gate_row, col, kWidth); }) * gate_scale;
            const float up_value = protected_dot(x, assignment, protected_count[h], float(acc[2 + h]) * scale,
                [&](int col) { return packed::packed_code<E>(up, up_row, col, kWidth); }) * up_scale;
            put(activated + (std::int64_t(token) * 9 + path) * kIntermediate + block * 8 + g, swiglu(gate_value, up_value), hand);
        }
    }
}

// gate_up_job for an SQ9 or BF16 shared expert: the same rows, warps and columns on BF16 operands.
template<PackedRowEncoding E>
__device__ __forceinline__ void gate_up_float(const PackedRows& gate, const PackedRows& up, int block, const __nv_bfloat16* x,
                                            int columns, float4* partial, __nv_bfloat16* activated, bool hand) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int k0 = warp * (kWidth / 4) + 32 * t, row = block * 8 + g;
    // SQ9 codes stay in registers for every pass. BF16 rows would spill: each pass reads them again.
    constexpr bool Held = E == PackedRowEncoding::SQ9;
    float_rows::Codes<E> a[Held ? 4 : 1], b[Held ? 4 : 1];
    const auto load = [&](int to, int j) {
        const auto at = row * float_rows::bytes<E>(kWidth) + float_rows::bytes<E>(k0) + j * float_rows::bytes<E>(kTile);
        a[to].load(gate.codes + at);
        b[to].load(up.codes + at);
    };
    if constexpr (Held) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) load(j, j);
    }
    const float gate_scale = float_rows::scale(gate.scales, row), up_scale = float_rows::scale(up.scales, row);
    #pragma unroll 1
    for (int base = 0; base < columns; base += 8) {
        if constexpr (Held) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) { decode_each_pass(a[j]); decode_each_pass(b[j]); }
        }
        float acc[4] = {};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float_rows::Values values;
            if (base + g < columns) values.load(x + std::int64_t(base + g) * kWidth + k0 + j * kTile);
            else values.clear();
            if constexpr (!Held) load(0, j);
            float_rows::multiply(acc, a[Held ? j : 0], b[Held ? j : 0], values);
        }
        if (warp) partial[(warp - 1) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        __syncthreads();
        if (!warp) {
            #pragma unroll
            for (int w = 0; w < 3; ++w) {
                const float4 p = partial[w * 32 + lane];
                acc[0] += p.x; acc[1] += p.y; acc[2] += p.z; acc[3] += p.w;
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int token = base + 2 * t + h;
                if (token < columns)
                    put(activated + (std::int64_t(token) * 9 + 8) * kIntermediate + row,
                        swiglu(acc[h] * gate_scale, acc[2 + h] * up_scale), hand);
            }
        }
        __syncthreads();   // the next pass writes the partial sums again
    }
}

// Grid: (8 * columns + 1 slots, intermediate / 8). A routed slot runs when it is its expert's first
// route in the window; the last slot is the shared expert.
__device__ __forceinline__ int local_expert(const int* experts, const unsigned* worker_routes, int route, int routes) {
    if (route >= routes || (worker_routes && (worker_routes[route / 8] & (1u << (route % 8))))) return -1;
    return experts[route];
}

template<PackedRowEncoding Routed, PackedRowEncoding Shared, bool Dependent, int W>
__global__ __launch_bounds__(128, 3) void gate_up(PackedMoeDecodeWeights weights, PquantA8Workspace x,
                                               const int* experts, int columns, __nv_bfloat16* activated,
                                               const unsigned* worker_routes, bool hand) {
    __shared__ unsigned book[book_words<Routed>];
    __shared__ int4 partial[3 * 32];
    // The lookup table is static: it is in place before the producer ends.
    if constexpr (codebook_encoding(Routed)) {
        if (int(blockIdx.x) != 8 * columns) stage_book<Routed>(weights.routed_gate_up, book);
        __syncthreads();
    }
    if constexpr (Dependent) {
        // The trigger stays behind the wait. The card keeps five and more waiting kernels of a chain at once, so a kernel that
        // triggers first says nothing about the ones before it. Here the preparation starts once every block has waited: all
        // earlier kernels have ended, and the words it polls (`hand`) are the zeros the last route sum wrote.
        pdl::wait_for_dependencies();
        if (!threadIdx.x) pdl::trigger_dependents();
    }
    const int lane = threadIdx.x & 31, g = lane >> 2;
    const int routes = 8 * columns, slot = blockIdx.x, block = blockIdx.y;
    if (slot == routes) {
        if constexpr (float_encoding(Shared)) {
            gate_up_float<Shared>(weights.shared_gate, weights.shared_up, block, shared_values(x, 2 * columns), columns,
                        reinterpret_cast<float4*>(partial), activated, hand);
        } else {
            const Job<W> job{{}, true, columns};
            gate_up_job<Shared>(weights.shared_gate, weights.shared_up, block * 8 + g, block * 8 + g, job, x,
                                columns, block, nullptr, partial, activated, hand);
        }
        return;
    }
    const int expert = local_expert(experts, worker_routes, slot, routes);
    if (expert < 0) {
        const int token = slot / 8, path = slot % 8;
        if (threadIdx.x < 8)
            put(activated + (token * 9 + path) * kIntermediate + block * 8 + threadIdx.x, __float2bfloat16_rn(0.f), hand);
        return;
    }
    int held[2 * W];
    #pragma unroll
    for (int i = 0; i < 2 * W; ++i) held[i] = local_expert(experts, worker_routes, lane + 32 * i, routes);
    const auto mask = route_mask<W>(held, expert);
    // An earlier token's job covers this expert. A token routes to an expert once.
    if ((mask.first() >> 3) < (slot >> 3)) return;
    if constexpr (codebook_encoding(Routed)) {
    }
    const Job<W> job{mask, false, mask.count()};
    auto bank = weights.routed_gate_up;
    const std::int64_t gate_row = std::int64_t(resolve_packed_expert(bank, expert)) * 2 * kIntermediate + block * 8 + g;
    gate_up_job<Routed>(bank, bank, gate_row, gate_row + kIntermediate, job, x,
                        0, block, book, partial, activated, hand);
}

// Down projection of one job for 8 output rows. Fragment rows 0-7 take K tiles 0-1 of rows r..r+7,
// rows 8-15 tiles 2-3 of the same rows; MMA columns 0-3 carry four job columns' activations for
// tiles 0-1 and columns 4-7 the same four for tiles 2-3. The useful accumulators (rows 0-7 x columns
// 0-3, rows 8-15 x columns 4-7) are the two K halves of one dot. Jobs of five or more columns take a
// second pass with the same weight fragments, and wide windows repeat that for every eight columns.
// `emit(token, path, g, value)` takes each route's weighted output.
template<PackedRowEncoding E, int W, class Emit>
__device__ __forceinline__ void down_job(const PackedRows& bank, std::int64_t row, const Job<W>& job,
                                         PquantA8Workspace x, const float* coefficients,
                                         const float* shared_coefficient, const unsigned* book, bool wait,
                                         Emit&& emit) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    LaneCodes<E> c[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) load_codes(bank, row, j * kTile + 32 * t, kIntermediate, c[j]);
    const __nv_bfloat16 stored_scale = static_cast<const __nv_bfloat16*>(bank.scales)[row];
    if (wait) {
        unsigned loaded = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) loaded ^= loaded_words(c[j]);
        pdl::wait_for_dependencies_after(loaded, job.count);
    }
    #pragma unroll 1
    for (int base = 0; base < (W == 1 ? 1 : job.count); base += 8) {
        const bool second = job.count - base > 4;
        const int last = job.count - 1;
        uint4 xv[2][2][2] = {};   // [pass][tile][half]
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int n = base + 4 * q + (g & 3);
            if (q == 0 || second) {      // past the last column: that column again, not read
                int token, path;
                job.member(min(n, last), token, path);
                const auto* source = reinterpret_cast<const uint4*>(
                    x.codes + (std::int64_t(token) * 9 + path) * kIntermediate + (g >> 2) * 2 * kTile + 32 * t);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    xv[q][j][0] = request(source + j * (kTile / 16));
                    xv[q][j][1] = request(source + j * (kTile / 16) + 1);
                }
            }
        }
        // Epilogue operands (lanes t < 2 own the outputs) load with the activations.
        int tokens[2][2], paths[2][2];
        float scales[2][2] = {}, coefficient[2][2] = {};
        int protected_count[2][2] = {};
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int n = base + 4 * q + 2 * t + h;
                {
                    job.member(min(n, last), tokens[q][h], paths[q][h]);
                    scales[q][h] = request(x.scales + tokens[q][h] * 9 + paths[q][h]);
                    protected_count[q][h] = request(x.outliers.counts + tokens[q][h] * 9 + paths[q][h]);
                    coefficient[q][h] = request(paths[q][h] < 8 ? coefficients + tokens[q][h] * 8 + paths[q][h] : shared_coefficient + tokens[q][h]);
                }
            }
        }
        __syncwarp();
        const float row_scale = __bfloat162float(stored_scale);
        int acc[2][4] = {};
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                unsigned lo0, hi0, lo1, hi1;
                decode_step(c[j], s, book, lo0, hi0);
                decode_step(c[j + 2], s, book, lo1, hi1);
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    if (q && !second) break;
                    const unsigned b0 = s < 2 ? (s ? xv[q][j][0].z : xv[q][j][0].x) : (s == 2 ? xv[q][j][1].x : xv[q][j][1].z);
                    const unsigned b1 = s < 2 ? (s ? xv[q][j][0].w : xv[q][j][0].y) : (s == 2 ? xv[q][j][1].y : xv[q][j][1].w);
                    common::mma_s8(acc[q][0], acc[q][1], acc[q][2], acc[q][3], lo0, lo1, hi0, hi1, b0, b1);
                }
            }
        }
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            if (q && !second) break;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int total = acc[q][h] + __shfl_xor_sync(0xffffffffu, acc[q][2 + h], 2);
                const int n = base + 4 * q + 2 * t + h;
                if (t >= 2 || n >= job.count) continue;
                const int token = tokens[q][h], path = paths[q][h], assignment = token * 9 + path;
                const float value = protected_dot(x, assignment, protected_count[q][h], float(total) * scales[q][h],
                    [&](int col) { return packed::packed_code<E>(bank, row, col, kIntermediate); }) * row_scale;
                emit(token, path, g, round_bf16(round_bf16(value) * round_bf16(coefficient[q][h])));
            }
        }
    }
}

// down_job for an SQ9 or BF16 shared expert: one warp contracts 8 output rows with eight columns at a time.
template<PackedRowEncoding E, class Emit>
__device__ __forceinline__ void down_float(const PackedRows& bank, int row, const __nv_bfloat16* x, int columns,
                                         const float* shared_coefficient, bool wait, Emit&& emit) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    float_rows::Codes<E> codes[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        codes[j].load(bank.codes + row * float_rows::bytes<E>(kIntermediate) + float_rows::bytes<E>(32 * t) + j * float_rows::bytes<E>(kTile));
    if (wait) {
        unsigned loaded = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            for (const unsigned w : codes[j].w) loaded ^= w;
        pdl::wait_for_dependencies_after(loaded, columns);
    }
    const float scale = float_rows::scale(bank.scales, row);
    #pragma unroll 1
    for (int base = 0; base < columns; base += 8) {
        if constexpr (E == PackedRowEncoding::SQ9) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) decode_each_pass(codes[j]);
        }
        float acc[4] = {};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float_rows::Values values;
            if (base + g < columns) values.load(x + std::int64_t(base + g) * kIntermediate + 32 * t + j * kTile);
            else values.clear();
            // The fragment's rows 8-15 repeat rows 0-7; their sums are not read.
            float_rows::multiply(acc, codes[j], codes[j], values);
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int token = base + 2 * t + h;
            if (token < columns)
                emit(token, 8, g, round_bf16(round_bf16(acc[h] * scale) * round_bf16(shared_coefficient[token])));
        }
    }
}

// The down blocks run in waves, each waiting on DRAM and then computing: without help the down projection reads under
// 1 TB/s (with the rows already in L2 it takes 9 us instead of 23 at eight tokens). A working block of a narrow window
// therefore asks L2 for the rows that the block down_read_ahead row blocks later reads for the same job.
// Fewer tokens have fewer experts, so each wave of blocks covers more row blocks and the distance grows.
__device__ __forceinline__ int down_read_ahead(int columns) { return columns <= 2 ? 24 : columns == 3 ? 18 : columns == 4 ? 16 : columns <= 6 ? 12 : 9; }

// Rows [row, row + 32) of a down bank into L2, codes and group states: one bulk prefetch each, for the calling thread.
// `row` is a multiple of 32, so the rows are contiguous in both row and 16-row tile layouts.
__device__ __forceinline__ void prefetch_down_rows(const PackedRows& bank, PackedRowEncoding e, std::int64_t row) {
#if __CUDA_ARCH__ >= 900
    const std::int64_t row_bytes = code_bytes(e, kIntermediate);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(bank.codes + row * row_bytes),
                 "r"(unsigned(32 * row_bytes)));
    if (grouped_encoding(e))
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(bank.groups + row * kIntermediate / 16),
                     "r"(unsigned(32 * kIntermediate / 16)));
#endif
}

// Every job runs in blocks of its own, so the weights of all experts are in flight at once.
// Grid: (kDownRun, 8 * columns + 1 slots, width / 32 / kDownRun), the shared expert first, then the slots as in gate_up; the weighted route
// outputs go to `routes_out`. Consecutive blocks take neighbouring rows of one job, in runs of kDownRun row blocks, so what they read and
// prefetch lies together in DRAM.
constexpr int kDownRun = 4;
// Blocks an SM the registers must leave room for. Unasked, the compiler gives the wider codes more than a quarter of them.
template<int W> constexpr int kDownBlocks = W == 1 ? 4 : 1;
template<PackedRowEncoding Routed, PackedRowEncoding Shared, bool Dependent, int W>
__global__ __launch_bounds__(128, kDownBlocks<W>) void down_routes(PackedMoeDecodeWeights weights, PquantA8Workspace x, const int* experts,
                                                   const float* coefficients, const float* shared_coefficient,
                                                   int columns, const unsigned* worker_routes, float* routes_out) {
    __shared__ unsigned book[book_words<Routed>];
    if constexpr (Dependent) {
        if (!threadIdx.x) pdl::trigger_dependents();
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2;
    const int routes = 8 * columns, slot = blockIdx.y ? int(blockIdx.y) - 1 : 8 * columns;
    const int row_block = blockIdx.z * kDownRun + blockIdx.x, row0 = row_block * 32 + warp * 8;
    const int ahead = row_block + down_read_ahead(columns);
    const bool read_ahead = W == 1 && !threadIdx.x && ahead * 32 < kWidth;
    const auto emit = [&](int token, int path, int r, float value) {
        routes_out[(std::int64_t(token) * 9 + path) * kWidth + row0 + r] = value;
    };
    if (slot == routes) {
        if constexpr (float_encoding(Shared)) {
            down_float<Shared>(weights.shared_down, row0 + g, shared_values(x, 9 * columns), columns, shared_coefficient, Dependent, emit);
        } else {
            if (read_ahead) prefetch_down_rows(weights.shared_down, Shared, std::int64_t(ahead) * 32);
            const Job<W> job{{}, true, columns};
            down_job<Shared>(weights.shared_down, row0 + g, job, x, coefficients, shared_coefficient, nullptr, Dependent, emit);
        }
        return;
    }
    const int expert = local_expert(experts, worker_routes, slot, routes);
    if (expert >= 0) {
        int held[2 * W];
        #pragma unroll
        for (int i = 0; i < 2 * W; ++i) held[i] = local_expert(experts, worker_routes, lane + 32 * i, routes);
        const auto mask = route_mask<W>(held, expert);
        if ((mask.first() >> 3) == (slot >> 3)) {
            if constexpr (codebook_encoding(Routed)) {
                stage_book<Routed>(weights.routed_down, book);
                __syncthreads();
            }
            const Job<W> job{mask, false, mask.count()};
            auto bank = weights.routed_down;
            const std::int64_t rows = std::int64_t(resolve_packed_expert(bank, expert)) * kWidth;
            if (read_ahead) prefetch_down_rows(bank, Routed, rows + ahead * 32);
            const auto row = rows + row0 + g;
            down_job<Routed>(bank, row, job, x, coefficients, shared_coefficient, book, Dependent, emit);
            return;
        }
    }
    // A block without a job could leave at once. It waits: leaving made DFlash2 0.3% slower on an RTX 5090, probably
    // because the down weights loaded in its place compete with the gate/up projection.
    if constexpr (Dependent) pdl::wait_for_dependencies();
}

// The route outputs of each token, summed in path order. Grid: (width / 128, columns).
// `handover`: the words gate/up handed over, zero again for the next layer (nullptr: none).
inline __global__ void sum_routes(const float* routes, __nv_bfloat16* output, unsigned long long* handover) {
    if (!threadIdx.x) pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    if (handover) {
        constexpr int kWords = 9 * kIntermediate / 4;
        static_assert(kWords <= kWidth);
        if (const int at = blockIdx.x * 128 + threadIdx.x; at < kWords) handover[blockIdx.y * kWords + at] = 0;
    }
    const int row = blockIdx.x * 128 + threadIdx.x, token = blockIdx.y;
    const float* from = routes + std::int64_t(token) * 9 * kWidth + row;
    float sum = 0.f;
    #pragma unroll
    for (int path = 0; path < 8; ++path) sum = round_bf16(sum + from[path * kWidth]);
    output[std::int64_t(token) * kWidth + row] = __float2bfloat16_rn(sum + from[8 * kWidth]);
}

}  // namespace moe_a8n
