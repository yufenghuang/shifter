// Narrow verification-window MoE on INT8 tensor cores: one to eight tokens, width 2048,
// intermediate 512, eight routed experts and one shared expert per token.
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
// Windows of one token stay on the A16 kernels, which are faster there (no weights to share).
//
// Included from materialize.cu (needs round_bf16, PquantA8Workspace, group::, pdl::, packed::).
#pragma once

namespace moe_a8n {

constexpr int kWidth = 2048, kIntermediate = 512, kTile = 128;

// One lane's codes of 32 consecutive weights of one row, read from the aligned word holding the first.
template<PackedRowEncoding E>
struct LaneCodes {
    static constexpr bool book = codebook_encoding(E);
    static constexpr int qb = quad_bits(E);   // bits per 4 weights = bytes per 32 weights
    static constexpr int misalign = qb % 2 ? 3 : qb % 4 ? 2 : 0;
    static constexpr int words = (8 * misalign + 8 * qb + 31) / 32;
    static constexpr bool state = !book && E != PackedRowEncoding::SQ8;
    unsigned w[words];
    unsigned states;   // SQ4-SQ6: a 2-bit state per 4 weights
    int shift;         // codebook codecs: bit offset of the first field in w[0]
};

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

// The routes (bit i: token i / 8, path i % 8) that use `expert`.
__device__ __forceinline__ unsigned long long route_mask(int a, int b, int expert) {
    return __ballot_sync(0xffffffffu, a == expert) |
           static_cast<unsigned long long>(__ballot_sync(0xffffffffu, b == expert)) << 32;
}

__device__ __forceinline__ int nth_route(unsigned long long mask, int n) {
    for (int i = 0; i < n; ++i) mask &= mask - 1;
    return __ffsll(static_cast<long long>(mask)) - 1;
}

// A job's n-th column: the token and its path (8 for the shared expert).
struct Job {
    unsigned long long routes;   // routed job: its routes; shared job: 0
    int count;
    __device__ __forceinline__ void member(int n, int& token, int& path) const {
        if (!routes) { token = n; path = 8; return; }
        const int route = nth_route(routes, n);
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

template<PackedA16Preparation Mode>
__global__ __launch_bounds__(256) void prepare_gate(const __nv_bfloat16* input, const std::int8_t* routed_signs,
                                                    const std::int8_t* shared_signs, PquantA8Workspace output,
                                                    int columns) {
    if constexpr (Mode != PackedA16Preparation::Serial) {
        if (!threadIdx.x) pdl::trigger_dependents();
    }
    if constexpr (Mode == PackedA16Preparation::Dependent) pdl::wait_for_dependencies();
    const int token = blockIdx.x, shared = blockIdx.y;
    const auto* x = input + std::int64_t(token) * kWidth;
    const auto* signs = shared ? shared_signs : routed_signs;
    const auto read = [&](int i) { return __bfloat162float(x[i]); };
    __shared__ float rotation[kWidth];
    if (signs) {
        detail::signed_h512_block<kWidth>(read, signs, rotation);
        group::channel_quantize_values<kWidth>([&](int i) { return rotation[i]; }, output, shared * columns + token);
    } else {
        group::channel_quantize_values<kWidth>(read, output, shared * columns + token);
    }
    // The gate/up projection also reads router outputs. Finish after the router publishes them.
    if constexpr (Mode == PackedA16Preparation::Independent) pdl::wait_for_dependencies();
}

// One warp per (token, path) slot of the activated values.
template<bool Dependent>
__global__ __launch_bounds__(128) void prepare_down(const __nv_bfloat16* activated, const std::int8_t* routed_signs,
                                                    const std::int8_t* shared_signs, PquantA8Workspace output,
                                                    int slots) {
    if constexpr (Dependent) {
        if (!threadIdx.x) pdl::trigger_dependents();
        pdl::wait_for_dependencies();
    }
    const int slot = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (slot >= slots) return;
    const auto* x = activated + std::int64_t(slot) * kIntermediate;
    const auto* signs = slot % 9 == 8 ? shared_signs : routed_signs;
    float values[kIntermediate / 32];
    if (signs) {
        detail::signed_h512_warp<kIntermediate>([&](int c) { return __bfloat162float(x[c]); }, signs, values);
    } else {
        #pragma unroll
        for (int i = 0; i < kIntermediate / 32; ++i) values[i] = __bfloat162float(x[i * 32 + lane]);
    }
    group::channel_quantize_warp<kIntermediate>(values, output, slot);
}

// Gate/up of one job for 8 intermediate rows: fragment rows 0-7 are gate rows, 8-15 the matching up
// rows, so each lane holds both halves of its SwiGLU products. Warps split K four ways, so every CTA
// has its whole share of weights in flight at once.
template<PackedRowEncoding E>
__device__ __forceinline__ void gate_up_job(const PackedRows& gate, const PackedRows& up, std::int64_t gate_row,
                                            std::int64_t up_row, const Job& job, PquantA8Workspace x,
                                            int assignment_base, int block, const unsigned* book,
                                            int4* partial, __nv_bfloat16* activated) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int k0 = warp * (kWidth / 4);
    LaneCodes<E> a[4], b[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = k0 + j * kTile + 32 * t;
        load_codes(gate, gate_row, col, kWidth, a[j]);
        load_codes(up, up_row, col, kWidth, b[j]);
    }
    uint4 xv[4][2] = {};
    if (g < job.count) {
        int token, path;
        job.member(g, token, path);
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
        if (2 * t + h < job.count) {
            job.member(2 * t + h, tokens[h], paths[h]);
            scales[h] = x.scales[assignment_base + tokens[h]];
            protected_count[h] = x.outliers.counts[assignment_base + tokens[h]];
        }
    }
    const float gate_scale = __bfloat162float(static_cast<const __nv_bfloat16*>(gate.scales)[gate_row]);
    const float up_scale = __bfloat162float(static_cast<const __nv_bfloat16*>(up.scales)[up_row]);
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
    if (warp) return;
    #pragma unroll
    for (int w = 0; w < 3; ++w) {
        const int4 p = partial[w * 32 + lane];
        acc[0] += p.x; acc[1] += p.y; acc[2] += p.z; acc[3] += p.w;
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (2 * t + h >= job.count) continue;
        const int token = tokens[h], path = paths[h], assignment = assignment_base + token;
        const float scale = scales[h];
        const float gate_value = protected_dot(x, assignment, protected_count[h], float(acc[h]) * scale,
            [&](int col) { return packed::packed_code<E>(gate, gate_row, col, kWidth); }) * gate_scale;
        const float up_value = protected_dot(x, assignment, protected_count[h], float(acc[2 + h]) * scale,
            [&](int col) { return packed::packed_code<E>(up, up_row, col, kWidth); }) * up_scale;
        const float a_value = round_bf16(gate_value);
        const float sigmoid = 1.f / (1.f + expf(-a_value));
        const float silu = round_bf16(a_value * sigmoid);
        activated[(std::int64_t(token) * 9 + path) * kIntermediate + block * 8 + g] =
            __float2bfloat16_rn(silu * round_bf16(up_value));
    }
}

// Grid: (8 * columns + 1 slots, intermediate / 8). A routed slot runs when it is its expert's first
// route in the window; the last slot is the shared expert.
template<PackedRowEncoding Routed, PackedRowEncoding Shared, bool Dependent>
__global__ __launch_bounds__(128, 4) void gate_up(PackedMoeDecodeWeights weights, PquantA8Workspace x,
                                               const int* experts, int columns, __nv_bfloat16* activated) {
    __shared__ unsigned book[book_words<Routed>];
    __shared__ int4 partial[3 * 32];
    if constexpr (Dependent) {
        pdl::wait_for_dependencies();
        if (!threadIdx.x) pdl::trigger_dependents();
    }
    const int lane = threadIdx.x & 31, g = lane >> 2;
    const int routes = 8 * columns, slot = blockIdx.x, block = blockIdx.y;
    if (slot == routes) {
        const Job job{0, columns};
        gate_up_job<Shared>(weights.shared_gate, weights.shared_up, block * 8 + g, block * 8 + g, job, x,
                            columns, block, nullptr, partial, activated);
        return;
    }
    const int expert = experts[slot];
    const int a = lane < routes ? experts[lane] : -1, b = lane + 32 < routes ? experts[lane + 32] : -1;
    const auto mask = route_mask(a, b, expert);
    if (mask & ((1ull << (slot & ~7)) - 1)) return;   // an earlier token's job covers this expert
    const auto routes_from = mask & ~((1ull << (slot & ~7)) - 1);
    if constexpr (codebook_encoding(Routed)) {
        stage_book<Routed>(weights.routed_gate_up, book);
        __syncthreads();
    }
    const Job job{routes_from, __popcll(routes_from)};
    auto bank = weights.routed_gate_up;
    const std::int64_t gate_row = std::int64_t(resolve_packed_expert(bank, expert)) * 2 * kIntermediate + block * 8 + g;
    gate_up_job<Routed>(bank, bank, gate_row, gate_row + kIntermediate, job, x,
                        0, block, book, partial, activated);
}

// Down projection of one job for 8 output rows. Fragment rows 0-7 take K tiles 0-1 of rows r..r+7,
// rows 8-15 tiles 2-3 of the same rows; MMA columns 0-3 carry four job columns' activations for
// tiles 0-1 and columns 4-7 the same four for tiles 2-3. The useful accumulators (rows 0-7 x columns
// 0-3, rows 8-15 x columns 4-7) are the two K halves of one dot. Jobs of five or more columns take a
// second pass with the same weight fragments.
template<PackedRowEncoding E>
__device__ __forceinline__ void down_job(const PackedRows& bank, std::int64_t row, int row0, const Job& job,
                                         PquantA8Workspace x, const float* coefficients,
                                         const float* shared_coefficient, const unsigned* book, bool wait,
                                         float (*partial)[9][8]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    LaneCodes<E> c[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) load_codes(bank, row, j * kTile + 32 * t, kIntermediate, c[j]);
    if (wait) pdl::wait_for_dependencies();
    const bool second = job.count > 4;
    uint4 xv[2][2][2] = {};   // [pass][tile][half]
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int n = 4 * q + (g & 3);
        if ((q == 0 || second) && n < job.count) {
            int token, path;
            job.member(n, token, path);
            const auto* source = reinterpret_cast<const uint4*>(
                x.codes + (std::int64_t(token) * 9 + path) * kIntermediate + (g >> 2) * 2 * kTile + 32 * t);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                xv[q][j][0] = source[j * (kTile / 16)];
                xv[q][j][1] = source[j * (kTile / 16) + 1];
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
            const int n = 4 * q + 2 * t + h;
            tokens[q][h] = paths[q][h] = 0;
            if (t < 2 && n < job.count) {
                job.member(n, tokens[q][h], paths[q][h]);
                scales[q][h] = x.scales[tokens[q][h] * 9 + paths[q][h]];
                protected_count[q][h] = x.outliers.counts[tokens[q][h] * 9 + paths[q][h]];
                coefficient[q][h] = paths[q][h] < 8 ? coefficients[tokens[q][h] * 8 + paths[q][h]]
                                                     : shared_coefficient[tokens[q][h]];
            }
        }
    }
    const float row_scale = __bfloat162float(static_cast<const __nv_bfloat16*>(bank.scales)[row]);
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
            const int n = 4 * q + 2 * t + h;
            if (t >= 2 || n >= job.count) continue;
            const int token = tokens[q][h], path = paths[q][h], assignment = token * 9 + path;
            const float value = protected_dot(x, assignment, protected_count[q][h], float(total) * scales[q][h],
                [&](int col) { return packed::packed_code<E>(bank, row, col, kIntermediate); }) * row_scale;
            partial[token][path][g] = round_bf16(round_bf16(value) * round_bf16(coefficient[q][h]));
        }
    }
}

// Grid: width / 8 blocks of 8 output rows; nine warps take the window's jobs in turn.
template<PackedRowEncoding Routed, PackedRowEncoding Shared, bool Dependent>
__global__ __launch_bounds__(288, 2) void down(PackedMoeDecodeWeights weights, PquantA8Workspace x, const int* experts,
                                            const float* coefficients, const float* shared_coefficient,
                                            int columns, __nv_bfloat16* output) {
    __shared__ unsigned book[book_words<Routed>];
    __shared__ float partial[8][9][8];
    // The routes were published before this kernel's predecessors started: fetch weights first.
    if constexpr (Dependent) {
        if (!threadIdx.x) pdl::trigger_dependents();
    }
    stage_book<Routed>(weights.routed_down, book);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2;
    const int routes = 8 * columns, row0 = blockIdx.x * 8;
    const int a = lane < routes ? experts[lane] : -1, b = lane + 32 < routes ? experts[lane + 32] : -1;
    // A route starts a job when no earlier route uses its expert.
    bool first_a = (__match_any_sync(0xffffffffu, a) & ((1u << lane) - 1)) == 0;
    bool first_b = (__match_any_sync(0xffffffffu, b) & ((1u << lane) - 1)) == 0;
    if (routes > 32) {
        for (int i = 0; i < 32; ++i) first_b &= __shfl_sync(0xffffffffu, a, i) != b;
    }
    first_a &= lane < routes;
    first_b &= lane + 32 < routes;
    const unsigned long long starts = route_mask(first_a ? 0 : -1, first_b ? 0 : -1, 0);
    const int jobs = __popcll(starts) + 1;
    bool wait = Dependent;
    for (int k = warp; k < jobs; k += 9) {
        if (k + 1 == jobs) {
            const Job job{0, columns};
            down_job<Shared>(weights.shared_down, row0 + g, row0, job, x, coefficients, shared_coefficient,
                             nullptr, wait, partial);
        } else {
            const int route = nth_route(starts, k);
            const int expert = __shfl_sync(0xffffffffu, route < 32 ? a : b, route & 31);
            const auto mask = route_mask(a, b, expert);
            const Job job{mask, __popcll(mask)};
            auto bank = weights.routed_down;
            const auto weight_row = std::int64_t(resolve_packed_expert(bank, expert)) * kWidth + row0 + g;
            down_job<Routed>(bank, weight_row, row0, job, x,
                             coefficients, shared_coefficient, book, wait, partial);
        }
        wait = false;
    }
    if (Dependent && wait) pdl::wait_for_dependencies();
    __syncthreads();
    if (threadIdx.x < columns * 8) {
        const int token = threadIdx.x >> 3, r = threadIdx.x & 7;
        float sum = 0.f;
        #pragma unroll
        for (int path = 0; path < 8; ++path) sum = round_bf16(sum + partial[token][path][r]);
        output[std::int64_t(token) * kWidth + row0 + r] = __float2bfloat16_rn(sum + partial[token][8][r]);
    }
}

}  // namespace moe_a8n
