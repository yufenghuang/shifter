// Rows with more tokens in front of them than the attention reads: they score the pooled index keys, choose up to 512 blocks of four tokens and
// attend to those and to the tokens behind the last complete block. Shifter's own code; the arithmetic is that of the general kernels in
// regions/shifter/qwen4_moe/hip/qsa.cu (rmsnorm, index_rope, rotate_decode_queries, score_bf16_decode_index, select_decode_blocks).
// Each kernel takes a row's position from `positions` on the card and reads nothing behind it, so a launch may be sized for a later position.
#pragma once
#include "attention-kernels.cuh"

namespace shifter_pass_attention {
// A wave's own stores to local memory in front of its loads from there. Its waves share nothing, so there is no barrier.
__device__ __forceinline__ void lds_order() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup", "local");
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
}

// ---- Index query: norm, rotary and H128 basis of the row's four heads, as FP16. A block a row, a wave a head.
template <class Chain>
__global__ __launch_bounds__(kIndexHeads * 32) void index_query(const std::uint16_t* packed, const int* positions, const std::uint16_t* gain,
                                                                std::uint16_t* query, float theta, float eps, R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait();
    const int row = blockIdx.x, at = (threadIdx.x >> 5) * kIndexDim, lane = threadIdx.x & 31;
    const auto* in = packed + std::size_t(row) * kIndexWidth + at;
    // The sum in rmsnorm's order: a lane holds two pairs of neighbours.
    const float a = bf16_to_f32(in[2 * lane]), b = bf16_to_f32(in[2 * lane + 1]), c = bf16_to_f32(in[2 * lane + 64]), d = bf16_to_f32(in[2 * lane + 65]);
    const float inverse = rsqrtf(r4d_wave_sum(a * a + b * b + c * c + d * d) * (1.f / kIndexDim) + eps);
    float x[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = represented(bf16_to_f32(in[lane + 32 * i]) * inverse * (bf16_to_f32(gain[lane + 32 * i]) + 1.f));
    index_basis(x, lane, positions[row], theta);
    auto* to = reinterpret_cast<_Float16*>(query) + (std::size_t(row) * kIndexHeads * kIndexDim + at + lane);
    #pragma unroll
    for (int i = 0; i < 4; ++i) to[32 * i] = _Float16(represented(x[i]));
    if constexpr (Chain::on) r4d_chain_done();
}

// ---- Index scores: a wave holds sixteen pooled keys by sixteen query vectors, the four heads of four rows. A row's score of a block is the sum
// of its heads' positive products times the key's scale. Scores behind the row's own blocks are left as they were.
constexpr int kScoredKeys = 128;     // a block of the launch
template <int Groups>
__device__ __forceinline__ void score_body(const std::uint16_t* query, const std::int8_t* keys, const std::uint16_t* scales, const int* positions,
                                           float* scores, int rows, int stride) {
    constexpr int Steps = kIndexDim / 16;
    const int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4;
    const int first = (blockIdx.x * (kScoredKeys / 16) + (tid >> 5)) * 16, blocks = (positions[0] + rows) / kRatio;    // no row has more
    if (first >= blocks) return;
    const auto* kp = keys + std::size_t(min(first + c, blocks - 1)) * kIndexDim + 8 * h;
    uint2 raw[Steps];
    #pragma unroll
    for (int s = 0; s < Steps; ++s) raw[s] = *reinterpret_cast<const uint2*>(kp + 16 * s);
    v8hf q[Groups][Steps];
    v8f acc[Groups];
    #pragma unroll
    for (int g = 0; g < Groups; ++g) {
        acc[g] = (v8f)(0.f);
        const int vector = 16 * g + c, row = min(vector / kIndexHeads, rows - 1);
        const auto* qp = query + (std::size_t(row) * kIndexHeads + vector % kIndexHeads) * kIndexDim + 8 * h;
        #pragma unroll
        for (int s = 0; s < Steps; ++s) q[g][s] = __builtin_bit_cast(v8hf, *reinterpret_cast<const r4d_u32x4*>(qp + 16 * s));
    }
    sched_barrier();
    #pragma unroll
    for (int s = 0; s < Steps; ++s) {
        std::uint32_t w[4];
        widen(raw[s], 0x3c003c00u, w);
        #pragma unroll
        for (int g = 0; g < Groups; ++g) acc[g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fragment(w), q[g][s], acc[g]);
    }
    const auto scale = __builtin_bit_cast(v8hf, *reinterpret_cast<const r4d_u32x4*>(scales + first + 8 * h));
    #pragma unroll
    for (int g = 0; g < Groups; ++g) {
        float sum[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float own = fmaxf(0.f, acc[g][e]), two = own + r4d_xor_lane<1>(own);
            sum[e] = two + r4d_xor_lane<2>(two);
        }
        const int row = 4 * g + c / kIndexHeads;
        if (c % kIndexHeads || row >= rows) continue;
        const int own = (positions[row] + 1) / kRatio;
        #pragma unroll
        for (int e = 0; e < 8; ++e)
            if (const int key = first + 8 * h + e; key < own) scores[std::size_t(row) * stride + key] = sum[e] * float(scale[e]);
    }
}
template <class Chain, int Groups>
__global__ __launch_bounds__(kScoredKeys / 16 * 32) void index_score(const std::uint16_t* query, const std::int8_t* keys, const std::uint16_t* scales,
                                                                     const int* positions, float* scores, int rows, int stride, R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait();
    score_body<Groups>(query, keys, scales, positions, scores, rows, stride);
    if constexpr (Chain::on) r4d_chain_done();
}

// ---- Choice: the row's 512 best complete blocks, the lower one where two are level, in ascending order; then the block its own token is in,
// if that is not complete. An entry is the record of the block's page in the KV cache, with the block's place among the page's sixteen in the
// four low bits. `last` is the number of keys the row attends to, less one. A block a row. A thread has up to `Runs` runs of sixteen consecutive
// scores and keeps them in registers; with 0 it has any number and reads them each time.
template <class Chain, int Threads, int Runs>
__global__ __launch_bounds__(Threads) void choose(const float* scores, const int* positions, const std::int64_t* pages, std::int64_t* list, int* last,
                                                  int stride, R4dTail) {
    constexpr int Bins = 2048, Own = Bins / Threads, Run = 16, Waves = Threads / 32;
    __shared__ unsigned bins[Bins], waves[Waves], found[3];
    if constexpr (Chain::on) r4d_chain_wait();
    const int row = blockIdx.x, t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int visible = positions[row] + 1, complete = visible / kRatio, kept = min(complete, kBudget);
    const auto* bits = reinterpret_cast<const r4d_u32x4*>(scores + std::size_t(row) * stride);
    list += std::size_t(row) * kListed;
    const auto entry = [&](int block) { return pages[block >> 4] | std::int64_t(block & 15); };
    if (!t) {
        last[row] = kRatio * kept + visible % kRatio - 1;
        if (visible % kRatio) list[kept] = entry(complete);
    }
    if (complete <= kBudget) {
        for (int i = t; i < complete; i += Threads) list[i] = entry(i);
    } else {
        const int runs = (complete + Threads * Run - 1) / (Threads * Run);
        const auto block = [&](int r, int j) { return (t * runs + r) * Run + j; };
        // A score is not negative, so its bits order as an integer.
        unsigned key[Runs ? Runs : 1][Run];
        const auto read = [&](int r) {
            #pragma unroll
            for (int i = 0; i < Run; i += 4) {
                const r4d_u32x4 v = bits[min(block(r, i), complete - 1) / 4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) key[Runs ? r : 0][i + k] = v[k] & 0x7fffffffu;
            }
        };
        if constexpr (Runs)
            #pragma unroll
            for (int r = 0; r < Runs; ++r) read(r);
        // Visits the thread's blocks in ascending order.
        const auto each = [&](auto&& visit) {
            if constexpr (Runs) {
                #pragma unroll
                for (int r = 0; r < Runs; ++r)
                    if (block(r, 0) < complete && r < runs)
                        #pragma unroll
                        for (int j = 0; j < Run; ++j) if (block(r, j) < complete) visit(block(r, j), key[r][j]);
            } else {
                for (int r = 0; r < runs && block(r, 0) < complete; ++r) {
                    read(r);
                    #pragma unroll
                    for (int j = 0; j < Run; ++j) if (block(r, j) < complete) visit(block(r, j), key[0][j]);
                }
            }
        };
        // The last score that is taken lies in [low, low + 2^width), with `need` of the scores there.
        unsigned low = 0, need = kBudget;
        int width = 31;
        bool whole;                     // all of the scores there are taken
        do {
            const int shift = max(width - 11, 0);
            #pragma unroll
            for (int i = 0; i < Own; ++i) bins[t * Own + i] = 0;
            __syncthreads();
            each([&](int, unsigned k) { if (const unsigned at = k - low; !(at >> width)) atomicAdd(&bins[at >> shift], 1u); });
            __syncthreads();
            unsigned own = 0;
            #pragma unroll
            for (int i = 0; i < Own; ++i) own += bins[t * Own + i];
            const unsigned from = r4d_wave_suffix_u32(own, lane);
            if (!lane) waves[wave] = from;
            __syncthreads();
            unsigned above = from - own;
            for (int w = wave + 1; w < Waves; ++w) above += waves[w];
            if (above < need && above + own >= need) {
                int i = Own - 1;
                while (i > 0 && above + bins[t * Own + i] < need) above += bins[t * Own + i--];
                found[0] = t * Own + i; found[1] = above; found[2] = bins[t * Own + i];
            }
            __syncthreads();
            low += found[0] << shift;
            need -= found[1];
            whole = found[2] == need;
            width = shift;
        } while (!whole && width);
        // A thread's entries follow those of the lower blocks.
        const auto taken = [&](unsigned k) { return whole ? k >= low : k > low; };
        unsigned mine = 0;              // taken, and 1,024 times the number level with the last one
        each([&](int, unsigned k) { mine += taken(k) ? 1u : k == low ? 1024u : 0u; });
        const unsigned upto = r4d_wave_prefix_u32(mine, lane);
        if (lane == 31) waves[wave] = upto;
        __syncthreads();
        unsigned before = upto - mine;
        for (int w = 0; w < wave; ++w) before += waves[w];
        const unsigned level = min(before >> 10, need);
        unsigned left = whole ? 0u : need - level, slot = (before & 1023u) + level;
        each([&](int b, unsigned k) {
            bool take = taken(k);
            if (!take && k == low && left) { take = true; --left; }
            if (take && slot < unsigned(kBudget)) list[slot++] = entry(b);
        });
    }
    if constexpr (Chain::on) r4d_chain_done();
}

// ---- Attention of a row to the keys on its list: a wave takes one tile of sixteen, four of eight blocks a launch block, and writes what the
// dense form's block writes for a tile (attend_body), bit for bit. The values stay int8 in local memory, transposed: 4.5 KiB a tile.
constexpr int kTileWaves = 4, kOctet = 8 * kTile + 16;       // bytes of eight dimensions; the 16 more put a wave's stores on different banks
// The rows of a draft tree off the likeliest path have keys of their own path behind row 0, up to seven: `attend_side` makes the tiles with those, at
// the logical places that they have in a line, so a row's sums are those of the line that ends in it. There a block is a row, and its waves take two
// tiles. SideDense: all keys, from row 0's tile on; lasts: the places of the window's rows. SideChosen: the keys on the row's list, of which those of
// its path are the last ones; lasts as in the kernel beside it, which leaves these tiles out (Chosen with a tree).
enum class Tiles { Chosen, SideDense, SideChosen };
template <Tiles Form = Tiles::Chosen>
__device__ __forceinline__ void attend_tile(const std::uint16_t* query, const Cache& cache, const int* lasts, const std::int64_t* list,
                                            std::uint16_t* partial, float2* stats, int splits, std::uint32_t tree = 0, int start = 0) {
    constexpr bool Side = Form != Tiles::Chosen;
    constexpr int Steps = kDim / 16;
    __shared__ __attribute__((aligned(16))) unsigned char values[kTileWaves][kDim / 8 * kOctet];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, c = lane & 15, h = lane >> 4;
    const std::size_t row = blockIdx.x + (Side ? 2 : 0);
    const unsigned job = blockIdx.y * kTileWaves + wave;
    const int depth = Side || tree ? int(shifter::window_tree::depth(tree, row)) : 0;
    if (Side && depth == int(row)) return;
    const int last = Form == Tiles::SideDense ? start + depth : lasts[row], line = last - depth;     // line: the place of row 0's key among the row's
    const int tile = job / kKvHeads + (Form == Tiles::SideDense ? start / kTile : Side ? (line + 1) / kTile : 0), kv = job % kKvHeads;
    if (tile > last / kTile) return;
    if (!Side && tree && depth != int(row) && tile >= (line + 1) / kTile) return;
    const std::uint32_t path = Side ? shifter::window_tree::path(tree, row) : 0u;
    const int keys = last - tile * kTile, head = kv * kGroup + c % kGroup;         // keys past the last one repeat it, as there
    if (Form != Tiles::SideDense) list += row * kListed + tile * (kTile / kRatio);
    struct Place { std::int64_t record; int slot; };
    const auto place = [&](int block) -> Place {
        const std::int64_t entry = list[min(block, keys / kRatio)];
        return {entry & ~std::int64_t(15), 64 * kv + kRatio * int(entry & 15)};
    };
    // The place of one key of the tile, past the last one that one's.
    const auto single = [&](int k) -> Place {
        const int own = min(k, keys), logical = own + tile * kTile;
        if (Form == Tiles::SideChosen && logical <= line) {
            const Place block = place(own / kRatio);
            return {block.record, block.slot + own % kRatio};
        }
        const int at = logical < line ? logical : start + int(shifter::window_tree::on_path(path, logical - line));
        return {cache.pages[at >> 6], 64 * kv + (at & 63)};
    };
    // A lane reads eight dimensions a step of its key, 32 dimensions of the four keys of a block's values, and the scales of its eight columns.
    const int key = min(c, keys);
    Place at_key, at_value, at_scales[2], at_values[4];
    if constexpr (Side) {
        at_key = single(key);
        at_key.slot -= key % kRatio;
        #pragma unroll
        for (int k = 0; k < 4; ++k) at_values[k] = single(kRatio * (lane % 4) + k);
    } else {
        at_key = place(key / kRatio); at_value = place(lane % 4); at_scales[0] = place(2 * h); at_scales[1] = place(2 * h + 1);
    }
    const auto* qp = query + (row * kHeads + head) * kDim + 8 * h;
    const auto* kp = cache.key + at_key.record + std::int64_t(kDim) * (at_key.slot + key % kRatio) + 8 * h;
    const std::int8_t* vp[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        vp[k] = Side ? cache.value + at_values[k].record + std::int64_t(kDim) * at_values[k].slot + 8 * (lane / 4)
                     : cache.value + at_value.record + std::int64_t(kDim) * (at_value.slot + k) + 8 * (lane / 4);
    v8hf q[Steps];
    uint2 kr[Steps], vr[4][4];
    std::uint32_t vs[4];
    #pragma unroll
    for (int t = 0; t < Steps; ++t) q[t] = __builtin_bit_cast(v8hf, *reinterpret_cast<const r4d_u32x4*>(qp + 16 * t));
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int k = 0; k < 4; ++k) vr[r][k] = *reinterpret_cast<const uint2*>(vp[k] + 64 * r);
    #pragma unroll
    for (int t = 0; t < Steps; ++t) kr[t] = *reinterpret_cast<const uint2*>(kp + 16 * t);
    const std::uint32_t ks = ldg_u16(cache.key_scale + at_key.record / 2 + at_key.slot + key % kRatio);
    if constexpr (Side) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const Place a = single(8 * h + 2 * e), b = single(8 * h + 2 * e + 1);
            vs[e] = std::uint32_t(ldg_u16(cache.value_scale + a.record / 2 + a.slot)) | std::uint32_t(ldg_u16(cache.value_scale + b.record / 2 + b.slot)) << 16;
        }
    } else
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
        const uint2 s = *reinterpret_cast<const uint2*>(cache.value_scale + at_scales[b].record / 2 + at_scales[b].slot);
        vs[2 * b] = s.x; vs[2 * b + 1] = s.y;
    }
    sched_barrier();
    // Columns past the last key have no weight; their vectors may never have been written, so their scales are zero.
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int first = 8 * h + 2 * e;
        vs[e] = first + 1 <= keys ? vs[e] : first <= keys ? vs[e] & 0xffffu : 0u;
    }
    // Sixteen keys a dimension: 4 x 4 bytes transposed at a time.
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        auto* to = values[wave] + (lane / 4 + 8 * r) * kOctet + kRatio * (lane % 4);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const auto part = [&](int k) { return half ? vr[r][k].y : vr[r][k].x; };
            const std::uint32_t a = __builtin_amdgcn_perm(part(1), part(0), 0x05010400u), b = __builtin_amdgcn_perm(part(1), part(0), 0x07030602u),
                                d = __builtin_amdgcn_perm(part(3), part(2), 0x05010400u), e = __builtin_amdgcn_perm(part(3), part(2), 0x07030602u);
            const std::uint32_t by[4] = {__builtin_amdgcn_perm(d, a, 0x05040100u), __builtin_amdgcn_perm(d, a, 0x07060302u),
                                         __builtin_amdgcn_perm(e, b, 0x05040100u), __builtin_amdgcn_perm(e, b, 0x07060302u)};
            #pragma unroll
            for (int i = 0; i < 4; ++i) *reinterpret_cast<std::uint32_t*>(to + (4 * half + i) * kTile) = by[i];
        }
    }
    v8f s = (v8f)(0.f);
    const std::uint32_t key_scale = ks | ks << 16;
    #pragma unroll
    for (int t = 0; t < Steps; ++t) {
        std::uint32_t w[4];
        widen(kr[t], key_scale, w);
        s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fragment(w), q[t], s);
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) s[e] = 8 * h + e <= keys ? s[e] : -INFINITY;
    float peak = s[0];
    #pragma unroll
    for (int e = 1; e < 8; ++e) peak = fmaxf(peak, s[e]);
    const float reference = fmaxf(fmaxf(peak, swap16(peak)), -3.0e38f), offset = -reference;
    float total = 0.f;
    std::uint32_t p[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        p[e] = __builtin_bit_cast(std::uint32_t, __builtin_amdgcn_cvt_pkrtz(ex2(s[2 * e] + offset), ex2(s[2 * e + 1] + offset)));
        typedef __fp16 f2 __attribute__((ext_vector_type(2)));
        total = __builtin_amdgcn_fdot2(__builtin_bit_cast(f2, p[e]), f2{(__fp16)1.f, (__fp16)1.f}, total, false);
    }
    const v8hf probability = fragment(p);
    const float weight = total + swap16(total), inverse = weight > 0.f ? 1.f / weight : 0.f;
    lds_order();
    const std::size_t to = (row * kHeads + head) * splits + tile;
    constexpr int Batch = 8;
    #pragma unroll
    for (int g = 0; g < Steps; g += Batch) {
        uint2 raw[Batch];
        std::uint32_t w[Batch][4];
        #pragma unroll
        for (int j = 0; j < Batch; ++j)
            raw[j] = *reinterpret_cast<const uint2*>(values[wave] + (2 * (g + j) + (c >> 3)) * kOctet + (c & 7) * kTile + 8 * h);
        sched_barrier();
        #pragma unroll
        for (int j = 0; j < Batch; ++j) {
            std::uint32_t v[4];
            const std::uint32_t lo = raw[j].x ^ 0x80808080u, hi = raw[j].y ^ 0x80808080u;
            const h2 bias = {(_Float16)1152.f, (_Float16)1152.f};
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const std::uint32_t sel = std::uint32_t(2 * e) | 0x0c00u | std::uint32_t(2 * e + 1) << 16 | 0x0c000000u;
                v[e] = __builtin_bit_cast(std::uint32_t,
                    (__builtin_bit_cast(h2, __builtin_amdgcn_perm(hi, lo, sel) | 0x64006400u) - bias) * __builtin_bit_cast(h2, vs[e]));
            }
            const v8f acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fragment(v), probability, (v8f)(0.f));
            #pragma unroll
            for (int e = 0; e < 4; ++e)
                w[j][e] = __builtin_bit_cast(std::uint32_t, __builtin_amdgcn_cvt_pkrtz(acc[2 * e] * inverse, acc[2 * e + 1] * inverse));
            // Every lane holds a row of the product's operands. Without this the compiler moves the product into the branch below, where the
            // lanes that store nothing have not made theirs.
            asm volatile("" : "+v"(w[j][0]), "+v"(w[j][1]), "+v"(w[j][2]), "+v"(w[j][3]));
        }
        if (c < kGroup)
            #pragma unroll
            for (int j = 0; j < Batch; ++j)
                *reinterpret_cast<r4d_u32x4*>(partial + to * kDim + 16 * (g + j) + 8 * h) = r4d_u32x4{w[j][0], w[j][1], w[j][2], w[j][3]};
    }
    if (lane < kGroup) stats[to] = make_float2(reference, weight);
}
template <class Chain>
__global__ __launch_bounds__(kTileWaves * 32) __attribute__((amdgpu_waves_per_eu(1, 6))) void attend_chosen(
    const std::uint16_t* query, Cache cache, const int* last, const std::int64_t* list, std::uint16_t* partial, float2* stats, int splits, R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait();
    attend_tile(query, cache, last, list, partial, stats, splits);
    if constexpr (Chain::on) r4d_chain_done();
}
template <class Chain>
__global__ __launch_bounds__(kTileWaves * 32) __attribute__((amdgpu_waves_per_eu(1, 6))) void attend_side(
    const std::uint16_t* query, Cache cache, const int* positions, const std::uint32_t* tree, std::uint16_t* partial, float2* stats, int splits, R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait();
    if (*tree) attend_tile<Tiles::SideDense>(query, cache, nullptr, nullptr, partial, stats, splits, *tree, positions[0]);
    if constexpr (Chain::on) r4d_chain_done();
}
// The same two for rows with a list. positions: the places of the window's rows.
template <class Chain>
__global__ __launch_bounds__(kTileWaves * 32) __attribute__((amdgpu_waves_per_eu(1, 6))) void attend_chosen_tree(
    const std::uint16_t* query, Cache cache, const int* last, const std::int64_t* list, const std::uint32_t* tree, std::uint16_t* partial, float2* stats,
    int splits, R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait();
    attend_tile(query, cache, last, list, partial, stats, splits, *tree);
    if constexpr (Chain::on) r4d_chain_done();
}
template <class Chain>
__global__ __launch_bounds__(kTileWaves * 32) __attribute__((amdgpu_waves_per_eu(1, 6))) void attend_chosen_side(
    const std::uint16_t* query, Cache cache, const int* last, const std::int64_t* list, const int* positions, const std::uint32_t* tree,
    std::uint16_t* partial, float2* stats, int splits, R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait();
    if (*tree) attend_tile<Tiles::SideChosen>(query, cache, last, list, partial, stats, splits, *tree, positions[0]);
    if constexpr (Chain::on) r4d_chain_done();
}
}  // namespace shifter_pass_attention
