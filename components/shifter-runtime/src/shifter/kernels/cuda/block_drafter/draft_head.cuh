#pragma once
// The shared draft head on CUDA (design.md 6.5; recipes/draft_head.py is the reference): the base vocabulary and a
// sequence's context rows are screened by a 2-bit proxy in INT8, the best 32 of all are scored again with the target's packed rows.
//
// The proxy has 16 rows a tile and 16 units of 128 columns: lane l of the warp that owns a tile has four words a unit, word r with the codes
// of register r of m16n8k32 (row l / 4 + 8 (r % 2), columns 16 (r / 2) + 4 (l % 4) and the three behind it) for the unit's four products,
// two bits each. A code c in 0..3 stands for (2 c - 3) / 2 steps, so a score is gain (2 sum(c x) - 3 sum(x)).
// Included by block_drafter.cu only, behind its keys.

constexpr int kProxyUnits = H / 128, kProxyTile = kProxyUnits * 32, kPicked = 32, kScreenRows = 32, kChunkRows = 1024, kMostChunks = 80;
struct ProxyRows { uint4* codes; float* gains; std::int32_t* ids; };      // a negative token: no row
struct Hidden { uint4* codes; float* scales; std::int32_t* sums; };       // INT8 rows in the products' order, 32 a pass

__device__ __forceinline__ void mma_u8s8(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The 64 columns of head row `row` that lane `lane` has, as INT8 values four a word, without the row's gain.
template <int Bits>
__device__ __forceinline__ void head_columns(const PackedRows& head, std::int64_t row, int lane, unsigned (&fours)[16]) {
    unsigned words[Bits * 2];
    const auto* from = reinterpret_cast<const uint2*>(head.codes + row * (H / 8 * Bits) + lane * Bits * 8);
#pragma unroll
    for (int i = 0; i < Bits; ++i) { const uint2 two = from[i]; words[2 * i] = two.x; words[2 * i + 1] = two.y; }
    if constexpr (Bits == 8) {
#pragma unroll
        for (int g = 0; g < 16; ++g) fours[g] = words[g];
    } else {
        const unsigned states = reinterpret_cast<const unsigned*>(head.groups + row * (H / 16))[lane];
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            const int bit = g * 4 * Bits, word = bit / 32, shift = bit % 32;
            const unsigned field = shift + 4 * Bits > 32 ? __funnelshift_r(words[word], words[word + 1], shift) : words[word] >> shift;
            const unsigned state = states >> 2 * g & 3u;
            if constexpr (Bits == 4) fours[g] = packed::packed_group<4>(field, state);
            else fours[g] = packed::packed_group_spread<Bits>(field, state);
        }
    }
}
__device__ __forceinline__ float byte_of(unsigned four, int i) { return float(int(four << (24 - 8 * i)) >> 24); }

// The proxy of the head rows ids[16 b ..] (or of a control block's tail, for a lane's context rows), a tile a block and a warp a row, as
// draft_head.proxy_rows defines it. `Update`: a tile that holds its tokens already stays.
template <int Bits, bool Update>
__global__ void pack_proxy(PackedRows head, const std::int32_t* ids, const Control* control, ProxyRows to) {
    follow();
    __shared__ unsigned codes[kProxyTile][4];
    __shared__ int differs;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, place = blockIdx.x * 16 + warp;
    const int id = control ? control[place / BlockDrafter::kTail].tail[place % BlockDrafter::kTail] : ids[place];
    if (Update) {
        if (!threadIdx.x) differs = 0;
        __syncthreads();
        if (!lane && to.ids[place] != id) differs = 1;
        __syncthreads();
        if (!differs) return;
    }
#pragma unroll 1
    for (int i = threadIdx.x; i < kProxyTile * 4; i += 512) codes[i / 4][i % 4] = 0;
    __syncthreads();
    float gain = -1;
    if (id >= 0) {
        unsigned fours[16];
        head_columns<Bits>(head, id, lane, fours);
        float square = 0, product = 0;
#pragma unroll
        for (int i = 0; i < 64; ++i) { const float v = byte_of(fours[i / 4], i % 4); square = fmaf(v, v, square); }
        square = warp_sum(square);
        const float step = sqrtf(square * (1.0f / H)), inverse = step > 0 ? 1.0f / step : 1.0f;
#pragma unroll 1
        for (int i = 0; i < 64; ++i) {
            const float v = byte_of(fours[i / 4], i % 4);
            const int level = min(3, max(0, int(floorf(v * inverse)) + 2)), column = lane * 64 + i, k = column % 32;
            product = fmaf(v, float(level) - 1.5f, product);
            atomicOr(&codes[column / 128 * 32 + warp % 8 * 4 + k % 16 / 4][warp / 8 + k / 16 * 2], unsigned(level) << (8 * (k % 4) + 2 * (column % 128 / 32)));
        }
        product = warp_sum(product) * step;
        gain = 0.5f * step * (product > 0 ? sqrtf(square / product) : 1.0f) * bf(static_cast<const B*>(head.scales)[id]);
    }
    __syncthreads();
    if (!lane) { to.gains[place] = gain; to.ids[place] = id; }
    const unsigned(&four)[4] = codes[threadIdx.x];
    static_assert(kProxyTile == 512);
    to.codes[std::int64_t(blockIdx.x) * kProxyTile + threadIdx.x] = make_uint4(four[0], four[1], four[2], four[3]);
}

// Hidden rows, in the head's basis, as INT8 with one scale a row: draft_head.quantize_hidden.
__global__ void quantise_hidden(const B* hidden, int pass, Hidden out) {
    follow();
    __shared__ float peaks[8];
    __shared__ int parts[8];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, row = blockIdx.x, at = threadIdx.x * 8;
    const int slot = row / pass * kScreenRows + row % pass, token = slot % 8;
    const uint4 packed = reinterpret_cast<const uint4*>(hidden + std::int64_t(row) * H)[threadIdx.x];
    const unsigned words[4] = {packed.x, packed.y, packed.z, packed.w};
    float v[8], peak = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = __uint_as_float(words[i / 2] >> i % 2 * 16 << 16); peak = fmaxf(peak, fabsf(v[i])); }
    peak = warp_max(peak);
    if (!lane) peaks[warp] = peak;
    __syncthreads();
#pragma unroll
    for (float p : peaks) peak = fmaxf(peak, p);
    const float scale = peak > 0 ? peak * (1.0f / 127.0f) : 1.0f, inverse = 1.0f / scale;
    int sum = 0;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        unsigned four = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = int(rintf(fminf(fmaxf(v[4 * part + i] * inverse, -127.0f), 127.0f)));
            sum += q;
            four |= (unsigned(q) & 255u) << 8 * i;
        }
        const int column = at + 4 * part, product = column / 32, k = column % 32;
        auto* to = reinterpret_cast<unsigned*>(out.codes + (std::int64_t(slot / 8) * (H / 64) + product / 2) * 32 + token * 4 + k % 16 / 4);
        to[product % 2 * 2 + k / 16] = four;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    if (!lane) parts[warp] = sum;
    __syncthreads();
    if (!threadIdx.x) {
        int all = 0;
        for (int p : parts) all += p;
        out.scales[slot] = scale;
        out.sums[slot] = 3 * all;
    }
}

// The approximate scores of a warp's tile `at` for eight hidden rows a group from group `from` of the products' order on: emit(token, i, score)
// for its row lane / 4 + 8 i. `context`: a kernel in front may write the tile.
template <int Groups, class Wanted, class Emit>
__device__ __forceinline__ void screen_tile(const ProxyRows& rows, int at, bool context, const Hidden& x, int from, Wanted&& wanted, Emit&& emit) {
    const int lane = threadIdx.x % 32;
    const uint4* codes = rows.codes + std::int64_t(at) * kProxyTile + lane;
    uint4 w[kProxyUnits];
    float gains[2];
    // The base's rows never change: they are on their way while the kernel in front still runs.
    const auto load = [&] {
#pragma unroll
        for (int u = 0; u < kProxyUnits; ++u) w[u] = __ldg(codes + u * 32);
#pragma unroll
        for (int i = 0; i < 2; ++i) gains[i] = __ldg(rows.gains + at * 16 + lane / 4 + 8 * i);
    };
    if (!context) load();
    follow();
    if (context) {
#pragma unroll
        for (int u = 0; u < kProxyUnits; ++u) w[u] = codes[u * 32];
#pragma unroll
        for (int i = 0; i < 2; ++i) gains[i] = rows.gains[at * 16 + lane / 4 + 8 * i];
    }
    const uint4* hidden = x.codes + std::int64_t(from) * (H / 64) * 32 + lane;
    int sums[Groups][4]{};
#pragma unroll
    for (int u = 0; u < kProxyUnits; ++u) {
        uint4 b[Groups][2];
#pragma unroll
        for (int g = 0; g < Groups; ++g)
#pragma unroll
            for (int i = 0; i < 2; ++i) b[g][i] = hidden[(g * (H / 64) + 2 * u + i) * 32];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const unsigned a[4] = {w[u].x >> 2 * m & 0x03030303u, w[u].y >> 2 * m & 0x03030303u, w[u].z >> 2 * m & 0x03030303u, w[u].w >> 2 * m & 0x03030303u};
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                const uint4 two = b[g][m / 2];
                mma_u8s8(sums[g], a, m % 2 ? two.z : two.x, m % 2 ? two.w : two.y);
            }
        }
    }
#pragma unroll
    for (int g = 0; g < Groups; ++g)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int token = g * 8 + lane % 4 * 2 + j;
            if (!wanted(token)) continue;
            const float scale = x.scales[from * 8 + token];
            const int offset = x.sums[from * 8 + token];
#pragma unroll
            for (int i = 0; i < 2; ++i) emit(token, i, gains[i] < 0 ? -INFINITY : float(2 * sums[g][2 * i + j] - offset) * gains[i] * scale);
        }
}
// Four tiles, a warp each, for the hidden rows first .. first + count - 1, at most 8 `Groups`.
template <int Groups>
__global__ void screen(ProxyRows base, int base_rows, ProxyRows own, Hidden x, int pass, int first, int count, float* out, int stride) {
    const int lane = threadIdx.x % 32, tile = blockIdx.x * 4 + threadIdx.x / 32;
    const bool context = tile * 16 >= base_rows;
    screen_tile<Groups>(context ? own : base, context ? tile - base_rows / 16 : tile, context, x, first / pass * (kScreenRows / 8),
        [&](int token) { return token < count; },
        [&](int token, int i, float score) { out[std::int64_t(first + token) * stride + tile * 16 + lane / 4 + 8 * i] = score; });
}

// ---- the best 32, exactly: lists of a warp, sorted from lane 0 down ----

__device__ __forceinline__ Key exchange(Key mine, int with, bool larger) {
    const Key other = __shfl_xor_sync(~0u, mine, with);
    return larger == (other > mine) ? other : mine;
}
// Puts a list whose lanes first rise and then fall, or the other way, in order.
__device__ __forceinline__ Key settle_order(Key mine) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int step = 16; step; step >>= 1) mine = exchange(mine, step, !(lane & step));
    return mine;
}
__device__ __forceinline__ Key sorted(Key mine) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int run = 2; run <= 32; run <<= 1) {
        mine = exchange(mine, run - 1, !(lane & run >> 1));
#pragma unroll
        for (int step = run >> 2; step; step >>= 1) mine = exchange(mine, step, !(lane & step));
    }
    return mine;
}
// The best 32 of two ordered lists; `behind` is the second one from its end.
__device__ __forceinline__ Key best_of(Key mine, Key behind) { return settle_order(mine > behind ? mine : behind); }
// The best 32 of the lists of all `Warps` warps, at warp 0.
template <int Warps>
__device__ __forceinline__ Key join_warps(Key mine, Key (&lists)[Warps][32]) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll
    for (int left = Warps / 2; left; left /= 2) {
        if (warp < 2 * left) lists[warp][lane] = mine;
        __syncthreads();
        if (warp < left) mine = best_of(mine, lists[warp + left][31 - lane]);
        __syncthreads();
    }
    return mine;
}

// The best 32 of 1,024 places of a row. Places from base_rows on are the lanes' context rows: a lane chooses from its own only.
// `steps`: rows of a lane. `sums`, or null: the chunk's best score and the sum of exp(score - best), for the share.
__global__ void best_of_chunk(const float* scores, int base_rows, int stride, int steps, Key* out, float2* sums) {
    follow();
    __shared__ Key lists[8][32];
    const int first = blockIdx.y * kChunkRows, row = blockIdx.x, owner = first >= base_rows ? (first - base_rows) / BlockDrafter::kTail : row / steps;
    Key best[4];
    float values[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int at = first + i * 256 + threadIdx.x;
        const float score = at < stride && owner == row / steps ? scores[std::int64_t(row) * stride + at] : -INFINITY;
        values[i] = score;
        best[i] = sorted(score > -INFINITY ? key_of(score, at) : 0);
    }
    const auto turned = [](Key k) { return __shfl_xor_sync(~0u, k, 31); };
    const Key mine = join_warps<8>(best_of(best_of(best[0], turned(best[1])), turned(best_of(best[2], turned(best[3])))), lists);
    if (threadIdx.x < 32) out[(row * kMostChunks + blockIdx.y) * kPicked + threadIdx.x] = mine;
    if (!sums) return;
    __shared__ float parts[8];
    if (!threadIdx.x) lists[0][0] = mine;
    __syncthreads();
    const float peak = lists[0][0] ? key_value(lists[0][0]) : 0.0f;
    float sum = 0;
#pragma unroll
    for (float v : values) sum += expf(v - peak);
    sum = warp_sum(sum);
    if (!(threadIdx.x & 31)) parts[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x) return;
    sum = 0;
#pragma unroll
    for (float p : parts) sum += p;
    sums[row * kMostChunks + blockIdx.y] = make_float2(peak, lists[0][0] ? sum : 0.0f);
}

// The best 32 of a row and their exact scores from the target's packed rows, two a warp: lists[0] has a key of each, by its token, in the order of
// the screen, whose keys warp 0 gets back.
template <int Bits>
__device__ __forceinline__ Key refine_best(const Key* parts, int chunks, const B* hidden, const PackedRows& head, const std::int32_t* base, int base_rows,
                                           const std::int32_t* own, Key (&lists)[16][32]) {
    __shared__ int tokens[kPicked];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, row = blockIdx.x;
    const Key* from = parts + std::int64_t(row) * kMostChunks * kPicked;
    Key mine = warp < chunks ? from[warp * kPicked + lane] : 0;
#pragma unroll 1
    for (int chunk = warp + 16; chunk < chunks; chunk += 16) mine = best_of(mine, from[chunk * kPicked + 31 - lane]);
    mine = join_warps<16>(mine, lists);
    if (!warp) {
        const int place = int(~unsigned(mine));
        tokens[lane] = !mine ? -1 : place < base_rows ? base[place] : own[place - base_rows];
    }
    __syncthreads();
    const uint4* x = reinterpret_cast<const uint4*>(hidden + std::int64_t(row) * H + lane * 64);
    unsigned h[32];
#pragma unroll
    for (int i = 0; i < 8; ++i) { const uint4 w = x[i]; h[4 * i] = w.x; h[4 * i + 1] = w.y; h[4 * i + 2] = w.z; h[4 * i + 3] = w.w; }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int token = tokens[warp + 16 * r];
        Key key = 0;
        if (token >= 0) {
            unsigned fours[16];
            head_columns<Bits>(head, token, lane, fours);
            float sum[4]{};
#pragma unroll
            for (int i = 0; i < 64; ++i)
                sum[i % 4] = fmaf(byte_of(fours[i / 4], i % 4), __uint_as_float(h[i / 2] >> i % 2 * 16 << 16), sum[i % 4]);
            key = key_of(warp_sum((sum[0] + sum[1]) + (sum[2] + sum[3])) * bf(static_cast<const B*>(head.scales)[token]), token);
        }
        if (!lane) lists[0][warp + 16 * r] = key;
    }
    __syncthreads();
    return mine;
}
// The best 16 of them for the selector.
template <int Bits>
__global__ void refine(const Key* parts, int chunks, const B* hidden, PackedRows head, const std::int32_t* base, int base_rows, const std::int32_t* own,
                       float* values, std::int32_t* ids) {
    follow();
    __shared__ Key lists[16][32];
    const int lane = threadIdx.x % 32, row = blockIdx.x;
    refine_best<Bits>(parts, chunks, hidden, head, base, base_rows, own, lists);
    if (threadIdx.x >= 32) return;
    const Key key = sorted(lists[0][lane]);
    if (lane < TopK) {
        values[row * TopK + lane] = key ? key_value(key) : Low;
        ids[row * TopK + lane] = key ? int(~unsigned(key)) : 0;
    }
}

// ---- a method that takes the best token of a row (DraftHead): every row has a sequence of its own ----

struct RowSequences { int of[DraftHead::kMostRows]; };
// The context rows' scores of one hidden row, behind those of the base vocabulary.
__global__ void screen_context(ProxyRows own, int base_rows, RowSequences sequences, Hidden x, float* out, int stride) {
    const int row = blockIdx.y, lane = threadIdx.x % 32, tile = blockIdx.x * 4 + threadIdx.x / 32;
    screen_tile<1>(own, sequences.of[row] * (DraftHead::kContext / 16) + tile, true, x, row / 8, [&](int token) { return token == row % 8; },
        [&](int, int i, float score) { out[std::int64_t(row) * stride + base_rows + tile * 16 + lane / 4 + 8 * i] = score; });
}
// The best token of a row, and row 0's softmax share: the screened scores of all rows, with the refined rows' exact ones in their place.
template <int Bits>
__global__ void take_best(const Key* parts, int chunks, const float2* sums, const B* hidden, PackedRows head, const std::int32_t* base, int base_rows,
                          const std::int32_t* own, RowSequences sequences, std::int32_t* winners, float* share) {
    follow();
    __shared__ Key lists[16][32];
    const int lane = threadIdx.x % 32, row = blockIdx.x;
    const Key screened = refine_best<Bits>(parts, chunks, hidden, head, base, base_rows, own + sequences.of[row] * DraftHead::kContext, lists);
    if (threadIdx.x >= 32) return;
    const Key exact = lists[0][lane], best = warp_max(exact);
    if (!lane) winners[row] = best ? int(~unsigned(best)) : 0;
    if (!share || row) return;
    const float peak = key_value(best);
    float rest = 0;
#pragma unroll 1
    for (int chunk = lane; chunk < chunks; chunk += 32) rest += sums[chunk].y * expf(sums[chunk].x - peak);
    rest = warp_sum(rest - (screened ? expf(key_value(screened) - peak) : 0.0f));
    const float mine = warp_sum(exact ? expf(key_value(exact) - peak) : 0.0f);
    if (!lane) *share = best ? 1.0f / (fmaxf(rest, 0.0f) + mine) : 1.0f;
}
