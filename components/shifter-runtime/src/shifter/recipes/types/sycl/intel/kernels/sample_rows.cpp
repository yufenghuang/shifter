// The sampling candidates of score rows (sycl_sampling.py): of every row the 32 best scores after the presence and frequency penalties of its sequence, best
// first and equal ones by the lower token, so that the rows never leave the card.
//
// Bindings as dflash_common.h names them: ws the candidates of each chunk of the vocabulary, ctl the control block and the result (host memory), kv the
// counts of the tokens that the sequence has fed, sel the scores [rows][vocab]. Row r has also seen the window's tokens that bit j of its mask names: in
// a line the rows up to r, in a draft tree its ancestors and itself.
#include "dflash_common.h"

using namespace d2;

namespace {

constexpr u32 KEEP = 32, CHUNKS_OF_ROW = 64, MAX_ROWS = 32;
constexpr u32 PER_LANE = (((262144 / CHUNKS_OF_ROW) + 7) / 8 + 31) / 32;        // elements of a chunk that a lane holds, for up to 262,144 tokens
constexpr u32 MERGED = CHUNKS_OF_ROW * KEEP / 256;                              // candidates that a lane merges
constexpr u32 PRESENCE = 0, FREQUENCY = 4, ROW_COUNT = 8, FED = 12, WINDOW_AT = 16, MASKS = 144, FED_IDS = 272, VALUES = 512, IDS = VALUES + MAX_ROWS * KEEP * 4;
constexpr u32 PART_IDS = MAX_ROWS * CHUNKS_OF_ROW * KEEP * 4;
constexpr float OUTSIDE = -3.0e38f, TAKEN = -3.4e38f;
constexpr u32 NOBODY = 0x7fffffffu;

// 32 rounds of (best score, then lowest token) over the N candidates that every lane of the subgroup holds; emit(r, score, token) in all lanes.
template<u32 N, class Emit>
inline void best_of(const sycl::sub_group& sg, float (&v)[N], u32 (&k)[N], const Emit& emit) {
#pragma unroll 1
    for (u32 r = 0; r < KEEP; ++r) {
        float best = TAKEN;
        u32 token = NOBODY, place = 0;
#pragma unroll
        for (u32 i = 0; i < N; ++i)
            if (v[i] > best || (v[i] == best && k[i] < token)) { best = v[i]; token = k[i]; place = i; }
        const float score = wmax(sg, best);
        const u32 winner = wminu(sg, best == score ? token : NOBODY);
        emit(r, score, winner);
        const bool mine = best == score && token == winner;
#pragma unroll
        for (u32 i = 0; i < N; ++i) v[i] = mine && i == place ? TAKEN : v[i];
    }
}

// The first subgroup takes the 8 x 32 candidates of the work-group.
inline void best_of_group(const sycl::nd_item<3>& it, const float* scores, const u32* tokens, u32 lane, std::byte* values, std::byte* ids) {
    float v[8];
    u32 k[8];
#pragma unroll
    for (u32 i = 0; i < 8; ++i) { v[i] = scores[lane + 32 * i]; k[i] = tokens[lane + 32 * i]; }
    best_of(it.get_sub_group(), v, k, [&](u32 r, float score, u32 token) {
        if (lane == 0) { st(values, r * 4, asu(score)); st(ids, r * 4, token); }
    });
}

}  // namespace

// ---- grid 1 x 32: the tokens that the sequence fed since the last window join its counts.
SHIFTER_SYCL_KERNEL(d2_sample_counts) {
    const Bind b(d);
    const std::byte* ctl = b.ctl;
    std::byte* counts = b.kv;
    queue.parallel_for(shifter_sycl::range(d.groups, 32), [=](sycl::nd_item<3> it) {
        const u32 i = u32(it.get_local_id(2));
        if (i < ld(ctl, FED)) {
            sycl::atomic_ref<u32, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>
                count(*reinterpret_cast<u32*>(counts + std::size_t(ld(ctl, FED_IDS + i * 4)) * 4));
            count.fetch_add(1u);
        }
    });
}

// ---- grid (rows, 64) x 256: the candidates of a chunk of the vocabulary. u0 the vocabulary, u1 the window's first row among the scores.
SHIFTER_SYCL_KERNEL(d2_sample_partial) {
    const Bind b(d);
    const auto pc = d.constants<P16>();
    const std::byte *ctl = b.ctl, *counts = b.kv, *scores = b.sel;
    std::byte* parts = b.ws;
    const u32 vocab = pc.u[0], first = pc.u[1];
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> held(8 * KEEP, h);
        sycl::local_accessor<u32, 1> named(8 * KEEP, h);
        h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 row = id.gx, chunk = id.gy, wave = id.tx >> 5, lane = id.tx & 31;
            const float presence = asf(ld(ctl, PRESENCE)), frequency = asf(ld(ctl, FREQUENCY));
            const u32 window = sycl::min(ld(ctl, ROW_COUNT), MAX_ROWS), seen = ld(ctl, MASKS + row * 4);
            const u32 size = (vocab + CHUNKS_OF_ROW - 1) / CHUNKS_OF_ROW, begin = chunk * size, end = sycl::min(vocab, begin + size);
            const u32 share = (size + 7) / 8, from = begin + wave * share, to = sycl::min(end, from + share);
            const std::byte* line = scores + std::size_t(first + row) * vocab * 4;
            float v[PER_LANE];
            u32 k[PER_LANE], n[PER_LANE];
#pragma unroll
            for (u32 i = 0; i < PER_LANE; ++i) {
                k[i] = from + i * 32 + lane;
                n[i] = ld(counts, sycl::min(k[i], vocab - 1) * 4);
            }
#pragma unroll 1
            for (u32 j = 0; j < window; ++j) {
                const u32 token = (seen >> j & 1) != 0 ? ld(ctl, WINDOW_AT + j * 4) : NOBODY;
#pragma unroll
                for (u32 i = 0; i < PER_LANE; ++i) n[i] += k[i] == token ? 1 : 0;
            }
#pragma unroll
            for (u32 i = 0; i < PER_LANE; ++i) {
                float x = asf(ld(line, sycl::min(k[i], vocab - 1) * 4));
                if (n[i] != 0) {
                    x = x - frequency * float(n[i]);
                    x = x - presence;
                }
                v[i] = k[i] < to ? x : OUTSIDE;
            }
            best_of(sg, v, k, [&](u32 r, float score, u32 token) {
                if (lane == 0) { held[wave * KEEP + r] = score; named[wave * KEEP + r] = token; }
            });
            sycl::group_barrier(it.get_group());
            std::byte* out = parts + std::size_t(row * CHUNKS_OF_ROW + chunk) * KEEP * 4;
            if (wave == 0) best_of_group(it, &held[0], &named[0], lane, out, out + PART_IDS);
        });
    });
}

// ---- grid (rows) x 256: the candidates of a row, of those of its chunks.
SHIFTER_SYCL_KERNEL(d2_sample_merge) {
    const Bind b(d);
    const std::byte* parts = b.ws;
    std::byte* ctl = b.ctl;
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> held(8 * KEEP, h);
        sycl::local_accessor<u32, 1> named(8 * KEEP, h);
        h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 row = id.gx, wave = id.tx >> 5, lane = id.tx & 31;
            const std::byte* line = parts + std::size_t(row) * CHUNKS_OF_ROW * KEEP * 4;
            float v[MERGED];
            u32 k[MERGED];
#pragma unroll
            for (u32 i = 0; i < MERGED; ++i) {
                const u32 at = (wave * MERGED * 32 + i * 32 + lane) * 4;
                v[i] = asf(ld(line, at));
                k[i] = ld(line, PART_IDS + at);
            }
            best_of(sg, v, k, [&](u32 r, float score, u32 token) {
                if (lane == 0) { held[wave * KEEP + r] = score; named[wave * KEEP + r] = token; }
            });
            sycl::group_barrier(it.get_group());
            if (wave == 0) best_of_group(it, &held[0], &named[0], lane, ctl + VALUES + row * KEEP * 4, ctl + IDS + row * KEEP * 4);
        });
    });
}
