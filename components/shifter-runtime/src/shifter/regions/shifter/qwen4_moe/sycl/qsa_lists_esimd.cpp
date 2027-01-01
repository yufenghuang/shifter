#include "shifter/regions/shifter/qwen4_moe/sycl/qsa_gpu.h"

#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/qsa_scores_tile.h"

#include <algorithm>
#include <stdexcept>

// Block selection for deep contexts without a table of scores (see qsa_select_listed in qsa_gpu.h; the CUDA and HIP engines have the
// same method). The scores of a sample of the blocks give every row a limit that about twice the wanted number of blocks reach. The
// scoring kernel lists only the blocks that reach it, and the best 512 of a row's list are kept. An entry is the FP16 score above
// 65,535 minus the block, so the larger of two entries is the better score and, of equal ones, the lower block. A thread owns a tile
// of rows and a part of the index: its lists need no atomic counters and are in ascending block order. A row whose list came out too
// short or too long goes through all of its blocks once more, so the sample decides about the time only.

namespace shifter_native::models::qwen4_moe::sycl_backend {
namespace {

using namespace qsa_tile;

constexpr int kKeep = 512;
constexpr int kAimed = 1024;           // blocks that should reach a row's limit
constexpr int kListed = 1536;          // entries of a part of a row's list
constexpr int kTaken = 2048;           // entries of all parts together that the second kernel takes
constexpr int kMostParts = 4;
constexpr int kEntries = 64;           // entries of a chunk in registers
constexpr int kChunks = kTaken / kEntries + kMostParts;
constexpr int kAhead = 2;                     // tiles
constexpr int kMostSamples = 4096, kSampleChunk = 64;

using Entries = simd<std::uint32_t, kEntries>;

// One block at a varying place of every `step`, so that no period of the text falls in with the sample.
inline int sampled(int i, int step) {
    unsigned x = unsigned(i) * 0x9e3779b1u;
    x ^= x >> 15;
    return i * step + int((x * 0x85ebca77u >> 16) & unsigned(step - 1));
}

struct Plan {
    int parts, step, samples, sample_stride;
    std::size_t sample_scores, limits, counts, lists, bytes;     // offsets in the scratch
};

Plan plan(int blocks, int rows, int slots) {
    const auto aligned = [](std::size_t bytes) { return (bytes + 63) / 64 * 64; };
    Plan p{};
    p.step = blocks > 32768 ? 16 : blocks > 16384 ? 8 : 4;
    p.samples = blocks / p.step;
    p.sample_stride = (p.samples + kBlockTile - 1) / kBlockTile * kBlockTile;
    const int tiles = (rows + kTokenTile - 1) / kTokenTile, padded = tiles * kTokenTile;
    p.parts = kMostParts;
    p.sample_scores = aligned(std::size_t(p.sample_stride) * kIndexWidth * 2);
    p.limits = p.sample_scores + aligned(std::size_t(padded) * p.sample_stride * 2);
    p.counts = p.limits + aligned(std::size_t(padded) * 2);
    p.lists = p.counts + aligned(std::size_t(padded) * p.parts * 4);
    p.bytes = p.lists + std::size_t(padded) * p.parts * kListed * 4;
    return p;
}

// How many of `entries` are at least `candidate`.
template<int N>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline int reaching(const Entries (&entries)[N], std::uint32_t candidate) {
    simd<std::uint16_t, kEntries> count = 0;
    #pragma unroll
    for (int j = 0; j < N; ++j) count.merge(count + std::uint16_t(1), entries[j] >= candidate);
    return int(es::reduce<std::uint32_t>(simd<std::uint32_t, kEntries>(count), std::plus<>()));
}

// The entries of `from` that `chosen` marks go to consecutive dwords of local memory from `slot` on.
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline int append(Entries from, es::simd_mask<kEntries> chosen, std::uint32_t base, int slot) {
    const simd<std::uint32_t, 32> lane(0, 1), below = (simd<std::uint32_t, 32>(1u) << lane) - 1u;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const es::simd_mask<32> mask = chosen.template select<32, 1>(32 * half);
        const std::uint32_t word = es::pack_mask<32>(mask);
        if (word == 0u) continue;
        const simd<std::uint32_t, 32> rank = es::cbit<std::uint32_t, 32>(simd<std::uint32_t, 32>(word) & below);
        es::slm_scatter<std::uint32_t, 32>((rank + std::uint32_t(slot)) * 4u + base, from.template select<32, 1>(32 * half).read(), mask);
        slot += int(es::cbit(word));
    }
    return slot;
}

// The shortlist row from its 512 entries in local memory: block numbers, the incomplete block when it has tokens, padding.
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void emit(std::uint32_t base, int visible, int stride, int* row) {
    #pragma unroll 1
    for (int at = 0; at < kKeep; at += kEntries) {
        const Entries entries = es::slm_block_load<std::uint32_t, kEntries>(base + 4u * std::uint32_t(at));
        Entries blocks = 0xffffu - (entries & 0xffffu);
        es::block_store<int, kEntries>(row + at, blocks.template bit_cast_view<int>().read());
    }
    const int incomplete = visible % 4 != 0 ? visible / 4 : -1;
    #pragma unroll 1
    for (int at = kKeep; at < stride; at += 16) {
        simd<int, 16> values(-1);
        if (at == kKeep) values[0] = incomplete;
        es::block_store<int, 16>(row + at, values);
    }
}

// A row's lists can be used: no part ran over, and together they hold enough and not too much.
template<class Counts>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline bool usable(const Counts& counts) {
    const int total = counts[0] + counts[1] + counts[2] + counts[3];
    return !(counts > kListed).any() && total >= kKeep && total <= kTaken;
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline simd<int, kMostParts> load_counts(const std::uint32_t* counts, int row, int parts) {
    const simd<std::uint32_t, kMostParts> at(0, 4);
    const simd<std::uint32_t, kMostParts> values = es::gather<std::uint32_t, kMostParts>(counts + std::size_t(row) * parts, at,
        simd<int, kMostParts>(0, 1) < parts, simd<std::uint32_t, kMostParts>(0u));
    return values;
}

sycl::event sample_blocks(sycl::queue& queue, const std::uint16_t* pooled, std::uint16_t* out, const Plan& p, const sycl::event& dependency) {
    return queue.submit([&](sycl::handler& h) {
        ops::sycl_backend::depends(h, dependency);
        const int samples = p.samples, step = p.step;
        h.parallel_for(sycl::nd_range<1>{std::size_t(p.sample_stride), std::size_t(kGroup)}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const int i = int(item.get_global_linear_id());
            const simd<std::uint16_t, kIndexWidth> keys =
                es::block_load<std::uint16_t, kIndexWidth>(pooled + std::size_t(sampled(i < samples ? i : samples - 1, step)) * kIndexWidth);
            es::block_store<std::uint16_t, kIndexWidth>(out + std::size_t(i) * kIndexWidth, keys);
        });
    });
}

// A row's limit: the best score that `wanted` samples reach, rounded down a little, and at least the smallest score above 0.
sycl::event set_limits(sycl::queue& queue, const std::uint16_t* scores, std::uint16_t* limits, const Plan& p, int rows, int first,
                       const sycl::event& dependency) {
    const int padded = (rows + kTokenTile - 1) / kTokenTile * kTokenTile, stride = p.sample_stride, wanted = kAimed / p.step;
    const int shift = p.step == 16 ? 6 : p.step == 8 ? 5 : 4;      // of a sampled block's tokens: a division would be a call
    const std::size_t items = std::size_t((padded + kGroup - 1) / kGroup * kGroup);
    return queue.submit([&](sycl::handler& h) {
        ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{items, std::size_t(kGroup)}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            constexpr int N = kMostSamples / kSampleChunk;
            const int row = int(item.get_global_linear_id()), own = row < rows ? row : rows - 1, seen = (first + own + 1) >> shift;
            simd<std::uint16_t, kSampleChunk> keys[N];
            const simd<std::uint16_t, kSampleChunk> lane(0, 1);
            #pragma unroll
            for (int j = 0; j < N; ++j) {
                keys[j] = 0;
                if (kSampleChunk * j < seen) {
                    #pragma unroll
                    for (int half = 0; half < 2; ++half)
                        if (kSampleChunk * j + 32 * half < stride)
                            keys[j].template select<32, 1>(32 * half) =
                                es::block_load<std::uint16_t, 32>(scores + std::size_t(own) * stride + kSampleChunk * j + 32 * half);
                    keys[j].merge(simd<std::uint16_t, kSampleChunk>(0), (lane + std::uint16_t(kSampleChunk * j)) >= std::uint16_t(seen));
                }
            }
            std::uint32_t limit = 0;
            #pragma unroll 1
            for (int bit = 14; bit >= 2; --bit) {
                const std::uint16_t next = std::uint16_t(limit | 1u << bit);
                simd<std::uint16_t, kSampleChunk> count = 0;
                #pragma unroll
                for (int j = 0; j < N; ++j) count.merge(count + std::uint16_t(1), keys[j] >= next);
                if (int(es::reduce<std::uint32_t>(simd<std::uint32_t, kSampleChunk>(count), std::plus<>())) >= wanted) limit = next;
            }
            es::block_store<std::uint16_t, 1>(limits + row, simd<std::uint16_t, 1>(std::uint16_t(limit > 0u ? limit : 1u)));
        });
    });
}

// Lists the blocks that reach the rows' limits. counts[row * parts + part] is how many there were, listed or not.
sycl::event list_blocks(sycl::queue& queue, const QsaGeometry& g, const std::uint16_t* rotated, const std::uint16_t* pooled, int pooled_rows,
                        const std::uint16_t* limits, std::uint32_t* lists, std::uint32_t* counts, const Plan& p, int rows, int first, int slots,
                        const sycl::event& dependency) {
    const int heads = g.heads, parts = p.parts, tiles = (rows + kTokenTile - 1) / kTokenTile, padded = tiles * kTokenTile;
    const int block_tiles = ((first + rows) / 4 + kBlockTile - 1) / kBlockTile, items = tiles * parts;
    const int resident = std::min(std::max(kGroup, slots / kGroup * kGroup), (items + kGroup - 1) / kGroup * kGroup);
    static_assert(kMostParts == 4);
    const auto cut = [&](int i) { return block_tiles * std::min(i, parts) / parts; };
    const int cut1 = cut(1), cut2 = cut(2), cut3 = cut(3), cut4 = cut(4);
    return queue.submit([&](sycl::handler& h) {
        ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{std::size_t(resident), std::size_t(kGroup)}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const Surfaces surfaces{rotated, pooled, unsigned(heads * kIndexWidth * 2) - 1, unsigned(padded) - 1, unsigned(kIndexWidth * 2) - 1,
                                    unsigned(pooled_rows) - 1};
            const simd<std::uint32_t, 32> lane(0, 1), below = (simd<std::uint32_t, 32>(1u) << lane) - 1u;
            #pragma unroll 1
            for (int next = int(item.get_global_linear_id()); next < items; next += resident) {
                // Four threads share a tile of rows, 16 KB of queries: with a tile for every thread they did not fit in a core's cache.
                const int tile = next >> 2, part = next & 3;
                const int row0 = tile * kTokenTile;
                const simd<std::uint16_t, kTokenTile> limit = es::block_load<std::uint16_t, kTokenTile>(limits + row0);
                simd<int, kTokenTile> complete = (simd<int, kTokenTile>(first + row0 + 1, 1)) >> 2;
                complete.merge(simd<int, kTokenTile>(0), simd<int, kTokenTile>(row0, 1) >= rows);     // a row past the last one sees nothing
                const int most = (first + row0 + kTokenTile) >> 2;
                simd<std::uint32_t, kTokenTile> used = 0u;
                used.merge(simd<std::uint32_t, kTokenTile>(1u), limit == 0);        // never: a thread without blocks waits for the load, too
                const int from = part == 0 ? 0 : part == 1 ? cut1 : part == 2 ? cut2 : cut3, to = part == 0 ? cut1 : part == 1 ? cut2 : part == 2 ? cut3 : cut4;
                #pragma unroll 1
                for (int block_tile = from; block_tile < to; ++block_tile) {
                    const int block0 = block_tile * kBlockTile;
                    if (block0 >= most) break;
                    // The keys of a tile to come, 32 rows of 256 bytes, on their way while this one is computed.
                    if (block_tile + kAhead < to) {
                        #pragma unroll
                        for (int column = 0; column < kIndexWidth / 32; ++column)
                            es::prefetch_2d<std::uint32_t, 16, kBlockTile>(reinterpret_cast<const std::uint32_t*>(pooled), surfaces.b_width, surfaces.b_height,
                                surfaces.b_width, 16 * column, block0 + kAhead * kBlockTile, es::properties{es::cache_hint_L1<es::cache_hint::cached>,
                                                                                                            es::cache_hint_L2<es::cache_hint::cached>});
                    }
                    simd<float, 128> total[2][2];
                    score_tile<kTokenTile>(surfaces, row0, block0, total);
                    simd<int, kTokenTile> seen = complete - block0;
                    seen = es::max(seen, simd<int, kTokenTile>(0));
                    simd<std::uint32_t, kTokenTile> visible = (simd<std::uint32_t, kTokenTile>(1u) << simd<std::uint32_t, kTokenTile>(seen & 31)) - 1u;
                    visible.merge(simd<std::uint32_t, kTokenTile>(~0u), seen >= 32);
                    #pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        simd<sycl::half, 128> low = total[m][0], high = total[m][1];
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int row = 8 * m + r;
                            simd<std::uint16_t, 32> keys;
                            keys.template select<16, 1>(0) = low.template select<16, 1>(16 * r).template bit_cast_view<std::uint16_t>().read();
                            keys.template select<16, 1>(16) = high.template select<16, 1>(16 * r).template bit_cast_view<std::uint16_t>().read();
                            const std::uint16_t own = limit[row];
                            const std::uint32_t sees = visible[row];
                            const std::uint32_t word = es::pack_mask<32>(keys >= own) & sees;
                            if (word == 0u) continue;
                            const std::uint32_t slot = used[row], count = es::cbit(word);
                            used[row] = slot + count;
                            if (slot + count > std::uint32_t(kListed)) continue;
                            const simd<std::uint32_t, 32> entries = (simd<std::uint32_t, 32>(keys) << 16) | (std::uint32_t(0xffff - block0) - lane);
                            const simd<std::uint32_t, 32> rank = es::cbit<std::uint32_t, 32>(simd<std::uint32_t, 32>(word) & below);
                            es::scatter<std::uint32_t, 32>(lists + (std::size_t(row0 + row) * parts + part) * kListed, (rank + slot) * 4u, entries,
                                                           es::unpack_mask<32>(word));
                        }
                    }
                }
                es::scatter<std::uint32_t, kTokenTile>(counts + std::size_t(row0) * parts + part,
                                                       simd<std::uint32_t, kTokenTile>(0u, 1u) * std::uint32_t(4 * parts), used);
            }
        });
    });
}

// The best 512 of a row's listed blocks; a row that cannot use its lists is left to scan_rows.
sycl::event keep_best(sycl::queue& queue, const std::uint32_t* lists, const std::uint32_t* counts, const Plan& p, int rows, int first, int* selected,
                      int stride, const sycl::event& dependency) {
    const int parts = p.parts;
    return queue.submit([&](sycl::handler& h) {
        ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{std::size_t((rows + kGroup - 1) / kGroup * kGroup), std::size_t(kGroup)},
                       [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            es::slm_init<kGroup * kKeep * 4>();
            const int row = int(item.get_global_linear_id());
            // Every argument has a part in the decision: a thread must not end with their load outstanding.
            if ((row >= rows) | (lists == nullptr) | (counts == nullptr) | (selected == nullptr) | (stride == 0) | (first < 0)) return;
            const std::uint32_t base = std::uint32_t(item.get_local_linear_id()) * (kKeep * 4);
            const simd<int, kMostParts> counted = load_counts(counts, row, parts);
            if (!usable(counted)) return;
            const std::uint32_t* const list = lists + std::size_t(row) * parts * kListed;
            Entries entries[kChunks];
            const simd<int, kEntries> lane(0, 1);
            int part = 0, at = 0;
            #pragma unroll
            for (int j = 0; j < kChunks; ++j) {
                // The next chunk that has entries: a part that is used up gives way to the next.
                #pragma unroll
                for (int i = 0; i < kMostParts; ++i)
                    if (part < parts && at >= int(counted[part])) ++part, at = 0;
                entries[j] = 0u;
                if (part < parts) {
                    const int held = int(counted[part]) - at;
                    entries[j] = es::block_load<std::uint32_t, kEntries>(list + part * kListed + at);
                    entries[j].merge(Entries(0u), lane >= held);
                    at += kEntries;
                }
            }
            std::uint32_t limit = 0;
            #pragma unroll 1
            for (int bit = 30; bit >= 0; --bit)
                if (reaching(entries, limit | 1u << bit) >= kKeep) limit |= 1u << bit;
            int slot = 0;
            #pragma unroll
            for (int j = 0; j < kChunks; ++j) slot = append(entries[j], entries[j] >= limit, base, slot);
            emit(base, first + row + 1, stride, selected + std::size_t(row) * stride);
        });
    });
}

// Every block in turn for the rows whose lists cannot be used. The entries wait in local memory; when it is full, the 512 best stay and the
// last of them is the limit from there on.
sycl::event scan_rows(sycl::queue& queue, const QsaGeometry& g, const std::uint16_t* rotated, const std::uint16_t* pooled, int pooled_rows,
                      const std::uint32_t* counts, const Plan& p, int rows, int first, int* selected, int stride, const sycl::event& dependency) {
    constexpr int kThreads = 8;
    const int parts = p.parts, heads = g.heads, padded = (rows + kTokenTile - 1) / kTokenTile * kTokenTile;
    return queue.submit([&](sycl::handler& h) {
        ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{std::size_t((rows + kThreads - 1) / kThreads * kThreads), std::size_t(kThreads)},
                       [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            es::slm_init<kThreads * kTaken * 4>();
            const int row = int(item.get_global_linear_id());
            if ((row >= rows) | (rotated == nullptr) | (pooled == nullptr) | (counts == nullptr) | (selected == nullptr) | (stride == 0) | (first < 0) |
                (heads == 0) | (padded == 0) | (pooled_rows == 0)) return;      // all arguments, as above
            if (usable(load_counts(counts, row, parts))) return;
            const std::uint32_t base = std::uint32_t(item.get_local_linear_id()) * (kTaken * 4);
            const Surfaces surfaces{rotated, pooled, unsigned(heads * kIndexWidth * 2) - 1, unsigned(padded) - 1, unsigned(kIndexWidth * 2) - 1,
                                    unsigned(pooled_rows) - 1};
            const int complete = (first + row + 1) >> 2;
            const simd<int, kEntries> lane(0, 1);
            const simd<std::uint32_t, 32> low_lane(0, 1);
            std::uint32_t limit = 0;
            int held = 0;
            const auto reduce = [&]() SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
                std::uint32_t best = 0;
                #pragma unroll 1
                for (int bit = 30; bit >= 0; --bit) {
                    const std::uint32_t next = best | 1u << bit;
                    simd<std::uint16_t, kEntries> count = 0;
                    #pragma unroll 1
                    for (int at = 0; at < held; at += kEntries) {
                        const Entries entries = es::slm_block_load<std::uint32_t, kEntries>(base + 4u * std::uint32_t(at));
                        count.merge(count + std::uint16_t(1), (entries >= next) & (lane + at < held));
                    }
                    if (int(es::reduce<std::uint32_t>(simd<std::uint32_t, kEntries>(count), std::plus<>())) >= kKeep) best = next;
                }
                int slot = 0;
                #pragma unroll 1
                for (int at = 0; at < held; at += kEntries) {
                    const Entries entries = es::slm_block_load<std::uint32_t, kEntries>(base + 4u * std::uint32_t(at));
                    slot = append(entries, (entries >= best) & (lane + at < held), base, slot);
                }
                held = slot;
                limit = best;
            };
            #pragma unroll 1
            for (int block0 = 0; block0 < complete; block0 += kBlockTile) {
                if (held > kTaken - kBlockTile) reduce();
                simd<float, 16> total[2];
                score_row(surfaces, row, block0, total);
                simd<sycl::half, 32> rounded;
                rounded.template select<16, 1>(0) = total[0];
                rounded.template select<16, 1>(16) = total[1];
                const simd<std::uint32_t, 32> entries = (simd<std::uint32_t, 32>(rounded.template bit_cast_view<std::uint16_t>().read()) << 16) |
                                                        (std::uint32_t(0xffff - block0) - low_lane);
                const int seen = complete - block0;
                const std::uint32_t visible = seen >= 32 ? ~0u : (1u << (seen & 31)) - 1u;
                const std::uint32_t word = es::pack_mask<32>(entries > limit) & visible;
                if (word == 0u) continue;
                const simd<std::uint32_t, 32> rank = es::cbit<std::uint32_t, 32>(simd<std::uint32_t, 32>(word) & ((simd<std::uint32_t, 32>(1u) << low_lane) - 1u));
                es::slm_scatter<std::uint32_t, 32>((rank + std::uint32_t(held)) * 4u + base, entries, es::unpack_mask<32>(word));
                held += int(es::cbit(word));
            }
            reduce();
            emit(base, first + row + 1, stride, selected + std::size_t(row) * stride);
        });
    });
}

int hardware_threads(const sycl::queue& queue) {
    return int(queue.get_device().get_info<sycl::info::device::max_compute_units>()) * kThreadsPerVector;
}

}  // namespace

bool qsa_select_listed_supported(const QsaGeometry& g, int first, int tokens) {
    // Every row has more blocks than the lists hold at least, and the block numbers fit in 16 bits.
    return qsa_gpu_supported(g) && g.heads == kHeads && g.ratio == 4 && g.budget == 4 * kKeep && tokens >= 256 && first / 4 >= 2 * kTaken && (first + tokens) / 4 <= 65536;
}

std::size_t qsa_select_listed_bytes(const sycl::queue& queue, int first, int tokens) {
    return plan((first + tokens) / 4, tokens, hardware_threads(queue)).bytes;
}

sycl::event qsa_select_listed(sycl::queue& queue, const QsaGeometry& g, const std::uint16_t* rotated, const std::uint16_t* pooled, int pooled_rows,
                              int tokens, int first, void* scratch, int* selected, int stride, const sycl::event& dependency) {
    const int blocks = (first + tokens) / 4;
    if (!qsa_select_listed_supported(g, first, tokens) || stride < qsa_selected_stride_blocks(g) || stride % 16 != 0 ||
        pooled_rows < (blocks + kBlockTile - 1) / kBlockTile * kBlockTile)
        throw std::invalid_argument("Unsupported listed QSA selection");
    const int slots = hardware_threads(queue);
    const Plan p = plan(blocks, tokens, slots);
    auto* bytes = static_cast<std::uint8_t*>(scratch);
    auto* samples = reinterpret_cast<std::uint16_t*>(bytes);
    auto* scores = reinterpret_cast<std::uint16_t*>(bytes + p.sample_scores);
    auto* limits = reinterpret_cast<std::uint16_t*>(bytes + p.limits);
    auto* counts = reinterpret_cast<std::uint32_t*>(bytes + p.counts);
    auto* lists = reinterpret_cast<std::uint32_t*>(bytes + p.lists);
    QsaGeometry sparse = g;
    sparse.ratio = g.ratio * p.step;       // a sampled block is complete where all `step` blocks around it are
    auto ready = sample_blocks(queue, pooled, samples, p, dependency);
    ready = qsa_block_scores_esimd_half(queue, sparse, rotated, samples, p.sample_stride, tokens, first, scores, p.sample_stride, ready);
    ready = set_limits(queue, scores, limits, p, tokens, first, ready);
    ready = list_blocks(queue, g, rotated, pooled, pooled_rows, limits, lists, counts, p, tokens, first, slots, ready);
    ready = keep_best(queue, lists, counts, p, tokens, first, selected, stride, ready);
    ready = scan_rows(queue, g, rotated, pooled, pooled_rows, counts, p, tokens, first, selected, stride, ready);
    return ready;
}

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
