// Behind the acceptance of a draft tree (native/host/window_tree.h): the rows that stay take the places of their positions. After ADV_COMPACT of
// Radiance's advance (core/sched/advance_impl.h, Apache-2.0, see LICENSE and NOTICE), on Shifter's caches. A row of the path never lies in front
// of its place, and a block reads all of its rows before it writes one.
#include "round.h"
#include "link.h"
#include "attention-kernels.cuh"
#include "shifter/native/host/window_tree.h"
#include <type_traits>

namespace shifter_native::ops::pass {
namespace {
template <int N, class F, int I = 0>
__device__ __forceinline__ void each(F&& f) {
    if constexpr (I < N) { f(std::integral_constant<int, I>{}); each<N, F, I + 1>(static_cast<F&&>(f)); }
}
struct Path {
    unsigned rows;
    int count, start;
    __device__ __forceinline__ explicit Path(const RoundRecord* r) : rows(r->path), count(r->committed), start(r->end - r->committed) {}
    __device__ __forceinline__ int row(int depth) const { return int(shifter::window_tree::on_path(rows, depth)); }
    __device__ __forceinline__ bool moves(int depth) const { return depth < count && row(depth) != depth; }
    // The path leaves the first rows once and does not come back.
    __device__ __forceinline__ bool still() const { return !moves(count - 1); }
};

struct SettleRows {
    static __device__ __forceinline__ void run(const RoundRecord* record, const SettledCaches* caches) {
        const auto& c = *caches;
        const Path path(record);
        if (path.still()) return;
        const int t = threadIdx.x, job = blockIdx.x;
        if (job >= c.layers) {          // a tap of the drafter's features, 16 bytes a thread
            uint4 row[kRoundRows];
            auto* ring = static_cast<uint4*>(c.taps) + std::size_t(job - c.layers) * 4096 * 256 + t;
            each<kRoundRows>([&](auto d) { if (path.moves(d)) row[d] = ring[std::size_t((path.start + path.row(d)) & 4095) * 256]; });
            __syncthreads();
            each<kRoundRows>([&](auto d) { if (path.moves(d)) ring[std::size_t((path.start + d) & 4095) * 256] = row[d]; });
            return;
        }
        // Two heads' keys and values, 256 bytes each: a thread has one word of one of the four, and the first of them its scale.
        const auto& l = c.layer[job];
        const int head = t >> 6 & 1, word = t & 63;
        auto* codes = static_cast<std::uint8_t*>(t >> 7 ? l.value_codes : l.key_codes);
        auto* scales = static_cast<std::uint8_t*>(t >> 7 ? l.value_scales : l.key_scales);
        auto* raw = static_cast<unsigned*>(l.index_ring) + word;
        const auto code_at = [&](int p) { return reinterpret_cast<unsigned*>(codes + l.pages[p >> 6] + 256 * (64 * head + (p & 63))) + word; };
        const auto scale_at = [&](int p) { return reinterpret_cast<std::uint16_t*>(scales + l.pages[p >> 6]) + 64 * head + (p & 63); };
        const auto raw_at = [&](int p) { return raw + std::size_t(p % c.ring) * (shifter_pass_attention::kIndexDim / 2); };
        unsigned code[kRoundRows], key[kRoundRows];
        std::uint16_t scale[kRoundRows];
        each<kRoundRows>([&](auto d) {
            if (path.moves(d)) {
                const int from = path.start + path.row(d);
                code[d] = *code_at(from);
                if (!word) scale[d] = *scale_at(from);
                if (t < 64) key[d] = *raw_at(from);
            }
        });
        __syncthreads();
        each<kRoundRows>([&](auto d) {
            if (path.moves(d)) {
                const int to = path.start + d;
                *code_at(to) = code[d];
                if (!word) *scale_at(to) = scale[d];
                if (t < 64) *raw_at(to) = key[d];
            }
        });
    }
};
struct SettleIndex {
    static __device__ __forceinline__ void run(const RoundRecord* record, const SettledCaches* caches) {
        const auto& c = *caches;
        using namespace shifter_pass_attention;
        const Path path(record);
        const int depth = blockIdx.x, position = path.start + depth;
        if (path.still() || depth >= path.count || (position + 1) % kRatio) return;
        const auto& l = c.layer[blockIdx.y];
        const auto* ring = static_cast<const std::uint16_t*>(l.index_ring);
        const int col = threadIdx.x;
        pool_block(col, [&](int p) { return ring[std::size_t(p % c.ring) * kIndexDim + col]; }, position, static_cast<const std::uint16_t*>(l.index_k_gain),
                   static_cast<std::int8_t*>(l.index_blocks), static_cast<__half*>(l.index_scales), c.theta, c.eps);
    }
};
template <class F>
__global__ __launch_bounds__(256) void settle(const RoundRecord* record, const SettledCaches* c) { F::run(record, c); }
} // namespace

hipError_t settle_window(const RoundRecord* record, const SettledCaches& c, const SettledCaches* on_card, hipStream_t stream) {
    if (c.layers < 0 || c.layers > SettledCaches::kLayers || c.tapped < 0 || (c.tapped && !c.taps) || c.ring < 1) return hipErrorInvalidValue;
    if (!c.layers && !c.tapped) return hipSuccess;        // a stage of a split without either
    const dim3 rows(c.layers + c.tapped), blocks(kRoundRows, c.layers);
    if (links(stream, kRoundRows)) {
        if (const auto status = launch_link<SettleRows>(rows, 256, stream, record, on_card); status != hipSuccess || !c.layers) return status;
        return launch_link<SettleIndex>(blocks, shifter_pass_attention::kIndexDim, stream, record, on_card);
    }
    settle<SettleRows><<<rows, 256, 0, stream>>>(record, on_card);
    if (c.layers) settle<SettleIndex><<<blocks, shifter_pass_attention::kIndexDim, 0, stream>>>(record, on_card);
    return hipGetLastError();
}
} // namespace shifter_native::ops::pass
