// The card's part of a speculative round between the target pass and the drafter's. Taken from Radiance (Apache License 2.0; see LICENSE
// and NOTICE) and changed for Shifter:
//   best_tokens    gen_sample_stages_f32.hip, argmax_kernel. Changed: BF16 logits, eight a load.
//   accept_window  core/sched/advance_impl.h, ADV_ACCEPT for a window without a tree, and of ADV_BLOCK the drafter's context length. Changed:
//                  one sequence; it writes `valid` instead of ending a round before a stop token, which is the runtime's decision.
#include "round.h"
#include "drafter.h"
#include "link.h"
#include "shifter/native/host/draft_tree.h"

namespace shifter_native::ops::pass {
namespace {

using Eight = std::uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ unsigned long long key_of(unsigned half, unsigned index) {
    const unsigned bits = half << 16;
    return (unsigned long long)(bits & 0x80000000u ? ~bits : bits | 0x80000000u) << 32 | ~index;
}
struct ArgmaxRows {
    static __device__ __forceinline__ void run(const std::uint16_t* logits, std::int32_t* winners, unsigned vocabulary, unsigned stride) {
        __shared__ unsigned long long parts[32];
        const std::uint16_t* row = logits + std::size_t(blockIdx.x) * stride;
        unsigned long long best = 0;
        for (unsigned j = threadIdx.x; j < vocabulary / 8; j += 1024) {
            const Eight v = reinterpret_cast<const Eight*>(row)[j];
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const auto e = key_of(v[i / 2] >> (i % 2 * 16) & 0xffffu, j * 8 + i);
                if (e > best) best = e;
            }
        }
        const unsigned lane = threadIdx.x & 31, wave = threadIdx.x / 32;
#pragma unroll
        for (int s = 16; s; s >>= 1) {
            const unsigned long long other = (unsigned long long)(unsigned)__shfl_xor(int(best >> 32), s) << 32 | (unsigned)__shfl_xor(int(best), s);
            if (other > best) best = other;
        }
        if (!lane) parts[wave] = best;
        __syncthreads();
        if (threadIdx.x) return;
        for (int w = 1; w < 32; ++w) if (parts[w] > parts[0]) parts[0] = parts[w];
        winners[blockIdx.x] = std::int32_t(~unsigned(parts[0]));
    }
};
__global__ __launch_bounds__(1024) void argmax_rows(const std::uint16_t* logits, std::int32_t* winners, unsigned vocabulary, unsigned stride) { ArgmaxRows::run(logits, winners, vocabulary, stride); }

struct Accept {
    static __device__ __forceinline__ void run(RoundWindow window, const std::int32_t* winners, RoundRecord* record) {
        if (threadIdx.x) return;
        const std::int32_t* token = window.from_record ? record->token : window.token;
        const int start = window.from_record ? record->end : window.start;
        const int rows = window.from_record && record->live < window.rows ? record->live : window.rows;
        const auto stays = shifter::draft_tree::accepted(window.from_record ? record->tree : window.tree, token, winners, rows);
        const int accepted = stays.count - 1;
        bool valid = !window.from_record || record->valid;
        for (int i = 0; i <= accepted; ++i)
            for (int s = 0; s < window.stops; ++s) valid = valid && winners[shifter::window_tree::on_path(stays.path, i)] != window.stop[s];
        const int end = start + accepted + 1, block = end + kDraftRows;
        record->end = end;
        record->committed = accepted + 1;
        record->accepted = accepted;
        record->valid = valid && end + kRoundRows <= window.limit;
        record->token[0] = winners[stays.last];
        record->proposed = 0;
        record->live = kRoundRows;
        record->path = stays.path;
        record->tree = 0;
        record->order = kLineOrder;
        record->save = record->restore = 0;
        record->round = window.round;
        // Only distances count in the drafter's ring: stay inside its table.
        record->draft_used = block - (block < 2 * kDraftRing ? 0 : block / kDraftRing - 1) * kDraftRing;
    }
};
__global__ __launch_bounds__(32) void accept(RoundWindow window, const std::int32_t* winners, RoundRecord* record) { Accept::run(window, winners, record); }

struct Follow {
    static __device__ __forceinline__ void run(RoundInputs window, const RoundRecord* record, std::int32_t* positions, std::int32_t* history,
                                               std::int32_t* depths) {
        if (threadIdx.x) return;
        const int committed = record->committed;
        for (int i = 0; i < kRoundRows; ++i) positions[i] = record->end + i;
        if (depths) for (int i = 0; i < kRoundRows; ++i) depths[i] = record->end + int(shifter::window_tree::depth(record->tree, i));
        const auto row = [&](int depth) { return shifter::window_tree::on_path(record->path, depth); };
        history[0] = committed > 1 ? window.token[row(committed - 2)] : window.before;
        history[1] = window.token[row(committed - 1)];
    }
};
__global__ __launch_bounds__(32) void follow(RoundInputs window, const RoundRecord* record, std::int32_t* positions, std::int32_t* history, std::int32_t* depths) { Follow::run(window, record, positions, history, depths); }
struct Keep {
    static __device__ __forceinline__ void run(const RoundRecord* record, const Eight* prefixes, Eight* state, unsigned count) {
        const Eight* from = prefixes + std::size_t(shifter::window_tree::on_path(record->path, record->committed - 1)) * count;
        for (unsigned i = blockIdx.x * 256 + threadIdx.x; i < count; i += gridDim.x * 256) state[i] = from[i];
    }
};
__global__ __launch_bounds__(256) void keep(const RoundRecord* record, const Eight* prefixes, Eight* state, unsigned count) { Keep::run(record, prefixes, state, count); }

} // namespace

hipError_t best_tokens(const void* logits, int rows, int stride, int vocabulary, std::int32_t* winners, hipStream_t stream) {
    if (rows < 1 || vocabulary < 8 || vocabulary % 8 || stride % 8 || reinterpret_cast<std::uintptr_t>(logits) % 16) return hipErrorNotSupported;
    if (links(stream, rows))
        return launch_link<ArgmaxRows>(dim3(rows), 1024, stream, static_cast<const std::uint16_t*>(logits), winners, unsigned(vocabulary), unsigned(stride));
    argmax_rows<<<rows, 1024, 0, stream>>>(static_cast<const std::uint16_t*>(logits), winners, unsigned(vocabulary), unsigned(stride));
    return hipGetLastError();
}

hipError_t accept_window(const RoundWindow& window, const std::int32_t* winners, RoundRecord* record, hipStream_t stream) {
    if (window.rows < 2 || window.rows > kRoundRows || window.stops < 0 || window.stops > RoundWindow::kStops) return hipErrorInvalidValue;
    if (links(stream, window.rows)) return launch_link<Accept>(dim3(1), 32, stream, window, winners, record);
    accept<<<1, 32, 0, stream>>>(window, winners, record);
    return hipGetLastError();
}

hipError_t follow_window(const RoundInputs& window, const RoundRecord* record, std::int32_t* positions, std::int32_t* history, std::int32_t* depths,
                         hipStream_t stream) {
    if (links(stream, kRoundRows)) return launch_link<Follow>(dim3(1), 32, stream, window, record, positions, history, depths);
    follow<<<1, 32, 0, stream>>>(window, record, positions, history, depths);
    return hipGetLastError();
}

hipError_t keep_prefix(const RoundRecord* record, const void* prefixes, std::size_t bytes, void* state, hipStream_t stream) {
    if (bytes % 16) return hipErrorInvalidValue;
    if (links(stream, kRoundRows))
        return launch_link<Keep>(dim3(64), 256, stream, record, static_cast<const Eight*>(prefixes), static_cast<Eight*>(state), unsigned(bytes / 16));
    keep<<<64, 256, 0, stream>>>(record, static_cast<const Eight*>(prefixes), static_cast<Eight*>(state), unsigned(bytes / 16));
    return hipGetLastError();
}

} // namespace shifter_native::ops::pass
