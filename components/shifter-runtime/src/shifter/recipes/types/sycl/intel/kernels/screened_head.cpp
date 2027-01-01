// The screened output head of a greedy verification window: the vocabulary is scored with a 1-bit copy of the head, and the rows near the top
// again with the packed head and the arithmetic of the full head (screened_exact.cpp). The semantics are those of kernels/cuda/linear/pquant/screened_head.h;
// here a hidden row has one INT8 scale, and the sums of 128 columns, which share a step of the copy, are INT32.
//
// The copy is in blocks of 16 rows. Codes: 64 steps of 32 columns, each a 32-bit word a row with bit 2 c for column c and 2 c + 1 for column 16 + c, so
// that masking the word, plain and shifted by one, gives the two halves of a matrix unit's 2-bit operand (vISA has no 1-bit one). Behind all codes
// the steps: 16 spans of 128 columns, an FP16 value a row, the head's row scale in it. A bit stands for plus or minus half a step.
#include "access_common.h"
#include "esimd_common.h"

#include <limits>

using namespace esx;

namespace {

using u32 = std::uint32_t;
constexpr u32 WIDTH = 2048, STEPS = WIDTH / 32, SPAN = 128, SPANS = WIDTH / SPAN, ROWS = 8, BLOCK = 16;
constexpr u32 CODE_BYTES = STEPS * BLOCK * 4, STEP_BYTES = SPANS * BLOCK * 2;            // of a block
constexpr u32 LISTERS = 64, MOST_BLOCKS = 16384, LIST_HEAD = 16;                         // threads of the list, its longest input, words in front of the rows
constexpr float LOWEST = -std::numeric_limits<float>::infinity();

template<class To, class From, int N>
SYCL_ESIMD_FUNCTION inline auto as(es::simd<From, N> v) {
    es::simd<To, N * int(sizeof(From)) / int(sizeof(To))> to = v.template bit_cast_view<To>();
    return to;
}

struct FitPush { u32 bits, stride, scaleStride, first, rows, offset; };     // the packed head; the copy's first row of this launch, all its rows, its first head row
struct ScreenPush { u32 rows, tokens; float margin; };

}  // namespace

// ---- grid (rows) x 16, a span of 128 columns a work item. 0 packed rows, 1 their scales, 2 the copy.
SHIFTER_SYCL_KERNEL(screened_fit) {
    const auto pc = d.constants<FitPush>();
    const auto* rows = d.binding<const std::byte>(0);
    const auto* scales = d.binding<const std::byte>(1);
    auto* copy = d.binding<std::byte>(2);
    queue.parallel_for(shifter_sycl::range(d.groups, SPANS), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
        const u32 span = u32(it.get_local_id(2)), at = pc.first + u32(it.get_group(2)), row = pc.offset + at, bits = pc.bits;
        const u32 piece = 4 * bits + (bits < 8 ? 2 : 0);            // bytes of 32 columns: their codes, and below SQ8 two of states
        const auto* from = reinterpret_cast<const std::uint8_t*>(rows + std::size_t(row) * pc.stride + span * 4 * piece);
        auto* codes = reinterpret_cast<u32*>(copy + std::size_t(at / BLOCK) * CODE_BYTES) + span * 4 * BLOCK + at % BLOCK;
        int squares = 0;
#pragma unroll 1
        for (u32 s = 0; s < 4; ++s) {
            const auto* c = from + s * piece;
            const u32 states = bits < 8 ? u32(c[4 * bits]) | u32(c[4 * bits + 1]) << 8 : 0;
            u32 word = 0;
#pragma unroll
            for (u32 i = 0; i < 32; ++i) {
                const u32 bit = i * bits, state = states >> (i / 4 * 2);
                const u32 field = (u32(c[bit / 8]) | (bits < 8 ? u32(c[bit / 8 + 1]) << 8 : 0)) >> (bit % 8);
                const int code = int(field << (32 - bits)) >> (32 - bits);
                const int v = bits < 8 ? (2 * code + int(state & 1)) << (state >> 1 & 1) : code;
                squares += v * v;
                word |= u32(v >= 0) << (i % 16 * 2 + i / 16);
            }
            codes[s * BLOCK] = word;
        }
        const float scale = sycl::bit_cast<float>(u32(*reinterpret_cast<const std::uint16_t*>(scales + std::size_t(row) * pc.scaleStride)) << 16);
        auto* steps = reinterpret_cast<half*>(copy + std::size_t(pc.rows) * (CODE_BYTES / BLOCK) + std::size_t(at / BLOCK) * STEP_BYTES);
        steps[span * BLOCK + at % BLOCK] = half(2.0f * sycl::sqrt(float(squares) * (1.0f / SPAN)) * scale);
    });
}

// ---- grid (hidden rows) x 4: 0 hidden rows in the head's basis, 1 the same as INT8 in the order of the product ([64 steps][8 rows][32 columns]), 2 facts:
// for every span the sum of its codes, times minus a half, of 8 rows, and then the rows' scales.
SHIFTER_SYCL_KERNEL(screened_input) {
    const auto* hidden = d.binding<const float>(0);
    auto* codes = d.binding<std::byte>(1);
    auto* facts = d.binding<float>(2);
    queue.parallel_for(shifter_sycl::range(d.groups, 4), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        es::slm_init<16>();
        const u32 row = u32(it.get_group(2)), part = u32(it.get_local_id(2)), first = part * 512;
        es::simd<float, 512> v;
#pragma unroll
        for (u32 i = 0; i < 4; ++i) v.template select<128, 1>(i * 128) = es::block_load<float, 128>(hidden + std::size_t(row) * WIDTH + first + i * 128);
        es::simd<float, 64> most = 0.0f;
#pragma unroll
        for (u32 i = 0; i < 8; ++i) most = es::max(most, es::simd<float, 64>(es::abs(es::simd<float, 64>(v.template select<64, 1>(i * 64)))));
        es::slm_block_store<float, 1>(part * 4, es::simd<float, 1>(es::hmax<float>(most)));
        es::fence<es::memory_kind::local>();
        es::barrier();
        const es::simd<float, 4> peaks = es::slm_block_load<float, 4>(0);
        const float peak = es::hmax<float>(peaks), scale = peak > 0 ? peak / 127.0f : 1.0f, inverse = 1.0f / scale;
        auto* to = codes + first * ROWS + row * 32;
#pragma unroll
        for (u32 s = 0; s < 4; ++s) {
            int sum = 0;
#pragma unroll
            for (u32 i = 0; i < 4; ++i) {
                const es::simd<float, 32> x = v.template select<32, 1>((4 * s + i) * 32);
                es::simd<int, 32> q = es::simd<int, 32>(es::rnde<float>(es::simd<float, 32>(x * inverse)));
                q = es::min(es::max(q, es::simd<int, 32>(-127)), es::simd<int, 32>(127));
                sum += es::reduce<int>(q, std::plus<>());
                const es::simd<std::int8_t, 32> bytes = q;
                es::block_store<u32, 8>(reinterpret_cast<u32*>(to + (4 * s + i) * 32 * ROWS), as<u32>(bytes));
            }
            es::block_store<float, 1>(facts + (part * 4 + s) * ROWS + row, es::simd<float, 1>(-0.5f * float(sum)));
        }
        if (part == 0) es::block_store<float, 1>(facts + SPANS * ROWS + row, es::simd<float, 1>(scale));
    });
}

// ---- grid (blocks / 16) x 16, a block of 16 rows a thread: 0 the copy, 1 INT8 hidden rows, 2 their facts, 3 out: scores [hidden rows][rows], FP32,
// 4 out: the largest score of every block for each of 8 hidden rows.
SHIFTER_SYCL_KERNEL(screened_scores) {
    const auto pc = d.constants<ScreenPush>();
    const auto* copy = d.binding<const std::byte>(0);
    const auto* codes = d.binding<const std::byte>(1);
    const auto* facts = d.binding<const float>(2);
    auto* out = d.binding<float>(3);
    auto* tops = d.binding<float>(4);
    queue.parallel_for(shifter_sycl::range(d.groups, 16), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        const u32 block = u32(it.get_global_id(2));             // the launch has exactly rows / 16 threads
        const u32* weights = reinterpret_cast<const u32*>(copy + std::size_t(block) * CODE_BYTES);
        const float* stepsAt = reinterpret_cast<const float*>(copy + std::size_t(pc.rows) * (CODE_BYTES / BLOCK) + std::size_t(block) * STEP_BYTES);
        const u32* input = reinterpret_cast<const u32*>(codes);
        es::simd<u32, 64> w = es::block_load<u32, 64>(weights), nextW;
        es::simd<u32, 256> x, nextX;
        x.template select<128, 1>(0) = es::block_load<u32, 128>(input);
        x.template select<128, 1>(128) = es::block_load<u32, 128>(input + 128);
        es::simd<float, 128> packed = es::block_load<float, 128>(stepsAt);              // FP16 pairs
        es::simd<half, 256> steps = packed.template bit_cast_view<half>();
        es::simd<float, 128> offsets = es::block_load<float, 128>(facts);
        es::simd<float, 8> scales = es::block_load<float, 8>(facts + SPANS * ROWS);
        es::simd<float, 128> total = 0.0f;
#pragma unroll 1
        for (u32 span = 0; span < SPANS; ++span) {
            const u32 after = span + 1 < SPANS ? span + 1 : span;
            nextW = es::block_load<u32, 64>(weights + after * 64);
            nextX.template select<128, 1>(0) = es::block_load<u32, 128>(input + after * 256);
            nextX.template select<128, 1>(128) = es::block_load<u32, 128>(input + after * 256 + 128);
            es::simd<int, 128> acc = 0;
#pragma unroll
            for (u32 s = 0; s < 4; ++s) {
                const VU bits = w.template select<16, 1>(s * 16);
                es::simd<u32, 32> b;
                b.template select<16, 1>(0) = bits & 0x55555555u;
                b.template select<16, 1>(16) = (bits >> 1) & 0x55555555u;
                const es::simd<std::int8_t, 256> a = as<std::int8_t>(es::simd<u32, 64>(x.template select<64, 1>(s * 64)));
                acc = xmx::dpas<8, 8, int, int, u32, std::int8_t, xmx::dpas_argument_type::u2, xmx::dpas_argument_type::s8>(acc, b, a);
            }
            const VF step = es::simd<half, 16>(steps.template select<16, 1>(span * 16));
#pragma unroll
            for (u32 t = 0; t < ROWS; ++t) {
                const float offset = offsets[span * ROWS + t];
                const VF sum = es::simd<int, 16>(acc.template select<16, 1>(t * 16));
                total.template select<16, 1>(t * 16) += VF(sum + offset) * step;
            }
            w = nextW;
            x = nextX;
        }
        settle(w);
        settle(x);
        settle(scales);
        es::simd<float, 8> most = LOWEST;
#pragma unroll
        for (u32 t = 0; t < ROWS; ++t) {
            if (t >= pc.tokens) break;
            const VF score = total.template select<16, 1>(t * 16) * float(scales[t]);
            es::block_store<float, 16>(out + std::size_t(t) * pc.rows + block * BLOCK, score);
            most.template select<1, 1>(t) = es::hmax<float>(score);
        }
        es::block_store<float, 8>(tops + block * ROWS, most);
    });
}

// ---- one group of 64 threads: 0 scores, 1 the blocks' largest ones, 2 out: how many rows some hidden row wants scored again, and from word 16 on these rows
// in order. A score that is not a number counts as wanted.
SHIFTER_SYCL_KERNEL(screened_list) {
    const auto pc = d.constants<ScreenPush>();
    const auto* scores = d.binding<const float>(0);
    const auto* tops = d.binding<const float>(1);
    auto* list = d.binding<u32>(2);
    queue.parallel_for(shifter_sycl::range(d.groups, LISTERS), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        constexpr u32 Counts = LISTERS * 32, Masks = 4096;
        es::slm_init<Masks + MOST_BLOCKS * 2>();
        const u32 thread = u32(it.get_local_id(2)), blocks = pc.rows / BLOCK;
        const u32 each = ((blocks + LISTERS - 1) / LISTERS + 15) / 16 * 16, first = thread * each;
        const u32 last = first + each < blocks ? first + each : blocks;                     // both multiples of 16
        es::simd<float, 8> best = LOWEST;
#pragma unroll 1
        for (u32 b = first; b < last; b += 16) {
            es::simd<float, 128> some = es::block_load<float, 128>(tops + b * ROWS);
#pragma unroll
            for (u32 i = 0; i < 16; ++i) best = es::max(best, es::simd<float, 8>(some.template select<8, 1>(i * 8)));
        }
        es::slm_block_store<float, 8>(thread * 32, best);
        es::fence<es::memory_kind::local>();
        es::barrier();
#pragma unroll 1
        for (u32 i = 0; i < LISTERS; i += 16) {
            es::simd<float, 128> some = es::slm_block_load<float, 128>(i * 32);
#pragma unroll
            for (u32 k = 0; k < 16; ++k) best = es::max(best, es::simd<float, 8>(some.template select<8, 1>(k * 8)));
        }
        es::simd<float, 8> threshold = best - pc.margin;
        u32 mine = 0;
#pragma unroll 1
        for (u32 b = first; b < last; b += 16) {
            es::simd<float, 128> some = es::block_load<float, 128>(tops + b * ROWS);
            settle(some);
            es::simd<std::uint16_t, 16> wanted = std::uint16_t(0);
#pragma unroll 1
            for (u32 t = 0; t < pc.tokens; ++t) {
                const float least = threshold[t];
                const VF top = some.template select<16, 8>(t);
                u32 hits = es::pack_mask(es::simd_mask<16>(!(top < least)));
#pragma unroll 1
                for (u32 n = 0; n < 16 && hits; ++n) {
                    const u32 k = es::fbl(hits);
                    hits &= hits - 1;
                    const VF values = es::block_load<float, 16>(scores + std::size_t(t) * pc.rows + (b + k) * BLOCK);
                    const std::uint16_t rows = std::uint16_t(es::pack_mask(es::simd_mask<16>(!(values < least))));
                    wanted.template select<1, 1>(k) |= rows;
                }
            }
            const VU ones = es::cbit(VU(wanted));
            mine += es::reduce<u32>(ones, std::plus<>());
            es::slm_block_store<u32, 8>(Masks + b * 2, as<u32>(wanted));
        }
        es::slm_block_store<u32, 1>(Counts + thread * 4, es::simd<u32, 1>(mine));
        es::fence<es::memory_kind::local>();
        es::barrier();
        const es::simd<u32, 64> counts = es::slm_block_load<u32, 64>(Counts);
        es::simd<u32, 64> before = counts;
        before.merge(es::simd<u32, 64>(0u), es::simd<u32, 64>(0, 1) >= thread);
        u32 at = LIST_HEAD + es::reduce<u32>(before, std::plus<>());
        if (thread == 0) es::block_store<u32, 1>(list, es::simd<u32, 1>(es::reduce<u32>(counts, std::plus<>())));
#pragma unroll 1
        for (u32 b = first; b < last && mine; b += 16) {
            const es::simd<u32, 8> words = es::slm_block_load<u32, 8>(Masks + b * 2);
            if (es::hmax<u32>(words) == 0) continue;
            const es::simd<std::uint16_t, 16> wanted = as<std::uint16_t>(words);
#pragma unroll 1
            for (u32 k = 0; k < 16; ++k) {
                u32 rows = u32(wanted[k]);
#pragma unroll 1
                for (u32 n = 0; n < 16 && rows; ++n) {
                    es::block_store<u32, 1>(list + at++, es::simd<u32, 1>((b + k) * BLOCK + u32(es::fbl(rows))));
                    rows &= rows - 1;
                }
            }
        }
    });
}

namespace {

using shifter_sycl::Dispatch;
using shifter_sycl::KernelAccess;
using namespace shifter_sycl::access;
using u64 = std::uint64_t;

void shaped(KernelAccess& out, const Dispatch& d, u32 threads, u32 slm, bool barrier) { out.shape = {d.groups.x * d.groups.y * d.groups.z, threads, slm, 128, barrier}; }
bool input_access(const Dispatch& d, KernelAccess& out) {
    shaped(out, d, 4, 1024, true);
    out.ranges = {reads(d, 0, 0, u64(d.groups.x) * WIDTH * 4), updates(d, 1, 0, ROWS * WIDTH), updates(d, 2, 0, (SPANS + 1) * ROWS * 4)};
    return true;
}
bool scores_access(const Dispatch& d, KernelAccess& out) {
    const auto pc = d.constants<ScreenPush>();
    shaped(out, d, 16, 0, false);
    out.ranges = {weight(d, 0), reads(d, 1, 0, ROWS * WIDTH), reads(d, 2, 0, (SPANS + 1) * ROWS * 4), writes(d, 3, 0, u64(pc.tokens) * pc.rows * 4), writes(d, 4, 0, u64(pc.rows) / BLOCK * ROWS * 4)};
    return true;
}
bool list_access(const Dispatch& d, KernelAccess& out) {
    const auto pc = d.constants<ScreenPush>();
    shaped(out, d, LISTERS, 65536, true);
    out.ranges = {reads(d, 0, 0, u64(pc.tokens) * pc.rows * 4), reads(d, 1, 0, u64(pc.rows) / BLOCK * ROWS * 4), updates(d, 2, 0, (LIST_HEAD + u64(pc.rows)) * 4)};
    return true;
}
using shifter_sycl::Checked;
const shifter_sycl::RegisterAccess input_declared{"screened_input", &input_access, Checked::no}, scores_declared{"screened_scores", &scores_access, Checked::no},
    list_declared{"screened_list", &list_access, Checked::no};

}  // namespace
