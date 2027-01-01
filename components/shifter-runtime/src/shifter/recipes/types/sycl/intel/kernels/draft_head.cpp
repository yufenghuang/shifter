// The shared draft head (recipes/draft_head.py has the semantics): a 2-bit proxy of the candidate rows of the target's output
// head, its product with the hidden rows on the matrix units, and the exact scores of the best 32 rows from the packed weights.
//
// The proxy is in blocks of 16 rows: 64 steps of 32 columns, each the 128 bytes of one matrix-unit operand: a 32-bit channel is a
// row and holds four depths, so byte 64 (d / 4) + 4 n + d % 4 has columns 4 d to 4 d + 3 of row n, two bits each (vISA, DPAS). A row's gain is half its step times its scale; an unused row has the token kUnused. The rows of the base
// vocabulary come first, then the context rows of each seat. Every choice takes the higher score, then the lower token.
#include "../kernel.h"
#include "esimd_common.h"
#include "shifter/kernels/sycl/linear/pquant/sq_codes.h"

#include <limits>
#include <stdexcept>
#include <type_traits>

using namespace esx;

namespace {

using u32 = std::uint32_t;
constexpr u32 WIDTH = 2048, STEPS = WIDTH / 32, BLOCK_BYTES = STEPS * 128, kUnused = 0xffffffffu;
constexpr u32 CHUNK = 512, KEEP = 32, CONTEXT = 1024, THREADS = 32;
constexpr float LOWEST = -std::numeric_limits<float>::infinity();

// The bits of `v` as elements of another type.
template<class To, class From, int N>
SYCL_ESIMD_FUNCTION inline auto as(es::simd<From, N> v) {
    es::simd<To, N * int(sizeof(From)) / int(sizeof(To))> to = v.template bit_cast_view<To>();
    return to;
}

ESIMD_INLINE u32 lesser(u32 a, u32 b) SYCL_ESIMD_FUNCTION { return a < b ? a : b; }

struct Rows { u32 bits, stride, scaleStride; };         // the packed head

inline float bf16_at(const std::byte* scales, u32 at) {
    return sycl::bit_cast<float>(u32(*reinterpret_cast<const std::uint16_t*>(scales + at)) << 16);
}

}  // namespace

// ---- grid (rows) x 64, a block of 32 columns a work item: candidates `first` on take the head rows that `source` names from `from` on.
// 0 packed rows, 1 their scales, 2 source, 3 proxy, 4 gains, 5 token of every candidate.
struct ProxyPush { Rows head; u32 first, from; };
SHIFTER_SYCL_KERNEL(draft_proxy) {
    const auto pc = d.constants<ProxyPush>();
    const auto* rows = d.binding<const std::byte>(0);
    const auto* scales = d.binding<const std::byte>(1);
    const auto* source = d.binding<const u32>(2);
    auto* proxy = d.binding<std::uint8_t>(3);
    auto* gains = d.binding<u32>(4);
    auto* map = d.binding<u32>(5);
    queue.parallel_for(shifter_sycl::range(d.groups, 64), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const u32 block = u32(it.get_local_id(2)), at = pc.first + u32(it.get_group(2)), bits = pc.head.bits;
        const u32 row = source[pc.from + u32(it.get_group(2))], from = row == kUnused ? 0 : row;
        const auto* codes = reinterpret_cast<const std::uint8_t*>(rows + std::size_t(from) * pc.head.stride + block * (bits < 8 ? 4 * bits + 2 : 32));
        int v[32], squares = 0;
        const u32 states = bits < 8 ? u32(codes[4 * bits]) | u32(codes[4 * bits + 1]) << 8 : 0;
#pragma unroll
        for (u32 i = 0; i < 32; ++i) {
            if (bits < 8) {
                const u32 bit = i * bits, state = states >> (i / 4 * 2);
                const u32 field = (u32(codes[bit / 8]) | u32(codes[bit / 8 + 1]) << 8) >> (bit % 8);
                const int code = int(field << (32 - bits)) >> (32 - bits);
                v[i] = (2 * code + int(state & 1)) << (state >> 1 & 1);
            } else v[i] = int(std::int8_t(codes[i]));
            squares += v[i] * v[i];
        }
        const float step = sycl::sqrt(float(sycl::reduce_over_group(it.get_group(), squares, sycl::plus<int>())) / float(WIDTH));
        const float inverse = step > 0 ? 1.0f / step : 1.0f;
        auto* to = proxy + std::size_t(at / 16) * BLOCK_BYTES + block * 128 + at % 16 * 4;
        int product = 0;
#pragma unroll
        for (u32 d4 = 0; d4 < 8; ++d4) {
            u32 four = 0;
#pragma unroll
            for (u32 o = 0; o < 4; ++o) {
                const int level = sycl::clamp(int(sycl::floor(float(v[4 * d4 + o]) * inverse)) + 2, 0, 3);
                four |= u32(level) << 2 * o;
                product += v[4 * d4 + o] * (2 * level - 3);
            }
            to[64 * (d4 / 4) + d4 % 4] = std::uint8_t(four);
        }
        const float square = step * step * float(WIDTH), half = 0.5f * step * float(sycl::reduce_over_group(it.get_group(), product, sycl::plus<int>()));
        // by every item: no result of a reduction may be left unread
        const float gain = 0.5f * step * (half > 0 ? sycl::sqrt(square / half) : 1.0f) * bf16_at(scales, from * pc.head.scaleStride);
        const auto put = [](u32& to, u32 value) {
            sycl::atomic_ref<u32, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::global_space>(to).store(value);
        };
        put(gains[at], sycl::bit_cast<u32>(gain));
        put(map[at], row);
    });
}

// ---- grid (hidden rows) x 4: 0 signs of the head's basis (I8 [2048]), 1 hidden rows (FP32), 2 the same in that basis, 3 as INT8 in the order of
// the product ([eight rows][64 steps][8 rows][32 columns]), 4 scale (FP32) and sum of the codes (I32) of every row.
SHIFTER_SYCL_KERNEL(draft_rotate) {
    const auto* signs = d.binding<const std::int8_t>(0);
    const auto* hidden = d.binding<const float>(1);
    auto* rotated = d.binding<float>(2);
    auto* codes = d.binding<std::int8_t>(3);
    auto* about = d.binding<u32>(4);
    queue.parallel_for(shifter_sycl::range(d.groups, 4), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        es::slm_init<64>();
        const u32 row = u32(it.get_group(2)), part = u32(it.get_local_id(2)), first = part * 512;
        es::simd<float, 512> v;
        es::simd<std::int8_t, 512> s;
#pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            v.template select<128, 1>(i * 128) = es::block_load<float, 128>(hidden + std::size_t(row) * WIDTH + first + i * 128);
            s.template select<128, 1>(i * 128) = as<std::int8_t>(es::simd<u32, 32>(es::block_load<u32, 32>(reinterpret_cast<const u32*>(signs + first + i * 128))));
        }
#pragma unroll
        for (u32 i = 0; i < 16; ++i) {
            es::simd<float, 32> x = v.template select<32, 1>(i * 32);
            const es::simd<float, 32> sign = es::simd<std::int8_t, 32>(s.template select<32, 1>(i * 32));
            v.template select<32, 1>(i * 32) = x * sign * 0.04419417382415922f;        // 1 / sqrt(512)
        }
        // butterflies: distances 256 to 32 between registers, 16 to 1 inside them
#pragma unroll
        for (u32 half = 256; half >= 16; half /= 2)
#pragma unroll
            for (u32 i = 0; i < 512; i += 16)
                if ((i & half) == 0) {
                    const VF a = v.template select<16, 1>(i), b = v.template select<16, 1>(i + half);
                    v.template select<16, 1>(i) = a + b;
                    v.template select<16, 1>(i + half) = a - b;
                }
        const VI16 lane(0, 1);
#pragma unroll
        for (u32 i = 0; i < 512; i += 16) {
            VF x = v.template select<16, 1>(i);
#pragma unroll
            for (u32 half = 8; half >= 1; half /= 2) {
                const VF other = x.iselect(VI16(lane ^ std::uint16_t(half)));
                const es::simd_mask<16> upper = (lane & std::uint16_t(half)) != 0;
                VF own = x;
                own.merge(VF(-x), upper);
                x = own + other;
            }
            v.template select<16, 1>(i) = x;
        }
        float peak = 0;
        {
            es::simd<float, 64> most = 0.0f;
#pragma unroll
            for (u32 i = 0; i < 8; ++i) most = es::max(most, es::simd<float, 64>(es::abs(es::simd<float, 64>(v.template select<64, 1>(i * 64)))));
            peak = es::hmax<float>(most);
        }
        es::slm_block_store<float, 1>(part * 4, es::simd<float, 1>(peak));
        es::fence<es::memory_kind::local>();
        es::barrier();
        const es::simd<float, 4> peaks = es::slm_block_load<float, 4>(0);
        peak = es::hmax<float>(peaks);
        const float scale = peak > 0 ? peak / 127.0f : 1.0f, inverse = 1.0f / scale;
        auto* to = codes + std::size_t(row / 8) * 8 * WIDTH + first * 8 + (row % 8) * 32;
        int sum = 0;
#pragma unroll
        for (u32 i = 0; i < 16; ++i) {
            const es::simd<float, 32> x = v.template select<32, 1>(i * 32);
            es::simd<int, 32> q = es::simd<int, 32>(es::rnde<float>(es::simd<float, 32>(x * inverse)));
            q = es::min(es::max(q, es::simd<int, 32>(-127)), es::simd<int, 32>(127));
            sum += es::reduce<int>(q, std::plus<>());
            const es::simd<std::int8_t, 32> bytes = q;
            es::block_store<u32, 8>(reinterpret_cast<u32*>(to + i * 256), as<u32>(bytes));
        }
#pragma unroll
        for (u32 i = 0; i < 4; ++i)
            es::block_store<float, 128>(rotated + std::size_t(row) * WIDTH + first + i * 128, es::simd<float, 128>(v.template select<128, 1>(i * 128)));
        es::slm_block_store<int, 1>(16 + part * 4, es::simd<int, 1>(sum));
        es::fence<es::memory_kind::local>();
        es::barrier();
        const es::simd<int, 4> sums = es::slm_block_load<int, 4>(16);
        const int all = es::reduce<int>(sums, std::plus<>());
        if (part == 0) {
            es::simd<u32, 2> out;
            out[0] = sycl::bit_cast<u32>(scale);
            out[1] = u32(all);
            es::block_store<u32, 2>(about + row * 2, out);
        }
    });
}

namespace {

// What a method takes off the score of tokens that were shown: presence once, frequency each time. The pending token counts as shown.
template<int N>
ESIMD_INLINE es::simd<float, N> penalty(const u32* counts, const u32* pass, u32 sequence, es::simd<u32, N> tokens) SYCL_ESIMD_FUNCTION {
    const es::simd<float, 2> prices = as<float>(es::simd<u32, 2>(es::block_load<u32, 2>(pass + 16 + 2 * sequence)));
    const es::simd<u32, 1> pending = es::block_load<u32, 1>(pass + 48 + sequence);
    tokens.merge(es::simd<u32, N>(0u), tokens == kUnused);
    es::simd<u32, N> times = es::gather<u32, N>(counts, es::simd<u32, N>(tokens * 4u));
    times.merge(es::simd<u32, N>(times + 1u), tokens == u32(pending[0]));
    es::simd<float, N> all = es::simd<float, N>(times) * float(prices[1]);
    all.merge(es::simd<float, N>(all + float(prices[0])), times != 0u);
    return all;
}

// The `KEEP` best of `N` candidates, best first; masked ones have the score LOWEST and come out as such. `names(i)`: tokens 32 i to 32 i + 31.
template<int N, class Names>
ESIMD_INLINE void take_best(es::simd<float, N>& values, const Names& names, es::simd<float, KEEP>& best, es::simd<u32, KEEP>& named) SYCL_ESIMD_FUNCTION {
    static_assert(N % 32 == 0 && N <= 1024);
    constexpr int PARTS = N / 32;
    es::simd<float, PARTS> most;                             // of every 32 values, and the lowest token that has it
    es::simd<u32, PARTS> whose;
    const auto look = [&](u32 part) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
        const es::simd<float, 32> own = values.template select<32, 1>(part * 32);
        const float top = es::hmax<float>(own);
        es::simd<u32, 32> equal = names(part);
        equal.merge(es::simd<u32, 32>(kUnused), own != top);
        most.template select<1, 1>(part) = top;
        whose.template select<1, 1>(part) = es::hmin<u32>(equal);
    };
#pragma unroll
    for (int i = 0; i < PARTS; ++i) look(i);
#pragma unroll 1
    for (u32 r = 0; r < KEEP; ++r) {
        const float top = es::hmax<float>(most);
        es::simd<u32, PARTS> equal = whose;
        equal.merge(es::simd<u32, PARTS>(kUnused), most != top);
        const u32 token = es::hmin<u32>(equal);
        best.template select<1, 1>(r) = top;
        named.template select<1, 1>(r) = token;
        es::simd<std::uint16_t, 32> hits = std::uint16_t(0);
        hits.template select<PARTS, 1>(0) = es::merge(es::simd<std::uint16_t, PARTS>(1), es::simd<std::uint16_t, PARTS>(0), equal == token);
        const u32 part = lesser(u32(es::fbl(es::pack_mask(es::simd_mask<32>(hits)))), u32(PARTS - 1));
        es::simd<float, 32> own = values.template select<32, 1>(part * 32);
        const es::simd<u32, 32> ownTokens = names(part);
        own.merge(es::simd<float, 32>(LOWEST), ownTokens == token);
        values.template select<32, 1>(part * 32) = own;
        look(part);
    }
}

// `slots`: parts of a hidden row, those of the base and of one seat's context rows.
struct ScreenPush { u32 chunks, tokens, each, slots, first, counted; };

// ---- grid (chunks of 512 candidate rows) x 32, 16 rows a thread: the chunks of the base, then two of context rows for each sequence.
// 0 proxy, 1 gains, 2 tokens, 3 hidden rows in INT8, 4 their facts, 5 out: `slots` parts a hidden row, the best 32 scores and tokens of a chunk, and
// after those of 32 hidden rows the largest score of every chunk and its softmax sum relative to that; 6 the pass, 7 how often each token was shown
// (for the sequence `first`, whose rows are then the only ones of the dispatch). EIGHTS: groups of eight hidden rows that share one read of the proxy.
template<u32 EIGHTS>
void screen(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto pc = d.constants<ScreenPush>();
    const auto* proxy = d.binding<const std::byte>(0);
    const auto* gains = d.binding<const u32>(1);
    const auto* map = d.binding<const u32>(2);
    const auto* codes = d.binding<const std::byte>(3);
    const auto* about = d.binding<const u32>(4);
    auto* out = d.binding<u32>(5);
    const auto* pass = d.binding<const u32>(6);
    const auto* counts = d.binding<const u32>(7);
    queue.parallel_for(shifter_sycl::range(d.groups, THREADS), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        es::slm_init<EIGHTS * 8 * CHUNK * 4>();
        namespace xmx = es::xmx;
        const u32 group = u32(it.get_group(2)), thread = u32(it.get_local_id(2));
        const bool own = group >= pc.chunks;                 // the context rows of one sequence
        u32 sequence = pc.first, chunk = group, part = group;   // chunk: of the proxy, part: of the hidden row
        if (own) {
            const u32 later = group - pc.chunks;
            sequence = pc.first + later / (CONTEXT / CHUNK);
            const es::simd<u32, 1> seat = es::block_load<u32, 1>(pass + sequence);
            part = pc.chunks + later % (CONTEXT / CHUNK);
            chunk = part + u32(seat[0]) * (CONTEXT / CHUNK);
        }
        const u32 first = chunk * CHUNK;
        const u32 row = first + thread * 16;
        const u32* weights = reinterpret_cast<const u32*>(proxy + std::size_t(row / 16) * BLOCK_BYTES);
        const u32* input = reinterpret_cast<const u32*>(codes);
        es::simd<int, 128> acc[EIGHTS];
#pragma unroll
        for (u32 g = 0; g < EIGHTS; ++g) acc[g] = 0;
        es::simd<u32, 128> w = es::block_load<u32, 128>(weights), next;
#pragma unroll 1
        for (u32 s = 0; s < STEPS; s += 4) {
            const u32 after = s + 4 < STEPS ? s + 4 : s;
            next = es::block_load<u32, 128>(weights + after * 32);
#pragma unroll
            for (u32 g = 0; g < EIGHTS; ++g) {
                es::simd<u32, 256> x;
                x.template select<128, 1>(0) = es::block_load<u32, 128>(input + (g * 8 * WIDTH + s * 256) / 4);
                x.template select<128, 1>(128) = es::block_load<u32, 128>(input + (g * 8 * WIDTH + s * 256) / 4 + 128);
#pragma unroll
                for (u32 i = 0; i < 4; ++i) {
                    const es::simd<u32, 32> b = w.template select<32, 1>(i * 32);
                    const es::simd<std::int8_t, 256> a = as<std::int8_t>(es::simd<u32, 64>(x.template select<64, 1>(i * 64)));
                    acc[g] = xmx::dpas<8, 8, int, int, u32, std::int8_t, xmx::dpas_argument_type::u2, xmx::dpas_argument_type::s8>(acc[g], b, a);
                }
            }
            w = next;
        }
        settle(w);
        const VF gain = as<float>(VU(es::block_load<u32, 16>(gains + row)));
        const VU tokens = es::block_load<u32, 16>(map + row);
        const es::simd_mask<16> unused = tokens == kUnused;
        VF bias = 0.0f;
        if (pc.counted != 0) bias = penalty<16>(counts, pass, sequence, tokens);
#pragma unroll
        for (u32 g = 0; g < EIGHTS; ++g) {
            const es::simd<u32, 16> facts = es::block_load<u32, 16>(about + g * 16);
#pragma unroll
            for (u32 t = 0; t < 8; ++t) {
                const es::simd<int, 16> sum = acc[g].template select<16, 1>(t * 16);
                const float scale = sycl::bit_cast<float>(u32(facts[2 * t]));
                VF score = es::simd<float, 16>(es::simd<int, 16>(sum * 2 - int(facts[2 * t + 1]) * 3)) * gain * scale - bias;
                score.merge(VF(LOWEST), unused);
                es::slm_block_store<float, 16>(((g * 8 + t) * CHUNK + thread * 16) * 4, score);
            }
        }
        es::fence<es::memory_kind::local>();
        es::barrier();
        const bool one = own || pc.counted != 0;             // the hidden rows of one sequence only
        const u32 token = one ? sequence * pc.each + thread : thread;
        if (thread < (one ? pc.each : pc.tokens) && token < EIGHTS * 8) {
            es::simd<float, CHUNK> values;
            es::simd<float, CHUNK / 64> tops;
#pragma unroll
            for (u32 i = 0; i < CHUNK / 64; ++i) {
                const es::simd<float, 64> some = es::slm_block_load<float, 64>((token * CHUNK + i * 64) * 4);
                values.template select<64, 1>(i * 64) = some;
                tops.template select<1, 1>(i) = es::hmax<float>(some);
            }
            const float most = es::hmax<float>(tops);
            float sum = 0;
#pragma unroll
            for (u32 i = 0; i < CHUNK / 32; ++i) {
                const es::simd<float, 32> some = values.template select<32, 1>(i * 32);
                es::simd<float, 32> share = es::exp(es::simd<float, 32>(some - most));
                share.merge(es::simd<float, 32>(0.0f), some == LOWEST);
                sum += es::reduce<float>(share, std::plus<>());
            }
            es::simd<float, KEEP> best;
            es::simd<u32, KEEP> named;
            take_best<CHUNK>(values, [&](u32 i) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
                es::simd<u32, 32> some = es::block_load<u32, 32>(map + first + i * 32);
                settle(some);
                return some;
            }, best, named);
            const u32 slot = token * pc.slots + part;
            es::block_store<u32, KEEP>(out + std::size_t(slot) * 2 * KEEP, as<u32>(best));
            es::block_store<u32, KEEP>(out + std::size_t(slot) * 2 * KEEP + KEEP, named);
            es::simd<float, 2> facts;
            facts.template select<1, 1>(0) = most;
            facts.template select<1, 1>(1) = sum;
            es::block_store<float, 2>(reinterpret_cast<float*>(out) + std::size_t(32 * pc.slots) * 2 * KEEP + slot * 2, facts);
        }
    });
}

template<int N> ESIMD_INLINE es::simd<u32, N> load_words(const u32* from) SYCL_ESIMD_FUNCTION {
    if constexpr (N == 128 || N == 64 || N == 32 || N == 16 || N == 8) return es::block_load<u32, N>(from);
    else {
        constexpr int First = N > 64 ? 64 : N > 32 ? 32 : N > 16 ? 16 : 8;
        es::simd<u32, N> all;
        all.template select<First, 1>(0) = es::block_load<u32, First>(from);
        all.template select<N - First, 1>(First) = load_words<N - First>(from + First);
        return all;
    }
}

template<class F> ESIMD_INLINE void each_group(F&& f) SYCL_ESIMD_FUNCTION {
    f(std::integral_constant<int, 0>{}); f(std::integral_constant<int, 1>{}); f(std::integral_constant<int, 2>{}); f(std::integral_constant<int, 3>{});
    f(std::integral_constant<int, 4>{}); f(std::integral_constant<int, 5>{}); f(std::integral_constant<int, 6>{}); f(std::integral_constant<int, 7>{});
}

// The product of a packed head row with a hidden row in its basis, FP32, without the row's scale.
template<int BITS>
ESIMD_INLINE float exact(const u32* row, const float* hidden) SYCL_ESIMD_FUNCTION {
    namespace sq = shifter_native::ops::sycl_backend;
    constexpr int BLOCK = BITS < 8 ? 4 * BITS + 2 : 32, WORDS = BLOCK * 16 / 4;
    VF sum = 0.0f;
#pragma unroll 1
    for (u32 part = 0; part < 4; ++part) {                    // 16 blocks of 32 columns, a block a lane
        es::simd<u32, WORDS> words = load_words<WORDS>(row + part * WORDS);
        auto bytes = words.template bit_cast_view<std::uint8_t>();
        es::simd<float, 512> x;
#pragma unroll
        for (u32 i = 0; i < 4; ++i) x.template select<128, 1>(i * 128) = es::block_load<float, 128>(hidden + part * 512 + i * 128);
        const auto byte = [&](int at) SYCL_ESIMD_FUNCTION { return VU(es::simd<std::uint8_t, 16>(bytes.template select<16, BLOCK>(at))); };
        each_group([&](auto index) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
            constexpr int G = decltype(index)::value, bit = 4 * BITS * G, at = bit / 8;
            VU four = byte(at) | (byte(at + 1) << 8) | (byte(at + 2) << 16);
            if constexpr (4 * BITS + bit % 8 > 24) four |= byte(at + 3) << 24;
            if constexpr (BITS < 8) {
                const VU state = (byte(4 * BITS + G / 4) >> (2 * (G % 4))) & 3u;
                four = sq::sq_weights<BITS>(sq::sq_spread<BITS>(VU(four >> (bit % 8))), state);
            }
            es::simd<std::int8_t, 64> codes = as<std::int8_t>(four);
#pragma unroll
            for (int e = 0; e < 4; ++e)
                sum += VF(es::simd<std::int8_t, 16>(codes.template select<16, 4>(e))) * VF(x.template select<16, 32>(4 * G + e));
        });
    }
    return es::reduce<float>(sum, std::plus<>());
}

struct RefinePush { Rows head; u32 slots, first, out, span, sequence, counted; };

// ---- grid (hidden rows) x 32, a candidate a thread: hidden rows `first` on of a pass, those of one sequence. 0 packed rows, 1 their scales, 2 out:
// `span` rows of `out` scores, then as many tokens, best first; 3 hidden rows in the head's basis, 4 what draft_screen left, 5 two words for every
// hidden row of the pass: the best token and its share; 6 how often each token was shown, 7 the pass.
template<int BITS>
void refine(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto pc = d.constants<RefinePush>();
    const auto* rows = d.binding<const std::byte>(0);
    const auto* scales = d.binding<const std::byte>(1);
    auto* out = d.binding<u32>(2);
    const auto* hidden = d.binding<const float>(3);
    const auto* parts = d.binding<const u32>(4);
    auto* picked = d.binding<u32>(5);
    const auto* counts = d.binding<const u32>(6);
    const auto* pass = d.binding<const u32>(7);
    queue.parallel_for(shifter_sycl::range(d.groups, THREADS), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        constexpr u32 First = 16, Most = 36, Batch = 9, Screened = First * 256, Named = Screened + 128, Exact = Named + 128;     // shared memory: First lists, then the best
        es::slm_init<Exact + 128>();
        const u32 index = u32(it.get_group(2)), token = pc.first + index, thread = u32(it.get_local_id(2));
        const u32* mine = parts + std::size_t(token) * pc.slots * 2 * KEEP;
        const u32 each = (pc.slots + First - 1) / First;
        if (thread < First) {
            es::simd<float, KEEP> best = LOWEST;
            es::simd<u32, KEEP> named = kUnused;
#pragma unroll 1
            for (u32 start = 0; start < Most; start += Batch) {
                if (start >= each) break;
                es::simd<float, (Batch + 1) * KEEP> values = LOWEST;
                es::simd<u32, (Batch + 1) * KEEP> tokens = kUnused;
                values.template select<KEEP, 1>(0) = best;
                tokens.template select<KEEP, 1>(0) = named;
#pragma unroll
                for (u32 i = 0; i < Batch; ++i) {
                    const u32 slot = thread * each + start + i;
                    if (start + i < each && slot < pc.slots) {
                        values.template select<KEEP, 1>((i + 1) * KEEP) = as<float>(es::simd<u32, KEEP>(es::block_load<u32, KEEP>(mine + slot * 2 * KEEP)));
                        tokens.template select<KEEP, 1>((i + 1) * KEEP) = es::block_load<u32, KEEP>(mine + slot * 2 * KEEP + KEEP);
                    }
                }
                take_best<(Batch + 1) * KEEP>(values, [&](u32 i) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION { es::simd<u32, 32> some = tokens.template select<32, 1>(i * 32); return some; }, best, named);
            }
            es::slm_block_store<float, KEEP>(thread * 256, best);
            es::slm_block_store<u32, KEEP>(thread * 256 + 128, named);
        }
        es::fence<es::memory_kind::local>();
        es::barrier();
        if (thread == 0) {
            es::simd<float, First * KEEP> values;
            es::simd<u32, First * KEEP> tokens;
#pragma unroll
            for (u32 i = 0; i < First; ++i) {
                values.template select<KEEP, 1>(i * KEEP) = es::slm_block_load<float, KEEP>(i * 256);
                tokens.template select<KEEP, 1>(i * KEEP) = es::slm_block_load<u32, KEEP>(i * 256 + 128);
            }
            es::simd<float, KEEP> best;
            es::simd<u32, KEEP> named;
            take_best<First * KEEP>(values, [&](u32 i) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION { es::simd<u32, 32> some = tokens.template select<32, 1>(i * 32); return some; }, best, named);
            es::slm_block_store<float, KEEP>(Screened, best);
            es::slm_block_store<u32, KEEP>(Named, named);
        }
        es::fence<es::memory_kind::local>();
        es::barrier();
        es::simd<float, 1> screened = es::slm_block_load<float, 1>(Screened + thread * 4);
        es::simd<u32, 1> named = es::slm_block_load<u32, 1>(Named + thread * 4);
        settle(named);
        float value = LOWEST;
        if (float(screened[0]) > LOWEST) {
            const u32 row = named[0], at = row * pc.head.scaleStride;
            value = exact<BITS>(reinterpret_cast<const u32*>(rows + std::size_t(row) * pc.head.stride), hidden + std::size_t(token) * WIDTH);
            const es::simd<u32, 1> word = es::block_load<u32, 1>(reinterpret_cast<const u32*>(scales) + (at >> 2));
            value *= sycl::bit_cast<float>((u32(word[0]) >> ((at & 3u) * 8u)) << 16);
            if (pc.counted != 0) {
                const es::simd<float, 1> less = penalty<1>(counts, pass, pc.sequence, named);
                value -= float(less[0]);
            }
        }
        es::slm_block_store<float, 1>(Exact + thread * 4, es::simd<float, 1>(value));
        es::fence<es::memory_kind::local>();
        es::barrier();
        if (thread == 0) {
            es::simd<float, KEEP> score = es::slm_block_load<float, KEEP>(Exact);
            es::simd<u32, KEEP> id = es::slm_block_load<u32, KEEP>(Named);
            const es::simd<float, KEEP> before = es::slm_block_load<float, KEEP>(Screened);
            const es::simd_mask<KEEP> empty = before == LOWEST;
            const float best = es::hmax<float>(score);
            // the softmax sum relative to `best`: the chunks' sums, the refined rows' screened terms exchanged for exact ones
            const float* sums = reinterpret_cast<const float*>(parts) + std::size_t(32 * pc.slots) * 2 * KEEP + token * pc.slots * 2;
            float rest = 0;
#pragma unroll 1
            for (u32 slot = 0; slot < 512; slot += 2) {
                if (slot >= pc.slots) break;
                es::simd<float, 4> two = es::block_load<float, 4>(sums + slot * 2);
                const es::simd<float, 2> top = two.template select<2, 2>(0), sum = two.template select<2, 2>(1);
                es::simd<float, 2> share = sum * es::exp(es::simd<float, 2>(top - best));
                share.merge(es::simd<float, 2>(0.0f), top == LOWEST);
                rest += es::reduce<float>(share, std::plus<>());
            }
            es::simd<float, KEEP> now = es::exp(es::simd<float, KEEP>(score - best)), old = es::exp(es::simd<float, KEEP>(before - best));
            now.merge(es::simd<float, KEEP>(0.0f), empty);
            old.merge(es::simd<float, KEEP>(0.0f), empty);
            rest -= es::reduce<float>(old, std::plus<>());
            const float total = (rest > 0 ? rest : 0.0f) + es::reduce<float>(now, std::plus<>());
            id.merge(es::simd<u32, KEEP>(kUnused), empty);
            u32* to = out + std::size_t(index) * pc.out;
            u32 first = 0;
#pragma unroll 1
            for (u32 r = 0; r < KEEP; ++r) {
                const float top = es::hmax<float>(score);
                es::simd<u32, KEEP> equal = id;
                equal.merge(es::simd<u32, KEEP>(kUnused), score != top);
                const u32 lowest = es::hmin<u32>(equal), shown = lowest == kUnused ? 0 : lowest;
                if (r == 0) first = shown;
                if (r < pc.out) {
                    es::block_store<u32, 1>(to + r, es::simd<u32, 1>(sycl::bit_cast<u32>(top)));
                    es::block_store<u32, 1>(to + pc.span * pc.out + r, es::simd<u32, 1>(shown));
                }
                score.merge(es::simd<float, KEEP>(LOWEST), equal == lowest);
            }
            es::simd<u32, 2> facts;
            facts.template select<1, 1>(0) = first;
            facts.template select<1, 1>(1) = sycl::bit_cast<u32>(best > LOWEST ? 1.0f / total : 1.0f);
            es::block_store<u32, 2>(picked + token * 2, facts);
        }
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(draft_screen) {
    const auto tokens = d.constants<ScreenPush>().tokens;
    if (tokens <= 8) screen<1>(queue, d);
    else if (tokens <= 16) screen<2>(queue, d);
    else screen<4>(queue, d);
}

SHIFTER_SYCL_KERNEL(draft_refine) {
    switch (d.constants<RefinePush>().head.bits) {
        case 4: return refine<4>(queue, d);
        case 5: return refine<5>(queue, d);
        case 6: return refine<6>(queue, d);
        case 8: return refine<8>(queue, d);
        default: throw std::invalid_argument("The draft head reads output heads of 4, 5, 6 and 8 bits.");
    }
}
