// The full-attention layer of a narrow window, in the launches and the order of the Radiance-derived engine (see attention.h).
#include "shifter/kernels/hip/pass/attention.h"
#include "attention-kernels.cuh"
#include "attention-select.cuh"
#include "dense-a8-persist.hip"

namespace shifter_native::ops::pass {
namespace {
// r4d_decode_splits for two key heads: 256 workgroups up to 32 query vectors a head, 128 above. With `most_keys` one tile each instead.
static_assert(shifter_pass_attention::kMaxSplits * shifter_pass_attention::kKvHeads % shifter_pass_attention::kTileWaves == 0);
static_assert(kMostKeys == shifter_pass_attention::kMaxSplits * shifter_pass_attention::kTile && kEveryKey == shifter_pass_attention::kReach);
constexpr int context_splits(int rows, int most_keys) {
    using shifter_pass_attention::kTile;
    if (most_keys > kEveryKey) return shifter_pass_attention::kMaxSplits;
    if (most_keys) return most_keys <= 64 * kTile ? 64 : most_keys <= 128 * kTile ? 128 : shifter_pass_attention::kMaxSplits;
    return rows <= 4 ? 128 : 64;
}
struct AttentionScratch {
    unsigned short *index, *query_gate, *key, *value, *query, *partial, *merged, *attended;
    unsigned short* rotated;                        // BF16 rows for SQ9: of the input, later of the gated heads
    float2* stats;
    unsigned short* index_query;                    // from here on only where rows choose their blocks
    float* scores;                                  // a row every `stride`: rows beside each other start in different memory channels
    std::int64_t* list;
    int *last, stride;
    std::size_t bytes;
    AttentionScratch(void* p, int rows, int split_count, int most_keys) {
        using namespace shifter_pass_attention;
        auto* at = static_cast<unsigned char*>(p);
        const auto take = [&](std::size_t n) { auto* r = at; at += (n + 255) & ~std::size_t(255); return r; };
        const auto r = std::size_t(rows), splits = std::size_t(split_count);
        index = reinterpret_cast<unsigned short*>(take(r * kIndexWidth * 2));
        query_gate = reinterpret_cast<unsigned short*>(take(r * kQueryGate * 2));
        key = reinterpret_cast<unsigned short*>(take(r * kKeyValue * 2));
        value = reinterpret_cast<unsigned short*>(take(r * kKeyValue * 2));
        query = reinterpret_cast<unsigned short*>(take(r * kInner * 2));
        partial = reinterpret_cast<unsigned short*>(take(r * kInner * splits * 2));
        stats = reinterpret_cast<float2*>(take(r * kHeads * splits * sizeof(float2)));
        merged = reinterpret_cast<unsigned short*>(take(r * kInner * 2));
        attended = reinterpret_cast<unsigned short*>(take(r * kInner * 2));
        rotated = reinterpret_cast<unsigned short*>(take(r * kInner * 2));
        const std::size_t chosen = most_keys > kEveryKey ? r : 0;
        stride = (most_keys / kRatio + 15) / 16 * 16 + 64;
        index_query = reinterpret_cast<unsigned short*>(take(chosen * kIndexHeads * kIndexDim * 2));
        scores = reinterpret_cast<float*>(take(chosen * stride * sizeof(float)));
        list = reinterpret_cast<std::int64_t*>(take(chosen * kListed * sizeof(std::int64_t)));
        last = reinterpret_cast<int*>(take(chosen * sizeof(int)));
        bytes = std::size_t(at - static_cast<unsigned char*>(p));
    }
};
}

#if !SHIFTER_HIP_ROW_SCALES
std::size_t attention_scratch_bytes(int sequences, int rows, int most_keys) {
    return AttentionScratch(nullptr, sequences * rows, context_splits(rows, most_keys), most_keys).bytes;
}
#else
namespace row_scale {
#endif

hipError_t attention(const AttentionWeights& w, const AttentionWindow* windows, int sequences, int width, int most_keys, void* scratch,
                     hipStream_t stream) {
    namespace P = shifter_pass_attention;
    using B = __hip_bfloat16;
    const int rows = sequences * width, splits = context_splits(width, most_keys);
    if (sequences < 1 || width < 1 || rows > 8 || most_keys < 0) return hipErrorInvalidValue;
    const bool chosen = most_keys > kEveryKey;
    if (windows[0].tree && !most_keys) return hipErrorNotSupported;       // the partitions must be single tiles
    const AttentionScratch s(scratch, rows, splits, most_keys);
    const auto* x = static_cast<const unsigned short*>(windows[0].input);
    const bool floating = float_encoding(w.code), sq9 = w.code == PackedRowEncoding::SQ9;
#if !SHIFTER_HIP_ROW_SCALES
    if (floating) return hipErrorInvalidValue;
#endif
    int rc = R4D_EMIT(stream, (P::index_projection<r4dchain>), dim3(P::kIndexWidth / 16),
                      dim3(P::kIndexSlices * 32), 0, x, static_cast<const unsigned short*>(w.index), s.index, rows);
    // query|gate, key, value: rows 0, 8,192 and 8,704 of the joined codes.
    const auto project = [&](int first, int n, unsigned short* out) {
        if (!rc) R4D_BESIDE(stream);
        if (!rc) rc = emit_dense_a8(stream, true, rows, n, P::kWidth, reinterpret_cast<const B*>(x), w.input_signs,
                                    w.input + std::size_t(first) * P::kWidth, static_cast<const B*>(w.input_scales) + first, reinterpret_cast<B*>(out));
    };
    if (floating) {
        if (!rc && sq9) R4D_BESIDE(stream);
        if (!rc && sq9) rc = any::emit_rotate_rows(stream, x, w.input_signs, s.rotated, P::kWidth, rows);
        if (!rc && !sq9) R4D_BESIDE(stream);
        if (!rc) rc = any::emit_float_dense(stream, w.code, sq9 ? s.rotated : x, P::kWidth,
                                            {{w.rows[0], w.rows[1], w.rows[2]}, {P::kQueryGate, P::kKeyValue, P::kKeyValue},
                                             {s.query_gate, s.key, s.value}, {P::kQueryGate, P::kKeyValue, P::kKeyValue}}, rows);
    } else {
    // The two small ones first: behind the wide one they would wait until its blocks are all on the card.
    project(P::kQueryGate, P::kKeyValue, s.key);
    project(P::kQueryGate + P::kKeyValue, P::kKeyValue, s.value);
    project(0, P::kQueryGate, s.query_gate);
    }
    // From two rows: the first 4 MiB of the output projection's codes, read beside the two short kernels in front of it.
    if (!rc && rows >= 2) R4D_BESIDE(stream);
    if (!rc && rows >= 2) rc = R4D_EMIT(stream, (P::prefetch<r4dchain>), dim3(32), dim3(256), 0, reinterpret_cast<const int4*>(w.output),
                                        std::size_t(4 << 20) / 16);
    // One launch a window; those of the other sequences read and write nothing of the first one's.
    const auto each = [&](bool beside, auto&& launch) {
        for (int i = 0; i < sequences && !rc; ++i) {
            const auto& a = windows[i];
            const P::Cache cache{a.pages, static_cast<std::int8_t*>(a.key_codes), static_cast<std::int8_t*>(a.value_codes),
                                 static_cast<std::uint16_t*>(a.key_scales), static_cast<std::uint16_t*>(a.value_scales)};
            if (beside || i) R4D_BESIDE(stream);
            rc = launch(a, cache, std::size_t(i) * width);
        }
    };
    each(false, [&](const AttentionWindow& a, const P::Cache& cache, std::size_t at) {
        return R4D_EMIT(stream, (P::prologue<r4dchain>), dim3(width, P::kHeads + P::kKvHeads), dim3(P::kDim), 0,
                        reinterpret_cast<const B*>(s.query_gate + at * P::kQueryGate), reinterpret_cast<const B*>(s.key + at * P::kKeyValue),
                        reinterpret_cast<const B*>(s.value + at * P::kKeyValue), static_cast<const B*>(w.q_gain),
                        static_cast<const B*>(w.k_gain), a.positions, a.depths ? a.depths : a.positions, cache, reinterpret_cast<std::uint32_t*>(s.query + at * P::kInner), width, a.eps);
    });
    // The indexer's stores: in front of the scores of rows that choose, which read the blocks this window completes.
    const auto index_store = [&](const AttentionWindow& a, const P::Cache&, std::size_t at) {
        return R4D_EMIT(stream, (P::index_store<r4dchain>), dim3(width), dim3(P::kIndexDim), 0, s.index + at * P::kIndexWidth, a.positions,
                        static_cast<const unsigned short*>(w.index_k_gain), static_cast<unsigned short*>(a.index_ring), a.ring,
                        static_cast<std::int8_t*>(a.index_blocks), static_cast<__half*>(a.index_scales), a.theta, a.eps);
    };
    if (chosen) {
        const auto places = [](const AttentionWindow& a) { return a.depths ? a.depths : a.positions; };      // in the text
        each(true, index_store);
        if (!rc) R4D_BESIDE(stream);
        if (!rc) rc = R4D_EMIT(stream, (P::index_query<r4dchain>), dim3(rows), dim3(P::kIndexHeads * 32), 0, s.index, places(windows[0]),
                               static_cast<const unsigned short*>(w.index_q_gain), s.index_query, windows[0].theta, windows[0].eps);
        each(false, [&](const AttentionWindow& a, const P::Cache&, std::size_t at) {
            const dim3 grid((std::max(a.most_keys / P::kRatio, 1) + P::kScoredKeys - 1) / P::kScoredKeys);
#define SCORE(G) R4D_EMIT(stream, (P::index_score<r4dchain, G>), grid, dim3(P::kScoredKeys / 16 * 32), 0, \
                          s.index_query + at * (P::kIndexHeads * P::kIndexDim), static_cast<const std::int8_t*>(a.index_blocks), \
                          static_cast<const std::uint16_t*>(a.index_scales), places(a), s.scores + at * s.stride, width, s.stride)
            return width <= 4 ? SCORE(1) : SCORE(2);
#undef SCORE
        });
        each(false, [&](const AttentionWindow& a, const P::Cache& cache, std::size_t at) {
            const int blocks = a.most_keys / P::kRatio;
#define CHOOSE(T, R) R4D_EMIT(stream, (P::choose<r4dchain, T, R>), dim3(width), dim3(T), 0, s.scores + at * s.stride, places(a), cache.pages, \
                              s.list + at * P::kListed, s.last + at, s.stride)
            return blocks <= 4096 ? CHOOSE(256, 1) : blocks <= 16384 ? CHOOSE(1024, 1) : blocks <= 65536 ? CHOOSE(1024, 4) : CHOOSE(1024, 0);
#undef CHOOSE
        });
    }
    each(false, [&](const AttentionWindow& a, const P::Cache& cache, std::size_t at) {
        if (chosen && a.tree) {
            const int status = R4D_EMIT(stream, (P::attend_chosen_tree<r4dchain>), dim3(width, splits * P::kKvHeads / P::kTileWaves), dim3(P::kTileWaves * 32), 0,
                                        s.query + at * P::kInner, cache, s.last + at, s.list + at * P::kListed, a.tree, s.partial + at * P::kInner * splits,
                                        s.stats + at * P::kHeads * splits, splits);
            if (status || width < 3) return status;
            R4D_BESIDE(stream);
            return R4D_EMIT(stream, (P::attend_chosen_side<r4dchain>), dim3(width - 2), dim3(P::kTileWaves * 32), 0, s.query + at * P::kInner, cache, s.last + at,
                            s.list + at * P::kListed, a.positions, a.tree, s.partial + at * P::kInner * splits, s.stats + at * P::kHeads * splits, splits);
        }
        if (chosen)
            return R4D_EMIT(stream, (P::attend_chosen<r4dchain>), dim3(width, splits * P::kKvHeads / P::kTileWaves), dim3(P::kTileWaves * 32), 0, s.query + at * P::kInner, cache,
                            s.last + at, s.list + at * P::kListed, s.partial + at * P::kInner * splits, s.stats + at * P::kHeads * splits, splits);
#define ATTEND(W) R4D_EMIT(stream, (P::attend<r4dchain, W>), dim3(splits * P::kKvHeads), dim3(32 * W), 0, s.query + at * P::kInner, cache, \
                           a.positions, s.partial + at * P::kInner * splits, s.stats + at * P::kHeads * splits, width, splits)
        if (a.tree) {
#define ATTEND_TREE(W) R4D_EMIT(stream, (P::attend_tree<r4dchain, W>), dim3(splits * P::kKvHeads), dim3(32 * W), 0, s.query + at * P::kInner, cache, \
                                a.positions, s.partial + at * P::kInner * splits, s.stats + at * P::kHeads * splits, width, splits, a.tree)
            int status = width <= 2 ? ATTEND_TREE(1) : width <= 4 ? ATTEND_TREE(2) : width <= 6 ? ATTEND_TREE(3) : ATTEND_TREE(4);
#undef ATTEND_TREE
            if (status || width < 3) return status;
            // Beside it, the tiles in which the rows off the likeliest path have keys of their own.
            R4D_BESIDE(stream);
            return R4D_EMIT(stream, (P::attend_side<r4dchain>), dim3(width - 2), dim3(P::kTileWaves * 32), 0, s.query + at * P::kInner, cache,
                            a.positions, a.tree, s.partial + at * P::kInner * splits, s.stats + at * P::kHeads * splits, splits);
        }
        return width <= 2 ? ATTEND(1) : width <= 4 ? ATTEND(2) : width <= 6 ? ATTEND(3) : ATTEND(4);
#undef ATTEND
    });
    each(false, [&](const AttentionWindow& a, const P::Cache&, std::size_t at) {
        return R4D_EMIT(stream, (P::combine<r4dchain>), dim3(width * P::kHeads), dim3(P::kDim), 0, s.partial + at * P::kInner * splits,
                        s.stats + at * P::kHeads * splits, chosen ? s.last + at : a.depths ? a.depths : a.positions, s.merged + at * P::kInner, width, splits);
    });
    if (!chosen) each(true, index_store);       // deferred behind the attention: nothing in a dense layer reads them
    if (!rc) rc = R4D_EMIT(stream, (P::gate<r4dchain>), dim3(rows * P::kHeads), dim3(64), 0, s.query_gate, s.merged, s.attended);
    if (!rc && sq9) rc = any::emit_rotate_rows(stream, s.attended, w.output_signs, s.rotated, P::kInner, rows);
    if (!rc && floating)
        rc = any::emit_float_dense(stream, w.code, sq9 ? s.rotated : s.attended, P::kInner, {{w.rows[3]}, {P::kWidth}, {windows[0].output}, {P::kWidth}}, rows);
    else if (!rc) rc = emit_dense_a8(stream, true, rows, P::kWidth, P::kInner, reinterpret_cast<const B*>(s.attended), w.output_signs, w.output,
                                static_cast<const B*>(w.output_scales), static_cast<B*>(windows[0].output));
    return rc ? hipErrorLaunchFailure : hipSuccess;
}
#if SHIFTER_HIP_ROW_SCALES
} // namespace row_scale
#endif
} // namespace shifter_native::ops::pass
