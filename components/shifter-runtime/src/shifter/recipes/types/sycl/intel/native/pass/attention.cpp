#include "shifter/native/host/window_tree.h"
#include "attention.h"

#include "bindings.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace shifter_sycl::native::pass {
namespace {

using namespace detail;

constexpr u32 kHeads = kAttentionHeads, kKv = kAttentionKvHeads, kQG = 2 * kAttentionInner, kKV = kKv * kAttentionHeadWidth;
constexpr u32 kPartial = 260, kMaxSplits = 64, kMaxSelected = 512;          // floats of a split's record; attn_split, selectQsaBlocks

// The constants of the present kernels.
struct IndexPrepare { u32 rows, frontier, ring_rows, rotary; float theta, epsilon; u32 tree; };
struct IndexCommit { u32 first, count, ring_rows, ratio, rotary; float theta, epsilon; };
struct IndexScore { u32 rows, blocks, stride; };
struct IndexSelect { u32 rows, stride, blocks, ratio, budget, limit; };
struct Prepare { u32 heads, kv_heads, frontier, rotary; float theta, epsilon; u32 tree; };
struct Append { u32 heads, kv_heads, tokens, frontier, list_stride, list_capacity; };
struct Split { u32 heads, kv_heads, tokens, frontier, list_stride, list_capacity, chunk, splits, tree, start; };

u32 score_stride(const AttentionPlan& p) { return (p.blocks + 1) & ~1u; }

struct Scratch {
    float *index, *norm, *positions, *queries, *meta, *scores, *selection, *rotated, *qg, *k, *v, *query, *key, *gate, *partials, *attended, *turned;
    std::size_t floats = 0;
    Scratch() = default;
    Scratch(float* at, u64 rows, const AttentionPlan& p) {
        const auto take = [&](u64 n) { float* x = at ? at + floats : nullptr; floats += (rows * n + 63) & ~u64(63); return x; };
        index = take(kIndexRows); norm = take(4 * 64); positions = take(1);
        queries = take(p.sparse ? 4 * 32 : 0); meta = take(p.sparse ? 12 : 0); scores = take(p.sparse ? score_stride(p) : 0); selection = take(p.stride);
        rotated = take(kAttentionWidth); qg = take(kQG); k = take(kKV); v = take(kKV);
        query = take(kAttentionInner); key = take(kKV); gate = take(kAttentionInner);
        partials = take(u64(kHeads) * p.splits * kPartial); attended = take(kAttentionInner); turned = take(kAttentionInner);
    }
};

// What every launch of the half layer is told; each entry binds what its kernel reads.
struct Args {
    AttentionWindow w;
    AttentionPlan p;
    Scratch s;
    const float *q_gain, *k_gain, *index_q_gain;
    const std::byte* index_k_gain;
};
u64 cache_words(const AttentionWindow& w) { return u64((w.capacity + kPagePositions - 1) / kPagePositions) * kPagePositions * kKv * kCacheWords; }
u64 page_count(const AttentionWindow& w) { return (w.capacity + kPagePositions - 1) / kPagePositions; }
u64 key_blocks(const AttentionWindow& w) { return w.capacity / w.ratio; }

void index_rows(sycl::queue& q, const Args& a, const Link*) {
    static const auto kernel = shifter_sycl::find("prepareQsaRows");
    const u32 T = u32(a.w.rows);
    const IndexPrepare c{T, a.w.frontier, a.w.ring_rows, a.w.index_rotary, a.w.index_theta, a.w.index_epsilon, a.w.tree};
    Bindings v(a.s.index);
    v[0] = view(a.s.index, u64(T) * kIndexRows * 4); v[1] = view(a.index_q_gain, 128 * 4); v[2] = view(a.w.ring, u64(a.w.ring_rows) * 256);
    v[3] = view(a.s.norm, u64(T) * 4 * 256); v[4] = view(a.s.positions, u64(T) * 4);
    kernel(q, Dispatch{v.v, &c, sizeof c, {5, T, 1}});
}
void index_keys(sycl::queue& q, const Args& a, const Link*) {
    static const auto kernel = shifter_sycl::find("commitQsaKeys");
    const u32 count = a.p.blocks - a.p.old_blocks;
    const IndexCommit c{a.p.old_blocks, count, a.w.ring_rows, a.w.ratio, a.w.index_rotary, a.w.index_theta, a.w.index_epsilon};
    Bindings v(a.s.index);
    v[0] = view(a.w.ring, u64(a.w.ring_rows) * 256); v[1] = view(a.index_k_gain, 256); v[2] = view(a.w.keys, key_blocks(a.w) * 128);
    v[3] = view(a.w.key_scales, (key_blocks(a.w) + 1) / 2 * 4);
    kernel(q, Dispatch{v.v, &c, sizeof c, {count, 1, 1}});
}
void index_pack(sycl::queue& q, const Args& a, const Link*) {
    static const auto kernel = shifter_sycl::find("packQsaQueries");
    const u32 T = u32(a.w.rows), heads = 4 * T;
    Bindings v(a.s.norm);
    v[0] = view(a.s.norm, u64(heads) * 256); v[1] = view(a.s.queries, u64(heads) * 128); v[2] = view(a.s.meta, u64(heads) * 12);
    kernel(q, Dispatch{v.v, &heads, sizeof heads, {T, 1, 1}});
}
void index_score(sycl::queue& q, const Args& a, const Link*) {
    static const auto kernel = shifter_sycl::find("scoreQsa");
    const u32 T = u32(a.w.rows);
    const IndexScore c{T, a.p.blocks, score_stride(a.p)};
    Bindings v(a.s.norm);
    v[0] = view(a.s.queries, u64(T) * 512); v[1] = view(a.w.keys, key_blocks(a.w) * 128); v[2] = view(a.s.meta, u64(T) * 48);
    v[3] = view(a.w.key_scales, (key_blocks(a.w) + 1) / 2 * 4); v[4] = view(a.s.scores, u64(T) * c.stride * 4);
    kernel(q, Dispatch{v.v, &c, sizeof c, {(a.p.blocks + 3) / 4, T, 1}});
}
void index_select(sycl::queue& q, const Args& a, const Link*) {
    static const auto kernel = shifter_sycl::find("selectQsaBlocks");
    const u32 T = u32(a.w.rows);
    const IndexSelect c{T, score_stride(a.p), a.p.blocks, a.w.ratio, a.w.budget, 0};
    Bindings v(a.s.norm);
    v[0] = view(a.s.scores, u64(T) * c.stride * 4); v[1] = view(a.s.positions, u64(T) * 4); v[2] = view(a.s.selection, u64(T) * a.p.stride * 4);
    kernel(q, Dispatch{v.v, &c, sizeof c, {T, 1, 1}});
}

struct Inputs { Projection p[3]; };
void inputs(sycl::queue& q, const Inputs& a, const Link*) {
    static const auto kernel = shifter_sycl::multi_kernels().at(shifter_sycl::find("dense_xmx_b8"));
    const Prepared p[3] = {Prepared(a.p[0]), Prepared(a.p[1]), Prepared(a.p[2])};
    const Dispatch d[3] = {p[0].dispatch(), p[1].dispatch(), p[2].dispatch()};
    kernel(q, d, 3);
}

void prepare(sycl::queue& q, const Args& a, const Link*) {
    static const auto kernel = shifter_sycl::find("prepare_qkv");
    const u32 T = u32(a.w.rows);
    const Prepare c{kHeads, kKv, a.w.frontier, a.w.rotary, a.w.theta, a.w.epsilon, a.w.tree};
    const u64 wide = u64(T) * kAttentionInner * 4, narrow = u64(T) * kKV * 4;
    Bindings v(a.s.attended);
    v[0] = view(a.s.qg, 2 * wide); v[1] = view(a.s.k, narrow); v[2] = view(a.q_gain, 1024); v[3] = view(a.k_gain, 1024);
    v[4] = view(a.s.query, wide); v[5] = view(a.s.key, narrow); v[6] = view(a.s.gate, wide);
    kernel(q, Dispatch{v.v, &c, sizeof c, {kHeads + kKv, T, 1}});
}
void append(sycl::queue& q, const Args& a, const Link*) {
    static const auto kernel = shifter_sycl::find("protected_append_rdna4");
    const u32 T = u32(a.w.rows);
    const Append c{kHeads, kKv, T, a.w.frontier, a.p.stride, a.p.list};
    Bindings v(a.s.attended);
    v[1] = view(a.s.key, u64(T) * kKV * 4); v[2] = view(a.s.v, u64(T) * kKV * 4); v[3] = view(a.w.cache, cache_words(a.w) * 4);
    v[4] = view(a.w.pages, page_count(a.w) * 4);
    kernel(q, Dispatch{v.v, &c, sizeof c, {kKv, T, 1}});
}
Split split_constants(const Args& a) { return {kHeads, kKv, 0, 0, a.p.stride, a.p.list, a.p.chunk, a.p.splits, a.w.tree, a.w.frontier}; }
u64 partial_floats(const Args& a) { return u64(a.w.rows) * kHeads * a.p.splits * kPartial; }
void split(sycl::queue& q, const Args& a, const Link*) {            // at two splits and more it leaves the gate and the output to the join
    static const auto kernel = shifter_sycl::find("attn_split");
    const u64 T = u64(a.w.rows);
    const Split c = split_constants(a);
    Bindings v(a.s.attended);
    v[0] = view(a.s.query, T * kAttentionInner * 4); v[1] = view(a.s.partials, partial_floats(a) * 4); v[3] = view(a.w.cache, cache_words(a.w) * 4);
    v[4] = view(a.w.pages, page_count(a.w) * 4); v[8] = view(a.w.table, T * 16);
    if (a.p.sparse) v[5] = view(a.s.selection, T * a.p.stride * 4);
    kernel(q, Dispatch{v.v, &c, sizeof c, {a.p.splits, kKv, u32(T)}});
}
void combine(sycl::queue& q, const Args& a, const Link*) {
    static const auto kernel = shifter_sycl::find("attn_combine");
    const u64 T = u64(a.w.rows), wide = T * kAttentionInner * 4;
    const Split c = split_constants(a);
    Bindings v(a.s.attended);
    v[1] = view(a.s.partials, partial_floats(a) * 4); v[6] = view(a.s.gate, wide); v[7] = view(a.s.attended, wide); v[8] = view(a.w.table, T * 16);
    kernel(q, Dispatch{v.v, &c, sizeof c, {kHeads, u32(T), 1}});
}

// Rows [first, first + count) of a ring, `bytes` each.
template <class F> void ring_ranges(std::vector<Range>& r, const AttentionWindow& w, u32 first, u32 count, F&& range) {
    const u32 at = first % w.ring_rows, front = std::min(count, w.ring_rows - at);
    r.push_back(range(w.ring + u64(at) * 256, u64(front) * 256));
    if (count > front) r.push_back(range(w.ring, u64(count - front) * 256));
}

}  // namespace

AttentionPlan attention_plan(const AttentionWindow& w) {
    AttentionPlan p;
    const u32 T = u32(w.rows), last = w.frontier + T;
    p.old_blocks = w.frontier / w.ratio;
    p.blocks = last / w.ratio;
    p.sparse = last > w.budget + w.ratio - 1;
    if (p.sparse) { p.list = w.budget + w.ratio - 1; p.stride = p.list + 1; }
    // split_geometry of the present engine in consistent decoding: a fixed chunk sets the order of the sums, so the bits do not depend on the rows.
    const u32 count = p.sparse ? p.list : last, target = T <= 2 ? 22 : T <= 4 ? 16 : 9;
    p.chunk = w.split_chunk ? w.split_chunk : count <= kMaxSplits * 128 ? 128 : 32 * std::max<u32>(1, u32(std::lround(count / (32.0 * target))));
    p.splits = std::max((count + p.chunk - 1) / p.chunk, 2u);
    return p;
}

void attention_table(const AttentionWindow& w, std::uint32_t* table) {
    const auto p = attention_plan(w);
    for (u32 row = 0; row < u32(w.rows); ++row) {
        table[4 * row] = w.frontier + shifter::window_tree::depth(w.tree, row);     // attn_split.cpp: RowInfo
        table[4 * row + 1] = table[4 * row + 2] = 0;                        // one sequence: its cache and its pages start at their bindings
        table[4 * row + 3] = p.sparse ? row * p.stride : 0xffffffffu;
    }
}

std::size_t attention_scratch_floats(const AttentionWindow& w) { return Scratch(nullptr, u64(w.rows), attention_plan(w)).floats; }

bool attention_supported(const AttentionWeights& w, const AttentionWindow& g) {
    if (!w.resident || w.bits != 8 || !usable(w.qg, kQG) || !usable(w.k, kKV) || !usable(w.v, kKV) || !usable(w.output, kAttentionWidth) || !w.input_signs || !w.output_signs ||
        !w.q_gain || !w.k_gain || !w.index_q_gain || !w.index_k_gain) return false;
    if (g.rows < 2 || g.rows > 8 || g.axes || !g.input || !g.output || !g.cache || !g.pages || !g.ring || !g.keys || !g.key_scales || !g.table) return false;
    if (!g.capacity || g.frontier > g.capacity || u32(g.rows) > g.capacity - g.frontier) return false;
    if (!g.ratio || g.budget < g.ratio || g.budget % g.ratio || g.budget / g.ratio > kMaxSelected || g.ring_rows < g.ratio + u32(g.rows)) return false;
    const auto turns = [](u32 rotary, u32 width, float theta, float epsilon) {
        return rotary && rotary <= width && rotary % 2 == 0 && theta > 0 && std::isfinite(theta) && epsilon > 0 && std::isfinite(epsilon);
    };
    if (!turns(g.rotary, kAttentionHeadWidth, g.theta, g.epsilon) || !turns(g.index_rotary, 128, g.index_theta, g.index_epsilon)) return false;
    const auto plan = attention_plan(g);
    if (g.split_chunk % 32 || plan.splits > kMaxSplits) return false;
    // The index rows that this window computes: all of them, or the key rows of a dense one. The pieces follow each other up to the last row.
    const u32 from = plan.sparse ? 0 : kIndexKeyRow;
    u32 next = 0;
    bool any = false;
    for (const auto& s : w.index) {
        if (!s.count) continue;
        if (!s.rows || (any ? s.first != next : s.first > from)) return false;
        next = s.first + s.count;
        any = true;
    }
    return any && next == kIndexRows;
}

void attention(const AttentionWeights& w, const AttentionWindow& g, float* scratch, std::vector<Launch>& out) {
    if (!scratch || !attention_supported(w, g)) throw std::invalid_argument("native attention: unsupported half layer");
    const u32 T = u32(g.rows);
    const auto p = attention_plan(g);
    const Scratch s(scratch, T, p);
    const Args a{g, p, s, w.q_gain, w.k_gain, w.index_q_gain, w.index_k_gain};
    const auto add = [&](Launch l, const char* name, Shape shape, std::vector<Range> ranges) {
        l.name = name; l.layer = g.layer; l.shape = shape; l.ranges = std::move(ranges);
        out.push_back(std::move(l));
    };
    const auto rows = [T](u64 n) { return T * n; };
    const Range input = reads(g.input, rows(kAttentionWidth));

    // A dense layer needs the key rows only.
    bf16_launches(w.index, g.input, s.index, kAttentionWidth, kIndexRows, p.sparse ? 0 : kIndexKeyRow, T, "index projection", g.layer, out);
    std::vector<Range> r;

    r = {reads(s.index, rows(kIndexRows)), constant(w.index_q_gain, 512), writes(s.norm, rows(256)), writes(s.positions, T)};
    ring_ranges(r, g, g.frontier, T, [](const std::byte* at, u64 n) { return writes(at, n); });
    add(make<index_rows>(a), "index rows", {5 * T, 4, 512, 128}, std::move(r));

    if (p.blocks > p.old_blocks) {
        const u32 count = p.blocks - p.old_blocks;
        r = {constant(w.index_k_gain, 256), writes(g.keys + u64(p.old_blocks) * 128, u64(count) * 128),
             updates(g.key_scales + p.old_blocks / 2, (p.blocks + 1) / 2 - p.old_blocks / 2)};     // two blocks a word: the kernel sets its half
        ring_ranges(r, g, p.old_blocks * g.ratio, count * g.ratio, [](const std::byte* at, u64 n) { return reads(at, n); });
        add(make<index_keys>(a), "index keys", {count, 4, 532, 128}, std::move(r));
    }
    if (p.sparse) {
        const u64 scores = rows(score_stride(p));
        add(make<index_pack>(a), "index pack", {T, 4, 0, 128, false}, {reads(s.norm, rows(256)), writes(s.queries, rows(128)), writes(s.meta, rows(12))});
        add(make<index_score>(a), "index score", {(p.blocks + 3) / 4 * T, 4, 0, 128, false},
            {reads(s.queries, rows(128)), reads(s.meta, rows(12)), reads(g.keys, u64(p.blocks) * 128), reads(g.key_scales, (p.blocks + 1) / 2), writes(s.scores, scores)});
        add(make<index_select>(a), "index select", {T, 8, 7176, 128}, {reads(s.scores, scores), reads(s.positions, T), writes(s.selection, rows(p.stride))});
    }

    add(make<detail::rotate>({w.input_signs, g.input, s.rotated, kAttentionWidth, T}), "attention rotate input", rotate_shape(kAttentionWidth, T),
        {constant(w.input_signs, kAttentionWidth), input, writes(s.rotated, rows(kAttentionWidth))});

    const Inputs in{{{w.qg, s.rotated, s.qg, kQG, kAttentionWidth, T}, {w.k, s.rotated, s.k, kKV, kAttentionWidth, T}, {w.v, s.rotated, s.v, kKV, kAttentionWidth, T}}};
    r = {reads(s.rotated, rows(kAttentionWidth))};
    for (const auto& x : in.p) project_ranges(r, x);
    add(make<inputs>(in), "attention input projections", dense_shape(kQG + 2 * kKV), std::move(r));

    add(make<prepare>(a), "attention prepare", {(kHeads + kKv) * T, 8, 1024, 128},
        {reads(s.qg, rows(kQG)), reads(s.k, rows(kKV)), constant(w.q_gain, 1024), constant(w.k_gain, 1024), writes(s.query, rows(kAttentionInner)),
         writes(s.key, rows(kKV)), writes(s.gate, rows(kAttentionInner))});

    // The rows' places follow from the page table, which the host does not read here: the whole cache, which no other layer touches.
    const Range pages = reads(g.pages, page_count(g)), table = reads(g.table, rows(4));
    add(make<append>(a), "attention append", {kKv * T, 1, 0, 128, false},
        {reads(s.key, rows(kKV)), reads(s.v, rows(kKV)), pages, updates(g.cache, cache_words(g))});

    const u64 partials = partial_floats(a);
    r = {reads(s.query, rows(kAttentionInner)), reads(g.cache, cache_words(g)), pages, table, writes(s.partials, partials)};
    if (p.sparse) r.push_back(reads(s.selection, rows(p.stride)));
    add(make<split>(a), "attention splits", {p.splits * kKv * T, 8, 28480, 128}, std::move(r));
    add(make<combine>(a), "attention join", {kHeads * T, 8, 8192, 128},
        {reads(s.partials, partials), reads(s.gate, rows(kAttentionInner)), table, writes(s.attended, rows(kAttentionInner))});

    add(make<detail::rotate>({w.output_signs, s.attended, s.turned, kAttentionInner, T}), "attention rotate output", rotate_shape(kAttentionInner, T),
        {constant(w.output_signs, kAttentionInner), reads(s.attended, rows(kAttentionInner)), writes(s.turned, rows(kAttentionInner))});
    const Projection last{w.output, s.turned, g.output, kAttentionWidth, kAttentionInner, T};
    r = {reads(s.turned, rows(kAttentionInner))};
    project_ranges(r, last);
    add(make<detail::project>(last), "attention output projection", dense_shape(kAttentionWidth), std::move(r));
}

}  // namespace shifter_sycl::native::pass
