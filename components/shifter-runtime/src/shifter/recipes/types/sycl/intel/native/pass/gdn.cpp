#include "shifter/native/host/window_tree.h"
#include "gdn.h"

#include "../../kernel.h"
#include "../../kernels/gdn_window.h"

#include <cmath>
#include <stdexcept>

namespace shifter_sycl::native::pass {
namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

// The constants of the present kernels.
struct DenseConstants { u32 columns, rows, row_offset, bits, row_stride, block_stride, scale_stride, uses_signs, tokens, mapped_rows, output_stride, output_offset, code_layout; };
struct Geometry { u32 key_heads, value_heads, head_width, tokens; float query_scale, epsilon; u32 pending; std::int32_t back; u32 tree, walk, marks, path; };
struct Norm { u32 value_heads, head_width, tokens, sigmoid; float epsilon; };

View view(const void* at, u64 bytes) {
    View v;
    v.base = static_cast<std::byte*>(const_cast<void*>(at));
    v.range = bytes;
    return v;
}

// 12 bindings; one that the kernel does not use points at memory of the call, which nothing reads through it.
struct Bindings {
    View v[12];
    explicit Bindings(const void* spare) { for (auto& x : v) x = view(spare, 128); }
    View& operator[](int i) { return v[i]; }
};

struct Rotate { const std::byte* signs; const float* from; float* to; u32 rows; };
// What the kernels of a launch say they can do in a link, summed over its dispatches; nothing unless every one of them signals (and
// waits only if every one does).
void link_of(Launch& l, const char* kernel, const Dispatch* d, std::size_t n) {
    shifter_sycl::LinkUse sum;
    bool waits = true;
    for (std::size_t i = 0; i < n; ++i) {
        const auto use = shifter_sycl::link_use(shifter_sycl::find(kernel), d[i]);
        if (!use.signals) return;
        sum.signals += use.signals;
        sum.early_bytes += use.early_bytes;
        waits = waits && use.waits;
    }
    l.signals = sum.signals;
    l.waits = waits;
    l.early_bytes = waits ? sum.early_bytes : 0;
}
constexpr shifter_sycl::Groups rotate_groups(u32 rows) { return {kGdnWidth / 512, rows, 1}; }
constexpr shifter_sycl::Groups norm_groups(u32 rows) { return {kGdnHeads / 4, rows, 1}; }
DenseConstants rotate_constants(u32 rows) { return {kGdnWidth, kGdnWidth, 0, 16, 0, 0, 0, 1, rows, 0, 0, 0, 0}; }

void rotate(sycl::queue& q, const Rotate& a, const Link* link) {
    static const auto kernel = shifter_sycl::find("prepare_h512");
    const DenseConstants c{kGdnWidth, kGdnWidth, 0, 16, 0, 0, 0, 1, a.rows, 0, 0, 0, 0};
    const u64 bytes = u64(a.rows) * kGdnWidth * 4;
    Bindings v(a.from);
    v[2] = view(a.signs, kGdnWidth); v[3] = view(a.from, bytes); v[4] = view(a.to, bytes);
    Dispatch d{v.v, &c, sizeof c, rotate_groups(a.rows)};
    d.link = link;
    kernel(q, d);
}

struct Projection { GdnProjection weights; const float* from; float* to; u32 rows, columns, tokens; };
struct Prepared {                                   // a dispatch and what it points to
    Bindings v;
    DenseConstants c;
    explicit Prepared(const Projection& p) : v(p.from) {
        const auto& w = p.weights;
        c = {p.columns, p.rows, w.map ? 0 : w.first, 8, p.columns, 1, 2, 1, p.tokens, w.map ? 1u : 0u, p.rows, 0, 0};
        v[0] = view(w.codes, u64(w.stored) * p.columns);
        v[1] = view(w.scales, u64(w.stored) * 2);
        v[3] = v[4] = view(p.from, u64(p.tokens) * p.columns * 4);
        v[5] = view(p.to, u64(p.tokens) * p.rows * 4);
        if (w.map) v[8] = view(w.map, u64(p.rows) * 4);
    }
    Dispatch dispatch() const { return {v.v, &c, sizeof c, {(c.rows + 15) / 16, 1, 1}}; }
};
struct Inputs { Projection p[4]; };
void inputs(sycl::queue& q, const Inputs& a, const Link* link) {
    static const auto kernel = shifter_sycl::multi_kernels().at(shifter_sycl::find("dense_xmx_b8"));
    const Prepared p[4] = {Prepared(a.p[0]), Prepared(a.p[1]), Prepared(a.p[2]), Prepared(a.p[3])};
    Dispatch d[4] = {p[0].dispatch(), p[1].dispatch(), p[2].dispatch(), p[3].dispatch()};
    for (auto& x : d) x.link = link;
    kernel(q, d, 4);
}
void project(sycl::queue& q, const Projection& a, const Link* link) {
    static const auto kernel = shifter_sycl::find("dense_xmx_b8");
    const Prepared p(a);
    Dispatch d = p.dispatch();
    d.link = link;
    kernel(q, d);
}

struct Middle {
    GdnWindow w;
    const float *taps, *control_gain, *gain;
    const std::byte* signs;
    const float *qkv, *a, *b, *z;
    float *y, *rotated;
};
Geometry geometry(const GdnWindow& w) {
    shifter::window_tree::Walk walk;                                 // gdn_rec_esimd.h
    if (w.tree && !shifter::window_tree::walk(w.tree, u32(w.rows), walk)) throw std::invalid_argument("native gdn: not a draft tree");
    return {kGdnKeyHeads, kGdnHeads, kGdnHeadWidth, u32(w.rows), w.query_scale, w.epsilon, w.pending,
            w.pending ? std::int32_t(w.before.query - w.records.query) : 0, w.tree, walk.order, walk.save | walk.restore << 8, w.pending ? w.path : 0u};
}
struct Sizes { u64 qk, value, control, norms; };    // bytes of a window's records
Sizes sizes(int rows) { const u64 r = u64(rows); return {r * kGdnKeyHeads * 128 * 4, r * kGdnInner * 4, r * kGdnHeads * 4, r * 2 * kGdnKeyHeads * 4}; }

void ingress(sycl::queue& q, const Middle& m, const Link*) {
    static const auto kernel = shifter_sycl::fused_pairs().at({shifter_sycl::find("gdn_ingress_snap"), shifter_sycl::find("gdn_controls")});
    const auto& w = m.w;
    const auto s = sizes(w.rows);
    const auto g = geometry(w);
    Bindings v(m.taps), c(m.taps);
    v[0] = view(m.qkv, u64(w.rows) * kGdnChannels * 4); v[1] = view(m.taps, 4ull * kGdnChannels * 4); v[2] = view(w.history, kGdnHistory * 4);
    v[3] = c[3] = view(w.records.query, s.qk); v[4] = c[4] = view(w.records.key, s.qk); v[5] = c[5] = view(w.records.value, s.value);
    v[6] = view(w.history_after, kGdnHistory * 4);                   // as long as binding 2: the kernel leaves `history` alone
    v[7] = view(w.snapshots, u64(w.rows) * kGdnHistory * 4); v[8] = view(w.records.norms, s.norms);
    c[0] = c[2] = view(m.a, s.control); c[1] = view(m.b, s.control); c[6] = view(m.control_gain, 2 * kGdnHeads * 4);
    c[7] = view(w.records.decay, s.control); c[8] = view(w.records.beta, s.control);
    kernel(q, Dispatch{v.v, &g, sizeof g, {kGdnChannels / 128, 1, 1}}, Dispatch{c.v, &g, sizeof g, {(u32(w.rows) * kGdnHeads + 127) / 128, 1, 1}});
}
void recurrence(sycl::queue& q, const Middle& m, const Link*) {
    static const auto kernel = shifter_sycl::find("gdn_recurrent_lazy_esimd");
    const auto& w = m.w;
    const auto s = sizes(w.rows);
    const auto g = geometry(w);
    Bindings v(m.taps);
    v[0] = view(w.records.query, s.qk); v[1] = view(w.records.key, s.qk); v[2] = view(w.records.value, s.value); v[3] = view(w.records.decay, s.control);
    v[4] = view(w.records.beta, s.control); v[5] = view(w.state, kGdnState * 4); v[6] = view(m.y, s.value); v[7] = view(w.state_after, kGdnState * 4);
    v[8] = view(w.records.norms, s.norms);
    kernel(q, Dispatch{v.v, &g, sizeof g, {kGdnInner / 16, 1, 1}});
}
void window(sycl::queue& q, const Middle& m, const Link*) {
    const auto& w = m.w;
    const auto of = [](const GdnRecords& r) { return gdn_window::Records{r.query, r.key, r.value, r.decay, r.beta, r.norms}; };
    gdn_window::launch(q, {kGdnKeyHeads, kGdnHeads, u32(w.rows), 1, w.pending, w.query_scale, w.epsilon, m.qkv, m.a, m.b, m.taps, m.control_gain, w.history,
                           w.history_after, w.snapshots, w.state, w.state_after, of(w.records), of(w.before), m.y});
}
void norm(sycl::queue& q, const Middle& m, const Link* link) {
    static const auto kernel = shifter_sycl::find("gdn_output_rotate");
    const u64 bytes = u64(m.w.rows) * kGdnInner * 4;
    const Norm c{kGdnHeads, kGdnHeadWidth, u32(m.w.rows), u32(m.w.sigmoid), m.w.norm_epsilon};
    Bindings v(m.gain);
    v[0] = view(m.y, bytes); v[1] = view(m.z, bytes); v[2] = view(m.gain, kGdnHeadWidth * 4); v[3] = view(m.rotated, bytes); v[4] = view(m.signs, kGdnInner);
    Dispatch d{v.v, &c, sizeof c, norm_groups(u32(m.w.rows))};
    d.link = link;
    kernel(q, d);
}

struct Scratch {
    float *rotated, *qkv, *a, *b, *z, *y, *output;
    std::size_t floats = 0;
    Scratch(float* at, u64 rows) {
        const auto take = [&](u64 n) { float* p = at ? at + floats : nullptr; floats += (rows * n + 63) & ~u64(63); return p; };
        rotated = take(kGdnWidth); qkv = take(kGdnChannels); a = take(kGdnHeads); b = take(kGdnHeads); z = take(kGdnInner); y = take(kGdnInner); output = take(kGdnInner);
    }
};

bool usable(const GdnProjection& p, u32 rows) { return p.codes && p.scales && (p.map ? p.stored != 0 : p.first + u64(rows) <= p.stored); }
bool full(const GdnRecords& r) { return r.query && r.key && r.value && r.decay && r.beta && r.norms; }
bool apart(const float* x, const float* y, u64 floats) {
    const auto a = reinterpret_cast<std::uintptr_t>(x), b = reinterpret_cast<std::uintptr_t>(y);
    return a + floats * 4 <= b || b + floats * 4 <= a;
}
// The present recurrence knows ONE distance from this window's records to the previous one's, a 32-bit number of floats.
bool same_distance(const GdnRecords& n, const GdnRecords& o) {
    const auto to = [](const float* a, const float* b) { return (std::int64_t(reinterpret_cast<std::uintptr_t>(b)) - std::int64_t(reinterpret_cast<std::uintptr_t>(a))); };
    const auto d = to(n.query, o.query);
    return d % 4 == 0 && d / 4 == std::int32_t(d / 4) && to(n.key, o.key) == d && to(n.value, o.value) == d && to(n.decay, o.decay) == d && to(n.beta, o.beta) == d && to(n.norms, o.norms) == d;
}

Range codes(const GdnProjection& p, u32 rows, u32 columns) { return weights(p.codes, u64(p.stored) * columns, p.stored == rows ? rows / 16 : 0, p.stored == rows ? 16 * columns : 0); }
void project_ranges(std::vector<Range>& r, const Projection& p) {
    r.push_back(codes(p.weights, p.rows, p.columns));
    r.push_back(weights(p.weights.scales, u64(p.weights.stored) * 2));
    if (p.weights.map) r.push_back(weights(reinterpret_cast<const std::byte*>(p.weights.map), u64(p.rows) * 4));
    r.push_back(writes(p.to, u64(p.tokens) * p.rows));
}
Range constant(const void* at, u64 bytes) { return weights(static_cast<const std::byte*>(at), bytes); }
enum class Use { read, write };
void record_ranges(std::vector<Range>& r, const GdnRecords& x, u64 rows, Use use) {
    const auto add = [&](const float* p, u64 n) { r.push_back(use == Use::read ? reads(p, rows * n) : writes(p, rows * n)); };
    add(x.query, kGdnKeyHeads * 128); add(x.key, kGdnKeyHeads * 128); add(x.value, kGdnInner); add(x.decay, kGdnHeads); add(x.beta, kGdnHeads); add(x.norms, 2 * kGdnKeyHeads);
}

}  // namespace

std::size_t gdn_scratch_floats(int rows) { return Scratch(nullptr, u64(rows)).floats; }

bool gdn_supported(const GdnWeights& w, const GdnWindow& g) {
    if (!w.resident || !usable(w.qkv, kGdnChannels) || !usable(w.a, kGdnHeads) || !usable(w.b, kGdnHeads) || !usable(w.z, kGdnInner) || !usable(w.output, kGdnWidth) ||
        !w.input_signs || !w.output_signs || !w.taps || !w.control_gain || !w.gain) return false;
    if (g.rows < 1 || g.rows > int(kGdnRows) || g.pending > kGdnRows || !g.input || !g.output || !g.state || !g.state_after || !g.history || !g.history_after ||
        !g.snapshots || !full(g.records) || !(g.epsilon > 0) || !std::isfinite(g.epsilon) || !(g.norm_epsilon > 0) || !std::isfinite(g.norm_epsilon)) return false;
    if (!apart(g.state, g.state_after, kGdnState) || !apart(g.history, g.history_after, kGdnHistory)) return false;
    if (g.path && (!g.pending || shifter::window_tree::path_rows(g.path, g.pending) > kGdnRows)) return false;
    return !g.pending || (full(g.before) && same_distance(g.records, g.before));
}

void gdn(const GdnWeights& w, const GdnWindow& g, float* scratch, std::vector<Launch>& out, GdnForm form) {
    if (!scratch || !gdn_supported(w, g)) throw std::invalid_argument("native gdn: unsupported half layer");
    const u32 T = u32(g.rows);
    const Scratch s(scratch, T);
    const std::size_t begin = out.size();
    const auto add = [&](Launch l, const char* name, Shape shape, std::vector<Range> ranges) {
        l.name = name; l.layer = g.layer; l.shape = shape; l.ranges = std::move(ranges);
        out.push_back(std::move(l));
    };

    add(make<rotate>({w.input_signs, g.input, s.rotated, T}), "gdn rotate input", {kGdnWidth / 512 * T, 8, 2048, 128},
        {constant(w.input_signs, kGdnWidth), reads(g.input, u64(T) * kGdnWidth), writes(s.rotated, u64(T) * kGdnWidth)});
    const DenseConstants rc = rotate_constants(T);
    const Dispatch rd{nullptr, &rc, sizeof rc, rotate_groups(T)};
    link_of(out.back(), "prepare_h512", &rd, 1);

    const Inputs in{{{w.qkv, s.rotated, s.qkv, kGdnChannels, kGdnWidth, T}, {w.a, s.rotated, s.a, kGdnHeads, kGdnWidth, T},
                     {w.b, s.rotated, s.b, kGdnHeads, kGdnWidth, T}, {w.z, s.rotated, s.z, kGdnInner, kGdnWidth, T}}};
    std::vector<Range> r{reads(s.rotated, u64(T) * kGdnWidth)};
    for (const auto& p : in.p) project_ranges(r, p);
    add(make<inputs>(in), "gdn input projections", {(kGdnChannels + 2 * kGdnHeads + kGdnInner) / 16, 16, 8192, 128}, std::move(r));
    {
        const Prepared p[4] = {Prepared(in.p[0]), Prepared(in.p[1]), Prepared(in.p[2]), Prepared(in.p[3])};
        const Dispatch d[4] = {p[0].dispatch(), p[1].dispatch(), p[2].dispatch(), p[3].dispatch()};
        link_of(out.back(), "dense_xmx_b8", d, 4);
    }

    const Middle m{g, w.taps, w.control_gain, w.gain, w.output_signs, s.qkv, s.a, s.b, s.z, s.y, s.output};
    std::vector<Range> first{reads(s.qkv, u64(T) * kGdnChannels), reads(s.a, u64(T) * kGdnHeads), reads(s.b, u64(T) * kGdnHeads), constant(w.taps, 4ull * kGdnChannels * 4),
                             constant(w.control_gain, 2 * kGdnHeads * 4), reads(g.history, kGdnHistory), writes(g.history_after, kGdnHistory), writes(g.snapshots, T * kGdnHistory)};
    record_ranges(first, g.records, T, Use::write);
    std::vector<Range> second{reads(g.state, kGdnState), writes(s.y, u64(T) * kGdnInner)};
    if (g.pending) {
        second.push_back(writes(g.state_after, kGdnState));
        record_ranges(second, g.before, int(shifter::window_tree::path_rows(g.path, g.pending)), Use::read);
    }
    if (form == GdnForm::window && (g.tree || g.path)) throw std::invalid_argument("native gdn: the one-launch form takes a line only");
    if (form == GdnForm::window) {
        first.insert(first.end(), second.begin(), second.end());
        add(make<window>(m), "gdn window", {kGdnHeads, gdn_window::kThreads, 8192, 128}, std::move(first));
    } else {
        record_ranges(second, g.records, T, Use::read);
        add(make<ingress>(m), "gdn ingress", {kGdnChannels / 128 + (T * kGdnHeads + 127) / 128, 4, 512, 128}, std::move(first));
        add(make<recurrence>(m), "gdn recurrence", {kGdnInner / 4, 1, g.tree ? 2048u : 0u, 128}, std::move(second));
    }
    add(make<norm>(m), "gdn norm", {kGdnHeads / 4 * T, 4, 2048, 128},
        {reads(s.y, u64(T) * kGdnInner), reads(s.z, u64(T) * kGdnInner), constant(w.gain, kGdnHeadWidth * 4), constant(w.output_signs, kGdnInner), writes(s.output, u64(T) * kGdnInner)});
    const Norm nc{kGdnHeads, kGdnHeadWidth, T, u32(g.sigmoid), g.norm_epsilon};
    const Dispatch nd{nullptr, &nc, sizeof nc, norm_groups(T)};
    link_of(out.back(), "gdn_output_rotate", &nd, 1);

    const Projection last{w.output, s.output, g.output, kGdnWidth, kGdnInner, T};
    std::vector<Range> l{reads(s.output, u64(T) * kGdnInner)};
    project_ranges(l, last);
    add(make<project>(last), "gdn output projection", {kGdnWidth / 16, 16, 8192, 128}, std::move(l));
    {
        const Prepared p(last);
        const Dispatch d = p.dispatch();
        link_of(out.back(), "dense_xmx_b8", &d, 1);
    }
    if (out.size() - begin != (form == GdnForm::window ? 5u : 6u)) throw std::logic_error("native gdn: launches");
}

}  // namespace shifter_sycl::native::pass
