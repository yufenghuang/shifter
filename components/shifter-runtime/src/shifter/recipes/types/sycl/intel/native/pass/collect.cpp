#include "shifter/native/host/sycl_overrides.h"
#include "collect.h"

#include "verify.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <optional>
#include <set>

namespace shifter_sycl::native::pass {

std::size_t mixer_scratch_size(int rows) { return mixer_scratch_bytes(rows); }
std::size_t gdn_scratch_size(int rows) { return gdn_scratch_floats(rows) * sizeof(float); }
std::size_t engram_scratch_size(int rows) { return engram_scratch_floats(rows) * sizeof(float); }
std::size_t head_scratch_size(int rows) { return head_scratch_floats(rows) * sizeof(float); }
std::size_t expert_scratch_size() { return kExpertScratchWords * sizeof(std::uint32_t); }

namespace {

GdnProjection bank(const CollectedProjection& p, std::uint32_t rows) { return {p.codes, p.scales, nullptr, p.first, p.first + rows}; }

// Whether they fit: a bank in more pieces than the regions take is a hole.
bool pieces(const std::vector<CollectedSlice>& from, AttentionWeights::Slice (&to)[kIndexSlices]) {
    if (from.size() > std::size_t(kIndexSlices)) return false;
    for (std::size_t i = 0; i < from.size(); ++i) to[i] = {from[i].rows, from[i].first, from[i].count};
    return true;
}

AttentionWindow window_of(const CollectedAttention& a, int rows, int layer) {
    AttentionWindow w;
    w.input = a.input; w.output = a.output_rows; w.cache = a.cache; w.pages = a.pages; w.capacity = a.capacity; w.ring = a.ring; w.ring_rows = a.ring_rows;
    w.keys = a.keys; w.key_scales = a.key_scales; w.table = a.table; w.frontier = a.frontier; w.rotary = a.rotary; w.index_rotary = a.index_rotary;
    w.theta = a.theta; w.epsilon = a.epsilon; w.index_theta = a.index_theta; w.index_epsilon = a.index_epsilon; w.ratio = a.ratio; w.budget = a.budget;
    w.split_chunk = a.split_chunk; w.tree = a.tree; w.rows = rows; w.layer = layer;
    return w;
}

}  // namespace

std::size_t attention_scratch_size(const CollectedAttention& a, int rows) {
    return a.ratio && rows > 0 ? attention_scratch_floats(window_of(a, rows, -1)) * sizeof(float) : 0;
}

struct Collected::State {
    VerifyState pass;
    std::optional<CollectedHeadMix> head_mix;
    int layer = -1;
    std::set<std::string> holes;
};

Collected::Collected(int rows, int layers, int engram_layer) : state_(std::make_unique<State>()) {
    state_->pass.rows = rows;
    state_->pass.engram_layer = engram_layer;
    state_->pass.layers.resize(std::size_t(layers));
}
Collected::~Collected() = default;

int Collected::rows() const { return state_->pass.rows; }
void Collected::layer(int layer) { state_->layer = layer >= 0 && layer < int(state_->pass.layers.size()) ? layer : -1; }
bool Collected::in_layer() const { return state_->layer >= 0; }
void Collected::hole(const std::string& what) { state_->holes.insert(what); }

void Collected::gdn(const GdnWeights& weights, const GdnWindow& window, float* scratch) {
    if (!in_layer()) return;
    GdnHalf half{weights, window};
    half.window.layer = state_->layer;
    if (!gdn_supported(half.weights, half.window)) return hole("a GDN half layer that the native region refuses");
    auto& layer = state_->pass.layers[std::size_t(state_->layer)];
    layer.mixer = TokenMixer::gdn;
    layer.gdn = half;
    if (!state_->pass.gdn_scratch) state_->pass.gdn_scratch = scratch;
}

void Collected::mixer(const CollectedMixer& m) {
    if (!in_layer()) return;
    const auto projection = [](const CollectedProjection& p) { return MixerProjection{p.codes, p.scales, p.signs, p.first}; };
    MixerHalf half;
    half.weights = {projection(m.down), projection(m.inject), projection(m.up), m.gain, m.epsilon, m.bits, true};
    half.step = {m.residual, m.pending, m.pending_gates, m.hidden, m.gates, m.scratch, rows(), state_->layer};
    if (!mixer_supported(half.weights, half.step)) return hole("a HyperConnection that the native region refuses");
    auto& layer = state_->pass.layers[std::size_t(state_->layer)];
    (layer.into_mixer ? layer.into_experts : layer.into_mixer) = half;
}

void Collected::experts(const CollectedExperts& e) {
    if (!in_layer()) return;
    ExpertHalf half;
    half.weights = {e.gate, e.up, e.down, e.gate_bits, e.down_bits, e.shared_bits, e.gate_expert_bytes, e.down_expert_bytes,
                    e.shared, e.aux, e.aux_bytes, e.router_plane, true};
    half.step = {e.hidden, e.result, e.scratch, rows(), state_->layer};
    if (!experts_supported(half.weights, rows())) return hole("experts in a format or width that the native region refuses");
    state_->pass.layers[std::size_t(state_->layer)].experts = half;
}

void Collected::entry(const CollectedEntry& e) {
    const auto packed = [](const CollectedRows& r) { return PackedRows{r.rows, r.gains, r.stride}; };
    if (state_->pass.entry) return hole("a second token entry");
    if (e.streams != kStreams || e.columns != kStreamWidth || !packed_rows_supported(packed(e.embedding), kStreamWidth) || !packed_rows_supported(packed(e.engram), e.width))
        return hole("token rows in a format that the native region refuses");
    state_->pass.entry = TokenEntry{packed(e.embedding), e.residual, packed(e.engram), e.heads, e.width, e.ngrams};
}

void Collected::attention(const CollectedAttention& a, float* scratch) {
    if (!in_layer()) return;
    AttentionHalf half;
    auto& w = half.weights;
    w.qg = bank(a.qg, 2 * kAttentionInner); w.k = bank(a.k, kAttentionKvHeads * kAttentionHeadWidth); w.v = bank(a.v, kAttentionKvHeads * kAttentionHeadWidth);
    w.output = bank(a.output, kAttentionWidth);
    w.input_signs = a.qg.signs; w.output_signs = a.output.signs; w.q_gain = a.q_gain; w.k_gain = a.k_gain;
    w.index_q_gain = a.index_q_gain; w.index_k_gain = a.index_k_gain; w.bits = a.bits; w.resident = true;
    half.window = window_of(a, rows(), state_->layer);
    if (!scratch || !pieces(a.index, w.index) || !attention_supported(w, half.window)) return hole("an attention half layer that the native region refuses");
    attention_table(half.window, a.table);
    auto& layer = state_->pass.layers[std::size_t(state_->layer)];
    layer.mixer = TokenMixer::attention;
    layer.attention = half;
    if (!state_->pass.attention_scratch) state_->pass.attention_scratch = scratch;
}

void Collected::engram(const CollectedEngram& e, float* scratch) {
    if (!in_layer()) return;
    EngramHalf half;
    auto& w = half.weights;
    w.columns = e.columns; w.key_gain = e.key_gain; w.query_gain = e.query_gain; w.conv_gain = e.conv_gain; w.filter = e.filter; w.taps = e.taps; w.dilation = e.dilation;
    w.resident = true;
    half.step = {e.residual, e.pending, e.pending_gates, e.ngrams, e.history, e.history_after, e.snapshots, e.epsilon, e.tree, rows(), state_->layer};
    if (!scratch || state_->layer != state_->pass.engram_layer || !pieces(e.key, w.key) || !pieces(e.value, w.value) || !engram_supported(w, half.step))
        return hole("an Engram layer that the native region refuses");
    state_->pass.layers[std::size_t(state_->layer)].engram = half;
    state_->pass.engram_scratch = scratch;
}

void Collected::tap(const float* hidden, std::byte* ring, std::uint32_t index, std::uint32_t frontier) {
    if (!in_layer()) return hole("a tap outside the layers");
    state_->pass.layers[std::size_t(state_->layer)].tap = TapStep{hidden, ring, index, frontier};
}

void Collected::head_mix(const CollectedHeadMix& mix) { state_->head_mix = mix; }

void Collected::output(const CollectedOutput& o, float* scratch) {
    if (!state_->head_mix) return hole("an output head without the last HyperConnection");
    const auto& m = *state_->head_mix;
    HeadHalf half;
    half.weights = {bank(m.down, kHeadRank), bank(m.up, kChannels), m.down.signs, m.gain, m.epsilon, bank(o.rows, o.vocab), o.rows.signs, o.vocab, m.bits, o.bits, true};
    half.step = {m.residual, m.pending, m.pending_gates, o.logits, nullptr, rows()};
    if (!scratch || !head_supported(half.weights, half.step)) return hole("a head that the native region refuses");
    state_->pass.head = half;
    state_->pass.head_scratch = scratch;
}

void Collected::argmax(std::uint32_t* chosen) {
    if (state_->pass.head) state_->pass.head->step.chosen = chosen;
}

std::string Collected::report() const {
    std::string report;
    for (const auto& hole : state_->holes) report += "hole: " + hole + "\n";
    for (const auto& missing : missing_regions(state_->pass)) report += "missing: " + missing + "\n";
    try {
        std::vector<Launch> launches;
        const auto marks = build_verify_pass(state_->pass, launches);
        std::map<std::string, std::size_t> names;
        for (const auto& launch : launches) ++names[launch.name];
        report += "native list: " + std::to_string(launches.size()) + " launches, from launch " + std::to_string(marks.engram) +
                  " on they need the Engram rows\n";
        for (const auto& [name, count] : names) report += "  " + std::to_string(count) + " x " + name + "\n";
        // SHIFTER_NATIVE_VERIFY_DUMP=FILE: what each launch touches, a line each, into FILE.rowsN.txt, to be held against the captured pass
        if (const char* path = shifter::host::sycl_diagnostics.verify_dump.get())
            if (std::FILE* file = std::fopen((std::string(path) + ".rows" + std::to_string(rows()) + ".txt").c_str(), "w")) {
                for (const auto& launch : launches) {
                    std::fprintf(file, "%d|%s|%u|", launch.layer, launch.name, launch.shape.groups);
                    for (const auto& r : launch.ranges)
                        std::fprintf(file, " %c:%p+%llu", r.access == Access::read ? 'r' : r.access == Access::write ? 'w' : 'u', static_cast<const void*>(r.at), static_cast<unsigned long long>(r.bytes));
                    std::fputc('\n', file);
                }
                std::fclose(file);
            }
    } catch (const std::exception& error) {
        report += std::string("native list not built: ") + error.what() + "\n";
    }
    return report;
}

}  // namespace shifter_sycl::native::pass
