// The full-attention layers of a narrow window through kernels/hip/pass/attention.h.
#include "hip/hip_runtime.h"
#include "shifter/recipes/shifter/qwen4_moe/hip_native/program_impl.h"

#include <algorithm>
#include <array>

namespace shifter_native::models::qwen4_moe {

void Program::Impl::prepare_pass_attention() {
    const auto& g = geometry;
    int ready = 0, full = 0;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        auto& layer = layers[index];
        if (layer.indexed < 0) continue;
        ++full;
        if (!protected_kv || !protected_index || g.width != 2048 || g.attn_dim != 256 || g.attn_heads != 16 || g.kv_heads != 2 || g.rotary != 64 ||
            g.theta != 1.0e7f || g.index_dim != 128 || g.index_heads != 4 || g.compression != 4) continue;
        const auto base = kText + "layers." + std::to_string(index) + ".self_attn.";
        const auto sq8 = [&](const Bank& b, int rows, int width) {
            return device_channel(b) && b.encoding == ops::PackedRowEncoding::SQ8 && b.rotation_signs && !b.slots && b.rows == rows && b.width == width;
        };
        const auto &q = weights.at(base + "q_proj.weight"), &k = weights.at(base + "k_proj.weight"), &v = weights.at(base + "v_proj.weight"),
                   &o = weights.at(base + "o_proj.weight"), &indexer = weights.at(base + "indexer.index_qk_proj.weight");
        const bool floating = (tuning.pass_row_scales & 2) && pass_float_rows(q, 8192, 2048) && pass_float_rows(k, 512, 2048) &&
            pass_float_rows(v, 512, 2048) && pass_float_rows(o, 2048, 4096) && std::ranges::all_of(std::array{&k, &v, &o}, [&](const Bank* b) {
                return pass_code(*b) == pass_code(q) && (b == &o || b->rotation_signs == q.rotation_signs); });
        const bool plain = layer.attention_input.view.qdata && layer.attention_output && sq8(q, 8192, 2048) && sq8(k, 512, 2048) &&
            sq8(v, 512, 2048) && sq8(o, 2048, 4096);
        if (!(plain || floating) || indexer.packed || indexer.host_resident ||
            indexer.rows != 640 || indexer.width != 2048 || indexer.at("weight").dtype != DType::BF16) continue;
        // The BF16 row scales of q | k | v, whose codes the joined copy already holds in this order.
        if (plain) layer.pass_attention_scales = DeviceBuffer(context.device(), 9216 * 2);
        std::size_t at = 0;
        if (plain) for (const auto* bank : {&q, &k, &v}) {
            CUDA_CHECK(hipMemcpyAsync(static_cast<std::byte*>(layer.pass_attention_scales.data()) + at, bank->packed_rows().scales,
                                      std::size_t(bank->rows) * 2, hipMemcpyDeviceToDevice, context.stream()));
            at += std::size_t(bank->rows) * 2;
        }
        auto& w = layer.pass_attention;
        w.output = reinterpret_cast<const std::int8_t*>(o.packed_rows().codes);
        w.input_signs = q.packed_rows().signs;
        w.output_signs = o.packed_rows().signs;
        w.input_scales = layer.pass_attention_scales.data();
        w.output_scales = o.packed_rows().scales;
        w.index = raw(indexer, {indexer.width, indexer.rows}).data;
        w.q_gain = bf_weight(base + "q_norm.weight", {g.attn_dim}).data;
        w.k_gain = bf_weight(base + "k_norm.weight", {g.attn_dim}).data;
        w.index_k_gain = bf_weight(base + "indexer.k_layernorm.weight", {g.index_dim}).data;
        w.index_q_gain = bf_weight(base + "indexer.q_layernorm.weight", {g.index_dim}).data;
        w.input = floating ? reinterpret_cast<const std::int8_t*>(q.packed_rows().codes) : static_cast<const std::int8_t*>(layer.attention_input.view.qdata);
        if (floating) {
            w.code = pass_code(q);
            for (int i = 0; const auto* bank : {&q, &k, &v, &o}) {
                const auto rows = bank->packed_rows();
                w.rows[i++] = {rows.codes, rows.groups, rows.scales};
            }
        }
        ++ready;
    }
    report(tuning.diagnostics, LogLevel::Info, "narrow pass: %d of %d attention layers\n", ready, full);
}

// A cache that is resident as a whole, and text positions. The rest runs on the existing kernels.
bool Program::Impl::pass_attention_takes(const LayerState& layer, int rows) const {
    return layer.pass_attention.input && rows <= ops::pass::kRows && narrow_window(rows) && consistent_decode && !kv_stream &&
        !chunk_axes.rows.data && !chunk_axes.blocks.data;
}
int Program::Impl::dense_rows(int start, int count) const {
    return std::clamp(std::min(context_size, geometry.selection_budget + geometry.compression - 1) - start, 0, count);
}
// Rows with more keys than that choose theirs in the pass too.
bool Program::Impl::pass_chooses() const {
    return tuning.narrow_pass > 1 && geometry.selection_budget + geometry.compression - 1 == ops::pass::kEveryKey;
}

// Windows of `width` rows, one a sequence, that lie behind each other in `x`.
void Program::Impl::pass_attention(const Tensor& x, LayerState& layer, const Tensor& positions, std::span<const BatchRow> rows, int width, Tensor& out,
                                   bool stationary) {
    const auto& g = geometry;
    const auto scope = work.scope();
    const int before = active;
    int most_keys = 0;
    // A row's position is read on the card. A captured launch is replayed at later ones: it has the extent that the graph's key stands for.
    const bool replayed = stationary && !one_stream();
    const auto end_of = [&](const BatchRow& row) {
        const int end = row.start + width;
        return !replayed ? end : end <= ops::pass::kEveryKey ? ops::pass::kEveryKey :
            g.compression * (std::max(shared_blocks, index_block_capacity(end)) + 1) - 1;
    };
    std::array<ops::pass::AttentionWindow, ops::pass::kRows> windows;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        select(rows[i].slot);
        auto cache = kv->execution_view(active).layer_view(layer.indexed);
        windows[i] = {x.slice(1, int(i) * width, width).data, static_cast<const int*>(positions.data) + i * width,
            static_cast<const std::int64_t*>(cache.k_pages.records.page_offsets.data), cache.k_pages.data(), cache.v_pages.data(),
            cache.k_scale_pages.data(), cache.v_scale_pages.data(), layer.index_keys.span().data, index_ring, layer.index_blocks.span().data,
            layer.index_scales.span().data, out.slice(1, int(i) * width, width).data, g.eps, g.theta, end_of(rows[i])};
        if (ahead.depths) {
            windows[i].depths = ahead.depths + rows[i].window * width;
            windows[i].tree = ahead.shape + 5 * rows[i].window;
        }
        if (tuning.narrow_pass > 1) most_keys = std::max(most_keys, windows[i].most_keys);
    }
    select(before);
    const auto scratch = work.alloc_bytes(ops::pass::attention_scratch_bytes(int(rows.size()), width, most_keys));
    const auto run = tuning.pass_row_scales & 2 ? ops::pass::row_scale::attention : ops::pass::attention;
    CUDA_CHECK(run(layer.pass_attention, windows.data(), int(rows.size()), width, most_keys, scratch.data, context.stream()));
    binding_observations.record(FusedPath::QkvJoined);
    runs.ran("attention", ops::float_encoding(layer.pass_attention.code) ? kPassFloat : kPassInt8, nullptr, std::uint32_t(layer.pass_attention.code));
}

bool Program::Impl::pass_attention(const Tensor& x, LayerState& layer, const Tensor& positions, int start, Tensor& out, bool stationary) {
    const int rows = x.ne[1];
    if (!pass_attention_takes(layer, rows) || (dense_rows(start, rows) != rows && !pass_chooses()) || !x.is_contiguous() || !out.data ||
        !out.is_contiguous()) return false;
    const BatchRow row{active, start, rows, 0, {}};
    pass_attention(x, layer, positions, {&row, 1}, rows, out, stationary);
    return true;
}

// A row's position alone decides whether it sees every key or chooses, so sequences on either side of that boundary run apart. A window across
// it chooses as a whole, which gives the rows in front of it the same bits; where the pass does not choose, it runs in two parts.
bool Program::Impl::pass_attention_window(const Tensor& x, const std::string& base, LayerState& layer, const Tensor& positions,
                                          std::span<const BatchRow> rows, Tensor& out, bool stationary) {
    const int width = rows.empty() ? 0 : rows[0].valid, sequences = int(rows.size());
    if (!width || sequences * width != x.ne[1] || !pass_attention_takes(layer, pass_groups ? width : x.ne[1]) || !x.is_contiguous() || !out.data || !out.is_contiguous())
        return false;
    bool any = false;
    for (int i = 0; i < sequences; ++i) {
        if (rows[i].valid != width || rows[i].first != i * width) return false;
        any |= dense_rows(rows[i].start, width) > 0;
    }
    const bool chooses = pass_chooses();
    if (!any && !chooses) return false;
    for (int first = 0, next; first < sequences; first = next) {
        const auto form = [&](int i) { const int n = dense_rows(rows[i].start, width); return chooses && n < width ? -1 : n; };
        const int dense = form(first);
        next = first + 1;
        const int most = dense == 0 ? sequences : dense == width || dense < 0 ? ops::pass::kRows / width : 1;
        while (next < sequences && next - first < most && form(next) == dense) ++next;
        const auto part = [&](const Tensor& t, int at, int n) { return t.slice(1, first * width + at, n); };
        if (dense < 0) {
            const int n = (next - first) * width;
            auto all = part(out, 0, n);
            pass_attention(part(x, 0, n), layer, positions.slice(0, first * width, n), rows.subspan(first, next - first), width, all, stationary);
            continue;
        }
        if (dense) {
            const int n = dense == width ? (next - first) * width : dense;
            auto head = part(out, 0, n);
            pass_attention(part(x, 0, n), layer, positions.slice(0, first * width, n), rows.subspan(first, next - first), dense, head, stationary);
        }
        if (dense < width) {
            std::vector<BatchRow> rest;
            for (int i = first; i < next; ++i) rest.push_back({rows[i].slot, rows[i].start + dense, width - dense, (i - first) * width, {}});
            const int n = (next - first) * width - dense;
            auto tail = part(out, dense, n);
            attention_batch(part(x, dense, n), base, layer, positions.slice(0, first * width + dense, n), rest, tail, false, stationary);
        }
    }
    return true;
}

} // namespace shifter_native::models::qwen4_moe
