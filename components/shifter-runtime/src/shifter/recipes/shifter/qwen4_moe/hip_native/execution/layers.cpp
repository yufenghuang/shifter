#include <cstdlib>
#include <map>
#include <chrono>
#include "shifter/kernels/hip/pass/round.h"
#include "hip/hip_runtime.h"
#include <utility>
#include "shifter/regions/shared/experts/parallel/decode_offload.h"
#include "shifter/recipes/shared/hip/common/expert_policy.h"
#include "shifter/recipes/shifter/qwen4_moe/hip_native/program_impl.h"
#include "shifter/recipes/types/hip/native/aql/aql.h"
#include "shifter/recipes/types/hip/native/core/file_expert_slots.h"
#include "cpu_expert_miss.h"

namespace shifter_native::models::qwen4_moe {
namespace {
constexpr std::size_t kGdnCounters = 8 * ops::pass::kWideRows;     // of pass_counters; the mixer's follow, then one of the experts and one of short windows' controls
std::size_t control_counter() { return kGdnCounters + ops::pass::mixer_counters() + 1; }
}

bool Program::Impl::narrow_window(int rows) const { return rows <= kNarrowRows && !a8_decode && narrow_counters.data(); }

bool Program::Impl::narrow_pass_window(int rows) const {
    return rows <= ops::pass::kRows && consistent_decode && pass_layers && narrow_window(rows);
}

bool Program::Impl::narrow_mixer(const std::string& base, const Tensor& residual, bool gates) const {
    const auto& g = geometry;
    if (!narrow_window(residual.ne[1]) || residual.dtype != DType::BF16 || g.streams != 4 || g.width != 2048) return false;
    // SQ9 and BF16 matrices: the pass's own mixer reads them.
    const auto& form = weights.at(base + "input_mix_weight_down.weight");
    const bool floating = pass_layers && consistent_decode && tuning.narrow_pass > 1 && pass_float_rows(form, 256, g.full_width());
    const auto fits = [&](const char* name, int width, int rows, bool rotated) {
        const auto& bank = weights.at(base + name);
        if (floating)
            return !bank.host_resident && !bank.tile_columns && bank.width == width && bank.rows == rows && bank.packed_rows().codes &&
                pass_code(bank) == pass_code(form) && (bank.rotation_signs != nullptr) == (rotated && bank.packed) &&
                (bank.packed || bank.at("weight").dtype == DType::BF16);
        return device_channel(bank) && bank.encoding == ops::PackedRowEncoding::SQ8 && bank.width == width && bank.rows == rows &&
            (bank.rotation_signs != nullptr) == rotated && !bank.packed_rows().tile_columns;
    };
    return fits("input_mix_weight_up.weight", 256, g.full_width(), false) &&
        fits("input_mix_weight_down.weight", g.full_width(), 256, true) &&
        (!gates || fits("block_inject_weight.weight", g.full_width(), 4, true));
}

// Whole rows on the card that the pass computes in floating point: SQ9 with its rotation, or BF16.
bool Program::Impl::pass_float_rows(const Bank& bank, int rows, int width) {
    if (bank.host_resident || bank.slots || bank.tile_columns || bank.rows != rows || bank.width != width || !bank.packed_rows().codes) return false;
    return bank.packed ? bank.encoding == ops::PackedRowEncoding::SQ9 && bank.rotation_signs : bank.at("weight").dtype == DType::BF16;
}
ops::PackedRowEncoding Program::Impl::pass_code(const Bank& bank) { return bank.packed ? bank.encoding : ops::PackedRowEncoding::BF16; }

void Program::Impl::prepare_narrow_pass() {
    const auto& g = geometry;
    if (g.width != 2048 || g.intermediate != 512 || g.shared != 512 || g.paths != 8 || g.experts != 256 || g.streams != 4) return;
    int ready = 0;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        const auto base = kText + "layers." + std::to_string(index) + ".mlp.";
        if (!weights.entries().contains(base + "experts.gate_up_proj")) continue;
        auto& layer = layers[index];
        const auto& gate = weights.at(base + "experts.gate_up_proj");
        const auto& down = weights.at(base + "experts.down_proj");
        const auto& shared_gate = weights.at(base + "shared_expert.gate_proj.weight");
        const auto& shared_up = weights.at(base + "shared_expert.up_proj.weight");
        const auto& shared_down = weights.at(base + "shared_expert.down_proj.weight");
        const auto sq8 = [](const Bank& b) { return device_channel(b) && b.encoding == ops::PackedRowEncoding::SQ8 && b.rotation_signs; };
        // The kernels of the first formats, and those of pass/experts-any.h for every other packed one.
        const auto any = [](const Bank& b) { return b.packed && !b.host_resident && b.rotation_signs && ops::pass::any::supports(b.encoding) &&
                                                    (!b.tile_columns || b.tile_columns == 128); };
        const bool gate_waves = gate.tile_columns == ops::kWaveTiles;
        const bool plain_down = !down.tile_columns && down.encoding == ops::PackedRowEncoding::SQ4;
        const bool plain_shared = sq8(shared_gate) && sq8(shared_up) && sq8(shared_down);
        const bool any_shared = any(shared_gate) && any(shared_up) && any(shared_down) && !ops::codebook_encoding(shared_gate.encoding) &&
            shared_up.encoding == shared_gate.encoding && shared_down.encoding == shared_gate.encoding && !shared_gate.tile_columns &&
            !shared_up.tile_columns && !shared_down.tile_columns;
        const bool float_shared = pass_float_rows(shared_gate, 512, 2048) && pass_float_rows(shared_up, 512, 2048) &&
            pass_float_rows(shared_down, 2048, 512) && pass_code(shared_up) == pass_code(shared_gate) && pass_code(shared_down) == pass_code(shared_gate) &&
            shared_up.rotation_signs == shared_gate.rotation_signs;
        if (gate.slots || down.slots || !(gate_waves || any(gate)) || !(plain_down || any(down)) || !(plain_shared || any_shared || float_shared) ||
            (!(gate_waves && plain_down && plain_shared) && !(tuning.pass_row_scales & 4))) continue;
        const auto gu = gate.packed_rows(), dn = down.packed_rows(), sg = shared_gate.packed_rows(), su = shared_up.packed_rows(),
                   sd = shared_down.packed_rows();
        if (plain_shared && su.codes != sg.codes + std::size_t(shared_gate.rows) * shared_gate.width) continue;
        const std::size_t down_plane = std::size_t(ops::code_bytes(down.encoding, 512)) * 2048;
        const std::size_t plane = std::size_t(ops::code_bytes(gate.encoding, 2048)) * 1024;
        std::vector<const void*> tables(ops::pass::kTables * std::size_t(g.experts));
        for (int e = 0; e < g.experts; ++e) {
            const auto set = [&](int table, const void* p) { tables[std::size_t(table) * g.experts + e] = p; };
            set(0, gu.codes + e * plane);
            set(1, gate_waves ? gu.codes + e * plane + (std::size_t(1) << 20) : gu.groups ? gu.groups + std::size_t(e) * 1024 * 128 : nullptr);
            set(2, static_cast<const std::uint16_t*>(gu.scales) + std::size_t(e) * 1024);
            set(3, dn.codes + std::size_t(e) * down_plane);
            set(4, dn.groups ? dn.groups + std::size_t(e) * 2048 * 32 : nullptr);
            set(5, static_cast<const std::uint16_t*>(dn.scales) + std::size_t(e) * 2048);
        }
        layer.pass_tables = DeviceBuffer(context.device(), tables.size() * sizeof(void*));
        layer.pass_tables.copy_from_host(tables.data(), layer.pass_tables.size());
        if (plain_shared) {
            layer.pass_scales = DeviceBuffer(context.device(), 1024 * sizeof(std::uint16_t));
            CUDA_CHECK(hipMemcpyAsync(layer.pass_scales.data(), sg.scales, 1024, hipMemcpyDeviceToDevice, context.stream()));
            CUDA_CHECK(hipMemcpyAsync(static_cast<std::byte*>(layer.pass_scales.data()) + 1024, su.scales, 1024, hipMemcpyDeviceToDevice,
                                      context.stream()));
        }
        layer.pass_experts = {static_cast<const void* const*>(layer.pass_tables.data()), gate.encoding, layer.router.data(), gu.signs, gu.first_book,
            gu.second_book, dn.signs, reinterpret_cast<const std::int8_t*>(sg.codes), sg.signs,
            reinterpret_cast<const std::int8_t*>(sd.codes), sd.signs, layer.pass_scales.data(), sd.scales, gate_waves, gate.tile_columns == 128,
            down.tile_columns == 128, down.encoding, plain_shared ? ops::PackedRowEncoding::SQ8 : pass_code(shared_gate), dn.first_book, dn.second_book,
            {{sg.codes, sg.groups, sg.scales}, {su.codes, su.groups, su.scales}, {sd.codes, sd.groups, sd.scales}}};
        ++ready;
    }
    for (std::size_t index = 0; index < layers.size(); ++index)
        if (owns(index)) { pass_layers = layers[index].pass_experts.tables != nullptr; break; }
    report(tuning.diagnostics, LogLevel::Info, "narrow pass: %d of %zu expert layers\n", ready, layers.size());
    ready = 0;
    int linear = 0;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        auto& layer = layers[index];
        if (layer.compact < 0) continue;
        ++linear;
        const auto base = kText + "layers." + std::to_string(index) + ".linear_attn.";
        const char* const names[] = {"in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight", "out_proj.weight"};
        const auto grouped = [](const Bank& b) { return b.packed && b.rotation_signs && ops::grouped_encoding(b.encoding) && !b.tile_columns && !b.slots; };
        const auto &first = weights.at(base + names[0]), &second = weights.at(base + names[1]);
        // qkv and z as SQ4, SQ5 or SQ6 rows: the kernel of pass/experts-any.h reads them.
        const bool any_input = (tuning.pass_row_scales & 1) && grouped(first) && grouped(second) && first.encoding == second.encoding;
        // All five as SQ9 or BF16 rows, the four inputs behind one rotation.
        const auto &control_a = weights.at(base + names[2]), &control_b = weights.at(base + names[3]), &result = weights.at(base + names[4]);
        const auto same = [&](const Bank& b) { return pass_code(b) == pass_code(first) && b.rotation_signs == first.rotation_signs; };
        const bool floating = (tuning.pass_row_scales & 1) && pass_float_rows(first, 8192, 2048) && pass_float_rows(second, 4096, 2048) &&
            pass_float_rows(control_a, 32, 2048) && pass_float_rows(control_b, 32, 2048) && pass_float_rows(result, 2048, 4096) && same(second) &&
            same(control_a) && same(control_b) && pass_code(result) == pass_code(first);
        if (floating && !pass_ones.size()) {
            const std::vector<std::int8_t> ones(4096, 1);
            pass_ones = DeviceBuffer(context.device(), ones.size());
            pass_ones.copy_from_host(ones.data(), ones.size());
        }
        bool usable = g.gdn_value_dim == 128 && g.v_heads == 32 && g.gdn_dim == 128 && g.qk_heads == 16 &&
            (any_input || floating || layer.gdn_input.view.qdata);
        for (const auto* name : names) {
            const auto& b = weights.at(base + name);
            if (floating || (any_input && (&b == &first || &b == &second))) continue;
            const bool ok = device_channel(b) && b.encoding == ops::PackedRowEncoding::SQ8 && b.rotation_signs && !b.slots;
            if (!ok && index == 0)
                report(tuning.diagnostics, LogLevel::Info, "narrow pass: %s encoding %d channel %d signs %d\n", name, int(b.encoding),
                       int(device_channel(b)), int(b.rotation_signs != nullptr));
            usable &= ok;
        }
        if (!usable) continue;
        const auto &qkv = weights.at(base + names[0]), &z = weights.at(base + names[1]), &a = weights.at(base + names[2]),
                   &b = weights.at(base + names[3]), &out = weights.at(base + names[4]);
        if (qkv.rows != 8192 || z.rows != 4096 || a.rows != 32 || b.rows != 32 || out.rows != 2048 || qkv.width != 2048 || out.width != 4096)
            continue;
        if (!floating) weights.join_sq8_codes(std::array{base + names[2], base + names[3]}, context.stream());
        const auto q = qkv.packed_rows(), zr = z.packed_rows(), ar = a.packed_rows(), br = b.packed_rows(), o = out.packed_rows();
        // The BF16 row scales of qkv | z and a | b, whose codes are joined already.
        if (!floating) layer.pass_gdn_scales = DeviceBuffer(context.device(), (8192 + 4096 + 64) * 2);
        auto* at = static_cast<std::byte*>(layer.pass_gdn_scales.data());
        const auto copy = [&](std::size_t to, const void* from, std::size_t bytes) {
            CUDA_CHECK(hipMemcpyAsync(at + to, from, bytes, hipMemcpyDeviceToDevice, context.stream()));
        };
        if (!floating) {
            copy(0, q.scales, 8192 * 2);
            copy(8192 * 2, zr.scales, 4096 * 2);
            copy(12288 * 2, ar.scales, 32 * 2);
            copy(12320 * 2, br.scales, 32 * 2);
        }
        auto& w = layer.pass_gdn;
        // One copy of the codes: prefill and every other width read them where and as the pass does.
        if (consistent_decode && !any_input && !floating) tile_gdn_codes(base, layer);
        w.tiled = out.tile_columns;
        w.input = any_input || floating ? q.codes : static_cast<const std::uint8_t*>(layer.gdn_input.view.qdata);
        if (any_input || floating) w.input_code = pass_code(qkv);
        if (floating) w.output_code = pass_code(out);
        w.ones = static_cast<const std::int8_t*>(pass_ones.data());
        w.output_rows = {o.codes, o.groups, o.scales};
        w.input_rows[2] = {ar.codes, ar.groups, ar.scales};
        w.input_rows[3] = {br.codes, br.groups, br.scales};
        w.input_rows[0] = {q.codes, q.groups, q.scales};
        w.input_rows[1] = {zr.codes, zr.groups, zr.scales};
        w.output = o.codes;
        w.controls = reinterpret_cast<const std::int8_t*>(ar.codes);
        w.input_signs = q.signs;
        w.control_signs = ar.signs;
        w.output_signs = o.signs;
        w.input_scales = at;
        w.control_scales = floating ? nullptr : at + 12288 * 2;
        w.output_scales = o.scales;
        w.taps = layer.convolution.data();
        w.log_a = raw(base + "A_log", {g.v_heads}).data;
        w.bias = raw(base + "dt_bias", {g.v_heads}).data;
        w.gain = bf_weight(base + "norm.weight", {g.gdn_value_dim}).data;
        ++ready;
    }
    // The pass and prefill read the controls' own rows. The few other paths unpack them.
    if (tuning.narrow_pass > 1) {
        context.synchronize();
        for (auto& layer : layers)
            if (layer.pass_gdn.input) layer.gdn_control_weights = {}, layer.gdn_control_view.qdata = nullptr;
    }
    prepare_read_ahead();
    pass_counters = DeviceBuffer(context.device(), (control_counter() + 1) * sizeof(unsigned));
    CUDA_CHECK(hipMemsetAsync(pass_counters.data(), 0, pass_counters.size(), context.stream()));
    report(tuning.diagnostics, LogLevel::Info, "narrow pass: %d of %d linear-attention layers\n", ready, linear);
    prepare_pass_attention();
}

// Development: the activation scales of the pass between two requests, for comparisons in one load.
void Program::Impl::select_pass_forms(int mask) {
    context.synchronize();
    clear_graphs();
    tuning.pass_row_scales = mask;
}

// The read-ahead of the experiment: this layer's second mixer, its router, then the next layer's first mixer and input projection.
void Program::Impl::prepare_read_ahead() {
    constexpr std::size_t kMiB = std::size_t(1) << 20;
    for (std::size_t index = 0; index + 1 < layers.size(); ++index) {
        auto& layer = layers[index];
        const auto& next = layers[index + 1];
        if (!layer.pass_experts.tables) continue;
        layer.ahead_mid = layer.ahead_end = {};
        const auto mixer = [&](ops::pass::ReadAhead& list, std::size_t at, const char* which) {
            const auto base = kText + "layers." + std::to_string(at) + "." + which + "_hyper_connection.input_mix_weight_";
            for (const char* name : {"down.weight", "up.weight"}) {
                const auto& bank = weights.at(base + name);
                if ((device_channel(bank) && bank.encoding == ops::PackedRowEncoding::SQ8) || pass_float_rows(bank, bank.rows, bank.width))
                    list.add(bank.packed_rows().codes, std::size_t(bank.rows) * ops::code_bytes(pass_code(bank), bank.width));
            }
        };
        if (layer.compact >= 0) {
            mixer(layer.ahead_mid, index, "mlp");
            layer.ahead_mid.delay_us = 10;
        }
        layer.ahead_mid.add(layer.router.data(), std::min(kMiB, layer.router.size()));
        if (!owns(index + 1)) continue;             // the last layer of a stage: what follows is on another card
        mixer(layer.ahead_mid, index + 1, "attn");
        const auto& input = next.compact >= 0 ? next.gdn_input.view : next.attention_input.view;
        if (!input.qdata) continue;
        const void* codes = next.pass_gdn.input ? static_cast<const void*>(next.pass_gdn.input) : input.qdata;
        const std::size_t bytes = next.pass_gdn.input ? next.pass_gdn.input_code != ops::PackedRowEncoding::SQ8
            ? std::size_t(8192) * ops::code_bytes(next.pass_gdn.input_code, 2048) : std::size_t(12288) * 2048 : std::size_t(input.n) * input.k, first = std::min(bytes, 12 * kMiB);
        layer.ahead_mid.add(codes, first);
        layer.ahead_end.add(static_cast<const std::byte*>(codes) + first, std::min(bytes - first, 12 * kMiB));
    }
}

bool Program::Impl::pass_experts(const Tensor& input, const LayerState& layer, const Tensor& gates, Tensor& residual) {
    const auto& g = geometry;
    const int rows = input.ne[1];
    if (pass_groups && rows > pass_expert_rows()) {
        if (!layer.pass_experts.tables) return false;
        column_groups(rows, pass_expert_rows(), [&](int first, int n) {
            auto part = residual.slice(1, first, n);
            if (!pass_experts(input.slice(1, first, n), layer, gates.slice(1, first, n), part)) throw std::logic_error("a group of a narrow pass has no kernels");
        });
        return true;
    }
    if (!layer.pass_experts.tables || rows > pass_expert_rows() || !narrow_window(std::min(rows, kNarrowRows)) || !consistent_decode)
        return false;
    ComponentRange range("qwen4.moe");
    const KernelRegion scope_of(region, "experts");
    auto scope = work.scope();
    auto logits = alloc(g.experts + 1, rows);
    const auto scratch = work.alloc_bytes(ops::pass::expert_scratch_bytes(rows));
    const auto run = tuning.pass_row_scales & 4 ? ops::pass::row_scale::experts : ops::pass::experts;
    CUDA_CHECK(run(layer.pass_experts, input.data, logits.data, gates.data, residual.data, scratch.data,
                                  static_cast<unsigned*>(pass_counters.data()) + kGdnCounters + ops::pass::mixer_counters(), rows, context.stream(), layer.ahead_end, ahead.live));
    binding_observations.record(FusedPath::MoeNarrowA8);
    runs.ran(region, kPassInt8, nullptr, std::uint32_t(layer.pass_experts.gate), std::uint32_t(layer.pass_experts.down),
             std::uint32_t(layer.pass_experts.shared));
    return true;
}

Tensor Program::Impl::mix(Tensor& residual, const std::string& base, Tensor* injection,
           StreamUpdate* previous, Tensor out, ops::ProjectionReadAhead read_ahead) {
    const KernelRegion scope_of(region, "hyper-connections");
    ComponentRange range("qwen4.hyperconnection");
    const auto& g = geometry;
    if (!out.data) out = alloc(g.width, residual.ne[1]);
    auto scope = work.scope();
    if (exact_groups(residual.ne[1], exact_wide())) {
        const bool pending = previous && previous->pending;
        column_groups(residual.ne[1], exact_wide(), [&](int first, int n) {
            auto rows = residual.slice(1, first, n);
            Tensor injected;
            StreamUpdate carry{};
            if (injection) injected = injection->slice(1, first, n);
            if (previous) carry = {previous->value.slice(1, first, n), previous->gates.slice(1, first, n), pending};
            mix(rows, base, injection ? &injected : nullptr, previous ? &carry : nullptr, out.slice(1, first, n));
        });
        if (previous) previous->pending = false;
        return out;
    }
    if (narrow_mixer(base, residual, injection != nullptr)) {
        // One read of the matrices serves up to eight rows. The value of a row does not depend on the rows beside it.
        binding_observations.record(FusedPath::HcPipeline);
        ran("fused", nullptr, &weights.at(base + "input_mix_weight_down.weight"));
        const auto& down = weights.at(base + "input_mix_weight_down.weight");
        const auto& inject = injection ? weights.at(base + "block_inject_weight.weight") : down;
        const auto norm = raw(base + "hc_norm.weight", {residual.ne[0]});
        if (norm.dtype != DType::FP32) throw std::invalid_argument("Qwen4 stream gain requires FP32");
        const bool in_pass = pass_layers && consistent_decode;
        column_groups(residual.ne[1], in_pass && pass_groups ? pass_group_rows() : ops::narrow::kRows, [&](int first, int n) {
            auto step = work.scope();
            const auto rows = residual.slice(1, first, n);
            if (previous && previous->pending)
                CUDA_CHECK(ops::narrow::write_residual(previous->value.slice(1, first, n).data, previous->gates.slice(1, first, n).data,
                                                       rows.data, n, context.stream()));
            ops::PackedHcRead args{down.packed_rows(), inject.packed_rows(),
                weights.at(base + "input_mix_weight_up.weight").packed_rows(), static_cast<const float*>(norm.data), rows.data,
                nullptr, nullptr, nullptr, nullptr, nullptr, injection ? injection->slice(1, first, n).data : nullptr,
                out.slice(1, first, n).data, g.eps};
            args.encoding = pass_code(down);
            if (in_pass) {
                CUDA_CHECK(ops::pass::mixer(args, work.alloc_bytes(ops::pass::mixer_scratch_bytes(n)).data,
                                           static_cast<unsigned*>(pass_counters.data()) + kGdnCounters, n, context.stream(), tuning.narrow_pass > 1));
                return;
            }
            const ops::narrow::MixerScratch scratch{
                static_cast<float*>(work.alloc(DType::FP32, {ops::narrow::mixer_partial_floats(n)}).data),
                static_cast<float*>(work.alloc(DType::FP32, {g.streams, n}).data),
                static_cast<unsigned*>(narrow_counters.data())};
            CUDA_CHECK(ops::narrow::read_mixer(args, scratch, n, context.stream()));
        });
        if (previous) previous->pending = false;
        return out;
    }
    const bool verify_window = !batch_mode && verification_start >= 0 && residual.ne[1] > 1;
    const bool narrow_prefill = prefer_narrow_hyperconnection(residual.ne[1],
        use_decode_projections_for_prefill(residual.ne[1]));
    if (verify_window && ((!injection && !consistent_decode) || a8_decode || !ops::supports_packed_hc_pipeline(context.capabilities()))) {
        binding_observations.record(FusedPath::HcSerial);
        for (int i = 0; i < residual.ne[1]; ++i) {
            auto step = work.scope();
            auto row = residual.slice(1,i,1);
            Tensor injected;
            StreamUpdate carry{};
            if (injection) injected = injection->slice(1,i,1);
            if (previous) carry = {previous->value.slice(1,i,1),previous->gates.slice(1,i,1),previous->pending};
            mix(row, base, injection ? &injected : nullptr, previous ? &carry : nullptr, out.slice(1,i,1));
        }
        if (previous) previous->pending = false;
        return out;
    }
    const auto& up_bank = weights.at(base + "input_mix_weight_up.weight");
    const bool fused_up = !a8_decode &&
        (residual.ne[1] == 1 || verify_window || narrow_prefill) &&
        device_channel(up_bank) && ops::supports_sq8_hc_up_mix(context.capabilities(), g.streams, g.width,
            up_bank.width, up_bank.rows, up_bank.rotation_signs != nullptr);
    Tensor normalized;
    // Consistent execution mixes every column through the multi-column chain, one column included. The last mixer has no
    // injection gates: the chain then projects the first rows of its down weights in their place, into scratch.
    // BF16 mixers have only the chain, SQ9 ones also the fused kernels of one ordinary token.
    const bool float_rows = projection_operand(up_bank).float_rows();
    const bool one_sq9 = up_bank.encoding == ops::PackedRowEncoding::SQ9 && residual.ne[1] == 1 && injection;
    const bool chain = (consistent_decode && residual.ne[1] <= kExactWide) || (float_rows && !one_sq9);
    if (fused_up && (injection || chain)) {
        const auto& down_weight = weights.at(base + "input_mix_weight_down.weight");
        const auto& inject_weight = injection ? weights.at(base + "block_inject_weight.weight") : down_weight;
        if (supports_packed_hyperconnection(projection_operand(up_bank), projection_operand(down_weight), projection_operand(inject_weight),
                                            g.streams, g.width, context.capabilities())) {
            const bool pending = previous && previous->pending;
            const auto norm = raw(base + "hc_norm.weight", {residual.ne[0]});
            if (norm.dtype != DType::FP32) throw std::invalid_argument("Qwen4 stream gain requires FP32");
            const int columns = residual.ne[1];
            auto normalized = alloc(g.full_width(), columns);
            auto rotated = work.alloc(DType::FP32, {g.full_width(), columns});
            auto low_rank = alloc(256, columns);
            Tensor rotation;
            // A wide verification window can keep the fused per-column kernels of a single token instead of
            // the INT8 column chain.
            const bool fused_wide = verify_window && external_verification_width && tuning.verify_hc_a16 && columns <= 8;
            if ((columns > ops::kPackedHcFusedColumns && !fused_wide) || chain)
                rotation = work.alloc(DType::FP32, {g.full_width(), columns});
            const ops::PackedHcRead args{down_weight.packed_rows(), inject_weight.packed_rows(),
                up_bank.packed_rows(), static_cast<const float*>(norm.data), residual.data,
                pending ? previous->value.data : nullptr, pending ? previous->gates.data : nullptr,
                normalized.data, static_cast<float*>(rotated.data), low_rank.data,
                injection ? injection->data : alloc(g.streams, columns).data, out.data, g.eps, static_cast<float*>(rotation.data), read_ahead, up_bank.encoding};
            if (ops::supports_packed_hc_pipeline(context.capabilities())) {
                binding_observations.record(FusedPath::HcPipeline);
                ran("fused", nullptr, &down_weight);
                CUDA_CHECK(ops::packed_hc_pipelined(args, context.stream(), columns, fused_wide, chain));
                if (pending) previous->pending = false;
                return out;
            }
            if (!float_rows && ops::supports_packed_hc_stages(columns)) {
                binding_observations.record(FusedPath::HcPackedStages);
                ran("fused", nullptr, &down_weight);
                CUDA_CHECK(ops::packed_hc_norm_rotate(args, context.stream()));
                const ops::PackedProjectionSet set{{args.down, args.inject},
                    {args.low_rank, args.injection}, {256, 4}, 2};
                CUDA_CHECK(ops::project_packed_a16_set(set, ops::PackedRowEncoding::SQ8,
                    args.rotated, g.full_width(), context.stream(), 0.25f));
                CUDA_CHECK(ops::packed_hc_up_mix(args.up, args.low_rank, args.normalized, args.output, context.stream()));
                if (pending) previous->pending = false;
                return out;
            }
        }
    }
    // Large windows: prepare (update + norm + rotate + INT8 quantize + injection dots), the INT8 down GEMM with
    // a scale-SiLU epilogue, and an up-mix that rebuilds the normalized streams from the updated residual.
    if (injection && residual.ne[1] > kNarrowHcColumns && !a8_decode && !verify_window) {
        const auto& down_weight = weights.at(base + "input_mix_weight_down.weight");
        const auto& inject_weight = weights.at(base + "block_inject_weight.weight");
        if (supports_wide_hyperconnection(projection_operand(up_bank), projection_operand(down_weight), projection_operand(inject_weight),
                                          g.streams, g.width, context.capabilities())) {
            const int columns = residual.ne[1];
            const bool pending = previous && previous->pending;
            const auto norm = raw(base + "hc_norm.weight", {residual.ne[0]});
            if (norm.dtype != DType::FP32) throw std::invalid_argument("Qwen4 stream gain requires FP32");
            auto inverse = work.alloc(DType::FP32, {g.streams, columns});
            auto low_rank = alloc(256, columns);
            // Honor A16 prefill on devices that also support the INT8 mixer up projection.
            const bool float_rows = projection_operand(up_bank).float_rows();
            const bool int8_up = a8_prefill && !float_rows && supports_hc_large_up_mix_int8(context.capabilities());
            binding_observations.record(int8_up ? FusedPath::HcLargeI8 : FusedPath::HcLargeBf16);
            ran(int8_up ? "int8 matrix" : "float matrix", nullptr, &down_weight);
            Tensor staged_up{};
            if (!int8_up) {
                staged_up = up_bank.packed ? alloc(up_bank.width, up_bank.rows) : raw(base + "input_mix_weight_up.weight", {up_bank.width, up_bank.rows});
            }
            if (!int8_up && up_bank.packed) {
                // Arena storage may still be in use on the main stream; after this event the up weights are
                // prepared independently of the prepare stage and the down GEMM.
                fork_beside();
                CUDA_CHECK(ops::materialize_packed_rows(up_bank.packed_rows(), up_bank.encoding,
                    up_bank.width, 0, up_bank.rows, staged_up.data, expert_stream.stream()));
                up_weights_ready.record(expert_stream.stream());
            }
            const auto prepare = [&](void* codes, float* scales) {
                hc_large_prepare(residual, pending ? &previous->value : nullptr, pending ? &previous->gates : nullptr,
                    static_cast<const float*>(norm.data), inject_weight.packed_rows(), inject_weight.encoding, codes, scales,
                    inverse, *injection, g.eps, exec());
            };
            bool encoded = false;
            std::int8_t* low_codes = nullptr;
            float* low_scales = nullptr;
            if (float_rows) {
                auto scope = work.scope();
                const auto rows = down_weight.packed_rows();
                auto activations = alloc(down_weight.width, columns);
                void* library = work.alloc_bytes(4 << 20, 256).data;
                const void* matrix = ops::detail::float_matrix(rows.codes, rows.scales, !down_weight.packed, down_weight.rows,
                                                               down_weight.width, false, work, context.stream());
                prepare(activations.data, nullptr);
                ops::detail::float_product(matrix, activations.data, low_rank.data, down_weight.rows, down_weight.width, columns,
                                           library, context.stream());
                scale_silu(low_rank, 1.f / g.streams, exec());
            } else {
                // On gfx12 the down GEMM, its scale-SiLU epilogue and the per-token INT8 encoding of the low-rank vector
                // run as one kernel; the up-mix then reads the codes directly.
                if (int8_up) {
                    low_codes = static_cast<std::int8_t*>(work.alloc_bytes(std::size_t(columns) * 256, 256).data);
                    low_scales = static_cast<float*>(work.alloc_bytes(std::size_t(columns) * sizeof(float), 256).data);
                    encoded = ops::detail::hc_down_a8_encoded(channel_weight(down_weight), columns, work, low_codes, low_scales,
                                                              context.stream(), prepare);
                }
                if (!encoded) ops::detail::hc_down_a8(channel_weight(down_weight), columns, work, low_rank, context.stream(), prepare);
            }
            if (int8_up) {
                const auto up_rows = up_bank.packed_rows();
                if (encoded)
                    hc_large_up_mix_int8_encoded(low_codes, low_scales, columns, reinterpret_cast<const std::int8_t*>(up_rows.codes),
                        up_rows.scales, residual, inverse, static_cast<const float*>(norm.data), out,
                        static_cast<const std::uint16_t*>(hc_sigmoid_table.data()), exec());
                else hc_large_up_mix_int8(low_rank, reinterpret_cast<const std::int8_t*>(up_rows.codes), up_rows.scales,
                    residual, inverse, static_cast<const float*>(norm.data), out, work, exec());
            } else {
                if (up_bank.packed) up_weights_ready.wait(context.stream());
                hc_large_up_mix(low_rank, staged_up, residual, inverse, static_cast<const float*>(norm.data), out,
                                static_cast<const std::uint16_t*>(hc_sigmoid_table.data()), exec());
            }
            if (pending) previous->pending = false;
            return out;
        }
    }
    ran("general", a8_decode ? "INT8 decode has no fused mixer" : !injection ? "the last mixer has no injection" :
        "no fused kernel for this format, shape or width", &weights.at(base + "input_mix_weight_down.weight"));
    const bool batch_up = residual.ne[1] >= 32 && device_channel(up_bank) &&
        ops::supports_sq8_hc_up_mix(context.capabilities(), g.streams, g.width,
                                  up_bank.width, up_bank.rows, up_bank.rotation_signs != nullptr);
    Tensor staged_up{};
    if (batch_up) {
        staged_up = alloc(up_bank.width, up_bank.rows);
        // Arena storage may still be in use on the main stream. After this event the
        // up weights can be prepared independently of normalization and the down GEMM.
        fork_beside();
        CUDA_CHECK(ops::materialize_packed_rows(up_bank.packed_rows(), up_bank.encoding,
            up_bank.width, 0, up_bank.rows, staged_up.data, expert_stream.stream()));
        up_weights_ready.record(expert_stream.stream());
    }
    if (previous && previous->pending) {
        normalized = alloc(residual.ne[0], residual.ne[1]);
        const auto gain = raw(base + "hc_norm.weight", {residual.ne[0]});
        if (gain.dtype != DType::FP32) throw std::invalid_argument("Qwen4 stream gain requires FP32");
        inject_and_normalize_segments(residual, previous->value, previous->gates,
                                      gain, normalized, g.eps, exec());
        previous->pending = false;
    } else {
        normalized = normalize_streams(residual, base + "hc_norm.weight");
    }
    bool injection_launched=false;
    if (injection && normalized.ne[1]>=128) {
        const auto& bank=weights.at(base+"block_inject_weight.weight");
        if (device_channel(bank) && bank.rows==4 && bank.width==normalized.ne[0]) {
            binding_observations.record(FusedPath::HcInjection);
            auto decoded=alloc(bank.width,bank.rows);
            fork_beside();
            CUDA_CHECK(ops::materialize_packed_rows(bank.packed_rows(),bank.encoding,
                bank.width,0,bank.rows,decoded.data,expert_stream.stream()));
            auxiliary_blas.linear(normalized,decoded.data,bank.rows,*injection);
            experts_done.record(expert_stream.stream());
            injection_launched=true;
        }
    }
    Tensor down;
    if (injection && residual.ne[1] == 1) {
        std::array<Tensor, 2> mixed{{{}, *injection}};
        project_siblings(normalized, {&weights.at(base + "input_mix_weight_down.weight"),
                                      &weights.at(base + "block_inject_weight.weight")}, mixed,
                         1.f / g.streams);
        down = mixed[0];
    } else {
        down = project(normalized, base + "input_mix_weight_down.weight");
        if (injection && !injection_launched) linear(normalized, weights.at(base + "block_inject_weight.weight"), *injection);
        scale_silu(down, 1.f / g.streams, exec());
    }
    if (fused_up && down.ne[1] == 1) {
        binding_observations.record(FusedPath::HcTokenA16);
        CUDA_CHECK(ops::packed_hc_up_mix(up_bank.packed_rows(), down.data, normalized.data,
                                         out.data, context.stream()));
    } else if (down.ne[1] == 1 && a8_decode && g.streams == 4 && up_bank.rows == g.full_width() &&
        up_bank.rows >= 2048 && up_bank.width == down.ne[0] && up_bank.width <= 1024 &&
        up_bank.packed && up_bank.encoding == ops::PackedRowEncoding::SQ8) {
        binding_observations.record(FusedPath::HcTokenA8);
        const auto packed = work.alloc_bytes(ops::packed_a8_bytes(down.ne[0], 1));
        float* rotated = nullptr;
        if (up_bank.rotation_signs)
            rotated = static_cast<float*>(work.alloc(DType::FP32, {down.ne[0]}).data);
        CUDA_CHECK(ops::prepare_packed_a8(down.data, up_bank.rotation_signs, packed.data, rotated,
                                         down.ne[0], 1, context.stream()));
        CUDA_CHECK(ops::project_packed_a8_four_stream_mix(up_bank.packed_rows(), packed.data,
            down.ne[0], g.width, normalized.data, out.data, context.stream()));
    } else if (batch_up) {
        up_weights_ready.wait(context.stream());
        binding_observations.record(FusedPath::HcStaged);
        prefill_up_mix(down, staged_up, normalized, out, exec());
    } else {
        binding_observations.record(FusedPath::HcSeparate);
        auto up = alloc(up_bank.rows, down.ne[1]);
        linear(down, up_bank, up);
        stream_mix(normalized, up, out, g.streams, exec());
    }
    if (injection_launched) experts_done.wait(context.stream());
    return out;
}

Tensor Program::Impl::gdn(const Tensor& x, const std::string& base, LayerState& state, Tensor out, int prefix,
           const GdnBatch* batch, const std::int8_t* input_codes) {
    ComponentRange range("qwen4.gdn");
    const KernelRegion scope_of(region, "recurrent");
    // The projection and state layout are the Qwen3.5 MoE GDN layout.
    const auto& g = geometry;
    const int count = x.ne[1], kw = g.qk_heads * g.gdn_dim, vw = g.v_heads * g.gdn_value_dim;
    if (!out.data) out = alloc(g.width, count);
    auto scope = work.scope();
    if (batch && batch->rows > 1 && exact_groups(count, exact_wide())) {
        // Whole sequences in each group: a sequence's transitions fold in order.
        column_groups(batch->rows, std::max(1, exact_wide() / batch->width), [&](int first, int n) {
            GdnReplayRecords records;
            if (batch->records) {
                records = *batch->records;
                const int left = records.spec.layers * records.spec.record_capacity - first;
                records.conv = records.conv.slice(2, first, left);
                records.key = records.key.slice(3, first, left);
                records.value = records.value.slice(3, first, left);
                records.gate = records.gate.slice(3, first, left);
            }
            const GdnBatch part{batch->offsets.slice(0, first, n), batch->valid.data ? batch->valid.slice(0, first, n) : Tensor{},
                                n, batch->width, batch->records ? &records : nullptr, batch->first + first};
            gdn(x.slice(1, first * batch->width, n * batch->width), base, state,
                out.slice(1, first * batch->width, n * batch->width), prefix, &part);
        });
        return out;
    }
    const auto& a_bank = weights.at(base + "in_proj_a.weight");
    const auto& b_bank = weights.at(base + "in_proj_b.weight");
    // The decode-style projection kernels stay ahead of the generic path until the A8 prefill path
    // takes over at 32 tokens.
    const bool small_prefill = prefer_narrow_gdn(count, a8_decode,
        ops::detail::supports_gdn_decode_projections(context.capabilities()));
    const bool shared_decode = (count == 1 || small_prefill ||
        (batch && consistent_decode && count <= kExactWide) || (verification_start >= 0 && count >= 2 && count <= 8)) && state.gdn_output;
    const bool shared_control = shared_decode && state.gdn_control_view.n;
    const auto control_rows = [&]() -> const void* {
        if (state.gdn_control_weights.size()) return state.gdn_control_weights.data();
        auto* const rows = work.alloc_bytes(state.gdn_control_view.payload_bytes).data;
        write_gdn_controls(base, true, rows, context.stream());
        return rows;
    };
    const auto input_type = state.gdn_input.view.qtype;
    const bool fused_input = (input_type == QType::PQ_INT8_CHANNEL_BF16 || (input_type == QType::PQ_INT9_CHANNEL_BF16 && count == 1)) && !batch && shared_control && count <= 2 && verification_start < 0 &&
        state.gdn_input.view.unit_pquant_input_scales &&
        ops::detail::supports_gdn_decode_projections(context.capabilities());
    const bool joined_input = state.gdn_input.view.qdata != nullptr;
    const bool tiled = state.gdn_input.view.layout == QuantLayout::PquantChannelM128Tiles;
    const auto split_input = [&](const Tensor& input, const Weight& projection, const std::array<Tensor, 2>& outputs, bool allow_a8) {
        // Prompts of 33 to 64 tokens in INT8 too: 7 ms of 42 less at 64 tokens. In chunks of 64 tokens WikiText's KL against BF16 stays
        // (0.0656 against 0.0653), as does its loss.
        if (tiled) ops::detail::gdn_tiled_input(input, projection, outputs, work, context.stream(), allow_a8, tuning.narrow_pass > 1);
        else ops::detail::pquant_split(input, projection, outputs, &work, context.stream(), allow_a8);
    };
    const auto project_output = [&](const Tensor& input, const Weight& projection) {
        if (tiled) ops::detail::gdn_tiled_output(input, projection, out, work, context.stream());
        else ops::detail::pquant_linear(input, projection, out, &work, context.stream());
    };
    const auto* packed_qkv = shared_control && !joined_input && !batch && count == 1 &&
        !a8_decode && verification_start < 0 && x.is_contiguous()
        ? &weights.at(base + "in_proj_qkv.weight") : nullptr;
    const auto* packed_z = packed_qkv ? &weights.at(base + "in_proj_z.weight") : nullptr;
    const bool fused_packed_input = packed_qkv && g4_bits(packed_qkv->encoding) &&
        packed_qkv->encoding == packed_z->encoding && !g4_sliced(*packed_qkv, count, 0, packed_qkv->rows);
    const float* packed_rotation = nullptr;
    const bool unpacked_input = !joined_input && state.gdn_unpacked.view.scales != nullptr;
    const bool shared_prefill = a8_prefill && count >= 32 && !shared_decode && state.gdn_output && (joined_input || unpacked_input);
    Tensor mixed, z_flat, a, b, rotated;
    const bool overlap_controls = shared_prefill && device_channel(a_bank) && device_channel(b_bank)
        && a_bank.rows<128 && b_bank.rows<128 && a_bank.width==x.ne[0] && b_bank.width==x.ne[0];
    if (overlap_controls) {
        // The rows of both controls as BF16, one after the other: one product, beside the input projection.
        auto controls = alloc(a_bank.rows + b_bank.rows, count);
        a = controls.slice(0, 0, a_bank.rows);
        b = controls.slice(0, a_bank.rows, b_bank.rows);
        const auto rows = alloc(x.ne[0], controls.ne[0]);
        fork_beside();
        write_gdn_controls(base, false, rows.data, expert_stream.stream());
        if (!try_float_window(auxiliary_blas, x, rows.data, controls.ne[0], controls))
            auxiliary_blas.linear(x, static_cast<const std::uint16_t*>(rows.data), controls.ne[0], controls);
        experts_done.record(expert_stream.stream());
    }
    // A recorded window projects straight into its convolution record. The batched path records its rows' windows;
    // a consistent verifier window records its single row.
    if (window_recorded && (batch || prefix || count != int(verified.size())))
        throw std::logic_error("a recorded window runs its GDN layers whole");
    const GdnReplayRecords* records = batch ? batch->records : window_recorded ? &records_for(count).records : nullptr;
    const auto record_layer = records ? records->layer(state.compact, batch ? batch->rows : 1) : GdnReplayRecordLayer{};
    const auto projected_input = [&] {
        return record_layer.conv.data ? record_layer.conv.view({g.gdn_channels(), count}) : alloc(g.gdn_channels(), count);
    };
    const auto& qkv_weight = weights.at(base + "in_proj_qkv.weight");
    const auto& z_weight = weights.at(base + "in_proj_z.weight");
    // Steps in place and several sequences at once are ours, not the experiment's: narrow_pass 2 selects them.
    const bool in_pass = batch && (tuning.narrow_pass > 1 ? batch->records || batch->width == 1 : batch->records && batch->rows == 1);
    if (state.pass_gdn.input && in_pass && !batch->valid.data && pass_takes(count) &&
        batch->rows * batch->width == count && consistent_decode && x.is_contiguous() && out.data && out.is_contiguous()) {
        const auto view = gdn_states->layer_view(state.compact, batch->offsets);
        const ConstStateFieldView conv_field = view.conv, recurrent_field = view.recurrent;
        const auto scratch = work.alloc_bytes(ops::pass::gdn_scratch_bytes(count));
        ops::pass::GdnWindow window{x.data,
            ops::common::operand::state_field_base<const float>(recurrent_field), ops::common::operand::state_field_base<const std::uint16_t>(conv_field),
            recurrent_field.records.byte_offsets.data, projected_input().data, record_layer.key.data, record_layer.value.data,
            record_layer.gate.data, pass_counters.data(), out.data, g.eps, g.sigmoid_gdn, batch->rows};
        window.exact = exact_recurrence();
        if (ahead.possible && batch->records && batch->rows == 1 && count <= ops::pass::kRoundRows) {
            const auto replay = [&](int side) {
                return static_cast<std::byte*>(ahead.replay.data()) +
                    (std::size_t(side) * layers.size() + std::size_t(state.compact)) * ops::pass::gdn_replay_bytes(); };
            window.replay = replay(record_side);
            if (ahead.accepted) {
                window.before = replay(record_side ^ 1);
                window.before_projected = record_sets.at(2 * ahead.accepted_rows + (record_side ^ 1)).records.layer(state.compact, 1).conv.data;
                window.accepted = ahead.accepted;
                window.source = ahead.source;
            }
        }
        window.shape = ahead.shape ? ahead.shape + 5 * batch->first : nullptr;
        if (window.shape && !window.replay) window.replay = work.alloc_bytes(std::size_t(batch->rows) * ops::pass::gdn_replay_bytes()).data;
        const auto run = tuning.pass_row_scales & 1 ? ops::pass::row_scale::gdn : ops::pass::gdn;
        CUDA_CHECK(run(state.pass_gdn, window, scratch.data, count, context.stream(), state.ahead_mid));
        binding_observations.record(batch->records ? FusedPath::GdnReplay : FusedPath::GdnBatch);
        const char* pass_form = ops::float_encoding(state.pass_gdn.input_code) ? kPassFloat : kPassInt8;
        for (const auto* bank : {&qkv_weight, &z_weight}) ran(pass_form, nullptr, bank);
        for (const auto* bank : {&a_bank, &b_bank}) ran("fused", nullptr, bank);
        runs.ran(region, pass_form, nullptr, std::uint32_t(state.pass_gdn.output_code));        // the output projection
        return out;
    }
    if (ahead.accepted || ahead.shape) throw std::logic_error("a pass issued ahead and a draft tree need the narrow pass's recurrence");
    if (shared_prefill || fused_packed_input || (shared_decode && joined_input))
        for (const auto* bank : {&qkv_weight, &z_weight})
            ran(fused_packed_input ? "fused" : joined_input ? joined_name(*bank) : "joined int8", nullptr, bank);
    if (overlap_controls || shared_control)
        for (const auto* bank : {&a_bank, &b_bank}) {
            ran(shared_control ? "fused" : "unpacked bf16", nullptr, bank);
        }
    if (batch && batch->records && batch->rows == 1 && !batch->valid.data && shared_control && joined_input && state.gdn_output &&
        count <= ops::detail::kGdnChainColumns && ops::detail::supports_gdn_projection_geometry(g.gdn_dim, g.gdn_value_dim, g.qk_heads, g.v_heads)) {
        // A short verification window of one sequence runs the whole layer as one persistent kernel.
        ops::detail::GdnWindowChain chain;
        chain.x = x;
        chain.input = &state.gdn_input.view;
        chain.output = state.gdn_output;
        chain.out = out;
        if (ops::detail::gdn_window_chain_supported(chain, context.capabilities())) {
            chain.controls = control_rows();
            chain.log_a = raw(base + "A_log", {g.v_heads});
            chain.bias = raw(base + "dt_bias", {g.v_heads});
            chain.conv = Tensor(state.convolution.span(), DType::BF16, {g.gdn_channels(), 4});
            chain.gain = bf_weight(base + "norm.weight", {g.gdn_value_dim});
            chain.state = gdn_states->layer_view(state.compact, batch->offsets);
            chain.record = record_layer;
            chain.decay = work.alloc(DType::FP32, {g.v_heads, count});
            chain.beta = work.alloc(DType::FP32, {g.v_heads, count});
            chain.z = alloc(vw, count);
            chain.y = alloc(vw, count);
            chain.rotated = alloc(vw, count);
            if (count > kExactColumns) chain.rotated_x = alloc(x.ne[0], count);
            chain.eps = g.eps;
            chain.scale = 1.f / std::sqrt(float(g.gdn_dim));
            chain.sigmoid = g.sigmoid_gdn;
            if (!window_chain_flags.size()) window_chain_flags = DeviceBuffer(context.device(), ops::detail::gdn_window_chain_flag_bytes());
            binding_observations.record(FusedPath::GdnWindowChain);
            ran("fused", nullptr, &weights.at(base + "out_proj.weight"));
            ops::detail::launch_gdn_window_chain(chain, window_chain_flags.data(), window_chains++, exec());
            return out;
        }
    }
    if (shared_prefill) {
        mixed = projected_input();
        z_flat = alloc(vw, count);
        const std::array<Tensor, 2> outputs{mixed, z_flat};
        auto input = state.gdn_input.view;
        if (!joined_input) input = state.gdn_unpacked.view;
        if (!input.qdata) input.qdata = input_codes ? input_codes : unpack_rows({&qkv_weight, &z_weight});
        if (ops::detail::try_gdn_prefill_input(x, input, mixed, z_flat, work, context.stream())) {
            binding_observations.record(FusedPath::GdnWideNative);
        } else {
            binding_observations.record(FusedPath::GdnWideJoined);
            split_input(x, input, outputs, true);
        }
        if (!overlap_controls) {
            std::array<Tensor, 2> control;
            project_siblings(x, {&a_bank, &b_bank}, control);
            a = control[0];
            b = control[1];
        }
    } else if (fused_packed_input) {
        binding_observations.record(FusedPath::GdnPacked);
        packed_rotation = prepare_token(x, packed_qkv->rotation_signs, false).a16;
        z_flat = alloc(vw, count);
    } else if (shared_decode && !joined_input) {
        // qkv/z on their own codecs; the controls take the rotated input like the joined path.
        mixed = projected_input();
        z_flat = alloc(vw, count);
        std::array<Tensor, 2> projected{mixed, z_flat};
        const auto& qkv_bank = weights.at(base + "in_proj_qkv.weight");
        const auto& z_bank = weights.at(base + "in_proj_z.weight");
        const bool share_rotated = shared_control && x.is_contiguous() && mixed.is_contiguous() && z_flat.is_contiguous() &&
            g4_sliced(qkv_bank, count, 0, mixed.ne[0]) && g4_sliced(z_bank, count, 0, z_flat.ne[0]);
        const auto rotate_controls = [&] {
            if (state.gdn_rotation_view.rotation_signs) {
                rotated = alloc(x.ne[0], count);
                ops::detail::rotate_pquant_bf16_input(x, state.gdn_rotation_view, rotated, context.stream());
            } else {
                rotated = x;
            }
        };
        binding_observations.record(share_rotated ? FusedPath::GdnRotatedSplit : FusedPath::GdnSplit);
        if (share_rotated) rotate_controls();
        project_siblings(x, {&qkv_bank, &z_bank}, projected, 0.f, share_rotated ? &rotated : nullptr);
        if (shared_control) {
            if (!share_rotated) rotate_controls();
        } else {
            std::array<Tensor, 2> control;
            project_siblings(x, {&a_bank, &b_bank}, control);
            a = control[0];
            b = control[1];
        }
    } else if (shared_decode) {
        binding_observations.record(fused_input ? FusedPath::GdnFused : FusedPath::GdnJoined);
        if (!fused_input) mixed = projected_input();
        z_flat = alloc(vw, count);
        auto projection = state.gdn_input.view;
        if (shared_control && projection.rotation_signs) {
            rotated = alloc(x.ne[0], count);
            ops::detail::rotate_pquant_bf16_input(x, projection, rotated, context.stream());
            projection.rotation_signs = nullptr;
        } else {
            rotated = x;
        }
        if (!fused_input) {
            const std::array<Tensor, 2> outputs{mixed, z_flat};
            split_input(rotated, projection, outputs, false);
        }
        if (!shared_control) {
            std::array<Tensor, 2> control;
            project_siblings(x, {&a_bank, &b_bank}, control);
            a = control[0];
            b = control[1];
        }
    } else {
        binding_observations.record(FusedPath::GdnSplit);
        std::array<Tensor, 4> projected;
        project_siblings(x, {&weights.at(base + "in_proj_qkv.weight"), &weights.at(base + "in_proj_z.weight"),
                             &a_bank, &b_bank}, projected);
        mixed = projected[0];
        z_flat = projected[1];
        a = projected[2];
        b = projected[3];
        if (record_layer.conv.data) {
            copy_device(record_layer.conv.data, mixed.data, mixed.bytes());
            mixed = record_layer.conv.view({g.gdn_channels(), count});
        }
    }
    auto z = z_flat.view({g.gdn_value_dim, g.v_heads, count});
    auto q = alloc(kw, count);
    auto k = alloc(kw, count);
    auto v = alloc(vw, count);
    Tensor conv(state.convolution.span(), DType::BF16, {g.gdn_channels(), 4});
    Tensor conv_state(state.conv.span(), DType::BF16, {g.gdn_channels(), 3});
    // Wide chunks: the convolution also normalizes the queries and keys (the arithmetic of the recurrence's own step).
    const bool normalize_in_conv = !batch && !window_recorded && verification_start < 0 && !fused_input &&
        !fused_packed_input && count >= 128 && context.capabilities().capability >= 80 &&
        g.gdn_dim == 128 && g.gdn_value_dim == 128 && g.qk_heads == 16 && g.v_heads == 32;
    std::optional<LinearAttentionStateLayerView> batch_state;
    if (batch) {
        batch_state = gdn_states->layer_view(state.compact, batch->offsets);
        const auto rows = mixed.view({g.gdn_channels(), batch->width, batch->rows});
        auto qb = q.view({kw, batch->width, batch->rows});
        auto kb = k.view({kw, batch->width, batch->rows});
        auto vb = v.view({vw, batch->width, batch->rows});
        if (batch->records) {
            ops::detail::launch_gdn_projected_conv_record(rows, conv, batch_state->conv, batch->valid,
                                                          qb, kb, vb, context.stream());
        } else {
            const ops::detail::gdn_input::HistoryDestination destination{
                batch_state->conv.records.storage.data,
                static_cast<const std::int64_t*>(batch->offsets.data), nullptr,
                batch_state->conv.field.tensor.region.offset, 0};
            ops::detail::launch_gdn_projected_conv_snapshot(rows, conv, batch_state->conv, batch->valid,
                                                            destination, qb, kb, vb, context.stream());
        }
    } else if (window_recorded) {
        // Read-only: the window's raw projections are its record; the commit folds the accepted rows into the history.
        batch_state = gdn_states->layer_view(state.compact, Tensor(window_offsets.span(), DType::I64, {1}));
        auto qb = q.view({kw, count, 1}), kb = k.view({kw, count, 1}), vb = v.view({vw, count, 1});
        ops::detail::launch_gdn_projected_conv_record(mixed.view({g.gdn_channels(), count, 1}), conv, batch_state->conv,
                                                      Tensor{}, qb, kb, vb, context.stream());
    } else if (verification_start >= 0) {
        auto source = prefix ? prefix_slot(state.conv_prefixes, conv_state, prefix-1) : conv_state;
        Tensor slots(state.conv_prefixes.span(), DType::BF16, {g.gdn_channels(), 3, std::int32_t(state.conv_prefixes.size() / conv_state.bytes())});
        auto destinations = slots.slice(2, prefix, count);
        ops::causal_conv1d_silu_split(mixed, conv, source, destinations, q, k, v, exec());
    } else if (normalize_in_conv) {
        ops::causal_conv1d_silu_split_normalized_qk(mixed, conv, conv_state, q, k, v, exec());
    } else if (!fused_input && !fused_packed_input) {
        ops::causal_conv1d_silu_split(mixed, conv, conv_state, conv_state, q, k, v, exec());
    }

    auto decay = work.alloc(DType::FP32, {g.v_heads, count});
    auto beta = work.alloc(DType::FP32, {g.v_heads, count});
    const auto a_log = raw(base + "A_log", {g.v_heads});
    const auto dt_bias = raw(base + "dt_bias", {g.v_heads});
    if (overlap_controls) experts_done.wait(context.stream());
    if (fused_input) {
        ops::detail::gdn_decode_input_2048(rotated, state.gdn_input.view, control_rows(),
            a_log, dt_bias, decay, beta, conv, conv_state, state.recurrence.data(),
            q, k, v, z_flat, context.stream());
    } else if (fused_packed_input) {
        ops::detail::gdn_decode_packed_input_2048(packed_qkv->packed_rows(), packed_z->packed_rows(), packed_qkv->encoding,
            packed_rotation, control_rows(), a_log, dt_bias, decay, beta,
            conv, conv_state, q, k, v, z_flat, context.stream());
    } else if (shared_control) {
        // With a counter the last block adds up the parts. A cooperative launch goes to a queue of its own: the host would wait for this one.
        // One launch at a time may count here, which rules out a batch's groups of columns.
        auto* arrival = tuning.narrow_pass > 1 && !batch && pass_counters.size()
            ? static_cast<unsigned*>(pass_counters.data()) + control_counter() : nullptr;
        auto controls = state.gdn_control_view;
        controls.qdata = control_rows();
        column_groups(count, batch && consistent_decode ? kExactColumns : count, [&](int first, int n) {
            ops::gdn_control_proj(rotated.slice(1, first, n), ops::SingleProjectionWeight{controls},
                                  a_log, dt_bias, {decay.slice(1, first, n), beta.slice(1, first, n), arrival}, work, exec());
        });
    }
    else
        gdn_control(a, b, a_log, dt_bias, decay, beta, exec());
    Tensor recurrent(state.recurrence.span(), DType::FP32, {g.gdn_dim, g.gdn_value_dim, g.v_heads});
    auto y = work.alloc(DType::BF16, {g.gdn_value_dim, g.v_heads, count});
    if (batch) {
        const int t = batch->width, r = batch->rows;
        auto qb = q.view({g.gdn_dim, g.qk_heads, t, r});
        auto kb = k.view({g.gdn_dim, g.qk_heads, t, r});
        auto vb = v.view({g.gdn_value_dim, g.v_heads, t, r});
        auto yb = y.view({g.gdn_value_dim, g.v_heads, t, r});
        const auto decay_rows = decay.view({g.v_heads, t, r});
        const auto beta_rows = beta.view({g.v_heads, t, r});
        const float scale = 1.f / std::sqrt(float(g.gdn_dim));
        binding_observations.record(batch->records ? FusedPath::GdnReplay : FusedPath::GdnBatch);
        if (batch->records)
            ops::gated_delta_net_replay_record(qb, kb, vb, decay_rows, beta_rows, scale, batch_state->recurrent,
                batch->valid, {record_layer.key, record_layer.value, record_layer.gate}, yb, exec());
        else
            ops::gated_delta_net_batch_update(qb, kb, vb, decay_rows, beta_rows, scale, true,
                batch_state->recurrent, batch_state->recurrent, yb, exec());
    } else if (window_recorded) {
        const float scale = 1.f / std::sqrt(float(g.gdn_dim));
        binding_observations.record(FusedPath::GdnReplay);
        auto yw = y.view({g.gdn_value_dim, g.v_heads, count, 1});
        ops::gated_delta_net_replay_record(q.view({g.gdn_dim, g.qk_heads, count, 1}), k.view({g.gdn_dim, g.qk_heads, count, 1}),
            v.view({g.gdn_value_dim, g.v_heads, count, 1}), decay.view({g.v_heads, count, 1}), beta.view({g.v_heads, count, 1}),
            scale, batch_state->recurrent, Tensor{}, {record_layer.key, record_layer.value, record_layer.gate}, yw, exec());
    } else if (verification_start >= 0) {
        auto source = prefix ? prefix_slot(state.recurrence_prefixes, recurrent, prefix-1) : recurrent;
        Tensor slots(state.recurrence_prefixes.span(), DType::FP32,
                     {g.gdn_dim, g.gdn_value_dim, g.v_heads, std::int32_t(state.recurrence_prefixes.size() / recurrent.bytes())});
        auto destinations = slots.slice(3, prefix, count);
        ops::gated_delta_net(q.view({g.gdn_dim,g.qk_heads,count}), k.view({g.gdn_dim,g.qk_heads,count}),
                             v.view({g.gdn_value_dim,g.v_heads,count}), decay, beta, 1.f / std::sqrt(float(g.gdn_dim)),
                             true, work, source, destinations, y, exec());
    } else ops::gated_delta_net(q.view({g.gdn_dim, g.qk_heads, count}), k.view({g.gdn_dim, g.qk_heads, count}),
        v.view({g.gdn_value_dim, g.v_heads, count}), decay, beta, 1.f / std::sqrt(float(g.gdn_dim)),
        !normalize_in_conv, work, recurrent, y, exec(), ops::GdnGateRange::NonPositive);
    const auto gain = bf_weight(base + "norm.weight", {g.gdn_value_dim});
    if (shared_prefill && ops::detail::try_gdn_prefill_output(y, gain, z, *state.gdn_output,
            g.eps, g.sigmoid_gdn, out, work, context.stream())) {
        binding_observations.record(FusedPath::GdnOutputNative);
        ran("fused", nullptr, &weights.at(base + "out_proj.weight"));
        return out;
    }
    auto norm = work.alloc(DType::BF16, {g.gdn_value_dim, g.v_heads, count});
    const bool fused_output = fused_input || fused_packed_input;
    if ((fused_output || (batch && shared_decode && count <= (consistent_decode ? kExactWide : 8))) &&
        state.gdn_output->rotation_signs && state.gdn_output->unit_pquant_input_scales &&
        !state.gdn_output->pre_rotation_scales) {
        binding_observations.record(fused_output ? FusedPath::GdnOutputPacked : FusedPath::GdnOutputRotated);
        ran("fused", nullptr, &weights.at(base + "out_proj.weight"));
        auto projection = *state.gdn_output;
        ops::detail::gdn_decode_norm_rotate(y, gain, z, projection.rotation_signs, g.eps, g.sigmoid_gdn,
                                           norm, projection.qdata, context.stream());
        projection.rotation_signs = nullptr;
        if (fused_output)
            ops::detail::gdn_decode_output_4096(norm.view({vw,count}), projection, out, exec());
        else
            project_output(norm.view({vw,count}), projection);
        return out;
    }
    if (g.sigmoid_gdn)
        ops::sigmoid_gated_rmsnorm(y, gain, z, g.eps, norm, exec());
    else
        ops::silu_gated_rmsnorm(y, gain, z, g.eps, norm, exec());
    const auto norm_input = norm.view({vw, count});
    if (shared_decode) {
        ran("fused", nullptr, &weights.at(base + "out_proj.weight"));
        project_output(norm_input, *state.gdn_output);
    } else
        linear(norm_input, weights.at(base + "out_proj.weight"), out);
    return out;
}

void Program::Impl::fork_beside() {
    if (aql::woven_into(expert_stream.stream()) == context.stream()) return;       // in the main stream's queue it waits for that anyway
    routes_ready.record(context.stream());
    routes_ready.wait(expert_stream.stream());
}

Tensor Program::Impl::attention(const Tensor& x, const std::string& base, LayerState& layer,
                 const Tensor& positions, int frontier, bool stationary_shape, Tensor out, bool state_only, Tensor prepared_qkv, Tensor projection_input, Tensor prepared_index) {
    ComponentRange range("qwen4.attention");
    const KernelRegion scope_of(region, "attention");
    const auto& g = geometry;
    const int count = x.ne[1], q_width = g.attn_heads * g.attn_dim;
    if (!out.data) out = alloc(g.width, count);
    if (!state_only && !prepared_qkv.data && !projection_input.data && pass_attention(x, layer, positions, frontier, out, stationary_shape)) return out;
    auto scope = work.scope();
    std::array<Tensor, 3> projected;
    const bool shared_decode = count == 1 && !a8_decode && layer.attention_output;
    // The index work reads only the layer's input: a few rows run it on a stream of its own, beside the projections.
    const bool beside = prepared_index.data ? index_beside : count <= 16 && !state_only && !batch_mode && !one_stream();
    if (beside && !prepared_index.data) fork_beside();
    if (beside) mark_scratch();
    const auto on_index_stream = [&](auto&& work_items) {
        const auto main = beside ? context.exchange_stream(expert_stream.stream()) : nullptr;
        work_items();
        if (beside) context.exchange_stream(main);
    };
    bool index_joined = !beside;
    const auto join_index = [&] {
        if (std::exchange(index_joined, true)) return;
        experts_done.record(expert_stream.stream());
        experts_done.wait(context.stream());
    };
    const bool shared_small = count > 1 && count <= 32 && verification_start < 0 && !prepared_qkv.data &&
        layer.attention_output && layer.attention_input.view.unit_pquant_input_scales;
    const bool shared_prefill = count >= 32 && !shared_small && a8_prefill && layer.attention_output;
    if (shared_small || shared_prefill || prepared_qkv.data || shared_decode)
        for (const char* part : {"q_proj.weight", "k_proj.weight", "v_proj.weight"}) {
            const auto& bank = weights.at(base + part);
            ran(joined_name(bank), nullptr, &bank);
        }
    const auto& rotary_positions = chunk_axes.rows.data ? chunk_axes.rows : positions;
    Tensor joined_rows;
    if (count <= 16 && (shared_decode || prepared_qkv.data)) {
        joined_rows = prepared_qkv;
        if (!joined_rows.data) {
            joined_rows = alloc(layer.attention_input.view.n, count);
            ops::detail::pquant_linear(x, layer.attention_input.view, joined_rows, &work, context.stream());
        }
        if (!supports_joined_attention(joined_rows, rotary_positions, g.attn_dim, g.attn_heads, g.kv_heads, g.rotary, g.theta)) {
            prepared_qkv = joined_rows;
            joined_rows = {};
        }
    }
    if (joined_rows.data) {
        binding_observations.record(prepared_qkv.data ? FusedPath::QkvPrepared : FusedPath::QkvJoined);
        const auto kv_width = g.kv_heads * g.attn_dim;
        projected[2] = count == 1 ? joined_rows.slice(0, 2 * q_width + kv_width, kv_width) : alloc(kv_width, count);
    } else if (shared_small) {
        const auto kv_width = g.kv_heads * g.attn_dim;
        projected = {alloc(q_width * 2, count), alloc(kv_width, count), alloc(kv_width, count)};
        binding_observations.record(FusedPath::QkvNarrow);
        ops::detail::pquant_a16_split(x, layer.attention_input.view, projected, work, context.stream());
    } else if (shared_prefill || (prepared_qkv.data && count > 1)) {
        const auto kv_width = g.kv_heads * g.attn_dim;
        projected = {alloc(q_width * 2, count), alloc(kv_width, count), alloc(kv_width, count)};
        // Rows that only leave their keys and values need no queries.
        const int first_query = state_only && tuning.narrow_pass > 1 ? count : 0;
        const bool direct = shared_prefill && !prepared_qkv.data && ops::detail::try_attention_prefill_qkv(
            x, layer.attention_input.view, projected, work, context.stream(), first_query);
        binding_observations.record(direct ? FusedPath::QkvDirect : prepared_qkv.data ? FusedPath::QkvPrepared : FusedPath::QkvJoined);
        if (!direct) {
            auto joined = prepared_qkv;
            if (!joined.data) {
                joined = alloc(layer.attention_input.view.n, count);
                ops::detail::pquant_linear(x, layer.attention_input.view, joined, &work, context.stream(), true);
            }
            std::size_t offset = 0;
            for (auto& tensor : projected) {
                const auto row_bytes = std::size_t(tensor.ne[0]) * sizeof(std::uint16_t);
                CUDA_CHECK(hipMemcpy2DAsync(tensor.data, row_bytes,
                    static_cast<const std::byte*>(joined.data) + offset,
                    std::size_t(joined.ne[0]) * sizeof(std::uint16_t),
                    row_bytes, count, hipMemcpyDeviceToDevice, context.stream()));
                offset += row_bytes;
            }
        }
    } else if (shared_decode) {
        binding_observations.record(prepared_qkv.data ? FusedPath::QkvPrepared : FusedPath::QkvJoined);
        const int query = q_width * 2, kv_width = g.kv_heads * g.attn_dim;
        auto joined = prepared_qkv;
        if (!joined.data) {
            joined = alloc(query + 2 * kv_width, count);
            ops::detail::pquant_linear(x, layer.attention_input.view, joined, &work, context.stream());
        }
        projected = {joined.slice(0, 0, query), joined.slice(0, query, kv_width),
                     joined.slice(0, query + kv_width, kv_width)};
    } else {
        binding_observations.record(FusedPath::QkvSeparate);
        project_siblings(x, {&weights.at(base + "q_proj.weight"), &weights.at(base + "k_proj.weight"),
                             &weights.at(base + "v_proj.weight")}, projected);
    }
    auto& [qg, k_raw, v_flat] = projected;
    auto gate = alloc(q_width, count);
    auto v = v_flat.view({g.attn_dim, g.kv_heads, count});
    auto q = work.alloc(DType::BF16, {g.attn_dim, g.attn_heads, count});
    auto k = work.alloc(DType::BF16, {g.attn_dim, g.kv_heads, count});
    const auto q_gain = bf_weight(base + "q_norm.weight", {g.attn_dim}), k_gain = bf_weight(base + "k_norm.weight", {g.attn_dim});
    if (joined_rows.data) {
        Tensor values = count == 1 ? Tensor{} : v_flat;
        prepare_joined_attention(joined_rows, q_gain, k_gain, rotary_positions, g.eps, q, gate, k, values, exec());
    } else if (count >= 128 && g.attn_dim == 256 && g.attn_heads == 16 && g.kv_heads == 2 && g.rotary == 64 && g.theta == 1.e7f &&
               rotary_positions.ne[1] == 1 && qg.is_contiguous() && k_raw.is_contiguous()) {
        prepare_attention_qk_prefill(qg, k_raw, q_gain, k_gain, rotary_positions, g.eps, q, k, gate, exec());
    } else {
        auto q_raw = alloc(q_width, count);
        split_attention_query(qg, q_raw, gate, g.attn_dim, exec());
        ops::rmsnorm(q_raw.view({g.attn_dim, g.attn_heads, count}), q_gain, g.eps, true, q, exec());
        ops::rmsnorm(k_raw.view({g.attn_dim, g.kv_heads, count}), k_gain, g.eps, true, k, exec());
        ops::rope(rotary_positions, g.rotary, g.theta, q, k, exec());
    }
    auto attended = projection_input.data ? projection_input.view({g.attn_dim, g.attn_heads, count})
                                          : work.alloc(DType::BF16, {g.attn_dim, g.attn_heads, count});
    const Tensor row(attention_sequence_row.span(), DType::I32, {1});
    if (beside) keep_scratch();
    auto index_query_raw = alloc(g.index_dim * g.index_heads, count);
    Tensor index_keys(layer.index_keys.span(), DType::BF16, {g.index_dim, index_ring});
    Tensor index_blocks(layer.index_blocks.span(), protected_index ? DType::I8 : DType::BF16, {g.index_dim, index_storage_blocks()});
    const int dense_limit = g.selection_budget + g.compression - 1;
    // A batched step with any sparse row runs every row sparse at one shared capacity, except in consistent execution.
    const int dense_rows = shared_blocks && !consistent_decode ? 0 : std::clamp(dense_limit - frontier, 0, count);
    on_index_stream([&] {
        ComponentRange index_range("qwen4.qsa-index");
        auto index = prepared_index.data ? prepared_index : project_index(x, base + "indexer.index_qk_proj.weight");
        save_index_rows(index, index_keys, index_query_raw, positions, g.index_dim, exec());
        commit_index_blocks(index_keys, positions, bf_weight(base + "indexer.k_layernorm.weight", {g.index_dim}),
                            index_blocks, protected_index ? layer.index_scales.span().data : nullptr, g.compression, g.rotary, g.theta, g.eps, exec(),
                            chunk_axes.blocks);
    });
    if (beside) keep_scratch();
    if (state_only) {
        join_index();
        const auto cache = kv->execution_view(active).layer_view(layer.indexed);
        ops::kv_cache_append(k, v, positions, count > 4
            ? stage_prefill(cache, layer.indexed, frontier + count, frontier, frontier, false) : cache, exec());
        persist_prefill();
        return {};
    }
    // Prefill windows take two tokens a wave (vector_waves.cuh). The sums are taken in another order than by the tiled kernels, so a prompt that
    // runs as a captured graph (it starts at 0) must take them too, or it has other scores than the same prompt outside one.
    const bool waves = tuning.narrow_pass > 1 && (!stationary_shape || frontier == 0) &&
        supports_tuned_qsa(g.attn_dim, g.attn_heads, g.kv_heads);
    if (dense_rows) {
        auto dense = attended.slice(2, 0, dense_rows);
        auto dense_q = q.slice(2, 0, dense_rows);
        auto dense_k = k.slice(2, 0, dense_rows);
        auto dense_v = v.slice(2, 0, dense_rows);
        auto dense_positions = positions.slice(0, 0, dense_rows);
        const QsaWorkload workload{frontier, frontier + dense_rows, context_size, dense_limit,
                                   g.compression, g.selection_budget, stationary_shape || consistent_decode,
                                   prepared_qkv.data != nullptr,
                                   shared_small && frontier == 0 && dense_rows == count,
                                   tuning.flexible_qsa, false, waves};
        const auto binding = qsa_dense(dense_q, dense_k, dense_v, gate.slice(1, 0, dense_rows), dense_positions, row,
                  kv->execution_view(active).layer_view(layer.indexed), kv->batch_layer_view(layer.indexed),
                  workload, work, dense, exec());
        binding_observations.record(FusedPath(unsigned(FusedPath::QsaPaged) + unsigned(binding)));
    }
    if (const int sparse_rows = count - dense_rows; sparse_rows) {
        const int sparse_first = frontier + dense_rows;
        const int visible_blocks = (frontier + count) / g.compression;
        // Decode replay fixes only the launch extent. The current
        // position still determines the causal selection boundary.
        const int blocks = shared_blocks ? shared_blocks
            : stationary_shape ? index_block_capacity(frontier + count) : visible_blocks;
        const auto* live_positions = stationary_shape ? static_cast<const int*>(positions.data) : nullptr;
        const auto cache = kv->execution_view(active).layer_view(layer.indexed);
        // Prefill rows read a staged history; over a streamed KV their append also writes there.
        const bool window_rows = consistent_decode && prepared_qkv.data;
        const bool staged_rows = sparse_rows > 4 && !window_rows;
        const auto prefill_view = staged_rows
            ? stage_prefill(cache, layer.indexed, frontier + count, frontier, sparse_first) : cache;
        const auto append_sparse = [&](CudaExecutionView execution) {
            ops::kv_cache_append(k.slice(2, dense_rows, sparse_rows), v.slice(2, dense_rows, sparse_rows),
                positions.slice(0, dense_rows, sparse_rows), prefill_view, execution);
        };
        const bool overlap_append = protected_kv && sparse_rows >= 128;
        if (overlap_append) {
            fork_beside();
            append_sparse(expert_execution);
            experts_done.record(expert_stream.stream());
        }
        // Verification rows (prepared QKV) reuse the decode shortlist per query.
        const bool compact_decode = protected_kv && protected_index &&
            (sparse_rows == 1 || (prepared_qkv.data && (sparse_rows <= 4 || window_rows))) &&
            can_use_compact_decode(sparse_rows, blocks, g.compression, g.selection_budget);
        const int shortlist_stride = compact_decode ? kCompactDecodeStride : g.selection_budget + g.compression;
        auto selected = work.alloc(DType::I32, {shortlist_stride, sparse_rows});
        if (!compact_decode) join_index();
        const auto select_blocks = [&] {
            ComponentRange index_range("qwen4.qsa-index");
            auto index_query = work.alloc(DType::BF16, {g.index_dim, g.index_heads, sparse_rows});
            const auto keys = index_blocks.slice(1, 0, blocks);
            ops::rmsnorm(index_query_raw.slice(1, dense_rows, sparse_rows).view({g.index_dim, g.index_heads, sparse_rows}),
                         bf_weight(base + "indexer.q_layernorm.weight", {g.index_dim}),
                         g.eps, true, index_query, exec());
            index_rope(index_query, sparse_first, 1, g.rotary, g.theta, exec(), live_positions, chunk_axes.rows, dense_rows);
            // With narrow_pass 2 short prompts take the fused scores too: the same values without a BLAS product and its correction pass.
            const bool fused_index = protected_index && supports_protected_index_scores(
                context.capabilities(), g.index_heads, g.index_dim, blocks, sparse_rows,
                tuning.narrow_pass > 1 && !live_positions && !prepared_qkv.data);
            // Limit the score tile so selection scratch also fits the arena. The plan of a windowed prefill holds a whole tile of both.
            const auto available = work.capacity() - work.used();
            const std::size_t score_budget = !fused_index ? kQsaIndexScoreBytes : windowed_prefill ? kQsaFusedIndexScoreBytes
                : std::min<std::size_t>(kQsaFusedIndexScoreBytes, available / 2);
            const bool shared_selection = fused_index && protected_kv &&
                can_share_qsa_blocks(sparse_rows, context_size, g.compression, selected.ne[0], exec());
            // Readers that share the blocks of two queries need no order in the lists.
            const bool in_registers = tuning.narrow_pass > 1 && shared_selection && !live_positions &&
                supports_register_selection(blocks, g.compression, g.selection_budget);
            const auto floats_per_row = in_registers ? qsa_register_row_stride(blocks) : fused_index ? blocks :
                blocks * (g.index_heads + int(protected_index));
            const int tile = std::clamp(int(score_budget / (floats_per_row * sizeof(float))),
                                        1, sparse_rows);
            const auto queries = index_query.view({g.index_dim, sparse_rows * g.index_heads});
            Tensor packed, meta;
            const bool bf16_index_decode = protected_index && (sparse_rows == 1 || compact_decode) &&
                supports_bf16_decode_index_scores(context.capabilities());
            if (protected_index && !bf16_index_decode) {
                packed = work.alloc(DType::I8,{g.index_dim, queries.ne[1]});
                meta = work.alloc(DType::FP32,{3, queries.ne[1]});
                pack_index_queries(queries,packed,meta,exec());
            }
            binding_observations.record(bf16_index_decode ? FusedPath::IndexBf16Decode : fused_index ? FusedPath::IndexProtected : protected_index ? FusedPath::IndexInt8Blas : FusedPath::IndexBf16Blas);
            if (in_registers && !bf16_index_decode &&
                qsa_select_listed(packed, meta, keys, layer.index_scales.span().data, selected, sparse_first, work, exec())) return;
            for (int offset = 0; offset < sparse_rows; offset += tile) {
                const auto scope = work.scope();
                const int rows = std::min(tile, sparse_rows - offset);
                const int score_heads = protected_index ? 1 : g.index_heads;
                // The partitioned selector reads score rows through a stride, so rows can sit on a pitch that
                // is not a multiple of 4 KiB. At chunk boundaries `blocks` is a multiple of 1024, and
                // contiguous rows then all land on the same memory channels (3x slower scoring).
                const int padded_stride = in_registers ? qsa_register_row_stride(blocks) : qsa_score_row_stride(blocks);
                const auto padded_bytes = std::size_t(padded_stride) * rows * score_heads * sizeof(float) + 4096;
                const bool padded_scores = in_registers || (fused_index && !bf16_index_decode &&
                    padded_bytes <= work.capacity() - work.used() &&
                    qsa_partitioned_selection(rows, blocks, sparse_first + offset, score_heads, g.compression,
                                              g.selection_budget, live_positions != nullptr,
                                              work.capacity() - work.used() - padded_bytes));
                auto score_rows = work.alloc(DType::FP32, {padded_scores ? padded_stride : blocks, rows * score_heads});
                auto logits = padded_scores ? score_rows.slice(0, 0, blocks) : score_rows;
                auto shortlist = selected.slice(1, offset, rows);
                if (bf16_index_decode) {
                    auto rotated = work.alloc(DType::BF16,{g.index_dim,g.index_heads*rows});
                    bf16_decode_index_scores(queries, keys, layer.index_scales.span().data, rotated, logits, exec());
                } else if (fused_index) {
                    protected_index_scores(packed.slice(1,offset*g.index_heads,rows*g.index_heads),
                        keys,layer.index_scales.span().data,meta.slice(1,offset*g.index_heads,rows*g.index_heads),logits,exec());
                } else if (protected_index) {
                    const int first_head = offset * g.index_heads, heads = rows * g.index_heads;
                    auto dots = work.alloc(DType::I32,{(blocks+3)/4*4, heads});
                    blas_on().integer_scores(packed.slice(1,first_head,heads), index_blocks.slice(1,0,dots.ne[0]), dots);
                    restore_index_scores(dots,keys,layer.index_scales.span().data,
                                         meta.slice(1,first_head,heads),logits,exec());
                } else blas_on().scores(queries.slice(1, offset * g.index_heads, rows * g.index_heads), keys, logits);
                if (in_registers) qsa_select_in_registers(score_rows, blocks, shortlist, sparse_first + offset, exec());
                else qsa_select(logits, shortlist, sparse_first + offset, score_heads, g.compression,
                           g.selection_budget, work, exec(), live_positions ? live_positions + offset : nullptr,
                           !shared_selection);
            }
        };
        if (compact_decode) on_index_stream(select_blocks);
        else select_blocks();
        if (selection_log && !graph_enabled) {
            // Qualification only: a synchronous copy of the real selections (tools/probes/selection_trace_probe.py).
            context.synchronize();
            std::vector<std::int32_t> rows(std::size_t(selected.ne[0]) * sparse_rows);
            CUDA_CHECK(hipMemcpy(rows.data(), selected.data, rows.size() * sizeof(rows[0]), hipMemcpyDeviceToHost));
            const std::int32_t header[] = {layer.indexed, sparse_first, sparse_rows, std::int32_t(selected.ne[0]),
                                           blocks, g.compression};
            std::fwrite(header, sizeof(header), 1, selection_log.get());
            std::fwrite(rows.data(), sizeof(rows[0]), rows.size(), selection_log.get());
        }
        if (overlap_append) experts_done.wait(context.stream());
        else append_sparse(exec());
        join_index();
        persist_prefill();
        auto sparse = attended.slice(2, dense_rows, sparse_rows);
        const auto sparse_q = q.slice(2, dense_rows, sparse_rows);
        const auto sparse_gate = gate.slice(1, dense_rows, sparse_rows);
        // Two neighbouring queries read the keys they selected, a shared one once. Each still attends to its own keys only.
        const int visible = frontier + count;
        const bool shared = can_share_qsa_blocks(sparse_rows, context_size, g.compression, selected.ne[0], exec());
        const bool grouped = tuning.narrow_pass > 1 && visible > 4096 && visible <= kQsaSparseTiledMaxVisible && shared;
        const QsaWorkload workload{frontier, visible, context_size, dense_limit,
                                   g.compression, g.selection_budget, stationary_shape,
                                   prepared_qkv.data != nullptr, false, tuning.flexible_qsa, grouped, waves && shared};
        const auto sparse_positions = positions.slice(0, dense_rows, sparse_rows);
        const auto staged = staged_rows ? prefill_view
            : qsa_resolves_sparse_pages(sparse_q, selected, workload, cache)
            ? resolve_selection(cache, layer.indexed, selected, sparse_positions, nullptr, 1,
                                sparse_rows, active)
            : cache;
        const auto binding = qsa_sparse(sparse_q, sparse_gate, sparse_positions, selected, cache, staged,
                   workload, work, sparse, exec());
        binding_observations.record(FusedPath(unsigned(FusedPath::QsaPaged) + unsigned(binding)));
    }
    if (projection_input.data) {
        join_index();
        return projection_input;
    }
    auto flat = attended.view({q_width, count});
    if (shared_prefill && ops::detail::try_protected_prefill_linear(flat, *layer.attention_output, out, work, context.stream())) {
        binding_observations.record(FusedPath::AttentionOutNative);
        ran("fused", nullptr, &weights.at(base + "o_proj.weight"));
        return out;
    }
    if (shared_decode || shared_small) {
        ran("fused", nullptr, &weights.at(base + "o_proj.weight"));
        ops::detail::pquant_linear(flat, *layer.attention_output, out, &work, context.stream());
    } else
        linear(flat, weights.at(base + "o_proj.weight"), out);
    join_index();
    return out;
}

void Program::Impl::routed_experts_bf16(const Tensor& input, const Bank& gate, const Bank& down,
                         const Tensor& ids, const Tensor& coeff, Tensor& output, bool use_slots) {
    auto scope = work.scope();
    const auto& g = geometry;
    const int count = ids.numel();
    const auto* experts = static_cast<const int*>(ids.data);
    auto both = alloc(2 * g.intermediate, count);
    auto activation = alloc(g.intermediate, count);
    auto values = alloc(g.width, count);
    CUDA_CHECK(ops::project_packed_routed_bf16(gate.packed_rows(use_slots), gate.encoding, input.data,
        g.width, 2 * g.intermediate, experts, count, g.paths, both.data, context.stream()));
    rounded_swiglu(both.slice(0, 0, g.intermediate), both.slice(0, g.intermediate, g.intermediate),
                   activation, exec());
    CUDA_CHECK(ops::project_packed_routed_bf16(down.packed_rows(use_slots), down.encoding, activation.data,
        g.intermediate, g.width, experts, count, 1, values.data, context.stream()));
    reduce_routes(values, ids, coeff, output, exec());
}

Tensor Program::Impl::moe(const Tensor& input, const std::string& base, const LayerState& layer, Tensor output,
                          bool stage_next) {
    ComponentRange range("qwen4.moe");
    const KernelRegion scope_of(region, "experts");
    const auto& g = geometry;
    const int count = input.ne[1];
    if (!output.data) output = alloc(g.width, count);
    auto scope = work.scope();
    if (exact_groups(count, kExactWide)) {
        column_groups(count, kExactWide, [&](int first, int n) {
            moe(input.slice(1, first, n), base, layer, output.slice(1, first, n), stage_next);
        });
        return output;
    }
    const auto& gate_bank = weights.at(base + "experts.gate_up_proj");
    const auto& down_bank = weights.at(base + "experts.down_proj");
    const bool wave_tiles = gate_bank.tile_columns == ops::kWaveTiles;
    const bool a8_window = a8_prefill && count > 1 && (batch_mode || verification_start < 0);
    if (wave_tiles && count > 256 && !a8_window) {   // the general path, in workspace the packed prefill reserved
        column_groups(count, 256, [&](int first, int n) { moe(input.slice(1, first, n), base, layer, output.slice(1, first, n), stage_next); });
        return output;
    }
    const int routed = g.paths * count;
    const bool file_experts = weights.residency().experts_file_backed();
    const bool use_slots = gate_bank.slots && down_bank.slots && (!file_experts || shifter_native::slots::use_file_expert_slots(routed, g.experts));
    auto ids = work.alloc(DType::I32, {g.paths, count});
    auto coeff = work.alloc(DType::FP32, {g.paths, count});
    auto shared_coeff = work.alloc(DType::FP32, {count});
    // Consistent execution projects every window through one tensor-core schedule, one column included.
    const bool uniform_router = consistent_decode && count <= kExactWide && g.width == 2048 &&
        input.dtype == DType::BF16 && input.is_contiguous();
    const bool vector_router = !batch_mode && verification_start >= 0 && count > 1 && !uniform_router;
    const bool mma_router = uniform_router || (!vector_router &&
        prefer_router_mma(count, g.width, input.dtype == DType::BF16 && input.is_contiguous()));
    // cuBLAS projects the zero-padded rows too, so its logit columns stay aligned.
    auto router_logits = alloc(vector_router || mma_router ? g.experts + 1 : router_rows(), count);
    const bool packed_moe_geometry = ops::supports_packed_routed_swiglu_a8(
        g.width, g.intermediate, g.experts, g.paths);
    const auto& shared_gate = weights.at(base + "shared_expert.gate_proj.weight");
    const auto& shared_up = weights.at(base + "shared_expert.up_proj.weight");
    const auto& shared_down = weights.at(base + "shared_expert.down_proj.weight");
    const int narrow = batch_mode && consistent_decode ? std::max(kExactWide, tuning.narrow_moe_columns) : tuning.narrow_moe_columns;
    const bool fused = count <= narrow && !a8_decode && packed_moe_geometry &&
        supports_fused_narrow_moe(projection_operand(gate_bank), projection_operand(down_bank),
            projection_operand(shared_gate), projection_operand(shared_up), projection_operand(shared_down),
            g.width, g.intermediate, g.shared, g.experts);
    // Windows of two or more tokens take INT8 tensor cores with the A8 prefill activation quantizer:
    // tokens that share an expert read it once. Single-token execution uses A16 kernels, and so does a
    // verification window when the profile asks for the arithmetic of a single token.
    // The input is quantized on the expert stream while the router runs.
    // A BF16 shared expert has only the A8 kernels.
    const bool bf16_shared = shared_gate.encoding == ops::PackedRowEncoding::BF16;
    const bool a16_window = !bf16_shared && verification_start >= 0 && external_verification_width && tuning.verify_moe_a16 && !consistent_decode;
    const bool a8n = fused && (count >= 2 || consistent_decode || bf16_shared) && !a16_window;
    std::optional<ops::PackedMoeDecodeWeights> banks;
    if (fused) banks = ops::PackedMoeDecodeWeights{gate_bank.packed_rows(use_slots), down_bank.packed_rows(use_slots),
        shared_gate.packed_rows(), shared_up.packed_rows(), shared_down.packed_rows(), gate_bank.encoding,
        shared_gate.encoding, down_bank.encoding};
    MemorySpan a8n_input;
    if (a8n) {
        a8n_input = ops::allocate_fused_moe_gate(work, g.width, count, true);
        const auto stream = one_stream() ? context.stream() : expert_stream.stream();
        if (!one_stream()) fork_beside();
        CUDA_CHECK(ops::prepare_packed_moe_a8n(*banks, input.data, a8n_input.data, g.width, count, stream));
        if (!one_stream()) experts_done.record(stream);
    }
    const bool overlap = count <= narrow && !a8_decode &&
        supports_specialized_router(g.experts, g.paths) && supports_rounded_route_overlap(context.capabilities());
    if (overlap) binding_observations.record(FusedPath::MoeOverlap);
    const auto route = [&] {
        if (vector_router) {
            binding_observations.record(FusedPath::RouterVectors);
            blas_on().batched_vectors(input, layer.router.data(), router_logits);
        } else if (mma_router) {
            binding_observations.record(FusedPath::RouterMma);
            CUDA_CHECK(ops::router_logits_mma(layer.router.data(), input.data, router_logits.data,
                                              g.experts + 1, g.width, count, context.stream(), uniform_router));
        } else {
            binding_observations.record(FusedPath::RouterBlas);
            if (!try_float_window(blas_on(), input, layer.router.data(), g.experts + 1, router_logits))
                blas_on().linear(input, layer.router.data(), router_logits.ne[0], router_logits);
        }
        select_rounded_routes(router_logits, g.experts, ids, coeff, shared_coeff, exec(), overlap);
    };
    const auto address = [](const void* ptr) { return reinterpret_cast<std::uintptr_t>(ptr); };
    const bool graph_moe = file_graphs_enabled && use_slots && fused && count == 1;
    if (graph_moe) file_moe_segment({0, address(&layer), address(input.data), address(router_logits.data),
                                    address(ids.data), address(coeff.data), address(shared_coeff.data)}, route);
    else route();
    int deferred_layer = -1;
    auto after_join = [&] {
        if (deferred_layer < 0) return;
        // Keep promotion inside the captured segment. The next layer can
        // reuse the temporary staging planes as soon as this copy finishes.
        if (graph_enabled) {
            CUDA_CHECK(cuda_slots::promote_after_join(weights.residency().expert_slots(), deferred_layer,
                replay_budget, context.stream(), replay_policy>=4 ? weights.residency().stage_tables() : nullptr));
            return;
        }
        routes_ready.record(context.stream());
        routes_ready.wait(stage_stream.stream());
        CUDA_CHECK(cuda_slots::promote_after_join(weights.residency().expert_slots(), deferred_layer,
                                                 replay_budget, stage_stream.stream(),
                                                 replay_policy>=4 ? weights.residency().stage_tables() : nullptr));
    };
    if (const int counted = route_layer(base); counted >= 0) {
        // Routing is counted for the tier; host-resident experts this call routes to are copied
        // into the layer's device view: the routed ones for a narrow call; a wide call takes
        // the whole layer on the copy engine, prefetched while the layer before it ran.
        auto* counts = static_cast<std::int32_t*>(route_counts.data()) + std::size_t(counted) * g.experts;
        if (file_experts)
            weights.residency().stage_file_layer(counted, static_cast<const std::int32_t*>(ids.data), routed, g.experts, context.stream());
        const bool staged = weights.residency().layer_staged(counted);
        // A RAM-limited store with an expert that only the file holds: the CPU worker serves every width-one miss, and a
        // call of more tokens takes the wide path (it reads those experts from the file); the slot kernels would copy nothing.
        const bool file_only = !weights.residency().gpu_serves_misses();
        if (!file_experts && use_slots && shifter_native::slots::use_ram_expert_slots(routed) && !(file_only && count > 1)) {
            if (std::size_t(counted) < stage_issued.size()) stage_issued[counted] = 0;
            const bool run_cpu = (replay_cpu_visits || file_only) && tuning.cpu_expert_misses && count == 1 && fused &&
                verification_start < 0 && cpu_miss::supports(gate_bank) && cpu_miss::supports(down_bank);
            // The warm pass of a partial store runs before the store covers every expert. Its output is discarded, so a
            // host without the CPU expert path (AVX2 and FMA) may still time and size it on the GPU.
            if (file_only && !run_cpu && !(warming && tuning.partial_expert_store))
                throw std::runtime_error("a RAM-limited expert store has experts only in the file: a GPU-side miss "
                                         "(no CPU expert path for a width-one step) cannot be served");
            const int policy = count == 1 && fused ? replay_policy : (replay_policy ? 1 : 0);
            if (policy >= 2 && policy < 5) deferred_layer = counted;
            // The legacy recycle policy reads transient staging on the side stream.
            // Shared residency copies directly to a spare slot on its own stream.
            if (!graph_enabled && policy == 4 && (!run_cpu || replay_split)) {
                routes_ready.record(stage_stream.stream());
                routes_ready.wait(context.stream());
            }
            CUDA_CHECK(resolve_expert_slots(weights.residency().expert_slots(), weights.residency().stage_tables(), counted,
                static_cast<const int*>(ids.data), routed, g.experts, counts,
                weights.residency().adaptive_expert_slots(), context.stream(), !run_cpu, policy, replay_window, nullptr, run_cpu && replay_split, run_cpu ? replay_cost : shifter_native::assignment::Calibration{}, replay_warp));
            if (run_cpu) {
                if (!cpu_miss_workspace) {
                    cpu_miss_workspace = std::make_shared<cpu_miss::Workspace>();
                    cpu_miss_workspace->worker.configure_team(tuning.expert_team_cores, tuning.expert_team_warm,
                                                             tuning.expert_team_active_us);
                }
                auto& host_work = *cpu_miss_workspace;
                const auto request_storage = work.alloc_bytes(sizeof(cuda_slots::ExpertMissRequest));
                auto* request = static_cast<cuda_slots::ExpertMissRequest*>(request_storage.data);
                auto& job = cpu_miss::prepare(gate_bank, down_bank, g.experts, routed_stream.stream(),
                                              gather_threads(), host_work, weights.residency().pooled() ? &weights.residency() : nullptr);
                const bool push = mapped_expert_request && replay_policy && expert_notify;
                const bool join_notice = push && std::getenv("SHIFTER_CUDA_JOIN_NOTICE");
                const auto gpu_output = work.alloc_bytes((g.paths + 1) * g.width * sizeof(float));
                const auto local = [&] {
                    if (replay_split)
                        CUDA_CHECK(cuda_slots::stage_other_misses(weights.residency().expert_slots(),
                            weights.residency().stage_tables(), counted, context.stream()));
                    if (a8n) {
                        auto [activated, down_input] = ops::allocate_fused_moe_down(work, g.intermediate, 1, g.paths, true);
                        experts_done.wait(context.stream());
                        CUDA_CHECK(ops::project_packed_moe_a8n(*banks, input.data, static_cast<const int*>(ids.data),
                            static_cast<const float*>(coeff.data), static_cast<const float*>(shared_coeff.data),
                            g.width, g.intermediate, a8n_input.data, activated.data, down_input.data, output.data,
                            context.stream(), false, 1, true, &request->mask, static_cast<float*>(gpu_output.data)));
                        return;
                    }
                    const auto gate_input = ops::allocate_fused_moe_gate(work, g.width, 1, false);
                    auto [activated, down_input] = ops::allocate_fused_moe_down(work, g.intermediate, 1, g.paths, false);
                    CUDA_CHECK(ops::project_packed_moe_a16(*banks, input.data, static_cast<const int*>(ids.data),
                        static_cast<const float*>(coeff.data), static_cast<const float*>(shared_coeff.data),
                        g.width, g.intermediate, static_cast<float*>(gate_input.data), activated.data,
                        static_cast<float*>(down_input.data), output.data, context.stream(), false, 1, &request->mask,
                        static_cast<float*>(gpu_output.data)));
                };
                shifter_native::experts::schedule_decode(
                    [&] {
                        if (push) {
                            if (!host_work.service)
                                host_work.service = std::make_unique<cuda_slots::ExpertNoticeService>(cpu_miss::execute_notice);
                            auto& svc=*host_work.service;
                            CUDA_CHECK(cuda_slots::notify_miss(request,static_cast<const int*>(ids.data),
                                weights.residency().expert_slot_map(counted),input.data,context.stream(),
                                svc.device,0,reinterpret_cast<std::uintptr_t>(&job),replay_split,
                                replay_split ? weights.residency().expert_slots()+counted : nullptr));
                        } else {
                            CUDA_CHECK(cuda_slots::export_expert_misses(request, static_cast<const int*>(ids.data),
                                weights.residency().expert_slot_map(counted), input.data, context.stream(),
                                mapped_expert_request ? host_work.mapped_request : nullptr, replay_split,
                                replay_split ? weights.residency().expert_slots()+counted : nullptr));
                            routes_ready.record(context.stream());
                            if (!mapped_expert_request) {
                                routes_ready.wait(routed_stream.stream());
                                CUDA_CHECK(hipMemcpyAsync(host_work.request.data(), request, sizeof(*request),
                                    hipMemcpyDeviceToHost, routed_stream.stream()));
                            }
                            if (async_expert_replay) {
                                CUDA_CHECK(hipLaunchHostFunc(routed_stream.stream(), cpu_miss::callback, &job));
                                experts_done.record(routed_stream.stream());
                            }
                        }
                    },
                    [] {},
                    local,
                    [&] {
                        if (push) {
                            auto& svc=*host_work.service;
                            if (!join_notice)
                                CUDA_CHECK(cuda_slots::await_miss(&request->mask,svc.device,0,context.stream()));
                        } else if (async_expert_replay) {
                            experts_done.wait(context.stream());
                        } else {
                            // Optional replay timing. Host waits can include earlier layers in flight.
                            FILE* const log = replay_policy ? miss_timing.get() : nullptr;
                            const bool trace = log;
                            using Timing = cpu_miss::MissTiming;
                            Timing timing;
                            const auto wait = trace ? Timing::now() : 0;
                            if (mapped_expert_request) routes_ready.synchronize();
                            else CUDA_CHECK(hipStreamSynchronize(routed_stream.stream()));
                            if (trace) timing.begin = Timing::now();
                            cpu_miss::compute(job, trace ? &timing : nullptr);
                            if (trace) {
                                const auto end = Timing::now();
                                {
                                    std::fprintf(log,"%d %u %lld %lld %lld %lld %lld %lld %d %d\n", counted,
                                        job.request->mask, wait, timing.begin, timing.gate, timing.rotate,
                                        timing.down, end, int(gate_bank.encoding), int(down_bank.encoding));
                                    if (counted == 39) std::fflush(log);
                                }
                            }
                        }
                        if (push || async_expert_replay || job.request->mask) {
                            binding_observations.record(FusedPath::MoeCpuMiss);
                            const auto* notice = join_notice ? host_work.service->device : nullptr;
                            CUDA_CHECK(ops::join_packed_moe_a16(static_cast<const float*>(gpu_output.data),
                                host_work.mapped_output, &request->mask, static_cast<const float*>(coeff.data),
                                g.width, output.data, context.stream(), 1, false,
                                notice ? &notice->ready : nullptr, notice ? &notice->done : nullptr));
                        }
                    });
                binding_observations.record(FusedPath::MoeNarrowA16);
                after_join();
                return output;
            }
        } else if (!shifter_native::slots::use_ram_expert_slots(routed) || !weights.residency().experts_tiered() ||
                   (file_only && count > 1)) {
            CUDA_CHECK(count_routes(static_cast<const std::int32_t*>(ids.data), routed, g.experts, counts, context.stream()));
            if (staged) {
                if (use_slots && routed_stage_prefill() &&
                    weights.residency().prefill_layer_ram_covered(counted)) {
                    auto selected = work.alloc(DType::I32, {(g.experts + 31) / 32});
                    const bool predicted = !stage_issued.empty() && stage_issued[counted];
                    if (predicted) {
                        CUDA_CHECK(hipStreamWaitEvent(context.stream(), stage_ready[counted], 0));
                        stage_issued[counted] = 0;
                    }
                    CUDA_CHECK(cuda_slots::stage_selected_slots(weights.residency().expert_slots(),
                        weights.residency().stage_tables(), counted, g.experts, static_cast<const int*>(ids.data),
                        routed, static_cast<unsigned*>(selected.data), context.stream(),
                        predicted ? prefill_predictions[counted] : cuda_slots::ExpertSelection{}));
                } else if (counted < int(geometry.layers.size()))
                    stage_wide(counted, stage_next && !routed_stage_prefill());
                else weights.residency().stage_layer(counted, context.stream());
            }
        } else {
            if (std::size_t(counted) < stage_issued.size()) stage_issued[counted] = 0;
            CUDA_CHECK(stage_experts(weights.residency().stage_tables(), counted, static_cast<const std::int32_t*>(ids.data),
                                     routed, context.stream(), counts, g.experts, staged,
                                     weights.residency().cold_cache_auto() || weights.residency().cold_cache_enabled()));
        }
    }
    if (fused) {
        ran("fused", nullptr, &gate_bank, &down_bank, &shared_gate);
        if (a8n) {
            binding_observations.record(FusedPath::MoeNarrowA8);
            auto& gate_x = a8n_input;
            auto [activated, down_x] = ops::allocate_fused_moe_down(work, g.intermediate, count, g.paths, true);
            const auto routes_out = work.alloc_bytes(std::size_t(count) * (g.paths + 1) * g.width * sizeof(float));
            if (!one_stream()) experts_done.wait(context.stream());
            CUDA_CHECK(ops::project_packed_moe_a8n(*banks, input.data, static_cast<const int*>(ids.data),
                static_cast<const float*>(coeff.data), static_cast<const float*>(shared_coeff.data),
                g.width, g.intermediate, gate_x.data, activated.data, down_x.data, output.data,
                context.stream(), overlap, count, true, nullptr, static_cast<float*>(routes_out.data)));
            return output;
        }
        binding_observations.record(FusedPath::MoeNarrowA16);
        const auto gate_input = ops::allocate_fused_moe_gate(work, g.width, count, false);
        auto [activated, down_input] = ops::allocate_fused_moe_down(work, g.intermediate, count, g.paths, false);
        const auto project = [&] {
            CUDA_CHECK(ops::project_packed_moe_a16(*banks, input.data, static_cast<const int*>(ids.data),
                static_cast<const float*>(coeff.data), static_cast<const float*>(shared_coeff.data),
                g.width, g.intermediate, static_cast<float*>(gate_input.data), activated.data,
                static_cast<float*>(down_input.data), output.data, context.stream(), overlap, count));
        };
        if (graph_moe) file_moe_segment({1, address(&layer), address(input.data), address(ids.data),
            address(coeff.data), address(shared_coeff.data), address(gate_input.data), address(activated.data),
            address(down_input.data), address(output.data)}, project);
        else project();
        after_join();
        return output;
    }
    if (mtp_depth && verification_start >= 0 && !batch_mode && count > 1 && count <= 8) {
        binding_observations.record(FusedPath::MoeSerial);
        for (int i=0;i<count;++i) moe(input.slice(1,i,1),base,layer,output.slice(1,i,1),stage_next);
        return output;
    }
    const bool packed_a8 = packed_moe_geometry && a8_window;
    // A stream can be a queue of the card of its own, and launches that wait for another queue start late: under direct AQL, and under HIP by 4 to
    // 5 ms, depending on how it maps the streams. So the routed experts stay on the main stream, where the longest path crosses no queue, and
    // expert_stream takes what runs beside them: under direct AQL in the main stream's own queue. Under HIP the passes outside narrow_pass 2 keep
    // their streams.
    const bool two_queues = packed_a8 && (tuning.narrow_pass > 1 || aql::owns(context.stream()));
    const CudaExecutionView routed_on = two_queues ? exec() : routed_execution;
    const CudaExecutionView combine_on = two_queues ? expert_execution : combine_execution;
    const hipStream_t shared_on = two_queues ? expert_stream.stream() : shared_stream.stream();
    MemorySpan routed_storage;
    if (count == 1) {
        binding_observations.record(FusedPath::MoeToken);
        ran("general", a8_decode ? "INT8 decode has no fused kernel" : !packed_moe_geometry ? "no packed kernel for this shape" :
        gate_bank.host_resident || down_bank.host_resident ? "the expert weights are in RAM" :
            "no fused kernel for these weight formats", &gate_bank, &down_bank, &shared_gate);
        auto both = alloc(2 * g.intermediate, g.paths);
        auto products = alloc(g.intermediate, g.paths);
        auto projected = alloc(g.width, g.paths);
        const auto* routes = static_cast<const int*>(ids.data);
        const auto project_routed = [&](const Tensor& x, const Bank& bank, Tensor& y, bool broadcast) {
            if (!overlap) return packed_token_linear(x, bank, y, 0, g.paths, routes, broadcast, use_slots);
            auto scratch = work.scope();
            const auto schedule = broadcast ? ops::PackedA16Preparation::Independent
                                            : ops::PackedA16Preparation::Dependent;
            const auto prepared = prepare_token(x, bank.rotation_signs, false, schedule);
            project_token(prepared, bank, y, 0, g.paths, routes, broadcast, true, use_slots);
        };
        project_routed(input, gate_bank, both, true);
        rounded_swiglu(both.slice(0, 0, g.intermediate), both.slice(0, g.intermediate, g.intermediate),
                       products, exec(), overlap);
        project_routed(products, down_bank, projected, false);
        reduce_routes(projected, ids, coeff, output, exec());
    } else if (packed_a8) {
        if (two_queues) fork_beside();
        else {
            routes_ready.record(context.stream());
            routes_ready.wait(routed_on.stream());
            routes_ready.wait(shared_on);
        }
        // The routed experts own their workspace before the shared expert runs: the shared expert releases
        // scratch the GPU may still be reading, which the routed stream must not reuse.
        routed_storage = work.alloc_bytes(ops::packed_routed_swiglu_workspace(count));
    } else {
        binding_observations.record(FusedPath::MoeBf16);
        ran("general", a8_decode ? "INT8 decode has no fused kernel" : !packed_moe_geometry ? "no packed kernel for this shape" :
        gate_bank.host_resident || down_bank.host_resident ? "the expert weights are in RAM" :
            !a8_prefill ? "INT8 activations are off" : "a verification window without a fused kernel", &gate_bank, &down_bank, &shared_gate);
        routed_experts_bf16(input, gate_bank, down_bank, ids, coeff, output, use_slots);
    }
    // Beside packed routed experts the shared expert runs on another stream (the routes are ready there too).
    const hipStream_t main_stream = context.stream();
    if (packed_a8) context.exchange_stream(shared_on);
    auto activated = alloc(g.shared, count);
    auto shared_input = layer.shared_gate_up.view;
    if (a8_window && !shared_input.qdata && shared_input.scales) shared_input.qdata = unpack_rows({&shared_gate, &shared_up});
    const bool shared_packed = a8_window && shared_input.qdata;
    if (shared_packed && ops::detail::try_shared_prefill_swiglu(input, shared_input, activated, work, context.stream())) {
        binding_observations.record(FusedPath::MoeSharedNative);
    } else {
        std::array<Tensor, 2> shared;
        if (shared_packed) {
            auto both = alloc(2 * g.shared, count);
            if (ops::detail::try_protected_prefill_linear(input, shared_input, both, work, context.stream())) {
                binding_observations.record(FusedPath::MoeSharedNative);
            } else {
                binding_observations.record(FusedPath::MoeSharedJoined);
                ops::detail::pquant_linear(input, shared_input, both, &work, context.stream(), true);
            }
            shared = {both.slice(0, 0, g.shared), both.slice(0, g.shared, g.shared)};
        } else {
            project_siblings(input, {&shared_gate, &shared_up}, shared);
        }
        rounded_swiglu(shared[0], shared[1], activated, exec());
    }
    auto common = alloc(shared_down.rows, count);
    linear(activated, shared_down, common);
    if (!packed_a8) {
        add_shared_expert(output, common, shared_coeff, exec());
        return output;
    }
    // The routed combine adds the gated shared expert as it writes the output (the add_shared_expert roundings).
    shared_done.record(context.stream());
    context.exchange_stream(main_stream);
    MemoryArena routed_work(routed_storage);
    // The main stream (where a capture begins) joins the companion; see RoutedCombineCompanion::join.
    const ops::RoutedCombineCompanion companion{combine_on, &routed_half_ready, &routed_half_combined, main_stream};
    const ops::RoutedAddend addend{common.data, static_cast<const float*>(shared_coeff.data), &shared_done, shared_on};
    const auto schedule = ops::packed_routed_swiglu_a8(input, gate_bank.packed_rows(use_slots), gate_bank.encoding,
        down_bank.packed_rows(use_slots), down_bank.encoding, {ids, coeff}, output, routed_work,
        routed_on, nullptr, &companion, &addend);
    binding_observations.record(schedule.direct ? FusedPath::MoeDirect : FusedPath::MoeGrouped);
    ran(schedule.direct ? "direct grouped int8" : "grouped int8", nullptr, &gate_bank, &down_bank, &shared_gate);
    if (!two_queues) {
        experts_done.record(routed_stream.stream());
        experts_done.wait(context.stream());
    }
    // The shared policy owns the directory once it publishes the host-ranked fill.
    const bool shared_published = replay_policy == 5 && weights.residency().host_policy_filled();
    if (retain_prompt && !shared_published && !warming && use_slots && !file_experts && count >= 256 &&
        weights.residency().adaptive_expert_slots()) {
        const int layer_index = route_layer(base);
        if (layer_index >= 0 && weights.residency().layer_staged(layer_index)) {
            const int tail = std::min(count, 512) * g.paths;
            CUDA_CHECK(cuda_slots::retain_prefill_experts(weights.residency().expert_slots(),
                weights.residency().stage_tables(), layer_index,
                static_cast<const int*>(ids.data) + routed - tail, tail, g.experts, context.stream()));
        }
    }
    return output;
}

} // namespace shifter_native::models::qwen4_moe
