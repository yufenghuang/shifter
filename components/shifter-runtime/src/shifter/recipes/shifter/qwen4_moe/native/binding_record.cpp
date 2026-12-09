#include "shifter/recipes/shifter/qwen4_moe/native/program_impl.h"
#include "shifter/kernels/cuda/linear_attention/gated_delta_net/recurrence/plan.h"

namespace shifter_native::models::qwen4_moe {

std::string Program::binding_record() const {
    using Json = nlohmann::json;
    const auto& m = *impl_;
    Json record = {
        {"version", 1},
        {"effective_cuda_capability", m.context.capabilities().capability},
        {"region_dispatch", "live-workload"},
        {"observation_catalog", kFusedPathNames},
        {"projection_routes", Json::object()},
        {"schedule_catalog", Json::object()},
        {"regions", Json::object()},
    };
    auto& projections = record["projection_routes"];
    auto& catalog = record["schedule_catalog"];
    std::map<std::string, std::string> schedule_ids;
    auto& regions = record["regions"];
    const auto route = [&](const char* binding, const char* layout, const char* reason) {
        return Json{{"binding", binding}, {"layout", layout}, {"reason", reason}};
    };
    const auto phase_widths = [&](const char* phase, int maximum) {
        return Json{{"phase", phase}, {"columns", {1, maximum}}};
    };
    const auto encoding = [](ops::PackedRowEncoding value) {
        switch (value) {
        case ops::PackedRowEncoding::SQ4: return "sq4";
        case ops::PackedRowEncoding::SQ5: return "sq5";
        case ops::PackedRowEncoding::SQ6: return "sq6";
        case ops::PackedRowEncoding::SQ8: return "sq8";
        case ops::PackedRowEncoding::SIQ300: return "siq3.0";
        case ops::PackedRowEncoding::SIQ350: return "siq3.5";
        case ops::PackedRowEncoding::SIQ425: return "siq4.25";
        }
        return "unknown";
    };
    for (const auto& [name, bank] : m.weights.entries()) {
        if (bank.shape.size() != 2 || bank.rows <= 0 || bank.width <= 0 ||
            name.find("embed") != std::string::npos || name.find("engram") != std::string::npos ||
            name.find("conv") != std::string::npos)
            continue;
        Json entry = {
            {"weight_shape", bank.shape},
            {"layout", !bank.packed ? "bf16" : bank.joined_codes ? "joined-packed-rows" :
                bank.tile_columns ? "tiled-packed-rows" : "packed-rows"},
            {"storage", bank.row_file ? "file" : bank.slots ? "expert-slots" :
                bank.host_resident ? "host" : "device"},
            {"packed_encoding", bank.packed ? Json(encoding(bank.encoding)) : Json(nullptr)},
            {"rotation", bank.rotation_signs ? "hadamard" : "none"},
            {"schedule", Json::object()},
        };
        // The runtime uses this same selector. Distinguish full strided output
        // from row slices because some paths require a full bank but accept strides.
        const auto describe = [&](const char* phase, bool batch, int maximum, const char* form,
                                  int rows, int offset, bool contiguous) {
            if (maximum <= 0) return;
            auto& schedules = entry["schedule"][phase][form];
            schedules = Json::array();
            // Consecutive widths are compressed only after the execution selector
            // has resolved each one. No second copy of the dispatch cutoffs.
            for (int first = 1; first <= maximum; ++first) {
                const int last = first;
                const auto selected = m.select_linear(bank, first, rows, offset, contiguous, batch);
                const char* head = contiguous && !offset && rows == bank.rows
                    ? m.head_route_name(m.select_head(name, bank, first, batch)) : nullptr;
                const char* binding = head ? head : m.linear_route_name(selected);
                const bool fallback = !head && (selected == LinearRoute::Bf16Materialized ||
                                                selected == LinearRoute::VerifyColumns);
                if (!schedules.empty() && schedules.back()["binding"] == binding) {
                    schedules.back()["columns"][1] = last;
                } else {
                    schedules.push_back({{"binding", binding}, {"columns", {first, last}},
                                         {"reason", fallback ? "fallback" : "default"}});
                }
            }
        };
        const auto describe_phase = [&](const char* phase, bool batched, int maximum) {
            describe(phase, batched, maximum, "full_contiguous", bank.rows, 0, true);
            describe(phase, batched, maximum, "full_strided", bank.rows, 0, false);
            if (bank.rows > 1)
                describe(phase, batched, maximum, "row_slice", std::min(2047, bank.rows - 1), 1, false);
            if (bank.rows > 2048)
                describe(phase, batched, maximum, "wide_row_slice", 2048, 1, false);
        };
        if (name.starts_with("mtp.")) {
            describe_phase("draft", false, 1);
            describe_phase("batched_draft", true, m.sequences);
        } else {
            describe_phase("decode", false, 1);
            describe_phase("batched_decode", true, m.sequences);
            describe_phase("prefill", false, m.chunk);
            describe_phase("verify", false, m.mtp_depth ? m.mtp_depth + 1 : 0);
            describe_phase("batched_verify", true, m.mtp_depth ? m.sequences * (m.mtp_depth + 1) : 0);
        }
        auto schedule = std::move(entry["schedule"]);
        const auto [id, inserted] = schedule_ids.try_emplace(
            schedule.dump(), "projection-" + std::to_string(catalog.size() + 1));
        if (inserted) catalog[id->second] = std::move(schedule);
        entry["schedule"] = id->second;
        projections[name] = std::move(entry);
    }
    const bool tuned_qsa = use_tuned_qsa(m.geometry.attn_dim, m.geometry.attn_heads,
        m.geometry.kv_heads, m.tuning.flexible_qsa);
    const bool selected_tiling = supports_tiled_selected_attention(m.context.capabilities(), m.geometry.compression);
    const auto qsa_schedule = [&](bool sparse, int visible, bool fresh, bool prepared) {
        QsaWorkload workload{};
        workload.visible = visible;
        workload.fresh_prefill = fresh;
        workload.prepared_qkv = prepared;
        Json widths = Json::array();
        const int maximum = std::max(m.chunk, m.sequences * (m.mtp_depth + 1));
        for (int n = 1; n <= maximum; ++n) {
            const auto name = qsa_binding_name(qsa_binding(sparse, tuned_qsa, m.protected_kv, n, workload, selected_tiling));
            if (!widths.empty() && widths.back()["binding"] == name) widths.back()["columns"][1] = n;
            else widths.push_back({{"binding", name}, {"columns", {n, n}}});
        }
        return widths;
    };
    record["qsa_schedules"] = {
        {"dense", qsa_schedule(false, 0, false, false)},
        {"dense_fresh_prefill", qsa_schedule(false, 0, true, false)},
        {"dense_prepared_verifier", qsa_schedule(false, 0, false, true)},
        {"sparse_up_to", {{"visible_max", kQsaSparseTiledMaxVisible},
                          {"schedule", qsa_schedule(true, kQsaSparseTiledMaxVisible, false, false)}}},
        {"sparse_above", qsa_schedule(true, kQsaSparseTiledMaxVisible + 1, false, false)},
    };
    namespace recurrence = ops::detail::gated_delta_net;
    const bool tuned_gdn = recurrence::supports_tuned_recurrence(m.geometry.gdn_dim, m.geometry.gdn_value_dim);
    Json gdn_widths = Json::array();
    for (int n = 1; n <= m.chunk; ++n) {
        const auto plan = tuned_gdn ? recurrence::select_recurrence_plan(
            m.geometry.qk_heads, m.geometry.v_heads, n, m.context.capabilities()) : recurrence::RecurrencePlan{};
        const char* binding = !tuned_gdn ? "shape-flexible" :
            plan.route == recurrence::RecurrenceRoute::Chunked ? "chunked-128" : "recurrent-128";
        if (!gdn_widths.empty() && gdn_widths.back()["binding"] == binding &&
            gdn_widths.back()["value_tile"] == plan.value_tile)
            gdn_widths.back()["columns"][1] = n;
        else
            gdn_widths.push_back({{"binding", binding}, {"columns", {n, n}}, {"value_tile", plan.value_tile}});
    }
    record["gdn_recurrence_schedule"] = std::move(gdn_widths);
    const auto layer = [&](const auto& state, bool recurrent) {
        Json layer = {
            {"prefill", phase_widths("prefill", m.chunk)},
            {"decode", phase_widths("decode", m.sequences)},
            {"verify", m.mtp_depth ? phase_widths("verify", m.sequences * (m.mtp_depth + 1)) : Json(nullptr)},
            {"router", supports_specialized_router(m.geometry.experts, m.geometry.paths)
                ? route("warp-routed-expert-top-k", "bf16-router", "default")
                : route("generic-routed-expert-top-k", "bf16-router", "fallback")},
            {"routed_expert_prefill", m.a8_prefill && ops::supports_packed_routed_swiglu_a8(
                    m.geometry.width, m.geometry.intermediate, m.geometry.experts, m.geometry.paths)
                ? route("routed-swiglu-a8", "packed-banks", "default")
                : route("routed-bf16", "packed-banks", m.a8_prefill ? "fallback" : "default")},
            {"shared_expert", state.shared_gate_up.view.qdata
                ? route("joined-gate-up", "sq8", "default")
                : route("separate-gate-up", "prepared-banks", "default")},
        };
        if (recurrent) {
            layer["mixer"] = route("gated-delta-net", "recurrent-state-image", "default");
            layer["recurrence"] = tuned_gdn
                ? route("tuned-128", "bf16", "default")
                : route("shape-flexible", "bf16", "fallback");
            layer["mixer_input"] = state.gdn_input.view.qdata
                ? route("joined-qkvz", "sq8", "default")
                : state.gdn_unpacked.codes.size()
                    ? route("joined-gdn-int8", "materialized-sq8", "default")
                : state.gdn_unpacked.scales.size()
                    ? route("joined-gdn-scales", "channel-scaled", "default")
                    : route("separate-qkvz", "prepared-banks", "fallback");
            layer["mixer_controls"] = state.gdn_control_weights.size()
                ? route("packed-gdn-controls", "sq8", "default")
                : route("separate-gdn-controls", "prepared-banks", "fallback");
        } else {
            layer["mixer"] = route("causal-sparse-attention",
                                   m.protected_kv ? "protected-int8-kv" : "bf16-kv", "default");
            layer["attention_binding"] = use_tuned_qsa(m.geometry.attn_dim, m.geometry.attn_heads,
                                                              m.geometry.kv_heads, m.tuning.flexible_qsa)
                ? route("tuned-paged", "causal-sparse", "default")
                : route("shape-flexible-paged", "causal-sparse", m.tuning.flexible_qsa ? "profile" : "fallback");
            layer["index"] = route("compressed-sparse-index",
                                   m.protected_index ? "protected-int8" : "bf16", "default");
            layer["mixer_input"] = state.attention_input.view.qdata
                ? route("joined-qkv", "sq8", "default")
                : route("separate-qkv", "prepared-banks", "fallback");
        }
        return layer;
    };
    for (std::size_t i = 0; i < m.layers.size(); ++i)
        regions[m.prefix(i)] = layer(m.layers[i], m.geometry.layers[i] == "linear_attention");
    if (m.mtp_depth) regions["mtp.layers.0."] = layer(m.draft_layer, false);
    regions["embedding"] = route(m.raw_rows ? "packed-gather" : "bf16-host-gather",
                                 "host-embedding", "prepared");
    regions["engram"] = route(engram_file_backed() ? "file-rows" : "host-rows",
                              "ngram-shards", "prepared");
    regions["hyperconnection"] = route(ops::supports_packed_hc_pipeline(m.context.capabilities())
        ? "packed-fused-eligible" : "staged-packed", "stream-mixer", "capability");
    regions["expert_storage"] = route(m.weights.residency().experts_file_backed() ? "file-backed"
        : m.weights.residency().direct_expert_slots() ? "ram-slots"
        : m.weights.residency().experts_tiered() ? "ram-tiered" : "resident", "packed-expert-banks", "prepared");
    regions["graphs"] = route(m.graph_enabled ? "cuda-graph" : m.file_graphs_enabled
        ? "segmented-cuda-graph" : "eager", "execution", "prepared");
    if (m.a8_prefill && ops::supports_packed_routed_swiglu_a8(
            m.geometry.width, m.geometry.intermediate, m.geometry.experts, m.geometry.paths)) {
        std::map<std::array<int, 4>, int> schedule_ids;
        Json schedules = Json::array();
        const int maximum = std::max(m.chunk, m.sequences * (m.mtp_depth + 1));
        for (auto& [prefix, region] : regions.items()) {
            const auto gate = m.weights.entries().find(prefix + "mlp.experts.gate_up_proj");
            const auto down = m.weights.entries().find(prefix + "mlp.experts.down_proj");
            if (gate == m.weights.entries().end() || down == m.weights.entries().end()) continue;
            const auto& g = gate->second;
            const auto& d = down->second;
            const std::array key{int(g.encoding), int(d.encoding), g.tile_columns, d.tile_columns};
            const auto [id, inserted] = schedule_ids.try_emplace(key, schedules.size());
            if (inserted) {
                Json widths = Json::array();
                for (int n = 2; n <= maximum; ++n) {
                    const auto route = ops::select_packed_routed_schedule(n, g.encoding, d.encoding, g.tile_columns, d.tile_columns,
                                                                          m.context.capabilities());
                    const auto name = route.direct ? "direct-packed-a8" : "grouped-packed-a8";
                    if (!widths.empty() && widths.back()["binding"] == name &&
                        widths.back()["tile_columns"] == route.columns &&
                        widths.back()["paired_gate_up"] == route.paired_gate_up)
                        widths.back()["columns"][1] = n;
                    else
                        widths.push_back({{"binding", name}, {"columns", {n, n}}, {"tile_columns", route.columns},
                                          {"paired_gate_up", route.paired_gate_up}});
                }
                schedules.push_back(std::move(widths));
            }
            region["packed_routed_schedule"] = id->second;
        }
        record["packed_routed_schedules"] = std::move(schedules);
    }
    return record.dump();
}

std::vector<std::string> Program::observed_bindings() const {
    const auto seen = impl_->binding_observations.snapshot();
    std::vector<std::string> names;
    for (unsigned i = 0; i < unsigned(FusedPath::Count); ++i)
        if (seen & (std::uint64_t(1) << i)) names.emplace_back(kFusedPathNames[i]);
    return names;
}

} // namespace shifter_native::models::qwen4_moe
