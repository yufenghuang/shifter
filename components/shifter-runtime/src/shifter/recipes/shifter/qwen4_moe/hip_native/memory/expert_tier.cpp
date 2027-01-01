#include "hip/hip_runtime.h"
#include "shifter/recipes/shifter/qwen4_moe/hip_native/program_impl.h"
#include "shifter/regions/shared/experts/parallel/prefill_offload.h"

#include <cmath>

namespace shifter_native::models::qwen4_moe {

void Program::Impl::memory_mark(const char* stage) {
    context.synchronize();
    const std::size_t used = device_usage();
    auto& ledger = load_ledger;
    ledger.stages.emplace_back(stage, used > ledger.last ? used - ledger.last : 0);
    ledger.last = used;
    ledger.weights = weights.device_bytes();
    ledger.workspace = work_storage.size() + elastic_work.committed_bytes();
    if (!tuning.memory_log) return;
    report(tuning.diagnostics, LogLevel::Debug, "Qwen4 memory: %-28s used %7.0f MiB (+%6.0f); weights %.0f MiB, workspace %.0f MiB\n", stage,
                 used / 1048576.0, (double(used) - double(memory_mark_used)) / 1048576.0,
                 weights.device_bytes() / 1048576.0, ledger.workspace / 1048576.0);
    memory_mark_used = used;
}

int Program::Impl::route_layer(const std::string& base) const {
    if (!route_counts.size()) return -1;
    if (weights.residency().draft_experts_tiered() && base.starts_with("mtp.layers."))
        return int(geometry.layers.size());
    if (!base.starts_with("model.language_model.layers.")) return -1;
    return std::atoi(base.c_str() + 28);
}

void Program::Impl::prefetch_wide(int layer, bool prime_routed) {
    const int layers = int(geometry.layers.size());
    if (layer >= layers || !weights.residency().layer_staged(layer)) return;
    if (stage_ready.empty()) {
        stage_ready.resize(layers);
        for (auto& e : stage_ready) CUDA_CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
        for (auto& e : pool_free) CUDA_CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
        stage_issued.assign(layers, 0);
    }
    if (stage_issued[layer]) return;
    const auto main = context.stream(), side = stage_stream.stream();
    // This bank was last consumed by layer - 2 on the main stream.
    CUDA_CHECK(hipEventRecord(pool_free[layer % 2], main));
    CUDA_CHECK(hipStreamWaitEvent(side, pool_free[layer % 2], 0));
    const bool routed_prefill = prime_routed || routed_stage_prefill();
    if (routed_prefill) {
        if (prefill_predictions.empty() ||
            !weights.residency().stage_predicted_prefill(layer, prefill_predictions[layer], side)) return;
    } else {
        weights.residency().stage_layer(layer, side);
    }
    CUDA_CHECK(hipEventRecord(stage_ready[layer], side));
    stage_issued[layer] = 1;
}

void Program::Impl::stage_wide(int layer, bool stage_next) {
    const bool issued = !stage_issued.empty() && stage_issued[layer];
    const auto main = context.stream();
    const auto& experts = weights.residency();
    shifter_native::experts::prefill::prepare_layer([&] {
        if (issued) CUDA_CHECK(hipStreamWaitEvent(main, stage_ready[layer], 0));
        else experts.stage_layer(layer, main);
    }, [&] { if (stage_next) prefetch_wide(layer + 1); });
    if (issued) stage_issued[layer] = 0;
}

bool Program::Impl::adapt_caches(const std::vector<double>& counts, int rounds, double window_ms, bool allow_move) {
    if (!kv_blocks.resizable() && !weights.residency().cold_cache_auto()) return false;
    std::array<unsigned long long, 5> delta{};
    if (kv_blocks.resizable()) {
        const auto now = kv_blocks.counters();
        for (std::size_t i = 0; i < now.size(); ++i)
            delta[i] = now[i] >= cache_sample[i] ? now[i] - cache_sample[i] : now[i];
        cache_sample = now;
    }
    const auto [expert_repeats, expert_hits] = weights.residency().cold_cache_observation();
    if (!allow_move || rounds <= 0 || measured_link_bytes_per_ms <= 0) return false;
    const double round_ms = window_ms / rounds;
    const auto cold = weights.residency().marginal_expert_bytes(counts, geometry.experts).first;
    const auto free = room(weights.residency().region()), head = headroom();
    const auto slack = free > head ? free - head : 0;
    const auto expert_head = head - expert_probe_reserve();
    const auto trial_slack = free > expert_head ? free - expert_head : 0;
    const auto spare_experts = expert_device_bytes > weights.residency().staging_floor() ? expert_device_bytes - weights.residency().staging_floor() : 0;
    // Count only the extra RAM reads avoided after accounting for chunks displaced from
    // persistent experts. Also require repayment of the measured placement cost.
    const auto score = [&](double benefit, std::size_t growth, std::size_t available) {
        benefit -= cache_move_ms * measured_link_bytes_per_ms;
        if (!growth || growth <= available) return benefit;
        const auto displaced = growth - available;
        if (displaced > spare_experts || !std::isfinite(cold) || placement_ms >= window_ms) return -1.;
        return benefit - (displaced + TieredBuffer::kChunk - 1) / TieredBuffer::kChunk * cold
                       - placement_ms * measured_link_bytes_per_ms;
    };
    const auto resize_experts = [&](int slots) {
        if (const auto growth = weights.residency().cold_cache_growth(slots); growth > trial_slack) rebudget(false, growth, true);
        if (weights.residency().cold_cache_growth(slots) > room(weights.residency().region())) return false;
        const auto started = std::chrono::steady_clock::now();
        weights.residency().resize_cold_cache(slots, context.stream());
        declare_experts();
        initial_expert_cache_trial = false;
        cache_move_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        if (tuning.memory_log)
            report(tuning.diagnostics, LogLevel::Debug, "Qwen4 memory: persistent expert cache now %d ranks\n", slots);
        return true;
    };
    const int expert_slots = weights.residency().cold_cache_slots();
    const double repeat = double(expert_repeats) / rounds;
    // Reuse estimates can overstate wall-time savings. Keep a trial only when it
    // improves the next live window, and avoid retrying the same reuse regime.
    if (expert_cache_probe) {
        const auto probe = std::exchange(expert_cache_probe, std::nullopt).value();
        if (round_ms >= probe.baseline * 0.98) {
            rejected_cache_repeat = probe.repeat_bytes;
            return resize_experts(probe.previous);
        }
        return false;
    }
    const bool expert_candidate = weights.residency().cold_cache_auto() && expert_slots < weights.residency().cold_cache_limit() &&
        repeat > 2 * rejected_cache_repeat && expert_repeats;
    const auto expert_growth = expert_candidate ? weights.residency().cold_cache_growth(expert_slots + 1) : 0;
    // Start an unproven cache trial only in slack. Reassigning a static expert
    // chunk then rebuilding its windows costs more than a speculative score can justify.
    const double expert_score = expert_candidate && (expert_slots || expert_growth <= trial_slack)
        ? score(double(expert_repeats) / (expert_slots + 1), expert_growth, trial_slack) /
            weights.residency().cold_cache_rank_bytes() : -1.;
    const int kv_step = std::max(16, kv_blocks.active() / 64 * 16);
    const int next_kv = std::min(kv_blocks.limit(), kv_blocks.active() + kv_step);
    const double block_bytes = double(page_bytes) * geometry.compression / (kPagedKVPageSize * kv_layers);
    const auto kv_growth = next_kv > kv_blocks.active()
        ? kv_blocks.growth(next_kv) : 0;
    const double kv_score = kv_blocks.resizable() && kv_growth && delta[4]
        ? score(block_bytes * delta[4] * (next_kv - kv_blocks.active()) / kv_blocks.active(), kv_growth, slack) / kv_growth : -1.;
    if (expert_score > std::max(0., kv_score) && resize_experts(expert_slots + 1)) {
        if (tuning.memory_log)
            report(tuning.diagnostics, LogLevel::Debug, "Qwen4 memory: expert cache trial over %d rounds, %.1f MiB repeat, %.1f MiB hits\n",
                         rounds, expert_repeats / 1048576., expert_hits / 1048576.);
        expert_cache_probe = CacheProbe{expert_slots, round_ms, repeat};
        return true;
    }
    if (initial_expert_cache_trial && !expert_repeats) initial_expert_cache_trial = false;
    // Shrink an unused sparse cache by one rank step. Resident requests with no
    // sparse selections cost no KV transfers, so their cache can lend memory.
    const int desired_kv = kv_score > 0 ? next_kv : kv_blocks.resizable() && !delta[0] && !delta[1] && !delta[2]
        ? std::max(16, kv_blocks.active() - kv_step) : kv_blocks.active();
    if (desired_kv == kv_blocks.active()) return false;
    if (desired_kv > kv_blocks.active() && kv_growth > slack) rebudget(false, kv_growth, true);
    const auto needed = kv_blocks.growth(desired_kv);
    if (needed > room(regions.kv)) return false;
    const int before = kv_blocks.active();
    const auto started = std::chrono::steady_clock::now();
    resize_kv_cache(desired_kv);
    cache_move_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    if (tuning.memory_log)
        report(tuning.diagnostics, LogLevel::Debug, "Qwen4 memory: KV block cache quota %d -> %d\n", before, desired_kv);
    return true;
}

std::size_t Program::Impl::runtime_headroom() const {
    if (tuning.vram_headroom) return tuning.vram_headroom + expert_probe_reserve();
    // Already captured graphs are charged as live allocations. Keep separate room for
    // new shapes and driver allocations at submission, even when the graph cache is full.
    const auto graph_reserve = graph_enabled ? graph_budget : 0;
    return score_headroom(verifier_columns(sequences, mtp_depth, tuning.supplied_rows), geometry.vocab) + graph_reserve +
        expert_probe_reserve();
}

std::size_t Program::Impl::headroom() const {
    if (tuning.vram_headroom) return runtime_headroom();
    // The KV window planned on the device but not mapped yet (chunks map as sequences grow).
    std::size_t mapped = 0;
    if (kv_stream) for (std::size_t c = 0; c < kv_tier.chunks(); ++c) mapped += kv_tier.on_device(c);
    const auto desired = kv_device_chunks + kv_elastic_chunks;
    const std::size_t kv_unmapped = (desired > mapped ? desired - mapped : 0) * TieredBuffer::kChunk;
    return runtime_headroom() + kv_unmapped;
}

bool Program::Impl::rebudget(bool at_load, std::size_t extra_headroom, bool force, bool allow_growth) {
    if (weights.residency().partial_store_sealed()) return false;
    const bool file_slots = weights.residency().file_expert_slots();
    if ((!weights.residency().experts_tiered() && !file_slots) || !route_counts.size()) return false;
    context.synchronize();
    const std::size_t free = room(weights.residency().region()), head = headroom() + extra_headroom;
    set_device_headroom(runtime_headroom());
    const auto floor = expert_floor();
    const auto allowance = runtime::cache_allowance(expert_device_bytes, free, head, floor,
        file_slots ? std::numeric_limits<std::size_t>::max() : weights.residency().most_bytes());
    auto target = allowance.bytes;
    if (at_load && tuning.replay_expert_budget) {
        const auto requested = *tuning.replay_expert_budget;
        if (requested >= floor && requested <= target) target = requested;
        else report(tuning.diagnostics, LogLevel::Warning,
                    "Qwen4 replay expert cache target %zu outside available range [%zu, %zu]\n",
                    requested, floor, target);
    }
    if (allowance.shortfall) {
        if (at_load)
            throw LowMemory("the expert staging floor (" + mib(floor) + " for this artifact) plus a headroom of " + mib(head),
                            allowance.shortfall);
        if (!warned_staging_floor) report(tuning.diagnostics, LogLevel::Warning, "Qwen4 offload: device memory below the staging floor; keeping the floor\n");
        warned_staging_floor = true;
    }
    // Retain the measured 32 MiB rebudget threshold to avoid remapping small changes.
    constexpr std::size_t placement_hysteresis = 32u << 20;
    const auto delta = target > expert_budget ? target - expert_budget : expert_budget - target;
    if ((!allow_growth || (tuning.shared_arbitration && !at_load)) && target > expert_budget) return false;
    if (!at_load && (!delta || (!force && delta < placement_hysteresis))) return false;
    const std::size_t before = expert_device_bytes;
    set_expert_budget(target);
    report(tuning.diagnostics, LogLevel::Info, "Qwen4 offload: expert tier %.2f -> %.2f GiB (free %.2f GiB, headroom %.2f GiB)\n",
                 before / 1073741824.0, expert_device_bytes / 1073741824.0, free / 1073741824.0, head / 1073741824.0);
    return true;
}

std::size_t Program::Impl::expert_floor() const {
    const auto& residency = weights.residency();
    if (residency.file_expert_slots()) return 0;
    // Required memory never takes borrowed bytes: what the history cache could not return stays in the expert tier.
    std::size_t borrowed = 0;
    if (const auto& budget = active_allocation_budget()) borrowed = budget->borrowed.load();
    if (borrowed && kv_blocks.resizable()) {
        const auto held = kv_blocks.bytes(), least = kv_blocks.bytes_for(16);
        borrowed -= std::min(borrowed, held > least ? held - least : 0);
    }
    return residency.staging_floor() + borrowed;
}

void Program::Impl::declare_experts() {
    auto& residency = weights.residency();
    // Of experts that all stay on the card, or whose only copy is there, nothing can be given back.
    const bool fixed = residency.partial_store_sealed() || (!residency.experts_tiered() && !residency.file_expert_slots());
    residency.declare_least(expert_device_bytes, fixed ? expert_device_bytes : expert_floor());
}

void Program::Impl::set_expert_budget(std::size_t bytes) {
    context.synchronize();
    resize::ResizeGuard changing(cache_resize);
    expert_budget = bytes;
    const auto begin = std::chrono::steady_clock::now();
    auto& residency = weights.residency();
    expert_device_bytes = residency.file_expert_slots() ? residency.resize_expert_slots(expert_budget)
        : residency.place_experts(expert_budget, live_heat.empty() ? nullptr : &live_heat, geometry.experts);
    changing.complete();
    declare_experts();
    placement_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    ++placement_version;
}

void Program::Impl::release_experts(std::size_t bytes) {
    const auto before = expert_device_bytes, floor = expert_floor();
    if (weights.residency().partial_store_sealed() || before <= floor) return;
    set_expert_budget(std::max(floor, before - std::min(before, bytes)));
    report(tuning.diagnostics, LogLevel::Info, "Qwen4 offload: expert tier %.2f -> %.2f GiB, %zu MiB claimed\n",
           before / 1073741824.0, expert_device_bytes / 1073741824.0, bytes >> 20);
}

bool Program::Impl::release_graph_memory() {
    // A burst of graph allocations can consume the reserved staging room before the next
    // budget check. Give back another graph budget before retrying allocation.
    if (!expert_device_bytes) return false;
    report(tuning.diagnostics, LogLevel::Info, "Qwen4 offload: releasing expert memory for a CUDA graph\n");
    return rebudget(false, graph_budget, true, false);
}

void Program::Impl::adapt_experts() {
    if (warming || !expert_budget || weights.residency().file_expert_slots()) return;
    const int interval = tuning.expert_adapt_rounds;
    if (interval <= 0 || tuning.shared_arbitration) return;
    if (!adapt_seed && ++adapt_rounds < interval) return;
    const int observed_rounds = std::exchange(adapt_rounds, 0);
    const bool from_prompt = std::exchange(adapt_seed, false);
    const auto now = std::chrono::steady_clock::now();
    const auto previous = std::exchange(adaptation_window, now);
    const double window_ms = std::chrono::duration<double, std::milli>(now - previous).count();
    if (weights.residency().most_bytes() <= expert_device_bytes) {
        rebudget(false);
        return;
    }
    drain_counts();
    const auto counts = std::exchange(window_counts, {});
    double total = 0;
    for (double c : counts) total += c;
    if (total <= 0) {
        rebudget(false);
        return;
    }
    const double share = weights.residency().resident_share(counts, geometry.experts);
    if (live_heat.size() != counts.size()) live_heat.assign(counts.size(), 0.0);
    for (std::size_t i = 0; i < counts.size(); ++i) live_heat[i] = 0.5 * live_heat[i] + counts[i] / total;
    // A cache can release a little memory without repacking the entire expert tier.
    // Keep it available for the next scored move. A new prompt can change the static core.
    const bool fill_slack = from_prompt || (!kv_blocks.resizable() && !weights.residency().cold_cache_auto());
    if (rebudget(false, 0, false, fill_slack)) {
        adapt_caches(counts, observed_rounds, window_ms, false);
        adapt_kv_budget(counts, false);
        adaptation_window = std::chrono::steady_clock::now();
        return;
    }
    // The most a placement can recover is the complete latency of its observation
    // window. Keep the current layout when a remap already costs at least that much.
    const bool may_move = previous != decltype(previous){} && placement_ms < window_ms;
    if (adapt_caches(counts, observed_rounds, window_ms, !from_prompt && previous != decltype(previous){})) {
        adapt_kv_budget(counts, false);
        adaptation_window = std::chrono::steady_clock::now();
        return;
    }
    if (adapt_kv_budget(counts, !from_prompt && may_move) || share >= 0.97) {
        adaptation_window = std::chrono::steady_clock::now();
        return;
    }
    replace_experts(counts, from_prompt, may_move, share);
}

void Program::Impl::replace_experts(const std::vector<double>& counts, bool from_prompt, bool may_move, double share) {
    if (weights.residency().direct_expert_slots()) {
        // The slots follow the routes by themselves; how many a layer has follows the heat. A prompt chunk copies an expert
        // once for all its tokens, so only decoded tokens tell what another layout would have saved.
        if (from_prompt) return;
        const double tokens = std::accumulate(counts.begin(), counts.end(), 0.) / (double(geometry.paths) * double(geometry.layers.size()));
        const auto quotas = weights.residency().better_slot_layout(live_heat, measured_link_bytes_per_ms, tokens);
        if (quotas.empty()) return;
        context.synchronize();
        const auto begin = std::chrono::steady_clock::now();
        resize::ResizeGuard changing(cache_resize);
        expert_device_bytes = weights.residency().apply_slot_layout(quotas, live_heat, context.stream());
        declare_experts();
        changing.complete();
        placement_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        adaptation_window = std::chrono::steady_clock::now();
        ++placement_version;
        report(tuning.diagnostics, LogLevel::Info, "Qwen4 offload: expert slots spread over the layers by heat in %.0f ms\n", placement_ms);
        return;
    }
    if (!from_prompt && !may_move) return;
    if (!from_prompt && measured_link_bytes_per_ms > 0) {
        const auto [cold, hot] = weights.residency().marginal_expert_bytes(counts, geometry.experts);
        // The hottest missing chunk compared with the coldest resident one provides a
        // screening bound. A trace with no large imbalance cannot justify a full remap.
        const double placement_cost = placement_ms * measured_link_bytes_per_ms;
        if (hot <= cold || (hot - cold) * geometry.layers.size() <= placement_cost) return;
    }
    context.synchronize();
    const auto begin = std::chrono::steady_clock::now();
    resize::ResizeGuard changing(cache_resize);
    expert_device_bytes = weights.residency().place_experts(expert_budget, &live_heat, geometry.experts);
    declare_experts();
    changing.complete();
    placement_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    adaptation_window = std::chrono::steady_clock::now();
    ++placement_version;
    // Judged on the window just measured: what this window would have read from VRAM.
    const double after = weights.residency().resident_share(counts, geometry.experts);
    report(tuning.diagnostics, LogLevel::Info, "Qwen4 offload: experts re-placed, routed bytes from VRAM %.1f%% -> %.1f%% on the last window\n",
                 100 * share, 100 * after);
}

Program::CacheRegions Program::sample_cache_regions(int tokens) {
    AllocationBudgetScope scope(resources_);
    impl_->settle();
    impl_->context.bind_to_current_thread();
    auto& m = *impl_;
    auto& residency = m.weights.residency();
    CacheRegions out;
    const auto previous = std::exchange(m.adaptation_window, std::chrono::steady_clock::now());
    m.drain_counts();
    const auto counts = std::exchange(m.window_counts, {});
    double total = 0;
    for (double c : counts) total += c;
    if (total > 0) {
        if (m.live_heat.size() != counts.size()) m.live_heat.assign(counts.size(), 0.0);
        for (std::size_t i = 0; i < counts.size(); ++i) m.live_heat[i] = 0.5 * m.live_heat[i] + counts[i] / total;
    }
    out.experts.current = out.experts.minimum = out.experts.wanted = m.expert_device_bytes;
    // A tier whose VRAM holds the only copy of an expert has nothing to give up.
    if (residency.experts_tiered() && !residency.partial_store_sealed() && !residency.file_expert_slots()) {
        out.experts.minimum = residency.staging_floor();
        out.experts.wanted = std::max(m.expert_device_bytes, residency.most_bytes());
        if (total > 0) {
            const auto [cold, hot] = residency.marginal_expert_bytes(counts, m.geometry.experts);
            if (std::isfinite(hot)) out.experts.missed = hot / TieredBuffer::kChunk;
            if (std::isfinite(cold)) out.experts.hit = cold / TieredBuffer::kChunk;
        }
    }
    if (m.kv_blocks.resizable()) {
        std::array<unsigned long long, 5> delta{};
        const auto now = m.kv_blocks.counters();
        for (std::size_t i = 0; i < now.size(); ++i)
            delta[i] = now[i] >= m.cache_sample[i] ? now[i] - m.cache_sample[i] : now[i];
        m.cache_sample = now;
        // The sequence's blocks on host pages: all of them behind the device window.
        const auto pages = std::size_t(std::max(tokens, 1) + kPagedKVPageSize - 1) / kPagedKVPageSize;
        const auto window = m.kv_device_chunks * TieredBuffer::kChunk / m.page_bytes / std::size_t(m.sequences);
        const auto blocks = pages > window ? int(pages - window) * 16 : 0;
        const int wanted = std::clamp(blocks, 16, m.kv_blocks.limit());
        out.history.current = m.kv_blocks.bytes();
        out.history.minimum = m.kv_blocks.bytes_for(16);
        out.history.wanted = m.kv_blocks.bytes_for(wanted);
        const double block = double(m.page_bytes) * m.geometry.compression / (kPagedKVPageSize * m.kv_layers);
        // Fetched again after an eviction, or read from host memory because no slot was free.
        if (out.history.wanted > out.history.current)
            out.history.missed = double(delta[2] + delta[4]) * block / (out.history.wanted - out.history.current);
        if (out.history.current) out.history.hit = double(delta[0]) * block / out.history.current;
    }
    out.free = m.room(residency.region());
    out.headroom = m.headroom();
    m.sampled_window_ms.reset();
    if (previous != std::remove_const_t<decltype(previous)>{})
        m.sampled_window_ms = std::chrono::duration<double, std::milli>(m.adaptation_window - previous).count();
    m.sampled_counts = total > 0 ? counts : std::vector<double>{};
    return out;
}

void Program::settle_cache_regions(bool after_prompt) {
    AllocationBudgetScope scope(resources_);
    impl_->settle();
    impl_->context.bind_to_current_thread();
    auto& m = *impl_;
    auto& residency = m.weights.residency();
    const auto counts = std::exchange(m.sampled_counts, {});
    if (counts.empty() || !residency.experts_tiered() || residency.partial_store_sealed() || residency.file_expert_slots()) return;
    const double share = residency.resident_share(counts, m.geometry.experts);
    if (share < 0.97) m.replace_experts(counts, after_prompt, m.sampled_window_ms && m.placement_ms < *m.sampled_window_ms, share);
}

std::size_t Program::history_cache_bytes() const { return impl_->kv_blocks.bytes(); }

std::size_t Program::resize_expert_tier(std::size_t bytes) {
    AllocationBudgetScope scope(resources_);
    impl_->settle();
    impl_->context.bind_to_current_thread();
    auto& m = *impl_;
    auto& residency = m.weights.residency();
    if (!residency.experts_tiered() || residency.partial_store_sealed() || residency.file_expert_slots()) return m.expert_device_bytes;
    const auto target = std::clamp(bytes, residency.staging_floor(), residency.most_bytes());
    if (target == m.expert_budget) return m.expert_device_bytes;
    // Less than one slot per layer: leaving compact decode and ranking the experts again would only cost time.
    if (residency.direct_expert_slots() && residency.compact_decode() && !residency.resizes_expert_slots(target)) {
        m.expert_budget = target;
        return m.expert_device_bytes;
    }
    m.context.synchronize();
    // Compact decode lends its staging memory to the slots. A resize works on the wide layout, where that memory is counted
    // once; the next single-token step enters compact decode again.
    if (residency.set_compact_decode(false, m.context.stream(), m.retain_wide_expert_staging)) m.clear_graphs();
    if (target > m.expert_device_bytes && target - m.expert_device_bytes > device_room(residency.region().id()))
        throw resize::ResizeRefused("the expert tier: " + mib(target - m.expert_device_bytes - device_room(residency.region().id())) + " short");
    const auto before = m.expert_device_bytes;
    resize::ResizeGuard changing(m.cache_resize);
    m.expert_budget = target;
    const auto begin = std::chrono::steady_clock::now();
    m.expert_device_bytes = residency.place_experts(target, m.live_heat.empty() ? nullptr : &m.live_heat, m.geometry.experts);
    m.declare_experts();
    changing.complete();
    m.placement_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    ++m.placement_version;
    report(m.tuning.diagnostics, LogLevel::Info, "Qwen4 arbitration: expert tier %zu -> %zu MiB in %.0f ms\n",
           before >> 20, m.expert_device_bytes >> 20, m.placement_ms);
    return m.expert_device_bytes;
}

std::size_t Program::resize_history_cache(std::size_t bytes) {
    AllocationBudgetScope scope(resources_);
    impl_->settle();
    impl_->context.bind_to_current_thread();
    auto& m = *impl_;
    if (!m.kv_blocks.resizable()) return m.kv_blocks.bytes();
    int slots = m.kv_blocks.limit() / 16 * 16;
    while (slots > 16 && m.kv_blocks.bytes_for(slots) > bytes) slots -= 16;
    if (slots == m.kv_blocks.active()) return m.kv_blocks.bytes();
    const auto before = m.kv_blocks.bytes(), after = m.kv_blocks.bytes_for(slots);
    m.context.synchronize();
    if (after > before && after - before > device_room(m.regions.kv.id()))
        throw resize::ResizeRefused("the KV block cache: " + mib(after - before - device_room(m.regions.kv.id())) + " short");
    const int previous = m.kv_blocks.active();
    m.resize_kv_cache(slots);
    report(m.tuning.diagnostics, LogLevel::Info, "Qwen4 arbitration: KV block cache %d -> %d blocks, %zu -> %zu MiB\n",
           previous, slots, before >> 20, m.kv_blocks.bytes() >> 20);
    return m.kv_blocks.bytes();
}

std::vector<double> Program::Impl::expert_counts(bool reset) {
    std::vector<double> out;
    if (!route_counts.size()) return out;
    context.synchronize();
    std::vector<std::int32_t> raw(route_counts.size() / 4);
    route_counts.copy_to_host(raw.data(), route_counts.size());
    if (reset) route_counts.fill(0);
    out.assign(raw.begin(), raw.end());
    return out;
}

std::vector<double> Program::Impl::expert_heat() const {
    std::vector<double> heat;
    if (tuning.expert_profile.empty()) return heat;
    try {
        const auto profile = read_json(tuning.expert_profile);
        if (tuning.artifact_identity.empty() || profile.at("version") != 1 ||
            profile.at("artifact_identity") != tuning.artifact_identity ||
            profile.at("layers") != geometry.layers.size() || profile.at("experts") != geometry.experts)
            throw std::invalid_argument("checkpoint or routing layout differs");
        heat = profile.at("heat").get<std::vector<double>>();
        if (heat.size() != geometry.layers.size() * std::size_t(geometry.experts) ||
            std::any_of(heat.begin(), heat.end(), [](double value) {
                return !std::isfinite(value) || value < 0;
            }))
            throw std::invalid_argument("invalid expert heat values");
        return heat;
    } catch (const std::exception& error) {
        report(tuning.diagnostics, LogLevel::Warning, "Ignoring Qwen4 expert profile: %s\n", error.what());
        return {};
    }
}

} // namespace shifter_native::models::qwen4_moe
