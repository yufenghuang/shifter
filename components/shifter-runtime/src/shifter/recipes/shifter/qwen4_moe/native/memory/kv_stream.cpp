#include "shifter/recipes/shifter/qwen4_moe/native/program_impl.h"

namespace shifter_native::models::qwen4_moe {

void Program::Impl::ensure_pages(int end, std::span<const std::shared_ptr<const CachedPage>> shared) {
    if (end < 0 || end > context_size) throw std::invalid_argument("Qwen4 sequence exceeds its context");
    // The headroom is promised to the pass that follows. Memory that no reservation saw (library modules, driver pools) may have taken from it since,
    // so a prompt chunk begins by taking it back from the KV window. Offloaded experts do the same at their own checks (adapt_experts).
    constexpr int prompt_rows = 64;
    if (kv_stream && !warming && !expert_device_bytes && end - int(history.size()) > prompt_rows) claim(regions.state, 0, "the headroom");
    const int used = (end + geometry.compression - 1) / geometry.compression;
    ensure_index(std::span<const int>(&active, 1), std::max(used, index_block_capacity(end)));
    if (sequences == 1) {
        if (kv_stream) track_kv_extent(0, end);
        return;
    }
    const int needed = (std::max(end, 1) + kPagedKVPageSize - 1) / kPagedKVPageSize;
    if (needed > logical_pages) throw std::invalid_argument("Qwen4 sequence exceeds its context");
    const int first = int(pages.size());
    if (needed <= first) return;
    std::size_t required = 0;
    for (int i = first; i < needed; ++i) {
        const auto* key = std::size_t(i) < shared.size() ? shared[i].get() : nullptr;
        required += !key || !page_locations.contains(key);
    }
    if (required > free_pages.size()) throw std::runtime_error("Qwen4 KV page pool exhausted");
    for (int i = first; i < needed; ++i) {
        auto key = std::size_t(i) < shared.size() ? shared[i] : nullptr;
        const auto found = key ? page_locations.find(key.get()) : page_locations.end();
        const std::size_t physical = found == page_locations.end() ? std::size_t(free_pages.back()) : found->second;
        if (found == page_locations.end()) {
            free_pages.pop_back();
            if (key) page_locations.emplace(key.get(), physical);
        }
        ++page_users[physical];
        pages.push_back(std::int64_t(physical * page_bytes));
        page_keys.push_back(std::move(key));
    }
    auto staging = page_staging.span().subspan((std::size_t(active) * logical_pages + first) * sizeof(std::int64_t),
                                               std::size_t(needed - first) * sizeof(std::int64_t));
    kv->tables().publish(active, first, std::span<const std::int64_t>(pages).subspan(first), staging, exec());
    if (kv_stream) {
        for (int i = first; i < needed; ++i) {
            const auto page = std::size_t(pages[i] / std::int64_t(page_bytes));
            if (page_users[page] == 1) {
                page_owner[page] = active;
                page_index[page] = i;
            }
        }
        track_kv_extent(active, end);
    }
}

void Program::Impl::track_kv_extent(int slot, int end) {
    // One page past the frontier stays resident: verification writes beyond the reserved end.
    const int reached = std::min(logical_pages, (std::max(end, 1) + kPagedKVPageSize - 1) / kPagedKVPageSize + 1);
    if (reached <= kv_extent[slot]) return;
    kv_extent[slot] = reached;
    if (sequences == 1)
        for (int i = 0; i < reached; ++i) { page_owner[i] = 0; page_index[i] = i; }
    rebalance_kv();
}

void Program::Impl::rebalance_kv() {
    const std::size_t chunks = kv_tier.chunks();
    // A chunk is as recent as its most recent page: pages behind its sequence's frontier.
    std::vector<std::pair<long long, std::size_t>> order;
    order.reserve(chunks);
    for (std::size_t c = 0; c < chunks; ++c) {
        const std::size_t first = c * TieredBuffer::kChunk / page_bytes;
        const std::size_t last = std::min(page_owner.size() - 1, ((c + 1) * TieredBuffer::kChunk - 1) / page_bytes);
        long long behind = std::numeric_limits<long long>::max();
        for (std::size_t p = first; p <= last; ++p)
            if (page_owner[p] >= 0) behind = std::min<long long>(behind, kv_extent[page_owner[p]] - 1 - page_index[p]);
        if (behind != std::numeric_limits<long long>::max()) order.push_back({behind, c});
    }
    std::sort(order.begin(), order.end());
    std::vector<char> want(chunks, 0);
    std::size_t recent = std::min(order.size(), kv_device_chunks);
    if (!allocate_kv_by_heat && recent < order.size()) {
        // Each sequence's newest tokens stay on the device; the rest of the window holds the
        // oldest history, which a growing sequence never displaces. A sliding window would move
        // every chunk the frontier passes, each move a device synchronization and a remap.
        const std::size_t newest_bytes = recent_kv_tokens() * (page_bytes / kPagedKVPageSize);
        const std::size_t newest = std::min(recent, std::size_t(sequences) *
            ((newest_bytes + TieredBuffer::kChunk - 1) / TieredBuffer::kChunk + 1));
        for (std::size_t i = 0; i < newest; ++i) want[order[i].second] = 1;
        for (std::size_t i = 0; i < recent - newest; ++i) want[order[order.size() - 1 - i].second] = 1;
    } else {
        for (std::size_t i = 0; i < recent; ++i) want[order[i].second] = 1;
    }
    // The chosen chunks first: the heat-ordered elastic chunks are picked from the rest.
    std::stable_partition(order.begin(), order.end(), [&](const auto& entry) { return want[entry.second] != 0; });
    if (kv_elastic_chunks && recent < order.size()) {
        std::sort(order.begin() + recent, order.end(), [&](const auto& a, const auto& b) {
            return kv_chunk_heat[a.second] > kv_chunk_heat[b.second];
        });
        for (std::size_t i = recent; i < std::min(order.size(), recent + kv_elastic_chunks); ++i)
            want[order[i].second] = 1;
    }
    // A chunk no sequence uses keeps its device memory until a wanted chunk needs it: the
    // requests of a sequence reuse its leading chunks, and every move synchronizes the device.
    std::vector<char> used(chunks, 0);
    for (const auto& entry : order) used[entry.second] = 1;
    std::vector<std::size_t> idle;
    for (std::size_t c = chunks; c-- > 0;) {
        if (want[c] || !kv_tier.on_device(c)) continue;
        if (used[c]) kv_tier.place(c, false);
        else idle.push_back(c);
    }
    // The window was planned before later allocations (buffers, library workspaces, graphs) took
    // their memory: a chunk maps only while the runtime headroom stays free, else it streams.
    set_device_headroom(runtime_headroom());
    const auto room = [&] { return device_grant(regions.window.id()) >= TieredBuffer::kChunk; };
    for (std::size_t c = 0; c < chunks; ++c) {
        if (!want[c] || kv_tier.on_device(c)) continue;
        while (!room() && !idle.empty()) { kv_tier.place(idle.back(), false); idle.pop_back(); }
        if (!room() || !kv_tier.place(c, true)) break;
    }
    if (kv_blocks.table_stride()) {
        // A page is read in place when every chunk under it is on the device.
        std::vector<unsigned char> resident(page_owner.size());
        for (std::size_t p = 0; p < resident.size(); ++p) {
            bool on = true;
            for (std::size_t c = p * page_bytes / TieredBuffer::kChunk; c <= ((p + 1) * page_bytes - 1) / TieredBuffer::kChunk; ++c)
                on = on && kv_tier.on_device(c);
            resident[p] = on;
        }
        kv_blocks.publish_resident(resident);
        kv_resident_host = std::move(resident);
    }
}

void Program::Impl::prime_kv_window() {
    // A lone sequence fills its KV from the first chunk, and rebalance_kv keeps a sequence's oldest
    // chunks on the device: map them now rather than one synchronized move at a time in a request.
    if (!kv_stream || sequences != 1) return;
    setup_prefill_staging();   // every prefill needs its scratch; the window takes what remains
    // It could give back what a later part of the program needs, but moving chunks twice only makes the load slower.
    set_device_headroom(runtime_headroom());
    const std::size_t before = kv_tier.device_bytes();
    for (std::size_t c = 0; c < std::min(kv_tier.chunks(), kv_device_chunks); ++c) {
        if (kv_tier.on_device(c)) continue;
        if (device_uncommitted(regions.window.id()) < std::int64_t(TieredBuffer::kChunk) || !kv_tier.place(c, true)) break;
    }
    if (tuning.memory_log)
        report(tuning.diagnostics, LogLevel::Debug, "Qwen4 memory: KV window %zu -> %zu MiB of %zu chunks (free %zu MiB, headroom %zu MiB)\n",
               before >> 20, kv_tier.device_bytes() >> 20, kv_device_chunks, device_available() >> 20, runtime_headroom() >> 20);
    rebalance_kv();
}

void Program::Impl::claim(const MemoryRegion& region, std::size_t bytes, const char* what, bool keep_headroom) {
    context.synchronize();
    set_device_headroom(runtime_headroom());
    try {
        claim_device(region.id(), bytes, keep_headroom && !warming);
    } catch (const RegionShortfall& error) {
        throw LowMemory(std::string(what) + " (" + error.what() + ")", error.missing);
    }
}

void Program::Impl::narrow_kv_window(std::size_t bytes) {
    if (!kv_stream) return;
    context.synchronize();
    std::size_t held = 0, freed = 0;
    for (std::size_t c = 0; c < kv_tier.chunks(); ++c) held += kv_tier.on_device(c);
    for (std::size_t c = kv_tier.chunks(); c-- > 0 && freed < bytes;)
        if (kv_tier.on_device(c)) { kv_tier.place(c, false); --held; freed += TieredBuffer::kChunk; }
    kv_device_chunks = std::min(kv_device_chunks, held);
    kv_elastic_chunks = std::min(kv_elastic_chunks, held - kv_device_chunks);
    rebalance_kv();
    if (tuning.memory_log)
        report(tuning.diagnostics, LogLevel::Debug, "Qwen4 memory: KV window gave way to %zu chunks (%zu MiB asked for, free %zu MiB)\n",
               held, bytes >> 20, device_available() >> 20);
}

std::size_t Program::Impl::prefill_staging_bytes() const {
    std::size_t need = 0;
    for (int l = 0; l < kv_layers; ++l)
        need = std::max(need, std::min(prefill_cap() / kv_blocks.span(l), 2 * std::size_t(logical_pages)) * kv_blocks.span(l));
    return need;
}

std::vector<int> Program::Impl::prefill_host_pages(int layer, int visible, bool halves) const {
    const int last_page = std::min(logical_pages - 1, (visible - 1) / kPagedKVPageSize);
    std::vector<int> host;
    for (int i = 0; i <= last_page; ++i) if (!kv_resident_host[prefill_pool_page(i)]) host.push_back(i);
    const std::size_t fit = (halves ? kv_prefill_scratch.size() / 2 : kv_prefill_scratch.size()) / kv_blocks.span(layer);
    if (host.size() > fit) host.erase(host.begin(), host.end() - std::ptrdiff_t(fit));
    return host;
}

void Program::Impl::copy_prefill_pages(int layer, bool halves, const std::vector<int>& host, std::size_t from, std::size_t to,
                        cudaStream_t stream) {
    const std::size_t span = kv_blocks.span(layer);
    const auto* arena = static_cast<const char*>(kv_span().data);
    auto* scratch = prefill_buffer(layer, halves);
    for (std::size_t j = from; j < to;) {
        std::size_t run = 1;
        while (j + run < to && prefill_pool_page(host[j + run]) == prefill_pool_page(host[j]) + run) ++run;
        CUDA_CHECK(cudaMemcpy2DAsync(scratch + j * span, span, arena + kv_blocks.low(layer) + prefill_pool_page(host[j]) * page_bytes,
                                     page_bytes, span, run, cudaMemcpyDefault, stream));
        j += run;
    }
}

void Program::Impl::publish_shared_kv_pages() {
    if (!kv_blocks.shared()) return;
    std::vector<int> owner(page_owner.size(), -1);
    for (std::size_t i = 0; i < page_users.size(); ++i)
        if (page_users[i] > 1) owner[i] = page_owner[i];
    kv_blocks.publish_shared(owner, page_index);
}

void Program::Impl::setup_kv_slots() {
    KvBlockCache::Setup setup;
    setup.sequences = sequences;
    setup.logical_pages = logical_pages;
    setup.page_bytes = page_bytes;
    setup.pool_pages = page_owner.size();
    setup.blocks = kv_slots;
    setup.resizable = (allocate_kv_by_heat || tuning.shared_arbitration) && !tuning.kv_cache_slots;
    setup.shared = share_kv_blocks;
    // The draft layer can materialize historical KV during catch-up. Its cache
    // must follow the lane's own proposal history even when target pages are shared.
    setup.unshared_layer = native_draft ? draft_layer.indexed : -1;
    setup.count_page_misses = allocate_kv_by_heat;
    const RegionScope scope(regions.kv.id());
    kv_blocks.prepare(context.device(), *kv, kv_span().data, kv_layers, setup, context.stream());
    if (allocate_kv_by_heat) kv_chunk_heat.resize(kv_tier.chunks());
    kv_resident_host.assign(page_owner.size(), 0);
    report(tuning.diagnostics, LogLevel::Info, "Qwen4 offload: KV block cache, %d blocks per sequence and layer, %.2f GiB\n",
                 kv_blocks.active(), kv_blocks.bytes() / 1073741824.0);
}

void Program::Impl::resize_kv_cache(int slots) {
    context.synchronize();
    regions.kv.declare(0, std::max(regions.kv.held(), kv_blocks.bytes_for(slots)));
    kv_blocks.resize(slots, context.stream(), cache_resize);
    context.synchronize();
    regions.kv.declare(regions.kv.held());
}

bool Program::Impl::adapt_kv_budget(const std::vector<double>& counts, bool allow_move) {
    if (!kv_blocks.counts_page_misses() || measured_link_bytes_per_ms <= 0) return false;
    // Compare displaced bus bytes over the same routing window. Overlap and reuse make these
    // estimates noisy, so require a clear gain before moving even one allocation chunk.
    for (auto& value : kv_chunk_heat) value *= 0.5;
    if (!allow_move) {
        kv_blocks.reset_page_misses();
        return false;
    }
    const auto misses = kv_blocks.take_page_misses();
    const double block_bytes = double(page_bytes) * geometry.compression / (kPagedKVPageSize * kv_layers);
    for (std::size_t page = 0; page < misses.size(); ++page) {
        if (!misses[page] || page_owner[page] < 0) continue;
        const auto first = page * page_bytes, last = first + page_bytes;
        for (auto chunk = first / TieredBuffer::kChunk; chunk <= (last - 1) / TieredBuffer::kChunk; ++chunk) {
            const auto overlap = std::min(last, (chunk + 1) * TieredBuffer::kChunk) -
                                 std::max(first, chunk * TieredBuffer::kChunk);
            kv_chunk_heat[chunk] += misses[page] * block_bytes * double(overlap) / page_bytes;
        }
    }
    double best_host = 0, weakest_elastic = std::numeric_limits<double>::infinity();
    std::vector<std::pair<int, std::size_t>> resident;
    for (std::size_t c = 0; c < kv_chunk_heat.size(); ++c) {
        if (!kv_tier.on_device(c)) {
            best_host = std::max(best_host, kv_chunk_heat[c]);
            continue;
        }
        const auto first = c * TieredBuffer::kChunk / page_bytes;
        const auto last = std::min(page_owner.size() - 1, ((c + 1) * TieredBuffer::kChunk - 1) / page_bytes);
        int age = std::numeric_limits<int>::max();
        for (auto page = first; page <= last; ++page)
            if (page_owner[page] >= 0) age = std::min(age, kv_extent[page_owner[page]] - 1 - page_index[page]);
        resident.emplace_back(age, c);
    }
    std::sort(resident.begin(), resident.end());
    for (std::size_t i = kv_device_chunks; i < resident.size(); ++i)
        weakest_elastic = std::min(weakest_elastic, kv_chunk_heat[resident[i].second]);
    const auto [cold_expert, hot_expert] = weights.residency().marginal_expert_bytes(counts, geometry.experts);
    constexpr double gain_margin = 2.0;  // Count a move only when one estimated saving is clearly larger.
    const auto before = kv_elastic_chunks;
    // A resize reprograms the expert staging windows. Charge that measured cost to the
    // proposed move, and require it to pay back within the last observation window.
    const double cost = placement_ms * measured_link_bytes_per_ms + TieredBuffer::kChunk;
    if (best_host > gain_margin * cold_expert + cost &&
        expert_device_bytes > weights.residency().staging_floor() + TieredBuffer::kChunk) {
        ++kv_elastic_chunks;
        rebudget(false, 0, true);  // Release expert memory before mapping another KV chunk.
        rebalance_kv();
    } else if (kv_elastic_chunks && hot_expert > gain_margin * weakest_elastic + cost) {
        --kv_elastic_chunks;
        rebalance_kv();
        rebudget(false, 0, true);
    }
    if (before != kv_elastic_chunks && tuning.memory_log)
        report(tuning.diagnostics, LogLevel::Debug, "Qwen4 memory: elastic KV chunks %zu -> %zu\n", before, kv_elastic_chunks);
    return before != kv_elastic_chunks;
}

} // namespace shifter_native::models::qwen4_moe
