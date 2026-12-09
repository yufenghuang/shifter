#include "shifter/recipes/shifter/qwen4_moe/native/program_impl.h"

namespace shifter_native::models::qwen4_moe {

void Program::Impl::ensure_pages(int end, std::span<const std::shared_ptr<const CachedPage>> shared) {
    if (end < 0 || end > context_size) throw std::invalid_argument("Qwen4 sequence exceeds its context");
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
    const auto runtime = runtime_headroom();
    const auto room = [&] { return device_available() >= runtime + TieredBuffer::kChunk; };
    for (std::size_t c = 0; c < chunks; ++c) {
        if (!want[c] || kv_tier.on_device(c)) continue;
        while (!room() && !idle.empty()) { kv_tier.place(idle.back(), false); idle.pop_back(); }
        if (!room() || !kv_tier.place(c, true)) break;
    }
    if (kv_resident.size()) {
        // A page is read in place when every chunk under it is on the device.
        std::vector<unsigned char> resident(page_owner.size());
        for (std::size_t p = 0; p < resident.size(); ++p) {
            bool on = true;
            for (std::size_t c = p * page_bytes / TieredBuffer::kChunk; c <= ((p + 1) * page_bytes - 1) / TieredBuffer::kChunk; ++c)
                on = on && kv_tier.on_device(c);
            resident[p] = on;
        }
        CUDA_CHECK(cudaMemcpy(kv_resident.data(), resident.data(), resident.size(), cudaMemcpyHostToDevice));
        kv_resident_host = std::move(resident);
    }
}

void Program::Impl::prime_kv_window() {
    // A lone sequence fills its KV from the first chunk, and rebalance_kv keeps a sequence's oldest
    // chunks on the device: map them now rather than one synchronized move at a time in a request.
    if (!kv_stream || sequences != 1) return;
    setup_prefill_staging();   // every prefill needs its scratch; the window takes what remains
    const auto runtime = runtime_headroom();
    const std::size_t before = kv_tier.device_bytes();
    for (std::size_t c = 0; c < std::min(kv_tier.chunks(), kv_device_chunks); ++c) {
        if (kv_tier.on_device(c)) continue;
        if (device_available() < runtime + TieredBuffer::kChunk || !kv_tier.place(c, true)) break;
    }
    if (tuning.memory_log)
        report(tuning.diagnostics, LogLevel::Debug, "Qwen4 memory: KV window %zu -> %zu MiB of %zu chunks (free %zu MiB, headroom %zu MiB)\n",
               before >> 20, kv_tier.device_bytes() >> 20, kv_device_chunks, device_available() >> 20, runtime >> 20);
    rebalance_kv();
}

std::vector<int> Program::Impl::prefill_host_pages(int layer, int visible, bool halves) const {
    const int last_page = std::min(logical_pages - 1, (visible - 1) / kPagedKVPageSize);
    std::vector<int> host;
    for (int i = 0; i <= last_page; ++i) if (!kv_resident_host[prefill_pool_page(i)]) host.push_back(i);
    const std::size_t fit = (halves ? kv_prefill_scratch.size() / 2 : kv_prefill_scratch.size()) / std::size_t(kv_spans[layer]);
    if (host.size() > fit) host.erase(host.begin(), host.end() - std::ptrdiff_t(fit));
    return host;
}

void Program::Impl::copy_prefill_pages(int layer, bool halves, const std::vector<int>& host, std::size_t from, std::size_t to,
                        cudaStream_t stream) {
    const std::size_t span = std::size_t(kv_spans[layer]);
    const auto* arena = static_cast<const char*>(kv_span().data);
    auto* scratch = prefill_buffer(layer, halves);
    for (std::size_t j = from; j < to;) {
        std::size_t run = 1;
        while (j + run < to && prefill_pool_page(host[j + run]) == prefill_pool_page(host[j]) + run) ++run;
        CUDA_CHECK(cudaMemcpy2DAsync(scratch + j * span, span, arena + kv_lows[layer] + prefill_pool_page(host[j]) * page_bytes,
                                     page_bytes, span, run, cudaMemcpyDefault, stream));
        j += run;
    }
}

void Program::Impl::publish_shared_kv_pages() {
    if (!kv_shared_owner.size()) return;
    std::vector<int> owner(page_owner.size(), -1);
    for (std::size_t i = 0; i < page_users.size(); ++i)
        if (page_users[i] > 1) owner[i] = page_owner[i];
    kv_shared_owner.copy_from_host(owner.data(), kv_shared_owner.size());
    kv_shared_logical.copy_from_host(page_index.data(), kv_shared_logical.size());
}

void Program::Impl::setup_kv_slots() {
    const int layers = kv_layers, S = sequences;
    kv_cache_active = kv_slots;
    // Keep one additional quota doubling as virtual capacity. Every rank holds a
    // slot page for each layer and lane, so sizing does not move the page tables.
    const bool adaptive_quota = allocate_kv_by_heat && !tuning.kv_cache_slots;
    if (adaptive_quota)
        kv_slots = std::max(kv_cache_active, std::min(2 * kv_cache_active, logical_pages * 16));
    const int slot_pages = kv_slots / 16;
    const bool shared = share_kv_blocks && sequences > 1;
    kv_stride_ext = logical_pages + slot_pages * (shared ? S : 1);
    const auto dev = context.device();
    const auto* arena = static_cast<const char*>(kv_span().data);
    auto& spans = kv_spans; auto& lows = kv_lows;
    spans.assign(layers, 0); lows.assign(layers, 0);
    std::size_t total = 0;
    kv_resolve.assign(layers, {});
    for (int l = 0; l < layers; ++l) {
        const auto view = kv->batch_layer_view(l);
        const PagedPlaneView* planes[4] = {&view.k_pages, &view.v_pages, &view.k_scale_pages, &view.v_scale_pages};
        std::int64_t lo = std::numeric_limits<std::int64_t>::max(), hi = 0;
        for (int p = 0; p < 4; ++p) {
            const auto offset = static_cast<const char*>(planes[p]->data()) - arena;
            lo = std::min<std::int64_t>(lo, offset);
            hi = std::max<std::int64_t>(hi, offset + std::int64_t(planes[p]->head_stride_bytes()) * view.num_kv_heads);
            kv_resolve[l].planes[p] = {static_cast<char*>(const_cast<void*>(planes[p]->data())),
                                       int(planes[p]->head_stride_bytes()), int(planes[p]->row_stride_bytes())};
        }
        lows[l] = lo;
        spans[l] = (hi - lo + 255) / 256 * 256;
        kv_resolve[l].heads = view.num_kv_heads;
        total += std::size_t(spans[l]) * S * slot_pages;
    }
    kv_cache_rank_bytes = slot_pages ? total / slot_pages : 0;
    kv_slot_memory = DemandDeviceBuffer(dev, total);
    kv_slot_memory.ensure(kv_cache_rank_bytes * (kv_cache_active / 16), context.stream());
    if (adaptive_quota) {
        kv_cache_control = DeviceBuffer(dev, sizeof(int));
        kv_cache_control.copy_from_host(&kv_cache_active, sizeof(int));
    }
    kv_ext = DeviceBuffer(dev, std::size_t(layers) * S * kv_stride_ext * sizeof(std::int64_t));
    const std::size_t blocks = std::size_t(logical_pages) * 16;
    kv_slot_of_block = DeviceBuffer(dev, std::size_t(layers) * S * blocks * sizeof(int));
    kv_block_of_slot = DeviceBuffer(dev, std::size_t(layers) * S * kv_slots * sizeof(int));
    kv_stamp = DeviceBuffer(dev, std::size_t(layers) * S * kv_slots * sizeof(unsigned));
    kv_referenced = DeviceBuffer(dev, std::size_t(layers) * S * kv_slots);
    kv_clock = DeviceBuffer(dev, std::size_t(layers) * S * 2 * sizeof(unsigned));
    // Per layer: the MTP catch-up resolves its layer on a side stream while the trunk resolves others.
    kv_resolve_work = DeviceBuffer(dev, std::size_t(layers) * S * (1 + 2 * 2048) * sizeof(int));
    kv_stats = DeviceBuffer(dev, 5 * sizeof(unsigned long long));
    kv_stats.fill(0);
    if (shared) {
        kv_shared_owner = DeviceBuffer(dev, page_owner.size() * sizeof(int));
        kv_shared_logical = DeviceBuffer(dev, page_owner.size() * sizeof(int));
        kv_shared_owner.fill(0xff);
    }
    if (allocate_kv_by_heat) {
        kv_page_misses = DeviceBuffer(dev, page_owner.size() * sizeof(unsigned));
        kv_page_misses.fill(0);
        kv_chunk_heat.resize(kv_tier.chunks());
    }
    kv_resident = DeviceBuffer(dev, page_owner.size());
    kv_resident.fill(0);
    kv_resident_host.assign(page_owner.size(), 0);
    kv_clock.fill(0);
    // Slot pages: record offsets that land each layer's planes in its slot memory.
    std::vector<std::int64_t> ext(std::size_t(layers) * S * kv_stride_ext, 0);
    auto* memory = static_cast<char*>(kv_slot_memory.data());
    for (int l = 0; l < layers; ++l) {
        // The draft layer can materialize historical KV during catch-up. Its cache
        // must follow the lane's own proposal history even when target pages are shared.
        const bool share_layer = shared && (!mtp_depth || l != draft_layer.indexed);
        for (int q = 0; q < S; ++q)
            for (int p = 0; p < slot_pages * (share_layer ? S : 1); ++p) {
                const auto sequence = share_layer ? p / slot_pages : q;
                const auto rank = p % slot_pages;
                ext[(std::size_t(l) * S + q) * kv_stride_ext + logical_pages + p] =
                    (memory + std::size_t(rank) * kv_cache_rank_bytes + sequence * spans[l]) - arena - lows[l];
            }
        memory += std::size_t(spans[l]) * S;
        auto& a = kv_resolve[l];
        a.tables = static_cast<const std::int64_t*>(kv->batch_layer_view(l).k_pages.records.page_offsets.data);
        a.ext = static_cast<std::int64_t*>(kv_ext.data()) + std::size_t(l) * S * kv_stride_ext;
        a.resident = static_cast<const unsigned char*>(kv_resident.data());
        a.page_bytes = std::int64_t(page_bytes);
        a.logical_pages = logical_pages; a.stride_ext = kv_stride_ext; a.slots = kv_slots;
        a.slot_of_block = static_cast<int*>(kv_slot_of_block.data()) + std::size_t(l) * S * blocks;
        a.block_of_slot = static_cast<int*>(kv_block_of_slot.data()) + std::size_t(l) * S * kv_slots;
        a.stamp = static_cast<unsigned*>(kv_stamp.data()) + std::size_t(l) * S * kv_slots;
        a.referenced = static_cast<unsigned char*>(kv_referenced.data()) + std::size_t(l) * S * kv_slots;
        a.clock = static_cast<unsigned*>(kv_clock.data()) + std::size_t(l) * S * 2;
        a.stats = static_cast<unsigned long long*>(kv_stats.data());
        a.quota = static_cast<const int*>(kv_cache_control.data());
        a.page_misses = static_cast<unsigned*>(kv_page_misses.data());
        a.shared_owner = share_layer ? static_cast<const int*>(kv_shared_owner.data()) : nullptr;
        a.shared_logical = share_layer ? static_cast<const int*>(kv_shared_logical.data()) : nullptr;
        a.work = static_cast<int*>(kv_resolve_work.data()) + std::size_t(l) * S * (1 + 2 * 2048);
    }
    CUDA_CHECK(cudaMemcpy(kv_ext.data(), ext.data(), ext.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice));
    report(tuning.diagnostics, LogLevel::Info, "Qwen4 offload: KV block cache, %d blocks per sequence and layer, %.2f GiB\n",
                 kv_cache_active, kv_slot_memory.committed_bytes() / 1073741824.0);
}

void Program::Impl::resize_kv_cache(int slots) {
    if (slots < 16 || slots > kv_slots || slots % 16) throw std::invalid_argument("invalid KV block cache quota");
    context.synchronize();
    const auto bytes = kv_cache_rank_bytes * (slots / 16);
    kv_slot_memory.ensure(bytes, context.stream());
    for (int lane = 0; lane < sequences; ++lane) clear_kv_slots(lane);
    context.synchronize();
    kv_slot_memory.trim(bytes);
    kv_cache_active = slots;
    kv_cache_control.copy_from_host(&slots, sizeof(slots));
}

void Program::Impl::clear_kv_slots(int slot) {
    if (!kv_slots) return;
    const std::size_t blocks = std::size_t(logical_pages) * 16;
    for (auto& a : kv_resolve) {
        CUDA_CHECK(cudaMemsetAsync(a.slot_of_block + slot * blocks, 0xff, blocks * sizeof(int), context.stream()));
        CUDA_CHECK(cudaMemsetAsync(a.block_of_slot + std::size_t(slot) * kv_slots, 0xff, kv_slots * sizeof(int), context.stream()));
        CUDA_CHECK(cudaMemsetAsync(a.stamp + std::size_t(slot) * kv_slots, 0, kv_slots * sizeof(unsigned), context.stream()));
        CUDA_CHECK(cudaMemsetAsync(a.referenced + std::size_t(slot) * kv_slots, 0, kv_slots, context.stream()));
    }
}

bool Program::Impl::adapt_kv_budget(const std::vector<double>& counts, bool allow_move) {
    if (!kv_page_misses.size() || measured_link_bytes_per_ms <= 0) return false;
    // Compare displaced bus bytes over the same routing window. Overlap and reuse make these
    // estimates noisy, so require a clear gain before moving even one allocation chunk.
    for (auto& value : kv_chunk_heat) value *= 0.5;
    if (!allow_move) {
        kv_page_misses.fill(0);
        return false;
    }
    std::vector<unsigned> misses(page_owner.size());
    kv_page_misses.copy_to_host(misses.data(), kv_page_misses.size());
    kv_page_misses.fill(0);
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
