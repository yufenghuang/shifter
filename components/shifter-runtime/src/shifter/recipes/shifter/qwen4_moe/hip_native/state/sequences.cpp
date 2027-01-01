#include "hip/hip_runtime.h"
#include "shifter/recipes/shifter/qwen4_moe/hip_native/program_impl.h"
#include "shifter/native/host/staged_download.h"

namespace shifter_native::models::qwen4_moe {

void Program::Impl::exchange(SlotState& slot) {
    using std::swap;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        // Only attention layers own index buffers.
        if (!layers[i].index_keys.size() && !layers[i].index_blocks.size() && !layers[i].index_scales.size() &&
            !slot.keys[i].size() && !slot.blocks[i].size() && !slot.scales[i].size()) continue;
        swap(layers[i].index_keys, slot.keys[i]); swap(layers[i].index_blocks, slot.blocks[i]);
        swap(layers[i].index_scales, slot.scales[i]);
    }
    swap(draft_layer.index_keys, slot.draft_keys); swap(draft_layer.index_blocks, slot.draft_blocks);
    swap(draft_layer.index_scales, slot.draft_scales);
    swap(taps, slot.taps); swap(draft_hidden, slot.draft_hidden); swap(saved_hidden, slot.saved_hidden);
    swap(ple_state, slot.ple_state); swap(ple_prefixes, slot.ple_prefixes); swap(attention_sequence_row, slot.row);
    swap(history, slot.history); swap(proposal, slot.proposal); swap(verified, slot.verified);
    swap(draft_policy.bins, slot.bins); swap(pages, slot.pages);
    swap(page_keys, slot.page_keys); swap(saved_pages, slot.saved_pages);
    swap(verifier_embeddings, slot.verifier_embeddings); swap(verifier_positions, slot.verifier_positions);
    swap(verification_start, slot.verification_start); swap(verified_tree, slot.verified_tree); swap(path_settled, slot.path_settled); swap(index_extent, slot.index_extent);
    swap(pregathered, slot.pregathered); swap(pregather_width, slot.pregather_width);
    swap(pregather_history, slot.pregather_history);
    swap(drafting, slot.drafting); swap(failed, slot.failed); swap(state_dirty, slot.state_dirty);
}

// Past `impl_->`, which waits for a round that runs ahead: this is read before every call, with Python's lock held.
std::uint64_t Program::work_mark() const noexcept { return impl_.value ? impl_.value->begun.load(std::memory_order_relaxed) : 0; }

void Program::Impl::select(int slot) {
    if (slot < 0 || slot >= sequences) throw std::invalid_argument("invalid Qwen4 sequence slot");
    if (slot == active) return;
    exchange(slots[active]);
    exchange(slots[slot]);
    active = slot;
    bind_gdn();
}

void Program::Impl::bind_gdn() {
    std::size_t linear = 0;
    for (const auto& layer : layers) linear += layer.compact >= 0;
    if (gdn_bindings.size() != std::size_t(sequences) * linear) {
        gdn_bindings.clear();
        for (int slot = 0; slot < sequences; ++slot)
            for (const auto& layer : layers) {
                if (layer.compact < 0) continue;
                const auto conv = gdn_states->conv_tensor(layer.compact, gdn_offset(slot));
                const auto recurrent = gdn_states->recurrent_tensor(layer.compact, gdn_offset(slot));
                gdn_bindings.push_back({StateRef{{conv.data, conv.bytes(), context.device()}},
                                        StateRef{{recurrent.data, recurrent.bytes(), context.device()}}});
            }
    }
    const auto* binding = gdn_bindings.data() + std::size_t(active) * linear;
    for (auto& layer : layers) {
        if (layer.compact < 0) continue;
        layer.conv = (*binding)[0];
        layer.recurrence = (*binding)[1];
        ++binding;
    }
}

bool Program::Impl::retain_index_base() const {
    // Every request in a single sequence with resident experts reuses these first mappings.
    // Offloaded experts return those bytes to their shared memory budgets. A streamed KV beside
    // resident experts keeps a fixed device share, so nothing else would use them.
    const auto& experts = weights.residency();
    return sequences == 1 && !experts.experts_tiered() &&
           !experts.experts_file_backed() && !experts.draft_experts_tiered();
}

void Program::Impl::release_pages() {
    saved_pages.clear();
    const auto keep = [base = std::size_t(retain_index_base() ? 1 : 0), share = std::size_t(index_share_blocks)](std::size_t stride) {
        return std::max(base, share * stride);
    };
    bool trim_index = false;
    if (!index_premapped) visit_index_planes(active, [&](const DemandDeviceBuffer& plane, std::size_t stride) {
        trim_index |= plane.committed_bytes() > plane.mapped_bytes_for(keep(stride));
    });
    if (trim_index) {
        context.synchronize();
        visit_index_planes(active, [&](DemandDeviceBuffer& plane, std::size_t stride) { plane.trim(keep(stride)); });
    }
    if (sequences == 1) {
        if (kv_stream) { kv_extent[0] = 0; std::fill(page_owner.begin(), page_owner.end(), -1); kv_blocks.clear(0, context.stream()); }
        return;
    }
    if (kv_stream) kv_blocks.clear(active, context.stream());
    bool changed_shared = false;
    for (std::size_t logical = 0; logical < pages.size(); ++logical) {
        const auto offset = pages[logical];
        const auto physical = std::size_t(offset / std::int64_t(page_bytes));
        changed_shared |= page_users[physical] > 1;
        if (--page_users[physical] == 0) {
            free_pages.push_back(physical);
            if (page_keys[logical]) page_locations.erase(page_keys[logical].get());
            if (kv_stream) page_owner[physical] = -1;
        } else if (kv_stream && page_owner[physical] == active) {
            for (int candidate = 0; candidate < sequences; ++candidate) {
                if (candidate == active) continue;
                const auto& other = slots[candidate].pages;
                const auto found = std::find(other.begin(), other.end(), offset);
                if (found == other.end()) continue;
                page_owner[physical] = candidate;
                page_index[physical] = int(found - other.begin());
                break;
            }
        }
    }
    pages.clear();
    page_keys.clear();
    if (changed_shared) publish_shared_kv_pages();
    if (kv_stream) kv_extent[active] = 0;
}

void Program::Impl::fetch(std::span<const DownloadPart> parts) {
    constexpr std::size_t ring = 8;
    if (checkpoint_staging.size() < ring * kDownloadChunk) checkpoint_staging = PinnedHostBuffer(ring * kDownloadChunk);
    struct Link {
        DeviceContext& context;
        std::array<hipEvent_t, ring> events{};
        explicit Link(DeviceContext& owner) : context(owner) { for (auto& event : events) CUDA_CHECK(hipEventCreateWithFlags(&event, hipEventBlockingSync)); }
        ~Link() { for (auto event : events) if (event) hipEventDestroy(event); }
        void enter() { context.bind_to_current_thread(); }
        void start(std::byte* to, const std::byte* from, std::size_t bytes) { CUDA_CHECK(hipMemcpyAsync(to, from, bytes, hipMemcpyDeviceToHost, context.stream())); }
        void mark(std::size_t chunk) { CUDA_CHECK(hipEventRecord(events[chunk], context.stream())); }
        void wait(std::size_t chunk) { CUDA_CHECK(hipEventSynchronize(events[chunk])); }
    } link(context);
    staged_download(parts, {static_cast<std::byte*>(checkpoint_staging.data()), ring * kDownloadChunk}, link);
}

std::array<std::size_t, 3> Program::Impl::saved_index_bytes() const {
    const auto blocks = std::size_t(committed_index_blocks());
    return {std::min<std::size_t>(history.size(), index_ring) * geometry.index_dim * 2,
            blocks * geometry.index_dim * (protected_index ? 1 : 2), protected_index ? blocks * 2 : 0};
}

Program::Impl::CheckpointSize Program::Impl::checkpoint_size() const {
    const auto count = (history.size() + kPagedKVPageSize - 1) / kPagedKVPageSize;
    const auto [raw, pooled, scales] = saved_index_bytes();
    const auto whole = count * page_bytes + gdn_image.image_bytes + ple_state.size() + (native_draft ? std::size_t(geometry.full_width()) * 2 : 0) +
        history.size() * sizeof(int) + kv_layers * (raw + pooled + scales);
    const auto held = std::ranges::count_if(std::span(saved_pages).first(std::min(count, saved_pages.size())),
                                            [](const auto& page) { return !page.expired(); });
    return {whole, whole - std::size_t(held) * page_bytes};
}

Program::Checkpoint Program::Impl::snapshot(std::size_t max_bytes) {
    if (drafting || verification_start >= 0 || failed || history.empty())
        throw std::invalid_argument("Qwen4 checkpoint requires a committed, nonempty sequence");
    const int count = (history.size() + kPagedKVPageSize - 1) / kPagedKVPageSize;
    const auto [raw_bytes, pooled_bytes, scale_bytes] = saved_index_bytes();
    const auto tap_bytes = native_draft ? std::size_t(geometry.full_width()) * 2 : 0;
    const auto [charge, fresh] = checkpoint_size();
    if (charge > max_bytes || fresh > host_available()) return {};
    context.synchronize();
    auto state = std::make_shared<SavedSequence>();
    state->host = HostReservation(charge - std::size_t(count) * page_bytes);
    state->owner = checkpoint_owner;
    state->tokens = history;
    state->kv.reserve(count);
    std::erase_if(checkpoint_pages, [](const auto& item) { return item.second.expired(); });
    const auto address = static_cast<const std::byte*>(kv_span().data);
    std::vector<DownloadPart> parts;
    const auto download = [&](HostBytes& out, const void* from, std::size_t bytes) {
        out = checkpoint_spares.take(bytes);
        if (bytes) parts.push_back({static_cast<const std::byte*>(from), out.data(), bytes});
    };
    struct NewPage { std::size_t page; std::uint64_t key; std::shared_ptr<CachedPage> bytes; };
    std::vector<NewPage> full;
    std::uint64_t key = 0xcbf29ce484222325ULL;
    for (int page = 0; page < count; ++page) {
        const int first = page * kPagedKVPageSize;
        const int end = std::min(first + kPagedKVPageSize, int(history.size()));
        for (int position = first; position < end; ++position)
            key = (key ^ std::uint32_t(history[position])) * 0x100000001b3ULL;
        if (std::size_t(page) < saved_pages.size())
            if (auto saved = saved_pages[page].lock()) {
                state->kv.push_back(std::move(saved));
                continue;
            }
        auto candidate = std::make_shared<CachedPage>();
        candidate->host = HostReservation(page_bytes);
        const auto offset = slot_page_offset(page);
        if (kv_stream && page + 1 < count) {
            const auto* host_page = static_cast<const std::byte*>(kv_tier.host_view()) + offset;
            candidate->bytes = HostBytes(page_bytes);
            std::copy_n(host_page, page_bytes, candidate->bytes.data());
        } else {
            download(candidate->bytes, address + offset, page_bytes);
        }
        if (end - first == kPagedKVPageSize) full.push_back({std::size_t(page), key, candidate});
        state->kv.push_back(std::move(candidate));
    }
    const auto* recurrent = static_cast<const std::byte*>(gdn_arena.data()) + gdn_offset(active);
    download(state->recurrent, recurrent, gdn_image.image_bytes);
    download(state->ple, ple_state.data(), ple_state.size());
    download(state->tap, taps.data(), tap_bytes);
    visit_active_index([&](LayerState& layer) {
        auto& captured = state->index.emplace_back();
        download(captured.raw, layer.index_keys.data(), raw_bytes);
        download(captured.data, layer.index_blocks.data(), pooled_bytes);
        download(captured.scales, layer.index_scales.data(), scale_bytes);
    });
    fetch(parts);
    const std::size_t spare = 2 * gdn_image.image_bytes;
    if (!checkpoint_spares_paid && host_available() >= spare) {
        checkpoint_spares_host = HostReservation(spare);
        checkpoint_spares_paid = true;
    }
    if (checkpoint_spares_paid) checkpoint_spares.prepare(gdn_image.image_bytes);
    // Never share a writable partial page. Compare actual bytes before sharing because
    // different prefill shapes can produce different rounding for the same token prefix.
    for (auto& made : full) {
        bool found = false;
        const auto [begin, finish] = checkpoint_pages.equal_range(made.key);
        for (auto item = begin; item != finish && !found; ++item)
            if (auto existing = item->second.lock(); existing && existing->bytes == made.bytes->bytes) {
                state->kv[made.page] = std::move(existing);
                found = true;
            }
        if (!found) checkpoint_pages.emplace(made.key, made.bytes);
    }
    // Earlier full pages cannot be written by a continuation. The last page always stays
    // private because MTP may write at frontier - 1 on the next proposal.
    saved_pages.assign(state->kv.begin(), state->kv.end() - 1);
    if (sequences > 1)
        for (int i = 0; i + 1 < count; ++i) {
            const auto& key = state->kv[i];
            if (page_keys[i] || page_locations.contains(key.get())) continue;
            const auto physical = slot_page_offset(i) / page_bytes;
            page_locations.emplace(key.get(), physical);
            page_keys[i] = key;
        }
    Program::Checkpoint made{state, int(history.size()), charge, {state, &state->tokens}, {}};
    made.storage.reserve(state->kv.size() + 1);
    made.storage.emplace_back(reinterpret_cast<std::uintptr_t>(state.get()), charge - std::size_t(count) * page_bytes);
    for (const auto& page : state->kv) made.storage.emplace_back(reinterpret_cast<std::uintptr_t>(page.get()), page_bytes);
    return made;
}

void Program::Impl::restore(const Program::Checkpoint& checkpoint) {
    if (!checkpoint.state) throw std::invalid_argument("empty Qwen4 checkpoint");
    const auto saved = std::static_pointer_cast<const SavedSequence>(checkpoint.state);
    if (saved->owner.lock() != checkpoint_owner)
        throw std::invalid_argument("Qwen4 checkpoint belongs to another preparation");
    if (!history.empty() || drafting || verification_start >= 0)
        throw std::invalid_argument("Qwen4 checkpoint restore requires an empty sequence");
    const auto shareable = std::span<const std::shared_ptr<const CachedPage>>(saved->kv).first(saved->kv.size() - 1);
    ensure_pages(int(saved->tokens.size()), shareable);
    publish_shared_kv_pages();
    const auto upload = [&](void* to, const HostBytes& bytes) {
        if (!bytes.empty())
            CUDA_CHECK(hipMemcpyAsync(to, bytes.data(), bytes.size(), hipMemcpyDefault, context.stream()));
    };
    auto* arena = static_cast<std::byte*>(kv_span().data);
    for (std::size_t page = 0; page < saved->kv.size(); ++page) {
        const auto offset = slot_page_offset(int(page));
        if (sequences > 1 && page_users[offset / page_bytes] > 1) continue;
        upload(arena + offset, saved->kv[page]->bytes);
        if (kv_stream && page + 1 < saved->kv.size())
            kv_tier.write_back(offset, page_bytes, context.stream());
    }
    upload(static_cast<std::byte*>(gdn_arena.data()) + gdn_offset(active), saved->recurrent);
    upload(ple_state.data(), saved->ple);
    upload(taps.data(), saved->tap);
    std::size_t i = 0;
    visit_active_index([&](LayerState& layer) {
        const auto& captured = saved->index.at(i++);
        upload(layer.index_keys.data(), captured.raw);
        upload(layer.index_blocks.data(), captured.data);
        upload(layer.index_scales.data(), captured.scales);
    });
    context.synchronize();
    history = saved->tokens;
    saved_pages.assign(shareable.begin(), shareable.end());
    if (draft_head) draft_head->reset(active);
    index_extent = int(history.size());
    state_dirty = true;
}

void Program::Impl::reset() {
    context.bind_to_current_thread();
    context.synchronize();
    if (std::any_of(stage_issued.begin(), stage_issued.end(), [](char issued) { return issued != 0; })) {
        CUDA_CHECK(hipStreamSynchronize(stage_stream.stream()));
        std::fill(stage_issued.begin(), stage_issued.end(), 0);
    }
    embedding_upload_pending = false;
    prefill_queued = false;
    history.clear();
    if (draft_head) draft_head->reset(active);
    if (!record_row.empty() && record_row[active] >= 0) {
        record_row[active] = -1;
        if (std::all_of(record_row.begin(), record_row.end(), [](int row) { return row < 0; })) record_rows = 0;
    }
    verified.clear(); proposal.clear(); drafting=false; verification_start=-1; window_recorded=false;
    failed = false;
    release_pages();
    if (!state_dirty) return;
    std::vector<ClearRange> ranges;
    const auto clear = [&](auto& buffer, std::size_t bytes = std::size_t(-1)) {
        bytes = std::min(bytes, buffer.size());
        if (bytes) ranges.push_back({buffer.data(), bytes});
    };
    const std::size_t extent = std::size_t(std::clamp(index_extent, 0, context_size));
    const std::size_t keys = extent * geometry.index_dim * 2;
    if (native_draft) {
        clear(taps);
        clear(draft_layer.index_keys);
    }
    for (auto& layer : layers) {
        if (layer.compact >= 0) {
            clear(layer.conv);
            clear(layer.recurrence);
        } else if (layer.indexed >= 0) {
            clear(layer.index_keys, keys);
        }
    }
    clear(ple_state);
    visit_index_planes(active, [&](DemandDeviceBuffer& plane, std::size_t) {
        // A new allocation would zero the first mapping, including score padding.
        if (const auto bytes = std::min(plane.size(), plane.committed_bytes()))
            ranges.push_back({plane.data(), bytes});
    });
    for (std::size_t first = 0; first < ranges.size(); first += kMaxClearRanges)
        clear_ranges(ranges.data() + first, int(std::min<std::size_t>(kMaxClearRanges, ranges.size() - first)), exec());
    CUDA_CHECK(hipGetLastError());
    state_dirty = false;
    index_extent = 0;
}

} // namespace shifter_native::models::qwen4_moe
