    ExpertSlotCache& expert_slot_cache(const std::array<PackedOperand, 3>& operands, uint32_t experts) {
        std::array<std::size_t, 6> planes{};
        for (std::size_t i = 0; i < operands.size(); ++i) {
            planes[i * 2] = operands[i].weights;
            planes[i * 2 + 1] = operands[i].scales;
        }
        const bool created = !expert_slot_caches_.contains(operands[0].weights);
        auto& result = expert_slot_cache(operands[0].weights, experts, planes);
        // D72: the slots hold lanes from the first write on (convert on write) where the GPU gather serves the misses; a layer whose misses
        // need the host-routed DMA path (part of the store in the file: !gather_ok) keeps row-major slots until A3's one fetch plan
        if (created && lane_store_ && (!limited() || store_.gather_ok)) lane_register_slots(result, operands, experts);
        return result;
    }

    ExpertSlotCache& expert_slot_cache(size_t key, uint32_t experts, std::span<const size_t> planes) {
        if (const auto found = expert_slot_caches_.find(key); found != expert_slot_caches_.end())
            return found->second;
        ExpertSlotCache cache;
        cache.key = key;
        unsigned quota = std::min(expert_cache_quota_, experts);
        if (residency_.configured()) {
            if (!residency_.filled()) begin_residency();
            if (!residency_.covers(key)) throw std::logic_error("expert layer is not in the residency plan");
            quota = unsigned(residency_.capacity(key) + residency_.spares()) + transient_slots_;
            if (quota > std::max(256u, experts)) throw std::logic_error("expert layer exceeds its slots");
        }
        cache.quota = quota;
        // A layer that is whole on the card needs no staging slots; a planned layer always keeps them.
        cache.transient = transient_slots_ < quota && (residency_.configured() || quota < experts) ? transient_slots_ : 0;
        // Under the shared policy any slot can become a staging slot. Without it the staging slots stay at the end, unnamed here.
        const unsigned named = residency_.configured() ? quota : quota - cache.transient;
        cache.directory.owners.assign(named, -1);
        cache.directory.last_used.resize(named);
        cache.reset_staging();
        cache.forward.assign(experts, -1);
        uint64_t bytes = 0;
        for (const auto tensor : planes) {
            if (cache.planes.contains(tensor)) continue;
            const auto total = binding_.at(tensor)[2];
            if (total % (4 * experts)) throw std::invalid_argument("unaligned expert cache plane");
            const shifter_native::RegionScope region(device_.regions.experts.id());
            auto plane = lasting_buffer(total / experts * quota);
            bytes += plane->allocated;
            cache.planes.emplace(tensor, std::move(plane));
        }
        auto& result = expert_slot_caches_.emplace(key, std::move(cache)).first->second;
        expert_cache_device_bytes_ += bytes;
        return result;
    }

    // Rank every expert from the prompt's routes and give each layer its capacity. Runs once, at the first decode
    // visit, before any layer allocates its planes.
    void begin_residency() {
        // The prompt's idle scratch leaves first: the planes take the room it holds.
        const bool open = device_.recording;
        free_idle_scratch(device_);
        if (open) device_.submit();
        for (auto& [key, prompt] : prompt_routes_)
            residency_.seed(key, std::span(static_cast<const uint32_t*>(prompt.ids->mapped), prompt.count), 8);
        residency_fill_.clear();
        const auto placement = residency_.fill();
        residency_.log_fill(placement);
        for (const auto& p : placement) residency_fill_[residency_key(p.layer)].push_back(p);
        store_.fill_store(residency_);
        prompt_routes_.clear();
    }

    size_t residency_key(int layer) const { return residency_.key_of(layer); }

    // Load a layer's initial residents: every expert the global ranking placed there.
    void install_residents(ExpertSlotCache& cache) {
        if (limited()) {
            // A warm prefill can still borrow the previous prompt's slots. The new decode fill replaces them.
            std::fill(cache.forward.begin(), cache.forward.end(), -1);
            std::fill(cache.directory.owners.begin(), cache.directory.owners.end(), -1);
            std::fill(cache.directory.last_used.begin(), cache.directory.last_used.end(), 0);
            cache.reset_staging();
            if (!cache.place_io) cache.place_io = lasting_buffer(std::max<size_t>(256, cache.forward.size()) * sizeof(unsigned), true);
            store_.place_table(store_.layer_of(cache.key), static_cast<unsigned*>(cache.place_io->mapped),
                               unsigned(cache.forward.size()));
        }
        shifter_native::slots::ExpertFlags misses(cache.forward.size());
        std::vector<int> next(cache.forward.size(), -1);
        for (const auto& p : residency_fill_[cache.key]) { misses[p.expert] = true; next[p.expert] = p.slot; }
        copy_experts(cache, misses, next, false);
        for (const auto& p : residency_fill_[cache.key]) {
            cache.forward[p.expert] = p.slot;
            cache.directory.owners[p.slot] = p.expert;
        }
        residency_fill_.erase(cache.key);
    }

    // Per store: file bytes and experts read, experts in VRAM only, RAM only, both and neither, VRAM-only hits, exchanges.
    std::array<uint64_t, 8> partial_layer_statistics_unlocked() const {
        std::array<uint64_t, 8> counts{store_.file_bytes, store_.file_experts};
        counts[6] = residency_vram_only_hits_;
        counts[7] = residency_exchanges_;
        for (const auto key : store_.keys) {
            const auto& cache = expert_slot_caches_.at(key);
            for (unsigned e = 0; e < cache.forward.size(); ++e) {
                const bool device = cache.forward[e] >= 0;
                const bool ram = store_.pool().in_ram(store_.layer_of(key), e);
                ++counts[2 + (device ? (ram ? 2 : 0) : (ram ? 1 : 3))];
            }
        }
        return counts;
    }

    // Strict partial placement, before the first request: choose each expert's place, load those that live in VRAM, and stop using the
    // model file. `cache_of(i, experts)` creates the slots of the i-th layer in the engine's own layout.
    template<class CacheOf>
    void prepare_partial(size_t layers, CacheOf&& cache_of) {
        if (!limited() || !residency_.configured() || residency_.filled() || layers != store_.keys.size())
            throw std::invalid_argument("partial placement requires a configured bounded cache");
        const auto experts = store_.pool().experts();
        for (const auto key : store_.keys)
            for (int e = 0; e < experts; ++e)
                residency_.seed_counts(key, e, experts - e, prompt_tail_);
        begin_residency();
        if (!store_.gather_ok)
            throw std::runtime_error("the bounded expert pool is too small: " + std::to_string(store_.absent) + " experts have no room in VRAM, "
                                     "and the pool in RAM has " + std::to_string(store_.blocks()) + " places of " +
                                     std::to_string(store_.block_bytes >> 10) + " KiB. Raise expert_ram_mib or vram_limit_gib of this stage");
        for (size_t i = 0; i < layers; ++i) {
            auto& cache = cache_of(i, experts);
            device_.begin();
            install_residents(cache);
            device_.submit();
            cache.epoch = 1;
        }
        const auto counts = partial_layer_statistics_unlocked();
        if (!counts[2] || !counts[3] || counts[5])
            throw std::runtime_error("expert coverage does not fit strict partial placement: " +
                                     std::to_string(counts[5]) + " experts uncovered");
        store_.file.close();
    }

    // Swaps due now become visible: the victim leaves the map and its slot becomes the layer's spare.
    void publish_residency() {
        if (!residency_.filled()) return;
        shifter_native::experts::publish_decode_slots(residency_, [] {
            // The end of the step and the copy-to-reader barrier cover prior promotions.
        }, [&](const auto& p) { apply_publication(p); });
    }

    void apply_publication(const shifter_native::residency::Publication& p) {
        using shifter_native::residency::Move;
        auto& cache = expert_slot_caches_.at(residency_key(p.layer));
        if (p.move == Move::Promote) leaving_experts_.push_back(p);
        if (p.move == Move::Demote) {
            // From here a CPU worker may read the victim's block, so its copy must have finished.
            if (std::ranges::any_of(leaving_experts_, [&](const auto& q) { return q.layer == p.layer && q.victim == p.victim; }))
                throw std::logic_error("an expert left VRAM before its copy to RAM was recorded");
            wait_for_residency_copies();
        }
        shifter_native::residency::publish_swap(p, cache.forward.data(), cache.directory.owners.data());
    }

    // ---- Another share of the card, between two steps ----
    // The queue is drained first, so no command and no copy uses the old planes.
    void drain_for_resize() {
        if (device_.batching) throw std::logic_error("caches change size only between steps");
        if (device_.recording) device_.submit();
        residency_copy_pending_ = false;
        device_.submit();
        device_.gpu->wait_idle();
        if (device_.scratch) device_.scratch->release_held();
    }

    void return_released_planes() {
        device_.gpu->wait_idle();
        if (device_.scratch) device_.scratch->drop_device_cache();
    }

    // Bytes of the expert planes that no resident uses: the staging slots of every layer, what a plane that came from the
    // scratch pool is larger than it needs to be, and 64 KiB for the rounding of a plane that will be allocated again.
    [[nodiscard]] uint64_t expert_overhead_bytes() const {
        uint64_t bytes = 0;
        for (const auto& [key, cache] : expert_slot_caches_)
            for (const auto& [tensor, plane] : cache.planes) {
                const uint64_t used = binding_.at(tensor)[2] / cache.forward.size() * (cache.quota - cache.transient);
                bytes += std::max<uint64_t>(plane->allocated, used) - used + 65536;
            }
        return bytes;
    }

    // Give the planes `bytes` in total. The policy picks who leaves (the coldest expert with a RAM copy) and who joins.
    // One layer moves at a time, so its new planes are needed beside its old ones. Returns the bytes held.
    uint64_t resize_expert_cache_locked(uint64_t bytes) {
        cache_resize_.check();
        if (expert_slot_caches_.empty() || !residency_.configured()) return expert_cache_device_bytes_;
        drain_for_resize();
        const auto overhead = expert_overhead_bytes();
        if (bytes <= overhead) return expert_cache_device_bytes_;
        if (!residency_.filled()) {
            if (limited()) return expert_cache_device_bytes_;       // its fill already decided where each expert lives
            shifter_native::resize::ResizeGuard changing(cache_resize_);
            residency_.resize(bytes - overhead);
            expert_slot_caches_.clear();
            expert_cache_device_bytes_ = 0;
            return_released_planes();
            changing.complete();
            return 0;                                               // the next prompt's fill allocates what the grant allows
        }
        uint64_t largest = 0;
        for (const auto& [key, cache] : expert_slot_caches_) {
            uint64_t layer = 0;
            for (const auto& [tensor, plane] : cache.planes) layer += plane->allocated;
            largest = std::max(largest, layer);
        }
        const auto growth = bytes > expert_cache_device_bytes_ ? bytes - expert_cache_device_bytes_ : 0;
        if (device_.scratch) device_.scratch->drop_device_cache();
        // A layer whose experts are all in RAM can leave before it returns, so giving memory back needs no room.
        if ((growth || limited()) && growth + largest > device_.accounts().room(device_.regions.experts.id()))
            throw shifter_native::resize::ResizeRefused("no room to move an expert layer while the cache changes size");
        shifter_native::resize::ResizeGuard changing(cache_resize_);    // a failure leaves the directory and the planes apart
        while (residency_.busy()) {
            for (const auto& p : residency_.publish_all()) apply_publication(p);
            demote_experts();
            device_.submit();
        }
        const auto moves = residency_.resize(bytes - overhead);
        for (size_t first = 0; first < moves.size();) {
            size_t last = first;
            while (last < moves.size() && moves[last].layer == moves[first].layer) ++last;
            move_expert_layer(expert_slot_caches_.at(residency_key(moves[first].layer)), std::span(moves).subspan(first, last - first));
            first = last;
        }
        shifter_native::resize::point("published");
        return_released_planes();
        changing.complete();
        return expert_cache_device_bytes_;
    }

    void move_expert_layer(ExpertSlotCache& cache, std::span<const shifter_native::residency::Relocation> moves) {
        const auto experts = cache.forward.size();
        const unsigned quota = unsigned(residency_.capacity(cache.key) + residency_.spares()) + cache.transient;
        auto old = std::exchange(cache.planes, {});
        uint64_t before = 0, after = 0, needed = 0;
        std::vector<size_t> tensors;
        for (const auto& [tensor, plane] : old) {
            tensors.push_back(tensor);
            before += plane->allocated;
            needed += binding_.at(tensor)[2] / experts * quota + 65536;
        }
        const bool reload = !limited() && needed > device_.accounts().room(device_.regions.experts.id());
        if (reload) {               // no room for both: every expert comes from RAM again
            old.clear();
            if (device_.scratch) device_.scratch->drop_device_cache();
        }
        for (const auto tensor : tensors) {
            const shifter_native::RegionScope region(device_.regions.experts.id());
            auto next = lasting_buffer(binding_.at(tensor)[2] / experts * quota);
            after += next->allocated;
            cache.planes.emplace(tensor, std::move(next));
        }
        cache.quota = quota;
        if (cache.lanes) lane_register_slots(cache, cache.operands, uint32_t(experts));
        if (!device_.recording) device_.begin();
        for (const auto& [tensor, plane] : old) {
            const auto stride = binding_.at(tensor)[2] / experts;
            std::vector<Region> copies;
            for (const auto& m : moves)
                if (m.from >= 0) copies.push_back({m.from * stride, m.slot * stride, stride});
            if (!copies.empty())
                device_.commands->copy(cache.planes.at(tensor)->handle, plane->handle, copies.data(), uint32_t(copies.size()));
        }
        shifter_native::resize::point("moved");
        std::fill(cache.forward.begin(), cache.forward.end(), -1);
        cache.directory.owners.assign(quota, -1);
        cache.directory.last_used.assign(quota, cache.epoch);
        cache.reset_staging();
        shifter_native::slots::ExpertFlags joins(experts);
        std::vector<int> slots(experts, -1);
        bool any = false;
        for (const auto& m : moves) {
            cache.forward[m.expert] = m.slot;
            cache.directory.owners[m.slot] = m.expert;
            if (m.from < 0 || reload) { joins[m.expert] = any = true; slots[m.expert] = m.slot; }
        }
        if (any) copy_experts(cache, joins, slots, false);
        device_.submit();
        device_.gpu->wait_idle();
        expert_cache_device_bytes_ += after - before;
        old.clear();
        if (device_.scratch) device_.scratch->drop_device_cache();
    }
    shifter_native::resize::ResizeMark cache_resize_;

    // Copy each VRAM-only victim into the RAM block of the expert that replaced it. The step that just finished was the
    // last that could read the old bytes, and both experts stay in VRAM until the victim's copy is published.
    void demote_experts() {
        if (leaving_experts_.empty()) return;
        if (!device_.recording) device_.begin();
        device_.order();
        for (const auto& p : leaving_experts_) {
            auto& cache = expert_slot_caches_.at(residency_key(p.layer));
            for (const auto& [index, bank] : cache.planes) {
                const auto [layer, plane] = store_.plane_of(index);
                const auto at = store_.pool().location(layer, plane, p.expert);
                if (at.chunk == size_t(-1)) throw std::logic_error("an exchange needs the incoming expert's RAM block");
                const uint64_t stride = store_.pool().plane(layer, plane).stride;
                const Region copy{p.victim_slot * stride, at.offset, stride};
                device_.commands->copy(store_.chunks[at.chunk]->handle, bank->handle, &copy, 1);
            }
            store_.pool().transfer_block(store_.layer_of(cache.key), p.expert, p.victim);
            if (cache.place_io)
                store_.place_table(store_.layer_of(cache.key), static_cast<unsigned*>(cache.place_io->mapped),
                                   unsigned(cache.forward.size()));
            ++residency_exchanges_;
        }
        leaving_experts_.clear();
        device_.order();
    }

    // An aborted step decides nothing: what it staged may be incomplete, so no slot may be kept under those names.
    void forget_step() {
        step_routes_.clear();
        for (auto& [key, cache] : expert_slot_caches_) std::ranges::fill(cache.staged, -1);
    }

    // After a step: count every selected route, decide swaps, and start the copy of each into its layer's spare.
    void finish_residency(std::span<const SlotReport> completed, bool reuse_bounded_transients) {
        if (!residency_.filled()) { step_routes_.clear(); return; }
        demote_experts();
        for (auto& report : completed)
            for (auto id : report.keys) step_routes_.push_back({residency_.layer_of(report.cache->key), int(id), 1});
        if (step_routes_.empty()) return;
        for (auto& r : step_routes_) r.staged = expert_slot_caches_.at(residency_key(r.layer)).staged_slot(r.expert);
        const auto result = shifter_native::experts::stage_decode_promotions(residency_, step_routes_, [&](const auto& admission) {
            // No copy: the next step reads the weights where this one staged them, and stages over the victim. The step has ended,
            // so nothing reads either slot now.
            expert_slot_caches_.at(residency_key(admission.layer)).admit(admission);
            ++residency_admissions_;
        }, [&](const auto& swap) {
            auto& cache = expert_slot_caches_.at(residency_key(swap.layer));
            const SlotReport* report = nullptr;
            for (const auto& r : completed) if (r.cache == &cache) report = &r;
            if (!device_.recording) device_.begin();
            // The fused GPU report names a completed transient copy. Host
            // reports on a limited bank can also describe CPU-served misses.
            const bool recycle = report && (!limited() || (reuse_bounded_transients && report->gpu && store_.gather_ok)) &&
                                 cache.staged_slot(swap.expert) >= 0;
            if (recycle)
                device_.order();
            uint64_t cost = 0;
            for (const auto& [index, bank] : cache.planes) {
                const auto [slab, source, bytes] = binding_.at(index);
                const uint64_t stride = bytes / cache.forward.size();
                if (slab == kUnplaced && !recycle) {
                    const auto [layer, plane] = store_.plane_of(index);
                    std::vector<FileCopy> from_file;
                    store_.copy_plane(layer, plane, uint32_t(swap.expert), bank->handle, swap.slot * stride, from_file);
                    store_.flush_file_copies(from_file);
                    cost += stride;
                    continue;
                }
                const Region copy{recycle ? cache.staged_slot(swap.expert) * stride : source + swap.expert * stride,
                                        swap.slot * stride, stride};
                device_.commands->copy(bank->handle, recycle ? bank->handle : buffers_[slab]->handle, &copy, 1);
                cost += stride;
            }
            ++residency_swaps_;
            if (recycle) expert_recycled_bytes_ += cost;
            else expert_cache_upload_bytes_ += cost;
        });
        residency_hits_ += uint64_t(result.hits);
        residency_vram_only_hits_ += uint64_t(result.vram_only_hits);
        residency_misses_ += uint64_t(result.misses);
        residency_returns_ += uint64_t(result.returns);
        step_routes_.clear();
        if (device_.recording) device_.order();
    }

    // A verification window can miss more experts than a layer has staging slots, and more slots would come out of the
    // VRAM that bounded pools save. All parts but the last run here: stage some experts, compute the routes that need them
    // (with the first part also those already in VRAM), keep their rows in the returned buffer. `done` names those routes.
    // The last part stays with the caller, whose `locations` then hold its experts.
    template<class Record>
    ScratchPool::Lease stage_in_parts(ExpertSlotCache& cache, std::span<const uint32_t> selected, std::span<int> locations,
                                      uint32_t* slots, uint64_t& done, const Buffer& rows, uint64_t bytes,
                                      uint64_t row_bytes, Record&& record) {
        std::vector<uint32_t> cold;
        for (const auto id : selected)
            if (locations[id] < 0 && std::ranges::find(cold, id) == cold.end()) cold.push_back(id);
        if (cold.size() <= cache.transient) return {};
        auto kept = operand_buffer(bytes);
        for (size_t next = 0; cold.size() - next > cache.transient; next += cache.transient) {
            shifter_native::slots::ExpertFlags load(locations.size());
            std::vector<int> at(locations.begin(), locations.end());
            for (unsigned i = 0; i < cache.transient; ++i) {
                at[cold[next + i]] = cache.stage(i, cold[next + i]);
                load[cold[next + i]] = true;
            }
            copy_experts(cache, load, std::span<const int>(at), true);
            std::vector<Region> copies;
            for (size_t route = 0; route < selected.size(); ++route) {
                const int slot = done >> route & 1 ? -1 : at[selected[route]];
                slots[route] = slot < 0 ? UINT32_MAX : uint32_t(slot);
                if (slot < 0) continue;
                done |= uint64_t(1) << route;
                copies.push_back({route * row_bytes, route * row_bytes, row_bytes});
            }
            if (!device_.recording) device_.begin();
            device_.order();
            record();
            device_.order();
            device_.commands->copy(kept->handle, rows.handle, copies.data(), uint32_t(copies.size()));
            device_.submit();                   // the next part writes the same staging slots and route map
            ++expert_window_parts_;
        }
        return kept;
    }

    // Put the rows of the earlier parts back beside those of the last one.
    void join_parts(const Buffer& kept, const Buffer& rows, uint64_t done, uint64_t row_bytes) {
        std::vector<Region> copies;
        for (; done; done &= done - 1) {
            const uint64_t at = uint64_t(std::countr_zero(done)) * row_bytes;
            copies.push_back({at, at, row_bytes});
        }
        device_.order();
        device_.commands->copy(rows.handle, kept.handle, copies.data(), uint32_t(copies.size()));
        device_.order();
    }
    uint64_t expert_window_parts_ = 0;

    void prepare_slot_visit(ExpertSlotCache& cache, size_t key, unsigned expert_count) {
        if (residency_.configured()) {
            if (!residency_.filled()) begin_residency();
            if (!cache.epoch) install_residents(cache);
            return;
        }
        if (!cache.epoch && cache.transient) {
            if (auto sample = prompt_routes_.extract(key); !sample.empty()) {
                const auto& prompt = sample.mapped();
                std::vector<unsigned> freq(expert_count);
                for (unsigned i = 0; i < prompt.count; ++i) {
                    const auto id = static_cast<const uint32_t*>(prompt.ids->mapped)[i];
                    if (id < expert_count) ++freq[id];
                }
                std::vector<uint32_t> seed;
                for (unsigned i = 0; i < expert_count; ++i) if (freq[i]) seed.push_back(i);
                std::stable_sort(seed.begin(), seed.end(), [&](auto i, auto j){ return shifter_native::expert_policy::precedes(freq.data(),i,j); });
                seed.resize(std::min(seed.size(), cache.directory.owners.size()));
                promote_experts(cache, seed);
            }
        }
    }

    void promote_experts(ExpertSlotCache& cache, std::span<const uint32_t> routes) {
        const auto size = cache.forward.size();
        auto next = cache.forward;
        auto owners = cache.directory.owners;
        shifter_native::slots::ExpertFlags needed(size), misses(size);
        for (const auto route : routes) {
            if (route >= size) throw std::invalid_argument("invalid expert route");
            needed[route] = true;
        }
        const auto assignment = shifter_native::slots::assign_slots(
            cache.directory, cache.forward, next, owners, needed, misses, owners.size(), cache.epoch);
        if (!assignment.misses) return;
        copy_experts(cache, misses, next, false);
        cache.forward = std::move(next);
        cache.directory.owners = std::move(owners);
    }

    // ---- The RAM-limited expert store ---------------------------------------------------------------------------------
    // Expert banks of the host layers have no slab. RAM holds a pool of blocks (one expert of any layer each) that the
    // placement policy fills (plan_ram); every other expert is read from the model file. Decisions:
    // recipes/shared/native/common/expert_tier.h; mechanics: expert_store_glue.h.
    static constexpr size_t kUnplaced = SIZE_MAX;
    using StoreGlue = ExpertStoreGlue;
    using FileCopy = StoreGlue::FileCopy;
    StoreGlue store_;

    [[nodiscard]] bool limited() const { return store_.limited(); }

    std::vector<Region> copy_regions_;     // one per expert of a layer, reused by every visit

    void copy_experts(ExpertSlotCache& cache, std::span<const bool> misses, std::span<const int> next, bool stage) {
        const auto size = cache.forward.size();
        if (!device_.recording) device_.begin();        // an earlier part of the window was submitted
        device_.order();
        if (limited()) {
            const auto bytes = store_.copy_misses(cache, misses, next);
            expert_cache_upload_bytes_ += bytes;
            if (stage) expert_stage_bytes_ += bytes;
            if (!device_.recording) device_.begin();
            device_.order();
            return;
        }
        for (const auto& [index, bank] : cache.planes) {
            const auto [slab, source, bytes] = binding_.at(index);
            const auto stride = bytes / size;
            copy_regions_.resize(size);
            auto& copies = copy_regions_;
            uint32_t count = 0;
            for (size_t expert = 0; expert < size; ++expert) {
                if (misses[expert] && next[expert] >= 0)
                    copies[count++] = {source + expert * stride, uint64_t(next[expert]) * stride, stride};
            }
            if (count) device_.commands->copy(bank->handle, buffers_[slab]->handle, copies.data(), count);
            expert_cache_upload_bytes_ += count * stride;
            if (stage) expert_stage_bytes_ += count * stride;
        }
        // The GPU reads the new slots only after these copies on the same queue.
        device_.order();
    }
