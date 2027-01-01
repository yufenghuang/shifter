    std::unique_ptr<KernelSet> bank_gather_;
    std::unique_ptr<KernelSet> bank_pair_gather_;
    std::unique_ptr<KernelSet> bank_selected_gather_;
    bool checked_bank_pair_{};
    struct SelectedPrefillSample {
        ScratchPool::Lease counts;
        std::array<uint32_t, 8> misses{};
        std::array<uint32_t, 8> staged{};
        std::array<uint32_t, 8> predicted{};
        uint64_t bytes_per_expert{};
        int layer{};
    };
    std::vector<SelectedPrefillSample> selected_prefill_samples_;
    bool sample_selected_prefill_{};
    using PrefillMask = std::array<uint32_t, 8>;
    std::map<int, PrefillMask> prefill_history_;
    std::vector<std::pair<int, ScratchPool::Lease>> prefill_history_samples_;
    std::optional<PrefillMask> staged_prediction_;
    std::unique_ptr<Buffer> stage_band_rows_;   // a prefill band's residual rows on the device (staged execution)
    int staged_band_layer_ = -1;
    int staged_band_end_ = -1;
    std::array<PrefillMask, 2> staged_band_valid_{};
    std::array<PrefillMask, 2> staged_band_predicted_{};
    std::array<uint64_t, 2> staged_band_ready_{};

    static bool prefill_contains(const PrefillMask& mask, unsigned expert) {
        return mask[expert / 32] & (1u << (expert % 32));
    }

    void capture_prefill_history(int layer, View counts) {
        auto sample = operand_buffer(counts.range, true);
        device_.order();
        const Region region{counts.offset, 0, counts.range};
        device_.commands->copy(sample->handle, counts.base, &region, 1);
        device_.order();
        prefill_history_samples_.emplace_back(layer, std::move(sample));
    }

    static constexpr uint32_t mapped_prefill_weights = 0x40000000u;
    static constexpr uint32_t resident_prefill_weights = 0x80000000u;

    bool direct_prefill_enabled(bool default_enabled) const {
        return default_enabled;
    }

    bool host_placed(size_t tensor) const {
        const auto slab = binding_.at(tensor)[0];
        return slab == kUnplaced || buffers_.at(slab)->mapped != nullptr;
    }

    struct SplitPrefillBank {
        const StagedWeights* resident{};
        std::vector<expert_prefill::Place> plan;
        std::vector<uint32_t> directory;
        unsigned misses{};
        explicit operator bool() const { return resident != nullptr; }
    };

    // The grouped GEMM can bind published slots and a compact miss bank
    // separately. Other readers keep the contiguous-bank adapter.
    SplitPrefillBank split_prefill_bank(const std::array<PackedOperand, 3>& routed, bool use_fast) {
        if (!use_fast || !limited() || !device_.batching) return {};
        const auto found = expert_slot_caches_.find(routed[0].weights);
        if (found == expert_slot_caches_.end()) return {};
        const auto& cache = found->second;
        for (const auto& operand : routed)
            for (const auto tensor : {operand.weights, operand.scales})
                if (binding_.at(tensor)[0] != kUnplaced || !cache.planes.contains(tensor)) return {};

        auto plan = store_.prefill_places(store_.layer_of(cache.key), &cache);
        std::vector<expert_prefill::ReaderPlace> readers(plan.size());
        const auto misses = expert_prefill::compact_misses(plan, readers);
        if (!misses || misses == plan.size()) return {};
        std::vector<uint32_t> directory;
        directory.reserve(readers.size());
        for (const auto [index, resident] : readers)
            directory.push_back(index | (resident ? resident_prefill_weights : 0u));
        return {&cache.planes, std::move(plan), std::move(directory), misses};
    }

    // ---- Prefill banks filled on the upload lane (upload_lane.h) ----------------------------------------------
    // While layer L computes, the second queue copies layer L+1's planned misses from RAM blocks (and, for the
    // contiguous reader, its published slots) into one of two persistent banks. The plan is the shared layer
    // plan, so placement and transfer accounting stay in prefill_offload.h; only queues and banks live here.
    // Banks rotate by visit; with N banks a layer's upload is issued N-1 layers ahead of its reads.
    static constexpr unsigned kUploadBanks = 2;
    std::array<std::map<unsigned, std::unique_ptr<Buffer>>, kUploadBanks> upload_banks_;
    std::map<size_t, View> staged_views_;
    // Slot placement (D59): a layer's misses take a run of slots in one bank, and its copy waits only for the last compute
    // that read an overlapping run. Small layers pack into one bank, so the first large layers upload into the other one
    // while the small layers compute, instead of waiting for strict bank alternation (which leaves the lane idle there).
    struct Placement { unsigned bank{}, start{}; uint64_t wait{}; };   // wait: compute timeline value (0: none)
    struct BankRun { uint64_t visit{}; std::map<unsigned, std::pair<uint64_t, uint64_t>> bytes; };   // per plane
    std::array<std::vector<BankRun>, kUploadBanks> bank_runs_;
    uint64_t pass_visit_{};   // visit of layer 0 of the current pass: readers before it count as finished when placing
    struct AheadUpload {
        uint64_t visit{}, value{};
        int layer = -1;
        bool compact{};
        Placement place{};
        std::optional<PrefillMask> prediction;
    };
    std::map<uint64_t, AheadUpload> ahead_uploads_;
    uint64_t upload_visit_{};

    static bool slot_placement() {
        return true;
    }

    // The pass ring (D60): with slot placement, bank 0 becomes one ring per plane allocated when a pass starts, as large as
    // the device budget allows beyond a margin for what the pass itself adds (up to the pass's own misses), and freed when
    // the batch ends (release_pass_bank). Two persistent banks of 151 slots keep the lane idle while the small early layers
    // compute (each large layer needs ~100-135 contiguous slots, so it waits for the compute two layers back); a ring of ~480
    // lets the lane run three large layers ahead. Between passes the memory goes back to the budget (decode's reserves).
    static bool pass_bank() {
        return slot_placement();
    }
    bool pass_bank_live_ = false;
    // The block ring (D61, the SYCL engine): one buffer whose slots are whole RAM blocks (an expert's planes together, as the
    // host store keeps them), so each missed expert is one copy instead of one per plane: the copy engine pays ~3-4 us per copy
    // (Level Zero), ~6,300 copies of ~0.5 MB a pass ran at 9.3 GB/s against 10.1 for 1.6 MB ones. The routed kernels address
    // experts by the slot pitch (the bank dispatch's mapped_rows); only the sg16 kernels do, so the caller opts in per pass.
    static bool block_ring() {
        return pass_bank();
    }
    std::unique_ptr<Buffer> block_ring_;
    uint64_t block_pitch_ = 0;   // bytes between block-ring slots; 0: per-plane buffers
    const Buffer* bank_buffer(unsigned bank, unsigned plane) const {
        if (block_pitch_) return bank == 0 ? block_ring_.get() : nullptr;
        const auto found = upload_banks_[bank].find(plane);
        return found == upload_banks_[bank].end() ? nullptr : found->second.get();
    }
    // Where a plane's rows start inside a slot: at its offset in the RAM block in the block ring, else at the slot.
    uint64_t plane_base(int layer, unsigned plane) const {
        return block_pitch_ ? store_.pool().plane(layer, int(plane)).offset : 0;
    }
    uint64_t block_span(int layer) const {
        uint64_t span = 0;
        for (int p = 0; p < store_.pool().planes(layer); ++p)
            span = std::max(span, store_.pool().plane(layer, p).offset + store_.pool().plane(layer, p).stride);
        return span;
    }
    // The bank dispatch's expert stride (Projection::mapped_rows) while this layer's routed planes are block-ring views.
    uint32_t prefill_bank_expert_stride() const { return block_pitch_ && !staged_views_.empty() ? uint32_t(block_pitch_) : 0u; }
    std::map<unsigned, uint64_t> ring_pitch_;   // plane -> bytes between ring slots (the largest stride, aligned)
    struct RingStart { unsigned start{}, rows{}; };
    std::vector<RingStart> ring_plan_;              // per layer: where its upload goes in the ring (rows 0: none)

    // The ring plan: uploads in layer order, each at the slot after the previous one, wrapping to slot 0 when it does not
    // fit; the first one starts where a model of the pass (lane rate, compute per layer) finishes it soonest. Starting the
    // small early layers at the top of the ring makes the wrap land on the slots read first, so the large layers upload
    // while the small ones compute (2 x 151 banks: 522 ms, ring 482 from slot 0: 500, from the top: modelled 468).
    void plan_pass_ring(const std::vector<unsigned>& rows, unsigned slots, uint64_t per_slot, uint32_t tokens) {
        constexpr double gbps = 9.4;         // the lane's copy rate
        constexpr double layer_ms = 7.7;   // one layer's compute at 1,024 tokens
        const double compute = layer_ms * double(tokens) / 1024.0, pre = 0.6 * compute, moe = 0.4 * compute;
        const double slot_ms = double(per_slot) / (gbps * 1e6);
        const auto model = [&](unsigned offset, std::vector<RingStart>* plan) {
            struct Run { unsigned from, to; size_t layer; };
            std::vector<Run> runs;
            std::vector<double> done(rows.size(), 0.0);
            double lane = 0, previous = 0;
            unsigned cursor = offset;
            for (size_t k = 0; k < rows.size(); ++k) {
                const unsigned n = rows[k];
                double uploaded = 0;
                if (n) {
                    const unsigned start = cursor + n <= slots ? cursor : 0;
                    double free = 0;
                    std::erase_if(runs, [&](const Run& run) {
                        if (run.from >= start + n || start >= run.to) return false;
                        free = std::max(free, done[run.layer]);
                        return true;
                    });
                    runs.push_back({start, start + n, k});
                    cursor = start + n;
                    uploaded = lane = std::max(free, lane) + n * slot_ms + 0.3;
                    if (plan) (*plan)[k] = {start, n};
                }
                previous = done[k] = std::max(previous + pre, uploaded) + moe;
            }
            return previous;
        };
        unsigned best = 0;
        double best_ms = model(0, nullptr);
        unsigned prefix = 0;
        for (const auto n : rows) {
            prefix += n;
            if (prefix > slots) break;
            if (const double ms = model(slots - prefix, nullptr); ms < best_ms - 0.05) {
                best = slots - prefix;
                best_ms = ms;
            }
        }
        ring_plan_.assign(rows.size(), {});
        model(best, &ring_plan_);
    }

    // Rows a layer's upload takes: its misses when some experts are resident (compact), all experts when none is, else 0.
    template<class Cache>
    unsigned pass_rows(int layer, const Cache& cache) const {
        unsigned misses = 0;
        const auto plan = store_.prefill_places(layer, &cache);
        for (const auto& place : plan) misses += place.source != expert_prefill::Source::device;
        return misses == 0 ? 0u : misses < plan.size() ? misses : unsigned(plan.size());
    }

    // Allocate this pass's ring. False (persistent banks serve the pass) when the budget cannot hold the largest layer.
    bool allocate_pass_bank(uint32_t tokens, bool blocks) {
        if (pass_bank_live_ || !device_.buffer_budget) return pass_bank_live_;
        unsigned most = 0;
        uint64_t total = 0;
        std::map<unsigned, uint64_t> strides;   // plane -> largest per-expert bytes over the layers
        std::vector<unsigned> layer_rows(store_.keys.size(), 0);
        for (size_t layer = 0; layer < store_.keys.size(); ++layer) {
            const auto found = expert_slot_caches_.find(store_.keys[layer]);
            if (found == expert_slot_caches_.end()) continue;
            const auto rows = layer_rows[layer] = pass_rows(int(layer), found->second);
            most = std::max(most, rows);
            total += rows;
            for (const auto& [tensor, resident] : found->second.planes) {
                const auto plane = unsigned(store_.plane_of(tensor).plane);
                strides[plane] = std::max(strides[plane], store_.pool().plane(int(layer), plane).stride);
            }
        }
        if (!most || strides.empty()) return false;
        // What the general pass itself takes while the ring is held stays free: its scratch and the index rows, without the activation rows, which
        // exist by now. Measured from an empty pool at 24 to 8,192 tokens: 70 MiB for the shortest, 2,530 MiB for the longest. Idle scratch
        // serves the pass or gives way to it, so only the difference is kept.
        constexpr uint64_t pass_base = uint64_t(80) << 20, pass_token = uint64_t(316) << 10;
        const uint64_t pass = pass_base + uint64_t(tokens) * pass_token, idle = device_.scratch ? device_.scratch->device_bytes() : 0;
        const uint64_t margin = std::max(pass - std::min(pass, idle), uint64_t(16) << 20);
        // The persistent banks (a pass that could not take a ring) give their memory to the ring.
        uint64_t held = 0;
        for (const auto& bank : upload_banks_)
            for (const auto& [plane, buffer] : bank) held += buffer ? buffer->capacity : 0;
        const auto& budget = *device_.buffer_budget;
        const uint64_t free = device_.accounts().room(device_.regions.workspace.id()) + held;
        const uint64_t room = free > margin ? free - margin : 0;
        const auto alignment = std::max<uint64_t>(16, operand_alignment);
        for (auto& [plane, stride] : strides) stride = (stride + alignment - 1) / alignment * alignment;   // the slot pitch
        uint64_t per_slot = 0;
        for (const auto& [plane, pitch] : strides) per_slot += pitch;
        uint64_t pitch_blocks = 0;   // block ring: the largest expert's planes, as laid out in its RAM block
        if (blocks) {
            for (size_t layer = 0; layer < store_.keys.size(); ++layer)
                if (layer_rows[layer]) pitch_blocks = std::max(pitch_blocks, block_span(int(layer)));
            pitch_blocks = (pitch_blocks + alignment - 1) / alignment * alignment;
            if (pitch_blocks) per_slot = pitch_blocks;
        }
        uint64_t slots = std::min<uint64_t>(total, (room > per_slot ? room - per_slot : 0) / per_slot);   // one slot of slack
        if (slots < most) return false;
        if (held) device_.submit();   // nothing may still read the persistent banks
        for (auto& bank : upload_banks_) bank.clear();
        for (auto& runs : bank_runs_) runs.clear();
        try {
            if (pitch_blocks) {
                block_ring_ = std::make_unique<Buffer>(device_, uint64_t(slots) * pitch_blocks, Place::card);
                block_pitch_ = pitch_blocks;
            } else {
                for (const auto& [plane, pitch] : strides) {
                    auto buffer = std::make_unique<Buffer>(device_, std::max<uint64_t>(16, uint64_t(slots) * pitch), Place::card);
                    upload_banks_[0][plane] = std::move(buffer);
                }
            }
        } catch (const std::exception& error) {
            upload_banks_[0].clear();
            block_ring_.reset();
            block_pitch_ = 0;
            return false;
        }
        pass_bank_live_ = true;
        pass_bank_live_at_ = budget.live;
        ring_pitch_ = strides;
        plan_pass_ring(layer_rows, unsigned(slots), per_slot, tokens);
        return true;
    }
    uint64_t pass_bank_live_at_ = 0;   // budget.live right after the ring was allocated (trace: what the pass adds)

    // After Device::end_batch (every submission waited for, the lane drained): give the pass's bank memory back.
    void release_pass_bank() {
        if (!pass_bank()) return;
        bool any = bool(block_ring_);
        for (const auto& bank : upload_banks_) any |= !bank.empty();
        if (!any) return;
        for (auto& bank : upload_banks_) bank.clear();
        for (auto& runs : bank_runs_) runs.clear();
        ahead_uploads_.clear();
        ring_pitch_.clear();
        ring_plan_.clear();
        block_ring_.reset();
        block_pitch_ = 0;
        pass_bank_live_ = false;
    }

    // A plane of a bank: its index, the bytes of one expert in this layer, and the bytes between slots (the stride itself,
    // except in the pass ring, whose slots are as large as the largest layer's so one plan in slots fits every layer).
    struct BankPlane { unsigned plane; uint64_t stride, pitch; };
    uint64_t slot_pitch(int layer, unsigned plane) const {
        if (block_pitch_) return block_pitch_;
        if (pass_bank_live_)
            if (const auto found = ring_pitch_.find(plane); found != ring_pitch_.end()) return found->second;
        return store_.pool().plane(layer, plane).stride;
    }
    template<class Cache>
    std::vector<BankPlane> bank_planes(int layer, const Cache& cache) const {
        if (block_pitch_) return {{0u, block_pitch_, block_pitch_}};   // one buffer: a slot holds every plane
        std::vector<BankPlane> planes;
        for (const auto& [tensor, resident] : cache.planes) {
            const auto plane = unsigned(store_.plane_of(tensor).plane);
            planes.push_back({plane, store_.pool().plane(layer, plane).stride, slot_pitch(layer, plane)});
        }
        return planes;
    }

    // The last compute value that read any plane of the rows [start, start + rows) in `bank` (0: none), plus one.
    uint64_t bank_wait(unsigned bank, unsigned start, unsigned rows, const std::vector<BankPlane>& planes) const {
        uint64_t wait = 0;
        for (const auto& run : bank_runs_[bank])
            for (const auto& [plane, stride, pitch] : planes) {
                const auto found = run.bytes.find(plane);
                if (found == run.bytes.end()) continue;
                const auto from = uint64_t(start) * pitch, to = from + uint64_t(rows) * stride;
                if (from < found->second.second && found->second.first < to) {
                    wait = std::max(wait, run.visit + 1);
                    break;
                }
            }
        return wait;
    }

    // Where `layer`'s `rows` misses go. With slot placement: the run whose overlapping readers finish first, then the
    // tightest fit (small layers pack into one bank). Otherwise bank (visit % N) from slot 0, as the banks alternate.
    template<class Cache>
    Placement place_upload(int layer, unsigned rows, const Cache& cache, uint64_t visit) const {
        const auto planes = bank_planes(layer, cache);
        const unsigned alternate = pass_bank_live_ ? 0u : unsigned(visit % kUploadBanks);
        Placement chosen{alternate, 0, std::max<uint64_t>(visit >= kUploadBanks ? visit - kUploadBanks + 1 : 0,
                                                          bank_wait(alternate, 0, rows, planes))};
        if (!slot_placement()) return chosen;
        // The pass ring's plan (allocate_pass_bank) for this layer, when the rows are the ones it planned for.
        if (pass_bank_live_ && size_t(layer) < ring_plan_.size() && ring_plan_[size_t(layer)].rows == rows)
            return {0, ring_plan_[size_t(layer)].start, bank_wait(0, ring_plan_[size_t(layer)].start, rows, planes)};
        const auto alignment = std::max<uint64_t>(16, operand_alignment);
        bool found = false;
        uint64_t best_score = 0;
        uint64_t best_spare = 0;
        for (unsigned bank = 0; bank < kUploadBanks; ++bank) {
            std::vector<unsigned> starts{0};
            for (const auto& run : bank_runs_[bank]) {
                unsigned start = 0;
                for (const auto& [plane, stride, pitch] : planes)
                    if (const auto found_plane = run.bytes.find(plane); found_plane != run.bytes.end())
                        start = std::max(start, unsigned((found_plane->second.second + pitch - 1) / pitch));
                starts.push_back(start);
            }
            for (const auto start : starts) {
                bool fits = true;
                uint64_t spare = ~uint64_t(0);
                for (const auto& [plane, stride, pitch] : planes) {
                    const auto* buffer = bank_buffer(bank, plane);
                    const auto end = uint64_t(start) * pitch + uint64_t(rows) * stride;
                    if (!buffer || end > buffer->capacity || uint64_t(start) * pitch % alignment) {
                        fits = false;
                        break;
                    }
                    spare = std::min(spare, (buffer->capacity - end) / pitch);
                }
                if (!fits) continue;
                const auto wait = bank_wait(bank, start, rows, planes);
                const auto score = std::max(wait, pass_visit_);   // readers of an earlier pass: about done
                if (!found || score < best_score || (score == best_score && spare < best_spare)) {
                    found = true;
                    chosen = {bank, start, wait};
                    best_score = score;
                    best_spare = spare;
                }
            }
        }
        return chosen;
    }

    template<class Cache>
    void record_run(const Placement& place, int layer, unsigned rows, const Cache& cache, uint64_t visit) {
        BankRun run{visit, {}};
        for (const auto& [plane, stride, pitch] : bank_planes(layer, cache))
            run.bytes[plane] = {uint64_t(place.start) * pitch, uint64_t(place.start) * pitch + uint64_t(rows) * stride};
        auto& runs = bank_runs_[place.bank];
        // A run this one covers in every plane has no reader left to wait for.
        std::erase_if(runs, [&](const BankRun& old) {
            return std::all_of(old.bytes.begin(), old.bytes.end(), [&](const auto& entry) {
                const auto found = run.bytes.find(entry.first);
                return found != run.bytes.end() && found->second.first <= entry.second.first &&
                       entry.second.second <= found->second.second;
            });
        });
        runs.push_back(std::move(run));
    }

    struct UploadScope {
        std::map<size_t, View>* views{};
        std::optional<PrefillMask>* prediction{};
        explicit operator bool() const { return views != nullptr; }
        UploadScope() = default;
        explicit UploadScope(std::map<size_t, View>* v, std::optional<PrefillMask>* p)
            : views(v), prediction(p) {}
        UploadScope(UploadScope&& other) noexcept
            : views(std::exchange(other.views, nullptr)), prediction(std::exchange(other.prediction, nullptr)) {}
        UploadScope& operator=(UploadScope&&) = delete;
        ~UploadScope() {
            if (views) views->clear();
            if (prediction) prediction->reset();
        }
    };

    // A pre-issued upload the reads no longer follow: its copies still complete on the lane (they waited only for
    // recorded compute), but no compute reads them, so their runs must not hold later placements back.
    void discard_ahead_uploads(uint64_t last_used) {
        ahead_uploads_.clear();
        for (auto& runs : bank_runs_)
            std::erase_if(runs, [&](const BankRun& run) { return run.visit > last_used; });
    }

    template<class Cache>
    static bool any_file(const std::vector<expert_prefill::Place>& plan) {
        return std::any_of(plan.begin(), plan.end(),
                           [](const auto& place) { return place.source == expert_prefill::Source::file; });
    }

    static unsigned upload_rows(const std::vector<expert_prefill::Place>& plan, bool compact) {
        unsigned misses = 0;
        for (const auto& place : plan) misses += place.source != expert_prefill::Source::device;
        return compact ? misses : unsigned(plan.size());
    }

    // Size the banks before a placement looks at them, except `keep` (it holds the current layer's upload). A grown bank
    // has no runs left. False: growing would lose an upload that was already issued.
    template<class Cache>
    bool prepare_upload_banks(int layer, const std::vector<expert_prefill::Place>& plan, bool compact, const Cache& cache,
                              std::optional<unsigned> keep = {}) {
        if (pass_bank_live_) return true;   // sized for the whole pass
        const auto experts = plan.size();
        const auto rows = upload_rows(plan, compact);
        // Size each plane once for the layer with the most misses (plus an eighth): growing a bank drains every
        // queue and frees the scratch the file-fed prefill left cached, so it must stay rare.
        bool grow = false;
        const auto too_small = [&](unsigned index, unsigned plane, unsigned count) {
            const auto found = upload_banks_[index].find(plane);
            return found == upload_banks_[index].end() || !found->second ||
                   found->second->capacity < std::max<uint64_t>(16, uint64_t(count) * store_.pool().plane(layer, plane).stride);
        };
        for (unsigned index = 0; index < kUploadBanks; ++index)
            for (const auto& [tensor, resident] : cache.planes)
                grow |= index != keep && too_small(index, unsigned(store_.plane_of(tensor).plane), rows);
        // Growing frees a bank that a later layer's upload may already have filled.
        if (grow && keep && !ahead_uploads_.empty()) return false;
        if (grow) {
            unsigned most = rows;
            if (compact)
                for (size_t other = 0; other < store_.keys.size(); ++other) {
                    const auto found = expert_slot_caches_.find(store_.keys[other]);
                    if (found == expert_slot_caches_.end()) continue;
                    unsigned count = 0;
                    for (const auto& place : store_.prefill_places(int(other), &found->second))
                        count += place.source != expert_prefill::Source::device;
                    most = std::max(most, count);
                }
            most = std::min<unsigned>(unsigned(experts), most + most / 8);
            // A recorded read is ordered by the compute queue, while an
            // unconsumed read-ahead upload is ordered by the upload queue.
            free_idle_scratch(device_);
            // Growing for the read-ahead must preserve the bank that already holds the current layer's upload.
            for (unsigned index = 0; index < kUploadBanks; ++index) {
                if (index == keep) continue;
                bool grown = false;
                for (const auto& [tensor, resident] : cache.planes) {
                    const auto plane = unsigned(store_.plane_of(tensor).plane);
                    if (!too_small(index, plane, most)) continue;
                    auto& buffer = upload_banks_[index][plane];
                    buffer.reset();
                    buffer = std::make_unique<Buffer>(device_, std::max<uint64_t>(16, uint64_t(most) * store_.pool().plane(layer, plane).stride), Place::card);
                    grown = true;
                }
                if (grown) bank_runs_[index].clear();
            }
        }
        return true;
    }

    // Record and submit the copies that fill `place` for `layer`. Returns the upload timeline value.
    template<class Cache>
    uint64_t issue_prefill_upload(int layer, const std::vector<expert_prefill::Place>& plan, bool compact,
                                  const Cache& cache, uint64_t visit,
                                  const Placement& place, const std::optional<PrefillMask>& prediction = {}) {
        auto& bank = upload_banks_[place.bank];
        const auto experts = plan.size();
        auto commands = device_.upload.begin();
        (void)bank;
        std::map<std::pair<std::byte*, std::byte*>, std::vector<Region>> copies;
        const auto add = [&](std::byte* source, std::byte* target, uint64_t from, uint64_t to, uint64_t bytes) {
            auto& regions = copies[{source, target}];
            if (!regions.empty() && regions.back().from + regions.back().bytes == from &&
                regions.back().to + regions.back().bytes == to)
                regions.back().bytes += bytes;
            else
                regions.push_back({from, to, bytes});
        };
        if (block_pitch_) {
            // One copy per missed expert: its whole RAM block (every plane at its block offset) into one ring slot.
            const auto span = block_span(layer);
            const auto plane = store_.plane_of(cache.planes.begin()->first).plane;
            const auto plane_offset = store_.pool().plane(layer, plane).offset;
            unsigned miss = 0;
            for (size_t expert = 0; expert < experts; ++expert) {
                if (plan[expert].source == expert_prefill::Source::device) {
                    if (compact) continue;
                    throw std::logic_error("block ring: a resident expert in a full bank");
                }
                const auto at = store_.pool().location(layer, plane, int(expert));
                if (at.chunk == size_t(-1)) throw std::logic_error("prefill upload of an expert that is not in RAM");
                add(store_.chunks[at.chunk]->handle, block_ring_->handle, at.offset - plane_offset,
                    uint64_t(place.start + (compact ? miss++ : unsigned(expert))) * block_pitch_, span);
                store_.prefill_ram_bytes += span;
            }
        }
        for (const auto& [tensor, resident] : cache.planes) {
            if (block_pitch_) break;
            const auto [owner, plane] = store_.plane_of(tensor);
            const auto stride = store_.pool().plane(layer, plane).stride;
            const auto base = uint64_t(place.start) * slot_pitch(layer, unsigned(plane));
            const auto target = bank.at(unsigned(plane))->handle;
            unsigned miss = 0;
            for (size_t expert = 0; expert < experts; ++expert) {
                const auto [source, index] = plan[expert];
                if (source == expert_prefill::Source::device) {
                    if (compact) continue;
                    add(resident->handle, target, uint64_t(index) * stride, base + uint64_t(expert) * stride, stride);
                    store_.prefill_slot_bytes += stride;
                    continue;
                }
                const auto dst = compact ? miss++ : unsigned(expert);
                if (prediction && !prefill_contains(*prediction, unsigned(expert))) continue;
                const auto at = store_.pool().location(layer, plane, int(expert));
                if (at.chunk == size_t(-1)) throw std::logic_error("prefill upload of an expert that is not in RAM");
                add(store_.chunks[at.chunk]->handle, target, at.offset,
                    base + uint64_t(dst) * stride, stride);
                store_.prefill_ram_bytes += stride;
            }
        }
        for (const auto& [buffers, regions] : copies) {
            commands->copy(buffers.second, buffers.first, regions.data(), uint32_t(regions.size()));
            store_.prefill_copy_regions += regions.size();
        }
        // The slots were last read by the compute that signals place.wait (see place_upload).
        return device_.upload.submit(place.wait);
    }

    // Place, record and issue one layer's upload.
    template<class Cache>
    std::pair<uint64_t, Placement> start_prefill_upload(int layer, const std::vector<expert_prefill::Place>& plan, bool compact,
                                                        const Cache& cache, uint64_t visit,
                                                        const std::optional<PrefillMask>& prediction = {}) {
        prepare_upload_banks(layer, plan, compact, cache);
        const auto rows = upload_rows(plan, compact);
        const auto place = place_upload(layer, rows, cache, visit);
        record_run(place, layer, rows, cache, visit);
        return {issue_prefill_upload(layer, plan, compact, cache, visit, place, prediction), place};
    }

    // Bind this layer's routed planes to an upload bank and order the compute queue behind its copy.
    // `blocks`: the routed kernels that read this pass's bank take an expert stride (the block ring is allowed).
    UploadScope upload_prefill_bank(const std::array<PackedOperand, 3>& routed, const SplitPrefillBank& split,
                                    uint32_t tokens, bool predict = false, bool blocks = false) {
        if (tokens <= 8 || !device_.upload.enabled() || !limited() || !device_.batching)
            return {};
        const auto found = expert_slot_caches_.find(routed[0].weights);
        if (found == expert_slot_caches_.end()) return {};
        const auto& cache = found->second;
        for (const auto& operand : routed)
            for (const auto tensor : {operand.weights, operand.scales})
                if (binding_.at(tensor)[0] != kUnplaced || !cache.planes.contains(tensor)) return {};
        const int layer = store_.layer_of(cache.key);
        const bool compact = bool(split);
        const auto plan = compact ? split.plan : store_.prefill_places(layer, &cache);
        if (any_file<decltype(cache)>(plan)) return {};
        // The lane reads only RAM blocks: a contiguous bank would copy exclusive slot buffers on its queue.
        if (!compact && std::any_of(plan.begin(), plan.end(),
                                    [](const auto& place) { return place.source == expert_prefill::Source::device; }))
            return {};
        const auto prediction_for = [&](int key) -> std::optional<PrefillMask> {
            if (!predict) return {};
            if (auto found = prefill_history_.find(key); found != prefill_history_.end()) return found->second;
            return {};
        };
        const auto prediction = prediction_for(layer);
        // The selected gather fills the bank at the plane's stride, not at the pass ring's slot pitch.
        if (predict && (!compact || !prediction || !store_.gather_ok || pass_bank())) return {};
        const auto visit = ++upload_visit_;
        if (layer == 0) {
            // Runs from before the previous pass: the lane is in order, so the previous pass's later uploads already
            // waited for every compute that read them.
            for (auto& runs : bank_runs_)
                std::erase_if(runs, [&](const BankRun& run) { return run.visit < pass_visit_; });
            pass_visit_ = visit;
            if (pass_bank()) allocate_pass_bank(tokens, blocks && block_ring());
        }
        uint64_t ready = 0;
        Placement place{};
        const auto ahead = ahead_uploads_.find(visit);
        if (ahead != ahead_uploads_.end() && ahead->second.layer == layer && ahead->second.compact == compact) {
            ready = ahead->second.value;
            place = ahead->second.place;
            staged_prediction_ = ahead->second.prediction;
        } else {
            if (ahead != ahead_uploads_.end()) discard_ahead_uploads(visit - 1);
            std::tie(ready, place) = start_prefill_upload(layer, plan, compact, cache, visit, prediction);
            staged_prediction_ = prediction;
        }
        // Every compute command submitted so far, including the reads of the layer before, completes at `visit`.
        device_.signal_compute(visit);
        device_.upload.schedule_compute(ready, 0);
        ahead_uploads_.erase(ahead_uploads_.begin(), ahead_uploads_.upper_bound(visit));
        // Issue later layers while their slots are free of reads not yet submitted (place.wait <= visit): with slot
        // placement that runs many small layers ahead; with alternating banks it is the next layer only.
        // At most two new uploads per layer: recording many at once delays the compute submission behind it.
        const unsigned lookahead = slot_placement() ? unsigned(store_.keys.size()) : kUploadBanks - 1;
        unsigned issued = 0;
        for (unsigned step = 1; step <= lookahead && issued < 2; ++step) {
            const auto next_layer = size_t(layer) + step;
            if (next_layer >= store_.keys.size() || ahead_uploads_.contains(visit + step)) continue;
            if (step > 1 && !ahead_uploads_.contains(visit + step - 1)) break;
            const auto next = expert_slot_caches_.find(store_.keys[next_layer]);
            if (next == expert_slot_caches_.end() || next->second.planes.size() != cache.planes.size()) break;
            const auto next_plan = store_.prefill_places(int(next_layer), &next->second);
            if (any_file<decltype(cache)>(next_plan)) break;
            unsigned next_misses = 0;
            for (const auto& place : next_plan) next_misses += place.source != expert_prefill::Source::device;
            const bool next_compact = compact && next_misses && next_misses < next_plan.size();
            if (!next_compact && next_misses < next_plan.size()) break;
            const auto next_prediction = prediction_for(int(next_layer));
            if (predict && (!next_compact || !next_prediction)) break;
            if (!prepare_upload_banks(int(next_layer), next_plan, next_compact, next->second, place.bank)) break;
            const auto rows = upload_rows(next_plan, next_compact);
            const auto next_place = place_upload(int(next_layer), rows, next->second, visit + step);
            if (next_place.wait > visit) break;   // its slots are still read by compute not yet recorded
            record_run(next_place, int(next_layer), rows, next->second, visit + step);
            ahead_uploads_[visit + step] = {visit + step, issue_prefill_upload(int(next_layer), next_plan, next_compact,
                                            next->second, visit + step, next_place, next_prediction), int(next_layer), next_compact,
                                            next_place, next_prediction};
            ++issued;
        }
        if (block_pitch_ && !blocks) throw std::logic_error("block ring bound for kernels without an expert stride");
        for (const auto& operand : routed)
            for (const auto tensor : {operand.weights, operand.scales}) {
                const auto plane = unsigned(store_.plane_of(tensor).plane);
                const auto* buffer = bank_buffer(place.bank, plane);
                if (!buffer) throw std::logic_error("prefill bank without the plane's buffer");
                const auto offset = uint64_t(place.start) * slot_pitch(layer, plane) + plane_base(layer, plane);
                staged_views_[tensor] = {buffer->handle, offset, std::min(buffer->capacity - offset,
                                         uint64_t(max_operand))};
            }
        return UploadScope(&staged_views_, &staged_prediction_);
    }

    void allocate_prefill_weights(const std::array<PackedOperand, 3>& routed, StagedWeights& weights) {
        for (const auto& operand : routed)
            for (const auto tensor : {operand.weights, operand.scales})
                if (host_placed(tensor) && !weights.contains(tensor)) {
                    // Use the same scratch size as cold prefill so warm
                    // prefill can reuse its bank under a tight grant.
                    const auto bytes = aligned(binding_.at(tensor)[2], 4);
                    if (bytes > max_operand)
                        throw std::invalid_argument("staged expert bank exceeds the range of an operand");
                    weights.emplace(tensor, operand_buffer(bytes));
                }
        staged_weights_ = &weights;
    }

    View resident_prefill_plane(const SplitPrefillBank& split, size_t tensor) {
        const auto& buffer = split.resident->at(tensor);
        return {buffer->handle, 0, std::min(buffer->capacity,
            uint64_t(max_operand))};
    }

    template<class Cache>
    std::optional<unsigned> gather_prefill_bank(const Cache& cache, const StagedWeights& weights,
                                 int layer, std::span<const expert_prefill::Place> plan, unsigned misses,
                                 View counts = {}) {
        if (!limited() || !device_.batching || plan.empty()) return std::nullopt;
        const auto experts = plan.size();
        for (const auto& [tensor, target] : weights)
            if (binding_.at(tensor)[0] != kUnplaced || binding_.at(tensor)[2] % (experts * 16)) return std::nullopt;
        const auto destinations = misses ? misses : experts;
        const bool selected = counts.base && misses && experts <= 256 && weights.size() % 2 == 0;
        const auto place_words = selected ? 256 + destinations : destinations;
        auto places = operand_buffer(place_words * sizeof(uint32_t), true);
        auto* place_data = static_cast<uint32_t*>(places->mapped);
        if (!store_.bank_gather_places(layer, plan, {place_data, destinations},
                                       misses != 0)) return std::nullopt;

        struct Bank { uint32_t stride, block_words, blocks_per_chunk; };
        struct BankPair { uint32_t stride0, stride1, block_words, blocks_per_chunk; };
        if (weights.size() >= 2 && !checked_bank_pair_) {
            const auto kernel = "expert_bank_pair";
            if (shifter_sycl::kernel_known(kernel)) {
                auto dispatch = std::make_unique<KernelSet>(device_);
                dispatch->operand_slots(1);
                dispatch->prepare = dispatch->build(kernel, "expert_bank_pair");
                bank_pair_gather_ = std::move(dispatch);
            }
            checked_bank_pair_ = true;
        }
        if (selected && !bank_selected_gather_) {
            auto dispatch = std::make_unique<KernelSet>(device_);
            dispatch->operand_slots(1);
            dispatch->prepare = dispatch->build("expert_bank_selected_pair", "expert_bank_selected_pair");
            bank_selected_gather_ = std::move(dispatch);
        }
        unsigned jobs = destinations;
        if (selected) {
            jobs = 0;
            auto* out = place_data + 256;
            unsigned destination = 0;
            for (unsigned id = 0; id < experts; ++id) {
                if (plan[id].source == expert_prefill::Source::device) continue;
                if (!staged_prediction_ || !prefill_contains(*staged_prediction_, id))
                    out[jobs++] = (destination << 8) | id;
                ++destination;
            }
        }
        if (!jobs) return 0;
        const bool paired = selected || bool(bank_pair_gather_);
        if ((!paired || weights.size() % 2 != 0) && !bank_gather_) {
            auto dispatch = std::make_unique<KernelSet>(device_);
            dispatch->operand_slots(1);
            dispatch->prepare = dispatch->build("expert_bank", "expert_bank");
            bank_gather_ = std::move(dispatch);
        }
        device_.order();
        const auto plane_views = [&](size_t tensor, const auto& target) {
            const auto& resident = cache.planes.at(tensor);
            const auto bytes = binding_.at(tensor)[2];
            // The store's regular gather supplies its first and last RAM
            // chunk at the requested plane offset.
            std::array<View, 12> chunks{};
            store_.gather_views(tensor, chunks.data(), 0);
            const auto destination = staged_prediction_ ? staged_views_.at(tensor)
                : View{target->handle, 0, bytes / experts * destinations};
            return std::array<View, 4>{{
                {resident->handle, 0, resident->capacity}, chunks[0], chunks[8],
                destination
            }};
        };
        const auto stride = [&](size_t tensor) { return uint32_t(binding_.at(tensor)[2] / (experts * 16)); };
        const View directory{places->handle, 0, place_words * sizeof(uint32_t)};
        unsigned launches = 0;
        for (auto it = weights.begin(); it != weights.end(); ++launches) {
            const auto& [tensor, target] = *it++;
            const auto views = plane_views(tensor, target);
            const auto stride0 = stride(tensor);
            const auto groups0 = (stride0 + 127) / 128;
            if (paired && it != weights.end()) {
                const auto& [other_tensor, other_target] = *it++;
                const auto other = plane_views(other_tensor, other_target);
                const auto stride1 = stride(other_tensor);
                const BankPair args{stride0, stride1, store_.block_words(), store_.per_chunk()};
                auto& gather = selected ? *bank_selected_gather_ : *bank_pair_gather_;
                if (selected)
                    gather.bind12({views[0], views[1], views[2], views[3], other[0], other[1],
                                 other[2], other[3], directory, counts});
                else
                    gather.bind({views[0], views[1], views[2], views[3], other[0], other[1],
                                 other[2], other[3], directory});
                gather.record(device_.commands, 0, gather.prepare, args,
                              groups0 + (stride1 + 127) / 128, jobs);
            } else {
                const Bank args{stride0, store_.block_words(), store_.per_chunk()};
                bank_gather_->bind({views[0], views[1], views[2], directory, views[3]});
                bank_gather_->record(device_.commands, 0, bank_gather_->prepare, args,
                                     groups0, uint32_t(destinations));
            }
        }
        compute_barrier();
        return launches;
    }

    void prepare_prefill_weights(size_t key, const StagedWeights& weights, bool wide,
                                 const SplitPrefillBank& split, View counts = {}) {
        if (weights.empty()) return;
        const auto found = expert_slot_caches_.find(key);
        const auto* cache = found != expert_slot_caches_.end() ? &found->second : nullptr;
        bool gather = wide && cache;
        // D72: the slots of a lane layer hold lanes. The bank this unsplit path stages is row-major (its kernels read it so), and only a
        // plain copy converts a slot back; the gather kernel does not. (A split pass reads the slots in place, through the twins.)
        if (gather && cache->lanes && !split) gather = false;
        const bool uses_store = std::any_of(weights.begin(), weights.end(), [&](const auto& plane) {
            return binding_.at(plane.first)[0] == kUnplaced;
        });
        const int layer = uses_store ? store_.layer_of(key) : -1;
        const auto fallback_plan = uses_store && !split ? store_.prefill_places(layer, cache)
                                                        : std::vector<expert_prefill::Place>{};
        const auto& plan = split ? split.plan : fallback_plan;
        expert_prefill::prepare_layer([&] {
            if (gather) {
                if (gather_prefill_bank(*cache, weights, layer, plan, split.misses, counts)) return;
            }
            std::vector<FileCopy> from_file;
            for (const auto& [tensor, target] : weights) {
                const auto [slab, offset, bytes] = binding_.at(tensor);
                if (slab == kUnplaced) {
                    store_.record_bank(tensor, target->handle, from_file, plan, cache, split.directory);
                } else {
                    const Region copy{offset, 0, aligned(bytes, 4)};
                    device_.commands->copy(target->handle, buffers_[slab]->handle, &copy, 1);
                }
            }
            store_.flush_file_copies(from_file);
            device_.order();
        }, [&] {
            if (wide && limited() && device_.batching) store_.prefetch_next(key, expert_slot_caches_);
        });
    }
