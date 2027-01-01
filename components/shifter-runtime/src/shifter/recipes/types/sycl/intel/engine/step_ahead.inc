    // WeightStore members shared by the AMD and Intel engines: a decode step, or a part of the LM head, recorded before its
    // token or rows are known. The host fills the deferred inputs, submits each sealed part and takes what it recorded.
    // The buffers it holds are declared at the end of each class, so that they go before the device does.
    void token_inputs_deferred(DeviceRows& residual, DeviceRows& ngrams, uint32_t streams) {
        const std::lock_guard lock(device_.execution);
        if (!tables_ || !tables_->configured()) throw std::runtime_error("token inputs are not configured");
        const uint64_t slots = tables_->slots();
        if (residual.owner != &device_ || ngrams.owner != &device_ || !streams ||
            residual.buffer->capacity < streams * embedding_width_ * sizeof(float) ||
            ngrams.buffer->capacity < slots * engram_width_ * sizeof(float))
            throw std::invalid_argument("invalid token input operands");
        const auto embedding_stride = tables_->embedding().stride, engram_stride = tables_->engram_stride();
        DeferredInputs inputs{scratch_buffer(device_, aligned(embedding_stride, 4), true), scratch_buffer(device_, 4, true),
                              scratch_buffer(device_, aligned(slots * engram_stride, 4), true),
                              scratch_buffer(device_, slots * 4, true)};
        record_token_decode(inputs.embedding_rows, inputs.embedding_gains, inputs.engram_rows,
                            inputs.engram_gains, residual, ngrams, 1, streams);
        deferred_inputs_ = std::move(inputs);
        ++device_.unfilled;
    }

    std::vector<int64_t> fill_token_inputs(int64_t token, const std::vector<int64_t>& history) {
        const std::lock_guard lock(device_.execution);
        if (!deferred_inputs_) throw std::runtime_error("no deferred token inputs are recorded");
        auto& d = *deferred_inputs_;
        const int64_t one[1] = {token};
        auto next = tables_->gather(one, history, static_cast<uint8_t*>(d.embedding_rows->mapped),
                                    static_cast<uint32_t*>(d.embedding_gains->mapped),
                                    static_cast<uint8_t*>(d.engram_rows->mapped),
                                    static_cast<uint32_t*>(d.engram_gains->mapped));
        deferred_inputs_.reset();
        --device_.unfilled;
        return next;
    }

    // Record the middle stage before the prefix finishes. The upload stays
    // mapped and unsubmitted until fill_residual supplies this step's row.
    void defer_residual(DeviceRows& rows) {
        const std::lock_guard lock(device_.execution);
        if (!device_.batching || rows.owner != &device_ || rows.bf16)
            throw std::invalid_argument("invalid deferred residual destination");
        deferred_rows_.push_back({scratch_buffer(device_, rows.buffer->capacity, true), rows.buffer->capacity});
        record_upload(rows, deferred_rows_.back().staging);
        ++device_.unfilled;
    }

    void fill_residual(std::span<const float> values) {
        const std::lock_guard lock(device_.execution);
        if (deferred_rows_.empty() || deferred_rows_.front().bytes != values.size_bytes())
            throw std::invalid_argument("invalid deferred residual upload");
        std::memcpy(deferred_rows_.front().staging->mapped, values.data(), values.size_bytes());
        deferred_rows_.pop_front();
        --device_.unfilled;
    }

    // Work recorded before its input is known. Each seal() ends one part: the host fills that part's deferred rows,
    // submits it and reads what it recorded for the host. No part waits for another GPU.
    void seal() {
        const std::lock_guard lock(device_.execution);
        device_.seal();
    }

    void submit_sealed() {
        const std::lock_guard lock(device_.execution);
        device_.wait_for(device_.submit_sealed());
    }

    // The two halves of submit_sealed(), for parts whose inputs are in place together.
    uint32_t start_sealed() {
        const std::lock_guard lock(device_.execution);
        return device_.submit_sealed();
    }

    void wait_sealed(uint32_t part) {
        const std::lock_guard lock(device_.execution);
        device_.wait_for(part);
    }

    void record_rows_read(const DeviceRows& rows) {
        const std::lock_guard lock(device_.execution);
        if (!device_.batching || rows.owner != &device_ || rows.bf16)
            throw std::invalid_argument("invalid recorded row read");
        const auto bytes = rows.buffer->capacity;
        recorded_rows_ = {scratch_buffer(device_, bytes, true), bytes};
        device_.begin();
        device_.order();
        const Region region{0, 0, bytes};
        device_.commands->copy(recorded_rows_.staging->handle, rows.buffer->handle, &region, 1);
        device_.order();
    }

    FloatOutput take_rows_read() {
        const std::lock_guard lock(device_.execution);
        if (!recorded_rows_.staging) throw std::logic_error("no row read was recorded");
        const auto* values = static_cast<const float*>(recorded_rows_.staging->mapped);
        FloatOutput result(values, values + recorded_rows_.bytes / sizeof(float));
        recorded_rows_ = {};
        return result;
    }

    // Best score and index of one row of logits, as one piece of work. Record, submit, then take.
    void record_best(const DeviceRows& logits, uint32_t vocab) {
        const std::lock_guard lock(device_.execution);
        recorded_best_.index = record_argmax(logits, 1, vocab, &recorded_best_.scores);
    }

    std::pair<float, uint32_t> take_best() {
        const std::lock_guard lock(device_.execution);
        if (!recorded_best_.index) throw std::logic_error("no best score was recorded");
        const auto* scores = static_cast<const float*>(recorded_best_.scores->mapped);
        float best = scores[0];
        for (uint32_t i = 1; i < argmax_chunks; ++i)
            if (scores[i] > best || std::isnan(scores[i])) best = scores[i];
        const auto index = *static_cast<const uint32_t*>(recorded_best_.index->mapped);
        recorded_best_ = {};
        if (index == UINT32_MAX) throw std::runtime_error("the head scores are not numbers");
        return {best, index};
    }

    std::pair<float, uint32_t> best_row(const DeviceRows& logits, uint32_t vocab) {
        record_best(logits, vocab);
        {
            const std::lock_guard lock(device_.execution);
            device_.submit();
        }
        return take_best();
    }

    void discard_recorded() {
        const std::lock_guard lock(device_.execution);
        deferred_rows_.clear();
        deferred_inputs_.reset();
        recorded_rows_ = {};
        recorded_best_ = {};
    }

    void record_upload(DeviceRows& rows, const ScratchPool::Lease& upload) {
        device_.begin();
        const Region region{0, 0, rows.buffer->capacity};
        device_.commands->copy(rows.buffer->handle, upload->handle, &region, 1);
        device_.order();
        device_.end_region();
    }

    static constexpr uint32_t argmax_chunks = 64;

    // The indices land in the returned host buffer once the work has run; `best` receives the best score of every
    // chunk of the vocabulary, whose largest is the winner's.
    ScratchPool::Lease record_argmax(const DeviceRows& logits, uint32_t rows,
                                     uint32_t vocab, ScratchPool::Lease* best = nullptr, ScratchPool::Lease* shares = nullptr) {
        constexpr uint32_t chunks = argmax_chunks;
        if (!rows || rows > 8192 || !vocab || logits.owner != &device_ ||
            logits.buffer->capacity < uint64_t(rows) * vocab * sizeof(float))
            throw std::invalid_argument("invalid argmax operands");
        if (!argmax_dispatch_) {
            auto dispatch = std::make_unique<KernelSet>(device_);
            dispatch->operand_slots(1);
            dispatch->prepare = dispatch->build("argmax_partial", "argmax_partial");
            dispatch->project = dispatch->build("argmax_final", "argmax_final");
            argmax_share_[0] = dispatch->build("argmax_share_partial", "argmax_share_partial");
            argmax_share_[1] = dispatch->build("argmax_share_final", "argmax_share_final");
            argmax_dispatch_ = std::move(dispatch);
        }
        const auto partial_values = scratch_buffer(device_, uint64_t(rows) * chunks * sizeof(float));
        const auto partial_indices = scratch_buffer(device_, uint64_t(rows) * chunks * sizeof(uint32_t));
        auto result = scratch_buffer(device_, uint64_t(rows) * sizeof(uint32_t), true);
        const View unused{partial_values->handle, 0, uint64_t(rows) * chunks * sizeof(float)};
        View sums = unused, shared = unused;
        ScratchPool::Lease partial_sums;
        if (shares) {
            partial_sums = scratch_buffer(device_, uint64_t(rows) * chunks * sizeof(float));
            *shares = scratch_buffer(device_, uint64_t(rows) * sizeof(float), true);
            sums = {partial_sums->handle, 0, uint64_t(rows) * chunks * sizeof(float)};
            shared = {(*shares)->handle, 0, uint64_t(rows) * sizeof(float)};
        }
        argmax_dispatch_->bind({View{logits.buffer->handle, 0, uint64_t(rows) * vocab * sizeof(float)},
                                unused, {partial_indices->handle, 0, uint64_t(rows) * chunks * sizeof(uint32_t)},
                                {result->handle, 0, uint64_t(rows) * sizeof(uint32_t)}, sums, shared, unused,
                                unused, unused});
        struct Geometry { uint32_t rows, vocab, chunks; };
        const Geometry shape{rows, vocab, chunks};
        device_.begin();
        device_.order();
        argmax_dispatch_->record(device_.commands, 0, argmax_dispatch_->prepare, shape, chunks, rows);
        device_.order();
        if (shares) {
            argmax_dispatch_->record(device_.commands, 0, argmax_share_[0], shape, chunks, rows);
            device_.order();
            argmax_dispatch_->record(device_.commands, 0, argmax_share_[1], shape, rows, 1);
        }
        argmax_dispatch_->record(device_.commands, 0, argmax_dispatch_->project, shape, rows, 1);
        device_.order();
        if (best) {
            const Region region{0, 0, uint64_t(rows) * chunks * sizeof(float)};
            *best = scratch_buffer(device_, region.bytes, true);
            device_.commands->copy((*best)->handle, partial_values->handle, &region, 1);
            device_.order();
        }
        return result;
    }
