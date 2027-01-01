// Included at the end of the WeightStore class body (weights.cpp).
//
// Speculative decoding (MTP): the device operations of the draft block that the existing entry points do not cover, and the
// row copies of the verification transactions. The recurrent-state snapshots live in GdnState / PleState.

public:
    struct MtpGeometry {
        uint32_t width, rows, streams;
        float epsilon;
        uint32_t row_stride, round_input, snapshot_stride, reserved;
    };

    // destination[r] = bf16(x[r] * rsqrt(mean(x[r]^2) + epsilon) * (1 + bf16(gain))) for `rows` rows of `width` elements; row r of
    // the source starts at r * row_stride elements (0 = width), so one stream of a residual can be normalized in place of a copy.
    void mtp_rmsnorm(const DeviceRows& source, uint32_t row_stride, size_t gain_tensor,
                     uint32_t width, uint32_t rows, float epsilon, DeviceRows& destination) {
        const std::lock_guard lock(device_.execution);
        const uint32_t pitch = row_stride ? row_stride : width;
        const uint64_t read_bytes = (uint64_t(rows ? rows - 1 : 0) * pitch + width) * sizeof(float);
        const uint64_t write_bytes = uint64_t(rows) * width * sizeof(float);
        if (!width || !rows || pitch < width || &source == &destination || source.owner != &device_ ||
            destination.owner != &device_ || source.bf16 || destination.bf16 || source.buffer->capacity < read_bytes ||
            destination.buffer->capacity < write_bytes || !(epsilon > 0) || !std::isfinite(epsilon))
            throw std::invalid_argument("invalid MTP normalization operands");
        auto& dispatch = mtp_kernels();
        const View in{source.buffer->handle, 0, read_bytes}, out{destination.buffer->handle, 0, write_bytes};
        std::array<View, 9> views;
        views.fill(in);
        views[1] = view(gain_tensor, uint64_t(width) * sizeof(float));
        views[2] = out;
        dispatch.bind(views);
        device_.begin();
        compute_barrier();
        dispatch.record(device_.commands, 0, mtp_rmsnorm_, MtpGeometry{width, rows, 0, epsilon, row_stride, 0, 0, 0}, rows, 1);
        device_.end_region();
    }

    // destination[t][s][i] = bf16(bf16(hidden[t][s][i]) + bf16(embedding[t][i])): the draft block's stream initialization.
    void mtp_combine(const DeviceRows& hidden, const DeviceRows& embedding,
                     DeviceRows& destination, uint32_t width, uint32_t streams, uint32_t rows) {
        const std::lock_guard lock(device_.execution);
        const uint64_t embedding_bytes = uint64_t(rows) * width * sizeof(float);
        const uint64_t stream_bytes = embedding_bytes * streams;
        if (!width || !streams || !rows || &hidden == &destination || &embedding == &destination ||
            hidden.owner != &device_ || embedding.owner != &device_ || destination.owner != &device_ ||
            hidden.bf16 || embedding.bf16 || destination.bf16 || hidden.buffer->capacity < stream_bytes ||
            embedding.buffer->capacity < embedding_bytes || destination.buffer->capacity < stream_bytes)
            throw std::invalid_argument("invalid MTP stream operands");
        const uint64_t total = uint64_t(rows) * streams * width;
        auto& dispatch = mtp_kernels();
        const View in{hidden.buffer->handle, 0, stream_bytes};
        std::array<View, 9> views;
        views.fill(in);
        views[1] = {embedding.buffer->handle, 0, embedding_bytes};
        views[2] = {destination.buffer->handle, 0, stream_bytes};
        dispatch.bind(views);
        device_.begin();
        compute_barrier();
        dispatch.record(device_.commands, 0, mtp_combine_, MtpGeometry{width, rows, streams, 0, 0, 0, 0, 0},
                        static_cast<uint32_t>((total + 255) / 256), 1);
        device_.end_region();
    }

    // destination[destination_row ..) = source[source_row ..): `count` rows of `width` floats.
    void copy_rows(DeviceRows& destination, size_t destination_row, const DeviceRows& source, size_t source_row,
                   size_t count, uint32_t width) {
        const std::lock_guard lock(device_.execution);
        const uint64_t row_bytes = uint64_t(width) * sizeof(float);
        if (&source == &destination || !count || !width || source.owner != &device_ || destination.owner != &device_ ||
            source.bf16 || destination.bf16 ||
            (destination_row + count) * row_bytes > destination.buffer->capacity ||
            (source_row + count) * row_bytes > source.buffer->capacity)
            throw std::invalid_argument("invalid row copy");
        device_.begin();
        device_.order();
        const Region copy{source_row * row_bytes, destination_row * row_bytes, count * row_bytes};
        device_.commands->copy(destination.buffer->handle, source.buffer->handle, &copy, 1);
        device_.order();
        device_.end_region();
    }

private:
    KernelSet& mtp_kernels() {
        if (!mtp_dispatch_) {
            auto dispatch = std::make_unique<KernelSet>(device_);
            dispatch->operand_slots(1);
            mtp_rmsnorm_ = dispatch->build("mtp_rmsnorm_offset", "mtp_rmsnorm_offset");
            mtp_combine_ = dispatch->build("mtp_combine_streams", "mtp_combine_streams");
            mtp_dispatch_ = std::move(dispatch);
        }
        return *mtp_dispatch_;
    }

    std::unique_ptr<KernelSet> mtp_dispatch_;
    KernelRef mtp_rmsnorm_{}, mtp_combine_{};
