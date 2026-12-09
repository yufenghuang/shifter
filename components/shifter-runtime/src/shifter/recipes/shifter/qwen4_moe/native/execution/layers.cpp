#include "shifter/recipes/shifter/qwen4_moe/native/program_impl.h"
#include "shifter/recipes/types/cuda/native/core/file_expert_slots.h"

namespace shifter_native::models::qwen4_moe {

Tensor Program::Impl::mix(Tensor& residual, const std::string& base, Tensor* injection,
           StreamUpdate* previous, Tensor out, ops::ProjectionReadAhead read_ahead) {
    ComponentRange range("qwen4.hyperconnection");
    const auto& g = geometry;
    if (!out.data) out = alloc(g.width, residual.ne[1]);
    auto scope = work.scope();
    const bool verify_window = !batch_mode && verification_start >= 0 && residual.ne[1] > 1;
    const bool narrow_prefill = prefer_narrow_hyperconnection(residual.ne[1],
        use_decode_projections_for_prefill(residual.ne[1]), mtp_depth != 0, batch_mode);
    if (verify_window && (!injection || a8_decode || !ops::supports_packed_hc_pipeline(context.capabilities()))) {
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
        device_sq8(up_bank) && ops::supports_sq8_hc_up_mix(context.capabilities(), g.streams, g.width,
            up_bank.width, up_bank.rows, up_bank.rotation_signs != nullptr);
    Tensor normalized;
    if (fused_up && injection) {
        const auto& down_weight = weights.at(base + "input_mix_weight_down.weight");
        const auto& inject_weight = weights.at(base + "block_inject_weight.weight");
        const bool contiguous_weights = !down_weight.packed_rows().tile_columns &&
            !inject_weight.packed_rows().tile_columns && !up_bank.packed_rows().tile_columns;
        if ((residual.ne[1] == 1 || contiguous_weights) && device_sq8(down_weight) && device_sq8(inject_weight) &&
            down_weight.width == g.full_width() && inject_weight.width == g.full_width() &&
            down_weight.rows == 256 && inject_weight.rows == g.streams &&
            down_weight.rotation_signs && down_weight.rotation_signs == inject_weight.rotation_signs) {
            const bool pending = previous && previous->pending;
            const auto norm = raw(base + "hc_norm.weight", {residual.ne[0]});
            if (norm.dtype != DType::FP32) throw std::invalid_argument("Qwen4 stream gain requires FP32");
            const int columns = residual.ne[1];
            auto normalized = alloc(g.full_width(), columns);
            auto rotated = work.alloc(DType::FP32, {g.full_width(), columns});
            auto low_rank = alloc(256, columns);
            Tensor rotation;
            if (columns > ops::kPackedHcFusedColumns)
                rotation = work.alloc(DType::FP32, {g.full_width(), columns});
            const ops::PackedHcRead args{down_weight.packed_rows(), inject_weight.packed_rows(),
                up_bank.packed_rows(), static_cast<const float*>(norm.data), residual.data,
                pending ? previous->value.data : nullptr, pending ? previous->gates.data : nullptr,
                normalized.data, static_cast<float*>(rotated.data), low_rank.data,
                injection->data, out.data, g.eps, static_cast<float*>(rotation.data), read_ahead};
            if (ops::supports_packed_hc_pipeline(context.capabilities()) && !args.down.tile_columns &&
                !args.inject.tile_columns && !args.up.tile_columns) {
                binding_observations.record(FusedPath::HcPipeline);
                CUDA_CHECK(ops::packed_hc_pipelined(args, context.stream(), columns));
                if (pending) previous->pending = false;
                return out;
            }
            if (ops::supports_packed_hc_stages(columns)) {
                binding_observations.record(FusedPath::HcPackedStages);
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
    if (injection && residual.ne[1] > kNarrowHcColumns && !a8_decode && (!mtp_depth || batch_mode) && !verify_window &&
        device_sq8(up_bank) && ops::supports_sq8_hc_up_mix(context.capabilities(), g.streams, g.width,
            up_bank.width, up_bank.rows, up_bank.rotation_signs != nullptr) &&
        !up_bank.packed_rows().tile_columns &&
        !ops::detail::pquant_int8_outlier_protection()) {
        const auto& down_weight = weights.at(base + "input_mix_weight_down.weight");
        const auto& inject_weight = weights.at(base + "block_inject_weight.weight");
        if (device_sq8(down_weight) && device_sq8(inject_weight) && down_weight.width == g.full_width() &&
            inject_weight.width == g.full_width() && down_weight.rows == 256 && inject_weight.rows == g.streams &&
            down_weight.rotation_signs && down_weight.rotation_signs == inject_weight.rotation_signs &&
            !down_weight.packed_rows().tile_columns && !inject_weight.packed_rows().tile_columns) {
            const int columns = residual.ne[1];
            const bool pending = previous && previous->pending;
            const auto norm = raw(base + "hc_norm.weight", {residual.ne[0]});
            if (norm.dtype != DType::FP32) throw std::invalid_argument("Qwen4 stream gain requires FP32");
            auto inverse = work.alloc(DType::FP32, {g.streams, columns});
            auto low_rank = alloc(256, columns);
            // Honor A16 prefill on devices that also support the INT8 mixer up projection.
            const bool int8_up = a8_prefill && supports_hc_large_up_mix_int8(context.capabilities());
            binding_observations.record(int8_up ? FusedPath::HcLargeI8 : FusedPath::HcLargeBf16);
            Tensor staged_up{};
            if (!int8_up) {
                staged_up = alloc(up_bank.width, up_bank.rows);
                // Arena storage may still be in use on the main stream; after this event the up weights are
                // prepared independently of the prepare stage and the down GEMM.
                routes_ready.record(context.stream());
                routes_ready.wait(expert_stream.stream());
                CUDA_CHECK(ops::materialize_packed_rows(up_bank.packed_rows(), up_bank.encoding,
                    up_bank.width, 0, up_bank.rows, staged_up.data, expert_stream.stream()));
                up_weights_ready.record(expert_stream.stream());
            }
            const auto down_rows = down_weight.packed_rows(), inject_rows = inject_weight.packed_rows();
            ops::detail::hc_down_a8(channel_weight(down_weight), columns, work, low_rank, context.stream(),
                [&](std::int8_t* codes, float* scales) {
                    hc_large_prepare(residual, pending ? &previous->value : nullptr,
                        pending ? &previous->gates : nullptr, static_cast<const float*>(norm.data),
                        down_rows.signs, reinterpret_cast<const std::int8_t*>(inject_rows.codes),
                        inject_rows.scales, codes, scales, inverse, *injection, g.eps, exec());
                });
            if (int8_up) {
                const auto up_rows = up_bank.packed_rows();
                hc_large_up_mix_int8(low_rank, reinterpret_cast<const std::int8_t*>(up_rows.codes), up_rows.scales,
                    residual, inverse, static_cast<const float*>(norm.data), out, work, exec());
            } else {
                up_weights_ready.wait(context.stream());
                hc_large_up_mix(low_rank, staged_up, residual, inverse, static_cast<const float*>(norm.data), out, exec());
            }
            if (pending) previous->pending = false;
            return out;
        }
    }
    const bool batch_up = residual.ne[1] >= 32 && device_sq8(up_bank) &&
        ops::supports_sq8_hc_up_mix(context.capabilities(), g.streams, g.width,
                                  up_bank.width, up_bank.rows, up_bank.rotation_signs != nullptr);
    Tensor staged_up{};
    if (batch_up) {
        staged_up = alloc(up_bank.width, up_bank.rows);
        // Arena storage may still be in use on the main stream. After this event the
        // up weights can be prepared independently of normalization and the down GEMM.
        routes_ready.record(context.stream());
        routes_ready.wait(expert_stream.stream());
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
        if (device_sq8(bank) && bank.rows==4 && bank.width==normalized.ne[0]) {
            binding_observations.record(FusedPath::HcInjection);
            auto decoded=alloc(bank.width,bank.rows);
            routes_ready.record(context.stream());
            routes_ready.wait(expert_stream.stream());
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
           const GdnBatch* batch) {
    ComponentRange range("qwen4.gdn");
    // The projection and state layout are the Qwen3.5 MoE GDN layout.
    const auto& g = geometry;
    const int count = x.ne[1], kw = g.qk_heads * g.gdn_dim, vw = g.v_heads * g.gdn_value_dim;
    if (!out.data) out = alloc(g.width, count);
    auto scope = work.scope();
    const auto& a_bank = weights.at(base + "in_proj_a.weight");
    const auto& b_bank = weights.at(base + "in_proj_b.weight");
    // The decode-style projection kernels stay ahead of the generic path until the A8 prefill path
    // takes over at 32 tokens.
    const bool small_prefill = prefer_narrow_gdn(count, mtp_depth != 0, batch != nullptr, a8_decode,
        ops::detail::supports_gdn_decode_projections(context.capabilities()));
    const bool shared_decode = (count == 1 || small_prefill ||
        (verification_start >= 0 && count >= 2 && count <= 4)) && state.gdn_output;
    const bool shared_control = shared_decode && state.gdn_control_weights.size();
    const bool fused_input = !batch && shared_control && count <= 2 && verification_start < 0 &&
        state.gdn_input.view.unit_pquant_input_scales &&
        ops::detail::supports_gdn_decode_projections(context.capabilities());
    const bool joined_input = state.gdn_input.view.qdata != nullptr;
    const auto* packed_qkv = shared_control && !joined_input && !batch && count == 1 &&
        !a8_decode && verification_start < 0 && x.is_contiguous()
        ? &weights.at(base + "in_proj_qkv.weight") : nullptr;
    const auto* packed_z = packed_qkv ? &weights.at(base + "in_proj_z.weight") : nullptr;
    const bool fused_packed_input = packed_qkv && g4_bits(packed_qkv->encoding) &&
        packed_qkv->encoding == packed_z->encoding;
    const float* packed_rotation = nullptr;
    const bool unpacked_input = !joined_input && state.gdn_unpacked.view.scales != nullptr;
    const bool shared_prefill = a8_prefill && count >= 32 && state.gdn_output && (joined_input || unpacked_input);
    Tensor mixed, z_flat, a, b, rotated;
    const bool overlap_controls = shared_prefill && device_sq8(a_bank) && device_sq8(b_bank)
        && a_bank.rows<128 && b_bank.rows<128 && a_bank.width==x.ne[0] && b_bank.width==x.ne[0];
    if (overlap_controls) {
        a=alloc(a_bank.rows,count);
        b=alloc(b_bank.rows,count);
        const bool cached = state.gdn_plain_controls.size() == std::size_t(a_bank.rows + b_bank.rows) * x.ne[0] * 2;
        Tensor staged;
        if (!cached) staged = alloc(x.ne[0],std::max(a_bank.rows,b_bank.rows));
        routes_ready.record(context.stream());
        routes_ready.wait(expert_stream.stream());
        const auto project_control=[&](const Bank& bank, Tensor& output, int offset) {
            if (cached) {
                auxiliary_blas.linear(x,static_cast<const std::uint16_t*>(state.gdn_plain_controls.data()) +
                    std::size_t(offset) * x.ne[0],bank.rows,output);
                return;
            }
            CUDA_CHECK(ops::materialize_packed_rows(bank.packed_rows(),bank.encoding,bank.width,
                0,bank.rows,staged.data,expert_stream.stream()));
            auxiliary_blas.linear(x,staged.data,bank.rows,output);
        };
        project_control(a_bank,a,0);
        project_control(b_bank,b,a_bank.rows);
        experts_done.record(expert_stream.stream());
    }
    // A recorded window projects straight into its convolution record.
    const auto record_layer = batch && batch->records
        ? batch->records->layer(state.compact, batch->rows) : GdnReplayRecordLayer{};
    const auto projected_input = [&] {
        return record_layer.conv.data ? record_layer.conv.view({g.gdn_channels(), count}) : alloc(g.gdn_channels(), count);
    };
    if (shared_prefill) {
        mixed = projected_input();
        z_flat = alloc(vw, count);
        const std::array<Tensor, 2> outputs{mixed, z_flat};
        auto input = state.gdn_input.view;
        if (!joined_input) input = state.gdn_unpacked.view;
        if (!input.qdata) {
            // Unpack qkv and z into one SQ8 channel image for the joined input path.
            const auto& qkv_bank = weights.at(base + "in_proj_qkv.weight");
            const auto& z_bank = weights.at(base + "in_proj_z.weight");
            auto codes = work.alloc_bytes(std::size_t(input.n) * input.k);
            auto* image = static_cast<std::int8_t*>(codes.data);
            CUDA_CHECK(ops::unpack_channel_rows(qkv_bank.packed_rows(), qkv_bank.encoding, qkv_bank.rows,
                                               qkv_bank.width, image, context.stream()));
            CUDA_CHECK(ops::unpack_channel_rows(z_bank.packed_rows(), z_bank.encoding, z_bank.rows, z_bank.width,
                                               image + std::size_t(qkv_bank.rows) * qkv_bank.width, context.stream()));
            input.qdata = image;
        }
        if (ops::detail::try_gdn_prefill_input(x, input, mixed, z_flat, work, context.stream())) {
            binding_observations.record(FusedPath::GdnWideNative);
        } else {
            binding_observations.record(FusedPath::GdnWideJoined);
            ops::detail::pquant_split(x, input, outputs, &work, context.stream(), true);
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
            ops::detail::pquant_split(rotated, projection, outputs, &work, context.stream());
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
    } else if (verification_start >= 0) {
        auto source = prefix ? prefix_slot(state.conv_prefixes, conv_state, prefix-1) : conv_state;
        Tensor slots(state.conv_prefixes.span(), DType::BF16, {g.gdn_channels(), 3, mtp_depth + 1});
        auto destinations = slots.slice(2, prefix, count);
        ops::causal_conv1d_silu_split(mixed, conv, source, destinations, q, k, v, exec());
    } else if (!fused_input && !fused_packed_input) {
        ops::causal_conv1d_silu_split(mixed, conv, conv_state, conv_state, q, k, v, exec());
    }

    auto decay = work.alloc(DType::FP32, {g.v_heads, count});
    auto beta = work.alloc(DType::FP32, {g.v_heads, count});
    const auto a_log = raw(base + "A_log", {g.v_heads});
    const auto dt_bias = raw(base + "dt_bias", {g.v_heads});
    if (overlap_controls) experts_done.wait(context.stream());
    if (fused_input) {
        ops::detail::gdn_decode_input_2048(rotated, state.gdn_input.view, state.gdn_control_weights.data(),
            a_log, dt_bias, decay, beta, conv, conv_state, state.recurrence.data(),
            q, k, v, z_flat, context.stream());
    } else if (fused_packed_input) {
        ops::detail::gdn_decode_packed_input_2048(packed_qkv->packed_rows(), packed_z->packed_rows(), packed_qkv->encoding,
            packed_rotation, state.gdn_control_weights.data(), a_log, dt_bias, decay, beta,
            conv, conv_state, q, k, v, z_flat, context.stream());
    } else if (shared_control) {
        ops::gdn_control_proj(rotated, ops::SingleProjectionWeight{state.gdn_control_view},
                              a_log, dt_bias, {decay, beta}, work, exec());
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
    } else if (verification_start >= 0) {
        auto source = prefix ? prefix_slot(state.recurrence_prefixes, recurrent, prefix-1) : recurrent;
        Tensor slots(state.recurrence_prefixes.span(), DType::FP32,
                     {g.gdn_dim, g.gdn_value_dim, g.v_heads, mtp_depth + 1});
        auto destinations = slots.slice(3, prefix, count);
        ops::gated_delta_net(q.view({g.gdn_dim,g.qk_heads,count}), k.view({g.gdn_dim,g.qk_heads,count}),
                             v.view({g.gdn_value_dim,g.v_heads,count}), decay, beta, 1.f / std::sqrt(float(g.gdn_dim)),
                             true, work, source, destinations, y, exec());
    } else ops::gated_delta_net(q.view({g.gdn_dim, g.qk_heads, count}), k.view({g.gdn_dim, g.qk_heads, count}),
        v.view({g.gdn_value_dim, g.v_heads, count}), decay, beta, 1.f / std::sqrt(float(g.gdn_dim)),
        true, work, recurrent, y, exec());
    const auto gain = bf_weight(base + "norm.weight", {g.gdn_value_dim});
    if (shared_prefill && ops::detail::try_gdn_prefill_output(y, gain, z, *state.gdn_output,
            g.eps, g.sigmoid_gdn, out, work, context.stream())) {
        binding_observations.record(FusedPath::GdnOutputNative);
        return out;
    }
    auto norm = work.alloc(DType::BF16, {g.gdn_value_dim, g.v_heads, count});
    const bool fused_output = fused_input || fused_packed_input;
    if ((fused_output || (batch && shared_decode && count <= 8)) &&
        state.gdn_output->rotation_signs && state.gdn_output->unit_pquant_input_scales &&
        !state.gdn_output->pre_rotation_scales) {
        binding_observations.record(fused_output ? FusedPath::GdnOutputPacked : FusedPath::GdnOutputRotated);
        auto projection = *state.gdn_output;
        ops::detail::gdn_decode_norm_rotate(y, gain, z, projection.rotation_signs, g.eps, g.sigmoid_gdn,
                                           norm, projection.qdata, context.stream());
        projection.rotation_signs = nullptr;
        if (fused_output)
            ops::detail::gdn_decode_output_4096(norm.view({vw,count}), projection, out, exec());
        else
            ops::detail::pquant_linear(norm.view({vw,count}), projection, out, &work, context.stream());
        return out;
    }
    if (g.sigmoid_gdn)
        ops::sigmoid_gated_rmsnorm(y, gain, z, g.eps, norm, exec());
    else
        ops::silu_gated_rmsnorm(y, gain, z, g.eps, norm, exec());
    const auto norm_input = norm.view({vw, count});
    if (shared_decode)
        ops::detail::pquant_linear(norm_input, *state.gdn_output, out, &work, context.stream());
    else
        linear(norm_input, weights.at(base + "out_proj.weight"), out);
    return out;
}

Tensor Program::Impl::attention(const Tensor& x, const std::string& base, LayerState& layer,
                 const Tensor& positions, int frontier, bool stationary_shape, Tensor out, bool state_only, Tensor prepared_qkv, Tensor projection_input, Tensor prepared_index) {
    ComponentRange range("qwen4.attention");
    const auto& g = geometry;
    const int count = x.ne[1], q_width = g.attn_heads * g.attn_dim;
    if (!out.data) out = alloc(g.width, count);
    auto scope = work.scope();
    std::array<Tensor, 3> projected;
    const bool shared_decode = count == 1 && !a8_decode && layer.attention_output;
    const bool shared_small = count > 1 && count <= 32 && verification_start < 0 && !prepared_qkv.data &&
        !mtp_depth && layer.attention_output && layer.attention_input.view.unit_pquant_input_scales;
    const bool shared_prefill = count >= 32 && !shared_small && a8_prefill && layer.attention_output;
    if (shared_small) {
        const auto kv_width = g.kv_heads * g.attn_dim;
        projected = {alloc(q_width * 2, count), alloc(kv_width, count), alloc(kv_width, count)};
        binding_observations.record(FusedPath::QkvNarrow);
        ops::detail::pquant_a16_split(x, layer.attention_input.view, projected, work, context.stream());
    } else if (shared_prefill || (prepared_qkv.data && count > 1)) {
        const auto kv_width = g.kv_heads * g.attn_dim;
        projected = {alloc(q_width * 2, count), alloc(kv_width, count), alloc(kv_width, count)};
        const bool direct = shared_prefill && !prepared_qkv.data && ops::detail::try_attention_prefill_qkv(
            x, layer.attention_input.view, projected, work, context.stream());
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
                CUDA_CHECK(cudaMemcpy2DAsync(tensor.data, row_bytes,
                    static_cast<const std::byte*>(joined.data) + offset,
                    std::size_t(joined.ne[0]) * sizeof(std::uint16_t),
                    row_bytes, count, cudaMemcpyDeviceToDevice, context.stream()));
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
    auto q_raw = alloc(q_width, count);
    auto gate = alloc(q_width, count);
    split_attention_query(qg, q_raw, gate, g.attn_dim, exec());
    auto v = v_flat.view({g.attn_dim, g.kv_heads, count});
    auto q = work.alloc(DType::BF16, {g.attn_dim, g.attn_heads, count});
    auto k = work.alloc(DType::BF16, {g.attn_dim, g.kv_heads, count});
    ops::rmsnorm(q_raw.view({g.attn_dim, g.attn_heads, count}),
                 bf_weight(base + "q_norm.weight", {g.attn_dim}), g.eps, true, q, exec());
    ops::rmsnorm(k_raw.view({g.attn_dim, g.kv_heads, count}),
                 bf_weight(base + "k_norm.weight", {g.attn_dim}), g.eps, true, k, exec());
    ops::rope(positions, g.rotary, g.theta, q, k, exec());
    auto attended = projection_input.data ? projection_input.view({g.attn_dim, g.attn_heads, count})
                                          : work.alloc(DType::BF16, {g.attn_dim, g.attn_heads, count});
    const Tensor row(attention_sequence_row.span(), DType::I32, {1});
    auto index_query_raw = alloc(g.index_dim * g.index_heads, count);
    Tensor index_keys(layer.index_keys.span(), DType::BF16, {g.index_dim, index_ring});
    Tensor index_blocks(layer.index_blocks.span(), protected_index ? DType::I8 : DType::BF16, {g.index_dim, index_storage_blocks()});
    const int dense_limit = g.selection_budget + g.compression - 1;
    // A batched step with any sparse row runs every row sparse at one shared capacity.
    const int dense_rows = shared_blocks ? 0 : std::clamp(dense_limit - frontier, 0, count);
    {
        ComponentRange index_range("qwen4.qsa-index");
        auto index = prepared_index.data ? prepared_index : project(x, base + "indexer.index_qk_proj.weight");
        save_index_rows(index, index_keys, index_query_raw, positions, g.index_dim, exec());
        commit_index_blocks(index_keys, positions, bf_weight(base + "indexer.k_layernorm.weight", {g.index_dim}),
                            index_blocks, protected_index ? layer.index_scales.span().data : nullptr, g.compression, g.rotary, g.theta, g.eps, exec());
    }
    if (state_only) {
        const auto cache = kv->execution_view(active).layer_view(layer.indexed);
        ops::kv_cache_append(k, v, positions, count > 4
            ? stage_prefill(cache, layer.indexed, frontier + count, frontier, frontier, false) : cache, exec());
        persist_prefill();
        return {};
    }
    if (dense_rows) {
        auto dense = attended.slice(2, 0, dense_rows);
        auto dense_q = q.slice(2, 0, dense_rows);
        auto dense_k = k.slice(2, 0, dense_rows);
        auto dense_v = v.slice(2, 0, dense_rows);
        auto dense_positions = positions.slice(0, 0, dense_rows);
        const QsaWorkload workload{frontier, frontier + dense_rows, context_size, dense_limit,
                                   g.compression, g.selection_budget, stationary_shape,
                                   prepared_qkv.data != nullptr,
                                   shared_small && frontier == 0 && dense_rows == count,
                                   tuning.flexible_qsa};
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
        const bool staged_rows = sparse_rows > 4;
        const auto prefill_view = staged_rows
            ? stage_prefill(cache, layer.indexed, frontier + count, frontier, sparse_first) : cache;
        const auto append_sparse = [&](CudaExecutionView execution) {
            ops::kv_cache_append(k.slice(2, dense_rows, sparse_rows), v.slice(2, dense_rows, sparse_rows),
                positions.slice(0, dense_rows, sparse_rows), prefill_view, execution);
        };
        const bool overlap_append = protected_kv && sparse_rows >= 128;
        if (overlap_append) {
            routes_ready.record(context.stream());
            routes_ready.wait(expert_stream.stream());
            append_sparse(expert_execution);
            experts_done.record(expert_stream.stream());
        }
        // Verification rows (prepared QKV) reuse the decode shortlist per query.
        const bool compact_decode = protected_kv && protected_index &&
            (sparse_rows == 1 || prepared_qkv.data) &&
            can_use_compact_decode(sparse_rows, blocks, g.compression, g.selection_budget);
        const int shortlist_stride = compact_decode ? kCompactDecodeStride : g.selection_budget + g.compression;
        auto selected = work.alloc(DType::I32, {shortlist_stride, sparse_rows});
        {
            ComponentRange index_range("qwen4.qsa-index");
            auto index_query = work.alloc(DType::BF16, {g.index_dim, g.index_heads, sparse_rows});
            const auto keys = index_blocks.slice(1, 0, blocks);
            ops::rmsnorm(index_query_raw.slice(1, dense_rows, sparse_rows).view({g.index_dim, g.index_heads, sparse_rows}),
                         bf_weight(base + "indexer.q_layernorm.weight", {g.index_dim}),
                         g.eps, true, index_query, exec());
            index_rope(index_query, sparse_first, 1, g.rotary, g.theta, exec(), live_positions);
            const bool fused_index = protected_index && supports_protected_index_scores(
                context.capabilities(), g.index_heads, g.index_dim, blocks, sparse_rows);
            // Limit the score tile so selection scratch also fits the arena.
            const auto available = work.capacity() - work.used();
            const std::size_t score_budget = fused_index
                ? std::min<std::size_t>(kQsaFusedIndexScoreBytes, available / 2)
                : kQsaIndexScoreBytes;
            const auto floats_per_row = fused_index ? blocks :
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
            const bool shared_selection = fused_index && protected_kv &&
                can_share_qsa_blocks(sparse_rows, context_size, g.compression, selected.ne[0], exec());
            for (int offset = 0; offset < sparse_rows; offset += tile) {
                const auto scope = work.scope();
                const int rows = std::min(tile, sparse_rows - offset);
                const int score_heads = protected_index ? 1 : g.index_heads;
                auto logits = work.alloc(DType::FP32, {blocks, rows * score_heads});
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
                qsa_select(logits, shortlist, sparse_first + offset, score_heads, g.compression,
                           g.selection_budget, work, exec(), live_positions ? live_positions + offset : nullptr,
                           !shared_selection);
            }
        }
        if (overlap_append) experts_done.wait(context.stream());
        else append_sparse(exec());
        persist_prefill();
        auto sparse = attended.slice(2, dense_rows, sparse_rows);
        const auto sparse_q = q.slice(2, dense_rows, sparse_rows);
        const auto sparse_gate = gate.slice(1, dense_rows, sparse_rows);
        const QsaWorkload workload{frontier, frontier + count, context_size, dense_limit,
                                   g.compression, g.selection_budget, stationary_shape,
                                   prepared_qkv.data != nullptr, false, tuning.flexible_qsa};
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
    if (projection_input.data) return projection_input;
    auto flat = attended.view({q_width, count});
    if (shared_prefill && ops::detail::try_protected_prefill_linear(flat, *layer.attention_output, out, work, context.stream())) {
        binding_observations.record(FusedPath::AttentionOutNative);
        return out;
    }
    if (shared_decode || shared_small)
        ops::detail::pquant_linear(flat, *layer.attention_output, out, &work, context.stream());
    else
        linear(flat, weights.at(base + "o_proj.weight"), out);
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

Tensor Program::Impl::moe(const Tensor& input, const std::string& base, const LayerState& layer, Tensor output) {
    ComponentRange range("qwen4.moe");
    const auto& g = geometry;
    const int count = input.ne[1];
    if (!output.data) output = alloc(g.width, count);
    auto scope = work.scope();
    const auto& gate_bank = weights.at(base + "experts.gate_up_proj");
    const auto& down_bank = weights.at(base + "experts.down_proj");
    const int routed = g.paths * count;
    const bool file_experts = weights.residency().experts_file_backed();
    const bool use_slots = gate_bank.slots && down_bank.slots && (!file_experts || shifter_native::slots::use_file_expert_slots(routed, g.experts));
    auto ids = work.alloc(DType::I32, {g.paths, count});
    auto coeff = work.alloc(DType::FP32, {g.paths, count});
    auto shared_coeff = work.alloc(DType::FP32, {count});
    const bool vector_router = !batch_mode && verification_start >= 0 && count > 1;
    const bool mma_router = !vector_router &&
        prefer_router_mma(count, g.width, input.dtype == DType::BF16 && input.is_contiguous());
    // cuBLAS projects the zero-padded rows too, so its logit columns stay aligned.
    auto router_logits = alloc(vector_router || mma_router ? g.experts + 1 : router_rows(), count);
    const bool packed_moe_geometry = ops::supports_packed_routed_swiglu_a8(
        g.width, g.intermediate, g.experts, g.paths);
    const auto& shared_gate = weights.at(base + "shared_expert.gate_proj.weight");
    const auto& shared_up = weights.at(base + "shared_expert.up_proj.weight");
    const auto& shared_down = weights.at(base + "shared_expert.down_proj.weight");
    const bool fused = count <= tuning.narrow_moe_columns && !a8_decode && packed_moe_geometry &&
        supports_fused_narrow_moe(projection_operand(gate_bank), projection_operand(down_bank),
            projection_operand(shared_gate), projection_operand(shared_up), projection_operand(shared_down),
            g.width, g.intermediate, g.shared, g.experts);
    // Windows of two or more tokens take INT8 tensor cores with the A8 prefill activation quantizer:
    // tokens that share an expert read it once. Single-token execution uses A16 kernels.
    // The input is quantized on the expert stream while the router runs.
    const bool a8n = fused && count >= 2;
    std::optional<ops::PackedMoeDecodeWeights> banks;
    if (fused) banks = ops::PackedMoeDecodeWeights{gate_bank.packed_rows(use_slots), down_bank.packed_rows(use_slots),
        shared_gate.packed_rows(), shared_up.packed_rows(), shared_down.packed_rows(), gate_bank.encoding,
        shared_gate.encoding, down_bank.encoding};
    MemorySpan a8n_input;
    if (a8n) {
        a8n_input = ops::allocate_fused_moe_gate(work, g.width, count, true);
        routes_ready.record(context.stream());
        routes_ready.wait(expert_stream.stream());
        CUDA_CHECK(ops::prepare_packed_moe_a8n(*banks, input.data, a8n_input.data, g.width, count,
                                               expert_stream.stream()));
        experts_done.record(expert_stream.stream());
    }
    const bool overlap = count <= tuning.narrow_moe_columns && !a8_decode &&
        supports_specialized_router(g.experts, g.paths) && supports_rounded_route_overlap(context.capabilities());
    if (overlap) binding_observations.record(FusedPath::MoeOverlap);
    const auto route = [&] {
        if (vector_router) {
            binding_observations.record(FusedPath::RouterVectors);
            blas_on().batched_vectors(input, layer.router.data(), router_logits);
        } else if (mma_router) {
            binding_observations.record(FusedPath::RouterMma);
            CUDA_CHECK(ops::router_logits_mma(layer.router.data(), input.data, router_logits.data,
                                              g.experts + 1, g.width, count, context.stream()));
        } else {
            binding_observations.record(FusedPath::RouterBlas);
            blas_on().linear(input, layer.router.data(), router_logits.ne[0], router_logits);
        }
        select_rounded_routes(router_logits, g.experts, ids, coeff, shared_coeff, exec(), overlap);
    };
    const auto address = [](const void* ptr) { return reinterpret_cast<std::uintptr_t>(ptr); };
    const bool graph_moe = file_graphs_enabled && use_slots && fused && count == 1;
    if (graph_moe) file_moe_segment({0, address(&layer), address(input.data), address(router_logits.data),
                                    address(ids.data), address(coeff.data), address(shared_coeff.data)}, route);
    else route();
    if (const int counted = route_layer(base); counted >= 0) {
        // Routing is counted for the tier; host-resident experts this call routes to are copied
        // into the layer's device view: the routed ones for a narrow call; a wide call takes
        // the whole layer on the copy engine, prefetched while the layer before it ran.
        auto* counts = static_cast<std::int32_t*>(route_counts.data()) + std::size_t(counted) * g.experts;
        if (file_experts)
            weights.residency().stage_file_layer(counted, static_cast<const std::int32_t*>(ids.data), routed, g.experts, context.stream());
        const bool staged = weights.residency().layer_staged(counted);
        if (!file_experts && use_slots && shifter_native::slots::use_ram_expert_slots(routed)) {
            if (std::size_t(counted) < stage_issued.size()) stage_issued[counted] = 0;
            CUDA_CHECK(resolve_expert_slots(weights.residency().expert_slots(), weights.residency().stage_tables(), counted,
                static_cast<const int*>(ids.data), routed, g.experts, counts,
                weights.residency().adaptive_expert_slots(), context.stream()));
        } else if (!shifter_native::slots::use_ram_expert_slots(routed) || !weights.residency().experts_tiered()) {
            CUDA_CHECK(count_routes(static_cast<const std::int32_t*>(ids.data), routed, g.experts, counts, context.stream()));
            if (staged) {
                if (counted < int(geometry.layers.size())) stage_wide(counted);
                else weights.residency().stage_layer(counted, context.stream());
            }
        } else {
            if (std::size_t(counted) < stage_issued.size()) stage_issued[counted] = 0;
            CUDA_CHECK(stage_experts(weights.residency().stage_tables(), counted, static_cast<const std::int32_t*>(ids.data),
                                     routed, false, context.stream(), counts, g.experts, staged,
                                     weights.residency().cold_cache_auto() || weights.residency().cold_cache_enabled()));
        }
    }
    if (fused) {
        if (a8n) {
            binding_observations.record(FusedPath::MoeNarrowA8);
            auto& gate_x = a8n_input;
            auto [activated, down_x] = ops::allocate_fused_moe_down(work, g.intermediate, count, g.paths, true);
            experts_done.wait(context.stream());
            CUDA_CHECK(ops::project_packed_moe_a8n(*banks, input.data, static_cast<const int*>(ids.data),
                static_cast<const float*>(coeff.data), static_cast<const float*>(shared_coeff.data),
                g.width, g.intermediate, gate_x.data, activated.data, down_x.data, output.data,
                context.stream(), overlap, count, true));
            return output;
        }
        binding_observations.record(FusedPath::MoeNarrowA16);
        auto gate_input = ops::allocate_fused_moe_gate(work, g.width, count, false);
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
        return output;
    }
    if (mtp_depth && !batch_mode && count > 1 && count <= 8) {
        binding_observations.record(FusedPath::MoeSerial);
        for (int i=0;i<count;++i) moe(input.slice(1,i,1),base,layer,output.slice(1,i,1));
        return output;
    }
    const bool a8_window = a8_prefill && count > 1 && (batch_mode || verification_start < 0);
    const bool packed_a8 = packed_moe_geometry && a8_window;
    MemorySpan routed_storage;
    if (count == 1) {
        binding_observations.record(FusedPath::MoeToken);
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
        routes_ready.record(context.stream());
        routes_ready.wait(routed_stream.stream());
        // The routed experts own their workspace before the shared expert runs: the shared expert releases
        // scratch the GPU may still be reading, which the routed stream must not reuse.
        routed_storage = work.alloc_bytes(ops::packed_routed_swiglu_workspace(count));
    } else {
        binding_observations.record(FusedPath::MoeBf16);
        routed_experts_bf16(input, gate_bank, down_bank, ids, coeff, output, use_slots);
    }
    // Beside packed routed experts the shared expert runs on its own stream (the routes are ready there too).
    const cudaStream_t main_stream = context.stream();
    if (packed_a8) {
        routes_ready.wait(shared_stream.stream());
        context.exchange_stream(shared_stream.stream());
    }
    std::array<Tensor, 2> shared;
    if (a8_window && layer.shared_gate_up.view.qdata) {
        auto both = alloc(2 * g.shared, count);
        if (ops::detail::try_protected_prefill_linear(input, layer.shared_gate_up.view, both, work, context.stream())) {
            binding_observations.record(FusedPath::MoeSharedNative);
        } else {
            binding_observations.record(FusedPath::MoeSharedJoined);
            ops::detail::pquant_linear(input, layer.shared_gate_up.view, both, &work, context.stream(), true);
        }
        shared = {both.slice(0, 0, g.shared), both.slice(0, g.shared, g.shared)};
    } else {
        project_siblings(input, {&shared_gate, &shared_up}, shared);
    }
    auto& [gate, up] = shared;
    auto activated = alloc(g.shared, count);
    rounded_swiglu(gate, up, activated, exec());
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
    const ops::RoutedCombineCompanion companion{combine_execution, &routed_half_ready, &routed_half_combined};
    const ops::RoutedAddend addend{common.data, static_cast<const float*>(shared_coeff.data), &shared_done};
    const auto schedule = ops::packed_routed_swiglu_a8(input, gate_bank.packed_rows(use_slots), gate_bank.encoding,
        down_bank.packed_rows(use_slots), down_bank.encoding, {ids, coeff}, output, routed_work,
        routed_execution, nullptr, &companion, &addend);
    binding_observations.record(schedule.direct ? FusedPath::MoeDirect : FusedPath::MoeGrouped);
    experts_done.record(routed_stream.stream());
    experts_done.wait(context.stream());
    return output;
}

} // namespace shifter_native::models::qwen4_moe
