#include "hip/hip_runtime.h"
#include "shifter/recipes/types/hip/native/aql/aql.h"
#include "shifter/recipes/shifter/qwen4_moe/hip_native/program_impl.h"

namespace shifter_native::models::qwen4_moe {

Tensor Program::Impl::bf_weight(const Bank& bank, std::initializer_list<int> shape) {
    const auto input = raw(bank, shape);
    if (input.dtype == DType::BF16) return input;
    auto found = converted.find(&bank);
    if (found == converted.end()) {
        DeviceBuffer backing(context.device(), input.numel() * 2);
        Tensor dest(backing.span(), DType::BF16, shape);
        convert_bf16(input, dest, exec());
        found = converted.emplace(&bank, std::move(backing)).first;
    }
    return Tensor(found->second.span(), DType::BF16, shape);
}

DeviceBuffer Program::Impl::prepare_router(const std::string& base) {
    const int n = geometry.experts, k = geometry.width;
    const std::size_t row_bytes = std::size_t(k) * 2;
    DeviceBuffer result(context.device(), std::size_t(router_rows()) * row_bytes);
    auto routed = bf_weight(base + "gate.weight", {k, n});
    auto shared = bf_weight(base + "shared_expert_gate.weight", {k});
    CUDA_CHECK(hipMemcpyAsync(result.data(), routed.data, routed.bytes(), hipMemcpyDeviceToDevice, context.stream()));
    CUDA_CHECK(hipMemcpyAsync(result.span().subspan(routed.bytes()).data, shared.data, shared.bytes(),
                               hipMemcpyDeviceToDevice, context.stream()));
    const std::size_t used = std::size_t(n + 1) * row_bytes;
    CUDA_CHECK(hipMemsetAsync(static_cast<char*>(result.data()) + used, 0, result.size() - used, context.stream()));
    release_source(base + "gate.weight");
    release_source(base + "shared_expert_gate.weight");
    return result;
}

auto Program::Impl::prepare_token(const Tensor& x, const std::int8_t* signs, bool a8,
                            ops::PackedA16Preparation schedule) -> PreparedInput {
    const auto staging = work.alloc(DType::FP32, {x.ne[0], x.ne[1]});
    auto* values = static_cast<float*>(staging.data);
    if (a8) {
        const auto packed = work.alloc_bytes(ops::packed_a8_bytes(x.ne[0], x.ne[1]));
        CUDA_CHECK(ops::prepare_packed_a8(x.data, signs, packed.data, values, x.ne[0], x.ne[1], context.stream()));
        return {packed.data, values, x.ne[0], true};
    }
    CUDA_CHECK(ops::prepare_packed_a16(x.data, signs, values, x.ne[0], x.ne[1], context.stream(), schedule));
    return {values, values, x.ne[0], false};
}

void Program::Impl::project_token(PreparedInput input, const Bank& bank, Tensor& out, int first, int paths,
                   const int* experts, bool broadcast, bool dependent, bool use_slots) {
    const auto packed = bank.packed_rows(use_slots);
    if (input.a8) {
        CUDA_CHECK(ops::project_packed_a8(packed, bank.encoding, input.values, input.width,
            out.ne[0], first, paths, experts, broadcast, out.data, context.stream()));
    } else {
        CUDA_CHECK(ops::project_packed_a16(packed, bank.encoding, static_cast<const float*>(input.values),
            input.width, out.ne[0], first, paths, experts, broadcast, out.data, context.stream(), dependent));
    }
}

const Weight& Program::Impl::channel_weight(const Bank& bank) {
    const auto [entry, created] = channel_weights.try_emplace(&bank);
    auto& prepared = entry->second;
    if (created) {
        const auto rows = bank.rows, columns = bank.width;
        const auto source = bank.packed_rows();
        const auto count = std::size_t(rows / 128) * (128 + columns);
        if (source.scales) prepared.scales = DeviceBuffer(context.device(), count * sizeof(std::uint16_t));
        if (source.signs)
            prepared.rotation = DeviceBuffer(context.device(), std::size_t(columns) * sizeof(std::uint16_t));
        if (source.scales)
            CUDA_CHECK(ops::prepare_sq8_channel_metadata(source, rows, columns, prepared.scales.data(),
                                                       prepared.rotation.data(), context.stream()));
        auto& view = prepared.view;
        view.device = context.device();
        view.qtype = bank.encoding == ops::PackedRowEncoding::BF16 ? QType::BF16_ROWS :
            bank.encoding == ops::PackedRowEncoding::SQ9 ? QType::PQ_INT9_CHANNEL_BF16 : QType::PQ_INT8_CHANNEL_BF16;
        view.layout = bank.tile_columns ? QuantLayout::PquantChannelM128Tiles : QuantLayout::PquantChannelM128;
        view.n = view.shape[0] = view.padded_shape[0] = rows;
        view.k = view.shape[1] = view.padded_shape[1] = columns;
        view.ndim = 2;
        view.group = view.group_size = columns;
        view.scale_dtype = DType::BF16;
        view.scale_nb[1] = (128 + columns) * sizeof(std::uint16_t);
        view.qdata = source.codes;
        view.scales = prepared.scales.data();
        view.rotation_signs = source.signs ? prepared.rotation.data() : nullptr;
        view.shared_pquant_input_scales = true;
        view.unit_pquant_input_scales = true;
        view.narrow_window_mma = consistent_decode;
    }
    return prepared.view;
}

bool Program::Impl::g4_sliced(const Bank& bank, int columns, int first, int rows) const {
    return !a8_decode && supports_sliced_projection(projection_operand(bank), columns, first, rows,
                                                     tuning.g4_sliced_columns, consistent_decode, context.capabilities());
}

void Program::Impl::prepare_joined_sq8(std::span<const std::string> names, PreparedSq8& fused) {
    weights.join_sq8_codes(names, context.stream());
    join_channel_scales(names, fused);
}

// One INT8 image of sibling banks in the workspace, for the windows of a prefill call. The packed rows stay the only copy that lasts.
const std::int8_t* Program::Impl::unpack_rows(std::initializer_list<const Bank*> banks) {
    std::size_t bytes = 0;
    for (const auto* bank : banks) bytes += std::size_t(bank->rows) * bank->width;
    auto* const image = static_cast<std::int8_t*>(work.alloc_bytes(bytes).data);
    auto* at = image;
    for (const auto* bank : banks) {
        CUDA_CHECK(ops::unpack_channel_rows(bank->packed_rows(), bank->encoding, bank->rows, bank->width, at, context.stream()));
        at += std::size_t(bank->rows) * bank->width;
    }
    return image;
}

// in_proj_a and in_proj_b as BF16, one after the other. `rotated`: for an input that carries the signs already.
void Program::Impl::write_gdn_controls(const std::string& base, bool rotated, void* out, hipStream_t stream) {
    auto* at = static_cast<std::byte*>(out);
    for (const char* name : {"in_proj_a.weight", "in_proj_b.weight"}) {
        const auto& bank = weights.at(base + name);
        auto rows = bank.packed_rows();
        if (rotated) rows.signs = nullptr;
        CUDA_CHECK(ops::materialize_packed_rows(rows, bank.encoding, bank.width, 0, bank.rows, at, stream));
        at += std::size_t(bank.rows) * bank.width * sizeof(std::uint16_t);
    }
}

void Program::Impl::join_channel_scales(std::span<const std::string> names, PreparedSq8& fused) {
    const auto& first = channel_weight(weights.at(names.front()));
    int rows = 0;
    for (const auto& name : names) rows += weights.at(name).rows;
    fused.view = first;
    fused.view.n = fused.view.shape[0] = fused.view.padded_shape[0] = rows;
    if (!first.scales) return;
    const auto bytes = std::size_t(rows / 128) * first.scale_nb[1];
    fused.scales = DeviceBuffer(context.device(), bytes);
    auto* scales = static_cast<std::byte*>(fused.scales.data());
    std::size_t offset = 0;
    for (const auto& name : names) {
        const auto& weight = channel_weight(weights.at(name));
        const auto size = std::size_t(weight.n / 128) * weight.scale_nb[1];
        CUDA_CHECK(hipMemcpyAsync(scales + offset, weight.scales, size,
                                   hipMemcpyDeviceToDevice, context.stream()));
        offset += size;
    }
    fused.view.scales = fused.scales.data();
    // They replace those of each bank.
    context.synchronize();
    fused.rotation = std::move(channel_weights.at(&weights.at(names.front())).rotation);
    for (const auto& name : names) {
        channel_weights.erase(&weights.at(name));
        joined_scales.insert(&weights.at(name));
    }
}

void Program::Impl::prepare_attention_decode(const std::string& base, LayerState& state) {
    if (!supports_tuned_qsa(geometry.attn_dim, geometry.attn_heads, geometry.kv_heads)) return;
    const std::array names{base + "q_proj.weight", base + "k_proj.weight", base + "v_proj.weight"};
    const auto& q = weights.at(names[0]);
    const auto& k = weights.at(names[1]);
    const auto& v = weights.at(names[2]);
    const auto& output = weights.at(base + "o_proj.weight");
    if (!supports_joined_qkv(projection_operand(q), projection_operand(k),
                             projection_operand(v), projection_operand(output))) return;
    prepare_joined_sq8(names, state.attention_input);
    state.attention_output = &channel_weight(output);
}

// The codes of qkv, z and the output as tiles, in place. The banks and the views say so to every reader.
void Program::Impl::tile_gdn_codes(const std::string& base, LayerState& state) {
    constexpr auto layout = QuantLayout::PquantChannelM128Tiles;
    for (const char* name : {"in_proj_qkv.weight", "in_proj_z.weight", "out_proj.weight"}) {
        if (!weights.tile_codes(base + name, context.stream())) throw std::logic_error("the linear attention codes cannot be tiled");
        if (const auto view = channel_weights.find(&weights.at(base + name)); view != channel_weights.end()) view->second.view.layout = layout;
    }
    state.gdn_input.view.layout = layout;
}

void Program::Impl::prepare_gdn_decode(const std::string& base, LayerState& state) {
    if (!ops::detail::supports_gdn_projection_geometry(geometry.gdn_dim, geometry.gdn_value_dim,
                                                       geometry.qk_heads, geometry.v_heads)) return;
    const auto qkv_name = base + "in_proj_qkv.weight";
    const auto z_name = base + "in_proj_z.weight";
    const auto& qkv = weights.at(qkv_name);
    const auto& z = weights.at(z_name);
    const auto& output = weights.at(base + "out_proj.weight");
    if (!supports_joined_gdn(projection_operand(qkv), projection_operand(z),
                             projection_operand(output))) return;
    // SQ8, SQ9 and BF16 QKV/Z use a joined input projection. Other packed codecs use their own
    // input kernels while the output and controls use the shared paths.
    const bool joined = device_channel(qkv) && device_channel(z) && qkv.encoding == z.encoding;
    if (!joined && !(qkv.packed && z.packed && !qkv.host_resident && !z.host_resident)) return;

    if (joined) prepare_joined_sq8(std::array{qkv_name, z_name}, state.gdn_input);
    state.gdn_output = &channel_weight(output);
    if (!joined) prepare_unpacked_gdn(qkv, z, state);

    const auto& a = weights.at(base + "in_proj_a.weight");
    const auto& b = weights.at(base + "in_proj_b.weight");
    if (!supports_shared_gdn_controls(projection_operand(a), projection_operand(b),
                                      projection_operand(qkv))) return;

    const auto branch_bytes = std::size_t(a.rows) * a.width * sizeof(std::uint16_t);
    state.gdn_control_weights = DeviceBuffer(context.device(), 2 * branch_bytes);
    // The shared activation is rotated, so materialize the controls in that same basis.
    write_gdn_controls(base, true, state.gdn_control_weights.data(), context.stream());
    auto& control = state.gdn_control_view;
    control.device = context.device();
    control.qtype = QType::BF16;
    control.layout = QuantLayout::Contiguous;
    control.ndim = 2;
    control.n = control.shape[0] = control.padded_shape[0] = a.rows + b.rows;
    control.k = control.shape[1] = control.padded_shape[1] = a.width;
    control.qdata = state.gdn_control_weights.data();
    control.payload_bytes = 2 * branch_bytes;
}

void Program::Impl::prepare_unpacked_gdn(const Bank& qkv, const Bank& z, LayerState& state) {
    if (qkv.rotation_signs) {
        state.gdn_rotation = DeviceBuffer(context.device(), std::size_t(qkv.width) * sizeof(std::uint16_t));
        CUDA_CHECK(ops::prepare_sq8_channel_metadata(qkv.packed_rows(), 0, qkv.width, nullptr,
                                                   state.gdn_rotation.data(), context.stream()));
        auto& rotation = state.gdn_rotation_view;
        rotation.device = context.device();
        rotation.k = rotation.shape[1] = rotation.padded_shape[1] = qkv.width;
        rotation.rotation_signs = state.gdn_rotation.data();
    }
    if (!unpackable(qkv.encoding) || !unpackable(z.encoding) || qkv.packed_rows().tile_columns ||
        z.packed_rows().tile_columns || qkv.rows % 128 || z.rows % 128 || qkv.width % 512)
        return;
    joined_scales.insert({&qkv, &z});
    const int columns = qkv.width, rows = qkv.rows + z.rows;
    const auto pitch = std::size_t(128 + columns) * sizeof(std::uint16_t);
    state.gdn_unpacked.scales = DeviceBuffer(context.device(), std::size_t(rows / 128) * pitch);
    auto* scales = static_cast<std::byte*>(state.gdn_unpacked.scales.data());
    // Scales only: the sign transform is built above.
    auto qkv_rows = qkv.packed_rows(), z_rows = z.packed_rows();
    qkv_rows.signs = z_rows.signs = nullptr;
    CUDA_CHECK(ops::prepare_sq8_channel_metadata(qkv_rows, qkv.rows, columns, scales, nullptr, context.stream()));
    CUDA_CHECK(ops::prepare_sq8_channel_metadata(z_rows, z.rows, columns, scales + std::size_t(qkv.rows / 128) * pitch,
                                               nullptr, context.stream()));
    auto& view = state.gdn_unpacked.view;
    view.device = context.device();
    view.qtype = QType::PQ_INT8_CHANNEL_BF16;
    view.layout = QuantLayout::PquantChannelM128;
    view.n = view.shape[0] = view.padded_shape[0] = rows;
    view.k = view.shape[1] = view.padded_shape[1] = columns;
    view.ndim = 2;
    view.group = view.group_size = columns;
    view.scale_dtype = DType::BF16;
    view.scale_nb[1] = pitch;
    view.scales = state.gdn_unpacked.scales.data();
    view.rotation_signs = qkv.rotation_signs ? state.gdn_rotation.data() : nullptr;
    view.shared_pquant_input_scales = true;
    view.unit_pquant_input_scales = true;
    view.narrow_window_mma = consistent_decode;
}

LinearRoute Program::Impl::select_linear(
    const Bank& bank, int columns, int rows, int first, bool contiguous, bool batched) const {
    return resolve_projection(projection_operand(bank),
        {columns, rows, first, contiguous, batched, a8_decode, a8_prefill,
         use_decode_projections_for_prefill(columns, batched),
         tuning.g4_sliced_columns, consistent_decode}, context.capabilities());
}

const char* Program::Impl::linear_route_name(LinearRoute route) {
    switch (route) {
    case LinearRoute::Blas: return "cublas-bf16";
    case LinearRoute::Vector: return "packed-bf16-vector";
    case LinearRoute::Token: return "packed-token";
    case LinearRoute::G4: return "packed-g4-rounded";
    case LinearRoute::Sq8Narrow: return "packed-sq8-narrow";
    case LinearRoute::FloatRows: return "float-rows-bf16";
    case LinearRoute::PackedColumns: return "packed-a16-column-groups";
    case LinearRoute::A8Materialized: return "channel-int8-materialization";
    case LinearRoute::Bf16Materialized: return "bf16-row-materialization";
    }
    throw std::logic_error("unexpected Qwen4 projection route");
}

bool Program::Impl::try_float_window(const Blas& blas, const Tensor& x, const void* weight, int rows, Tensor& out) const {
    const int stride = int(out.nb[1] / sizeof(std::uint16_t));
    const auto aligned = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; };
    if (tuning.narrow_pass < 2 || x.dtype != DType::BF16 || out.dtype != DType::BF16 || !x.is_contiguous() ||
        !aligned(x.data) || !aligned(weight) || !aligned(out.data) || !ops::supports_float_gemm(rows, x.ne[0], x.ne[1], stride))
        return false;
    CUDA_CHECK(ops::float_gemm(weight, x.data, out.data, rows, x.ne[0], x.ne[1], stride, blas.stream()));
    return true;
}

void Program::Impl::linear(const Tensor& x, const Bank& bank, Tensor& out, int first) {
    if (x.ne[0] != bank.width || out.ne[1] != x.ne[1] || first < 0 || first + out.ne[0] > bank.rows)
        throw std::invalid_argument("incompatible Qwen4 projection shape");
    const auto route = select_linear(bank, x.ne[1], out.ne[0], first,
                                     x.is_contiguous() && out.is_contiguous(), batch_mode);
    if (route == LinearRoute::Bf16Materialized)
        ran("general", x.ne[1] < 64 ? "fewer than 64 rows, too narrow for the prefill kernels: the weights are expanded to BF16" :
            "no prefill kernel for this format and shape: the weights are expanded to BF16", &bank);
    else
        ran(linear_route_name(route), nullptr, &bank);
    if (route == LinearRoute::Blas) {
        const auto w = bf_weight(bank, {bank.width, bank.rows});
        const auto* rows = static_cast<const std::uint16_t*>(w.data) + std::size_t(first) * bank.width;
        if (!try_float_window(blas_on(), x, rows, out.ne[0], out)) blas_on().linear(x, rows, out.ne[0], out);
    } else if (route == LinearRoute::Vector || route == LinearRoute::Token) {
        if (route == LinearRoute::Vector)
            CUDA_CHECK(ops::project_packed_bf16_vector(bank.packed_rows(), bank.encoding, x.data,
                x.ne[0], out.ne[0], first, out.data, context.stream()));
        else
            packed_token_linear(x, bank, out, first, 1);
    } else if (route == LinearRoute::G4) {
        auto scope = work.scope();
        const auto prepared = prepare_token(x, bank.rotation_signs, false);
        auto rounded = work.alloc(DType::BF16, {bank.width, x.ne[1]});
        CUDA_CHECK(ops::round_columns_bf16(prepared.a16, rounded.data, bank.width, x.ne[1], context.stream()));
        CUDA_CHECK(ops::project_g4_rounded(bank.packed_rows(), g4_bits(bank.encoding), rounded.data, bank.width,
            bank.rows, x.ne[1], out.data, context.stream()));
    } else if (route == LinearRoute::FloatRows) {
        ops::detail::pquant_linear(x, channel_weight(bank), out, &work, context.stream());
    } else if (route == LinearRoute::Sq8Narrow) {
        auto scope = work.scope();
        float* partial = nullptr;
        if (bank.width >= 512)
            partial = static_cast<float*>(work.alloc(DType::FP32,
                {out.ne[0], x.ne[1], bank.width / 512}).data);
        CUDA_CHECK(ops::project_packed_sq8_narrow(bank.packed_rows(), x.data, bank.width,
            out.ne[0], x.ne[1], first, partial, out.data, context.stream()));
    } else if (route == LinearRoute::PackedColumns) {
        // Few columns (several sequences, or a short prefill): packed contractions read the
        // weights once per column or per four columns. Materializing rows costs the same at
        // any width and wins beyond eight columns, or beyond four for vocabulary-sized heads.
        const bool vectors = bank.rows >= kWideBankRows && x.ne[1] <= 2;
        // Whole groups of four columns take one launch, two or three remaining columns
        // another; a single remaining column goes alone.
        const int grouped = vectors ? 0 : x.ne[1] / 4 * 4;
        const int tail = vectors || x.ne[1] - grouped < 2 ? 0 : x.ne[1] - grouped;
        for (const auto [begin, count] : {std::pair{0, grouped}, std::pair{grouped, tail}}) {
            if (!count) continue;
            auto scope = work.scope();
            const auto prepared = prepare_token(x.slice(1, begin, count), bank.rotation_signs, false);
            auto dest = out.slice(1, begin, count);
            CUDA_CHECK(ops::project_packed_a16_four(bank.packed_rows(), bank.encoding, prepared.a16,
                bank.width, out.ne[0], first, dest.data, context.stream(), count));
        }
        for (int i = grouped + tail; i < x.ne[1]; ++i) {
            auto dest = out.slice(1, i, 1);
            linear(x.slice(1, i, 1), bank, dest, first);
        }
    } else if (route == LinearRoute::A8Materialized) {
        auto scope = work.scope();
        auto projection = channel_weight(bank);
        if (bank.encoding != ops::PackedRowEncoding::SQ8 || bank.tile_columns) {
            const auto scratch = work.alloc_bytes(std::size_t(bank.rows) * bank.width);
            CUDA_CHECK(ops::unpack_channel_rows(bank.packed_rows(), bank.encoding, bank.rows,
                                               bank.width, scratch.data, context.stream()));
            projection.qdata = scratch.data;
            projection.layout = QuantLayout::PquantChannelM128;
        }
        // Wide windows take the fused protected GEMM: the same products, corrections and rounding as the
        // BLAS route without its INT32 round trip.
        if (!ops::detail::try_protected_prefill_linear(x, projection, out, work, context.stream(), tuning.narrow_pass > 1))
            ops::detail::pquant_linear(x, projection, out, &work, context.stream(), true);
    } else {
        auto scope = work.scope();
        constexpr int tile_rows = kProjectionDecodeTileRows;
        auto decoded = alloc(bank.width, std::min(tile_rows, out.ne[0]));
        for (int start = 0; start < out.ne[0]; start += tile_rows) {
            const int count = std::min(tile_rows, out.ne[0] - start);
            CUDA_CHECK(ops::materialize_packed_rows(bank.packed_rows(), bank.encoding, bank.width,
                first + start, count, decoded.data, context.stream()));
            auto part = out.slice(0, start, count);
            if (!try_float_window(blas_on(), x, decoded.data, count, part)) blas_on().linear(x, decoded.data, count, out, start);
        }
    }
}

HeadRoute Program::Impl::select_head(std::string_view name, const Bank& bank,
                                    int columns, bool batched) const {
    const auto role = name == "lm_head.weight" ? HeadRole::Output :
                      name == "mtp.proposal_head.weight" ? HeadRole::Proposal : HeadRole::Other;
    return resolve_head(role, projection_operand(bank), columns, batched, a8_decode, context.capabilities());
}

const char* Program::Impl::head_route_name(HeadRoute route) {
    switch (route) {
    case HeadRoute::Sq6: return "sq6-g4-head";
    case HeadRoute::Sq6Rounded: return "sq6-g4-head-rounded";
    case HeadRoute::Sq8: return "sq8-head";
    case HeadRoute::Sq8Rounded: return "sq8-head-rounded";
    case HeadRoute::ProposalSq4: return "sq4-g4-proposal-head-rounded";
    case HeadRoute::Linear: return nullptr;
    }
    return nullptr;
}

Tensor Program::Impl::project(const Tensor& x, const std::string& name) {
    const KernelRegion scope_of(region, name.find("_head.") != std::string::npos ? "output head" : region);
    const auto& bank = weights.at(name);
    auto out = alloc(bank.rows, x.ne[1]);
    const int group = name == "lm_head.weight" ? kExactWide : kExactColumns;
    if (exact_groups(x.ne[1], group) || (bank.tile_columns == ops::kHeadPlanes && x.ne[1] > kExactWide)) {
        column_groups(x.ne[1], group, [&](int first, int n) {
            auto scope = work.scope();
            const auto part = project(x.slice(1, first, n), name);
            copy_device(out.slice(1, first, n).data, part.data, part.bytes());
        });
        return out;
    }
    auto route = select_head(name, bank, x.ne[1], batch_mode);
    // Batches of several columns score with activations rounded to BF16. Consistent execution scores every width that way.
    // narrow_pass 1 leaves up to four rows on the head that splits a row into two BF16 parts (project_sq6_g4_head). Five to eight rows
    // round there too, so with narrow_pass 2, where steps and windows must agree, every width rounds.
    const bool split_parts = route == HeadRoute::Sq6 && tuning.narrow_pass < 2 && x.ne[1] <= ops::pass::kRows && pass_layers;
    if (consistent_decode && name == "lm_head.weight" && !split_parts)
        route = route == HeadRoute::Sq6 ? HeadRoute::Sq6Rounded : route == HeadRoute::Sq8 ? HeadRoute::Sq8Rounded : route;
    if (route == HeadRoute::Linear) {
        linear(x, bank, out);
        return out;
    }
    const bool screened = greedy_scores && screened_head && name == "lm_head.weight" && x.ne[1] <= ops::pass::ScreenedHead::kColumns &&
        (route == HeadRoute::Sq6Rounded || route == HeadRoute::Sq8Rounded) && aql::owns(context.stream());
    if (screened) {
        auto scope = work.scope();
        const auto prepared = prepare_token(x, bank.rotation_signs, false);
        // BF16 and INT8 columns share what the full head takes for its two halves of a column.
        auto parts = work.alloc(DType::BF16, {bank.width, 2 * x.ne[1]});
        auto* activation = static_cast<std::byte*>(parts.data) + std::size_t(x.ne[1]) * bank.width * 2;
        CUDA_CHECK(ops::pass::screen_head(screened_head, bank.packed_rows(), bank.encoding, prepared.a16, x.ne[1], parts.data, activation, out.data,
                                          context.stream(), screened_head_audit.size() ? nullptr : ahead.live));
        ran("screened-head", nullptr, &bank);
        if (!screened_head_audit.size()) return out;
    }
    const auto screened_out = out;
    if (screened) out = alloc(bank.rows, x.ne[1]);
    ran(head_route_name(route), nullptr, &bank);
    const bool planes = bank.tile_columns == ops::kHeadPlanes;
    const auto* channel_scales = !planes && (route == HeadRoute::Sq8 || route == HeadRoute::Sq8Rounded)
        ? channel_weight(bank).scales : nullptr;
    auto scope = work.scope();
    const auto prepared = prepare_token(x, bank.rotation_signs, false);
    auto parts = work.alloc(DType::BF16, {bank.width, 2 * x.ne[1]});
    switch (route) {
    case HeadRoute::Sq6:
        CUDA_CHECK(ops::project_sq6_g4_head(bank.packed_rows(), prepared.a16, parts.data,
            bank.width, bank.rows, x.ne[1], out.data, context.stream()));
        break;
    case HeadRoute::Sq6Rounded:
    case HeadRoute::ProposalSq4:
        CUDA_CHECK(ops::project_g4_head_rounded(bank.packed_rows(),
            route == HeadRoute::Sq6Rounded ? 6 : 4, prepared.a16, parts.data,
            bank.width, bank.rows, x.ne[1], out.data, context.stream()));
        break;
    case HeadRoute::Sq8:
    case HeadRoute::Sq8Rounded:
        CUDA_CHECK(ops::project_sq8_head(bank.packed_rows(), channel_scales, prepared.a16, parts.data,
            bank.width, bank.rows, x.ne[1], out.data, context.stream(), route == HeadRoute::Sq8Rounded));
        break;
    case HeadRoute::Linear:
        break;
    }
    if (screened) {
        CUDA_CHECK(ops::pass::audit_screened_head(screened_head, out.data, screened_out.data, x.ne[1],
                                                  static_cast<std::uint64_t*>(screened_head_audit.data()), context.stream()));
        return screened_out;
    }
    return out;
}

Tensor Program::Impl::project_index(const Tensor& x, const std::string& name) {
    const auto& bank = weights.at(name);
    // Consistent execution gives one-column and window steps the same arithmetic: the tensor-core window kernel.
    if (!consistent_decode || bank.packed || bank.host_resident || bank.at("weight").dtype != DType::BF16 ||
        bank.width != 2048 || bank.rows % 16 || x.ne[0] != bank.width || (x.ne[1] > 8 && !batch_mode) || !x.is_contiguous())
        return project(x, name);
    ran("window", nullptr, &bank);
    auto out = alloc(bank.rows, x.ne[1]);
    column_groups(x.ne[1], pass_groups ? ops::pass::kRows : kExactWide, [&](int first, int n) {
        auto part = out.slice(1, first, n);
        const auto matrix = raw(bank, {bank.width, bank.rows});
        if (narrow_pass_window(n)) CUDA_CHECK(ops::pass::engram_project(x.slice(1, first, n).data, matrix.data, part.data, bank.rows, n, context.stream()));
        else engram_project_window_mma(x.slice(1, first, n), matrix, part, exec());
    });
    return out;
}

Tensor Program::Impl::normalize_streams(const Tensor& x, const std::string& weights_name) {
    const int streams = x.ne[0] / geometry.width;
    auto out = alloc(x.ne[0], x.ne[1]);
    const auto gain = raw(weights_name, {x.ne[0]});
    if (gain.dtype != DType::FP32) throw std::invalid_argument("Qwen4 stream gain requires FP32");
    normalize_segments(x, gain, out, streams, geometry.eps, exec());
    return out;
}

} // namespace shifter_native::models::qwen4_moe
