#include "shifter/recipes/shifter/qwen3_5/native/execution/text.h"

#include "shifter/recipes/types/cuda/native/core/nvtx.h"
#include "shifter/recipes/types/cuda/native/core/transfer.h"
#include "shifter/regions/shifter/qwen3_5/cuda/attention.h"
#include "shifter/regions/shared/cuda/dense_mlp.h"
#include "shifter/regions/shifter/qwen3_5/cuda/gdn.h"
#include "shifter/recipes/shifter/qwen3_5/native/execution/workspace.h"
#include "shifter/native/include/shifter_native/ops/causal_conv1d_silu.h"
#include "shifter/native/include/shifter_native/ops/embedding.h"
#include "shifter/native/include/shifter_native/ops/gated_delta_net.h"
#include "shifter/native/include/shifter_native/ops/indexing.h"
#include "shifter/native/include/shifter_native/ops/linear_add.h"
#include "shifter/native/include/shifter_native/ops/rmsnorm.h"
#include "shifter/native/include/shifter_native/ops/sigmoid_mul.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace shifter_native::models::qwen3_5::execution {
namespace {

void require_shape(const Tensor& value, DType dtype, std::initializer_list<std::int32_t> shape,
                   const char* name) {
    bool matches     = value.dtype == dtype && value.data && value.is_contiguous();
    std::size_t axis = 0;
    for (const auto extent : shape) matches &= value.ne[axis++] == extent;
    for (; axis < 4; ++axis) matches &= value.ne[axis] == 1;
    if (!matches) throw std::invalid_argument(std::string(name) + " has invalid shape or layout");
}

bool is_sequence(const TextStateUpdate& update) {
    return std::holds_alternative<SequenceUpdate>(update);
}

} // namespace

TextRun::TextRun(TextExecutionView execution, TextInputs inputs, TextStateUpdate update,
                 ops::CausalAttentionExecutionEnvelope envelope, Tensor hidden)
    : view_(execution), inputs_(std::move(inputs)), update_(update), envelope_(envelope),
      hidden_(hidden), traversal_scope_(view_.workspace.scope()) {
    const auto& config = view_.parameters.profile->config.text;
    const auto width   = inputs_.ids.ne[0];
    const auto batch   = inputs_.ids.ne[1];
    if (width <= 0 || batch <= 0 ||
        std::int64_t(width) * batch > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("Main input extent must fit positive int32");
    const auto columns  = width * batch;
    const auto channels = dimension(config.hidden_size);
    require_shape(inputs_.ids, DType::I32, {width, batch}, "Main IDs");
    require_shape(inputs_.cache_positions, DType::I32, {width, batch}, "Main cache positions");
    if (inputs_.rope_positions.ne[1] != 1 && inputs_.rope_positions.ne[1] != 3)
        throw std::invalid_argument("Main RoPE positions require one or three axes");
    require_shape(inputs_.rope_positions, DType::I32, {columns, inputs_.rope_positions.ne[1]},
                  "Main RoPE positions");
    require_shape(inputs_.kv_table_rows, DType::I32, {batch}, "Main KV table rows");
    if (inputs_.valid_columns.data)
        require_shape(inputs_.valid_columns, DType::I32, {batch}, "Main valid columns");
    require_shape(hidden_, DType::BF16, {channels, width, batch}, "Main hidden output");
    if (inputs_.input_embeddings)
        require_shape(*inputs_.input_embeddings, DType::BF16, {channels, width, batch},
                      "Main input embeddings");
    if (const auto* sequence = std::get_if<SequenceUpdate>(&update_)) {
        if (batch != 1) throw std::invalid_argument("SequenceUpdate requires one sequence");
        if (config.gdn && (sequence->source_offset < 0 || sequence->destination_offset < 0))
            throw std::invalid_argument("Main sequence State offsets are invalid");
    } else if (config.gdn) {
        require_shape(inputs_.state_source_offsets, DType::I64, {batch},
                      "Main source State offsets");
        if (std::holds_alternative<StepUpdate>(update_)) {
            if (width != 1) throw std::invalid_argument("StepUpdate requires one token per row");
            require_shape(inputs_.state_destination_offsets, DType::I64, {batch},
                          "Main destination State offsets");
        }
    }
    residual_ = view_.workspace.alloc(DType::BF16, {channels, columns});
}

void TextRun::prefix() {
    if (inputs_.input_embeddings) {
        const auto& embedding = *inputs_.input_embeddings;
        copy_bytes_async({residual_.data, residual_.bytes(), residual_.device},
                         {embedding.data, embedding.bytes(), embedding.device}, view_.execution);
    } else {
        ops::embedding(inputs_.ids.view({residual_.ne[1]}), view_.parameters.text.token_embedding,
                       residual_, view_.execution);
    }
}

void TextRun::attention(const BlockParameters& block, std::uint32_t compact_layer) {
    auto& work        = view_.workspace;
    const auto cuda   = view_.execution;
    const auto& cfg   = view_.parameters.profile->config.text;
    const auto& attn  = *cfg.attention;
    const auto& p     = std::get<AttentionParameters>(block.mixer);
    const auto tokens = residual_.ne[1];
    const auto width  = inputs_.ids.ne[0];
    const auto batch  = inputs_.ids.ne[1];
    const auto dim    = dimension(attn.head_dim);
    const auto heads  = dimension(attn.num_attention_heads);
    const auto kv     = dimension(attn.num_key_value_heads);

    const auto projection = workspace::text_attention_projection(work, cfg, tokens);
    Tensor normalized     = projection.hidden;
    ops::rmsnorm(residual_, block.input_norm, cfg.rms_norm_eps, true, normalized, cuda);
    Tensor query = projection.query;
    Tensor gate  = projection.gate;
    Tensor key   = projection.key;
    Tensor value = projection.value;
    (view_.regions ? *view_.regions : default_regions()).attention(normalized, p, query, gate, key, value, work, cuda);
    query = query.view({dim, heads, tokens});
    gate  = gate.view({dim, heads, tokens});
    key   = key.view({dim, kv, tokens});
    value = value.view({dim, kv, tokens});

    const auto results = workspace::text_attention_results(work, cfg, tokens);
    Tensor q           = results.normalized_query.view({dim, heads, tokens});
    Tensor k           = results.normalized_key.view({dim, kv, tokens});
    Tensor a           = results.attention.view({dim, heads, tokens});
    ops::rmsnorm(query, p.query_norm, cfg.rms_norm_eps, true, q, cuda);
    ops::rmsnorm(key, p.key_norm, cfg.rms_norm_eps, true, k, cuda);
    text_rope(inputs_.rope_positions, rope_operands(*cfg.rope_parameters), q, k, cuda);
    Tensor qb = q.view({dim, heads, width, batch});
    Tensor kb = k.view({dim, kv, width, batch});
    Tensor vb = value.view({dim, kv, width, batch});
    Tensor ab = a.view({dim, heads, width, batch});
    ops::causal_softmax_attention(
        qb, kb, vb, inputs_.cache_positions, inputs_.valid_columns, inputs_.kv_table_rows,
        {dim, heads, kv}, static_cast<float>(1.0 / std::sqrt(double(attn.head_dim))),
        view_.cache.batch_layer_view(compact_layer), envelope_, work, ab, cuda);
    ops::sigmoid_mul(gate, a, cuda);
    (view_.regions ? *view_.regions : default_regions()).projections.add(a.view({dimension(attn.query_width()), tokens}), p.output.weight, residual_,
                    p.output.policy, work, cuda);
}

void TextRun::gdn(const BlockParameters& block, std::uint32_t compact_layer) {
    auto& work           = view_.workspace;
    const auto cuda      = view_.execution;
    const auto& cfg      = view_.parameters.profile->config.text;
    const auto& gdn      = *cfg.gdn;
    const auto& p        = std::get<GdnParameters>(block.mixer);
    const auto tokens    = residual_.ne[1];
    const auto width     = inputs_.ids.ne[0];
    const auto batch     = inputs_.ids.ne[1];
    const auto qh        = dimension(gdn.linear_num_key_heads);
    const auto vh        = dimension(gdn.linear_num_value_heads);
    const auto dk        = dimension(gdn.linear_key_head_dim);
    const auto dv        = dimension(gdn.linear_value_head_dim);
    const auto scale     = static_cast<float>(1.0 / std::sqrt(double(gdn.linear_key_head_dim)));
    const auto* sequence = std::get_if<SequenceUpdate>(&update_);
    const auto* replay   = std::get_if<ReplayRecords>(&update_);

    const auto control = workspace::gdn_control(work, cfg, tokens);
    Tensor h           = control.hidden;
    Tensor g           = control.g;
    Tensor beta        = control.beta;
    (view_.regions ? *view_.regions : default_regions()).gdn_control(residual_, block.input_norm, cfg.rms_norm_eps, p, h, g, beta, work, cuda);

    const auto projection = workspace::gdn_projection(work, cfg, tokens);
    Tensor z              = projection.output_gate.view({dv, vh, tokens});
    Tensor qc             = projection.query;
    Tensor kc             = projection.key;
    Tensor vc             = projection.value;
    if (sequence) {
        Tensor qkv    = workspace::gdn_prefill_conv(work, cfg, tokens);
        Tensor z_flat = z.view({dimension(gdn.value_width()), tokens});
        (view_.regions ? *view_.regions : default_regions()).gdn_prefill(h, p, qkv, z_flat, work, cuda);
        Tensor source      = view_.states.conv_tensor(compact_layer, sequence->source_offset);
        Tensor destination = view_.states.conv_tensor(compact_layer, sequence->destination_offset);
        ops::causal_conv1d_silu_split(qkv, p.convolution, source, destination, qc, kc, vc, cuda);
    } else {
        Tensor projection_input = h.view({dimension(cfg.hidden_size), width, batch});
        Tensor query_output     = qc.view({dimension(gdn.key_width()), width, batch});
        Tensor key_output       = kc.view({dimension(gdn.key_width()), width, batch});
        Tensor value_output     = vc.view({dimension(gdn.value_width()), width, batch});
        Tensor gate_output      = z.view({dimension(gdn.value_width()), width, batch});
        const auto source = view_.states.layer_view(compact_layer, inputs_.state_source_offsets);
        if (replay) {
            const auto records = replay->records.layer(compact_layer, batch);
            Tensor conv_record = records.conv;
            (view_.regions ? *view_.regions : default_regions()).gdn_record(projection_input, p, source.conv, inputs_.valid_columns,
                                  conv_record, query_output, key_output, value_output, gate_output,
                                  work, cuda);
        } else {
            (view_.regions ? *view_.regions : default_regions()).gdn_update(
                projection_input, p, source.conv,
                view_.states.layer_view(compact_layer, inputs_.state_destination_offsets).conv,
                inputs_.valid_columns, query_output, key_output, value_output, gate_output, work,
                cuda);
        }
    }

    Tensor q = qc.view({dk, qh, tokens});
    Tensor k = kc.view({dk, qh, tokens});
    Tensor v = vc.view({dv, vh, tokens});
    Tensor o = workspace::gdn_recurrent_output(work, cfg, tokens).view({dv, vh, tokens});
    if (sequence) {
        Tensor source = view_.states.recurrent_tensor(compact_layer, sequence->source_offset);
        Tensor destination =
            view_.states.recurrent_tensor(compact_layer, sequence->destination_offset);
        ops::gated_delta_net(q, k, v, g, beta, scale, true, work, source, destination, o, cuda);
    } else {
        const auto source =
            view_.states.layer_view(compact_layer, inputs_.state_source_offsets).recurrent;
        Tensor qb = q.view({dk, qh, width, batch});
        Tensor kb = k.view({dk, qh, width, batch});
        Tensor vb = v.view({dv, vh, width, batch});
        Tensor gb = g.view({vh, width, batch});
        Tensor bb = beta.view({vh, width, batch});
        Tensor ob = o.view({dv, vh, width, batch});
        if (replay) {
            const auto records = replay->records.layer(compact_layer, batch);
            if (replay->previous) {
                const auto previous = replay->previous->layer(compact_layer, batch);
                ops::gated_delta_net_replay_commit_and_record(
                    qb, kb, vb, gb, bb, scale, source, inputs_.valid_columns,
                    {previous.key, previous.value, previous.gate},
                    replay->previous_offsets, replay->committed_columns,
                    {records.key, records.value, records.gate}, ob, cuda);
            } else {
                ops::gated_delta_net_replay_record(
                    qb, kb, vb, gb, bb, scale, source, inputs_.valid_columns,
                    {records.key, records.value, records.gate}, ob, cuda);
            }
        } else {
            ops::gated_delta_net_batch_update(
                qb, kb, vb, gb, bb, scale, true, source,
                view_.states.layer_view(compact_layer, inputs_.state_destination_offsets).recurrent,
                ob, cuda);
        }
    }

    Tensor normalized = workspace::gdn_normalized_output(work, cfg, tokens).view({dv, vh, tokens});
    ops::silu_gated_rmsnorm(o, p.norm, z, cfg.rms_norm_eps, normalized, cuda);
    (view_.regions ? *view_.regions : default_regions()).projections.add(normalized.view({dimension(gdn.value_width()), tokens}), p.output.weight,
                    residual_, p.output.policy, work, cuda);
}

ops::MoeExecutionHints TextRun::next_projection_hints(std::uint32_t layer) const {
    const auto next = std::size_t(layer) + 1;
    return next < view_.parameters.text.layers.size()
               ? view_.parameters.text.layers[next].projection_prefetch
               : ops::MoeExecutionHints{};
}

void TextRun::mixer(std::uint32_t layer) {
    const auto& config  = view_.parameters.profile->config.text;
    const auto& block   = view_.parameters.text.layers.at(layer);
    const bool full     = config.layer_types[layer] == MixerKind::FullAttention;
    const bool sequence = is_sequence(update_);
    nvtx::ScopedRange range(
        full ? (sequence ? nvtx::Name::PrefillAttention : nvtx::Name::VerifyAttention)
             : (sequence ? nvtx::Name::PrefillGdn : nvtx::Name::VerifyGdn),
        full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
    auto scope         = view_.workspace.scope();
    const auto compact = config.compact_layer_indices[layer];
    if (full)
        attention(block, compact);
    else
        gdn(block, compact);
}

void TextRun::post_mixer(std::uint32_t layer) {
    const auto& config = view_.parameters.profile->config.text;
    const auto& block  = view_.parameters.text.layers.at(layer);
    nvtx::ScopedRange range(is_sequence(update_) ? nvtx::Name::PrefillPostMixer
                                                 : nvtx::Name::VerifyPostMixer,
                            nvtx::Category::PostMixer, layer);
    auto scope = view_.workspace.scope();
    Tensor h   = workspace::post_mixer_hidden(view_.workspace, config, residual_.ne[1]);
    if (const auto* dense = std::get_if<DenseParameters>(&block.ffn)) {
        (view_.regions ? *view_.regions : default_regions()).dense(residual_, *dense, residual_, DenseMlpUse::Text, view_.workspace, view_.execution,
                  &block.post_attention_norm,&h,config.rms_norm_eps,
                  &(view_.regions ? *view_.regions : default_regions()).projections);
    } else {
        ops::rmsnorm(residual_, block.post_attention_norm, config.rms_norm_eps, true, h, view_.execution);
        const auto& parameters = std::get<moe::Parameters>(block.ffn);
        (view_.regions ? *view_.regions : default_regions()).routed(
            h, parameters, parameters.resident, ops::MoeEpilogue::AddResidual, residual_,
            view_.workspace, view_.execution, next_projection_hints(layer));
    }
}

void TextRun::finish() {
    Tensor hidden          = hidden_.view({residual_.ne[0], residual_.ne[1]});
    const auto& parameters = view_.parameters;
    ops::rmsnorm(residual_, parameters.text.final_norm,
                 parameters.profile->config.text.rms_norm_eps, true, hidden, view_.execution);
}

void TextRun::execute() {
    prefix();
    for (std::uint32_t layer = 0; layer < view_.parameters.text.layers.size(); ++layer) {
        mixer(layer);
        post_mixer(layer);
    }
    finish();
}

} // namespace shifter_native::models::qwen3_5::execution
