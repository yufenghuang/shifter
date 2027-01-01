#include "hip/hip_runtime.h"
#include "shifter/recipes/shifter/qwen4_moe/hip_native/program_impl.h"
#include "shifter/recipes/types/hip/native/core/file_expert_slots.h"
#include "cpu_expert_miss.h"

#include <latch>

namespace shifter_native::models::qwen4_moe {

auto Program::Impl::project_engram_window(const Tensor& ngrams, CudaExecutionView execution) -> EngramWindow {
    const auto base = prefix(geometry.ple_layer) + "ple.";
    const auto& key = weights.at(base + "key_proj.weight");
    const auto& value = weights.at(base + "value_proj.weight");
    // Consistent execution keeps one definition of the projection for every window width, including one column.
    const auto supported = [&](const Bank& bank) {
        return !bank.packed && !bank.host_resident && bank.at("weight").dtype == DType::BF16 &&
               bank.width == ngrams.ne[0] && ngrams.ne[1] <= 8 &&
               (consistent_decode ? bank.width == 2048 && (bank.rows == 8192 || bank.rows == 2048)
                                  : supports_engram_projection_window(execution.capabilities(), bank.width, bank.rows));
    };
    if (!supported(key) || !supported(value)) return {};
    ComponentRange range("qwen4.engram");
    const KernelRegion scope_of(region, "Engram");
    binding_observations.record(FusedPath::EngramFour);
    for (const auto* bank : {&key, &value}) ran("window", nullptr, bank);
    EngramWindow window{alloc(key.rows, ngrams.ne[1]), alloc(value.rows, ngrams.ne[1])};
    auto run = [&](const Bank& bank, Tensor& out) {
        if (consistent_decode) engram_project_window_mma(ngrams, raw(bank, {bank.width, bank.rows}), out, execution);
        else engram_project_window(ngrams, raw(bank, {bank.width, bank.rows}), out, execution);
    };
    run(key, window.key);
    run(value, window.value);
    return window;
}

void Program::Impl::ple(Tensor& residual, const Tensor& ngrams, const std::string& base,
         const EngramWindow& window, int column) {
    if (verification_start >= 0 && residual.ne[1] > 1) {
        for (int i=0; i<residual.ne[1]; ++i) {
            auto step = work.scope();
            auto row = residual.slice(1,i,1);
            ple(row, ngrams.slice(1,i,1), base, window, i);
        }
        return;
    }
    ComponentRange range("qwen4.engram");
    const KernelRegion scope_of(region, "Engram");
    const auto& g = geometry;
    auto scope = work.scope();
    if (!window.key.data) binding_observations.record(FusedPath::EngramSeparate);
    auto key = window.key.data ? window.key.slice(1, column, residual.ne[1]) : project(ngrams, base + "key_proj.weight");
    auto value = window.value.data ? window.value.slice(1, column, residual.ne[1]) : project(ngrams, base + "value_proj.weight");
    if (verification_start < 0) {
        const Tensor history(ple_state.span(), DType::BF16, {g.full_width(), (g.ple_taps - 1) * g.ngrams});
        if (engram_step(residual, key, value, base, {&history, 1}, {})) return;
    }
    auto gate = alloc(g.full_width(), residual.ne[1]);
    const auto key_gain = raw(base + "norm_key.weight", {g.full_width()}), query_gain = raw(base + "norm_query.weight", {g.full_width()});
    const bool fused_prefill = g.width == 2048 && residual.ne[1] >= kEngramFusedRows && verification_start < 0 &&
        key_gain.dtype == DType::FP32 && query_gain.dtype == DType::FP32;
    if (fused_prefill) ple_rms_gate(key, residual, value, key_gain, query_gain, g.eps, gate, g.streams, exec());
    else {
        auto nk = normalize_streams(key, base + "norm_key.weight");
        auto nq = normalize_streams(residual, base + "norm_query.weight");
        add_ple(nk, nq, value, gate, residual.ne[1], exec());
    }
    auto norm = normalize_streams(gate, base + "norm_conv.weight");
    auto convolution = bf_weight(base + "conv1d.weight", {g.ple_taps, g.full_width()});
    const int previous = (g.ple_taps - 1) * g.ngrams;
    Tensor state(ple_state.span(), DType::BF16, {g.full_width(), previous});
    if (fused_prefill && residual.ne[1] >= previous) {
        ple_convolve_in_place(norm, convolution, state, gate, residual, g.ngrams, exec());
        return;
    }
    auto next = alloc(g.full_width(), previous);
    auto update = alloc(g.full_width(), residual.ne[1]);
    if (verification_start >= 0) {
        auto source = column ? prefix_slot(ple_prefixes,state,column-1) : state;
        for (int i = 0; i < residual.ne[1]; ++i) {
            auto destination = prefix_slot(ple_prefixes, state, i+column);
            auto output = update.slice(1,i,1);
            dilated_silu(norm.slice(1,i,1), convolution, source, destination, output, g.ngrams, exec());
            source = destination;
        }
    } else {
        dilated_silu(norm, convolution, state, next, update, g.ngrams, exec());
        copy_device(state.data, next.data, next.bytes());
    }
    add_rows(gate, update, exec());
    add_rows(residual, gate, exec());
}

void Program::Impl::gather_host_rows(std::span<const int> ids, std::size_t i, std::uint16_t* packed, std::uint16_t* lex) {
    const auto& g = geometry;
    const auto previous = std::span<const int>(history);
    const int per = g.engram_dim / int(vocab_offsets.size());
    const auto id = ids[i];
    weights.at(kText + "embed_tokens.weight").host_row(id, packed + i * g.width);
    expect_engram_rows(ids, previous, i, i + 1);
    slow_rows.gather(vocab_offsets.size(), [&] {
        each_engram_row(ids, previous, i, [&](int h, std::size_t shard, int row) {
            shards[shard]->host_row(row, lex + i * g.engram_dim + h * per);
        });
    });
}

void Program::Impl::pregather_verifier(int verify_count) {
    auto* packed = static_cast<std::uint16_t*>(embeddings.data());
    auto* lex = packed + std::size_t(verify_count) * geometry.width;
    if (pregathered == 0) pregather_history = history.size();
    for (; pregathered < int(proposal.size()); ++pregathered)
        gather_host_rows(proposal, pregathered, packed, lex);
}

const Program::Impl::Media* Program::Impl::chunk_media(int first, int count) const {
    const auto found = media.find(active);
    if (found == media.end()) return nullptr;
    const auto& images = found->second;
    // The first cell of an index block may lie before the chunk.
    for (int cell = std::max(0, first - geometry.compression + 1); cell < first + count; ++cell)
        for (int a = 0; a < 3; ++a)
            if (images.axis(cell, a) != cell) return &images;
    return std::any_of(images.spans.begin(), images.spans.end(), [&](const Media::Span& span) {
        return span.start < first + count && first < span.start + int(span.rows.size() / geometry.width);
    }) ? &images : nullptr;
}

Program::Impl::ChunkAxes Program::Impl::make_axes(const Media& images, int first, int count) {
    std::vector<int> rows(std::size_t(count) * 3), blocks(rows.size());
    for (int a = 0; a < 3; ++a)
        for (int i = 0; i < count; ++i) {
            rows[std::size_t(a) * count + i] = images.axis(first + i, a);
            blocks[std::size_t(a) * count + i] = images.axis(first + i + 1 - geometry.compression, a);
        }
    ChunkAxes axes{work.alloc(DType::I32, {count, 3}), work.alloc(DType::I32, {count, 3})};
    upload(axes.rows, rows.data());
    upload(axes.blocks, blocks.data());
    return axes;
}

void Program::Impl::overlay_media(const Media& images, int first, const Tensor& embedding) {
    const int width = geometry.width, last = first + int(embedding.ne[1]);
    for (const auto& span : images.spans) {
        const int low = std::max(first, span.start), high = std::min(last, span.start + int(span.rows.size() / width));
        if (low < high)
            CUDA_CHECK(hipMemcpyAsync(static_cast<std::uint16_t*>(embedding.data) + std::size_t(low - first) * width,
                                       span.rows.data() + std::size_t(low - span.start) * width,
                                       std::size_t(high - low) * width * 2, hipMemcpyHostToDevice, context.stream()));
    }
}

void Program::Impl::set_media(int slot, std::vector<int> positions, std::vector<Media::Span> spans) {
    if (slot < 0 || slot >= sequences) throw std::invalid_argument("invalid Qwen4 sequence slot");
    if (positions.empty()) {
        media.erase(slot);
        return;
    }
    const int cells = int(positions.size() / 3);
    int end = 0;
    for (const auto& span : spans) {
        const int count = int(span.rows.size() / geometry.width);
        if (!count || span.rows.size() % geometry.width || span.start < end || span.start + count > cells)
            throw std::invalid_argument("image rows do not fit the prompt");
        end = span.start + count;
    }
    if (positions.size() % 3 || geometry.rotary != 64 || geometry.attn_dim != 256)
        throw std::invalid_argument("three-axis positions need the Qwen4 rotary geometry");
    media.insert_or_assign(slot, Media{std::move(positions), std::move(spans)});
}

void Program::Impl::prepare_embeddings(std::span<const int> ids, Tensor& input, Tensor& ngrams,
                        const Tensor* decode_inputs, std::int32_t position,
                        GraphSegment* prefix_graph, bool defer_engram, void* engram_staging) {
    ComponentRange range("qwen4.embedding");
    const auto& g = geometry;
    const auto& tokens = weights.at(kText + "embed_tokens.weight");
    auto* packed = static_cast<std::uint16_t*>(embeddings.data());
    auto* lex = packed + ids.size() * g.width + (decode_inputs ? 128 : 0);
    if (decode_inputs) std::memcpy(packed + g.width, &position, sizeof(position));
    const auto eligible = [](const Bank& b) {
        return b.host_resident && b.packed && !b.row_file && !b.rotation_signs && !b.fields.contains("signs") &&
               b.width % 16 == 0 && !ops::codebook_encoding(b.encoding);
    };
    const bool stage = ids.size() >= 64 && eligible(tokens) && tokens.rows >= g.vocab &&
        std::all_of(shards.begin(),shards.end(),[&](const Bank* b) {
            return eligible(*b) && b->encoding == shards.front()->encoding && b->width == shards.front()->width;
        });
    GatheredRows token_batch(tokens,ids.size(),packed);
    GatheredRows lex_batch(*shards.front(),ids.size()*vocab_offsets.size(),lex);
    std::vector<ops::PackedRows> planes;
    ops::PackedRows token_planes{};
    if (stage) {
        token_planes = tokens.packed_rows();
        for (const Bank* bank : shards) planes.push_back(bank->packed_rows());
    }
    const int per = g.engram_dim / int(vocab_offsets.size());
    // Rows staged during drafting are valid only for this exact proposal prefix and history.
    std::size_t ready = 0;
    if (pregathered && !stage && !decode_inputs && !prefix_graph && pregather_history == history.size() &&
        ids.size() == proposal.size() && ids.size() <= std::size_t(pregather_width)) {
        ready = std::min<std::size_t>(pregathered, ids.size());
        if (!std::equal(ids.begin(), ids.begin() + ready, proposal.begin())) ready = 0;
        // An adaptive proposal can end narrower than staged: move the Engram block to this width.
        if (ready && ids.size() != std::size_t(pregather_width))
            std::memmove(lex, packed + std::size_t(pregather_width) * g.width,
                         ready * g.engram_dim * sizeof(std::uint16_t));
    }
    pregathered = 0;
    // An n-gram reaches back into the history by at most ngrams - 1 tokens. Engram rows may be gathered
    // after this chunk has joined the history, so they read a copy of its tail.
    const auto tail_size = std::min(history.size(), std::size_t(std::max(0, g.ngrams - 1)));
    std::vector<int> previous(history.end() - std::ptrdiff_t(tail_size), history.end());
    const auto engram_rows = [this, ids, previous, planes, lex_batch, lex, per, stage](std::size_t begin, std::size_t end) {
        const auto& g = geometry;
        constexpr std::size_t kTogether = 32;
        for (std::size_t first = begin; first < end; first += kTogether) {
            const auto last = std::min(first + kTogether, end);
            if (!stage) expect_engram_rows(ids, previous, first, last);
            slow_rows.gather((last - first) * vocab_offsets.size(), [&] {
                for (std::size_t i = first; i < last; ++i)
                    each_engram_row(ids, previous, i, [&](int h, std::size_t shard, int row) {
                        if (stage) lex_batch.copy(planes[shard], row, i * vocab_offsets.size() + h);
                        else shards[shard]->host_row(row, lex + i * g.engram_dim + h * per);
                    });
            });
        }
    };
    auto upload_engram = [this, stage, lex_batch, lex, target = ngrams, engram_staging]() mutable {
        if (stage && engram_staging) lex_batch.unpack(engram_staging, target, context.stream());
        else if (stage) lex_batch.unpack(work, target, context.stream());
        else upload(target, lex);
    };
    const auto workers = gather_workers(ids.size());
    const bool defer = defer_engram && !decode_inputs && !prefix_graph && !ready && workers > 1;
    const auto prepare = [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = std::max(begin, ready); i < end; ++i) {
            const auto id = ids[i];
            if (stage) token_batch.copy(token_planes,id,i);
            else tokens.host_row(id, packed + i * g.width);
            if (prefix_graph) {
                CUDA_CHECK(hipMemcpyAsync(input.data, packed, input.bytes() + sizeof(position),
                                           hipMemcpyHostToDevice, context.stream()));
                prefix_graph->launch(exec());
            }
        }
        if (!defer) engram_rows(std::max(begin, ready), end);
    };
    if (workers == 1) {
        prepare(0, ids.size());
    } else {
        // The pool's tasks own the job: this frame returns once the token rows are in, and a deferred
        // gather goes on to the Engram rows.
        abandon_engram();
        const GatherJob::Rows token_rows = prepare;
        const auto job = std::make_shared<GatherJob>(ids.size(), 2 * workers, token_rows, defer ? GatherJob::Rows(engram_rows) : GatherJob::Rows());
        for (std::size_t i = 0; i < workers; ++i) gather_threads().enqueue([job] { job->work(); });
        job->finish_tokens();
        if (defer) {
            engram_job = job;
            engram_upload = upload_engram;
        }
    }
    history.insert(history.end(), ids.begin(), ids.end());
    if (prefix_graph) {
        upload(ngrams, lex);
    } else if (decode_inputs) {
        upload(*decode_inputs, embeddings.data());
    } else {
        if (stage) token_batch.unpack(work,input,context.stream());
        else upload(input, packed);
        if (!defer) upload_engram();
    }
}

void Program::Impl::finish_engram() {
    if (!engram_upload) return;
    const auto job = std::exchange(engram_job, nullptr);
    const auto upload_rows = std::exchange(engram_upload, nullptr);
    job->finish_engram();
    upload_rows();
    // The next chunk may gather into the pinned rows once this upload has read them.
    embedding_uploaded.record(context.stream());
}

// One group of at most eight verification columns through a GDN or attention layer. `prefix` is the number
// of window columns before the group; the GDN snapshots are indexed by it.
void Program::Impl::verify_group(const Tensor& x, const Tensor& pos, int start, int prefix, int count,
                                 Tensor out, const std::string& base, LayerState& state, bool graph_shape) {
    if (state.indexed < 0) {
        gdn(x, base + "linear_attn.", state, out, prefix);
        return;
    }
    if (count == 1) {
        attention(x, base + "self_attn.", state, pos, start, graph_shape, out, false);
        return;
    }
    // Share projection weights while retaining causal KV writes and the single-position sparse
    // indexer for every candidate.
    Tensor verifier_qkv, verifier_attended, verifier_index;
    const auto& g = geometry;
    const auto& index = weights.at(base + "self_attn.indexer.index_qk_proj.weight");
    if (external_verification_width && consistent_decode) {
        verifier_index = project_index(x, base + "self_attn.indexer.index_qk_proj.weight");
    } else if (external_verification_width) {
        // The indexer keys feed sparse selection for every later position, so each column takes the
        // projection of a single token.
        verifier_index = alloc(index.rows, count);
        for (int i = 0; i < count; ++i) {
            const auto row = project(x.slice(1, i, 1), base + "self_attn.indexer.index_qk_proj.weight");
            copy_device(verifier_index.slice(1, i, 1).data, row.data, row.bytes());
        }
    } else if (const int split = qsa_verifier_index_split(index.rows, index.width, count, index.packed)) {
        const auto w = bf_weight(index, {index.width, index.rows});
        verifier_index = alloc(index.rows, count);
        blas_on().batched_vectors(x, w.data, verifier_index, 0, split);
        blas_on().batched_vectors(x, w.data, verifier_index, split, index.rows - split);
    }
    if (!a8_decode && state.attention_output) {
        verifier_attended = alloc(g.attn_heads * g.attn_dim, count);
        verifier_qkv = alloc(state.attention_input.view.n, count);
        ops::detail::pquant_linear(x, state.attention_input.view, verifier_qkv, &work, context.stream());
    }
    const int dense_end = g.selection_budget + g.compression - 1;
    if (protected_kv && verifier_qkv.data && verifier_index.data &&
        (start + count <= dense_end || (start >= dense_end))) {
        // Each query reads only through its own absolute position. Sparse rows are selected with the
        // decode shortlist, which takes at most four columns; a wider group would read through the staged
        // prefill path and no longer match a single-token step.
        const int call = start >= dense_end ? 4 : count;
        for (int first = 0; first < count; first += call) {
            const int n = std::min(call, count - first);
            attention(x.slice(1, first, n), base + "self_attn.", state, pos.slice(0, first, n), start + first,
                      graph_shape, out.slice(1, first, n), false, verifier_qkv.slice(1, first, n),
                      verifier_attended.slice(1, first, n), verifier_index.slice(1, first, n));
        }
    } else {
        for (int i = 0; i < count; ++i)
            attention(x.slice(1, i, 1), base + "self_attn.", state, pos.slice(0, i, 1), start + i, graph_shape,
                      out.slice(1, i, 1), false,
                      verifier_qkv.data ? verifier_qkv.slice(1, i, 1) : Tensor{},
                      verifier_attended.data ? verifier_attended.slice(1, i, 1) : Tensor{},
                      verifier_index.data ? verifier_index.slice(1, i, 1) : Tensor{});
    }
    if (verifier_attended.data)
        ops::detail::pquant_linear(verifier_attended, *state.attention_output, out, &work, context.stream());
}

Tensor Program::Impl::forward(const Tensor& embedding, const Tensor& ngrams, const Tensor& pos, int start,
               std::span<const int> outputs, bool graph_shape,
               const std::function<void(int)>& segment_boundary, const EngramWindow& engram) {
    const auto& g = geometry;
    const int count = embedding.ne[1];
    auto residual = alloc(g.full_width(), count);
    EngramWindow window = engram;
    if (staged_entry(count)) {
        // Layer stages: the previous block's residual streams for these tokens, already in the exchange format.
        CUDA_CHECK(hipMemcpyAsync(residual.data, static_cast<const char*>(stage_rows->data) + stage.in_offset,
                                   residual.bytes(), hipMemcpyHostToDevice, context.stream()));
    } else if (split_first_layer > 0 && count == 1) {
        copy_device(residual.data, split_input.data(), residual.bytes());
    } else {
        stream_expand(embedding, residual, g.streams, exec());
    }
    const std::size_t first_layer = stage.active ? std::size_t(stage.first) : count == 1 ? std::size_t(split_first_layer) : 0;
    StreamUpdate update{alloc(g.width, count), alloc(g.streams, count), false};
    // Over a streamed KV, a chunk's attention layers read their history through staging: the first
    // layer's copy overlaps the layers before it. A chunk without outputs only appends at a final
    // attention layer.
    kv_history_layers = !features.final_rows && outputs.empty() && layers.back().indexed >= 0 ? layers.back().indexed : kv_layers;
    const int dense_limit = g.selection_budget + g.compression - 1;
    if (kv_stream && verification_start < 0 && !graph_shape && count - std::clamp(dense_limit - start, 0, count) > 4) {
        setup_prefill_staging();
        prefetch_prefill(0, start + count, start);
    }
    const auto& experts = weights.residency();
    const bool wide_experts = verification_start < 0 && !graph_shape && !shifter_native::slots::use_ram_expert_slots(count * g.paths);
    const std::remove_cvref_t<decltype(experts)>::SlotDirectory directory(experts, wide_experts, context.stream());
    route_first = wide_experts && !stage.active && !warming && experts.slot_directory_known() && routes_first(count);
    // A state-only tail returns after attention, before its expert reader.
    const auto expert_readers = layers.size() - (!features.final_rows && outputs.empty());
    const bool predict_prefill = stage.active && experts.host_policy_filled() &&
        !prefill_predictions.empty();
    const bool prefetch_experts = wide_experts &&
        (predict_prefill || !routed_stage_prefill()) &&
        !experts.experts_file_backed() && experts.direct_expert_slots() && (experts.slot_directory_known() || stage.active);
    const auto prefetch_covered = [&](std::size_t layer) {
        if (prefetch_experts && layer < expert_readers && owns(layer) && experts.prefill_layer_ram_covered(int(layer)))
            prefetch_wide(int(layer));
    };
    prefetch_covered(first_layer);
    // Chunks of 4,097 to 8,192 tokens run layer-major, as in dev04: the mixers and the experts take the whole chunk; attention and GDN take it
    // as two windows one after the other, with the results of two chunks of one window each.
    const bool windowed = windowed_prefill && verification_start < 0 && !batch_mode &&
        !graph_shape && !segment_boundary && !kv_stream && !stage.active && !chunk_axes.rows.data && count <= 2 * kPrefillWindow;
    const bool layer_major = windowed && count > kPrefillWindow;
    // Where only the last row is read, a final attention layer answers its last 512 rows; those before leave their keys and values.
    // The rows that answer are sparse ones either way, in the same groups of queries.
    const int unread = (count - 512) / 64 * 64;
    const bool answers_last = windowed && !features.final_rows && count >= 1024 && outputs.size() == 1 && outputs[0] == count - 1 &&
        layers.back().indexed >= 0 && start + unread >= dense_limit;
    int dropped = 0;     // rows in front of the final layer's that were left out after its attention
    // Follow the native Qwen3.5 TextRun traversal with Qwen4's two
    // stream mixers and the PLE step at the configured layer.
    // The mixers of a step or a verification window fetch the weights of the projections that follow.
    const bool narrow = count == 1 || (consistent_decode && count <= kExactWide);
    const std::size_t last_layer = stage.active ? std::size_t(stage.last) : layers.size();
    for (std::size_t layer = first_layer; layer < last_layer; ++layer) {
        if (!owns(layer)) continue;
        prefetch_covered(layer + 1);
        auto& state = layers[layer];
        const auto base = prefix(layer);
        if (segment_boundary && (int(layer) == g.ple_layer || int(layer) == g.ple_layer + 1))
            segment_boundary(int(layer));
        if (int(layer) == g.ple_layer) {
            finish_engram();
            if (update.pending) {
                stream_inject(residual, update.value, update.gates, exec());
                update.pending = false;
            }
            if (!window.key.data && count <= 8 && (consistent_decode || (verification_start >= 0 && count == 4))) window = project_engram_window(ngrams, exec());
            ple(residual, ngrams, base + "ple.", window);
        }
        {
            auto scope = work.scope();
            const auto hc = base + "attn_hyper_connection.";
            auto injection = update.gates;
            ops::ProjectionReadAhead read_ahead;
            if (narrow && state.indexed < 0 && state.gdn_output && state.gdn_control_view.n) {
                const auto* input = &weights.at(base + "linear_attn.in_proj_qkv.weight");
                const auto* gate = &weights.at(base + "linear_attn.in_proj_z.weight");
                if (const auto& joined = state.gdn_input.view; joined.qdata) {
                    read_ahead.codes[0] = static_cast<const std::uint8_t*>(joined.qdata);
                    read_ahead.bytes[0] = std::size_t(joined.n) * joined.k;
                } else if (input->packed && gate->packed && !input->host_resident && !gate->host_resident) {
                    read_ahead.codes[0] = input->packed_rows().codes;
                    read_ahead.codes[1] = gate->packed_rows().codes;
                    read_ahead.bytes[0] = ops::code_bytes(input->encoding, input->width) * input->rows;
                    read_ahead.bytes[1] = ops::code_bytes(gate->encoding, gate->width) * gate->rows;
                }
            }
            auto x = mix(residual, hc, &injection, &update, {}, read_ahead);
            if (!batch_mode)
                if (const int tap = features.index(int(layer)); tap >= 0) {
                    // The ring holds 4,096 rows: a longer chunk is written in parts, so that the later rows stay.
                    for (int first = 0; first < count; first += 4096) {
                        const int n = std::min(4096, count - first);
                        record_taps(x.slice(1, first, n), pos.slice(0, first, n),
                                    features.rows_of(active), tap, features.kPositions, exec());
                    }
                }
            const bool state_only = !features.final_rows && outputs.empty() && layer + 1 == layers.size();
            // A verification window is processed in groups of at most eight columns: the shared-projection
            // kernels and the windowed GDN kernels take eight, and the dense multi-query attention does too
            // (sparse attention takes four per call, see verify_group). A GDN layer takes a group on its
            // joined SQ8 paths, or, for other codecs, on the generic projections, which read each packed row
            // once per group. Groups chain through the prefix snapshots, so a group sees the state that
            // follows the columns before it.
            const bool final_answer = answers_last && layer + 1 == layers.size();
            if (layer_major || final_answer) {
                const int silent = final_answer ? unread : 0;
                const std::int8_t* codes = nullptr;         // packed input rows are unpacked once for both windows
                if (layer_major && state.gdn_unpacked.scales.size())
                    codes = unpack_rows({&weights.at(base + "linear_attn.in_proj_qkv.weight"), &weights.at(base + "linear_attn.in_proj_z.weight")});
                for (int first = 0; first < count;) {
                    const int window_end = std::min(count, (first / kPrefillWindow + 1) * kPrefillWindow);
                    const int n = (first < silent ? std::min(silent, window_end) : window_end) - first;
                    auto window_out = update.value.slice(1, first, n);
                    if (state.indexed < 0) gdn(x.slice(1, first, n), base + "linear_attn.", state, window_out, 0, nullptr, codes);
                    else attention(x.slice(1, first, n), base + "self_attn.", state, pos.slice(0, first, n), start + first, graph_shape,
                                   window_out, state_only || first < silent);
                    first += n;
                }
                if (silent) {
                    dropped = silent;
                    residual = residual.slice(1, dropped, count - dropped);
                    update.value = update.value.slice(1, dropped, count - dropped);
                    update.gates = update.gates.slice(1, dropped, count - dropped);
                }
            } else if (verification_start >= 0 && count > 1) {
                constexpr int kGroup = 8;
                for (int first = 0; first < count; first += kGroup) {
                    const int n = std::min(kGroup, count - first);
                    verify_group(x.slice(1, first, n), pos.slice(0, first, n), start + first, first, n,
                                 update.value.slice(1, first, n), base, state, graph_shape);
                }
            } else if (state.indexed < 0) {
                // Consistent execution runs one token as a batch of one row: the fused one-token kernels round differently.
                const bool row = count == 1 && consistent_decode && slot_offsets.size();
                const GdnBatch batch{row ? Tensor(slot_offsets.span(), DType::I64, {sequences}).slice(0, active, 1) : Tensor{},
                                     Tensor{}, 1, 1, nullptr};
                if (row && verification_start >= 0) {
                    // A window of one row leaves the state as it was, and the state after it as the prefix a commit restores.
                    auto step = work.scope();
                    for (const auto& [live, prefixes] : {std::pair{&state.conv, &state.conv_prefixes},
                                                         std::pair{&state.recurrence, &state.recurrence_prefixes}})
                        copy_device(prefixes->data(), live->data(), live->size());
                    gdn(x, base + "linear_attn.", state, update.value, 0, &batch);
                    for (const auto& [live, prefixes] : {std::pair{&state.conv, &state.conv_prefixes},
                                                         std::pair{&state.recurrence, &state.recurrence_prefixes}}) {
                        const auto after = work.alloc_bytes(live->size());
                        copy_device(after.data, live->data(), live->size());
                        copy_device(live->data(), prefixes->data(), live->size());
                        copy_device(prefixes->data(), after.data, live->size());
                    }
                } else gdn(x, base + "linear_attn.", state, update.value, 0, row ? &batch : nullptr);
            }
            else attention(x, base + "self_attn.", state, pos, start, graph_shape, update.value, state_only);
            if (state_only) {
                finish_kv_staging();
                return {};
            }
            update.pending = true;
        }
        {
            auto scope = work.scope();
            const auto hc = base + "mlp_hyper_connection.";
            auto injection = update.gates;
            ops::ProjectionReadAhead read_ahead;
            if (narrow) {
                read_ahead.codes[0] = static_cast<const std::uint8_t*>(state.router.data());
                read_ahead.bytes[0] = state.router.size();
                const std::array<std::string, 2> shared_names{
                    base + "mlp.shared_expert.gate_proj.weight",
                    base + "mlp.shared_expert.up_proj.weight"};
                for (std::size_t i = 0; i < shared_names.size(); ++i) {
                    const auto& bank = weights.at(shared_names[i]);
                    if (bank.packed && !bank.host_resident) {
                        read_ahead.codes[i + 1] = bank.packed_rows().codes;
                        read_ahead.bytes[i + 1] = ops::code_bytes(bank.encoding, bank.width) * bank.rows;
                    }
                }
            }
            auto x = mix(residual, hc, &injection, &update, {}, read_ahead);
            using Clock = std::chrono::steady_clock;
            const bool measure_misses = count == 1 && replay_policy == 5 &&
                std::getenv("SHIFTER_MEASURE_LAYER_MISSES");
            if (measure_misses) context.synchronize();
            const auto started = measure_misses ? Clock::now() : Clock::time_point{};
            if (pass_experts(x, state, injection, residual)) { update.pending = false; continue; }
            moe(x, base + "mlp.", state, update.value, layer + 1 < expert_readers);
            if (measure_misses) {
                context.synchronize();
                const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - started).count();
                const auto report = weights.residency().read_width_one_miss_report(int(layer));
                unsigned misses = 0, helper = 0;
                const auto* ids = report.data() + cuda_slots::kWidthOneRouteReport;
                for (unsigned rank = 0; rank < 8; ++rank)
                    for (int job = 0; job < report[0]; ++job) {
                        if (report[1 + 2 * job] != ids[rank]) continue;
                        misses |= 1u << rank;
                        if (report[2 + 2 * job] == -2) helper |= 1u << rank;
                    }
                std::fprintf(stderr, "layer_miss cuda %zu %u %u %.3f %d %d %d %d %d %d %d %d\n",
                             layer, misses, helper, elapsed, ids[0], ids[1], ids[2], ids[3],
                             ids[4], ids[5], ids[6], ids[7]);
            }
            update.pending = true;
        }
    }
    finish_kv_staging();
    if (staged_exit(count)) {
        // Layer stages: leave the block's residual streams (the pending update folded in) for the next block.
        if (update.pending) {
            stream_inject(residual, update.value, update.gates, exec());
            update.pending = false;
        }
        CUDA_CHECK(hipMemcpyAsync(static_cast<char*>(stage_rows->data) + stage.out_offset, residual.data, residual.bytes(),
                                   hipMemcpyDeviceToHost, context.stream()));
        return {};
    }
    if (features.final_rows && outputs.empty()) {
        stream_inject(residual,update.value,update.gates,exec());
        copy_device(tap_rows(1,count).data,residual.data,residual.bytes());
        return {};
    }
    if (outputs.empty()) return {};
    auto hidden = mix(residual, kText + "hyper_connection_mixer.", nullptr, &update);
    if (head_export_step(count)) {
        CUDA_CHECK(hipMemcpyAsync(head_export, hidden.data, std::size_t(g.width) * 2, hipMemcpyDeviceToHost, context.stream()));
        return {};
    }
    if (features.final_rows) copy_device(tap_rows(1,count).data,residual.data,residual.bytes());
    ComponentRange score_range("qwen4.score");
    if (count == 1 || (verification_start >= 0 && outputs.size() == std::size_t(count)))
        return project(hidden, "lm_head.weight");
    // A single requested row is already contiguous. Its graph needs no
    // captured host read of the request's temporary output indices.
    if (outputs.size() == 1)
        return project(hidden.slice(1, outputs[0] - dropped, 1), "lm_head.weight");
    auto rows = work.alloc(DType::I32, {int(outputs.size())});
    upload(rows, outputs.data());
    auto selected = alloc(g.width, int(outputs.size()));
    gather_columns(hidden, rows, selected, exec());
    return project(selected, "lm_head.weight");
}

// A chunk that attention cannot take in windows, as calls of one window each.
std::vector<float> Program::Impl::execute_by_window(std::span<const int> ids, int start, std::span<const int> outputs,
                                                    int* argmax, void* device_scores, bool queue_prefix) {
    if (!std::is_sorted(outputs.begin(), outputs.end())) throw std::invalid_argument("the output rows of a long Qwen4 chunk must ascend");
    const auto block = stage;
    const std::size_t row_bytes = std::size_t(geometry.full_width()) * sizeof(std::uint16_t);
    std::vector<float> scores;
    std::size_t done = 0;
    for (std::size_t first = 0; first < ids.size(); first += kPrefillWindow) {
        const auto part = ids.subspan(first, std::min<std::size_t>(kPrefillWindow, ids.size() - first));
        std::vector<int> rows;
        for (const int row : outputs.subspan(done))
            if (std::size_t(row) < first + part.size()) rows.push_back(row - int(first));
        if (block.active) {
            stage.in_offset = block.in_offset + first * row_bytes;
            stage.out_offset = block.out_offset + first * row_bytes;
        }
        // Only the last window waits, for all of them.
        const bool queued = queue_prefix || (rows.empty() && verification_start < 0 && first + part.size() < ids.size());
        const auto values = execute(part, start + int(first), rows, rows.empty() || !argmax ? nullptr : argmax + done,
            rows.empty() || !device_scores ? nullptr : static_cast<std::uint16_t*>(device_scores) + done * geometry.vocab, queued);
        scores.insert(scores.end(), values.begin(), values.end());
        done += rows.size();
    }
    return scores;
}

std::vector<float> Program::Impl::execute(std::span<const int> ids, int start, std::span<const int> outputs,
                           int* argmax, void* device_scores, bool queue_prefix) {
    // A later block of a chunk that is already in the history (layer stages) re-enters below the frontier.
    const bool known_chunk = stage.active && ids.size() > 1 && start >= 0 && std::size_t(start) + ids.size() <= history.size();
    if (failed || ids.empty() || ids.size() > std::size_t(chunk) || (start != int(history.size()) && !known_chunk) ||
        (!known_chunk && ids.size() + history.size() > std::size_t(context_size)))
        throw std::invalid_argument("native Qwen4 sequence must extend the committed frontier");
    const auto& g = geometry;
    const int count = int(ids.size());
    if (std::any_of(ids.begin(), ids.end(), [&](int id) { return id < 0 || id >= g.vocab; }) ||
        std::any_of(outputs.begin(), outputs.end(), [&](int row) { return row < 0 || row >= count; }))
        throw std::invalid_argument("invalid Qwen4 input or output indices");
    if (windowed_prefill && count > kPrefillWindow && (kv_stream || stage.active || chunk_media(start, count)))
        return execute_by_window(ids, start, outputs, argmax, device_scores, queue_prefix);
    context.bind_to_current_thread();
    runs.begin(verification_start >= 0 ? KernelRuns::Verify : count == 1 ? KernelRuns::Decode : KernelRuns::Prefill);
    // Multi-token prediction adapts once per round, before its draft. Ordinary decode adapts here.
    if (count == 1 && !mtp_depth && !stage.active) adapt_experts();
    auto& residency = weights.residency();
    const bool compact_enabled = compact_layer_decode || std::getenv("SHIFTER_CUDA_COMPACT_DECODE");
    const bool compact = replay_policy == 5 && count == 1 && g.paths == 8 && g.experts >= 20 &&
        !mtp_depth && verification_start < 0 &&
        split_first_layer > 0 && compact_enabled;
    if (compact != residency.compact_decode() &&
        residency.set_compact_decode(compact, context.stream(), retain_wide_expert_staging)) {
        clear_graphs();
        if (compact_enabled)
            report(tuning.diagnostics, LogLevel::Info, "Qwen4 decode expert staging: %s\n", compact ? "compact" : "wide");
    }
    reserve_workspace(count);
    ensure_pages(start + count);
    ++begun;
    if (count > 64 && !warming) adapt_seed = true;
    work.reset();
    state_dirty = true;
    index_extent = std::max(index_extent, start + count);
    // A prefill chunk wider than the slot's verifier taps borrows the shared tap scratch.
    const std::size_t tap_row = std::size_t(geometry.full_width()) * 2;
    const bool borrow_taps = features.final_rows && tap_scratch.size() && std::size_t(count + 1) * tap_row > taps.size();
    if (borrow_taps) {
        std::swap(taps, tap_scratch);
        copy_device(taps.data(), tap_scratch.data(), tap_row);
    }
    struct TapReturn {
        Impl* self; bool engaged; std::size_t bytes;
        ~TapReturn() {
            if (!engaged) return;
            try { self->copy_device(self->tap_scratch.data(), self->taps.data(), bytes); } catch (...) {}
            std::swap(self->taps, self->tap_scratch);
        }
    } tap_return{this, borrow_taps, tap_row};
    try {
        const int dense_limit = g.selection_budget + g.compression - 1;
        const bool verifier = verification_start >= 0;
        const bool crosses_boundary = start < dense_limit && start + count > dense_limit;
        const bool host_experts = tuning.cpu_expert_misses && !(graph_enabled && replay_policy>=4 && mapped_expert_request && replay_split) && weights.residency().direct_expert_slots()
            && !weights.residency().experts_file_backed() && count == 1;
        const bool static_decode = graph_enabled && !host_experts && count <= 8 && !crosses_boundary &&
            (start < dense_limit || index_block_capacity(start+1) == index_block_capacity(start+count)) &&
            (verifier || (count == 1 && (outputs.size() == 1 || staged_exit(count))));
        const bool sparse = (start + count) / g.compression > g.selection_budget / g.compression;
        DecodeReplay* replay = static_decode
            ? &graph_entry(decode, {active, count, sparse ? index_block_capacity(start+count) : 0, verifier,
                                    stage.first, stage.last, stage.in_offset, stage.out_offset})
            : nullptr;
        // Reuse the common fresh-prompt shape without retaining a graph for
        // every possible request length. Inputs are uploaded before replay.
        // Tiered prefill can issue expert copies on a separate stream.
        const auto* images = chunk_media(start, count);
        if (images && (count < 2 || verifier || !device_shards.empty()))
            throw std::invalid_argument("a prompt chunk with images needs the prefill path");
        const bool static_prefill = graph_enabled && !images && !weights.residency().experts_tiered() &&
            !replay_policy && !verifier && start == 0 && !(stage.active && count > 1) &&
            count > 1 && count <= dense_limit && outputs.size() == 1 &&
            outputs[0] == count - 1;
        // A replay in segments split around PLE: the first layers run while the Engram rows are gathered
        // (by more than one worker: otherwise the extra launches cost more than they hide).
        const bool ple_segments = device_shards.empty() && g.ple_layer > 0 && !(count == 1 && (split_first_layer > 0 || staged_entry(count))) && g.ple_layer + 1 < int(layers.size()) &&
            ((static_decode && !verifier && !mtp_depth) || (static_prefill && gather_workers(count) > 1));
        if (static_prefill) {
            auto& entry = graph_entry(prefill_replays, active);
            if (entry.first != count) entry = {count, DecodeReplay{}};
            replay = &entry.second;
        }
        GraphSegment* early_prefix = replay && replay->prefix_graph.executable.ready()
            ? &replay->prefix_graph : nullptr;
        Tensor embedding, ngrams, pos;
        const int embedding_bytes = g.width * sizeof(std::uint16_t);
        const int engram_bytes = g.engram_dim * sizeof(std::uint16_t);
        const bool packed_decode_input = count == 1 && verification_start < 0
            && embedding_bytes % 256 == 0 && engram_bytes % 256 == 0;
        // The main stream orders device work. A queued prefill or a device
        // score result can return before the pinned input upload completes.
        // Wait for that copy before the host overwrites the shared input rows.
        if (embedding_upload_pending) {
            embedding_uploaded.synchronize();
            embedding_upload_pending = false;
        }
        const bool follows_input_stage = count == 1 && (staged_entry(count) || (split_first_layer > 0 && split_first_layer > g.ple_layer))
            && !mtp_depth && !verifier;
        if (!device_shards.empty()) {
            // A single real input window shares the batched draft gatherer.
            // Column zero is pending, later columns are already vocabulary IDs.
            embedding = alloc(g.width, count);
            ngrams = alloc(g.engram_dim, count);
            pos = work.alloc(DType::I32, {count});
            std::vector<int> positions(count);
            std::iota(positions.begin(), positions.end(), start);
            upload(pos, positions.data());
            const auto scratch = work.scope();
            std::vector<int> controls{start >= 2 ? history[start - 2] : g.eos,
                                      start ? history[start - 1] : g.eos, start};
            controls.insert(controls.end(), ids.begin(), ids.end());
            auto packed = work.alloc(DType::I32, {count + 3});
            upload(packed, controls.data());
            const auto* values = static_cast<const int*>(packed.data);
            const auto layout = raw_layout(count, nullptr);
            auto* rows = static_cast<unsigned char*>(work.alloc_bytes(layout.bytes).data);
            const RowBatch batch{values + 3, values + 4, values, values + 2, 1, 1, count, 0,
                                 rows, rows + layout.lex_offset};
            auto tables = row_tables;
            tables.proposal_ids = nullptr;
            CUDA_CHECK(gather_packed_columns(tables, batch, context.stream()));
            materialize_staged(rows, count, embedding, ngrams);
            history.insert(history.end(), ids.begin(), ids.end());
        } else if (follows_input_stage) {
            // The earlier stage already applied the embedding and Engram
            // inputs to the incoming residual. This stage needs only position.
            embedding = alloc(g.width, count);
            ngrams = alloc(g.engram_dim, count);
            pos = work.alloc(DType::I32, {count});
            upload(pos, &start);
            history.push_back(ids.front());
        } else if (packed_decode_input) {
            const int position_offset = embedding_bytes;
            const int engram_offset = embedding_bytes + 256;
            const int input_bytes = engram_offset + engram_bytes;
            const auto storage = work.alloc_bytes(input_bytes);
            const Tensor inputs(storage, DType::U8, {input_bytes});
            embedding = Tensor(storage, DType::BF16, {g.width, 1});
            ngrams = Tensor(storage.subspan(engram_offset), DType::BF16, {g.engram_dim, 1});
            pos = Tensor(storage.subspan(position_offset), DType::I32, {1});
            prepare_embeddings(ids, embedding, ngrams, &inputs, start, early_prefix);
        } else {
            embedding = alloc(g.width, count);
            ngrams = alloc(g.engram_dim, count);
            // A prefill replay uploads its Engram rows between segments, after its graphs have taken the
            // arena: their staging is one of its inputs, at the same place when it is captured.
            void* engram_staging = static_prefill && ple_segments
                ? work.alloc_bytes(engram_staging_bytes(count)).data : nullptr;
            const bool segmented = static_prefill && ple_segments && replay->graph.executable.ready() &&
                replay->prefix_graph.executable.ready();
            if (staged_entry(count)) {
                // Whoever reads the final rows pairs them with the embeddings, also of a stage that starts at a split.
                if (features.final_rows) {
                    auto* rows = static_cast<std::uint16_t*>(embeddings.data());
                    for (int i = 0; i < count; ++i)
                        token_bank->host_row(ids[i], rows + std::size_t(i) * g.width);
                    upload(embedding, rows);
                }
                // A chunk joins the history at its first block on this side.
                if (start == int(history.size())) history.insert(history.end(), ids.begin(), ids.end());
            } else prepare_embeddings(ids, embedding, ngrams, nullptr, 0, nullptr, !replay || segmented, engram_staging);
            pos = work.alloc(DType::I32, {count});
            std::vector<int> positions(count);
            std::iota(positions.begin(), positions.end(), start);
            upload(pos, positions.data());
        }
        struct AxesReset { ChunkAxes& axes; ~AxesReset() { axes = {}; } } axes_reset{chunk_axes};
        if (images) {
            overlay_media(*images, start, embedding);
            chunk_axes = make_axes(*images, start, count);
        }
        if (queue_prefix || device_scores) {
            embedding_uploaded.record(context.stream());
            embedding_upload_pending = true;
        }
        EngramWindow engram;
        if (count == 1 && verification_start < 0 && !ple_segments && !engram_job && !engram_upload) engram = engram_ahead(ngrams, false);
        auto evaluate = [&]() -> std::vector<float> {
            const auto scratch = work.scope();
            Tensor head;
            if (replay && replay->warmed) {
                if (!replay->graph.executable.ready()) {
                    if (ple_segments) {
                        // Submit the first layers while the driver prepares the rest of the replay.
                        join_kv_persist();
                        std::optional<DecodeGraphCapture> capture;
                        capture.emplace(context.stream());
                        const auto split = [&](int layer) {
                            auto& segment = layer == g.ple_layer ? replay->prefix_graph : replay->engram_graph;
                            segment.definition = capture->finish();
                            capture.emplace(context.stream());
                        };
                        replay->scores = forward(embedding, ngrams, pos, start, outputs, true, split, engram);
                        replay->graph.definition = capture->finish();
                        for (auto* segment : {&replay->prefix_graph, &replay->engram_graph, &replay->graph}) {
                            // A stage that ends at the PLE layer has no boundary behind it: that layer is the last graph.
                            if (segment == &replay->engram_graph && !segment->definition.ready()) continue;
                            segment->executable.instantiate(segment->definition);
                            segment->executable.upload(context.stream());
                        }
                    } else {
                        prepare_graph(replay->graph, [&] {
                            replay->scores = forward(embedding, ngrams, pos, start, outputs, static_decode, {}, engram);
                        });
                    }
                }
                if ((!early_prefix || !packed_decode_input) && replay->prefix_graph.executable.ready())
                    launch_graph(replay->prefix_graph);
                finish_engram();
                if (replay->engram_graph.executable.ready()) launch_graph(replay->engram_graph);
                launch_graph(replay->graph);
                head = replay->scores;
            } else {
                head = forward(embedding, ngrams, pos, start, outputs, static_decode, {}, engram);
                finish_engram();   // forward uploads them at PLE
                if (replay) replay->warmed = true;
            }
            if (device_scores) {
                if (head.data) copy_device(device_scores, head.data, head.bytes());
                if (prefill_queued) context.synchronize();
                return {};
            }
            if (head_export_step(count)) {
                export_scored = false;
                if (export_stop > export_first) {
                    CUDA_CHECK(hipEventRecord(export_ready, context.stream()));
                    queue_head_best({head_export, std::size_t(g.width)}, export_first, export_stop, export_best);
                    CUDA_CHECK(hipEventSynchronize(export_ready));
                    export_scored = true;
                    return {};
                }
                context.synchronize();
                return {};
            }
            if (argmax) {
                auto tokens = work.alloc(DType::I32, {static_cast<int>(outputs.size())});
                ops::argmax(head, tokens, g.vocab, exec());
                CUDA_CHECK(hipMemcpyAsync(argmax, tokens.data, tokens.bytes(), hipMemcpyDeviceToHost, context.stream()));
                context.synchronize();
                return {};
            }
            if (queue_prefix) return {};
            std::vector<std::uint16_t> bf16_scores(outputs.size() * g.vocab);
            if (head.data)
                CUDA_CHECK(hipMemcpyAsync(bf16_scores.data(), head.data, head.bytes(), hipMemcpyDeviceToHost, context.stream()));
            context.synchronize();
            std::vector<float> scores(bf16_scores.size());
            std::transform(bf16_scores.begin(), bf16_scores.end(), scores.begin(), [](auto x) {
                return std::bit_cast<float>(std::uint32_t(x) << 16);
            });
            return scores;
        };
        auto scores=evaluate();
        if (replay_policy == 5) host_policy_boundary(count);
        if (!graph_enabled && replay_policy >= 2 && replay_policy < 5 && count == 1)
            CUDA_CHECK(hipStreamSynchronize(stage_stream.stream()));
        if (mapped_expert_request && cpu_miss_workspace && cpu_miss_workspace->service)
            cpu_miss_workspace->service->check();
        if (async_expert_replay && cpu_miss_workspace) {
            context.synchronize();
            if (cpu_miss_workspace->failure) std::rethrow_exception(cpu_miss_workspace->failure);
        }
        prefill_queued = queue_prefix;
        if (verifier) {
            // The arena stays live until commit or abort, including asynchronous sampling.
            verifier_embeddings = embedding;
            verifier_positions = pos;
        } else if (features.queued) {
            chunk_axes = {};
            features.queued(embedding, start);
        }
        if (!verifier) write_committed_pages(start, start + count);
        return scores;
    } catch (...) {
        abandon_engram();
        failed = true;
        throw;
    }
}

} // namespace shifter_native::models::qwen4_moe
