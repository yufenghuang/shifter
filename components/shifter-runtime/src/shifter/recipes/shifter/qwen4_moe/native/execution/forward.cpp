#include "shifter/recipes/shifter/qwen4_moe/native/program_impl.h"

#include <latch>

namespace shifter_native::models::qwen4_moe {

auto Program::Impl::project_engram_window(const Tensor& ngrams, CudaExecutionView execution) -> EngramWindow {
    const auto base = prefix(geometry.ple_layer) + "ple.";
    const auto& key = weights.at(base + "key_proj.weight");
    const auto& value = weights.at(base + "value_proj.weight");
    const auto supported = [&](const Bank& bank) {
        return !bank.packed && !bank.host_resident && bank.at("weight").dtype == DType::BF16 &&
               bank.width == ngrams.ne[0] && supports_engram_projection_window(
                   execution.capabilities(), bank.width, bank.rows);
    };
    if (!supported(key) || !supported(value)) return {};
    ComponentRange range("qwen4.engram");
    binding_observations.record(FusedPath::EngramFour);
    EngramWindow window{alloc(key.rows, 4), alloc(value.rows, 4)};
    auto run = [&](const Bank& bank, Tensor& out) {
        engram_project_four(ngrams, raw(bank, {bank.width, bank.rows}), out, execution);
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
    const auto& g = geometry;
    auto scope = work.scope();
    if (!window.key.data) binding_observations.record(FusedPath::EngramSeparate);
    auto key = window.key.data ? window.key.slice(1, column, 1) : project(ngrams, base + "key_proj.weight");
    auto value = window.value.data ? window.value.slice(1, column, 1) : project(ngrams, base + "value_proj.weight");
    auto nk = normalize_streams(key, base + "norm_key.weight");
    auto nq = normalize_streams(residual, base + "norm_query.weight");
    auto gate = alloc(g.full_width(), residual.ne[1]);
    add_ple(nk, nq, value, gate, residual.ne[1], exec());
    auto norm = normalize_streams(gate, base + "norm_conv.weight");
    auto convolution = bf_weight(base + "conv1d.weight", {g.ple_taps, g.full_width()});
    const int previous = (g.ple_taps - 1) * g.ngrams;
    Tensor state(ple_state.span(), DType::BF16, {g.full_width(), previous});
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
    std::array<int, 3> recent{id, g.eos, g.eos};
    for (int n = 1; n < g.ngrams; ++n) {
        const auto index = std::ptrdiff_t(i) - n;
        if (index < -std::ptrdiff_t(previous.size())) break;
        const int token = index >= 0 ? ids[index] : previous[previous.size() + index];
        if (token == g.eos) break;
        recent[n] = token;
    }
    std::uint64_t hash = std::uint64_t(recent[0]) * std::uint64_t(mult[0]);
    for (int n = 1; n < g.ngrams; ++n) {
        hash ^= std::uint64_t(recent[n]) * std::uint64_t(mult[n]);
        for (int head = 0; head < g.ngram_heads; ++head) {
            const int h = (n - 1) * g.ngram_heads + head;
            auto offset = std::bit_cast<std::int64_t>(hash) % vocab_sizes[h];
            if (offset < 0) offset += vocab_sizes[h];
            const auto row = vocab_offsets[h] + offset;
            const auto shard = std::upper_bound(shard_offsets.begin(), shard_offsets.end(), row) -
                               shard_offsets.begin() - 1;
            shards[shard]->host_row(int(row - shard_offsets[shard]), lex + i * g.engram_dim + h * per);
        }
    }
}

void Program::Impl::pregather_verifier(int verify_count) {
    auto* packed = static_cast<std::uint16_t*>(embeddings.data());
    auto* lex = packed + std::size_t(verify_count) * geometry.width;
    if (pregathered == 0) pregather_history = history.size();
    for (; pregathered < int(proposal.size()); ++pregathered)
        gather_host_rows(proposal, pregathered, packed, lex);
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
        for (std::size_t i = begin; i < end; ++i) {
            std::array<int, 3> recent{ids[i], g.eos, g.eos};
            for (int n = 1; n < g.ngrams; ++n) {
                const auto index = std::ptrdiff_t(i) - n;
                if (index < -std::ptrdiff_t(previous.size())) break;
                const int token = index >= 0 ? ids[index] : previous[previous.size() + index];
                if (token == g.eos) break;
                recent[n] = token;
            }
            std::uint64_t hash = std::uint64_t(recent[0]) * std::uint64_t(mult[0]);
            for (int n = 1; n < g.ngrams; ++n) {
                hash ^= std::uint64_t(recent[n]) * std::uint64_t(mult[n]);
                for (int head = 0; head < g.ngram_heads; ++head) {
                    const int h = (n - 1) * g.ngram_heads + head;
                    auto offset = std::bit_cast<std::int64_t>(hash) % vocab_sizes[h];
                    if (offset < 0) offset += vocab_sizes[h];
                    const auto row = vocab_offsets[h] + offset;
                    const auto shard = std::upper_bound(shard_offsets.begin(), shard_offsets.end(), row) -
                                       shard_offsets.begin() - 1;
                    if (stage) lex_batch.copy(planes[shard],row-shard_offsets[shard],i*vocab_offsets.size()+h);
                    else shards[shard]->host_row(int(row - shard_offsets[shard]), lex + i * g.engram_dim + h * per);
                }
            }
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
                CUDA_CHECK(cudaMemcpyAsync(input.data, packed, input.bytes() + sizeof(position),
                                           cudaMemcpyHostToDevice, context.stream()));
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
        auto job = std::make_shared<GatherJob>(std::ptrdiff_t(workers));
        const std::function<void(std::size_t, std::size_t)> token_rows = prepare;
        job->token_rows = &token_rows;
        if (defer) job->engram_rows = engram_rows;
        for (std::size_t i = 0; i < workers; ++i) {
            gather_threads().enqueue([job, n = ids.size(), workers, i] {
                const auto begin = i * n / workers, end = (i + 1) * n / workers;
                bool tokens_ok = false;
                try {
                    (*job->token_rows)(begin, end);
                    tokens_ok = true;
                } catch (...) {
                    job->fail(job->token_failure);
                }
                job->tokens.count_down();
                if (tokens_ok && job->engram_rows) {
                    try {
                        job->engram_rows(begin, end);
                    } catch (...) {
                        job->fail(job->engram_failure);
                    }
                }
                job->done.count_down();
            });
        }
        job->tokens.wait();
        if (job->token_failure) {
            job->done.wait();
            std::rethrow_exception(job->token_failure);
        }
        if (defer) {
            engram_job = std::move(job);
            engram_upload = upload_engram;
        } else {
            job->done.wait();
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
    job->done.wait();
    const auto upload_rows = std::exchange(engram_upload, nullptr);
    if (job->engram_failure) std::rethrow_exception(job->engram_failure);
    upload_rows();
    // The next chunk may gather into the pinned rows once this upload has read them.
    embedding_uploaded.record(context.stream());
}

Tensor Program::Impl::forward(const Tensor& embedding, const Tensor& ngrams, const Tensor& pos, int start,
               std::span<const int> outputs, bool graph_shape,
               const std::function<void(int)>& segment_boundary) {
    const auto& g = geometry;
    const int count = embedding.ne[1];
    auto residual = alloc(g.full_width(), count);
    EngramWindow window{};
    stream_expand(embedding, residual, g.streams, exec());
    StreamUpdate update{alloc(g.width, count), alloc(g.streams, count), false};
    // Over a streamed KV, a chunk's attention layers read their history through staging: the first
    // layer's copy overlaps the layers before it. A chunk without outputs only appends at a final
    // attention layer.
    kv_history_layers = !mtp_depth && outputs.empty() && layers.back().indexed >= 0 ? layers.back().indexed : kv_layers;
    const int dense_limit = g.selection_budget + g.compression - 1;
    if (kv_stream && verification_start < 0 && !graph_shape && count - std::clamp(dense_limit - start, 0, count) > 4) {
        setup_prefill_staging();
        prefetch_prefill(0, start + count, start);
    }
    // Follow the native Qwen3.5 TextRun traversal with Qwen4's two
    // stream mixers and the PLE step at the configured layer.
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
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
            if (verification_start >= 0 && count == 4) window = project_engram_window(ngrams, exec());
            ple(residual, ngrams, base + "ple.", window);
        }
        {
            auto scope = work.scope();
            const auto hc = base + "attn_hyper_connection.";
            auto injection = update.gates;
            ops::ProjectionReadAhead read_ahead;
            if (count == 1 && state.indexed < 0 && state.gdn_output && state.gdn_control_weights.size()) {
                const auto* input = &weights.at(base + "linear_attn.in_proj_qkv.weight");
                const auto* gate = &weights.at(base + "linear_attn.in_proj_z.weight");
                if (input->packed && gate->packed && !input->host_resident && !gate->host_resident) {
                    read_ahead.codes[0] = input->packed_rows().codes;
                    read_ahead.codes[1] = gate->packed_rows().codes;
                    read_ahead.bytes[0] = ops::code_bytes(input->encoding, input->width) * input->rows;
                    read_ahead.bytes[1] = ops::code_bytes(gate->encoding, gate->width) * gate->rows;
                }
            }
            auto x = mix(residual, hc, &injection, &update, {}, read_ahead);
            const bool state_only = !mtp_depth && outputs.empty() && layer + 1 == layers.size();
            // A GDN layer takes the whole window: on its joined SQ8 paths, or, for other codecs,
            // on the generic projections, which read each packed row once per window.
            const bool gdn_window = state.indexed < 0 && count <= 4;
            if (verification_start >= 0 && count > 1 && !gdn_window) {
                // Share projection weights while retaining causal KV writes and
                // the single-position sparse indexer for every candidate.
                Tensor verifier_qkv, verifier_attended, verifier_index;
                if (state.indexed >= 0) {
                    const auto& index = weights.at(base + "self_attn.indexer.index_qk_proj.weight");
                    if (const int split = qsa_verifier_index_split(index.rows, index.width, count, index.packed)) {
                        const auto w = bf_weight(index, {index.width, index.rows});
                        verifier_index = alloc(index.rows, count);
                        blas_on().batched_vectors(x, w.data, verifier_index, 0, split);
                        blas_on().batched_vectors(x, w.data, verifier_index, split, index.rows - split);
                    }
                }
                if (state.indexed >= 0 && count <= 4 && !a8_decode && state.attention_output) {
                    verifier_attended = alloc(g.attn_heads * g.attn_dim, count);
                    verifier_qkv = alloc(state.attention_input.view.n, count);
                    ops::detail::pquant_linear(x, state.attention_input.view, verifier_qkv,
                                              &work, context.stream());
                }
                const int dense_end = g.selection_budget + g.compression - 1;
                if (protected_kv && verifier_qkv.data && verifier_index.data &&
                    (start + count <= dense_end || (start >= dense_end))) {
                    // Each query reads only through its own absolute position.
                    attention(x, base+"self_attn.", state, pos, start, graph_shape, update.value,
                              false, verifier_qkv, verifier_attended, verifier_index);
                } else {
                    for (int i = 0; i < count; ++i) {
                        auto column = x.slice(1,i,1);
                        auto destination = update.value.slice(1,i,1);
                        if (state.indexed < 0) gdn(column,base+"linear_attn.",state,destination,i);
                        else attention(column,base+"self_attn.",state,pos.slice(0,i,1),start+i,graph_shape,
                                       destination,false,verifier_qkv.data ? verifier_qkv.slice(1,i,1) : Tensor{},
                                       verifier_attended.data ? verifier_attended.slice(1,i,1) : Tensor{},
                                       verifier_index.data ? verifier_index.slice(1,i,1) : Tensor{});
                    }
                }
                if (verifier_attended.data)
                    ops::detail::pquant_linear(verifier_attended, *state.attention_output, update.value,
                                              &work, context.stream());
            } else if (state.indexed < 0) gdn(x, base + "linear_attn.", state, update.value);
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
            if (count == 1) {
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
            moe(x, base + "mlp.", state, update.value);
            update.pending = true;
        }
    }
    finish_kv_staging();
    if (mtp_depth && outputs.empty()) {
        stream_inject(residual,update.value,update.gates,exec());
        copy_device(tap_rows(1,count).data,residual.data,residual.bytes());
        return {};
    }
    if (outputs.empty()) return {};
    auto hidden = mix(residual, kText + "hyper_connection_mixer.", nullptr, &update);
    if (mtp_depth) copy_device(tap_rows(1,count).data,residual.data,residual.bytes());
    ComponentRange score_range("qwen4.score");
    if (count == 1 || (verification_start >= 0 && outputs.size() == std::size_t(count)))
        return project(hidden, "lm_head.weight");
    // A single requested row is already contiguous. Its graph needs no
    // captured host read of the request's temporary output indices.
    if (outputs.size() == 1)
        return project(hidden.slice(1, outputs[0], 1), "lm_head.weight");
    auto rows = work.alloc(DType::I32, {int(outputs.size())});
    upload(rows, outputs.data());
    auto selected = alloc(g.width, int(outputs.size()));
    gather_columns(hidden, rows, selected, exec());
    return project(selected, "lm_head.weight");
}

std::vector<float> Program::Impl::execute(std::span<const int> ids, int start, std::span<const int> outputs,
                           int* argmax, void* device_scores, bool queue_prefix) {
    if (failed || ids.empty() || ids.size() > std::size_t(chunk) || start != int(history.size()) ||
        ids.size() + history.size() > std::size_t(context_size))
        throw std::invalid_argument("native Qwen4 sequence must extend the committed frontier");
    const auto& g = geometry;
    const int count = int(ids.size());
    if (std::any_of(ids.begin(), ids.end(), [&](int id) { return id < 0 || id >= g.vocab; }) ||
        std::any_of(outputs.begin(), outputs.end(), [&](int row) { return row < 0 || row >= count; }))
        throw std::invalid_argument("invalid Qwen4 input or output indices");
    context.bind_to_current_thread();
    reserve_workspace(count);
    ensure_pages(start + count);
    if (count > 64 && !warming) adapt_seed = true;
    work.reset();
    state_dirty = true;
    index_extent = std::max(index_extent, start + count);
    // A prefill chunk wider than the slot's verifier taps borrows the shared tap scratch.
    const std::size_t tap_row = std::size_t(geometry.full_width()) * 2;
    const bool borrow_taps = mtp_depth && tap_scratch.size() && std::size_t(count + 1) * tap_row > taps.size();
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
        const bool static_decode = graph_enabled && count <= 8 && !crosses_boundary &&
            (start < dense_limit || index_block_capacity(start+1) == index_block_capacity(start+count)) &&
            (verifier || (count == 1 && outputs.size() == 1));
        const bool sparse = (start + count) / g.compression > g.selection_budget / g.compression;
        DecodeReplay* replay = static_decode
            ? &graph_entry(decode, {active, count, sparse ? index_block_capacity(start+count) : 0, verifier})
            : nullptr;
        // Reuse the common fresh-prompt shape without retaining a graph for
        // every possible request length. Inputs are uploaded before replay.
        const bool static_prefill = graph_enabled && !mtp_depth && !verifier && start == 0 &&
            count > 1 && count <= dense_limit && outputs.size() == 1 &&
            outputs[0] == count - 1;
        // A replay in segments split around PLE: the first layers run while the Engram rows are gathered
        // (by more than one worker: otherwise the extra launches cost more than they hide).
        const bool ple_segments = g.ple_layer > 0 && g.ple_layer + 1 < int(layers.size()) &&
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
        // The main stream orders device work. Only the pinned source must
        // finish uploading before the host can gather the next chunk into it.
        if (prefill_queued) embedding_uploaded.synchronize();
        if (packed_decode_input) {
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
            prepare_embeddings(ids, embedding, ngrams, nullptr, 0, nullptr, !replay || segmented, engram_staging);
            pos = work.alloc(DType::I32, {count});
            std::vector<int> positions(count);
            std::iota(positions.begin(), positions.end(), start);
            upload(pos, positions.data());
        }
        if (queue_prefix) embedding_uploaded.record(context.stream());
        auto evaluate = [&]() -> std::vector<float> {
            const auto scratch = work.scope();
            Tensor head;
            if (replay && replay->warmed) {
                if (!replay->graph.executable.ready()) {
                    if (ple_segments) {
                        // Submit the first layers while the driver prepares the rest of the replay.
                        std::optional<DecodeGraphCapture> capture;
                        capture.emplace(context.stream());
                        const auto split = [&](int layer) {
                            auto& segment = layer == g.ple_layer ? replay->prefix_graph : replay->engram_graph;
                            segment.definition = capture->finish();
                            capture.emplace(context.stream());
                        };
                        replay->scores = forward(embedding, ngrams, pos, start, outputs, true, split);
                        replay->graph.definition = capture->finish();
                        for (auto* segment : {&replay->prefix_graph, &replay->engram_graph, &replay->graph}) {
                            segment->executable.instantiate(segment->definition);
                            segment->executable.upload(context.stream());
                        }
                    } else {
                        prepare_graph(replay->graph, [&] {
                            replay->scores = forward(embedding, ngrams, pos, start, outputs, static_decode);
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
                head = forward(embedding, ngrams, pos, start, outputs, static_decode);
                finish_engram();   // forward uploads them at PLE
                if (replay) replay->warmed = true;
            }
            if (device_scores) {
                if (head.data) copy_device(device_scores, head.data, head.bytes());
                if (prefill_queued) context.synchronize();
                return {};
            }
            if (argmax) {
                auto token = work.alloc(DType::I32, {1});
                ops::argmax(head, token, g.vocab, exec());
                CUDA_CHECK(cudaMemcpyAsync(argmax, token.data, sizeof(int), cudaMemcpyDeviceToHost, context.stream()));
                context.synchronize();
                return {};
            }
            if (queue_prefix) return {};
            std::vector<std::uint16_t> bf16_scores(outputs.size() * g.vocab);
            if (head.data)
                CUDA_CHECK(cudaMemcpyAsync(bf16_scores.data(), head.data, head.bytes(), cudaMemcpyDeviceToHost, context.stream()));
            context.synchronize();
            std::vector<float> scores(bf16_scores.size());
            std::transform(bf16_scores.begin(), bf16_scores.end(), scores.begin(), [](auto x) {
                return std::bit_cast<float>(std::uint32_t(x) << 16);
            });
            return scores;
        };
        auto scores=evaluate();
        prefill_queued = queue_prefix;
        if (verifier) {
            // The arena stays live until commit or abort, including asynchronous sampling.
            verifier_embeddings = embedding;
            verifier_positions = pos;
        } else if (mtp_depth) {
            extend_mtp_cache(embedding,start);
            context.synchronize();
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
