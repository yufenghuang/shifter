#include "shifter/kernels/cuda/linear_attention/gated_delta_net/replay/launch.h"
#include "shifter/recipes/shifter/qwen4_moe/native/program_impl.h"

namespace shifter_native::models::qwen4_moe {

Tensor Program::Impl::mtp_block(const Tensor& embedding, const Tensor& prior, const Tensor& pos,
                 int start, bool kv_only, bool stationary_shape) {
    const auto& g=geometry;
    const int n=embedding.ne[1];
    auto emb_norm=alloc(g.width,n);
    ops::rmsnorm(embedding,bf_weight("mtp.pre_fc_norm_embedding.weight",{g.width}),
                 g.eps,true,emb_norm,exec());
    auto projected=project(emb_norm,"mtp.fc_embedding.weight");
    auto norm=alloc(g.full_width(),n);
    ops::rmsnorm(prior,bf_weight("mtp.pre_fc_norm_hidden.weight",{g.full_width()}),
                 g.eps,true,norm,exec());
    auto streams=project(norm.view({g.width,g.streams*n}),"mtp.fc_hidden.weight").view({g.full_width(),n});
    auto broadcast=alloc(g.full_width(),n);
    stream_expand(projected,broadcast,g.streams,exec());
    add_rows(streams,broadcast,exec());
    StreamUpdate update{alloc(g.width,n),alloc(g.streams,n),false};
    const std::string base="mtp.layers.0.";
    auto x=mix(streams,base+"attn_hyper_connection.",&update.gates);
    attention(x,base+"self_attn.",draft_layer,pos,start,stationary_shape,update.value,kv_only);
    if (kv_only) return {};
    update.pending=true;
    x=mix(streams,base+"mlp_hyper_connection.",&update.gates,&update);
    moe(x,base+"mlp.",draft_layer,update.value);
    update.pending=true;
    auto hidden=mix(streams,"mtp.hyper_connection_mixer.",nullptr,&update);
    copy_device(draft_hidden.span().data,streams.data,streams.bytes());
    return project(hidden, proposal_ids.empty() ? "lm_head.weight" : "mtp.proposal_head.weight");
}

void Program::Impl::extend_mtp_cache(const Tensor& embedding,int start, bool first_cached, Tensor pos) {
    const int count=embedding.ne[1], skip=(start==0 || first_cached) ? 1 : 0;
    const int n=count-skip;
    if (n) {
        if (!pos.data) {
            pos=work.alloc(DType::I32,{n});
            std::vector<int> positions(n);
            std::iota(positions.begin(),positions.end(),start+skip-1);
            upload(pos,positions.data());
        }
        mtp_block(embedding.slice(1,skip,n),tap_rows(skip,n),pos,start+skip-1,true);
    }
    auto last=tap_rows(count,1);
    copy_device(taps.span().data,last.data,last.bytes());
}

std::vector<int> Program::Impl::draft(int pending,int count) {
    if (!mtp_depth || failed || history.empty() || drafting || count<0 || count>mtp_depth ||
        pending<0 || pending>=geometry.vocab || history.size()+count+1>std::size_t(context_size))
        throw std::invalid_argument("invalid Qwen4 MTP proposal");
    context.bind_to_current_thread();
    reserve_workspace(1);
    adapt_experts();
    ensure_pages(int(history.size()) + count);
    drafting=true;
    proposal={pending};
    pregathered=0; pregather_width=count+1;
    draft_policy.bins.clear();
    draft_policy.begin_round();
    double survival=1, expected=1;
    if (!draft_row.data()) draft_row=PinnedHostBuffer(std::size_t(geometry.width)*sizeof(std::uint16_t));
    auto prior=tap_rows(0,1);
    for(int i=0;i<count;++i) {
        work.reset();
        auto emb=alloc(geometry.width,1);
        auto* host=static_cast<std::uint16_t*>(draft_row.data());
        weights.at(kText+"embed_tokens.weight").host_row(proposal.back(),host);
        upload(emb,host);
        const int position=int(history.size())-1+i;
        auto pos=work.alloc(DType::I32,{1}); upload(pos,&position);
        auto winner=work.alloc(DType::I32,{2});
        // The first draft step reads the target tap. Later steps read the draft tap.
        const bool sparse = position >= geometry.selection_budget + geometry.compression - 1;
        auto* replay = graph_enabled
            ? &graph_entry(draft_graphs, {active, i == 0, sparse ? index_block_capacity(position + 1) : 0})
            : nullptr;
        auto predict = [&] {
            auto scores = mtp_block(emb, prior, pos, position, false, graph_enabled);
            auto top=winner.slice(0,0,1);
            ops::argmax(scores, top, scores.ne[0], exec());
            draft_confidence(scores, winner, exec());
        };
        if (replay && replay->warmed) {
            if (!replay->graph.executable.ready())
                prepare_graph(replay->graph, predict);
            launch_graph(replay->graph);
        } else {
            predict();
            if (replay) replay->warmed = true;
        }
        // The readback below blocks on the step (pageable destination): gather first.
        pregather_verifier(pregather_width);
        int readback[2];
        CUDA_CHECK(cudaMemcpyAsync(readback,winner.data,8,cudaMemcpyDeviceToHost,context.stream()));
        context.synchronize();
        draft_policy.step_done(i);
        const int token=readback[0];
        proposal.push_back(proposal_ids.empty() ? token : proposal_ids.at(token));
        prior=Tensor(draft_hidden.span(),DType::BF16,{geometry.full_width(),1});
        const int b=DraftPolicy::bin(std::bit_cast<float>(readback[1]));
        draft_policy.bins.push_back(b);
        if (draft_policy.enabled) {
            const auto& P=draft_policy;
            const double next=survival*P.acceptance(b);
            const double with=P.draft_ms*(i+1)+P.round_ms[i+2], without=P.draft_ms*(i+1)+P.round_ms[i+1];
            if ((expected+next)/with < expected/without) {
                proposal.pop_back(); draft_policy.bins.pop_back();
                break;
            }
            survival=next; expected+=next;
            if (i+1<count) {
                const double more=P.draft_ms*(i+2)+P.round_ms[i+3];
                if ((expected+survival*P.mean)/more <= expected/with) break;
            }
        }
    }
    draft_policy.last_width = int(proposal.size());
    return {proposal.begin()+1,proposal.end()};
}

std::vector<float> Program::Impl::verify(std::span<const int> ids, void* device_scores) {
    if (!drafting || verification_start>=0 || !std::equal(ids.begin(),ids.end(),proposal.begin(),proposal.end()))
        throw std::invalid_argument("invalid Qwen4 MTP verification");
    context.bind_to_current_thread();
    verification_start=int(history.size());
    copy_device(saved_hidden.span().data,taps.span().data,saved_hidden.size());
    verified.assign(ids.begin(),ids.end());
    std::vector<int> rows(ids.size()); std::iota(rows.begin(),rows.end(),0);
    return execute(ids,verification_start,rows,nullptr,device_scores);
}

void Program::Impl::commit(int count) {
    if (!record_row.empty() && record_row[active] >= 0) {
        const int slot = active;
        commit_batch(std::span<const int>(&slot, 1), std::span<const int>(&count, 1));
        return;
    }
    if (verification_start<0 || count<0 || count>int(verified.size()))
        throw std::invalid_argument("invalid Qwen4 MTP commit");
    {
        // Committed rows end with the target's token: drafts before it were accepted, the next one rejected.
        const int accepted = std::max(0, count - 1), drafted = int(draft_policy.bins.size());
        for (int j = 0; j < std::min(accepted, drafted); ++j) draft_policy.observe(draft_policy.bins[j], true);
        if (accepted < drafted) draft_policy.observe(draft_policy.bins[accepted], false);
        draft_policy.bins.clear();
    }
    context.bind_to_current_thread();
    if (count) {
        const bool first_cached = proposal.size() > 1;
        // Catch-up row 1 uses the first verified position. Both tensors stay
        // in the verifier arena until the transaction is committed.
        Tensor positions = first_cached && count > 1 ? verifier_positions.slice(0, 0, count-1) : Tensor{};
        auto apply = [&] {
            const bool overlap = count > 1;
            auto stream = overlap ? snapshot_stream.stream() : context.stream();
            if (overlap) {
                prefixes_ready.record(context.stream());
                prefixes_ready.wait(stream);
            }
            for (auto& entry : snapshots) {
                const auto state = entry.state();
                auto* prefix = static_cast<std::byte*>(entry.prefixes->span().data) + (count-1)*state.bytes;
                CUDA_CHECK(cudaMemcpyAsync(state.data, prefix, state.bytes, cudaMemcpyDeviceToDevice, stream));
            }
            if (overlap) snapshots_restored.record(stream);
            // The first draft already populated KV for the pending token using the
            // committed target tap. Catch up subsequent accepted rows with target taps.
            extend_mtp_cache(verifier_embeddings.slice(1, 0, count), verification_start,
                             first_cached, positions);
            if (overlap) snapshots_restored.wait(context.stream());
        };
        if (graph_enabled && first_cached) {
            // Verified width fixes the arena offsets, accepted width fixes the
            // snapshot addresses. KV-only attention reads positions on device.
            auto& replay = graph_entry(commit_graphs, {active, int(verified.size()), count});
            if (replay.warmed) {
                if (!replay.graph.executable.ready()) prepare_graph(replay.graph, apply);
                launch_graph(replay.graph);
            } else {
                apply();
                replay.warmed = true;
            }
        } else {
            apply();
        }
    } else {
        copy_device(taps.span().data,saved_hidden.span().data,saved_hidden.size());
    }
    history.resize(verification_start + count);
    write_committed_pages(verification_start, int(history.size()));
    verification_start=-1; drafting=false; proposal.clear(); verified.clear();
}

Tensor Program::Impl::mtp_block_batch(const Tensor& embedding, const Tensor& prior, const Tensor& pos,
                       std::span<const BatchRow> rows, bool kv_only, Tensor next_prior,
                       bool stationary) {
    const auto& g = geometry;
    BatchModeScope scope_mode(this);
    const int n = embedding.ne[1];
    auto emb_norm = alloc(g.width, n);
    ops::rmsnorm(embedding, bf_weight("mtp.pre_fc_norm_embedding.weight", {g.width}), g.eps, true, emb_norm, exec());
    auto projected = project(emb_norm, "mtp.fc_embedding.weight");
    auto norm = alloc(g.full_width(), n);
    ops::rmsnorm(prior, bf_weight("mtp.pre_fc_norm_hidden.weight", {g.full_width()}), g.eps, true, norm, exec());
    auto streams = project(norm.view({g.width, g.streams * n}), "mtp.fc_hidden.weight").view({g.full_width(), n});
    auto broadcast = alloc(g.full_width(), n);
    stream_expand(projected, broadcast, g.streams, exec());
    add_rows(streams, broadcast, exec());
    StreamUpdate update{alloc(g.width, n), alloc(g.streams, n), false};
    const std::string base = "mtp.layers.0.";
    auto x = mix(streams, base + "attn_hyper_connection.", &update.gates);
    attention_batch(x, base + "self_attn.", draft_layer, pos, rows, update.value, kv_only, stationary);
    if (kv_only) return {};
    update.pending = true;
    x = mix(streams, base + "mlp_hyper_connection.", &update.gates, &update);
    moe(x, base + "mlp.", draft_layer, update.value);
    update.pending = true;
    auto hidden = mix(streams, "mtp.hyper_connection_mixer.", nullptr, &update);
    if (next_prior.data) copy_device(next_prior.data, streams.data, streams.bytes());
    return project(hidden, proposal_ids.empty() ? "lm_head.weight" : "mtp.proposal_head.weight");
}

std::vector<std::vector<int>> Program::Impl::draft_batch(std::span<const int> slot_ids, std::span<const int> pendings, int count) {
    const auto& g = geometry;
    const int rows_count = int(slot_ids.size());
    if (!mtp_depth || rows_count < 1 || rows_count > sequences || int(pendings.size()) != rows_count ||
        count < 0 || count > mtp_depth || std::set<int>(slot_ids.begin(), slot_ids.end()).size() != slot_ids.size())
        throw std::invalid_argument("invalid Qwen4 MTP proposal batch");
    context.bind_to_current_thread();
    reserve_workspace(rows_count);
    adapt_experts();
    host_timing.phase = "";
    host_timing.lap("gap commit->draft");
    host_timing.phase = "draft ";
    std::vector<BatchRow> rows(rows_count);
    for (int b = 0; b < rows_count; ++b) {
        select(slot_ids[b]);
        const int pending = pendings[b];
        if (failed || history.empty() || drafting || verification_start >= 0 || pending < 0 || pending >= g.vocab ||
            history.size() + count + 1 > std::size_t(context_size))
            throw std::invalid_argument("invalid Qwen4 MTP proposal");
        ensure_pages(int(history.size()) + count);
        drafting = true;
        proposal = {pending};
        pregathered = 0; pregather_width = count + 1;
        draft_policy.bins.clear();
        rows[b] = {slot_ids[b], int(history.size()) - 1, 1, b, {pending}};
    }
    host_timing.lap("rows");
    const std::size_t row_bytes = std::size_t(g.full_width()) * 2;
    if (!draft_prior.size()) draft_prior = DeviceBuffer(context.device(), std::size_t(sequences) * row_bytes);
    if (draft_tokens.size() < std::size_t(sequences) * g.width * 2)
        draft_tokens = PinnedHostBuffer(std::size_t(sequences) * g.width * 2);
    const Tensor prior = Tensor(draft_prior.span(), DType::BF16, {g.full_width(), sequences}).slice(1, 0, rows_count);
    std::vector<std::vector<int>> drafted(rows_count);
    std::vector<int> winners(rows_count), positions(rows_count);
    const auto& embed = weights.at(kText + "embed_tokens.weight");
    const int staged_width = count + 1;
    const std::size_t staged_columns = std::size_t(rows_count) * staged_width;
    reserve_batch_staging(staged_columns);
    batch_staged = {};
    batch_staged.width = staged_width;
    batch_staged.raw = raw_rows;
    batch_staged.ids.resize(rows_count);
    for (int b = 0; b < rows_count; ++b) {
        batch_staged.slots.push_back(slot_ids[b]);
        batch_staged.histories.push_back(int(history_of(slot_ids[b]).size()));
    }
    for (int i = 0; i < count; ++i) {
        work.reset();
        auto* host = static_cast<std::uint16_t*>(draft_tokens.data());
        const GatheredRows staged(embed, rows_count, host);
        for (int b = 0; b < rows_count; ++b) {
            if (raw_rows) staged.copy(token_planes, rows[b].ids[0], b);
            else embed.host_row(rows[b].ids[0], host + std::size_t(b) * g.width);
            positions[b] = rows[b].start = int(history_of(rows[b].slot).size()) - 1 + i;
        }
        auto emb = alloc(g.width, rows_count);
        unsigned char* packed = nullptr;
        if (raw_rows) {
            packed = static_cast<unsigned char*>(work.alloc_bytes(raw_bytes(staged)).data);
            CUDA_CHECK(cudaMemcpyAsync(packed, host, raw_bytes(staged), cudaMemcpyHostToDevice, context.stream()));
        } else {
            upload(emb, host);
        }
        auto pos = work.alloc(DType::I32, {rows_count});
        upload_control(pos.data, positions, kDraftPositions, context.stream());
        SharedShape shape(this, rows, 1);
        std::vector<int> key{2, i == 0, shared_blocks};
        const bool graphable = graph_enabled;
        for (const auto& row : rows) key.push_back(row.slot);
        const auto top = replay_or_run(batch_replay(graphable, key), [&]() -> Tensor {
            if (packed) materialize_rows(staged, packed, emb.data, context.stream());
            // The first step reads each sequence's target tap, later steps the draft streams.
            if (i == 0)
                for (int b = 0; b < rows_count; ++b)
                    copy_device(static_cast<std::byte*>(prior.data) + std::size_t(b) * row_bytes,
                                taps_of(rows[b].slot).data(), row_bytes);
            auto scores = mtp_block_batch(emb, prior, pos, rows, false, prior, graphable);
            auto winners = work.alloc(DType::I32, {rows_count});
            ops::argmax(scores, winners, scores.ne[0], exec());
            return winners;
        });
        // While the GPU runs this step, gather the verifier's rows for its input column. The
        // copy of the winners below waits for the step, so the gather comes first.
        for (int b = 0; b < rows_count; ++b) {
            batch_staged.ids[b].push_back(rows[b].ids[0]);
            gather_batch_column(rows[b].slot, batch_staged.ids[b], b, i, staged_width, staged_columns, raw_rows, true);
        }
        for (int b = 0; b < rows_count; ++b)
            gather_batch_column(rows[b].slot, batch_staged.ids[b], b, i, staged_width, staged_columns, raw_rows);
        host_timing.lap("gather");
        CUDA_CHECK(cudaMemcpyAsync(winners.data(), top.data, sizeof(int) * rows_count, cudaMemcpyDeviceToHost,
                                   context.stream()));
        context.synchronize();
        host_timing.lap("step wait");
        for (int b = 0; b < rows_count; ++b) {
            const int token = proposal_ids.empty() ? winners[b] : proposal_ids.at(winners[b]);
            proposal_of(rows[b].slot).push_back(token);
            drafted[b].push_back(token);
            rows[b].ids = {token};
        }
    }
    return drafted;
}

auto Program::Impl::records_for(int width) -> RecordSet& {
    if (auto found = record_sets.find(width); found != record_sets.end()) return found->second;
    const auto& g = geometry;
    int linear_layers = 0;
    for (const auto& layer : layers) linear_layers += layer.compact >= 0;
    const GdnReplayRecordSpec spec{linear_layers, sequences, width, g.gdn_channels(), g.qk_heads, g.v_heads,
                                   g.gdn_dim, g.gdn_value_dim};
    if (!ops::detail::gated_delta_net::find_fold_geometry(spec))
        throw std::invalid_argument("this GDN geometry requires per-sequence MTP verification");
    LayoutBuilder builder;
    const auto layout = plan_gdn_replay_records(builder, spec);
    RecordSet set;
    set.storage = DeviceBuffer(context.device(), builder.finish());
    set.records = GdnReplayRecords(set.storage.span(), layout);
    if (!fold_offsets.size()) fold_offsets = DeviceBuffer(context.device(), std::size_t(sequences) * 8);
    const Tensor offsets(fold_offsets.span(), DType::I64, {sequences});
    set.fold = std::make_unique<ops::GdnReplayFoldPlan>(set.records, gdn_states->all_layers_view(offsets));
    return record_sets.emplace(width, std::move(set)).first->second;
}

void Program::Impl::verify_batch(std::span<const int> slot_ids, std::span<const int> ids, int width, void* device_scores) {
    const auto& g = geometry;
    const int rows_count = int(slot_ids.size());
    if (!mtp_depth || !device_scores || rows_count < 1 || rows_count > sequences || width < 2 ||
        width > mtp_depth + 1 || ids.size() != std::size_t(rows_count) * width || record_rows ||
        std::set<int>(slot_ids.begin(), slot_ids.end()).size() != slot_ids.size())
        throw std::invalid_argument("invalid Qwen4 MTP verification batch");
    context.bind_to_current_thread();
    host_timing.phase = "";
    host_timing.lap("gap draft->verify");
    reserve_workspace(rows_count * width);
    host_timing.phase = "verify ";
    if (record_row.empty()) record_row.assign(sequences, -1);
    std::vector<BatchRow> rows(rows_count);
    for (int b = 0; b < rows_count; ++b) {
        select(slot_ids[b]);
        const auto window = ids.subspan(std::size_t(b) * width, width);
        if (!drafting || verification_start >= 0 || !std::equal(window.begin(), window.end(), proposal.begin(), proposal.end()))
            throw std::invalid_argument("invalid Qwen4 MTP verification");
        ensure_pages(int(history.size()) + width);
        verification_start = int(history.size());
        copy_device(saved_hidden.span().data, taps.span().data, saved_hidden.size());
        verified.assign(window.begin(), window.end());
        state_dirty = true;
        index_extent = std::max(index_extent, verification_start + width);
        rows[b] = {slot_ids[b], verification_start, width, b * width, {window.begin(), window.end()}};
    }
    host_timing.lap("rows");
    work.reset();
    if (prefill_queued) { embedding_uploaded.synchronize(); prefill_queued = false; }
    const int columns = rows_count * width;
    auto embedding = alloc(g.width, columns);
    auto ngrams = alloc(g.engram_dim, columns);
    host_timing.lap("embeddings alloc");
    const auto* staged_rows = prepare_batch_embeddings(rows, width, embedding, ngrams, raw_rows);
    host_timing.lap("embeddings");
    std::vector<int> positions;
    std::vector<std::int64_t> state_offsets;
    for (const auto& row : rows) {
        for (int t = 0; t < width; ++t) positions.push_back(row.start + t);
        state_offsets.push_back(gdn_offset(row.slot));
    }
    auto pos = work.alloc(DType::I32, {columns});
    upload_control(pos.data, positions, kVerifyPositions, context.stream());
    Tensor valid;
    auto offsets = work.alloc(DType::I64, {rows_count});
    upload_control(offsets.data, state_offsets, kVerifyOffsets, context.stream());
    auto& set = records_for(width);
    SharedShape shape(this, rows, width);
    std::vector<int> key{1, width, shared_blocks};
    const bool graphable = graph_enabled;
    for (const auto& row : rows) key.push_back(row.slot);
    std::vector<int> draft_positions;
    for (const auto& row : rows) for (int t = 0; t + 1 < width; ++t) draft_positions.push_back(row.start + t);
    auto catch_up_positions = work.alloc(DType::I32, {int(draft_positions.size())});
    upload_control(catch_up_positions.data, draft_positions, kCatchUpPositions, context.stream());
    const auto scores = replay_or_run(batch_replay(graphable, key), [&] {
        materialize_staged(staged_rows, columns, embedding, ngrams);
        return forward_batch(embedding, ngrams, pos, rows, width, &set.records, offsets, valid, graphable,
                             &catch_up_positions);
    });
    copy_device(device_scores, scores.data, scores.bytes());
    for (int b = 0; b < rows_count; ++b) {
        auto& history = history_of(rows[b].slot);
        history.insert(history.end(), rows[b].ids.begin(), rows[b].ids.end());
        record_row[rows[b].slot] = b;
    }
    record_width = width;
    record_rows = rows_count;
    host_timing.lap("tail");
}

std::vector<std::vector<int>> Program::Impl::propose_verify_batch(std::span<const int> slot_ids, std::span<const int> pendings,
                                                   int count, void* device_scores) {
    const auto& g = geometry;
    const int rows_count = int(slot_ids.size());
    if (!resident_rows || count < 1) {
        auto drafted = draft_batch(slot_ids, pendings, count);
        std::vector<int> ids;
        for (int b = 0; b < rows_count; ++b) {
            ids.push_back(pendings[b]);
            ids.insert(ids.end(), drafted[b].begin(), drafted[b].end());
        }
        verify_batch(slot_ids, ids, count + 1, device_scores);
        return drafted;
    }
    if (!mtp_depth || !device_scores || rows_count < 1 || rows_count > sequences || int(pendings.size()) != rows_count ||
        count > mtp_depth || record_rows || std::set<int>(slot_ids.begin(), slot_ids.end()).size() != slot_ids.size())
        throw std::invalid_argument("invalid Qwen4 MTP proposal batch");
    context.bind_to_current_thread();
    reserve_workspace(rows_count * (count + 1));
    adapt_experts();
    host_timing.phase = "";
    host_timing.lap("gap commit->draft");
    host_timing.phase = "round ";
    if (record_row.empty()) record_row.assign(sequences, -1);
    if (prefill_queued) { embedding_uploaded.synchronize(); prefill_queued = false; }
    const int width = count + 1, columns = rows_count * width, S = sequences;
    const auto layout = resident_layout();
    if (!resident_device.size()) {
        resident_device = DeviceBuffer(context.device(), layout.bytes);
        resident_host = PinnedHostBuffer(layout.bytes);
        resident_verify_staging = (raw_bytes(GatheredRows(*token_bank, S, nullptr)) + 255) & ~std::size_t(255);
        resident_staging = DeviceBuffer(context.device(), resident_verify_staging +
            raw_layout(std::size_t(S) * (mtp_depth + 1), nullptr).bytes);
    }
    auto* host = static_cast<unsigned char*>(resident_host.data());
    auto* device = static_cast<unsigned char*>(resident_device.data());
    const auto ints_at = [&](std::size_t offset) { return reinterpret_cast<std::int32_t*>(host + offset); };
    std::vector<BatchRow> rows(rows_count), verify_rows(rows_count);
    std::vector<int> starts(rows_count);
    for (int b = 0; b < rows_count; ++b) {
        select(slot_ids[b]);
        const int pending = pendings[b];
        if (failed || history.empty() || drafting || verification_start >= 0 || pending < 0 || pending >= g.vocab ||
            history.size() + width > std::size_t(context_size))
            throw std::invalid_argument("invalid Qwen4 MTP proposal");
        ensure_pages(int(history.size()) + width);
        drafting = true;
        proposal = {pending};
        pregathered = 0; pregather_width = width;
        draft_policy.bins.clear();
        const int start = int(history.size());
        starts[b] = start;
        rows[b] = {slot_ids[b], start - 1, 1, b, {pending}};
        verify_rows[b] = {slot_ids[b], start, width, b * width, {}};
        ints_at(layout.pending)[b] = pending;
        ints_at(layout.history)[2 * b] = start >= 2 ? history[start - 2] : g.eos;
        ints_at(layout.history)[2 * b + 1] = history[start - 1];
        ints_at(layout.sizes)[b] = start;
        for (int i = 0; i < count; ++i) ints_at(layout.draft_pos)[i * S + b] = start - 1 + i;
        for (int t = 0; t < width; ++t) ints_at(layout.verify_pos)[b * width + t] = start + t;
        for (int t = 0; t + 1 < width; ++t) ints_at(layout.catch_up)[b * (width - 1) + t] = start + t;
        reinterpret_cast<std::int64_t*>(host + layout.offsets)[b] = gdn_offset(slot_ids[b]);
    }
    batch_staged = {};
    CUDA_CHECK(cudaMemcpyAsync(device, host, layout.drafts, cudaMemcpyHostToDevice, context.stream()));
    host_timing.lap("rows");
    const Tensor ints(resident_device.span(), DType::I32, {int(layout.bytes / 4)});
    const auto* pending_dev = reinterpret_cast<const std::int32_t*>(device + layout.pending);
    const auto* history_dev = reinterpret_cast<const std::int32_t*>(device + layout.history);
    const auto* sizes_dev = reinterpret_cast<const std::int32_t*>(device + layout.sizes);
    const auto* drafts_dev = reinterpret_cast<const std::int32_t*>(device + layout.drafts);
    auto* staging = static_cast<unsigned char*>(resident_staging.data());
    const std::size_t row_bytes = std::size_t(g.full_width()) * 2;
    if (!draft_prior.size()) draft_prior = DeviceBuffer(context.device(), std::size_t(sequences) * row_bytes);
    const Tensor prior = Tensor(draft_prior.span(), DType::BF16, {g.full_width(), sequences}).slice(1, 0, rows_count);
    const GatheredRows draft_rows(*token_bank, rows_count, nullptr);
    for (int i = 0; i < count; ++i) {
        work.reset();
        for (int b = 0; b < rows_count; ++b) rows[b].start = starts[b] - 1 + i;
        auto emb = alloc(g.width, rows_count);
        const auto pos = ints.slice(0, int(layout.draft_pos / 4) + i * S, rows_count);
        SharedShape shape(this, rows, 1);
        std::vector<int> key{6, i, shared_blocks};
        for (const auto& row : rows) key.push_back(row.slot);
        replay_or_run(batch_replay(graph_enabled, key), [&]() -> Tensor {
            const RowBatch batch{pending_dev, drafts_dev, history_dev, sizes_dev, S, rows_count, 1, i, staging, nullptr};
            CUDA_CHECK(gather_packed_columns(row_tables, batch, context.stream()));
            materialize_rows(draft_rows, staging, emb.data, context.stream());
            // The first step reads each sequence's target tap, later steps the draft streams.
            if (i == 0)
                for (int b = 0; b < rows_count; ++b)
                    copy_device(static_cast<std::byte*>(prior.data) + std::size_t(b) * row_bytes,
                                taps_of(rows[b].slot).data(), row_bytes);
            auto scores = mtp_block_batch(emb, prior, pos, rows, false, prior, graph_enabled);
            auto winners = ints.slice(0, int(layout.drafts / 4) + i * S, rows_count);
            ops::argmax(scores, winners, scores.ne[0], exec());
            return winners;
        });
    }
    CUDA_CHECK(cudaMemcpyAsync(host + layout.drafts, device + layout.drafts, std::size_t(count) * S * 4,
                               cudaMemcpyDeviceToHost, context.stream()));
    drafts_ready.record(context.stream());
    host_timing.lap("drafts queued");
    // The verifier: its inputs are the pending tokens and the drafts, gathered on the device.
    work.reset();
    auto embedding = alloc(g.width, columns);
    auto ngrams = alloc(g.engram_dim, columns);
    const auto pos = ints.slice(0, int(layout.verify_pos / 4), columns);
    const auto offsets = Tensor(resident_device.span(), DType::I64, {int(layout.bytes / 8)})
        .slice(0, int(layout.offsets / 8), rows_count);
    const auto catch_up_positions = ints.slice(0, int(layout.catch_up / 4), rows_count * count);
    Tensor valid;
    for (int b = 0; b < rows_count; ++b) {
        select(slot_ids[b]);
        verification_start = starts[b];
        copy_device(saved_hidden.span().data, taps.span().data, saved_hidden.size());
        state_dirty = true;
        index_extent = std::max(index_extent, verification_start + width);
    }
    auto& set = records_for(width);
    SharedShape shape(this, verify_rows, width);
    std::vector<int> key{7, width, shared_blocks};
    for (const auto& row : verify_rows) key.push_back(row.slot);
    auto* verify_staging = staging + resident_verify_staging;
    const auto row_layout = raw_layout(std::size_t(columns), nullptr);
    const auto scores = replay_or_run(batch_replay(graph_enabled, key), [&] {
        const auto main = context.stream();
        const auto side = catch_up_stream.stream();
        auto* lex_staging = verify_staging + row_layout.lex_offset;
        // The target can process its first layers while Engram fetches rows over PCIe.
        engram_inputs.record(main);
        engram_inputs.wait(side);
        const RowBatch lex{pending_dev, drafts_dev, history_dev, sizes_dev, S, rows_count, width, 0,
                           nullptr, lex_staging};
        CUDA_CHECK(gather_packed_columns(row_tables, lex, side));
        materialize_rows(row_layout.lex, lex_staging, ngrams.data, side);
        engram_rows_ready.record(side);

        const RowBatch tokens{pending_dev, drafts_dev, nullptr, nullptr, S, rows_count, width, 0,
                              verify_staging, nullptr};
        CUDA_CHECK(gather_packed_columns(row_tables, tokens, main));
        materialize_rows(row_layout.tokens, verify_staging, embedding.data, main);
        return forward_batch(embedding, ngrams, pos, verify_rows, width, &set.records, offsets, valid, graph_enabled,
                             &catch_up_positions, &engram_rows_ready);
    });
    copy_device(device_scores, scores.data, scores.bytes());
    host_timing.lap("verify queued");
    drafts_ready.synchronize();
    host_timing.lap("drafts wait");
    const auto* drafted_ids = reinterpret_cast<const std::int32_t*>(host + layout.drafts);
    std::vector<std::vector<int>> drafted(rows_count);
    for (int b = 0; b < rows_count; ++b) {
        select(slot_ids[b]);
        std::vector<int> window{pendings[b]};
        for (int i = 0; i < count; ++i) {
            const int winner = drafted_ids[i * S + b];
            const int token = proposal_ids.empty() ? winner : proposal_ids.at(winner);
            drafted[b].push_back(token);
            window.push_back(token);
        }
        proposal = window;
        verified = window;
        history.insert(history.end(), window.begin(), window.end());
        record_row[slot_ids[b]] = b;
    }
    record_width = width;
    record_rows = rows_count;
    host_timing.lap("tail");
    return drafted;
}

void Program::Impl::commit_batch(std::span<const int> slot_ids, std::span<const int> counts) {
    const auto& g = geometry;
    const int rows_count = int(slot_ids.size());
    if (rows_count < 1 || counts.size() != slot_ids.size() || !record_rows ||
        std::set<int>(slot_ids.begin(), slot_ids.end()).size() != slot_ids.size())
        throw std::invalid_argument("invalid Qwen4 MTP commit batch");
    host_timing.phase = "";
    host_timing.lap("gap verify->commit");
    host_timing.phase = "commit ";
    for (int b = 0; b < rows_count; ++b) {
        select(slot_ids[b]);
        if (record_row[active] < 0 || verification_start < 0 || counts[b] < 0 || counts[b] > int(verified.size()))
            throw std::invalid_argument("invalid Qwen4 MTP commit");
    }
    context.bind_to_current_thread();
    work.reset();
    auto& set = records_for(record_width);
    // GDN: fold each accepted prefix into the slot's record; zero-length rows are untouched.
    std::vector<std::int64_t> sources(record_rows, 0);
    std::vector<std::int32_t> accepted(record_rows, 0);
    for (int b = 0; b < rows_count; ++b) {
        sources[record_row[slot_ids[b]]] = gdn_offset(slot_ids[b]);
        accepted[record_row[slot_ids[b]]] = counts[b];
    }
    if (!fold_ready) {
        CUDA_CHECK(cudaEventCreateWithFlags(&fold_ready, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&fold_done, cudaEventDisableTiming));
        fold_sources_buffer = DeviceBuffer(context.device(), kFoldRows * sizeof(std::int64_t));
        fold_columns_buffer = DeviceBuffer(context.device(), kFoldRows * sizeof(std::int32_t));
    }
    {
        const Tensor fold_sources(fold_sources_buffer.span(), DType::I64, {kFoldRows});
        const Tensor fold_columns(fold_columns_buffer.span(), DType::I32, {kFoldRows});
        const auto stream = fold_stream.stream();
        CUDA_CHECK(cudaEventRecord(fold_ready, context.stream()));
        CUDA_CHECK(cudaStreamWaitEvent(stream, fold_ready, 0));
        upload_control(fold_sources.data, sources, kFoldSources, stream);
        upload_control(fold_columns.data, accepted, kFoldColumns, stream);
        set.fold->execute(fold_sources.slice(0, 0, record_rows), fold_sources.slice(0, 0, record_rows),
                          fold_columns.slice(0, 0, record_rows), context.execution_view(stream));
        CUDA_CHECK(cudaEventRecord(fold_done, stream));
        fold_pending = true;
    }
    const std::size_t row_bytes = std::size_t(g.full_width()) * 2;
    // PLE: the recorded prefix after the last accepted column.
    const std::size_t ple_bytes = ple_state.size();
    for (int b = 0; b < rows_count; ++b)
        if (counts[b])
            copy_device(ple_state_of(slot_ids[b]).data(),
                        static_cast<const std::byte*>(ple_prefixes_of(slot_ids[b]).data()) + (counts[b] - 1) * ple_bytes,
                        ple_bytes);
    for (int b = 0; b < rows_count; ++b) {
        select(slot_ids[b]);
        const int count = counts[b];
        if (count) copy_device(taps.data(), static_cast<const std::byte*>(taps.data()) + count * row_bytes, row_bytes);
        else copy_device(taps.data(), saved_hidden.data(), saved_hidden.size());
        draft_policy.bins.clear();
        history.resize(verification_start + count);
        write_committed_pages(verification_start, int(history.size()));
        verification_start = -1; drafting = false; proposal.clear(); verified.clear();
        record_row[active] = -1;
    }
    if (std::all_of(record_row.begin(), record_row.end(), [](int row) { return row < 0; })) record_rows = 0;
    host_timing.lap("host");
}

} // namespace shifter_native::models::qwen4_moe
