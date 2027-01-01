#include "shifter/kernels/cuda/linear_attention/gated_delta_net/replay/launch.h"
#include "shifter/recipes/shifter/qwen4_moe/native/program_impl.h"
#include "shifter/kernels/cuda/linear/pquant/weight_stage.h"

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
    join_kv_persist();      // the next draft reads what this prompt left in RAM
    if (kv_only) return {};
    update.pending=true;
    x=mix(streams,base+"mlp_hyper_connection.",&update.gates,&update);
    moe(x,base+"mlp.",draft_layer,update.value);
    update.pending=true;
    auto hidden=mix(streams,"mtp.hyper_connection_mixer.",nullptr,&update);
    copy_device(draft_hidden.span().data,streams.data,streams.bytes());
    return hidden;
}

void Program::Impl::propose(const Tensor& hidden, std::span<const int> slots, Tensor winners, bool share) {
    if (draft_head) {
        auto* tokens = static_cast<std::int32_t*>(winners.data);
        draft_head->propose(hidden.data, slots, tokens, share ? reinterpret_cast<float*>(tokens + 1) : nullptr, context.stream());
        return;
    }
    const auto scores = project(hidden, proposal_ids.empty() ? "lm_head.weight" : "mtp.proposal_head.weight");
    auto top = winners.slice(0, 0, hidden.ne[1]);
    ops::argmax(scores, top, scores.ne[0], exec());
    if (share) draft_confidence(scores, winners, exec());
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
        const auto* images = chunk_media(start+skip-1, n);
        struct Reset { ChunkAxes& axes; ~Reset() { axes = {}; } } reset{chunk_axes};
        chunk_axes = images ? make_axes(*images, start+skip-1, n) : ChunkAxes{};
        mtp_block(embedding.slice(1,skip,n),tap_rows(skip,n),pos,start+skip-1,true);
    }
    auto last=tap_rows(count,1);
    copy_device(taps.span().data,last.data,last.bytes());
}

std::vector<int> Program::Impl::draft(int pending,int count) {
    if (!native_draft || failed || history.empty() || drafting || count<0 || count>mtp_depth ||
        pending<0 || pending>=geometry.vocab || history.size()+count+1>std::size_t(context_size))
        throw std::invalid_argument("invalid Qwen4 MTP proposal");
    context.bind_to_current_thread();
    ++begun;
    reserve_workspace(1);
    adapt_experts();
    ensure_pages(int(history.size()) + count);
    drafting=true;
    proposal={pending};
    if (draft_head) draft_head->refresh(active, history, pending, context.stream());
    pregathered=0; pregather_width=count+1;
    draft_policy.open();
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
            const auto hidden = mtp_block(emb, prior, pos, position, false, graph_enabled);
            propose(hidden, {&active, 1}, winner, true);
        };
        const bool settled = !replay || replay->graph.executable.ready();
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
        draft_policy.step_done(i, settled);
        const int token=readback[0];
        proposal.push_back(proposed_token(token));
        prior=Tensor(draft_hidden.span(),DType::BF16,{geometry.full_width(),1});
        const auto choice=draft_policy.decide(i,count,std::bit_cast<float>(readback[1]));
        if (!choice.keep) proposal.pop_back();
        if (!choice.more) break;
    }
    draft_policy.last_width = int(proposal.size());
    return {proposal.begin()+1,proposal.end()};
}

// Windows that share the prefix rows may be open together only if every one of them has one row.
void Program::Impl::check_open_windows(std::size_t width) const {
    for (int s = 0; s < int(slots.size()); ++s) {
        if (s == active || slots[s].verification_start < 0) continue;
        if (!record_row.empty() && record_row[s] >= 0) continue;        // recorded: it does not use the prefixes
        if (width != 1 || slots[s].verified.size() != 1)
            throw std::logic_error("another sequence's verification window still needs the shared state prefixes");
    }
}

void Program::Impl::hold_single_row() {
    for (const auto& entry : snapshots) {
        if (!holds_single_row(entry)) continue;
        const auto bytes = entry.state().bytes;
        auto* rows = static_cast<std::byte*>(entry.prefixes->span().data);
        CUDA_CHECK(cudaMemcpyAsync(rows + (1 + active) * bytes, rows, bytes, cudaMemcpyDeviceToDevice, context.stream()));
    }
}

std::vector<float> Program::Impl::verify(std::span<const int> ids, void* device_scores) {
    if (!drafting || verification_start>=0 || !std::equal(ids.begin(),ids.end(),proposal.begin(),proposal.end()))
        throw std::invalid_argument("invalid Qwen4 MTP verification");
    if (consistent_decode && !external_verification_width && ids.size() > 1)
        throw std::logic_error("consistent execution verifies windows on the device");      // it keeps no prefix of each row
    check_open_windows(ids.size());
    context.bind_to_current_thread();
    ++begun;
    verification_start=int(history.size());
    copy_device(saved_hidden.span().data,taps.span().data,saved_hidden.size());
    verified.assign(ids.begin(),ids.end());
    std::vector<int> rows(ids.size()); std::iota(rows.begin(),rows.end(),0);
    if (staged_exit(int(ids.size()))) rows.clear();     // an earlier stage leaves hidden rows instead of scores
    auto scores = execute(ids,verification_start,rows,nullptr,device_scores);
    hold_single_row();
    return scores;
}

void Program::Impl::commit(int count) {
    if (external_verification_width) {
        if (verification_start < 0 || count < 0 || count > int(verified.size()))
            throw std::invalid_argument("invalid verification commit");
        context.bind_to_current_thread();
        ++begun;
        if (count) {
            // A recorded window left the GDN states as they were; the accepted rows fold into them in one launch.
            // Every other state (and the states of a one-row window) restores the prefix its row left.
            for (const auto& entry : snapshots) {
                if (entry.gdn && window_recorded) continue;
                const auto state = entry.state();
                const auto* prefix = static_cast<const std::byte*>(entry.prefixes->span().data) +
                    (count - 1) * state.bytes;
                copy_device(state.data, prefix, state.bytes);
            }
            if (window_recorded) {
                const ops::GdnReplayFoldRow row{gdn_offset(active), gdn_offset(active), count};
                records_for(int(verified.size())).fold->execute(std::span<const ops::GdnReplayFoldRow>(&row, 1), exec());
            }
        }
        window_recorded = false;
        history.resize(verification_start + count);
        write_committed_pages(verification_start, int(history.size()));
        verification_start = -1;
        verified.clear();
        return;
    }
    if (!record_row.empty() && record_row[active] >= 0) {
        const int slot = active;
        commit_batch(std::span<const int>(&slot, 1), std::span<const int>(&count, 1));
        return;
    }
    if (verification_start<0 || count<0 || count>int(verified.size()))
        throw std::invalid_argument("invalid Qwen4 MTP commit");
    {
        // Committed rows end with the target's token: drafts before it were accepted, the next one rejected.
        draft_policy.settle(std::max(0, count - 1));
    }
    context.bind_to_current_thread();
    ++begun;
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
                const int row = holds_single_row(entry) ? 1 + active : count - 1;
                auto* prefix = static_cast<std::byte*>(entry.prefixes->span().data) + row*state.bytes;
                CUDA_CHECK(cudaMemcpyAsync(state.data, prefix, state.bytes, cudaMemcpyDeviceToDevice, stream));
            }
            if (overlap) snapshots_restored.record(stream);
            // The first draft already populated KV for the pending token using the
            // committed target tap. Catch up subsequent accepted rows with target taps.
            if (native_draft)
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
        if (native_draft) copy_device(taps.span().data,saved_hidden.span().data,saved_hidden.size());
    }
    history.resize(verification_start + count);
    write_committed_pages(verification_start, int(history.size()));
    const int rows = int(verified.size());
    verification_start=-1; drafting=false; proposal.clear(); verified.clear();
    if (replay_policy == 5) host_policy_boundary(1, std::max(rows, 2));     // the per-layer counts, not one step's ids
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
    return hidden;
}

std::vector<std::vector<int>> Program::Impl::draft_batch(std::span<const int> slot_ids, std::span<const int> pendings, int count) {
    const auto& g = geometry;
    const int rows_count = int(slot_ids.size());
    if (!native_draft || rows_count < 1 || rows_count > sequences || int(pendings.size()) != rows_count ||
        count < 0 || count > mtp_depth || std::set<int>(slot_ids.begin(), slot_ids.end()).size() != slot_ids.size())
        throw std::invalid_argument("invalid Qwen4 MTP proposal batch");
    context.bind_to_current_thread();
    ++begun;
    external_drafts = false;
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
        if (draft_head) draft_head->refresh(active, history, pending, context.stream());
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
        std::vector<int> key{2, i == 0};
        add_shape(key);
        const bool graphable = shape_graphs();
        for (const auto& row : rows) key.push_back(row.slot);
        const auto top = replay_or_run(batch_replay(graphable, key), [&]() -> Tensor {
            if (packed) materialize_rows(staged, packed, emb.data, context.stream());
            // The first step reads each sequence's target tap, later steps the draft streams.
            if (i == 0)
                for (int b = 0; b < rows_count; ++b)
                    copy_device(static_cast<std::byte*>(prior.data) + std::size_t(b) * row_bytes,
                                taps_of(rows[b].slot).data(), row_bytes);
            const auto hidden = mtp_block_batch(emb, prior, pos, rows, false, prior, graphable);
            auto winners = work.alloc(DType::I32, {rows_count});
            propose(hidden, slot_ids, winners, false);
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
            const int token = proposed_token(winners[b]);
            proposal_of(rows[b].slot).push_back(token);
            drafted[b].push_back(token);
            rows[b].ids = {token};
        }
    }
    return drafted;
}

void Program::Impl::adopt_proposals(std::span<const int> slot_ids, std::span<const int> ids, int width) {
    const auto& g = geometry;
    const int rows_count = int(slot_ids.size());
    // A drafter's window, or a copy of earlier text (prompt lookup), which is as wide as the stage was made ready for.
    if (!(mtp_depth || tuning.supplied_rows) || rows_count < 1 || rows_count > sequences || width < 1 ||
        width > std::max(mtp_depth + 1, tuning.supplied_rows) || (width > mtp_depth + 1 && rows_count > record_lanes(width)) ||
        ids.size() != std::size_t(rows_count) * width ||
        std::set<int>(slot_ids.begin(), slot_ids.end()).size() != slot_ids.size())
        throw std::invalid_argument("invalid Qwen4 external proposal batch");
    for (int b = 0; b < rows_count; ++b) {          // all of them before any changes: a refusal leaves every sequence as it was
        select(slot_ids[b]);
        const auto window = ids.subspan(std::size_t(b) * width, width);
        if (failed || history.empty() || drafting || verification_start >= 0 ||
            history.size() + width > std::size_t(context_size) ||
            std::any_of(window.begin(), window.end(), [&](int id) { return id < 0 || id >= g.vocab; }))
            throw std::invalid_argument("invalid Qwen4 external proposal");
    }
    ++begun;
    for (int b = 0; b < rows_count; ++b) {
        select(slot_ids[b]);
        const auto window = ids.subspan(std::size_t(b) * width, width);
        ensure_pages(int(history.size()) + width - 1);
        drafting = true;
        proposal.assign(window.begin(), window.end());
        pregathered = 0; pregather_width = width;
        draft_policy.bins.clear();
    }
    batch_staged = {};
    external_drafts = true;
}

void Program::Impl::supply_proposals(std::span<const int> slot_ids, std::span<const int> ids, int width) {
    if (!tuning.supplied_rows) return;          // verification then insists on the open proposal
    const auto& g = geometry;
    const int rows_count = int(slot_ids.size());
    if (rows_count < 1 || rows_count > sequences || width < 1 || ids.size() != std::size_t(rows_count) * width)
        throw std::invalid_argument("invalid Qwen4 window of supplied tokens");
    context.bind_to_current_thread();
    for (int b = 0; b < rows_count; ++b) {
        select(slot_ids[b]);
        const auto window = ids.subspan(std::size_t(b) * width, width);
        if (drafting && std::equal(window.begin(), window.end(), proposal.begin(), proposal.end())) continue;
        if (failed || history.empty() || verification_start >= 0 || (drafting && proposal.front() != window.front()) ||
            width < 2 || width > verification_width() || rows_count > record_lanes(width) ||
            history.size() + width > std::size_t(context_size) ||
            std::any_of(window.begin(), window.end(), [&](int id) { return id < 0 || id >= g.vocab; }))
            throw std::invalid_argument("invalid Qwen4 window of supplied tokens");
        ensure_pages(int(history.size()) + width - 1);
        ++begun;
        if (!drafting && (native_draft || !mtp_depth)) {        // what a draft does first
            reserve_workspace(1);
            adapt_experts();
            if (native_draft) extend_draft_cache(window.front());
        }
        drafting = true;
        proposal.assign(window.begin(), window.end());
        pregathered = 0; pregather_width = width;
        // The draft policy learns from its own rounds alone: neither what became of these tokens nor the time they took.
        draft_policy.bins.clear();
        draft_policy.last_width = 0;
        external_drafts = !native_draft;
    }
}

void Program::Impl::extend_draft_cache(int pending) {
    const auto& g = geometry;
    work.reset();
    const auto& embed = weights.at(kText + "embed_tokens.weight");
    const bool batched = sequences > 1, packed = batched && raw_rows;
    std::vector<BatchRow> rows{{active, int(history.size()) - 1, 1, 0, {pending}}};
    auto emb = alloc(g.width, 1);
    unsigned char* staged = nullptr;
    std::vector<std::byte> host(packed ? raw_bytes(GatheredRows(embed, 1, nullptr)) : std::size_t(g.width) * 2);
    const GatheredRows gathered(embed, 1, host.data());
    if (packed) {
        gathered.copy(token_planes, pending, 0);
        staged = static_cast<unsigned char*>(work.alloc_bytes(host.size()).data);
        CUDA_CHECK(cudaMemcpyAsync(staged, host.data(), host.size(), cudaMemcpyHostToDevice, context.stream()));
    } else {
        embed.host_row(pending, reinterpret_cast<std::uint16_t*>(host.data()));
        upload(emb, host.data());
    }
    auto pos = work.alloc(DType::I32, {1});
    upload(pos, &rows[0].start);
    std::optional<SharedShape> shape;
    if (batched) shape.emplace(this, rows, 1);
    std::vector<int> key{10, active};
    if (batched) add_shape(key);
    const bool graphable = batched ? shape_graphs() : graph_enabled;
    replay_or_run(batch_replay(graphable, key), [&]() -> Tensor {
        if (staged) materialize_rows(gathered, staged, emb.data, context.stream());
        if (batched) mtp_block_batch(emb, tap_rows(0, 1), pos, rows, true, {}, graphable);
        else mtp_block(emb, tap_rows(0, 1), pos, rows[0].start, true, graphable);
        return emb;
    });
}

GdnReplayRecordSpec Program::Impl::replay_spec(int width) const {
    const auto& g = geometry;
    return {int(gdn_fields->spec.layers), record_lanes(width), width, g.gdn_channels(), g.qk_heads, g.v_heads, g.gdn_dim, g.gdn_value_dim};
}

auto Program::Impl::records_for(int width) -> RecordSet& {
    if (auto found = record_sets.find(width); found != record_sets.end()) return found->second;
    const auto spec = replay_spec(width);
    if (!ops::detail::gated_delta_net::find_fold_geometry(spec))
        throw std::invalid_argument("this GDN geometry requires per-sequence MTP verification");
    if (!record_storage.size()) {
        std::size_t widest = 0;
        for (const int rows : {drafted_width(), verification_width()}) {
            LayoutBuilder records;
            plan_gdn_replay_records(records, replay_spec(rows));
            widest = std::max(widest, records.finish());
        }
        record_storage = DeviceBuffer(context.device(), widest);
    }
    LayoutBuilder builder;
    const auto layout = plan_gdn_replay_records(builder, spec);
    const auto bytes = builder.finish();
    if (bytes > record_storage.size()) throw std::invalid_argument("the window is wider than the prepared verifier");
    RecordSet set;
    set.records = GdnReplayRecords(record_storage.span().subspan(0, bytes), layout);
    if (!fold_offsets.size()) fold_offsets = DeviceBuffer(context.device(), std::size_t(sequences) * 8);
    const Tensor offsets(fold_offsets.span(), DType::I64, {record_lanes(width)});
    set.fold = std::make_unique<ops::GdnReplayFoldPlan>(set.records, gdn_states->all_layers_view(offsets));
    return record_sets.emplace(width, std::move(set)).first->second;
}

std::vector<int> Program::Impl::verify_greedy(std::span<const int> slot_ids, std::span<const int> ids, int width,
                                             ops::BlockDrafter* drafter, int first, std::span<const std::uint32_t> trees) {
    const std::uint32_t tree = slot_ids.size() == 1 && !trees.empty() ? trees[0] : 0;
    const std::size_t columns = slot_ids.size() * std::size_t(std::max(width, 0));
    if (!columns || (drafter && (slot_ids.size() != 1 || width > 8)))
        throw std::invalid_argument("invalid Qwen4 greedy verification window");
    context.bind_to_current_thread();
    ++begun;
    if (greedy_ids.size() < columns * 4) {
        greedy_ids = DeviceBuffer(context.device(), std::max<std::size_t>(columns, 64) * 4);
        greedy_host = PinnedHostBuffer(std::max<std::size_t>(columns, 64) * 4);
    }
    if (!greedy_ready) CUDA_CHECK(cudaEventCreateWithFlags(&greedy_ready, cudaEventDisableTiming));
    const int start = drafter ? int(history_of(slot_ids[0]).size()) : 0;
    Tensor winners(greedy_ids.span().subspan(0, columns * 4), DType::I32, {int(columns)});
    verify_batch(slot_ids, ids, width, nullptr, &winners, trees);
    // The card accepts the window as the host will and drafts the block that follows it, while the host waits.
    draft_mark = drafter ? drafter->draft_behind(slot_ids[0], first, start, ids,
                                                  static_cast<const std::int32_t*>(winners.data), context.stream(), tree)
                          : ops::BlockDrafter::Mark{};
    CUDA_CHECK(cudaMemcpyAsync(greedy_host.data(), winners.data, columns * 4, cudaMemcpyDeviceToHost, context.stream()));
    CUDA_CHECK(cudaEventRecord(greedy_ready, context.stream()));
    CUDA_CHECK(cudaEventSynchronize(greedy_ready));
    const auto* found = static_cast<const std::int32_t*>(greedy_host.data());
    if (tree) taken = shifter::draft_tree::accepted(tree, ids.data(), found, width);
    features_moved = drafter != nullptr;
    return {found, found + columns};
}

void Program::Impl::verify_batch(std::span<const int> slot_ids, std::span<const int> ids, int width, void* device_scores,
                                 Tensor* greedy, std::span<const std::uint32_t> trees) {
    const auto& g = geometry;
    const bool tree = std::any_of(trees.begin(), trees.end(), [](std::uint32_t word) { return word != 0; });
    if (tree && (trees.size() != slot_ids.size() || width < 1 || width > int(window_tree::kRows) || !supports_trees()))
        throw std::invalid_argument("invalid draft trees of a Qwen4 verification batch");
    taken = {};
    features_moved = false;
    const int rows_count = int(slot_ids.size());
    // A stage before the last one leaves hidden rows instead of scores.
    const bool exported = staged_exit(rows_count * width);
    if ((greedy && exported) || (!device_scores && !exported && !greedy) ||
        rows_count < 1 || width < 1 || width > std::max(mtp_depth + 1, tuning.supplied_rows) ||      // one row: a round without a draft
        rows_count > record_lanes(width) || ids.size() != std::size_t(rows_count) * width ||
        (record_rows && ((!split_first_layer && !exported) || record_width != width || record_rows + rows_count > record_lanes(width))) ||
        std::set<int>(slot_ids.begin(), slot_ids.end()).size() != slot_ids.size())
        throw std::invalid_argument("invalid Qwen4 MTP verification batch");
    context.bind_to_current_thread();
    ++begun;
    runs.begin(KernelRuns::Verify);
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
        if (native_draft) copy_device(saved_hidden.span().data, taps.span().data, saved_hidden.size());
        verified.assign(window.begin(), window.end());
        state_dirty = true;
        index_extent = std::max(index_extent, verification_start + width);
        rows[b] = {slot_ids[b], verification_start, width, b * width, {window.begin(), window.end()}, tree ? trees[b] : 0u};
    }
    host_timing.lap("rows");
    work.reset();
    if (prefill_queued) { embedding_uploaded.synchronize(); prefill_queued = false; }
    const int columns = rows_count * width;
    // The round's inputs may be queued already, for more columns than it takes.
    const bool queued = ahead && std::exchange(ahead->slot, -1) == rows[0].slot && rows_count == 1 && columns <= RoundAhead::kColumns &&
                        ahead->start == rows[0].start && std::ranges::equal(ahead->ids, ids) && external_drafts && !record_rows;
    auto embedding = queued ? ahead->embedding.slice(1, 0, columns) : alloc(g.width, columns);
    auto ngrams = queued ? ahead->ngrams.slice(1, 0, columns) : alloc(g.engram_dim, columns);
    host_timing.lap("embeddings alloc");
    const auto* staged_rows = queued ? nullptr : prepare_batch_embeddings(rows, width, embedding, ngrams, raw_rows);
    if (queued) batch_staged = {};
    host_timing.lap("embeddings");
    std::vector<int> positions;
    std::vector<std::int64_t> state_offsets;
    for (const auto& row : rows) {
        for (int t = 0; t < width; ++t) positions.push_back(row.start + t);
        state_offsets.push_back(gdn_offset(row.slot));
    }
    auto pos = queued ? ahead->positions.slice(0, 0, columns) : work.alloc(DType::I32, {columns});
    Tensor valid;
    auto offsets = queued ? ahead->offsets : work.alloc(DType::I64, {rows_count});
    if (!queued) {
        upload_control(pos.data, positions, kVerifyPositions, context.stream());
        upload_control(offsets.data, state_offsets, kVerifyOffsets, context.stream());
    }
    if (tree) {
        if (record_rows + rows_count > kTreeWindows) throw std::invalid_argument("too many draft trees in a Qwen4 verification batch");
        if (!tree_rows.size()) tree_rows = DeviceBuffer(context.device(), kTreeWindows * sizeof(WindowTreeRows));
        int longest = 0;
        for (const auto& row : rows) longest = std::max(longest, row.start);
        std::vector<WindowTreeRows> values;
        for (int b = 0; b < rows_count; ++b) {
            if (trees[b] && !tree_side_depth(rows[b].start, width, longest)) throw std::invalid_argument("this Qwen4 verification window has to be a line");
            values.push_back(window_tree_rows(trees[b], width, rows[b].start));
        }
        upload_control(static_cast<WindowTreeRows*>(tree_rows.data()) + record_rows, values, kVerifyTree, context.stream());
    }
    auto& set = records_for(width);
    SharedShape shape(this, rows, width);
    // Staged verification can append a second disjoint group while the
    // first group's scores are awaiting the scheduler's acceptance decision.
    // Keep the original layer stride so one fold commits both groups.
    auto records = set.records;
    if (record_rows) {
        const int remaining = records.spec.layers * records.spec.record_capacity - record_rows;
        records.conv = records.conv.slice(2, record_rows, remaining);
        records.key = records.key.slice(3, record_rows, remaining);
        records.value = records.value.slice(3, record_rows, remaining);
        records.gate = records.gate.slice(3, record_rows, remaining);
    }
    const bool catch_up = !external_drafts;
    const auto end = [](bool* flag) { *flag = false; };
    std::unique_ptr<bool, decltype(end)> screening(&greedy_scores, end);        // also when the pass fails
    greedy_scores = greedy && screened_head && columns <= ops::ScreenedHead::kColumns;
    std::vector<int> key{1, width, record_rows, int(catch_up) + 2 * int(greedy_scores) + 4 * int(queued) + 8 * int(tree)};
    add_shape(key);
    if (exported) key.insert(key.end(), {-1, stage.first, stage.last});     // fixed host offsets
    const bool graphable = shape_graphs();
    for (const auto& row : rows) key.push_back(row.slot);
    Tensor catch_up_positions;
    if (catch_up) {
        std::vector<int> draft_positions;
        for (const auto& row : rows) {
            if (width == 1) draft_positions.push_back(row.start - 1);
            for (int t = 0; t + 1 < width; ++t) draft_positions.push_back(row.start + t);
        }
        catch_up_positions = work.alloc(DType::I32, {int(draft_positions.size())});
        upload_control(catch_up_positions.data, draft_positions, kCatchUpPositions, context.stream());
    }
    materialize_staged(staged_rows, columns, embedding, ngrams);
    if (queued) ahead->inputs.wait(context.stream());
    const auto first_columns = [&](const Tensor& x) { return x.data ? x.slice(1, 0, columns) : x; };
    const auto engram = queued ? EngramWindow{first_columns(ahead->engram.key), first_columns(ahead->engram.value), ahead->engram.ready}
                               : engram_ahead(ngrams, true);
    const auto no_tree = [](const WindowTreeRows** pass) { *pass = nullptr; };
    std::unique_ptr<const WindowTreeRows*, decltype(no_tree)> with_tree(&tree_pass, no_tree);      // also when the pass fails
    if (tree) tree_pass = static_cast<const WindowTreeRows*>(tree_rows.data()) + record_rows;
    const auto scores = replay_or_run(batch_replay(graphable, key), [&] {
        return forward_batch(embedding, ngrams, pos, rows, width, &records, offsets, valid, graphable,
                             catch_up ? &catch_up_positions : nullptr, nullptr, &engram);
    });
    with_tree.reset();
    screening.reset();
    if (exported) context.synchronize();        // the rows are in host memory now
    else if (greedy) ops::argmax(scores, *greedy, g.vocab, exec());
    else copy_device(device_scores, scores.data, scores.bytes());
    for (int b = 0; b < rows_count; ++b) {
        auto& history = history_of(rows[b].slot);
        history.insert(history.end(), rows[b].ids.begin(), rows[b].ids.end());
        record_row[rows[b].slot] = record_rows + b;
    }
    record_width = width;
    record_rows += rows_count;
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
    if (!native_draft || !device_scores || rows_count < 1 || rows_count > sequences || int(pendings.size()) != rows_count ||
        count > mtp_depth || record_rows || std::set<int>(slot_ids.begin(), slot_ids.end()).size() != slot_ids.size())
        throw std::invalid_argument("invalid Qwen4 MTP proposal batch");
    context.bind_to_current_thread();
    ++begun;
    runs.begin(KernelRuns::Verify);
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
        if (draft_head) draft_head->refresh(active, history, pending, context.stream());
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
        std::vector<int> key{6, i};
        add_shape(key);
        const bool graphable = shape_graphs();
        for (const auto& row : rows) key.push_back(row.slot);
        replay_or_run(batch_replay(graphable, key), [&]() -> Tensor {
            const RowBatch batch{pending_dev, drafts_dev, history_dev, sizes_dev, S, rows_count, 1, i, staging, nullptr};
            CUDA_CHECK(gather_packed_columns(row_tables, batch, context.stream()));
            materialize_rows(draft_rows, staging, emb.data, context.stream());
            // The first step reads each sequence's target tap, later steps the draft streams.
            if (i == 0)
                for (int b = 0; b < rows_count; ++b)
                    copy_device(static_cast<std::byte*>(prior.data) + std::size_t(b) * row_bytes,
                                taps_of(rows[b].slot).data(), row_bytes);
            const auto hidden = mtp_block_batch(emb, prior, pos, rows, false, prior, graphable);
            auto winners = ints.slice(0, int(layout.drafts / 4) + i * S, rows_count);
            propose(hidden, slot_ids, winners, false);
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
    std::vector<int> key{7, width};
    add_shape(key);
    const bool graphable = shape_graphs();
    for (const auto& row : verify_rows) key.push_back(row.slot);
    auto* verify_staging = staging + resident_verify_staging;
    const auto row_layout = raw_layout(std::size_t(columns), nullptr);
    const auto scores = replay_or_run(batch_replay(graphable, key), [&] {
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
        return forward_batch(embedding, ngrams, pos, verify_rows, width, &set.records, offsets, valid, graphable,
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
            const int token = proposed_token(drafted_ids[i * S + b]);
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

void Program::Impl::commit_batch(std::span<const int> slot_ids, std::span<const int> counts, std::span<const std::uint32_t> paths) {
    const auto& g = geometry;
    const int rows_count = int(slot_ids.size());
    if (rows_count < 1 || counts.size() != slot_ids.size() || !record_rows || (!paths.empty() && paths.size() != slot_ids.size()) ||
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
    ++begun;
    work.reset();
    auto& set = records_for(record_width);
    // The accepted path of a draft tree may leave the first rows of the window: its rows then move to their positions.
    const auto path_of = [&](int b) { return !paths.empty() ? paths[b] : rows_count == 1 ? taken.path : 0u; };
    const auto row_of = [&](int b, int n) { return path_of(b) ? int(window_tree::on_path(path_of(b), n)) : n; };
    if (paths.empty() && taken.path && rows_count == 1 && counts[0] > taken.count) throw std::invalid_argument("a commit past the accepted path of a draft tree");
    std::vector<bool> moves(rows_count, false);
    for (int b = 0; b < rows_count; ++b) {
        if (path_of(b) && (counts[b] > int(window_tree::kRows) || (counts[b] && row_of(b, 0)))) throw std::invalid_argument("invalid path of a Qwen4 commit");
        for (int n = 1; n < counts[b]; ++n) {
            if (row_of(b, n) <= row_of(b, n - 1) || row_of(b, n) >= record_width) throw std::invalid_argument("invalid path of a Qwen4 commit");
            if (row_of(b, n) != n) moves[b] = true;
        }
    }
    const bool any_moves = std::find(moves.begin(), moves.end(), true) != moves.end();
    bool feature_moves = false;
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
        // The next draft reads the features of the text: the caller launches it once this call is back, so they are waited for below.
        if (any_moves && features.ring && !features_moved) {
            for (int b = 0; b < rows_count; ++b)
                if (moves[b]) { select(slot_ids[b]); move_features(slot_ids[b], verification_start, counts[b], path_of(b), stream); }
            if (!features_done) CUDA_CHECK(cudaEventCreateWithFlags(&features_done, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventRecord(features_done, stream));
            feature_moves = true;
        }
        // The queued draft is what the next round waits for; the fold runs once the draft leaves the card to it.
        const auto mark = std::exchange(draft_mark, {});
        const bool behind_draft = bool(mark);
        if (behind_draft) mark.wait(stream);
        upload_control(fold_sources.data, sources, kFoldSources, stream);
        upload_control(fold_columns.data, accepted, kFoldColumns, stream);
        for (int b = 0; b < rows_count; ++b) {
            if (!moves[b]) continue;
            for (const Tensor* plane : {&set.records.conv, &set.records.key, &set.records.value, &set.records.gate}) {
                const auto& spec = set.records.spec;
                const std::size_t row = plane->bytes() / (std::size_t(spec.layers) * spec.record_capacity * record_width);
                auto* window = static_cast<std::byte*>(plane->data) + row * record_width * record_row[slot_ids[b]];
                const std::size_t layer = row * record_width * spec.record_capacity;
                for (int n = 1; n < counts[b]; ++n)         // row_of(b, n) >= n: read before it is written
                    if (row_of(b, n) != n)
                        CUDA_CHECK(cudaMemcpy2DAsync(window + row * n, layer, window + row * row_of(b, n), layer, row, spec.layers,
                                                     cudaMemcpyDeviceToDevice, stream));
            }
        }
        set.fold->execute(fold_sources.slice(0, 0, record_rows), fold_sources.slice(0, 0, record_rows),
                          fold_columns.slice(0, 0, record_rows), context.execution_view(stream));
        CUDA_CHECK(cudaEventRecord(fold_done, stream));
        fold_pending = true;
        if (behind_draft) stage_behind(fold_done);
    }
    const std::size_t row_bytes = std::size_t(g.full_width()) * 2;
    // PLE: the recorded prefix after the last accepted column.
    const std::size_t ple_bytes = ple_state.size();
    for (int b = 0; b < rows_count; ++b)
        if (counts[b])
            copy_device(ple_state_of(slot_ids[b]).data(),
                        static_cast<const std::byte*>(ple_prefixes_of(slot_ids[b]).data()) + row_of(b, counts[b] - 1) * ple_bytes,
                        ple_bytes);
    for (int b = 0; b < rows_count; ++b) {
        select(slot_ids[b]);
        const int count = counts[b];
        if (native_draft) {
            const auto* prior = count ? static_cast<const std::byte*>(taps.data()) + count * row_bytes : saved_hidden.data();
            copy_device(taps.data(), prior, row_bytes);
        }
        draft_policy.bins.clear();
        if (moves[b]) {
            for (int n = 1; n < count; ++n) history[verification_start + n] = verified[row_of(b, n)];
            adopt_path(count, path_of(b), static_cast<const WindowTreeRows*>(tree_rows.data()) + record_row[active]);
        }
        history.resize(verification_start + count);
        write_committed_pages(verification_start, int(history.size()));
        verification_start = -1; drafting = false; proposal.clear(); verified.clear();
        record_row[active] = -1;
    }
    taken = {};
    if (feature_moves) CUDA_CHECK(cudaEventSynchronize(features_done));
    if (std::all_of(record_row.begin(), record_row.end(), [](int row) { return row < 0; })) {
        record_rows = 0;
        // No window is open: the expert policy learns from the round's routes and may exchange experts, as after a step.
        if (replay_policy == 5) host_policy_boundary(1, rows_count * record_width);
    }
    host_timing.lap("host");
}

// Attention's part of the commit of an accepted path: its keys, values and index keys go to its positions, and the index blocks that end in
// it are pooled again.
void Program::Impl::adopt_path(int count, std::uint32_t path, const WindowTreeRows* window) {
    const auto& g = geometry;
    const bool pools = (verification_start + count) / g.compression != (verification_start + 1) / g.compression;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        auto& layer = layers[index];
        if (layer.compact >= 0 || !owns(index)) continue;
        Tensor keys(layer.index_keys.span(), DType::BF16, {g.index_dim, index_ring});
        move_cache_path(kv->execution_view(active).layer_view(layer.indexed), keys, verification_start, path, count, exec());
        if (!pools) continue;
        Tensor blocks(layer.index_blocks.span(), protected_index ? DType::I8 : DType::BF16, {g.index_dim, index_storage_blocks()});
        commit_index_blocks(keys, tree_ints(window, offsetof(WindowTreeRows, slot)).slice(0, 1, count - 1),
                            bf_weight(prefix(index) + "self_attn.indexer.k_layernorm.weight", {g.index_dim}), blocks,
                            protected_index ? layer.index_scales.span().data : nullptr, g.compression, g.rotary, g.theta, g.eps, exec());
    }
}

// The features of an accepted path go from the ring rows of its window rows to those of its positions.
void Program::Impl::move_features(int slot, int start, int count, std::uint32_t path, cudaStream_t stream) {
    auto* ring = static_cast<std::byte*>(features.rows_of(slot));
    const std::size_t row = std::size_t(geometry.width) * sizeof(std::uint16_t), tap = features.kPositions * row;
    for (int n = 1; n < count; ++n) {               // a path's row n is at least n: read before it is written
        const int from = start + int(window_tree::on_path(path, n)), to = start + n;
        if (from != to)
            CUDA_CHECK(cudaMemcpy2DAsync(ring + (to % features.kPositions) * row, tap, ring + (from % features.kPositions) * row, tap, row,
                                         features.layers.size(), cudaMemcpyDefault, stream));
    }
}

// Draft trees need window kernels that follow them in every layer that this program runs; a layer stage has only its own.
const char* Program::Impl::tree_refusal() {
    const auto& g = geometry;
    if (!trees_refused) {
        const char* setting = kv_blocks.shared() ? "sequences share the KV cache's blocks" :
                              !protected_kv ? "the KV cache is not int8-protected" : a8_decode ? "decoding is in INT8" :
                              native_draft || features.final_rows ? "the program has a drafter of its own" : "";
        bool fits = !*setting && consistent_decode && use_tuned_qsa(g.attn_dim, g.attn_heads, g.kv_heads, tuning.flexible_qsa) &&
                    ops::detail::supports_gdn_projection_geometry(g.gdn_dim, g.gdn_value_dim, g.qk_heads, g.v_heads) && switches.value("GDN_ONE", 1);
        for (std::size_t index = 0; fits && index < layers.size(); ++index) {
            if (!owns(index)) continue;
            const auto& state = layers[index];
            if (state.compact < 0) {
                fits = bool(state.attention_output);
                continue;
            }
            ops::detail::GdnWindowChain chain;
            MemorySpan shape;                       // no memory: only the extents are asked about
            shape.bytes = std::size_t(g.width) * window_tree::kRows * 2;
            chain.x = Tensor(shape, DType::BF16, {g.width, int(window_tree::kRows)});
            chain.out = chain.x;
            chain.input = &state.gdn_input.view;
            chain.output = state.gdn_output;
            chain.controls = state.gdn_control_weights.data();
            fits = state.gdn_output && ops::detail::gdn_window_chain_supported(chain, context.capabilities());
        }
        trees_refused = *setting ? setting : fits ? "" : "its layers have no kernels for them";
    }
    return *trees_refused;
}

// While attention reads its whole prefix a tree may have any shape. Past that a row selects among the blocks of the index (draft_tree::side_depth).
// A window across the limit is a line, and so is one past the reach of the compact selection.
int Program::Impl::tree_side_depth(int start, int columns, int longest) {
    const auto& g = geometry;
    const int dense_limit = g.selection_budget + g.compression - 1;
    if (!supports_trees() || columns > int(window_tree::kRows)) return 0;
    if (start + columns > dense_limit &&
        (start < dense_limit || !protected_index ||
         !can_use_compact_decode(columns, index_block_capacity(std::max(start, longest) + columns), g.compression, g.selection_budget))) return 0;
    return shifter::draft_tree::side_depth(start, columns, dense_limit, g.compression);
}

// From the end of a queued draft and its commit's fold until the host has the next window ready, the card has nothing
// to read.  What that window reads first is asked into L2 meanwhile, from a stream of its own, in the order it is read:
// the Engram projections (engram_ahead), then the first layer's token mixing.  Half of L2 at most: on the RTX 5090 that
// is the projections (40 MB); more, after the fold has filled L2 with dirty state lines, lost what it gained.  PF_GAP
// sets the budget in MB (0 turns the asks off).
void Program::Impl::stage_behind(cudaEvent_t after) {
    const auto card = context.capabilities();
    const std::size_t budget = std::size_t(switches.value("PF_GAP", card.l2_bytes / 2 >> 20)) << 20;
    if (!budget || card.capability < 90) return;
    ops::WeightStage ranges;
    bool room = true;
    // A round queued ahead projects them beside its first layer.
    if (const int ple = geometry.ple_layer; ple >= 0 && owns(std::size_t(ple)) && !(ahead && switches.value("ROUND_AHEAD", 1))) {
        const auto base = prefix(ple) + "ple.";
        for (const auto* name : {"key_proj.weight", "value_proj.weight"}) {
            const auto& bank = weights.at(base + name);
            if (room && !bank.packed && !bank.host_resident && bank.at("weight").dtype == DType::BF16)
                room = ranges.add(raw(bank, {bank.width, bank.rows}).data, std::size_t(bank.width) * bank.rows * 2, budget);
        }
    }
    for (std::size_t layer = 0; room && layer < layers.size(); ++layer) {
        if (!owns(layer)) continue;
        const auto& state = layers[layer];
        const Weight* weights_read[2]{state.compact >= 0 ? &state.gdn_input.view : &state.attention_input.view,
                                      state.compact >= 0 ? state.gdn_output : state.attention_output};
        for (const auto* w : weights_read)
            if (room && w && w->qdata && w->qtype == QType::PQ_INT8_CHANNEL_BF16)
                room = ranges.add(w->qdata, std::size_t(w->n) * w->k, budget);
    }
    CUDA_CHECK(cudaStreamWaitEvent(window_stage_stream.stream(), after, 0));
    CUDA_CHECK(ops::stage_weights(ranges, unsigned(switches.value("PF_GAP_BLOCKS", card.multiprocessors)),
                                  unsigned(switches.value("PF_GAP_PACE", 3000)), window_stage_stream.stream()));
}

} // namespace shifter_native::models::qwen4_moe
