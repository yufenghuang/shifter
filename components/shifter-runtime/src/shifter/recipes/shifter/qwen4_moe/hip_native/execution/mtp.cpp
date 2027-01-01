#include "hip/hip_runtime.h"
#include "shifter/native/host/draft_tree.h"
#include "shifter/kernels/hip/linear_attention/gated_delta_net/replay/launch.h"
#include "shifter/kernels/hip/common/host/operands.h"
#include "shifter/recipes/shifter/qwen4_moe/hip_native/program_impl.h"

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
        // A long chunk goes through the draft layer in windows, as through the attention of the target.
        const int window = windowed_prefill ? kPrefillWindow : n;
        for (int first=0; first<n; first+=window) {
            const int rows=std::min(window,n-first);
            auto scope=work.scope();
            mtp_block(embedding.slice(1,skip+first,rows),tap_rows(skip+first,rows),pos.slice(0,first,rows),start+skip-1+first,true);
        }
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
        CUDA_CHECK(hipMemcpyAsync(readback,winner.data,8,hipMemcpyDeviceToHost,context.stream()));
        context.synchronize();
        draft_policy.step_done(i, settled);
        const int token=readback[0];
        proposal.push_back(proposed_token(token));
        prior=Tensor(draft_hidden.span(),DType::BF16,{geometry.full_width(),1});
        const auto choice=draft_policy.decide(i,count,std::bit_cast<float>(readback[1]),exact_recurrence());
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
        CUDA_CHECK(hipMemcpyAsync(rows + (1 + active) * bytes, rows, bytes, hipMemcpyDeviceToDevice, context.stream()));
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
    {
        // Committed rows end with the target's token: drafts before it were accepted, the next one rejected.
        draft_policy.settle(std::max(0, count - 1));
    }
    if (!record_row.empty() && record_row[active] >= 0) {
        const int slot = active;
        commit_batch(std::span<const int>(&slot, 1), std::span<const int>(&count, 1));
        return;
    }
    if (verification_start<0 || count<0 || count>int(verified.size()))
        throw std::invalid_argument("invalid Qwen4 MTP commit");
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
                CUDA_CHECK(hipMemcpyAsync(state.data, prefix, state.bytes, hipMemcpyDeviceToDevice, stream));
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
            CUDA_CHECK(hipMemcpyAsync(packed, host, raw_bytes(staged), hipMemcpyHostToDevice, context.stream()));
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
        CUDA_CHECK(hipMemcpyAsync(winners.data(), top.data, sizeof(int) * rows_count, hipMemcpyDeviceToHost,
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
        CUDA_CHECK(hipMemcpyAsync(staged, host.data(), host.size(), hipMemcpyHostToDevice, context.stream()));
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
    const int key = 2 * width + record_side;
    if (auto found = record_sets.find(key); found != record_sets.end()) return found->second;
    auto& storage = record_side ? record_storage_ahead : record_storage;
    const auto spec = replay_spec(width);
    if (!ops::detail::gated_delta_net::find_fold_geometry(spec))
        throw std::invalid_argument("this GDN geometry requires per-sequence MTP verification");
    if (!storage.size()) {
        std::size_t widest = 0;
        for (const int rows : {drafted_width(), verification_width()}) {
            LayoutBuilder records;
            plan_gdn_replay_records(records, replay_spec(rows));
            widest = std::max(widest, records.finish());
        }
        storage = DeviceBuffer(context.device(), widest);
    }
    LayoutBuilder builder;
    const auto layout = plan_gdn_replay_records(builder, spec);
    const auto bytes = builder.finish();
    if (bytes > storage.size()) throw std::invalid_argument("the window is wider than the prepared verifier");
    RecordSet set;
    set.records = GdnReplayRecords(storage.span().subspan(0, bytes), layout);
    if (!fold_offsets.size()) fold_offsets = DeviceBuffer(context.device(), std::size_t(sequences) * 8);
    const Tensor offsets(fold_offsets.span(), DType::I64, {record_lanes(width)});
    set.fold = std::make_unique<ops::GdnReplayFoldPlan>(set.records, gdn_states->all_layers_view(offsets));
    return record_sets.emplace(key, std::move(set)).first->second;
}

void Program::Impl::verify_batch(std::span<const int> slot_ids, std::span<const int> ids, int width, void* device_scores,
                                 std::span<const std::uint32_t> trees) {
    const auto& g = geometry;
    const int rows_count = int(slot_ids.size());
    const bool shaped = std::ranges::any_of(trees, [](std::uint32_t tree) { return tree != 0; });
    if (shaped && (int(trees.size()) != rows_count || rows_count > kShapedWindows || width > ops::pass::kRoundRows ||
                   std::ranges::any_of(slot_ids, [&](int slot) { return !tree_keys(int(history_of(slot).size()) + width); })))
        throw std::invalid_argument("these windows cannot be draft trees");        // limit_tree says so before one is drafted
    // A stage before the last one leaves hidden rows instead of scores.
    const bool exported = staged_exit(rows_count * width);
    if ((!device_scores && !exported && !greedy_round.open) || rows_count < 1 || width < 1 || width > std::max(mtp_depth + 1, tuning.supplied_rows) ||
        rows_count > record_lanes(width) || ids.size() != std::size_t(rows_count) * width ||
        (record_rows && ((!split_first_layer && !exported) || record_width != width || record_rows + rows_count > record_lanes(width))) ||
        std::set<int>(slot_ids.begin(), slot_ids.end()).size() != slot_ids.size())
        throw std::invalid_argument("invalid Qwen4 MTP verification batch");
    context.bind_to_current_thread();
    ++begun;
    if (!record_rows) record_side = 0;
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
        verified_tree = shaped ? trees[b] : 0;
        path_settled = false;
        state_dirty = true;
        index_extent = std::max(index_extent, verification_start + width);
        rows[b] = {slot_ids[b], verification_start, width, b * width, {window.begin(), window.end()}, b, verified_tree};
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
    const auto line = [](Program::Impl* m) { m->ahead.shape = nullptr; m->ahead.depths = nullptr; };
    std::unique_ptr<Program::Impl, decltype(line)> tree_pass(nullptr, line);           // also when the pass fails
    if (shaped) { tree_pass.reset(this); shape_windows(rows, width); }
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
    std::vector<int> key{1, width, record_rows, int(catch_up)};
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
    const PassGroupScope grouped(this, columns, width);
    const auto engram = engram_ahead(ngrams, true);
    const auto scores = replay_or_run(batch_replay(graphable && !chained(columns), key), [&] {
        return forward_batch(embedding, ngrams, pos, rows, width, &records, offsets, valid, graphable,
                             catch_up ? &catch_up_positions : nullptr, nullptr, &engram);
    });
    tree_pass.reset();
    if (exported) context.synchronize();        // the rows are in host memory now
    else if (greedy_round.open) finish_greedy_window(scores, ids, width);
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
    // The narrow kernels draft and verify faster in two calls (54 against 144 ms for eight sequences) than the one graph over resident rows.
    if (!resident_rows || count < 1 || tuning.narrow_pass > 1) {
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
    CUDA_CHECK(hipMemcpyAsync(device, host, layout.drafts, hipMemcpyHostToDevice, context.stream()));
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
    CUDA_CHECK(hipMemcpyAsync(host + layout.drafts, device + layout.drafts, std::size_t(count) * S * 4,
                               hipMemcpyDeviceToHost, context.stream()));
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
    const PassGroupScope grouped(this, columns, width);
    auto* verify_staging = staging + resident_verify_staging;
    const auto row_layout = raw_layout(std::size_t(columns), nullptr);
    const auto scores = replay_or_run(batch_replay(graphable && !chained(columns), key), [&] {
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

void Program::Impl::commit_records(const GdnReplayRecords& records, const Tensor& sources, const Tensor& accepted, hipStream_t stream, const std::uint32_t* paths) {
    const auto states = gdn_states->all_layers_view(sources);
    const ops::pass::GdnCommit commit{records.conv.data, records.key.data, records.value.data, records.gate.data,
        ops::common::operand::state_field_base<float>(states.recurrent), ops::common::operand::state_field_base<std::uint16_t>(states.conv),
        std::int64_t(states.recurrent.field.layer_stride / sizeof(float)), std::int64_t(states.conv.field.layer_stride / sizeof(std::uint16_t)),
        static_cast<const std::int64_t*>(sources.data), static_cast<const std::int32_t*>(accepted.data), records.spec.record_capacity,
        records.spec.width, paths};
    CUDA_CHECK(ops::pass::commit_gdn(commit, int(sources.ne[0]), records.spec.layers, stream));
}

void Program::Impl::commit_batch(std::span<const int> slot_ids, std::span<const int> counts, std::span<const std::uint32_t> paths) {
    const auto& g = geometry;
    const int rows_count = int(slot_ids.size());
    if (rows_count < 1 || counts.size() != slot_ids.size() || !record_rows ||
        std::set<int>(slot_ids.begin(), slot_ids.end()).size() != slot_ids.size())
        throw std::invalid_argument("invalid Qwen4 MTP commit batch");
    host_timing.phase = "";
    host_timing.lap("gap verify->commit");
    host_timing.phase = "commit ";
    std::vector<std::uint32_t> stay(rows_count, shifter::window_tree::kLinePath);
    bool shaped = false;
    for (int b = 0; b < rows_count; ++b) {
        select(slot_ids[b]);
        if (record_row[active] < 0 || verification_start < 0 || counts[b] < 0 || counts[b] > int(verified.size()))
            throw std::invalid_argument("invalid Qwen4 MTP commit");
        // The rows of a draft tree that stay, by depth: as given, or as the window's best tokens say.
        if (!verified_tree) continue;
        if (b < int(paths.size()) && paths[b]) stay[b] = paths[b];
        else if (counts[b] && rows_count == 1 && greedy_round.decided) stay[b] = stays();
        for (int depth = 0; depth < counts[b]; ++depth) {
            const int row = int(shifter::window_tree::on_path(stay[b], depth));
            if (row >= int(verified.size()) || (depth ? int(shifter::window_tree::parent(verified_tree, row)) != int(shifter::window_tree::on_path(stay[b], depth - 1)) : row))
                throw std::invalid_argument("a commit of rows that are no path of the draft tree");
        }
        shaped = true;
    }
    context.bind_to_current_thread();
    ++begun;
    work.reset();
    const auto row_of = [&](int b, int depth) { return int(shifter::window_tree::on_path(stay[b], depth)); };
    if (shaped) settle_paths(slot_ids, counts, stay);
    // What the card worked out for the pass behind this window may be the decision: then the state is folded already.
    const bool followed = rows_count == 1 && commit_ahead(slot_ids[0], counts[0]);
    auto& set = records_for(record_width);
    // GDN: fold each accepted prefix into the slot's record; zero-length rows are untouched.
    std::vector<std::int64_t> sources(record_rows, 0);
    std::vector<std::int32_t> accepted(record_rows, 0);
    std::vector<std::uint32_t> folded(record_rows, shifter::window_tree::kLinePath);
    for (int b = 0; b < rows_count; ++b) {
        sources[record_row[slot_ids[b]]] = gdn_offset(slot_ids[b]);
        accepted[record_row[slot_ids[b]]] = counts[b];
        folded[record_row[slot_ids[b]]] = stay[b];
    }
    if (!fold_ready) {
        CUDA_CHECK(hipEventCreateWithFlags(&fold_ready, hipEventDisableTiming));
        CUDA_CHECK(hipEventCreateWithFlags(&fold_done, hipEventDisableTiming));
        fold_sources_buffer = DeviceBuffer(context.device(), kFoldRows * sizeof(std::int64_t));
        fold_columns_buffer = DeviceBuffer(context.device(), kFoldRows * sizeof(std::int32_t));
        fold_paths_buffer = DeviceBuffer(context.device(), kFoldRows * sizeof(std::uint32_t));
    }
    if (!followed) {
        const Tensor fold_sources(fold_sources_buffer.span(), DType::I64, {kFoldRows});
        const Tensor fold_columns(fold_columns_buffer.span(), DType::I32, {kFoldRows});
        const auto stream = fold_stream.stream();
        CUDA_CHECK(hipEventRecord(fold_ready, context.stream()));
        CUDA_CHECK(hipStreamWaitEvent(stream, fold_ready, 0));
        upload_control(fold_sources.data, sources, kFoldSources, stream);
        upload_control(fold_columns.data, accepted, kFoldColumns, stream);
        if (shaped) upload_control(fold_paths_buffer.data(), folded, kFoldPaths, stream);
        const auto offsets = fold_sources.slice(0, 0, record_rows), columns = fold_columns.slice(0, 0, record_rows);
        if (exact_recurrence() && record_width <= ops::pass::kRows)
            commit_records(set.records, offsets, columns, stream, shaped ? static_cast<const std::uint32_t*>(fold_paths_buffer.data()) : nullptr);
        else set.fold->execute(offsets, offsets, columns, context.execution_view(stream));
        CUDA_CHECK(hipEventRecord(fold_done, stream));
        fold_pending = true;
    }
    const std::size_t row_bytes = std::size_t(g.full_width()) * 2;
    // PLE: the recorded prefix after the last accepted column.
    const std::size_t ple_bytes = ple_state.size();
    for (int b = 0; b < rows_count; ++b)
        if (counts[b] && !followed)
            copy_device(ple_state_of(slot_ids[b]).data(),
                        static_cast<const std::byte*>(ple_prefixes_open(slot_ids[b]).data()) + std::size_t(row_of(b, counts[b] - 1)) * ple_bytes,
                        ple_bytes);
    for (int b = 0; b < rows_count; ++b) {
        select(slot_ids[b]);
        const int count = counts[b];
        if (native_draft) {
            const auto* prior = count ? static_cast<const std::byte*>(taps.data()) + count * row_bytes : saved_hidden.data();
            copy_device(taps.data(), prior, row_bytes);
        }
        draft_policy.bins.clear();
        history.resize(verification_start + count);
        if (verified_tree) for (int depth = 0; depth < count; ++depth) history[verification_start + depth] = verified[row_of(b, depth)];
        verified_tree = 0;
        path_settled = false;
        write_committed_pages(verification_start, int(history.size()));
        verification_start = -1; drafting = false; proposal.clear(); verified.clear();
        record_row[active] = -1;
    }
    if (std::all_of(record_row.begin(), record_row.end(), [](int row) { return row < 0; })) {
        record_rows = 0;
        // No window is open: the expert policy learns from the round's routes and may exchange experts, as after a step.
        if (replay_policy == 5) host_policy_boundary(1, rows_count * record_width);
    }
    if (shaped && tap_host.size()) rows_moved->synchronize();       // a drafter on another card gets its features from the host, right behind the commit
    host_timing.lap("host");
}

} // namespace shifter_native::models::qwen4_moe
