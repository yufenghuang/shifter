"""MTP for several sequences of one SYCL program.

Every slot is an `MtpEngine` of its own (`MtpLane`): draft cache, committed tap, open round and the device work that its last commit left.
They share the block's weights and working rows. A round of one sequence runs that engine as a program with one slot does. Several
sequences share passes: `BatchedMtp` writes the draft pairs of all pending commits and makes each draft step for all of them at once, and
`BatchedMtpProgram` verifies their windows together. `recipes.speculation.BatchedSpeculation` drives it like any other method.
"""
from __future__ import annotations

from .sycl_mtp import _DRAFT, MtpEngine, _Commit, _Round, _submission
from .windows import VerifiedWindows


class MtpLane(MtpEngine):
    """The sequence in one slot."""

    def __init__(self, group, slot):
        # The weights' views and the statistics are the group's; what follows a sequence is this lane's.
        for name in ("program", "depth", "max_rows", "width", "streams", "row", "head", "record", "candidates", "statistics",
                     "_embedding_gain", "_hidden_gain", "_rows", "_keep_width"):
            setattr(self, name, getattr(group, name))
        self._group, self._slot = group, slot
        self._layer = self._tap0_rows = self.tap0 = self.round = self._commit = None
        self._pinned, self.drafted = [], 0
        self.policy = None if group.costs is None or self.head is None else self._depth_policy(group.costs)      # for rounds of its own
        self._start_text()

    def _layer_state(self):
        if self._layer is None:
            self._layer = self._group.lane_state(self._slot)
        return self._layer


class BatchedMtp(MtpEngine):
    """The draft block for every slot of a program."""

    LANE = MtpLane
    costs = None                # what the depth policy of a sequence that runs alone starts from; None: its depth is fixed

    def __init__(self, program, depth, head="auto", adaptive=True, costs=()):
        super().__init__(program, depth, head, adaptive=False)
        self.costs = costs if adaptive else None        # of the depth policy that a sequence has while it runs alone
        self.record["depth"] = ("one width a shared round, by the shared rule; " +
                                ("adaptive" if adaptive and self.head is not None else "fixed") + " for one sequence")
        self._arena = self._norms = None
        self._group_rows = {}
        self._held = {}             # final rows of a round's earlier passes: the program keeps those of its last pass
        self.lanes = [self.LANE(self, slot) for slot in range(program.slots)]

    def lane_state(self, slot):
        """(attention state, norms, sparse index) of one slot. The caches of all slots are one arena, so a pass attends for all at once."""
        program = self.program
        device, config, base = program.weights.device, program.config, _DRAFT + "self_attn."
        if self._arena is None:
            self._arena = device.create_attention_slots(config["num_attention_heads"], config["num_key_value_heads"],
                                                        program.capacity, program.slots, False)
            self._norms = [program._raw(base + name + "_norm.weight", "<f4") for name in ("q", "k")]
        index = None
        if program.capacity > program.dense_limit:
            index = device.create_qsa_index(program.capacity, config["indexer_compress_ratio"], config["indexer_budget"],
                                            program.rotary, program.theta, program.epsilon,
                                            program._raw(base + "indexer.q_layernorm.weight", "<f4"),
                                            program._raw(base + "indexer.k_layernorm.weight", "<f4"))
        return self._arena[slot], self._norms, index

    # ---- the prompt, one sequence at a time ----

    def prompt_features(self, slot=0):
        return self.lanes[slot].prompt_features()

    def extend(self, tokens, start, slot=0):
        self.lanes[slot].extend(tokens, start)

    # ---- one pass of the block over several sequences ----

    def _fit(self, name, rows, width):
        """Working rows of a group pass: one allocation for every number of rows."""
        limit = max(self.program.group_limit, rows)
        held = self._group_rows.get(name)
        if held is None or held[1] < limit:
            held = self._group_rows[name] = self.program.weights.device.create_rows(limit * width), limit
        self.program.weights.device.fit_rows(held[0], rows * width)
        return held[0]

    def _group_block(self, lanes, starts, window, embedding, prior, step=None):
        """`window` consecutive pairs of each lane, from draft position starts[i]. With `step` (one pair each) the block proposes: returns
        the best (token, share) of every lane and the block's final streams. Without, it only fills the draft caches."""
        program, weights = self.program, self.program.weights
        device, width, streams, row = weights.device, self.width, self.streams, self.row
        rows, attention = len(lanes) * window, _DRAFT + "self_attn."
        states = [lane._layer_state() for lane in lanes]
        for (state, _, index), start in zip(states, starts, strict=True):
            state.set_frontier(start)
            if index is not None:
                index.set_frontier(start)
        fit = self._fit
        projected, normalized = fit("projected", rows, width), fit("normalized_prior", rows, row)
        weights.project_packed("mtp.fc_embedding.weight", (), resident_input=embedding, resident_output=projected)
        device.mtp_rmsnorm(prior, 0, self._hidden_gain, row, rows, program.epsilon, normalized)
        hidden_rows = fit("hidden_rows", rows, row)
        weights.project_packed("mtp.fc_hidden.weight", (), resident_input=normalized, resident_output=hidden_rows)
        residual = fit("pairs" if step is None else f"chain{step % 2}", rows, row)      # a step reads the rows of the one before it
        device.mtp_combine(hidden_rows, projected, residual, width, streams, rows)
        pending, hidden, gates = fit("pending", rows, width), fit("hidden", rows, width), fit("gates", rows, streams)
        weights.run_hyperconnection(None, "attn", (), resident=residual, resident_hidden=hidden, resident_gates=gates,
                                    base=_DRAFT + "attn_hyper_connection.")
        indexes = [index for _, _, index in states]
        if indexes[0] is not None:
            index_rows = fit("index", rows, 640)
            weights.project_bf16(attention + "indexer.index_qk_proj.weight", (), resident_input=hidden, resident_output=index_rows)
            device.qsa_advance_resident_slots(indexes, index_rows, window)
        weights.run_attention_slots(None, [state for state, _, _ in states], self._norms, program.rotary, program.theta, indexes,
                                    resident_input=hidden, resident_output=pending, base=attention)
        if step is None:
            return None, residual
        weights.run_hyperconnection(None, "mlp", (), resident=residual, resident_pending=pending, resident_old_gates=gates,
                                    resident_hidden=hidden, resident_gates=gates, base=_DRAFT + "mlp_hyper_connection.")
        weights.run_moe_decode(None, (), resident_input=hidden, resident_output=pending, base=_DRAFT + "mlp.")
        mixed = fit("mixed", rows, width)
        weights.mix_head((), (), (), resident=residual, resident_pending=pending, resident_old_gates=gates, resident_hidden=mixed,
                         base="mtp.hyper_connection_mixer.")
        return self._propose(lanes, mixed), residual

    def _embeddings(self, lanes, tokens):
        """The normalized embedding rows of one token of each lane."""
        program, count = self.program, len(lanes)
        device = program.weights.device
        residual, ngrams = self._fit("input_residual", count, self.row), self._fit("input_ngrams", count, 2048)
        device.token_inputs_rows([int(token) for token in tokens], [list(program.token_history(lane._slot)) for lane in lanes],
                                 residual, ngrams, self.streams)
        embedding = self._fit("input_embedding", count, self.width)
        device.mtp_rmsnorm(residual, self.row, self._embedding_gain, self.width, count, program.epsilon, embedding)
        return embedding

    # ---- what the last commits left ----

    def _shares(self, lane):
        """Whether a lane's draft positions can go into a pass with others: images near the end of a prompt need a pass of their own."""
        return not self.program.has_media(lane._slot)

    def _settle(self, lanes):
        """Queue the rollbacks, the true draft pairs and the committed taps of `lanes` in the caller's submission."""
        program = self.program
        lanes = [lane for lane in lanes if lane._commit is not None]
        for lane in lanes:
            if lane._commit.restore:
                program.restore_verified(lane._commit.count, lane._commit.position, lane._slot)
        left = sorted((lane for lane in lanes if lane._commit.pairs[1]), key=lambda lane: -lane._commit.pairs[1])
        while left:
            # Windows of a pass are equal: a shorter one ends with rows that the next pass over its positions writes again.
            window = left[0]._commit.pairs[1]
            part = [lane for lane in left if lane is left[0] or
                    lane._commit.position - 1 - lane._commit.pairs[1] + window <= program.capacity][:program.group_lanes(window)]
            left = [lane for lane in left if lane not in part]
            with program.wide_step(len(part) * window):
                self._write_pairs(part, window)
        for lane in lanes:
            commit, lane._commit = lane._commit, None
            lane._commit_tap(commit.round.tap, commit.round.row + commit.count - 1)

    def _write_pairs(self, lanes, window):
        device, row, width = self.program.weights.device, self.row, self.width
        rows = len(lanes) * window
        prior, embedding = self._fit("prior", rows, row), self._fit("embedding", rows, width)
        for index, lane in enumerate(lanes):
            commit, at = lane._commit, index * window
            current, (skip, pairs) = commit.round, commit.pairs
            first = max(skip, 1)            # as in MtpEngine._begin_pairs
            if skip == 0:
                device.copy_rows(prior, at, current.prior, 0, 1, row)
            if commit.count > first:
                device.copy_rows(prior, at + first - skip, current.tap, current.row + first - 1, commit.count - first, row)
            device.copy_rows(embedding, at, current.embedding, current.row + skip, pairs, width)
            for spare in range(at + pairs, at + window):
                device.copy_rows(prior, spare, current.tap, current.row, 1, row)
                device.copy_rows(embedding, spare, current.embedding, current.row, 1, width)
        self._group_block(lanes, [lane._commit.position - 1 - lane._commit.pairs[1] for lane in lanes], window, embedding, prior)

    def settle(self):
        """Do the device work of every last commit now: something else is about to use the target or its rows."""
        lanes = [lane for lane in self.lanes if lane._commit is not None]
        shared = [lane for lane in lanes if self._shares(lane)]
        for lane in lanes:
            if lane not in shared or len(shared) == 1:
                lane.settle()
        if len(shared) > 1:
            with _submission(self.program.weights):
                self._settle(shared)

    def follow(self, slots, tokens, starts):
        """An ordinary step has just run one token of each slot with its taps kept."""
        for row, (slot, token, start) in enumerate(zip(slots, tokens, starts, strict=True)):
            lane = self.lanes[slot]
            current = _Round(start, [int(token)], 0, lane.tap0, None)
            current.tap, current.embedding, current.row = self.program.tap, self.program.tap_embedding, row
            lane._commit = _Commit(current, 1, False, (int(start == 0), int(start != 0)))
            if start == 0:
                lane._start_text()
            lane.history.append(int(token))

    # ---- speculation ----

    def draft_batch(self, slots, pending, count):
        program = self.program
        with program._lock:
            lanes, count = [self.lanes[slot] for slot in slots], int(count)
            if len(lanes) == 1 or not count or not all(map(self._shares, lanes)):
                return [lane.draft(token, count) for lane, token in zip(lanes, pending, strict=True)]
            if count > self.depth or any(lane.tap0 is None or lane.round is not None or
                                         program.positions[lane._slot] + count + 1 > program.capacity for lane in lanes):
                raise ValueError("invalid Qwen4 MTP proposal")
            most, drafts = program.group_lanes(1), []
            for first in range(0, len(lanes), most):
                drafts += self._draft(lanes[first:first + most], pending[first:first + most], count)
            for lane in lanes:
                lane.drafted = count
                if lane.policy is not None:
                    lane.policy.last_width = 0          # the time until its next round of its own is not that of one round
            self.statistics["drafted"] += count * len(lanes)
            return drafts

    def _draft(self, lanes, pending, count):
        program = self.program
        device, previous, prior, steps = program.weights.device, pending, None, []
        for lane, token in zip(lanes, pending, strict=True):
            lane._refresh_context(int(token))
            lane.shares = []
        for step in range(count):
            with _submission(program.weights):
                if step == 0:
                    # The work of every pending commit comes first: this round's passes write over the rows it reads.
                    waiting = [lane for lane in self.lanes if lane._commit is not None]
                    self._settle([lane for lane in waiting if self._shares(lane)])
                    prior = self._fit("committed", len(lanes), self.row)
                    for row, lane in enumerate(lanes):
                        device.copy_rows(prior, row, lane.tap0, 0, 1, self.row)
                with program.wide_step(len(lanes)):
                    best, prior = self._group_block(lanes, [program.positions[lane._slot] - 1 + step for lane in lanes], 1,
                                                        self._embeddings(lanes, previous), prior, step)
            previous = [token for token, _ in best]
            for lane, (_, share) in zip(lanes, best):
                lane.shares.append(share)
            steps.append(previous)
        return [list(tokens) for tokens in zip(*steps)]

    def verify_batch(self, slots, windows, greedy):
        """Every position's scores (or best tokens) of equal windows, in as few passes as the program takes. Leaves a round open per slot."""
        program = self.program
        with program._lock:
            if len(slots) == 1:
                return self.lanes[slots[0]].verify(windows[0], argmax=greedy)
            width, lanes = len(windows[0]), [self.lanes[slot] for slot in slots]
            if (not 1 <= width <= max(self.depth + 1, program.verification_rows) or
                    any(lane.tap0 is None or lane.round is not None for lane in lanes)):
                raise ValueError("invalid Qwen4 MTP verification")
            self.settle()
            values, most = [], program.group_lanes(width)
            for first in range(0, len(slots), most):
                part, ids = slots[first:first + most], windows[first:first + most]
                marks = [program.mark(slot) for slot in part]
                values.extend(program.verify_windows_scored(part, ids, greedy=greedy, tap=True))
                tap, embedding = program.tap, program.tap_embedding
                if first + most < len(slots):       # the next pass writes over them
                    tap, embedding = self._hold(first // most, len(part) * width, tap, embedding)
                for index, (slot, mark, window) in enumerate(zip(part, marks, ids, strict=True)):
                    lane = self.lanes[slot]
                    current = _Round(mark.start, window, lane.drafted, lane.tap0, mark.history)
                    current.tap, current.embedding, current.row = tap, embedding, index * width
                    lane.round = current
            return values

    def _hold(self, index, rows, tap, embedding):
        device, most = self.program.weights.device, self.program.group_limit
        held = self._held.get(index)
        if held is None:
            held = self._held[index] = device.create_rows(most * self.row), device.create_rows(most * self.width)
        with _submission(self.program.weights):
            device.copy_rows(held[0], 0, tap, 0, rows, self.row)
            device.copy_rows(held[1], 0, embedding, 0, rows, self.width)
        return held

    # ---- sequence events ----

    def reset(self, slot=None):
        for lane in self.lanes if slot is None else (self.lanes[slot],):
            lane.reset()

    def abort(self):
        for lane in self.lanes:
            lane.abort()

    def close(self):
        for lane in self.lanes:
            lane.close()
        self._arena = None
        self._group_rows, self._held = {}, {}
        super().close()


class BatchedMtpProgram(VerifiedWindows):
    """The SYCL program with a draft block for every slot. The block keeps the rounds: its commit is part of the next draft."""

    def draft_batch(self, slots, pending, count):
        return self.drafter.draft_batch(list(slots), [int(token) for token in pending], int(count))

    def draft(self, slot, pending, count):
        return self.draft_batch([slot], [pending], count)[0]

    def _verify(self, slots, ids, greedy, plans=None):
        return self.drafter.verify_batch(list(slots), [[int(token) for token in window] for window in ids], greedy)

    def commit_batch(self, slots, counts):
        for slot, count in zip(slots, counts, strict=True):
            lane = self.drafter.lanes[slot]
            if count:
                lane.commit(count)
            else:
                lane.abort()

    def abort(self, slot):
        self.drafter.lanes[slot].abort()

    def processed(self, slot, tokens, start):
        pass                    # the prefill fills the draft cache itself (`MtpEngine.extend`, `prompt_features`)

    def reset_slot(self, slot):
        self.drafter.reset(slot)

    def save(self, slot):
        return self.drafter.lanes[slot].save()

    def resume(self, slot, state):
        self.drafter.lanes[slot].resume(slot, state)

    def close(self):
        pass                    # the program closes its draft block
