"""MTP speculative decoding for the Qwen4 SYCL program: draft block, verification transactions, draft-cache upkeep.

The draft layer (`mtp.layers.0`) is one more hyperconnection transformer layer with its own attention cache. At draft
position q it consumes the pair (final residual streams of the target at position q, embedding of the token at q + 1):

    streams = fc_hidden(rmsnorm_offset(tap)) (per stream) + broadcast(fc_embedding(rmsnorm_offset(embedding)))
    attention / MoE / head mixer as in a target layer, then the shared draft head (sycl_draft_head.py)

A round drafts up to `depth` tokens (draft step i consumes the previously drafted token at position P - 1 + i, the first
step the target's committed tap), verifies [pending, drafts...] with the target, and commits the accepted prefix:
the target's recurrent state is rolled back to the accepted position, the attention caches are truncated and the draft cache is
caught up with the true target taps of the accepted rows (the speculative pairs written while drafting are overwritten).
A commit only notes that device work: the next draft puts it at the head of its own submission, where the accepted rows and
the first draft step are one pass of the block. The steps of a draft are chained on the device, without the host between them.

Verification is ONE decode-width step over the k + 1 tokens of the single sequence. The recurrent layers (GDN matrices and
convolution histories, the Engram history) write their state after every prefix of the step into snapshot slots while they
run, so a rollback to the accepted prefix is a copy; the attention caches are truncated by their frontier.
"""

from contextlib import contextmanager

import numpy as np

from shifter.recipes.draft_head import ProposalTail, describe
from shifter.recipes.contracts import DrafterState

from .staged.model import TargetNeeds
from .draft_head import DraftHead
from .proposal_tokens import BANK, VOCABULARY
from .sycl_draft_head import SyclDraftHead
from .sycl_speculation import Mark
from .sycl_weights import native_module

_DRAFT = "mtp.layers.0."
PROMPT_ROWS = 2048              # positions per draft-block call (the general hyperconnection path limits tokens x 2048)
WORKSPACE_BYTES = 384 << 20     # the block's working rows for that many positions
# What the depth policy assumes before it has measured this card (SQ3_K_XL on the B70): a draft step, then rounds of one to four rows.
DRAFT_MS, ROUND_MS = 0.9, [8.4, 9.0, 9.5, 10.1]


@contextmanager
def _submission(weights):
    batched = weights.begin_batch()
    try:
        yield
        if batched:
            weights.end_batch()
    except BaseException:
        if batched:
            weights.end_batch(True)
        raise


@contextmanager
def _inside(weights):
    """Stand-in for `_submission` when the caller already queues everything in one submission."""
    yield


class _Commit:
    """The device work of a committed round, until the next submission does it."""

    def __init__(self, current, count, restore, pairs):
        self.round, self.count, self.position = current, count, current.start + count
        self.restore = restore      # whether rejected rows must leave the recurrent state
        self.pairs = pairs          # accepted rows whose draft pairs must be rewritten: (first tap source, rows)


class _Round:
    """One speculative round between verify and commit/abort."""

    def __init__(self, start, ids, drafted, prior, history):
        self.start = start
        self.ids = ids
        self.drafted = drafted
        self.prior = prior         # the committed tap before the round (tap row 0)
        self.history = history     # the Engram token history before the round
        self.tap = None            # final residual rows of every verified position ([rows][4 * 2048] device rows)
        self.embedding = None      # the normalized embedding rows of the verified tokens ([rows][2048])
        self.row = 0               # first of the round's rows in those two: a pass over several sequences holds them all


class MtpEngine:
    """Draft, verify and commit one sequence of a SyclProgram, the one in slot `_slot` (sycl_batched_mtp.py runs several)."""

    @staticmethod
    def requirements(depth, draft_model=None, direct_sq4=False):
        return TargetNeeds(verification_rows=depth + 1, embedding=True, head=True, consistent_verification=True,
                           device_bytes=WORKSPACE_BYTES + SyclDraftHead.device_bytes(DraftHead(), 1))

    def __init__(self, program, depth, head="auto", adaptive=True, costs=()):
        if not 1 <= depth <= 8:
            raise ValueError("MTP depth must be between 1 and 8")
        self.program = program
        self.depth = depth
        self.max_rows = depth + 1       # of a decode step
        weights = program.weights
        self.width = program.width
        self.streams = program.streams
        self.row = self.width * self.streams
        # `head`: "full" scores every token, "optimized" takes the shared draft head, "auto" does so where the frequent tokens are known.
        # Both read the target's own output head in place; a short copy of it in the model file is not loaded.
        vocabulary = weights.reader.config["vocab_size"]
        listed = vocabulary == VOCABULARY or BANK in weights.reader.banks
        if head == "optimized" and not listed:
            raise ValueError("speculative.mtp_draft_head: optimized needs a list of frequent tokens for this vocabulary")
        plan = DraftHead.resolve(0 if head == "full" or not listed else None, vocabulary)
        self.head = SyclDraftHead(weights, plan, vocabulary, program.slots) if plan.tokens else None
        self.candidates = vocabulary
        self.record = {"checkpoint": "the MTP block of the model file", "activations": "BF16",
                       **(self.head.record if self.head else {**describe(plan, 0), "candidates": vocabulary})}
        # One request alone: the shared policy decides after each draft whether it is worth its row, by the draft head's confidence.
        if adaptive:
            self.policy = self._depth_policy(costs)
        self.record["depth"] = "adaptive" if self.policy else "fixed"
        self._start_text()
        self._embedding_gain = weights.raw_tensor("mtp.pre_fc_norm_embedding.weight", self.width, "F32")
        self._hidden_gain = weights.raw_tensor("mtp.pre_fc_norm_hidden.weight", self.row, "F32")
        self._layer = None
        self._scratch = {}
        self._wide = 0        # the prompt width whose working rows are kept
        self._tap0_rows = None
        self._pinned = []     # buffers of queued, not yet submitted work (must outlive the submission)
        self.tap0 = None      # the committed tap: final residual rows of the last committed position
        self.round = None
        self._commit = None   # what the last commit left for the next submission
        self.drafted = 0
        self.statistics = {"drafted": 0, "rounds": 0, "accepted": 0}

    def capture_embeddings(self, count, residual, target):
        """The normalized token embeddings of a pass being recorded, read from stream 0 of its first residual rows."""
        self.program.weights.device.mtp_rmsnorm(residual, self.row, self._embedding_gain, self.width, count, self.program.epsilon, target)

    # ---- the sequence's own rows of the draft head ----

    def _start_text(self):
        """No committed tokens: a sequence starts."""
        self.history, self.shares = [], []
        if self.head is not None:
            self.tail = ProposalTail(self.head.static)
        self._context = None        # the table for the next pass of the draft head, where it changed

    def _refresh_context(self, pending):
        if self.head is not None and self.tail.refresh(self.history, pending):
            self._context = self.tail.table

    def _propose(self, lanes, mixed):
        """Record the output head over one row of each lane and submit: the best token of each, and its share of the candidates that were scored exactly: of
        the whole vocabulary with the full head."""
        weights, device, rows = self.program.weights, self.program.weights.device, len(lanes)
        if self.head is None:
            logits = self._rows("logits", rows * self.candidates)
            weights.project_packed("lm_head.weight", (), resident_input=mixed, resident_output=logits)
            if self.policy is not None:
                return device.argmax_shares(logits, rows, self.candidates)
            return [(token, None) for token in device.argmax_rows(logits, rows, self.candidates)]
        for lane in lanes:
            if lane._context is not None:
                self.head.context(lane._slot, lane._context)
                lane._context = None
        return self.head.best(mixed, [lane._slot for lane in lanes])

    def _depth_policy(self, costs):
        policy = native_module().DraftPolicy(DRAFT_MS, ROUND_MS)
        policy.configure(True, list(costs), self.depth)
        return policy

    # ---- helpers ----

    def _commit_tap(self, source, row):
        """Keep tap row `row` of `source` as the committed tap (persistent buffer, no allocation per round)."""
        device = self.program.weights.device
        if self._tap0_rows is None:
            self._tap0_rows = device.create_rows(self.row)
        device.copy_rows(self._tap0_rows, 0, source, row, 1, self.row)
        self.tap0 = self._tap0_rows

    def _rows(self, name, elements):
        """Device rows reused between calls (only for buffers whose work has completed before the next use)."""
        key = (name, elements)
        rows = self._scratch.get(key)
        if rows is None:
            rows = self._scratch[key] = self.program.weights.device.create_rows(elements)
        return rows

    def _keep_width(self, size):
        """Before a prompt pass of `size` pairs: drop the working rows of the last prompt width, or every new prompt length
        would leave its own set on the card. Those of decode steps stay."""
        if size > self.max_rows and size != self._wide:
            self._scratch = {key: rows for key, rows in self._scratch.items()
                             if key[1] <= self.max_rows * self.row or key[0].startswith("group")}
            self._wide = size

    _slot = 0
    policy = None           # sequences that share rounds have the shared width rule instead

    def _pairs(self, left, limit):
        """Pairs of one prompt pass. Those of a prompt with images never come alone: a single row takes the decode path."""
        size = min(limit, left)
        return size - 1 if left - size == 1 and (self.program._media or {}).get(self._slot) else size

    def _layer_state(self):
        if self._layer is None:
            program = self.program
            device = program.weights.device
            config = program.config
            base = _DRAFT + "self_attn."
            state = device.create_attention(config["num_attention_heads"],
                                            config["num_key_value_heads"], program.capacity)
            qsa = None
            if program.capacity > program.dense_limit:
                qsa = device.create_qsa_index(
                    program.capacity, config["indexer_compress_ratio"], config["indexer_budget"],
                    program.rotary, program.theta, program.epsilon,
                    program._raw(base + "indexer.q_layernorm.weight", "<f4"),
                    program._raw(base + "indexer.k_layernorm.weight", "<f4"))
            norms = [program._raw(base + name + "_norm.weight", "<f4") for name in ("q", "k")]
            self._layer = (state, norms, qsa)
        return self._layer

    def _token_embedding(self, token):
        """The normalized embedding row of one token (draft input), computed on the device."""
        program = self.program
        device = program.weights.device
        residual = self._rows("input_residual", self.row)
        ngrams = self._rows("input_ngrams", 2048)
        device.token_inputs([int(token)], list(program.token_history(self._slot)), residual, ngrams, self.streams)
        embedding = self._rows("input_embedding", self.width)
        device.mtp_rmsnorm(residual, self.row, self._embedding_gain, self.width, 1,
                           program.epsilon, embedding)
        return embedding

    # ---- draft layer ----

    def block(self, embedding, prior, tokens, start, kv_only, token=None, submit=True, step=None):
        """Run the draft layer over `tokens` consecutive positions beginning at `start`.

        `embedding` holds the normalized token embeddings ([tokens][2048] device rows; `token` instead names the one
        token whose embedding is decoded inside the same submission) and `prior` the taps ([tokens][4 * 2048] device
        rows); returns the proposed (token id, share) (None for `kv_only`, which only fills the draft cache) and the final
        streams of the block. `submit=False` queues the work into the caller's open submission
        (kv_only blocks: nothing is read back). A pass of several positions that
        proposes does so from its last one.
        """
        program = self.program
        weights = program.weights
        device = weights.device
        width, streams, row = self.width, self.streams, self.row
        state, norms, qsa = self._layer_state()
        state.set_frontier(start)
        if qsa is not None:
            qsa.set_frontier(start)
        attention = _DRAFT + "self_attn."
        winners = None
        if not submit and not kv_only:
            raise ValueError("a block that reads back its proposal needs its own submission")
        with program.media_positions(self._slot, start, tokens), (_submission if submit else _inside)(weights):
            if token is not None:
                embedding = self._token_embedding(token)
            projected = self._rows("projected", tokens * width)
            weights.project_packed("mtp.fc_embedding.weight", (), resident_input=embedding, resident_output=projected)
            normalized_prior = self._rows("normalized_prior", tokens * row)
            device.mtp_rmsnorm(prior, 0, self._hidden_gain, row, tokens, program.epsilon, normalized_prior)
            hidden_rows = self._rows("hidden_rows", tokens * row)
            weights.project_packed("mtp.fc_hidden.weight", (), resident_input=normalized_prior, resident_output=hidden_rows)
            if step is not None:
                residual = self._rows(f"chain{step % 2}", tokens * row)     # a step reads the rows of the one before it
            else:
                residual = device.create_rows(tokens * row)
                if not submit:
                    self._pinned.append(residual)   # the caller drops it; the queued work still uses it
            device.mtp_combine(hidden_rows, projected, residual, width, streams, tokens)
            pending = self._rows("pending", tokens * width)
            hidden = self._rows("hidden", tokens * width)
            gates = self._rows("gates", tokens * streams)
            weights.run_hyperconnection(None, "attn", (), resident=residual,
                                        resident_hidden=hidden, resident_gates=gates,
                                        base=_DRAFT + "attn_hyper_connection.")
            if qsa is not None:
                index_rows = self._rows("index", tokens * 640)
                weights.project_bf16(attention + "indexer.index_qk_proj.weight", (), resident_input=hidden, resident_output=index_rows)
                device.qsa_advance_resident(qsa, index_rows, tokens)
            weights.run_attention(None, (), state, norms, program.rotary, program.theta, qsa, resident_input=hidden, resident_output=pending, base=attention)
            if not kv_only:
                if tokens > 1:
                    last, wide = tokens - 1, (residual, pending, gates)
                    residual, pending, gates = (self._rows("last_residual", row), self._rows("pending", width),
                                                self._rows("gates", streams))
                    for target, source, size in zip((residual, pending, gates), wide, (row, width, streams)):
                        device.copy_rows(target, 0, source, last, 1, size)
                    hidden = self._rows("hidden", width)
                    tokens = 1
                weights.run_hyperconnection(None, "mlp", (), resident=residual,
                                            resident_pending=pending, resident_old_gates=gates, resident_hidden=hidden,
                                            resident_gates=gates, base=_DRAFT + "mlp_hyper_connection.")
                weights.run_moe_decode(None, (), resident_input=hidden, resident_output=pending,
                                       base=_DRAFT + "mlp.")
                mixed = self._rows("mixed", tokens * width)
                weights.mix_head((), (), (), resident=residual, resident_pending=pending,
                                 resident_old_gates=gates, resident_hidden=mixed, base="mtp.hyper_connection_mixer.")
                winners = self._propose([self], mixed)
        return winners, residual

    # ---- target prefill hook ----

    def extend(self, tokens, start):
        """Fill the draft cache for a chunk that `advance(tap=True)` just processed at positions start...

        Pair q is (target tap at q, embedding of the token at q + 1) stored at draft position q; the first position of
        the sequence has no pair of its own, and the chunk's last tap becomes the committed tap for the next chunk.
        """
        program = self.program
        weights = program.weights
        device = weights.device
        count = len(tokens)
        if start == 0:
            self._start_text()
        self.history.extend(int(token) for token in tokens)
        tap, embedding, row, width = program.tap, program.tap_embedding, self.row, self.width
        if tap is None or embedding is None or program.tap_count != count:
            raise RuntimeError("MTP draft cache needs the chunk's taps (advance with tap=True)")
        skip = 1 if start == 0 else 0
        offset = 0
        while offset < count - skip:
            size = self._pairs(count - skip - offset, PROMPT_ROWS)
            self._keep_width(size)
            prior = self._rows("extend_prior", size * row)
            chunk = self._rows("extend_embedding", size * width)
            first = skip + offset - 1   # tap row of the first pair; -1 is the previous chunk's last tap
            copied = 0
            with _submission(weights):
                if first < 0:
                    device.copy_rows(prior, 0, self.tap0, 0, 1, row)
                    copied, first = 1, 0
                if size > copied:
                    device.copy_rows(prior, copied, tap, first, size - copied, row)
                device.copy_rows(chunk, 0, embedding, skip + offset, size, width)
            self.block(chunk, prior, size, start + skip + offset - 1, True)
            offset += size
        self._commit_tap(tap, count - 1)

    # ---- a prompt that a native prefill ran: it fills this layer's cache itself, from its own final rows ----

    def prompt_features(self):
        """The native prefill hands every window's final rows to the draft layer, which fills its cache behind the window."""
        from .prompt_features import PromptFeatures
        return PromptFeatures(reader="mtp", caches=lambda: {"mtp": self.prompt_state()},
                              window=lambda stage, first, rows: self.adopt_window(stage, rows - (first == 0)),
                              finish=lambda ids, start, read: self.adopt_prompt(ids, start, read("mtp.tap", "<f4")),
                              last=lambda: None if self.tap0 is None else np.array(
                                  self.program.weights.device.read_bytes(self.tap0, 0, self.row * 4), np.float32))

    def prompt_state(self):
        """The attention cache and its index (or None), into which the prefill writes the pairs of the prompt."""
        state, _, index = self._layer_state()
        return state, index

    def adopt_window(self, stage, pairs):
        """The prefill left `pairs` more index rows at row `stage` of the index stage."""
        index = self._layer_state()[2]
        if index is not None and pairs:
            index._advance_staged(stage, pairs)

    def adopt_prompt(self, tokens, start, final):
        """The cache holds the pairs of the text up to the end of `tokens`, which begin at `start`; `final` is the final row of the last position."""
        before = self.history[:] if start else []
        if len(before) != start:
            raise ValueError("the draft layer's history must follow the processed tokens")
        self._start_text()
        self.history.extend([*before, *(int(token) for token in tokens)])
        self._layer_state()[0]._adopt_prefill(len(self.history) - 1)
        if self._tap0_rows is None:
            self._tap0_rows = self.program.weights.device.create_rows(self.row)
        self.program.weights.device.write_bytes(self._tap0_rows, 0, np.ascontiguousarray(final))
        self.tap0 = self._tap0_rows

    # ---- a sequence that goes on from a kept prefix ----

    def save(self, slot=0):
        """The pairs of the text and its last tap: a draft cache cannot be made again without the target's rows."""
        if self.tap0 is None:
            return DrafterState(tuple(self.history))
        device, (state, _, index), pairs = self.program.weights.device, self._layer_state(), len(self.history) - 1
        data = (np.array(device.read_bytes(self.tap0, 0, self.row * 4), np.float32),
                device.export_attention(state, 0, pairs) if pairs else b"", device.export_index(index, pairs) if pairs and index is not None else b"")
        return DrafterState(tuple(self.history), data, data[0].nbytes + len(data[1]) + len(data[2]))

    def resume(self, slot, state):
        self.reset()
        if state.data is None:
            return
        final, cache, keys = state.data
        device, (attention, _, index) = self.program.weights.device, self._layer_state()
        if cache:
            device.import_attention(attention, 0, cache)
        if keys:
            device.import_index(index, len(state.text) - 1, keys)
        self.history.extend(state.text)
        if self._tap0_rows is None:
            self._tap0_rows = device.create_rows(self.row)
        device.write_bytes(self._tap0_rows, 0, final)
        self.tap0 = self._tap0_rows

    # ---- speculation ----

    def draft(self, pending, count):
        program = self.program
        with program._lock:
            if (self.tap0 is None or self.round is not None or not 0 <= count <= self.depth or
                    program.positions[self._slot] + count + 1 > program.capacity):
                raise ValueError("invalid Qwen4 MTP proposal")
            if not count:
                self.drafted = 0
                return []
            self.settle()
            self._refresh_context(int(pending))
            tokens, prior, previous, self.shares = [], self.tap0, int(pending), []
            policy = self.policy
            if policy is not None:
                policy.open()
            for step in range(count):
                winners, prior = self.block(None, prior, 1, program.positions[self._slot] - 1 + step, False, token=previous)
                (previous, share), = winners
                tokens.append(previous)
                self.shares.append(share)
                if policy is not None:
                    policy.step_done(step)
                    keep, more = policy.decide(step, count, share)
                    if not keep:
                        del tokens[-1], self.shares[-1]
                    if not more:
                        break
            if policy is not None:
                policy.last_width = len(tokens) + 1
            self.drafted = len(tokens)
            self.statistics["drafted"] += len(tokens)
            return tokens

    def _begin_pairs(self, more):
        """Queue the last commit's device work: the rollback, its draft pairs at the head of the "commit_*" rows with room for
        `more`, and the committed tap. Returns the rows of the pass that writes those pairs, `more` included."""
        commit, self._commit = self._commit, None
        if commit is None:
            return more
        program, device, current = self.program, self.program.weights.device, commit.round
        if commit.restore:
            program.restore_verified(commit.count, commit.position, self._slot)
        skip, pairs = commit.pairs
        if pairs:
            row, width, rows = self.row, self.width, pairs + more
            prior, chunk = self._rows("commit_prior", rows * row), self._rows("commit_embedding", rows * width)
            first = max(skip, 1)       # tap sources: 0 is the tap before the round, source s >= 1 is tap row s - 1
            if skip == 0:
                device.copy_rows(prior, 0, current.prior, 0, 1, row)
            if commit.count > first:
                device.copy_rows(prior, first - skip, current.tap, current.row + first - 1, commit.count - first, row)
            device.copy_rows(chunk, 0, current.embedding, current.row + skip, pairs, width)
        self._commit_tap(current.tap, current.row + commit.count - 1)
        return pairs + more

    def settle(self):
        """Do the device work of the last commit now, before anything but a draft uses the target or the draft cache."""
        if self._commit is None:
            return
        start = self._commit.position - 1 - self._commit.pairs[1]
        with _submission(self.program.weights):
            pairs = self._begin_pairs(0)
            if pairs:
                self.block(self._rows("commit_embedding", pairs * self.width), self._rows("commit_prior", pairs * self.row),
                           pairs, start, True, submit=False)
        self._pinned.clear()

    def verify(self, ids, argmax=False):
        """Run [pending, drafts...] through the target; returns the scores of every position ([len(ids)][vocab]),
        or with `argmax` the id of the best score of every position (computed on the device)."""
        program = self.program
        with program._lock:
            ids = [int(token) for token in ids]
            if self.tap0 is None or self.round is not None or not 1 <= len(ids) <= max(self.depth + 1, program.verification_rows):
                raise ValueError("invalid Qwen4 MTP verification")
            mark = program.mark(self._slot)
            current = _Round(mark.start, ids, self.drafted, self.tap0, mark.history)
            scores = program.verify_window(ids, greedy=argmax, slot=self._slot, tap=True)
            current.tap = program.tap
            current.embedding = program.tap_embedding
            self.round = current
            return scores

    def _rollback(self, current, count):
        """Return the target to the state after the first `count` tokens of the round (0 = before it)."""
        program = self.program
        weights = program.weights
        position = current.start + count
        with _submission(weights):
            program.restore_verified(count, position, self._slot)
        program.rewind(Mark(current.start, current.history), current.ids, count, self._slot)

    def commit(self, count):
        """Keep the first `count` verified positions (the accepted drafts plus the target's own token)."""
        program = self.program
        with program._lock:
            current = self.round
            if current is None or not 1 <= count <= len(current.ids):
                raise ValueError("invalid Qwen4 MTP commit")
            # Draft pair q is (target tap at q, embedding of the token at q + 1): the pairs written while drafting used
            # the draft's own streams, so the accepted ones are rewritten with the true taps (the one at the position
            # before the round already is true when drafting ran).
            skip = 1 if current.drafted > 0 or current.start == 0 else 0
            rejected = count < len(current.ids)
            if rejected:
                program.rewind(Mark(current.start, current.history), current.ids, count, self._slot)
            self._commit = _Commit(current, count, rejected, (skip, max(0, count - skip)))
            self.history.extend(current.ids[:count])
            self.statistics["rounds"] += 1
            self.statistics["accepted"] += count - 1
            if self.policy is not None:
                self.policy.settle(count - 1)
            self.round = None
            self.drafted = 0

    def abort(self):
        """Drop an open round, restoring the committed frontier."""
        program = self.program
        with program._lock:
            current, self.round = self.round, None
            self.drafted = 0
            if current is not None:
                self._rollback(current, 0)

    def reset(self):
        self.tap0 = None
        self._commit = None
        self.round = None
        self.drafted = 0
        self._start_text()
        if self._layer is not None:
            self._layer[0].reset()
            if self._layer[2] is not None:
                self._layer[2].reset()

    def close(self):
        self._layer = None
        if self.head is not None:
            self.head.close()
        self.head = None
        self._commit = None
        self._scratch = {}
        self._tap0_rows = None
        self.tap0 = None
        self.round = None
