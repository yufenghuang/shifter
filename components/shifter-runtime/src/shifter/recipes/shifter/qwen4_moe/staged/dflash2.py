"""DFlash2 for a layer split and several sequences: one block drafter on one GPU drafts every slot.

The drafter runs on SYCL (AMD, and NVIDIA for now) or SYCL (Intel), whatever layers its card runs, if any. It reads committed feature
rows (`FEATURES`) through the shared collector into a ring of its own per slot before each draft, so it does not know
which stages compute them. Its weights are shared by the slots; each slot has its own activations, key/value rings and
control block, and the slots of one round run in one replay (`BlockDrafter.cycle_many`). It offers a line of guesses with its confidence and a tree
that the card grew; the windows are the shared strategy's (`shifter.recipes.proposals`).
"""
from __future__ import annotations

import numpy as np

from shifter.recipes.drafting import DrafterNeeds
from shifter.recipes.features import FeatureSpec
from shifter.recipes.native_tree import GrownTree
from shifter.recipes.proposals import CandidateDrafter, DraftedText, Offer, ProposalStrategy
from shifter.recipes.split.rings import segments
from shifter.runtime.cleanup import Resources, attempt, raise_first

from ..sycl_dflash2 import (HEAD_ROWS, BlockDrafter, PackedEmbedding, block_drafter_bytes, MASK_TOKEN, ProposalTail, ROWS, WINDOW, Tuning)
from .drafter_host import CONTEXT_ROWS, TAP_LAYERS, TAP_POSITIONS, WIDTH, DrafterHost


# The input of the block of target layers 20, 24, 28, 32 and 36 (the read of the residual streams before attention).
FEATURES = FeatureSpec(layers=tuple(range(20, 37, 4)), representation="block-input", elements=WIDTH, history=CONTEXT_ROWS)


def device_bytes(draft_model, target_model, slots, head_rows=HEAD_ROWS):
    """What the drafter may take on its card: its weights and the target's output head, then a ring, key/value memory and
    work space for every slot, and the staging of the largest weight while they load."""
    from shifter.recipes.shifter.qwen4_moe.weight_layout import plan_weights
    from shifter.weights.adapters.ggml_qwen4 import reader_for

    shared, slot, staging = block_drafter_bytes(draft_model, head_rows)
    head = sum(tensor.nbytes for _, tensor in plan_weights(reader_for(target_model), False, {"lm_head.weight"}).tensors)
    ring = TAP_LAYERS * TAP_POSITIONS * WIDTH * 2
    return shared + head + slot + slots * (ring + slot) + staging + (128 << 20)


class _Target:
    """What `BlockDrafter` reads of its target: the drafter host's weights (output head, embedding rows) and a tap ring."""
    verify_graph = False

    def __init__(self, host, ring):
        self.weights, self.config = host.weights, host.config
        self._tap_ring = ring
        self.pair_gemvs = host.pair_gemvs


class _Sequence(DraftedText):
    def __init__(self, state, policy):
        self.state = state
        self.tail = None
        super().__init__(policy)

    def reset(self):
        super().reset()
        self.ctx_end = 0
        self.first = 0
        self.synced = 0
        self.launched = None        # (history length, first, pending) of a draft queued ahead of its draft_batch
        if self.tail is not None:
            self.tail.reset()

    def resume(self, text):
        super().resume(text)
        self.first = self.ctx_end = self.synced = len(self.history)


class StagedDflash2Drafter(CandidateDrafter):
    """`shifter.recipes.drafting.Drafter` with a SYCL device of its own. ``ledger`` bounds its device memory."""

    method = "dflash2"
    concurrent = True

    def __init__(self, features, model_directory, device_uuid, slots, depth, draft_model, tuning=None,
                 head_rows=None, lock=None, ledger=None, backend="sycl", round_ms=None):
        """``round_ms``: milliseconds of a round of 1 to 8 verified rows with its draft, where the target's were measured."""
        self._configure(depth, tuning, features, lock, round_ms)
        self.host = self.drafter = self.target = self._embedding = None
        self.sequences = []
        with Resources() as parts:
            parts.callback(self.close)
            self._load(model_directory, device_uuid, slots, draft_model, head_rows, ledger, backend)
            parts.keep()

    def _configure(self, depth, tuning, features=None, lock=None, round_ms=None, verifier=None):
        if not 1 <= depth <= 7:
            raise ValueError("DFlash2 depth must be between 1 and 7")
        self.tuning, self.features, self.lock, self.round_ms = tuning or Tuning(), features, lock, round_ms
        super().__init__(0, depth, ProposalStrategy(self.tuning, verifier))         # the sequences come with their device states
        self.needs = DrafterNeeds(features=FEATURES, max_window=self.depth + 1)

    def _seats(self, states):
        return [_Sequence(state, self.strategy.policy(self.round_ms)) for state in states]

    def _load(self, model_directory, device_uuid, slots, draft_model, head_rows, ledger, backend):
        self.host = DrafterHost(model_directory, device_uuid, ledger=ledger, backend=backend)
        device = self.host.weights.device
        rings = [self.host._tap_ring] + [device.create_rows_bf16(TAP_LAYERS * TAP_POSITIONS * WIDTH)
                                         for _ in range(slots - 1)]
        target = _Target(self.host, rings[0])
        kwargs = {} if head_rows is None else {"head_rows": head_rows}
        self.drafter = BlockDrafter(target, draft_model, self._embedding_row(target, MASK_TOKEN), causal=self.tuning.causal, seats=slots,
                                    temperature=self.tuning.grown_at, **kwargs)
        self.record = {**self.drafter.record, "api": backend}     # what drafts, for reports
        self.target = target
        self.sequences = self._seats(map(self.drafter.new_state, rings))

    # ---- token inputs ----

    def _embedding_row(self, target, token):
        inputs = target.weights.host_inputs
        return inputs.embedding.read_rows(inputs.backing, np.asarray([int(token)], np.int64))[0]

    def _packed_row(self, token):
        if self._embedding is None:
            inputs = self.target.weights.host_inputs
            self._embedding = PackedEmbedding(inputs.embedding, inputs.backing)
        return self._embedding.row(token)

    # ---- the drafter protocol ----

    def _sync(self, slot, sequence, hist):
        low = max(sequence.synced, hist - CONTEXT_ROWS, 0)
        for position, rows in self.features.rows(slot, low, hist):
            for tap in range(TAP_LAYERS):
                for first, last, at in segments(position, position + rows.shape[1]):
                    self._store(sequence.state, tap, first, rows[tap, at:at + last - first])
        sequence.synced = hist

    def _store(self, state, tap, first, rows):
        """Copy BF16 feature rows to a sequence's ring, from position `first` of tap `tap` on."""
        self.host.weights.device.write_bytes(state.tap_ring, (tap * TAP_POSITIONS + first) * WIDTH * 2,
                                             np.ascontiguousarray(rows).view(np.float32).ravel(), True)

    def _prepare(self, slot, token):
        """The inputs of one sequence's draft after the pending `token`: settles its policy, copies new feature rows and
        refreshes its proposal tail."""
        sequence = self.sequences[slot]
        hist = len(sequence.history)
        sequence.policy.settle(sequence.history, token)
        if hist < sequence.ctx_end:
            sequence.ctx_end, sequence.first = 0, 0
        self._sync(slot, sequence, hist)
        start = max(sequence.ctx_end, sequence.first, hist - (WINDOW + ROWS), 0)
        tail = None
        if self.drafter.static is not None:
            if sequence.tail is None:
                sequence.tail = ProposalTail(self.drafter.static)
            tail = sequence.tail.table if sequence.tail.refresh(sequence.history, token) else None
        args = (hist, sequence.first, token, self._packed_row(token), 0.0, 0.0)
        return sequence, hist, list(range(start + ROWS, hist, ROWS)), args, tail

    def offer(self, slots, pending, count):
        del count                   # a block has all its guesses
        states, ends, firsts, args, tails = [], [], [], [], []
        for slot, token in zip(slots, pending, strict=True):
            sequence, _, end, arg, tail = self._prepare(slot, token)
            states.append(sequence.state)
            ends.append(end)
            firsts.append(sequence.first)
            args.append(arg)
            tails.append(tail)
        if self.lock is None:
            results = self._run(states, ends, firsts, args, tails)
        else:
            with self.lock:
                results = self._run(states, ends, firsts, args, tails)
        offers = []
        for slot, (proposals, share, _) in zip(slots, results, strict=True):
            sequence = self.sequences[slot]
            sequence.ctx_end = len(sequence.history)
            offers.append(self._offered(sequence, proposals, share))
        return offers

    def _offered(self, sequence, proposals, share):
        return Offer(proposals, share, None if self.strategy.tree_refusal else GrownTree(self._grown_record(sequence)))

    def _grown_record(self, sequence):
        return self.drafter.grown(sequence.state)

    def _run(self, states, ends, firsts, args, tails):
        self.drafter.catch_up_many(states, ends, firsts)
        return self.drafter.cycle_many(states, args, tails)

    def close(self):
        """Also used while the constructor fails, with only some of the parts. An error a client keeps may keep this
        object, so nothing here may go on holding the device or the model file."""
        errors, sequences, drafter, host = [], self.sequences, self.drafter, self.host
        self.sequences, self.drafter, self.target, self.host = [], None, None, None
        self._embedding = None              # views of the mapped model file: reading one after the unmapping would crash
        for sequence in sequences:
            attempt(errors, sequence.state.close)
        for part in (drafter, host):
            if part is not None:
                attempt(errors, part.close)
        raise_first(errors)
