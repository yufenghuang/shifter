"""Qwen4 MTP behind a layer split whose last stage runs on an Intel GPU (SYCL).

The draft block continues the last target layer, so it lives on that stage's card. It is the block of a whole model on one card
(`sycl_batched_mtp`): the native prefill fills its caches, and several sequences share its passes. Two things differ. Token embeddings
come from the file, because a last stage only receives residual rows. And the stages commit and roll back by themselves, so a commit
here is only about the draft caches.
"""
import numpy as np

from shifter.recipes.drafting import DrafterNeeds

from ..sycl_batched_mtp import BatchedMtp, MtpLane
from ..sycl_mtp import WORKSPACE_BYTES, _Commit, _Round, _submission
from ..weight_layout import sequence_slot_bytes


def device_bytes(config, capacity, slots):
    """What the block needs beside its weights: a KV cache per sequence, open windows and working rows."""
    attention = config["layer_types"].index("full_attention")
    return WORKSPACE_BYTES + slots * sequence_slot_bytes(config, capacity, 8192, owned=(attention,))


class StagedMtpLane(MtpLane):
    def _token_embedding(self, token):
        return self._group._embeddings([self], [token])


class StagedMtpDrafter(BatchedMtp):
    method = "mtp"
    concurrent = False          # it draws on the device of the last stage
    LANE = StagedMtpLane

    def __init__(self, stage, depth, max_rows, lock, head="auto", adaptive=True, costs=()):
        super().__init__(stage.program, depth, head, adaptive, costs)
        self.stage, self.lock, self.max_rows = stage, lock, max_rows
        self.needs = DrafterNeeds(max_window=depth + 1)
        self._inputs = None         # (slots, windows, positions) of the pass that the stage is about to run
        self._windows = {}          # slot -> rows of its open window that outlive the next pass
        stage.drafter = stage.program.mtp = self        # the program and its native prefill serve it as on one card

    # ---- token embeddings, as the target's first stage would have computed them ----

    def _normalized(self, rows, target):
        device, count = self.program.weights.device, len(rows)
        source = self._fit("host_embedding", count, self.width)
        device.write_rows(source, (rows.astype(np.uint32) << 16).view(np.float32))
        device.mtp_rmsnorm(source, self.width, self._embedding_gain, self.width, count, self.program.epsilon, target)
        return target

    def _host_rows(self, tokens):
        weights = self.program.weights
        return weights.host_inputs.embedding.read_rows(weights.backing, np.asarray(tokens, np.int64))

    def _embeddings(self, lanes, tokens):
        return self._normalized(self._host_rows(tokens), self._fit("input_embedding", len(lanes), self.width))

    def capture_embeddings(self, count, residual, target):
        """The embeddings of the pass being recorded. Images of a prompt take their cells' place."""
        slots, windows, positions = self._inputs
        rows = self._host_rows([token for window in windows for token in window])
        media = (self.program._media or {}).get(slots[0])
        if media is not None and len(slots) == 1:
            rows = np.array(rows)
            for at, values in media[0].rows_in(positions[0], positions[0] + count):
                rows[at:at + len(values)] = values
        self._normalized(rows, target)

    # ---- what the stage reports ----

    def entering(self, slots, windows, positions):
        """The stage is about to run ``windows`` with their final rows kept."""
        for slot, start in zip(slots, positions, strict=True):
            if start and self.lanes[slot].tap0 is None and self.lanes[slot]._commit is None:
                raise RuntimeError(f"the MTP block has not seen the tokens of sequence {slot} before position {start}")
        self._inputs = list(slots), [list(window) for window in windows], list(positions)

    def ran(self, opened):
        """It has run them. ``opened``: they stay open until `commit`."""
        program, first = self.program, 0
        slots, windows, positions = self._inputs
        if not opened:
            for slot in slots:
                self.lanes[slot].drafted = 0
            if len(slots) == 1:
                self.lanes[slots[0]].extend(windows[0], positions[0])
            else:
                self.follow(slots, [token for token, in windows], positions)
            return
        for slot, window, start in zip(slots, windows, positions, strict=True):
            lane = self.lanes[slot]
            current = lane.round = _Round(start, window, lane.drafted, lane.tap0, None)
            current.tap, current.embedding, current.row = program.tap, program.tap_embedding, first
            first += len(window)

    def settle(self):
        """Another pass is about to write over the rows that the program lends out."""
        super().settle()
        waiting = [lane for lane in self.lanes if lane.round is not None and
                   lane.round.tap is not self._windows.get(lane._slot, (None,))[0]]
        if not waiting:
            return
        device = self.program.weights.device
        with _submission(self.program.weights):
            for lane in waiting:
                current, slot = lane.round, lane._slot
                held = self._windows.get(slot)
                if held is None:
                    held = self._windows[slot] = (device.create_rows(self.max_rows * self.row), device.create_rows(self.max_rows * self.width))
                device.copy_rows(held[0], 0, current.tap, current.row, len(current.ids), self.row)
                device.copy_rows(held[1], 0, current.embedding, current.row, len(current.ids), self.width)
                current.tap, current.embedding, current.row = *held, 0

    # ---- the shared drafter interface ----

    def draft_batch(self, slots, pending, count, overlapped=False):
        with self.lock:
            return super().draft_batch(slots, pending, count)

    def extend(self, slot, tokens, start):
        pass                    # `ran`, or the native prefill, has them

    def commit(self, slot, tokens):
        with self.lock, self.program._lock:
            lane = self.lanes[slot]
            current, lane.round, count = lane.round, None, len(tokens)
            drafted, lane.drafted = lane.drafted, 0
            if current is None or list(tokens) != current.ids[:count]:
                raise ValueError("the committed tokens are not a prefix of the verified window")
            if count:
                skip = int(drafted > 0 or current.start == 0)       # as in MtpEngine.commit
                lane._commit = _Commit(current, count, False, (skip, max(0, count - skip)))     # the stage takes the rest back itself
                lane.history.extend(current.ids[:count])
                self.statistics["rounds"] += 1
                self.statistics["accepted"] += count - 1
                if lane.policy is not None:
                    lane.policy.settle(count - 1)

    def reset(self, slot=None):
        with self.lock, self.program._lock:
            super().reset(slot)

    def close(self):
        self.stage.drafter = self.stage.program.mtp = None
        self._windows, self._inputs = {}, None
        super().close()
