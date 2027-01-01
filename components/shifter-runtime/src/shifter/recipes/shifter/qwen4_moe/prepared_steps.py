"""Work of a host-mediated stage that is recorded before its input is known, for the AMD and Intel engines."""
import numpy as np


class PreparedSteps:
    """Lets the recording of a decode step overlap the other GPUs' work; the native half is ``step_ahead.inc``."""

    AHEAD_SLOTS = ()        # the slot list a prepared step runs with, as the engine's ordinary single-token step
    _recording_ahead = False
    _ahead = None           # what record_ahead() left to submit: "head", then "step"; or "tail"
    _tail = None

    def record_ahead(self, head=None, tail=None):
        """Record the next single-token step of a host-mediated stage before its token or row is known, and before
        it the LM head rows ``head = (first, stop)`` of the current token if this stage scores some. The host submits
        each part when its input is there (``finish_head``, ``finish_step``). A final stage records its step up to the
        LM head input and its own rows of the head, ``tail = (first, stop, shared)``; when the head is ``shared`` the
        host gets that input for the other GPUs (``start_tail``, ``finish_tail``). False: this program cannot."""
        with self._lock:
            if (self.weights is None or self._failed or self._ahead or self.weights.cpu_expert_layers
                    or not hasattr(self.weights.device, "seal")):
                return False
            device = self.weights.device
            self._tokens = 1
            self.weights.begin_pass("decode")
            self._slot, self._slot_list = 0, self.AHEAD_SLOTS
            if hasattr(self, "flush_restores"):
                self.flush_restores()
            for state, _ in getattr(self, "_gdn_layers", {}).values():
                # a step recorded ahead may be cancelled: a lazy verification window (B70 SYCL, GdnState.settle) is applied outside it
                getattr(state, "settle", lambda: None)()
            self._batched = self.weights.begin_batch()
            if not self._batched:
                self._slot_list = ()
                return False
            self._recorded = 0
            self._tail = tail
            self._marking = False
            try:
                if head:
                    if self._head_input is None:
                        self._head_input = device.create_rows(self.width)
                    device.defer_residual(self._head_input)
                    self._best_of_head(self._head_input, *head, device.record_best)
                    device.seal()
                self._arm_prefetch(1)
                rows = self._step_rows(1)
                if self._host_stage_first:
                    device.defer_residual(rows[0])
                else:
                    device.token_inputs_deferred(rows[0], rows[5], self.streams)
                self._defer_kicks = self._recording_ahead = True
                self._forward(1, rows, (), True)
                device.seal()
            except RuntimeError as error:       # no room to hold this work beside what is running: do it in its turn
                self.cancel_ahead()
                if "budget" in str(error) or "recorded ahead" in str(error):
                    return False
                raise
            except BaseException:
                self.cancel_ahead()
                raise
            finally:
                self._defer_kicks = self._recording_ahead = False
            self._ahead = ["tail"] if tail else ["head", "step"] if head else ["step"]
            return True

    def _record_tail(self, mixed):
        first, stop, shared = self._tail
        device = self.weights.device
        if shared:
            device.record_rows_read(mixed)
        if stop > first:
            if shared:
                device.seal()           # the other GPUs get the input while this one scores its rows
            self._best_of_head(mixed, first, stop, device.record_best)

    def start_tail(self, row):
        """Submit the final step recorded ahead; returns the LM head input if the head is shared."""
        with self._lock:
            device = self.weights.device
            if self._ahead != ["tail"]:
                raise RuntimeError("no final step was recorded ahead")
            first, stop, shared = self._tail
            try:
                device.fill_residual(row)
                step = device.start_sealed()
                if not shared:
                    return None
                if stop > first:
                    device.start_sealed()
                device.wait_sealed(step)
                return np.asarray(device.take_rows_read(), dtype=np.float32)[:self.width]
            except BaseException:
                self.abandon_ahead()
                raise

    def finish_tail(self):
        """The best (score, index in the range) of this stage's own head rows, if it has any."""
        with self._lock:
            first, stop, _ = self._tail
            try:
                self.weights.end_batch()
                best = self.weights.device.take_best() if stop > first else None
            except BaseException:
                self.abandon_ahead()
                raise
            self._batched, self._slot_list, self._recorded, self._ahead = False, (), None, None
            self.positions[0] += 1
            return best

    def abandon_ahead(self):
        """Part of the recorded work may have run: the sequence cannot go on."""
        self.cancel_ahead()
        self._failed = True

    _head_input = None

    def _best_of_head(self, hidden, first, stop, best):
        logits = self._logits_rows(1)
        self.weights.project_packed("lm_head.weight", (), row_offset=first,
                                    rows=stop - first, resident_input=hidden, resident_output=logits)
        return best(logits, stop - first)

    def finish_head(self, hidden):
        """The best (score, index in the range) of the head rows recorded ahead."""
        with self._lock:
            device = self.weights.device
            if not self._ahead or self._ahead.pop(0) != "head":
                raise RuntimeError("no head was recorded ahead")
            try:
                device.fill_residual(hidden)
                device.submit_sealed()
                return device.take_best()
            except BaseException:
                self.abandon_ahead()
                raise

    def finish_step(self, token, row=None):
        """Submit the step recorded ahead and return its boundary rows."""
        with self._lock:
            device = self.weights.device
            if self._ahead != ["step"]:
                raise RuntimeError("no step was recorded ahead")
            try:
                kept = self._history[0]
                if row is None:
                    kept = device.fill_token_inputs(int(token), list(kept))
                else:
                    device.fill_residual(row)
                device.submit_sealed()
                self.weights.end_batch()
                rows = np.asarray(device.take_rows_read(), dtype=np.float32)
            except BaseException:
                self.abandon_ahead()
                raise
            self._batched, self._slot_list, self._recorded, self._ahead = False, (), None, None
            self.positions[0] += 1
            self._history[0] = tuple(kept)
            return rows

    def cancel_ahead(self):
        """Drop recorded work that was not submitted; the sequence stays where it was."""
        with self._lock:
            if getattr(self, "_batched", False) and getattr(self, "_recorded", None) is not None:
                self._ahead = None
                try:
                    self.weights.end_batch(True)
                    self._rewind_recorded(0)
                finally:
                    self._batched, self._slot_list, self._recorded = False, (), None
                self.weights.device.discard_recorded()

    def _rewind_recorded(self, slot):
        """Recording a step moved the frontiers of its layers; the step will not run."""
        position = self.positions[slot]
        self.truncate_attention(position, slot)
        for state, _ in self._gdn_layers.values():
            if state.slot_position(slot) > position:    # a stage may hold state of layers it does not run
                state.rewind_recording(slot, position)
        if self._ple is not None and self._ple.position(slot) > position:
            self._ple.rewind_recording(slot, position)
