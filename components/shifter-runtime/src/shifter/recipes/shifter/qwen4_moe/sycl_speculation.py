"""The speculation surface of the Qwen4 SYCL programs , shared by every drafter.

A drafter verifies a window, then keeps a prefix of it. The program owns the state that makes that possible:
recurrent snapshots (GDN layers and the PLE convolution), the Engram token history, the position and the attention
KV. Drafters call these methods and never touch that state directly.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace

from shifter.recipes.contracts import ExternalVerification
from shifter.recipes.drafting import RoundCost
from shifter.recipes.native_tree import packed
from shifter.recipes.proposals import Window, tree_side_depth

from .staged.model import TargetNeeds


# Passes of 1 to 16 sequences and the drafts of 2 to 8 with SQ3_K_XL on the B70, 2026-12-29. Only the ratios count.
ROUND_COSTS = {
    "dflash2": RoundCost(pass_ms=7.4, sequence_ms=0.4, row_ms=0.58, pass_rows=32, draft_ms=0.5, draft_sequence_ms=0.72),
    "mtp": RoundCost(pass_ms=7.4, sequence_ms=0.4, row_ms=0.58, pass_rows=32, step_ms=0.78, step_sequence_ms=0.12),
}


def drafter_class(method):
    """The shared drafter of a speculation method (one per method, for every SYCL engine)."""
    if method == "dflash2":
        from .sycl_dflash2 import DflashEngine
        return DflashEngine
    if method == "mtp":
        from .sycl_mtp import MtpEngine
        return MtpEngine
    raise ValueError(f"unsupported SYCL speculation method {method!r}")


def target_needs(method, depth, draft_model=None, slots=1, direct_sq4=False):
    """What the program must reserve for `method` at `depth` proposals (None without speculation). Beyond one sequence
    (DFlash2 only) every slot has its own tap ring and drafter state, beside the state the drafter itself holds."""
    if not depth:
        return None
    needs = drafter_class(method).requirements(depth, draft_model, direct_sq4)
    if slots == 1 or method != "dflash2":
        return needs
    from .sycl_dflash2 import HEAD_ROWS, block_drafter_bytes
    ring = len(needs.tap_layers) * needs.tap_positions * 2048 * 2
    return replace(needs, device_bytes=needs.device_bytes + slots * (ring + block_drafter_bytes(draft_model, HEAD_ROWS)[1]))


def lookup_needs(needs, rows):
    """Those needs with rounds of up to `rows` rows for copies of earlier text. A target without a drafter has no others."""
    if needs is None:
        return TargetNeeds(verification_rows=rows, consistent_verification=True)
    return replace(needs, verification_rows=max(needs.verification_rows, rows), consistent_verification=True)


@dataclass(frozen=True)
class Mark:
    """The target before a verification window: where it starts and the Engram history before it."""
    start: int
    history: tuple


class SpeculationTargetMixin:
    """Mixed into `SyclProgram`; expects `position` (slot 0), `positions`, `_history`, `_gdn_layers`, `_ple_state`, `arm_snapshots`,
    `advance`, `truncate_attention`, `weights`, `_prelude` (deferred restores), `_verify_slots` and `_tap_rings`."""

    def _prefill_expert_layer_limit(self, count, scores, greedy, tap):
        # The final attention update is persistent. Its following MoE
        # runs only when this forward has a consumer for the hidden rows.
        state_only = (count > self.BATCH_LIMIT and not scores and not greedy and not tap
                      and self.mtp is None and not self._snapshots_armed
                      and not self._slot_list and not self._marking)
        return len(self.config["layer_types"]) - state_only

    verification_rows = 0       # rows of the widest round that the workspace, the rollback and the expert staging were sized for
    VERIFY_MS = None            # measured time of a round by its rows, with every expert on the card
    DFLASH2_MS = 0.0            # measured time of one block draft
    MTP_TOKEN_MS = 0.0          # and of one MTP token: they are made one after another
    SAMPLED_ROWS = 8            # rows whose scores a sampled round can take

    def external_verification(self, method=None, depth=0):
        """What a round can verify that does not come from the drafter (`ExternalVerification`), and the time `method` drafts for `depth` tokens."""
        draft_ms = {"dflash2": self.DFLASH2_MS, "mtp": self.MTP_TOKEN_MS * depth}.get(method, 0.0)
        if self.verification_rows < 2:
            return None
        resident = self.measured
        return ExternalVerification(tuple(range(2, self.verification_rows + 1)),
                                    tuple(range(2, min(self.verification_rows, self.SAMPLED_ROWS) + 1)),
                                    self.VERIFY_MS if resident else None, draft_ms if resident else 0.0)

    @property
    def measured(self):
        """Whether the measured costs of rounds hold for this program: a whole model with every expert on the card."""
        return not self.weights.expert_bytes and getattr(self.weights, "owned_layers", None) is None

    FOLDS_ROWS = False          # accepted rows are folded into the recurrent state; no copy of it per row is kept
    _wide = False               # the current step takes more rows than BATCH_LIMIT with the decode kernels

    GROUP_ROWS = 32             # rows of a pass over several sequences

    @property
    def verify_limit(self):
        """Rows of the widest window of one sequence."""
        return self.BATCH_LIMIT

    @property
    def group_limit(self):
        """Rows of one pass over several sequences."""
        return min(self.verify_limit, self.GROUP_ROWS)

    def group_lanes(self, width):
        """Sequences of one pass with ``width`` rows each."""
        return max(1, min(self.group_limit // width, self.step_limit))

    @property
    def step_limit(self):
        """Sequences of one ordinary step: the slot kernels take 16 rows."""
        return min(self.verify_limit, 16)

    @contextmanager
    def wide_step(self, count):
        """Run a verification step of more rows than BATCH_LIMIT with the decode kernels, which read each weight once for all rows."""
        if not self.BATCH_LIMIT < count <= self.verify_limit:
            yield
            return
        self._wide = True
        self.weights.device.wide_decode(True)
        try:
            yield
        finally:
            self._wide = False
            self.weights.device.wide_decode(False)

    def _consistent_windows(self):
        """A kept row has the bits of an ordinary step, whatever the width of its window."""
        self.weights.device.set_consistent_decode(True)

    def prepare_windows(self, rows):
        """Make room to take back all but a prefix of a window of up to ``rows`` tokens, for every sequence."""
        with self._lock:
            self._consistent_windows()
            self.snapshot_slots = rows
            self.verification_rows = max(self.verification_rows, rows)
            for state, _ in self._gdn_layers.values():
                state.enable_snapshots(rows)
            if self._ple is not None:
                self._ple.enable_snapshots(rows)

    def defer_restore(self, count, position, slot=0, path=()):
        """Record the device restore of `slot` at the head of the next step instead of in a submission of its own (the
        host side, `rewind`, is the caller's and happens now)."""
        with self._lock:
            self.changes += 1
            self._prelude = [item for item in self._prelude if item[2] != slot] + [(int(count), int(position), int(slot), tuple(path))]

    def settle_drafter(self):
        """A drafter whose last commit left device work for its next draft does it now: another step comes first."""
        settle = getattr(self.mtp, "settle", None)
        if settle is not None:
            settle()

    def flush_restores(self):
        """Submit the deferred restores now (before work that does not run through a batched step)."""
        with self._lock:
            pending, self._prelude = self._prelude, []
            if not pending:
                return
            batch = self.weights.begin_batch()
            try:
                for restore in pending:
                    self.restore_verified(*restore)
            except BaseException:
                if batch:
                    self.weights.end_batch(True)
                raise
            if batch:
                self.weights.end_batch()

    def enable_slot_taps(self, slot):
        """Batched DFlash2: keep the tap rows of `slot` in a ring of its own (bf16 [layers][4096][2048]); returns it."""
        with self._lock:
            ring = self._tap_rings.get(slot)
            if ring is None:
                ring = self._tap_rings[slot] = self.weights.device.create_rows_bf16(
                    len(self.TAP_LAYERS) * self.TAP_POSITIONS * 2048)
            return ring

    def _record_slot_taps(self, layer, hidden, count):
        # Rows are slot-major (`count // len(slots)` rows each). A slot's own rows go to their positions in its ring;
        # the other rows are parked just past its window, positions that are rewritten before the drafter reads them.
        slots = self._verify_slots or self._slot_list or (self._slot,)
        width = count // len(slots)
        tap = self.TAP_LAYERS[layer]
        device = self.weights.device
        for index, slot in enumerate(slots):
            ring = self._tap_rings.get(slot)
            if ring is None:
                continue
            base = self.positions[slot]
            if len(slots) == 1:
                device.record_taps(hidden, ring, tap, count, base, [])
                continue
            spare, positions = base + width, []
            for other in range(len(slots)):
                for row in range(width):
                    if other == index:
                        positions.append(base + row)
                    else:
                        positions.append(spare)
                        spare += 1
            device.record_taps(hidden, ring, tap, count, 0, positions)

    def _record_tap(self, layer, hidden, count):
        if self._tap_rings:
            self._record_slot_taps(layer, hidden, count)
            return
        if self._slot_list:
            if self._tap_slot not in self._slot_list:
                return
            if len(self._slot_list) != 1:
                raise RuntimeError("the block drafter's taps serve one sequence")
        elif self._slot != self._tap_slot:
            return
        base = self.positions[self._slot_list[0] if self._slot_list else self._slot]
        self.weights.device.record_taps(hidden, self._tap_ring, self.TAP_LAYERS[layer], count, base, [])

    @contextmanager
    def sampled(self, plan):
        """The pass inside leaves its scores on the card, where `plan` (sycl_sampling.py) chooses the candidates of every row; None: as any other."""
        self._device_sample = plan
        try:
            yield
        finally:
            self._device_sample = None

    def verify_windows_scored(self, slots, windows, *, greedy=False, device_sample=None, tap=False, trees=()):
        """`verify_windows`; with `device_sample` (sycl_sampling.py) every row's `CandidateScores`."""
        with self.sampled(device_sample):
            values = self.verify_windows(slots, windows, greedy=greedy, tap=tap, trees=trees)
        return values if device_sample is None else device_sample.read()

    def verify_windows(self, slots, windows, *, greedy=False, tap=False, trees=()):
        """Batched speculation on this program alone: one forward over equal-length windows of several sequences with
        the recurrent snapshots armed. Returns every row's scores [rows][vocab] (or, with `greedy`, the device argmax).
        ``trees``: the parents of each window's rows (proposals.Window), () for a line."""
        if any(trees) and (not self.takes_trees or tap):
            raise ValueError("this verification takes no draft trees")
        if any(trees) and len(slots) == 1:
            found = []
            self.verify_tree(Window.of(windows[0], trees[0]), found.append, slots[0], greedy)
            return found[0]
        with self._lock:
            width = len(windows[0]) if windows else 0
            count = len(slots) * width
            if (self.weights is None or self._failed or len(slots) != len(windows) or not width or
                    self.snapshot_slots < width or len(set(slots)) != len(slots) or
                    not 0 < count <= (self.verify_limit if len(slots) == 1 else self.group_limit) or
                    len(slots) > self.group_lanes(width) or
                    any(len(ids) != width or not 0 <= slot < self.slots or self.positions[slot] + width > self.capacity
                        for slot, ids in zip(slots, windows, strict=True))):
                raise ValueError("invalid SYCL verification group")
            if len(slots) == 1:     # the single-slot step (no per-slot attention groups)
                return self.verify_window(windows[0], greedy=greedy, slot=slots[0], **({"tap": True} if tap else {}))
            tokens, histories = [], []
            keep = self.weights.host_inputs.order - 1
            for slot, ids, tree in zip(slots, windows, trees or ((),) * len(slots), strict=True):
                before, _ = Window.of(ids, tree).histories(self._history[slot], keep)
                tokens.extend(int(token) for token in ids)
                histories.extend(before)
            self.arm_snapshots(True)
            self._verify_slots = tuple(slots)
            try:
                with self.trees(trees), self.wide_step(count):
                    histories_out, values = self._run(count, lambda device, rows: device.token_inputs_rows(
                        tokens, histories, rows[0], rows[5], self.streams), tuple(range(count)), greedy, tap)
                for i, slot in enumerate(slots):
                    self._history[slot] = tuple(histories_out[(i + 1) * width - 1])
                    self.changes += 1
                    self.positions[slot] += width
                self._failed = False
                return values
            finally:
                self._verify_slots = ()
                self.arm_snapshots(False)

    def token_history(self, slot=0):
        return self._history[slot]

    def mark(self, slot=0):
        return Mark(self.positions[slot], tuple(self._history[slot]))

    def begin_window(self):
        self.arm_snapshots(True)

    def verify_window(self, ids, *, greedy=False, slot=0, then=None, **options):
        """Run a verification window with the recurrent snapshots armed; returns every position's scores
        (or, with `greedy`, the device argmax of every position). `options` go to `advance` (MTP: tap=True). `then(scores)` runs
        as soon as they are known, before the host puts anything away: the card is idle."""
        self.begin_window()
        try:
            with self.wide_step(len(ids)):
                scores = self.advance(ids, scored_positions=range(len(ids)), slot=slot, greedy=greedy, **options)
            if then is not None:
                then(scores)
            return scores
        finally:
            self.arm_snapshots(False)

    @contextmanager
    def trees(self, trees):
        """The pass inside verifies windows of these trees, one a sequence."""
        words = [packed(tree) for tree in trees] if any(trees) else []
        if words and not self.takes_trees:
            raise ValueError("this verification takes no draft trees")
        device = self.weights.device
        if len(words) == 1:
            device.set_window_tree(words[0])
        elif words:
            device.set_group_trees(words)
        try:
            yield
        finally:
            if len(words) == 1:
                device.set_window_tree(0)
            elif words:
                device.set_group_trees([])

    def tree_side_depth(self, start, rows, longest):
        return tree_side_depth(start, rows, longest, self.dense_limit, self.index_ratio)

    @property
    def takes_trees(self):
        """Whether windows may be draft trees: a pass leaves the recurrent state as it was, so a row can start from any other's."""
        return not self.tree_refusal()

    def tree_refusal(self):
        return "" if self.repeatable_passes or not self._gdn_layers else "its verification passes write over the recurrent state"

    def verify_tree(self, window, then, slot=0, greedy=True):
        """`verify_window` for a draft tree (proposals.Window) of one sequence. A row's Engram rows follow the text up to its parent. The sequence stands
        behind all rows afterwards and the caller restores what it keeps (`keep_path`, `restore_verified`); `then` as there."""
        keep = self.weights.host_inputs.order - 1
        before, behind = window.histories(self._history[slot], keep)
        device, count = self.weights.device, len(window.tokens)
        self.begin_window()
        device.set_window_tree(packed(window.tree))
        try:
            with self._lock, self.wide_step(count):
                if self.weights is None or self._failed or self.positions[slot] + count > self.capacity:
                    raise RuntimeError("SYCL sequence is closed, requires reset or has no room")
                self._slot, self._slot_list, self._rows_ahead = slot, (), None
                _, values = self._run(count, lambda device, rows: device.token_inputs_rows(
                    list(window.tokens), before, rows[0], rows[5], self.streams), tuple(range(count)), greedy, False)
                self.changes += 1
                self.positions[slot] += count
                self._history[slot] = tuple(behind[window.line - 1])        # behind the likeliest path; `rewind` sets it for any other
                self._failed = False
            device.set_window_tree(0)
            then(values)
        finally:
            device.set_window_tree(0)
            self.arm_snapshots(False)

    def keep_paths(self, moves):
        """`keep_path` of several sequences, (start, path, slot) each, in one submission."""
        with self._lock:
            batch = self.weights.begin_batch()
            try:
                for move in moves:
                    self.keep_path(*move)
            except BaseException:
                if batch:
                    self.weights.end_batch(True)
                raise
            if batch:
                self.weights.end_batch()

    def keep_path(self, start, path, slot=0):
        """The rows `path` of the tree that was verified at position `start` become the text: keys, values, index rows and drafter taps go to its positions."""
        states = [state for (_, owner), state in self._attn_states.items() if owner == slot]
        ring = self._tap_rings.get(slot, self._tap_ring)            # a stage of a layer split may hold no layers that a drafter reads
        self.weights.device.keep_path([state for state, _ in states], [index for _, index in states if index is not None],
                                      ring, len(self.TAP_LAYERS) if ring is not None else 0,
                                      start, sum(row << 4 * place for place, row in enumerate(path)), len(path))

    def rewind(self, mark, ids, count, slot=0):
        """The host side of keeping `count` window tokens: Engram history, position and attention KV."""
        keep = self.weights.host_inputs.order - 1
        position = mark.start + count
        self._history[slot] = (tuple(int(token) for token in mark.history) + tuple(ids[:count]))[-keep:] if keep else ()
        self.changes += 1
        self.positions[slot] = position
        self.truncate_attention(position, slot)
        return position
