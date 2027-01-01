"""Sampling candidates chosen on the SYCL device (kernels in `types/sycl/intel/kernels/sample_rows.cpp`).

A sampled verification window needs the target's score row of every position, and a host sampler would read all of them back
(rows x 248,320 floats) and sort them. The device already holds the rows: it applies the sequence's presence and frequency penalties
(token counts it keeps for the committed history, plus the window tokens each row has already seen: those in front of it, or its ancestors
in a draft tree) and keeps the 32 best scores per row with their token ids. The host draws from those candidates (`GenerationSampler` with a
top-k of at most 32), which gives the same distribution as drawing from the full row.
"""
from __future__ import annotations

import os

import numpy as np

from shifter.processing.sampling import CandidateScores
from shifter.recipes.proposals import Window

WIDTH = 32                       # candidates per row (KEEP in the kernels)
ROWS = 32                        # rows per window
CHUNKS = 64                      # chunks per row of the first stage
CTL_WINDOW, CTL_MASKS, CTL_DELTA_IDS = 16, 144, 272             # control block layout, in bytes (see the kernels)
CTL_VALUES = 512
CTL_IDS = CTL_VALUES + ROWS * WIDTH * 4
CTL_BYTES = CTL_IDS + ROWS * WIDTH * 4
DELTA_LIMIT = 32                 # tokens whose counts the device adds in a round; more are uploaded as a whole count table
SET = 3                          # first d2_run operand slot (the block drafter of one sequence uses 0, 1 and 2)
CHECK = bool(os.environ.get("SHIFTER_SAMPLE_CHECK"))      # compare every window with the host's full-row computation


def seen_masks(window, tree=()):
    """For every row of a window the rows whose tokens it has seen, itself included, as a bit each: its ancestors in a draft tree, those in front in a line."""
    masks = []
    for row, parent in enumerate(Window.of(window, tree).parents):
        masks.append(1 << row | (masks[parent] if row else 0))
    return masks


def record_plans(plans, logits):
    """Record the kernels of several windows over the FP32 score rows [rows][vocab] that the open submission leaves on the device."""
    owner = plans[0].owner
    buffers = [buffer for plan in plans for buffer in plan.owner.buffers(logits)]

    def stage(name, chosen):
        steps = np.zeros((len(chosen), 21), np.uint32)
        for step, (k, grid, push) in zip(steps, chosen):
            step[:5] = owner.pipe[name], *grid, k << 8          # they run side by side
            step[5:5 + len(push)] = push
        if chosen:
            steps[-1, 4] |= 1                                   # and the next stage behind them
        return steps

    steps = np.concatenate([
        stage("d2_sample_counts", [(k, (1, 1, 1), ()) for k, plan in enumerate(plans) if plan.delta]),
        stage("d2_sample_partial", [(k, (plan.rows, CHUNKS, 1), (owner.vocab, plan.first)) for k, plan in enumerate(plans)]),
        stage("d2_sample_merge", [(k, (plan.rows, 1, 1), ()) for k, plan in enumerate(plans)])])
    owner.dev.d2_run(buffers, steps.reshape(-1).view(np.float32), SET)
    for plan in plans:
        plan.logits = logits


class SamplePlan:
    """One window's sampling request: record the kernels behind the head, read the candidates after the submission."""

    logits = checked = None

    def __init__(self, owner, rows, delta, first=0):
        self.owner = owner
        self.rows = rows
        self.delta = delta
        self.first = first            # the window's first row in the step's logits (batched windows)

    def record(self, logits):
        record_plans([self], logits)

    def read(self):
        return self.owner.read(self)


class DeviceSampler:
    """The device state of candidate sampling for one sequence of a program: its token counts."""

    def __init__(self, program):
        self.program = program
        self.dev = program.weights.device
        self.vocab = program.config["vocab_size"]
        pipes = program.__dict__.setdefault("_sample_kernels", {})
        if not pipes:
            pipes.update({name: self.dev.d2_kernel(name, name) for name in ("d2_sample_counts", "d2_sample_partial", "d2_sample_merge")})
        self.pipe = pipes
        self.counts = self.dev.create_rows(self.vocab)
        self.dev.write_bytes(self.counts, 0, np.zeros(self.vocab, np.float32))
        self.work = self.dev.create_rows(2 * ROWS * CHUNKS * WIDTH)
        self.ctl = self.dev.create_host_rows(CTL_BYTES)
        self.counted = -1            # tokens of the sequence the device counts include (-1: none, rebuild)

    def invalidate(self):
        """The sequence restarted: the device counts no longer follow its history."""
        self.counted = -1

    def buffers(self, logits):
        """The kernels' operands, in the order of dflash_common.h."""
        return [self.work, self.work, self.ctl, self.counts, self.work, self.work, self.work, logits]

    def plan(self, history, window, presence, frequency, tree=()):
        """Prepare a window, which may be a draft tree (proposals.Window): sync the device counts with `history` (the tokens the target has fed), write
        the control block."""
        if not 0 < len(window) <= ROWS:
            raise ValueError(f"the device samples windows of up to {ROWS} rows")
        total = len(history)
        delta = ()
        if self.counted < 0 or total < self.counted or total - self.counted > DELTA_LIMIT:
            counts = (np.bincount(np.asarray(history, np.int64), minlength=self.vocab).astype(np.uint32)
                      if total else np.zeros(self.vocab, np.uint32))
            self.dev.write_bytes(self.counts, 0, counts.view(np.float32))
        else:
            delta = history[self.counted:]
        self.counted = total
        words = np.zeros(CTL_DELTA_IDS // 4 + DELTA_LIMIT, np.uint32)
        words[0:2] = np.array([presence, frequency], np.float32).view(np.uint32)
        words[2] = len(window)
        words[3] = len(delta)
        masks = seen_masks(window, tree)
        for at, values in ((CTL_WINDOW, window), (CTL_MASKS, masks), (CTL_DELTA_IDS, delta)):
            words[at // 4:at // 4 + len(values)] = values
        self.dev.write_host_rows(self.ctl, 0, words.view(np.float32))
        plan = SamplePlan(self, len(window), len(delta))
        if CHECK:
            plan.checked = (list(history), [int(t) for t in window], masks, float(presence), float(frequency))
        return plan

    def read(self, plan):
        """The candidates of a recorded window (call after its submission completed)."""
        rows, raw = plan.rows, np.asarray(self.dev.read_host_rows(self.ctl, CTL_VALUES, CTL_BYTES - CTL_VALUES), np.float32)
        half = ROWS * WIDTH
        values = raw[:half].reshape(ROWS, WIDTH)[:rows].copy()
        ids = raw[half:2 * half].view(np.uint32).reshape(ROWS, WIDTH)[:rows].astype(np.int64)
        if CHECK:
            self._check(plan, values, ids)
        return CandidateScores(values, ids)

    def _check(self, plan, values, ids):
        """Debug: the host's own penalties and top-k over the full logit rows must give the device's candidates."""
        (history, window, masks, presence, frequency), rows = plan.checked, plan.rows
        logits = np.asarray(self.dev.read_rows(plan.logits, list(range(plan.first, plan.first + rows)), self.vocab), np.float32).reshape(rows, self.vocab)
        order_key = np.arange(self.vocab)
        for row in range(rows):
            text = history + [token for j, token in enumerate(window) if masks[row] >> j & 1]
            seen, counts = np.unique(np.asarray(text, np.int64), return_counts=True)
            x = logits[row].copy()
            x[seen] -= np.float32(frequency) * counts.astype(np.float32)
            x[seen] -= np.float32(presence)
            best = np.lexsort((order_key, -x))[:WIDTH]
            if not np.array_equal(best, ids[row]) or not np.allclose(x[best], values[row], rtol=0, atol=1e-4):
                raise AssertionError(f"device candidates differ from the host's at row {row}: "
                                     f"{ids[row][:8]} {values[row][:4]} vs {best[:8]} {x[best][:4]}")
        checks = self.program.__dict__.setdefault("_sample_checks", [0])
        checks[0] += rows
        if checks[0] // 1000 != (checks[0] - rows) // 1000:
            print(f"device candidates: {checks[0]} rows equal to the host's", flush=True)


class BatchPlan:
    """The sampling plans of several windows verified in one step: each reads its own rows of the step's logits."""

    def __init__(self, plans):
        self.plans = plans
        first = 0
        for plan in plans:
            plan.first = first
            first += plan.rows

    def record(self, logits):
        record_plans(self.plans, logits)

    def read(self):
        return [plan.read() for plan in self.plans]
