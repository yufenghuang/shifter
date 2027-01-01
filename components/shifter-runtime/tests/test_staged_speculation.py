"""Speculation over a chain: whatever is proposed, accepted, cancelled or broken, sequences continue as if decoded alone."""
from ctypes import memmove

import numpy as np
import pytest

from shifter.recipes.contracts import ExecutionBatch
from shifter.recipes.features import FeatureCollector, FeatureSpec
from shifter.recipes.staged_speculation import StagedVerification
from shifter.recipes.stages import PackedStagedExecution
from test_stage_chain import VOCAB, WIDTH, ScoreTable, VerifyingKernel, build, view

SPEC = FeatureSpec(layers=(1, 4, 6), representation="block-input", elements=WIDTH, history=60, dtype="fp32")
RING, WINDOW, TOKENS = 68, 4, 40


class CapturingKernel(VerifyingKernel):
    """Writes the inputs of the requested layers into a ring as it computes them, tentative rows included."""

    broken = False

    def capture_features(self, spec, layers, max_window):
        self.layers, self.rings = layers, {}
        return RING

    def read_features(self, slot, layer, first, last, out):
        for i, position in enumerate(range(first, last)):
            out[i] = self.rings[slot, layer][position % RING]

    def run(self, slot, ids, start, incoming, outgoing, rows):
        if self.broken:
            raise OSError("device lost")
        values = (np.array([np.random.default_rng(t).random(WIDTH) for t in ids], np.float32)
                  if incoming is None else view(incoming, len(ids)).copy())
        for offset, layer in enumerate(range(self.first, self.stop)):
            for i in range(len(ids)):
                if layer in self.layers:
                    ring = self.rings.setdefault((slot, layer), np.zeros((RING, WIDTH), np.float32))
                    ring[(start + i) % RING] = values[i]
                self.state[slot][offset] += values[i]
                values[i] = (values[i] * (layer + 2) + self.state[slot][offset] * 0.25 + start + i) % 17
        if outgoing is not None:
            view(outgoing, len(ids))[:] = values
            return None
        head = np.random.default_rng(1).random((WIDTH, VOCAB)).astype(np.float32)
        return values[list(rows)] @ head


class Oracle:
    """Proposes the true continuation up to a chosen length and then a wrong token. It needs no weights of the target,
    and keeps every feature row it is given."""

    def __init__(self, features, truth, right):
        self.features, self.truth, self.right = features, truth, right
        self.history, self.rows, self.closed = {}, {}, False

    def reset(self, slot):
        self.history[slot], self.rows[slot] = [], []

    def extend(self, slot, tokens, start):
        assert start == len(self.history[slot])
        self.history[slot] += list(tokens)

    def commit(self, slot, tokens):
        self.history[slot] += list(tokens)

    def draft_batch(self, slots, pending, count, overlapped=False):
        drafts = []
        for slot, token in zip(slots, pending):
            known = self.rows[slot]
            for _, rows in self.features.rows(slot, len(known), len(self.history[slot])):
                known += [rows[:, i].copy() for i in range(rows.shape[1])]
            sequence = self.truth[slot]
            at = len(self.history[slot]) + 1
            assert sequence[at - 1] == token
            good = next(self.right)
            drafts.append([t if i < good else (t + 1) % VOCAB for i, t in enumerate(sequence[at:at + count])])
        return drafts

    def close(self):
        self.closed = True


class Speculative(PackedStagedExecution):
    def attach(self, truth, right):
        for stage in self.bridge.stages:
            stage.kernel.__class__ = CapturingKernel
            stage.kernel.layers = ()
        features = FeatureCollector(SPEC, [stage.spec for stage in self.bridge.stages],
                                    [stage.kernel for stage in self.bridge.stages], self.capacity, WINDOW)
        self.program = StagedVerification(self, Oracle(features, truth, right), features)
        return self

    def reserve(self, count):
        slots = super().reserve(count)
        for slot in slots:
            self.program.reset(slot)
        return slots

    def _processed(self, slot, tokens, start):
        self.program.processed(slot, tokens, start)


def chain(cuts, devices, truth=None, right=None, capacity=3):
    alone, _ = build(cuts, devices)
    return Speculative(alone.stages, alone.bridge, None, capacity=capacity, context_size=256, batch_size=16,
                       vocabulary=VOCAB, min_prefill=4, close=alone.bridge.close).attach(truth, right)


def step(execution, slot, tokens, start):
    n = len(tokens)
    result = execution.execute_batch(ExecutionBatch(tokens, list(range(start, start + n)), [slot] * n, [0] * (n - 1) + [1],
                                                    request_argmax=True, return_scores=False), mode="default")
    return int(result.greedy_tokens[0])


PROMPTS = [[(7 * slot + 3 * i) % VOCAB for i in range(9 + 2 * slot)] for slot in range(3)]


@pytest.fixture(scope="module")
def truth():
    """The prompt and TOKENS greedy tokens of each sequence from ordinary steps on one device, with its feature rows."""
    sequences, features = [], []
    for prompt in PROMPTS:
        execution = chain([], "a", capacity=1)
        execution.reserve(1)
        sequence = list(prompt)
        sequence.append(step(execution, 0, prompt, 0))
        rows = []
        for _ in range(TOKENS + WINDOW):
            sequence.append(step(execution, 0, [sequence[-1]], len(sequence) - 1))
            collector = execution.program.features
            for _, part in collector.rows(0, len(rows), collector.committed(0)):
                rows += [part[:, i].copy() for i in range(part.shape[1])]
        sequences.append(sequence)
        features.append(rows)
        execution.close()
    return sequences, features


def rounds(execution, sequences, slots, stop=TOKENS):
    """Greedy speculation until every slot has ``stop`` new tokens; returns how many rows each round accepted."""
    program, taken = execution.program, []
    while True:
        live = [s for s in slots if execution._positions[s] < len(PROMPTS[s]) + stop]
        if not live:
            return taken
        pending = [sequences[s][execution._positions[s]] for s in live]
        drafts = program.draft_batch(live, pending, WINDOW - 1)
        table = {}
        windows = [[token, *draft] for token, draft in zip(pending, drafts)]
        program.verify_batch(live, windows, ScoreTable(table))
        counts = []
        for i, (slot, window) in enumerate(zip(live, windows)):
            picks = [int(np.argmax(table[i * WINDOW + j])) for j in range(WINDOW)]
            count = next((j for j in range(WINDOW - 1) if picks[j] != window[j + 1]), WINDOW - 1) + 1
            start = execution._positions[slot]
            assert picks[:count] == sequences[slot][start + 1:start + 1 + count]       # what ordinary decode picks
            counts.append(count)
        program.commit_batch(live, counts)
        taken += counts


def cycle(*values):
    while True:
        yield from values


@pytest.mark.parametrize("cuts,devices", [([], "a"), ([3], "ab"), ([2, 5], "aba"), ([5], "ba")])
def test_mixed_acceptance_continues_like_ordinary_decode_and_the_drafter_sees_only_accepted_rows(cuts, devices, truth):
    sequences, features = truth
    execution = chain(cuts, devices, sequences, cycle(3, 0, 1, 2, 0, 0, 3))
    assert execution.reserve(3) == [0, 1, 2]
    for slot, prompt in enumerate(PROMPTS):
        assert step(execution, slot, prompt, 0) == sequences[slot][len(prompt)]
    assert set(rounds(execution, sequences, [2, 0, 1])) == {1, 2, 3, 4}
    for slot in range(3):
        at = execution._positions[slot]
        assert step(execution, slot, [sequences[slot][at]], at) == sequences[slot][at + 1]
        got = execution.program.drafter.rows[slot]              # more rows than a ring holds, from every stage
        np.testing.assert_array_equal(np.stack(got), np.stack(features[slot][:len(got)]))
        assert len(got) > len(PROMPTS[slot]) + TOKENS - 2 * WINDOW
    execution.close()


def test_an_aborted_window_and_a_reused_slot_leave_no_trace(truth):
    sequences, features = truth
    execution = chain([3], "ab", sequences, cycle(3))
    execution.reserve(3)
    program = execution.program
    for slot, prompt in enumerate(PROMPTS):
        step(execution, slot, prompt, 0)
    at = [len(prompt) for prompt in PROMPTS]
    windows = [sequences[slot][at[slot]:at[slot] + WINDOW] for slot in range(3)]
    program.verify_batch([0, 1, 2], windows, ScoreTable({}))
    with pytest.raises(RuntimeError, match="still active"):
        program.verify_batch([0], windows[:1], ScoreTable({}))
    with pytest.raises(ValueError, match="staged commit"):
        program.commit_batch([0], [WINDOW + 1])
    program.commit(1, 2)
    program.abort(0)                                            # cancelled while its window was open
    program.abort(2)
    assert not program.windows and execution._positions[:3] == [at[0], at[1] + 2, at[2]]
    execution.release([0])
    assert execution.reserve(1) == [0] and program.features.committed(0) == 0
    step(execution, 0, PROMPTS[0], 0)                           # another request in the same slot
    rounds(execution, sequences, [0, 1, 2])
    for slot in range(3):
        got = program.drafter.rows[slot]
        np.testing.assert_array_equal(np.stack(got), np.stack(features[slot][:len(got)]))
    execution.close()


@pytest.mark.parametrize("phase", ["verify", "commit"])
def test_a_stage_that_fails_publishes_nothing_and_ends_the_execution(phase, truth):
    sequences, _ = truth
    execution = chain([3], "ab", sequences, cycle(3))
    execution.reserve(1)
    step(execution, 0, PROMPTS[0], 0)
    program, at = execution.program, len(PROMPTS[0])
    last = execution.bridge.stages[-1].kernel
    window = sequences[0][at:at + WINDOW]
    if phase == "verify":
        last.broken = True
        with pytest.raises(OSError, match="device lost"):
            program.verify_batch([0], [window], ScoreTable({}))
    else:
        program.verify_batch([0], [window], ScoreTable({}))
        last.commit = lambda *args: (_ for _ in ()).throw(OSError("device lost"))
        with pytest.raises(OSError, match="device lost"):
            program.commit(0, 3)                                # the first stage has already committed
    assert execution._positions[0] == at == program.features.committed(0) == len(program.drafter.history[0])
    program.abort(0)
    with pytest.raises(RuntimeError, match="failed"):
        program.draft_batch([0], [sequences[0][at]], 3)
    with pytest.raises(RuntimeError, match="failed"):
        step(execution, 0, [sequences[0][at]], at)
    program.close()
    assert program.drafter.closed


class PickingKernel(CapturingKernel):
    """A last stage that picks the best token of every row itself."""

    def verify_greedy(self, slots, windows, positions, incoming, outgoing, winners):
        assert outgoing is None
        table = [None] * (len(slots) * len(windows[0]))
        self.verify(slots, windows, positions, incoming, None, ScoreTable(table))
        picked = np.asarray(table).argmax(-1).astype(np.int32)
        memmove(winners, picked.ctypes.data, picked.nbytes)


@pytest.mark.parametrize("cuts,devices", [([3], "ab"), ([2, 5], "abc")])
def test_a_last_stage_that_picks_the_winners_gives_the_same_rounds(truth, cuts, devices):
    """Three sequences of four rows need two passes; the winners of each land in their own rows."""
    sequences, _ = truth
    results = []
    for picks in (False, True):
        execution = chain(cuts, devices, sequences, iter([3, 1, 2] * 40))
        if picks:
            execution.bridge.stages[-1].kernel.__class__ = PickingKernel
            execution.program = StagedVerification(execution, execution.program.drafter, execution.program.features)
        assert hasattr(execution.program, "propose_verify_greedy_batch") == picks
        slots = execution.reserve(3)
        pending = [step(execution, slot, PROMPTS[slot], 0) for slot in slots]
        rows = []
        for _ in range(4):
            if picks:
                drafts, winners = execution.program.propose_verify_greedy_batch(slots, pending, 3)
            else:
                drafts = execution.program.draft_batch(slots, pending, 3)
                scores, _ = execution.program.verify_batch(slots, [[p, *d] for p, d in zip(pending, drafts)])
                winners = scores.argmax(-1).reshape(3, 4)
            counts = [1 + next((i for i in range(3) if d[i] != w[i]), 3) for d, w in zip(drafts, winners)]
            execution.program.commit_batch(slots, counts)
            pending = [int(w[count - 1]) for w, count in zip(winners, counts)]
            rows.append((drafts, winners.tolist(), counts))
        results.append(rows)
        execution.close()
    assert results[0] == results[1]
