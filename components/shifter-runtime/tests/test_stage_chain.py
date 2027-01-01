"""A chain over any schedule computes what one device computes, and each layer advances once."""
from collections import Counter
from ctypes import memmove
from types import SimpleNamespace

import numpy as np
import pytest

from shifter.recipes.chain import CardClocks, ChainBridge, ChainStage, RowFormat, StageSpec, check_schedule
from shifter.recipes.head import DistributedHead, partition_rows
from shifter.recipes.stages import PackedStagedExecution, StagedExecution
from shifter.recipes.contracts import ExecutionBatch
from shifter.runtime.transfer import Handoff
from test_transfer import FakeEndpoint

LAYERS, WIDTH, VOCAB, MAX_ROWS = 7, 8, 64, 16
HIDDEN = RowFormat("f32", WIDTH * 4)


def view(buffer, rows):
    return np.frombuffer(buffer.handle, dtype=np.float32, count=rows * WIDTH).reshape(rows, WIDTH)


class Kernel:
    """Each layer keeps a running sum per sequence, so skipping or repeating one changes every later row."""

    def __init__(self, first, stop, visits):
        self.first, self.stop, self.visits = first, stop, visits
        self.state = {}

    def reset(self, slot):
        self.state[slot] = np.zeros((self.stop - self.first, WIDTH), np.float32)

    def run(self, slot, ids, start, incoming, outgoing, rows):
        values = (np.array([np.random.default_rng(t).random(WIDTH) for t in ids], np.float32)
                  if incoming is None else view(incoming, len(ids)).copy())
        for offset, layer in enumerate(range(self.first, self.stop)):
            for i in range(len(ids)):
                self.state[slot][offset] += values[i]
                values[i] = (values[i] * (layer + 2) + self.state[slot][offset] * 0.25 + (start + i)) % 17
            self.visits[layer] += len(ids)
        if outgoing is not None:
            view(outgoing, len(ids))[:] = values
            return None
        head = np.random.default_rng(1).random((WIDTH, VOCAB)).astype(np.float32)
        return values[list(rows)] @ head


def build(cuts, devices, visits=None):
    endpoints = {name: FakeEndpoint(name) for name in sorted(set(devices))}
    visits = Counter() if visits is None else visits
    stages = [ChainStage(StageSpec(device, first, stop), Kernel(first, stop, visits), HIDDEN, HIDDEN,
                         endpoints[device])
              for device, first, stop in zip(devices, [0, *cuts], [*cuts, LAYERS])]
    bridge = ChainBridge(stages, LAYERS, max_rows=MAX_ROWS,
                         handoff=lambda a, b, size: Handoff(a, b, size, pinned=True))
    execution = StagedExecution(stages, bridge, None, context_size=256, batch_size=64, vocabulary=VOCAB,
                                min_prefill=4, prefill_width=MAX_ROWS, close=bridge.close)
    assert execution.reserve(1) == [0]
    return execution, visits


@pytest.mark.parametrize("devices", ["abc", "aba"])
def test_a_card_is_kept_awake_exactly_while_none_of_its_stages_works(devices):
    """Whatever the card's vendor and the model: the capability is the engine's, and the chain drives it."""
    class Keeper:
        def __init__(self):
            self.calls = []

        def work(self):
            self.calls.append("work")

        def wait(self):
            self.calls.append("wait")

    plain, _ = build([2, 4], devices)
    execution, _ = build([2, 4], devices)
    keeper = Keeper()
    clocks = CardClocks(keeper)
    for stage, device in zip(execution.bridge.stages, devices):
        if device == "a":
            stage.clocks = clocks
            run = stage.kernel.run
            stage.kernel.run = lambda *a, run=run: (keeper.calls.append("run"), run(*a))[1]
    assert np.array_equal(generate(execution), generate(plain))
    awake = True
    for call in keeper.calls:
        assert call != "run" or not awake
        assert call == "run" or awake == (call == "work")      # they alternate
        awake = {"work": False, "wait": True}.get(call, awake)
    assert keeper.calls[-1] == "wait" and "run" in keeper.calls
    with pytest.raises(RuntimeError), clocks.working():
        raise RuntimeError                                     # a failed step leaves the count right
    assert keeper.calls[-2:] == ["work", "wait"]


def generate(execution, prompt=57, steps=12):
    ids = list(range(100, 100 + prompt))
    ids = [i % VOCAB for i in ids]
    outputs = [0] * prompt
    outputs[5] = outputs[-1] = 1                                # selected rows, one in the last partial chunk
    result = execution.execute_batch(ExecutionBatch(ids, list(range(prompt)), [0] * prompt, outputs), mode="default")
    rows = [np.asarray(result.scores)]
    token = int(np.argmax(rows[0][-1]))
    for position in range(prompt, prompt + steps):
        step = execution.execute_batch(ExecutionBatch([token], [position], [0], [1]), mode="default")
        rows.append(np.asarray(step.scores))
        token = int(np.argmax(rows[-1][-1]))
    return np.concatenate(rows)


@pytest.mark.parametrize("cuts,devices", [
    ([3], "ab"), ([1], "ab"), ([6], "ab"), ([2, 4], "abc"), ([2, 4], "aba"), ([1, 2, 3, 4, 5, 6], "abcabca")])
def test_every_schedule_matches_one_device(cuts, devices):
    reference, _ = build([], "a")
    expected = generate(reference)
    execution, visits = build(cuts, devices)
    assert np.array_equal(generate(execution), expected)
    assert visits == {layer: 57 + 12 for layer in range(LAYERS)}
    execution.release([0])
    execution.close()


def test_schedules_and_formats_are_checked():
    for specs in ([StageSpec("a", 0, 3)], [StageSpec("a", 0, 3), StageSpec("b", 4, 7)],
                  [StageSpec("a", 0, 4), StageSpec("b", 3, 7)], [StageSpec("a", 0, 0), StageSpec("b", 0, 7)]):
        with pytest.raises(ValueError):
            check_schedule(specs, LAYERS)
    a, b = FakeEndpoint("a"), FakeEndpoint("b")
    stages = [ChainStage(StageSpec("a", 0, 3), None, HIDDEN, RowFormat("fp16", WIDTH * 2), a),
              ChainStage(StageSpec("b", 3, 7), None, HIDDEN, HIDDEN, b)]
    with pytest.raises(ValueError, match="writes"):
        ChainBridge(stages, LAYERS, max_rows=4, handoff=Handoff)


def test_a_failed_stage_stops_the_sequence():
    execution, _ = build([3], "ab")
    execution.stages[1].kernel.run = lambda *args: (_ for _ in ()).throw(OSError("device lost"))
    with pytest.raises(OSError):
        generate(execution)
    with pytest.raises(RuntimeError, match="failed"):
        generate(execution)


# --- distributed head ---------------------------------------------------------

def test_partitions_cover_the_vocabulary():
    stops = [20, 24, 40]
    assert partition_rows("even", stops, 4800) == (1600, 1600, 1600)
    assert partition_rows("layers", stops, 6400) == (3200, 640, 2560)
    assert partition_rows([1, 0, 3], stops, 64) == (16, 0, 48)
    assert partition_rows({"rows": [0, 16, 48]}, stops, 64) == (0, 16, 48)
    for bad in ([0, 0, 0], [1, -1, 1], {"rows": [8, 8, 48]}, {"rows": [16, 16, 16]}, [1, 1000, 1000], "half"):
        with pytest.raises(ValueError):
            partition_rows(bad, stops, 64)


@pytest.mark.parametrize("counts", [(64,), (16, 48), (48, 0, 16), (16, 16, 16, 16)])
def test_split_head_equals_one_head(counts):
    rng = np.random.default_rng(3)
    weights = rng.integers(-3, 4, (64, WIDTH)).astype(np.float32)        # integers give exact ties
    hidden = rng.integers(-2, 3, (5, WIDTH)).astype(np.float32)
    weights[40] = weights[7]                                             # equal rows in two ranges
    hidden[0] = np.sign(weights[7])
    head = DistributedHead(counts, [lambda x, a, b: x @ weights[a:b].T] * len(counts))
    single = hidden @ weights.T
    assert np.array_equal(head.full(hidden), single)
    assert np.array_equal(head.rows(hidden, [3, 1]), single[[3, 1]])
    assert np.array_equal(head.greedy(hidden), single.argmax(1))
    ids, scores = head.top(hidden, 6)
    order = np.argsort(-single, axis=1, kind="stable")[:, :6]
    assert np.array_equal(ids, order) and np.array_equal(scores, np.take_along_axis(single, order, 1))

    def penalise(values, first, stop):
        for token in single.argmax(1):
            if first <= token < stop:
                values[:, token - first] -= 100
        return values

    adjusted = penalise(single.copy(), 0, 64)
    assert np.array_equal(head.greedy(hidden, penalise), adjusted.argmax(1))
    assert not np.array_equal(adjusted.argmax(1), single.argmax(1))


def test_split_winner_breaks_ties_like_one_head_and_reports_errors():
    rng = np.random.default_rng(4)
    weights = rng.integers(-3, 4, (64, WIDTH)).astype(np.float32)
    weights[40] = weights[7]
    rows = [np.sign(weights[7]), *rng.integers(-2, 3, (20, WIDTH)).astype(np.float32)]
    scorer = lambda x, a, b: x @ weights[a:b].T
    for counts in ((64,), (16, 48), (48, 0, 16), (16, 16, 16, 16)):
        for local in range(len(counts)):
            head = DistributedHead(counts, [scorer] * len(counts), local=local)
            assert [head.winner(row) for row in rows] == [int((row @ weights.T).argmax()) for row in rows]
            head.close()

    def broken(hidden, first, stop):
        raise OSError("device lost")
    head = DistributedHead((16, 48), [broken, scorer])
    with pytest.raises(OSError):
        head.winner(rows[0])
    head.close()
    head = DistributedHead((16, 48), [scorer, lambda x, a, b: np.full(b - a, np.nan)])
    with pytest.raises(RuntimeError, match="not numbers"):
        head.winner(rows[0])
    head.close()


class SplitKernel(Kernel):
    """The last stage lets a distributed head score its greedy step. Every scoring call is recorded where it runs."""

    packed_rows = MAX_ROWS

    def score(self, hidden, first, stop):
        self.calls.append((self.stage, first, stop, len(np.atleast_2d(hidden))))
        head = np.random.default_rng(1).random((WIDTH, VOCAB)).astype(np.float32)
        return np.atleast_2d(hidden) @ head[:, first:stop]

    def run(self, slot, ids, start, incoming, outgoing, rows):
        if outgoing is not None or not len(rows):
            return super().run(slot, ids, start, incoming, outgoing, rows)
        self.calls.append((self.stage, 0, VOCAB, len(rows)))
        return super().run(slot, ids, start, incoming, None, rows)

    def run_packed(self, slots, ids, positions, incoming, outgoing, greedy):
        return PackedKernel.run_packed(self, slots, ids, positions, incoming, outgoing, greedy)

    def greedy(self, slot, token, position, incoming):
        hidden = view(incoming, 1).copy()
        for offset, layer in enumerate(range(self.first, self.stop)):
            self.state[slot][offset] += hidden[0]
            hidden[0] = (hidden[0] * (layer + 2) + self.state[slot][offset] * 0.25 + position) % 17
        return self.head.winner(hidden)


@pytest.mark.parametrize("counts", [(48, 0, 16), (16, 48, 0), (16, 16, 32), (0, 0, 64)])
@pytest.mark.parametrize("packed", [False, True])
def test_the_reported_head_placement_is_the_one_that_scores(counts, packed):
    """Review 002, R04. Equal tokens do not show which stage scored which rows, so the calls themselves are compared."""
    def execution(split):
        alone, _ = build([2, 4], "abc")
        bridge, calls = alone.bridge, []
        for index, stage in enumerate(alone.stages):
            stage.kernel.__class__, stage.kernel.stage, stage.kernel.calls = SplitKernel, index, calls
        kernels = [stage.kernel for stage in alone.stages]
        ranges = [(i, sum(counts[:i]), sum(counts[:i + 1])) for i in range(3) if counts[i]] if split else [(2, 0, VOCAB)]
        head = DistributedHead([stop - first for _, first, stop in ranges], [kernels[i].score for i, *_ in ranges])
        bridge.head_ranges, bridge._head, kernels[-1].head = ranges, head, head
        if packed:
            alone = PackedStagedExecution(alone.stages, bridge, None, capacity=2, context_size=256, batch_size=MAX_ROWS,
                                          vocabulary=VOCAB, min_prefill=4, close=bridge.close)
            alone.reserve(1)
        return alone, calls, ranges

    def step(e, tokens, start, greedy):
        result = e.execute_batch(ExecutionBatch(tokens, list(range(start, start + len(tokens))), [0] * len(tokens),
                                                [0] * (len(tokens) - 1) + [1], request_argmax=greedy, return_scores=not greedy),
                                 mode="default")
        return result.greedy_tokens[0] if greedy else int(np.argmax(result.scores[0]))

    spoken = []
    for split in (False, True):
        e, calls, ranges = execution(split)
        tokens = [step(e, list(range(9)), 0, True)]
        for i in range(8):
            del calls[:]
            tokens.append(step(e, tokens[-1:], 9 + i, i % 2 == 0))
            placement = e.component_bindings()["transport"]["lm_head"]
            kind = "batched steps" if packed else "greedy steps" if i % 2 == 0 else "sampled steps"
            told = placement["effective"][kind]
            expected = ([(part["stage"], *part["rows"]) for part in told] if isinstance(told, list) else [(2, 0, VOCAB)])
            seen = sorted((stage, first, stop) for stage, first, stop, _ in calls)
            assert seen == expected and [first for _, first, _ in seen] == [0, *(stop for *_, stop in seen[:-1])]
            assert seen[-1][-1] == VOCAB                                    # no gap, no row twice
        used = split and not packed and counts[2] != VOCAB
        assert (len(seen) > 1 or used is False) or kind == "sampled steps"
        assert ("unused" in placement) == (split and packed and counts[2] != VOCAB)
        if used:
            assert placement["rows_scored"]["split"] == [{"stage": stage, "steps": 4} for stage, *_ in ranges]
        spoken.append(tokens)
        e.close()
    assert spoken[0] == spoken[1]


# --- overlapped prompts ---------------------------------------------------------

def test_stages_of_one_prompt_overlap_and_a_deferred_batch_is_joined():
    from threading import Barrier

    execution, _ = build([3], "ab")
    reference, _ = build([], "a")
    meet = Barrier(2, timeout=5)                 # passes only while both stages work at the same time
    calls = Counter()
    for index, stage in enumerate(execution.stages):
        run = stage.kernel.run

        def traced(*args, index=index, run=run):
            calls[index] += 1
            if calls[index] == 2 - index:        # chunk 2 on the first stage, chunk 1 on the second
                meet.wait()
            return run(*args)
        stage.kernel.run = traced
    assert np.array_equal(generate(execution), generate(reference))
    bridge = execution.bridge
    execution.release([0])
    execution.reserve(1)
    prompt = list(range(48))
    execution.execute_batch(ExecutionBatch(prompt, prompt, [0] * 48, [0] * 48), mode="default")
    assert bridge._results                       # nothing was scored, so the end of the prompt may still run
    execution.release([0])
    assert not bridge._results
    execution.close()


def test_an_error_on_one_stage_stops_the_prompt_and_every_later_step():
    execution, _ = build([2, 4], "abc")
    middle, calls = execution.stages[1].kernel, Counter()
    run = middle.run

    def fail(*args):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("device lost")
        return run(*args)
    middle.run = fail
    with pytest.raises(OSError, match="device lost"):
        generate(execution)
    with pytest.raises(RuntimeError, match="failed"):
        generate(execution)
    closed = []
    middle.close = lambda: closed.append("middle")
    execution.close()
    assert closed == ["middle"]


def test_a_boundary_refuses_rows_other_than_the_expected_ones():
    from shifter.runtime.transfer import TransferError

    execution, _ = build([3], "ab")
    edge = execution.bridge.edges[0]
    with pytest.raises(TransferError, match="has not sent"):
        edge.receive(1, 0)
    edge.send(1, 7)
    with pytest.raises(TransferError, match="expected 1 rows from position 8"):
        edge.receive(1, 8)


def test_engine_rows_pass_through_host_slots_without_aliasing():
    from shifter.runtime.transfer import EngineEndpoint, TransferError, TransferTimeout

    left, right = EngineEndpoint("a", "sycl"), EngineEndpoint("b", "cuda")
    ring = Handoff(left, right, 64, slots=2)
    source, target = left.alloc(64), right.alloc(64)
    rows = np.arange(16, dtype=np.float32)
    source.handle.put(rows)
    first = ring.send(source, 0, 64)
    rows += 100                                  # the engine reuses its buffer for the next step
    source.handle.put(rows)
    second = ring.send(source, 0, 64)
    for sequence, offset in ((first, 0), (second, 100)):
        ticket = ring.receive(sequence, target, 0)
        assert np.array_equal(target.handle.rows(np.float32, 16), np.arange(16) + offset)
        assert not right.done(ticket)            # the slot is lent until the engine has read it
        with pytest.raises(TransferTimeout):
            right.wait(ticket, 0.01)
        right.release()
        assert right.done(ticket) and target.handle.data is None
    source.handle.put(rows[:4])
    with pytest.raises(ValueError, match="did not produce"):
        ring.send(source, 0, 64)
    ring.close()
    left.close(), right.close()
    with pytest.raises(TransferError):
        left.alloc(8)


def test_stages_prepare_their_next_step_on_their_own_thread_while_later_stages_work():
    from threading import current_thread

    execution, _ = build([2, 5], "abc")
    bridge = execution.bridge
    threads, order = [], []
    for index, stage in enumerate(bridge.stages):
        def prepare(run, index=index):
            order.append(("prepare", index))
            run(lambda: threads.append(current_thread().name)).result()
        stage.kernel.prepare = prepare
    last = bridge.stages[-1].kernel
    last.greedy = lambda slot, token, position, incoming: order.append(("greedy", 2)) or 5
    assert bridge.decode(3, 0, greedy=True, scored=True) == 5
    assert order == [("prepare", 0), ("prepare", 1), ("greedy", 2), ("prepare", 2)]
    assert len(set(threads)) == 3 and current_thread().name not in threads


class PackedKernel(Kernel):
    """Packs rows by running the single-row kernel for each, so a mixed-up row or sequence changes the result."""

    packed_rows = 3

    def run_packed(self, slots, ids, positions, incoming, outgoing, greedy):
        values = None if incoming is None else view(incoming, len(ids)).copy()
        out = []
        for i, (slot, token, position) in enumerate(zip(slots, ids, positions, strict=True)):
            source = SimpleNamespace(handle=bytearray(values[i].tobytes())) if values is not None else None
            sink = SimpleNamespace(handle=bytearray(WIDTH * 4)) if outgoing is not None else None
            scores = self.run(slot, [token], position, source, sink, [0])
            out.append(view(sink, 1)[0].copy() if sink is not None else scores[0])
        if outgoing is not None:
            view(outgoing, len(ids))[:] = out
            return None
        return [int(np.argmax(row)) for row in out] if greedy else out


@pytest.mark.parametrize("asked", [1, MAX_ROWS - 1, MAX_ROWS, 4 * MAX_ROWS])
@pytest.mark.parametrize("devices,cuts", [(["a", "b"], [2]), (["a", "b", "a"], [1, 3])])
def test_the_scheduler_gets_the_step_that_every_stage_was_prepared_for(devices, cuts, asked):
    """A stage short of memory is prepared with a smaller step than planned; its prompts must follow, not be refused."""
    alone, _ = build(cuts, devices)
    for stage in alone.stages:
        stage.kernel.__class__ = PackedKernel
    prompt = [(3 * i + 1) % VOCAB for i in range(2 * MAX_ROWS + 3)]

    def answer(batch_size):
        e = PackedStagedExecution(alone.stages, alone.bridge, None, capacity=2, context_size=256, batch_size=batch_size,
                                  prefill_width=min(batch_size, MAX_ROWS), vocabulary=VOCAB, min_prefill=4, close=lambda: None)
        assert e.batch_size == min(batch_size, MAX_ROWS) == e.capabilities("default")["max_batch_size"]
        e.reserve(1)
        for start in range(0, len(prompt), e.batch_size):       # as the scheduler and generation cut a prompt
            ids = prompt[start:start + e.batch_size]
            result = e.execute_batch(ExecutionBatch(ids, list(range(start, start + len(ids))), [0] * len(ids),
                                                    [0] * (len(ids) - 1) + [1], return_scores=True), mode="default")
        e.release([0])
        return np.asarray(result.scores)[-1]

    assert np.array_equal(answer(asked), answer(MAX_ROWS))


@pytest.mark.parametrize("devices,cuts", [(["a", "b"], [2]), (["a", "b", "a"], [1, 3])])
def test_several_sequences_equal_running_each_alone(devices, cuts):
    prompts = {slot: [(7 * slot + i) % VOCAB for i in range(5 + 2 * slot)] for slot in range(5)}

    def execution(capacity):
        alone, _ = build(cuts, devices)
        for stage in alone.stages:
            stage.kernel.__class__ = PackedKernel
        return PackedStagedExecution(alone.stages, alone.bridge, None, capacity=capacity, context_size=256, batch_size=MAX_ROWS,
                                     vocabulary=VOCAB, min_prefill=4, close=alone.bridge.close)

    def step(e, slots, tokens, positions, greedy=False):
        result = e.execute_batch(ExecutionBatch(tokens, positions, slots, [1] * len(tokens), request_argmax=greedy,
                                                return_scores=not greedy), mode="default")
        return result.greedy_tokens if greedy else np.asarray(result.scores)

    expected = {}
    for slot, ids in prompts.items():
        e = execution(1)
        e.reserve(1)
        rows = [step(e, [0] * len(ids), ids, list(range(len(ids))))[-1]]
        for i in range(6):
            rows.append(step(e, [0], [int(np.argmax(rows[-1]))], [len(ids) + i])[0])
        expected[slot] = rows
        e.close()

    e = execution(5)
    assert e.reserve(5) == [0, 1, 2, 3, 4]
    for slot, ids in prompts.items():
        np.testing.assert_array_equal(step(e, [slot] * len(ids), ids, list(range(len(ids))))[-1], expected[slot][0])
    for i in range(6):                                          # five sequences: a group of three and one of two
        order = [3, 0, 4, 1, 2] if i % 2 else [0, 1, 2, 3, 4]
        tokens = [int(np.argmax(expected[slot][i])) for slot in order]
        got = step(e, order, tokens, [len(prompts[slot]) + i for slot in order], greedy=i == 5)
        for slot, row in zip(order, got, strict=True):
            if i == 5:
                assert row == int(np.argmax(expected[slot][6]))
            else:
                np.testing.assert_array_equal(row, expected[slot][i + 1])
    e.release([1])
    assert e.reserve(1) == [1]
    ids = prompts[1]
    np.testing.assert_array_equal(step(e, [1] * len(ids), ids, list(range(len(ids))))[-1], expected[1][0])
    e.close()


class VerifyingKernel(PackedKernel):
    """Runs windows row by row and keeps the state before each row."""

    verify_rows = 8

    def verify(self, slots, windows, positions, incoming, outgoing, scores):
        width, out = len(windows[0]), []
        values = None if incoming is None else view(incoming, len(slots) * width).copy()
        for i, (slot, window, position) in enumerate(zip(slots, windows, positions, strict=True)):
            self.saved = getattr(self, "saved", {})
            self.saved[slot] = []
            for j, token in enumerate(window):
                self.saved[slot].append(self.state[slot].copy())
                source = SimpleNamespace(handle=bytearray(values[i * width + j].tobytes())) if values is not None else None
                sink = SimpleNamespace(handle=bytearray(WIDTH * 4)) if outgoing is not None else None
                row = self.run(slot, [token], position + j, source, sink, [0])
                out.append(view(sink, 1)[0].copy() if sink is not None else row[0])
        if outgoing is not None:
            view(outgoing, len(out))[:] = out
        elif isinstance(scores, int):                       # FP32 rows in host memory
            rows = np.asarray(out, np.float32)
            memmove(scores, rows.ctypes.data, rows.nbytes)
        else:
            scores.put(out)

    def commit(self, slots, counts):
        for slot, count in zip(slots, counts, strict=True):
            saved = self.saved.pop(slot)
            if count < len(saved):
                self.state[slot] = saved[count]


class ScoreTable:
    """Stands in for device memory addressed by the byte offset of a row."""

    def __init__(self, rows, offset=0):
        self.rows, self.offset = rows, offset

    def __add__(self, size):
        return ScoreTable(self.rows, self.offset + size)

    def put(self, rows):
        assert self.offset % (VOCAB * 2) == 0
        for i, row in enumerate(rows):
            self.rows[self.offset // (VOCAB * 2) + i] = row


@pytest.mark.parametrize("devices,cuts", [(["a", "b"], [2]), (["a", "b", "a"], [1, 3])])
@pytest.mark.parametrize("accept", [0, 1, 3, 4])
def test_windows_score_like_single_steps_and_rejected_rows_leave_no_trace(devices, cuts, accept):
    """Three sequences with windows of four rows need two passes of at most eight rows."""
    windows = {0: [3, 9, 27, 17], 1: [5, 25, 61, 49], 2: [7, 49, 23, 33]}
    prompts = {slot: [(5 * slot + i) % VOCAB for i in range(6 + slot)] for slot in windows}

    def chain():
        execution, _ = build(cuts, devices)
        for stage in execution.stages:
            stage.kernel.__class__ = VerifyingKernel
            for slot in windows:
                stage.reset(slot)
        for slot, ids in prompts.items():
            for i, token in enumerate(ids):
                execution.bridge.decode_slots([slot], [token], positions=[i], greedy=False)
        return execution

    reference, tested = chain(), chain()
    table = {}
    order = [2, 0, 1]
    tested.bridge.verify_slots(order, [windows[s] for s in order], positions=[len(prompts[s]) for s in order],
                               scores=ScoreTable(table), row_bytes=VOCAB * 2)
    tested.bridge.commit_slots(order, [accept] * 3)
    for i, slot in enumerate(order):
        start = len(prompts[slot])
        for j in range(accept):
            [row] = reference.bridge.decode_slots([slot], [windows[slot][j]], positions=[start + j], greedy=False)
            np.testing.assert_array_equal(table[i * 4 + j], row)
    follow = [[11, 12, 13][slot] for slot in order]             # the next step continues from the accepted prefix
    at = [len(prompts[slot]) + accept for slot in order]
    np.testing.assert_array_equal(tested.bridge.decode_slots(order, follow, positions=at, greedy=False),
                                  reference.bridge.decode_slots(order, follow, positions=at, greedy=False))
    with pytest.raises(ValueError, match="one length"):
        tested.bridge.verify_slots([0, 1], [[1, 2], [3]], positions=at[:2], scores=ScoreTable({}), row_bytes=VOCAB * 2)
    reference.close()
    tested.close()


@pytest.mark.parametrize("devices,cuts", [(["a", "b"], [2]), (["a", "b", "a"], [1, 3])])
@pytest.mark.parametrize("last_holds", [1, 8])
def test_overlapped_rounds_give_the_rows_of_rounds_in_turn(devices, cuts, last_holds):
    """Two groups of sequences: a round of one is committed and followed while the other's is on its way."""
    prompts = {slot: [(5 * slot + i) % VOCAB for i in range(5 + slot)] for slot in range(4)}
    cohorts, accepted = [[0, 1], [2, 3]], [2, 4, 0, 3, 1, 4]

    def run(overlapped):
        execution, _ = build(cuts, devices)
        bridge, rows, inflight = execution.bridge, [], []
        for index, stage in enumerate(execution.stages):
            stage.kernel.__class__ = VerifyingKernel
            stage.kernel.open_rounds = last_holds if index == len(devices) - 1 else 8
            for slot in prompts:
                stage.reset(slot)
        at = {slot: len(ids) for slot, ids in prompts.items()}
        for slot, ids in prompts.items():
            for i, token in enumerate(ids):
                bridge.decode_slots([slot], [token], positions=[i], greedy=False)
        assert bridge.overlaps_rounds

        def begin(number):
            slots, table = cohorts[number % 2], {}
            windows = [[(7 * number + 3 * slot + j) % VOCAB for j in range(4)] for slot in slots]
            ask = bridge.verify_async if overlapped else bridge.verify_slots
            futures = ask(slots, windows, positions=[at[slot] for slot in slots], scores=ScoreTable(table),
                          row_bytes=VOCAB * 2)
            inflight.append((slots, table, futures or (), accepted[number]))

        def finish():
            slots, table, futures, count = inflight.pop(0)
            for future in futures:
                future.result(timeout=10)
            rows.extend(table[i] for i in range(8))
            (bridge.commit_async if overlapped else bridge.commit_slots)(slots, [count] * 2)
            for slot in slots:
                at[slot] += count

        if overlapped:
            begin(0)
            begin(1)
            for number in range(2, 6):
                finish()
                begin(number)
            finish()
            finish()
            bridge.finish_rounds()
        else:
            for number in range(6):
                begin(number)
                finish()
        rows += bridge.decode_slots(list(prompts), [1, 2, 3, 4], positions=[at[s] for s in prompts], greedy=False)
        execution.close()
        return rows

    np.testing.assert_array_equal(run(True), run(False))


def rounds_of_two():
    """A chain of two stages whose last one holds a single round, and how to ask it for a round of one sequence."""
    execution, _ = build([2], ["a", "b"])
    for stage in execution.stages:
        stage.kernel.__class__ = VerifyingKernel
        for slot in range(2):
            stage.reset(slot)
    execution.stages[0].kernel.open_rounds = 8
    return execution, execution.bridge, lambda slot: execution.bridge.verify_async(
        [slot], [[1, 2]], positions=[0], scores=ScoreTable({}), row_bytes=VOCAB * 2)


def test_a_failed_round_releases_the_one_that_waits_for_its_commit():
    execution, bridge, ask = rounds_of_two()
    [first], [second] = ask(0), ask(1)
    first.result(timeout=10)
    assert not second.done()                                    # the last stage holds one round
    bridge.abandon_rounds()
    with pytest.raises(RuntimeError, match="earlier overlapped round failed"):
        second.result(timeout=10)
    bridge.finish_rounds()
    execution.close()


def test_nothing_runs_on_a_stage_whose_queued_commit_failed():
    execution, bridge, ask = rounds_of_two()
    [first] = ask(0)
    first.result(timeout=10)
    execution.stages[0].kernel.commit = lambda slots, counts: 1 / 0
    bridge.commit_async([0], [1])
    [second] = ask(0)
    with pytest.raises(ZeroDivisionError):
        second.result(timeout=10)
    with pytest.raises(ZeroDivisionError):
        bridge.finish_rounds()
    execution.close()


def test_an_earlier_stage_that_holds_one_round_rules_out_overlap():
    execution, bridge, ask = rounds_of_two()
    execution.stages[0].kernel.open_rounds = 1
    assert not bridge.overlaps_rounds
    with pytest.raises(ValueError, match="overlapped"):
        ask(0)
    execution.close()


def test_staged_verification_moves_every_position_only_on_commit():
    from contextlib import nullcontext
    from shifter.recipes.staged_speculation import StagedVerification

    calls = []
    bridge = SimpleNamespace(verify_slots=lambda slots, windows, **k: calls.append(("verify", slots, windows, k["positions"])),
                             commit_slots=lambda slots, counts: calls.append(("commit", slots, counts)))
    drafter = SimpleNamespace(commit=lambda slot, tokens: calls.append(("draft", slot, tokens)))
    execution = SimpleNamespace(bridge=bridge, _positions=[10, 20], _run_stages=nullcontext, _failed=False, vocabulary=VOCAB)
    target = StagedVerification(execution, drafter)
    target.verify_batch([1, 0], [[1, 2, 3], [4, 5, 6]], 0)
    assert execution._positions == [10, 20]
    with pytest.raises(RuntimeError, match="still active"):
        target.verify_batch([0], [[1, 2, 3]], 0)
    target.commit_batch([1], [2])
    target.abort(0)
    assert execution._positions == [10, 22] and not target.windows
    assert calls == [("verify", [1, 0], [[1, 2, 3], [4, 5, 6]], [20, 10]), ("commit", [1], [2]), ("draft", 1, [1, 2]),
                     ("commit", [0], [0]), ("draft", 0, [])]
    with pytest.raises(ValueError, match="windows"):
        target.verify_batch([0, 0], [[1], [2]], 0)
