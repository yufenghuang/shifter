"""An ordered chain of layer stages on any devices, with checked boundaries.

Stages cover the layers in order without gaps. A device may own several of them (A -> B -> A);
each boundary has its own handoff ring, so the schedule never depends on which devices repeat.
:class:`ChainBridge` drives the chain as a ``StagedExecution`` transport, which keeps sequence
positions, leases and failure state. Stage kernels are the recipe's.

This is the only production path between stages. The host waits for each GPU's own completion, and no GPU
ever waits for another one.
"""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from threading import Condition, Lock, RLock
from time import perf_counter

import numpy as np

from shifter.runtime.cleanup import attempt, raise_first

from shifter.runtime.transfer import TransferError

from .stages import StagePlacement


@dataclass(frozen=True)
class RowFormat:
    name: str               # the numeric layout both sides must agree on
    row_bytes: int


@dataclass(frozen=True)
class StageSpec:
    device: str             # physical device key
    first_layer: int
    stop_layer: int


def check_schedule(specs, layers):
    """Contiguous, non-empty ranges covering every layer exactly once."""
    expected = 0
    for spec in specs:
        if spec.first_layer != expected or spec.stop_layer <= spec.first_layer:
            raise ValueError(f"stage on {spec.device} covers {spec.first_layer}:{spec.stop_layer}; "
                             f"the next layer is {expected}")
        expected = spec.stop_layer
    if expected != layers:
        raise ValueError(f"the stages cover {expected} of {layers} layers")


class Edge:
    """One boundary: rows leave ``producer``'s buffer and arrive in ``consumer``'s, in order."""

    def __init__(self, handoff, row_format, send_buffer, receive_buffer):
        self.handoff, self.format = handoff, row_format
        self.send_buffer, self.receive_buffer = send_buffer, receive_buffer
        self._sent: deque = deque()
        self._last = 0              # producer ticket of the last download from send_buffer
        self.payloads = self.bytes = 0
        self.seconds = 0.0          # host time spent in copies and waits for them

    def ready(self):
        """Wait until the last payload has left ``send_buffer``, so the producer may overwrite it."""
        self.handoff.producer.wait(self._last, self.handoff.timeout)

    def send(self, rows, start=0, size=None):
        """``start`` is the position of the first row; the consumer must ask for the same rows. ``size`` is for
        producers whose payload can be smaller than the format's full rows."""
        began = perf_counter()
        size = rows * self.format.row_bytes if size is None else size
        sequence = self.handoff.send(self.send_buffer, 0, size)
        self._last = self.handoff.producer.submitted
        self._sent.append((sequence, rows, start))
        self.payloads += 1
        self.bytes += size
        self.seconds += perf_counter() - began

    def receive(self, rows, start=0):
        """Put the next payload into ``receive_buffer``. Anything but exactly these rows is an error."""
        began = perf_counter()
        if not self._sent:
            raise TransferError("the previous stage has not sent these rows")
        sequence, sent, position = self._sent.popleft()
        if (sent, position) != (rows, start):
            raise TransferError(f"expected {rows} rows from position {start}, got {sent} from {position}")
        ticket = self.handoff.receive(sequence, self.receive_buffer, 0)
        if not self.handoff.consumer.lends:
            self.handoff.consumer.wait(ticket, self.handoff.timeout)
        self.seconds += perf_counter() - began


    def release(self):
        """The consumer is done with ``receive_buffer``; until then a lent slot counts as being read."""
        if self.handoff.consumer.lends:
            self.handoff.consumer.release()


class CardClocks:
    """What the stages of one card tell its engine's clock keeper: it keeps the card awake only while none of them works.
    ``keeper`` has ``work()``, in front of the card's next work, and ``wait()``, behind its last."""

    def __init__(self, keeper):
        self._keeper, self._lock, self._working = keeper, Lock(), 0

    @contextmanager
    def working(self):
        with self._lock:
            self._working += 1
            if self._working == 1:
                self._keeper.work()
        try:
            yield
        finally:
            with self._lock:
                self._working -= 1
                if not self._working:
                    self._keeper.wait()


class ChainStage:
    """One stage of a chain. ``kernel.run(slot, ids, position, incoming, outgoing, rows)`` computes
    ``len(ids)`` rows from the incoming device buffer into the outgoing one and returns the scores
    of ``rows`` on the last stage. ``kernel.reset(slot)`` clears that sequence's layer state. A last kernel
    may have ``greedy(slot, token, position, incoming)``, which returns the best token of one row.
    ``kernel.prepare(run)``, if there is one, is called when a greedy step is done on the stage: the kernel may
    ``run`` a function on the stage's thread that readies its next step while the other GPUs compute. It must
    wait for that itself, and drop what it prepared when something else is asked of it.
    ``kernel.close()``, if there is one, drops the device buffers the kernel owns.
    A kernel with ``packed_rows`` advances up to that many sequences by one token each in
    ``kernel.run_packed(slots, ids, positions, incoming, outgoing, greedy)``; on the last stage it returns one best
    token or one score row per sequence.
    A kernel with ``verify_rows`` runs equal windows of several sequences, up to that many rows in all, in
    ``kernel.verify(slots, windows, positions, incoming, outgoing, scores)`` and keeps what it needs to undo them. The
    last stage leaves the scores of every row at ``scores``. ``verify_window``, if larger, is the widest window of a single
    sequence in a pass of its own. ``kernel.commit(slots, counts)`` then keeps the first
    ``counts[i]`` rows of each window and takes the others back. A kernel with ``takes_trees`` also has ``tree_side_depth``
    (`proposals.tree_side_depth`): its ``verify`` and ``verify_greedy`` take ``trees=``, the parents of each window's rows
    (`proposals.Window`, () for a line), and its ``commit`` takes ``paths=``, the rows that stay of each, or None. ``kernel.open_rounds`` (1 if absent) says how many
    rounds of different sequences it can hold between ``verify`` and ``commit``.
    ``lock`` is held while the kernel works on windows; whoever else uses its device or program then takes it too.
    ``clocks``, the :class:`CardClocks` that the stages of a card share, if its engine offers a clock keeper."""

    def __init__(self, spec, kernel, input_format, output_format, endpoint, clocks=None):
        self.clocks = clocks
        self.spec, self.kernel, self.endpoint = spec, kernel, endpoint
        self.input, self.output = input_format, output_format
        self.lock, self.commit_error = RLock(), None    # what a queued commit of overlapped rounds raised
        self.copies_windows = getattr(kernel, "copies_windows", False)
        self.window_done = None                         # see FeatureCollector
        self.diagnostics = getattr(kernel, "diagnostics", None)
        self.placement = StagePlacement(endpoint.api, spec.device, spec.first_layer, spec.stop_layer, 0, 0)

    def _working(self):
        """Around everything the kernel runs for a step."""
        return nullcontext() if self.clocks is None else self.clocks.working()

    def reset(self, slot=0):
        self.kernel.reset(slot)

    def attach_media(self, slot, media):
        self.kernel.attach_media(slot, media)

    def prefill(self, ids, start, outputs, incoming, outgoing, slot=0, before_send=None):
        if incoming is not None:
            incoming.receive(len(ids), start)
        if outgoing is not None:
            outgoing.ready()
        try:
            with self._working():
                scores = self.kernel.run(slot, ids, start,
                                         None if incoming is None else incoming.receive_buffer,
                                         None if outgoing is None else outgoing.send_buffer, outputs)
        finally:
            if incoming is not None:
                incoming.release()
        if outgoing is not None:
            if before_send is not None:
                before_send()
            payload = getattr(self.kernel, "payload_bytes", None)
            outgoing.send(len(ids), start, payload(len(ids)) if payload else None)
        return scores

    def packed(self, slots, ids, positions, incoming, outgoing, greedy, before_send=None):
        """One token for each of several sequences."""
        return self._sequences(self.kernel.run_packed, slots, ids, positions, 1, incoming, outgoing, greedy, before_send)

    def verify(self, slots, windows, positions, incoming, outgoing, scores, before_send=None, greedy=False, trees=None):
        """One window of equal length for each of several sequences. ``greedy``: the last stage writes the best token of every row
        (int32) in place of its scores, with ``verify_greedy`` of its kernel."""
        run = self.kernel.verify_greedy if greedy and outgoing is None else self.kernel.verify
        if trees and any(trees):
            run = partial(run, trees=trees)
        result = self._sequences(run, slots, windows, positions, len(windows[0]), incoming, outgoing, scores,
                                 before_send)
        if self.window_done is not None:        # the next stage has its rows already
            self.window_done(slots, positions, len(windows[0]))
        return result

    def _sequences(self, run, slots, work, positions, width, incoming, outgoing, argument, before_send):
        """The rows of a boundary are identified by sequence and first position."""
        rows, count = (width, *zip(slots, positions)), len(slots) * width
        if incoming is not None:
            incoming.receive(count, rows)
        if outgoing is not None:
            outgoing.ready()
        try:
            with self.lock, self._working():
                result = run(slots, work, positions, None if incoming is None else incoming.receive_buffer,
                             None if outgoing is None else outgoing.send_buffer, argument)
        finally:
            if incoming is not None:
                incoming.release()
        if outgoing is not None:
            if before_send is not None:
                before_send()
            payload = getattr(self.kernel, "payload_bytes", None)
            outgoing.send(count, rows, payload(count) if payload else None)
        return result

    def greedy(self, token, position, incoming, slot=0):
        incoming.receive(1, position)
        try:
            with self._working():
                return int(self.kernel.greedy(slot, token, position, incoming.receive_buffer))
        finally:
            incoming.release()

    def commit(self, slots, counts, paths=None):
        with self.lock, self._working():
            self.kernel.commit(slots, counts, **({"paths": paths} if paths else {}))

    def commit_queued(self, slots, counts, paths=None):
        try:
            self.commit(slots, counts, paths)
        except BaseException as error:
            self.commit_error = error
            raise

    def capture_features(self, *args):
        return self.kernel.capture_features(*args)

    def read_features(self, *args):
        with self.lock:
            self.kernel.read_features(*args)

    def memory_statistics(self):
        statistics = getattr(self.kernel, "memory_statistics", None)
        return statistics() if statistics else {}


class ChainBridge:
    defers_prefill = runs_prefill = True

    def __init__(self, stages, layers, *, max_rows, handoff, account_for=None, head_ranges=None, head=None):
        """``handoff(producer, consumer, slot_bytes)`` makes a handoff ring; ``account_for(device)``
        gives the memory account for that device's boundary buffers. ``head_ranges`` are the vocabulary rows each stage
        was asked to score, ``(stage, first, stop)``, and ``head`` the :class:`~shifter.recipes.head.DistributedHead` that
        does so, one participant per range."""
        self.stages = tuple(stages)
        self.transport = {"name": "generic", "rows": "host memory"}
        self.head_ranges, self._head = head_ranges, head
        self.scored = Counter()         # rows for which the last stage scored the whole vocabulary, by kind of step
        self._workers: list = []
        self._running: list = []       # per stage: its last tasks, as many as the ring before it has slots
        self._results: deque = deque() # chunks whose scores are not collected yet
        self._commits: deque = deque(maxlen=len(self.stages))   # queued on the stages before the last
        self._gate, self._round_open, self._abandoned = Condition(), False, False
        check_schedule([stage.spec for stage in self.stages], layers)
        for left, right in zip(self.stages, self.stages[1:]):
            if left.output != right.input:
                raise ValueError(f"stage {left.spec.first_layer}:{left.spec.stop_layer} writes {left.output}, "
                                 f"the next reads {right.input}")
        self.max_rows = max_rows
        self.edges: list = []
        self._buffers: list = []
        try:
            for left, right in zip(self.stages, self.stages[1:]):
                size = max_rows * left.output.row_bytes
                ends = []
                for stage in (left, right):
                    account = account_for(stage.spec.device) if account_for else None
                    ends.append(stage.endpoint.alloc(size, account))
                    self._buffers.append(ends[-1])
                self.edges.append(Edge(handoff(left.endpoint, right.endpoint, size), left.output, *ends))
            self._running = [deque(maxlen=slots) for slots in (1, *(edge.handoff.slots for edge in self.edges))]
            self._workers = [ThreadPoolExecutor(1, thread_name_prefix=f"stage{i}") for i in range(len(self.stages))]
        except BaseException:
            self.close()
            raise

    def prefill_edge(self, index):
        return self.edges[index]

    def begin_prefill(self, pipelined=False):
        if not pipelined:
            self.drain()

    def _check_rows(self, ids):
        if len(ids) > self.max_rows:
            raise ValueError(f"a stage step has at most {self.max_rows} rows")

    def _run(self, slot, ids, start, outputs):
        self._check_rows(ids)
        scores = None
        for index, stage in enumerate(self.stages):
            scores = stage.prefill(ids, start, outputs,
                                   self.edges[index - 1] if index else None,
                                   self.edges[index] if index < len(self.edges) else None, slot=slot)
        return scores

    def _submit(self, run):
        """Start one piece of work, ``run(stage, incoming, outgoing, before_send)``, on every stage. A stage has one
        thread, so it takes the work in order; it starts when the stage before it is done, and sends its rows when
        the ring to the next stage has room."""
        previous = None
        for index, (stage, worker) in enumerate(zip(self.stages, self._workers)):
            last = index == len(self.edges)
            following = None if last else self._running[index + 1]
            reader = following[0] if following is not None and len(following) == following.maxlen else None

            def task(index=index, stage=stage, previous=previous, reader=reader, last=last):
                if previous is not None:
                    previous.result()
                return run(stage, self.edges[index - 1] if index else None, None if last else self.edges[index],
                           reader and reader.result)
            previous = worker.submit(task)
            self._running[index].append(previous)
        self._results.append(previous)

    def _collect(self, keep=0):
        scores = []
        while len(self._results) > keep:
            scores.append(self._results.popleft().result())
        return [rows for rows in scores if rows is not None and len(rows)]

    def _settle(self):
        """After an error: nothing may still run when the caller releases or resets the stages."""
        wait([task for tasks in self._running for task in tasks])
        self._results.clear()

    def prefill_chunks(self, chunks, defer=False, slot=0):
        """Run the chunks overlapped, every stage on its own. With ``defer`` (nothing is scored) the last ones may
        still run on return; the next call continues behind them and every other entry point waits for them."""
        chunks = list(chunks)
        scores = []
        try:
            for ids, start, outputs in chunks:
                self._check_rows(ids)
                self._submit(lambda stage, incoming, outgoing, before_send, ids=ids, start=start, outputs=outputs:
                             stage.prefill(ids, start, outputs, incoming, outgoing, slot, before_send))
                scores += self._collect(keep=2 * len(self.stages))
            scores += self._collect(keep=len(self.edges) if defer else 0)
        except BaseException:
            self._settle()
            raise
        return np.concatenate(scores) if scores else np.empty((0, 0), np.float32)

    def prefill_slot(self, slot, ids, start, outputs):
        """One prompt chunk of one sequence, at most ``max_rows`` rows."""
        self._join()
        return self._run(slot, ids, start, outputs)

    def decode_slots(self, slots, ids, *, positions, greedy):
        """One token per sequence, as many at a time as every stage can pack. Groups overlap between the stages."""
        self._join()
        width = self._limit("packed_rows")
        self.scored["batched steps"] += len(ids)
        return self._overlap([
            lambda stage, incoming, outgoing, before_send=None, i=i: stage.packed(
                slots[i:i + width], ids[i:i + width], positions[i:i + width], incoming, outgoing, greedy, before_send)
            for i in range(0, len(ids), width)])

    def _limit(self, name):
        rows = min(getattr(stage.kernel, name, 0) for stage in self.stages)
        if rows < 1:
            raise NotImplementedError(f"a stage of this chain has no {name}")
        return rows

    def _overlap(self, groups):
        """Run the groups on every stage and return the last stage's rows. One group needs no other thread."""
        if len(groups) == 1:
            for index, stage in enumerate(self.stages):
                rows = groups[0](stage, self.edges[index - 1] if index else None,
                                 self.edges[index] if index < len(self.edges) else None)
            return list(rows or ())
        results = []
        try:
            for group in groups:
                self._submit(group)
                results += self._collect(keep=2 * len(self.stages))
            results += self._collect()
        except BaseException:
            self._settle()
            raise
        return [row for rows in results for row in rows]

    @property
    def verifies_greedy(self):
        """Whether the last stage can pick the best token of every row itself."""
        return callable(getattr(self.stages[-1].kernel, "verify_greedy", None))

    @property
    def takes_trees(self):
        """Whether every stage verifies windows that are draft trees."""
        return all(getattr(stage.kernel, "takes_trees", False) for stage in self.stages)

    @property
    def tree_rows(self):
        """Rows of the widest tree that every stage verifies; 0: no stage names a limit."""
        return min((rows for stage in self.stages if (rows := getattr(stage.kernel, "tree_rows", 0))), default=0)

    def tree_refusal(self):
        """The stages that verify lines only, or ""."""
        why = lambda kernel: f": {kernel.tree_refusal()}" if hasattr(kernel, "tree_refusal") else ""
        return ", ".join(f"layers {stage.placement.first_layer}-{stage.placement.stop_layer - 1} ({stage.placement.backend}{why(stage.kernel)})" for stage in self.stages
                         if not getattr(stage.kernel, "takes_trees", False))

    def tree_side_depth(self, start, rows, longest):
        """What every stage allows (`proposals.tree_side_depth`)."""
        depths = [stage.kernel.tree_side_depth(start, rows, longest) for stage in self.stages]
        return min((depth for depth in depths if depth >= 0), default=-1)

    def verify_slots(self, slots, windows, *, positions, scores, row_bytes, greedy=False, trees=None):
        """Run one window per sequence, all of the same length. The last stage writes the scores of row ``i`` at
        ``scores + i * row_bytes``, or with ``greedy`` its best token. Nothing is final before ``commit_slots``."""
        self._join()
        width = len(windows[0])
        count = self._windows_per_pass(width)
        if count < 1 or any(len(window) != width for window in windows):
            raise ValueError("the windows must have one length that every stage can run")
        self.scored["verification"] += width * len(windows)
        self._overlap(self._windows(slots, windows, positions, scores, row_bytes, width, count, greedy, trees))

    def _windows_per_pass(self, width):
        """Sequences whose windows share a pass; 0 if a stage cannot run windows of this width."""
        count = self._limit("verify_rows") // width
        return count or int(all(width <= getattr(stage.kernel, "verify_window", 0) for stage in self.stages))

    @staticmethod
    def _windows(slots, windows, positions, scores, row_bytes, width, count, greedy=False, trees=None):
        return [lambda stage, incoming, outgoing, before_send=None, i=i: stage.verify(
                    slots[i:i + count], windows[i:i + count], positions[i:i + count], incoming, outgoing,
                    scores + i * width * row_bytes, before_send, greedy, trees and trees[i:i + count])
                for i in range(0, len(slots), count)]

    def commit_slots(self, slots, counts, paths=None):
        """Keep the first ``counts[i]`` rows of the last window of each sequence on every stage, or those of ``paths[i]``."""
        self._join()
        for stage in self.stages:
            stage.commit(slots, counts, paths)

    # ---- overlapped rounds ----
    # Rounds of different sequences follow each other through the stages. A round's commit takes its place in the queue
    # of every stage but the last, so a stage runs it before the next round of those sequences. The last stage commits
    # at once, because the caller drafts from it. If its kernel holds one round only, the next one waits there for that
    # commit. An earlier stage cannot wait like this: the commit would be queued behind the round that waits for it.

    @property
    def overlaps_rounds(self):
        return len(self.stages) > 1 and all(getattr(stage.kernel, "open_rounds", 1) > 1 for stage in self.stages[:-1])

    def verify_async(self, slots, windows, *, positions, scores, row_bytes, trees=None):
        """`verify_slots` for a round that may overlap others. Returns the futures of its groups on the last stage."""
        width = len(windows[0])
        count = self._windows_per_pass(width)
        if not self.overlaps_rounds or count < 1 or any(len(window) != width for window in windows):
            raise ValueError("the windows must have one length that every stage can run overlapped")
        waits = getattr(self.stages[-1].kernel, "open_rounds", 1) == 1
        self.scored["verification"] += width * len(windows)
        futures = []
        for i, group in enumerate(self._windows(slots, windows, positions, scores, row_bytes, width, count, trees=trees)):
            def run(stage, incoming, outgoing, before_send, group=group, opens=waits and i == 0):
                if stage.commit_error is not None:
                    raise stage.commit_error
                if opens and outgoing is None:
                    self._open_round()
                return group(stage, incoming, outgoing, before_send)
            self._submit(run)
            futures.append(self._results.pop())
        return futures

    def _open_round(self):
        with self._gate:
            self._gate.wait_for(lambda: self._abandoned or not self._round_open)
            if self._abandoned:
                raise RuntimeError("an earlier overlapped round failed")
            self._round_open = True

    def commit_async(self, slots, counts, paths=None):
        """The last stage has committed on return. The futures are the commits of the others: until they are done,
        nothing that depends on the round may be reported."""
        queued = [worker.submit(stage.commit_queued, slots, counts, paths)
                  for stage, worker in zip(self.stages[:-1], self._workers)]
        self._commits += queued
        self.stages[-1].commit(slots, counts, paths)
        with self._gate:
            self._round_open = False
            self._gate.notify_all()
        return queued

    def abandon_rounds(self):
        """A round failed and will not be committed: let the ones that wait for it fail too."""
        with self._gate:
            self._abandoned = True
            self._gate.notify_all()

    def finish_rounds(self):
        """Wait for everything the rounds queued. Their commits must have been given, or the rounds abandoned."""
        try:
            wait([*self._commits, *(task for tasks in self._running for task in tasks)])
            for stage in self.stages:
                if stage.commit_error is not None:
                    raise stage.commit_error
        finally:
            self._commits.clear()
            self._round_open = self._abandoned = False

    def finish_prefill(self):
        """Wait for the prompt chunks that `prefill_chunks` left running. Rounds under way are not waited for."""
        self._join()

    def _join(self):
        try:
            self._collect()
        except BaseException:
            self._settle()
            raise

    def _prepare(self, index):
        prepare = getattr(self.stages[index].kernel, "prepare", None)
        if prepare is not None:
            prepare(self._workers[index].submit)

    def decode(self, token, position, *, greedy, scored):
        self._join()
        last = self.stages[-1]
        if self._splits_step(greedy) and scored:
            for index, stage in enumerate(self.stages[:-1]):
                stage.prefill([token], position, [], self.edges[index - 1] if index else None, self.edges[index])
                self._prepare(index)
            token = last.greedy(token, position, self.edges[-1])
            self.scored["greedy steps"] += self._head is None
            self._prepare(len(self.edges))
            return token
        scores = self._run(0, [token], position, [0] if scored else [])
        if not scored:
            return None
        self.scored["greedy steps" if greedy else "sampled steps"] += 1
        return int(np.argmax(scores[0])) if greedy else scores

    def _splits_step(self, greedy):
        return greedy and bool(self.edges) and hasattr(self.stages[-1].kernel, "greedy")

    def head_placement(self, batched):
        """Which stages score which vocabulary rows: as asked, in each kind of step this execution runs, and so far.
        ``batched``: every step may hold several sequences. Only a greedy step of a single sequence uses a split; the
        last stage scores the whole vocabulary for all others. That changes where the work is done, never the answer."""
        last = len(self.stages) - 1
        whole = "whole vocabulary on the last stage"
        ranges = self.head_ranges or [(last, 0, None)]
        asked = whole if [stage for stage, *_ in ranges] == [last] else [
            {"stage": stage, "rows": [first, stop]} for stage, first, stop in ranges]
        kinds = ["prompts", "batched steps", "verification"] if batched else ["prompts", "greedy steps", "sampled steps"]
        used = {kind: asked if kind == "greedy steps" and self._splits_step(True) else whole for kind in kinds}
        placement = {"requested": asked, "effective": used, "rows_scored": dict(self.scored)}
        if self._head is not None:
            placement["rows_scored"]["split"] = [
                {"stage": stage, "steps": count} for (stage, *_), count in zip(ranges, self._head.scored)]
        if asked is not whole and asked not in used.values():
            placement["unused"] = "the split applies to greedy steps of a model prepared for one sequence without speculation"
        return placement

    def statistics(self):
        """Per boundary: payloads, bytes and the host seconds spent moving them."""
        return [{"payloads": edge.payloads, "bytes": edge.bytes, "seconds": edge.seconds} for edge in self.edges]

    def drain(self):
        self._join()
        for stage in self.stages:
            stage.endpoint.drain()

    def close(self):
        """Release everything. An edge whose copies cannot be shown to have ended keeps its buffers; everything else is
        released all the same, and calling this again retries what is left."""
        while self._workers:
            self._workers.pop().shutdown(wait=True)
        errors = []
        for stage in self.stages:           # an error's traceback may keep the kernels alive, but not their buffers
            release = getattr(stage.kernel, "close", None)
            if release is not None:
                attempt(errors, release)
        for edge in reversed(list(self.edges)):
            if attempt(errors, edge.handoff.close):
                self.edges.remove(edge)
        in_use = {id(buffer) for edge in self.edges for buffer in (edge.send_buffer, edge.receive_buffer)}
        for buffer in reversed(list(self._buffers)):
            if id(buffer) not in in_use and attempt(errors, buffer.free):
                self._buffers.remove(buffer)
        raise_first(errors)
