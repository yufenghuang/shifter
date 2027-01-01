"""Layer topology and sequence execution shared by staged recipes."""

from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
from time import perf_counter
from typing import Any, Protocol

import numpy as np

from shifter.runtime.cleanup import attempt, raise_first

from .contracts import StepResult
from .kernel_report import KernelReport, by_device

_ROW_ZERO = np.array([0], dtype=np.int32)


@dataclass(frozen=True)
class StagePlacement:
    backend: str
    device_uuid: str
    first_layer: int
    stop_layer: int
    device_bytes: int
    host_bytes: int


def _stage_keys(placements):
    """The device UUID, qualified by the first layer when a device owns several stages."""
    devices = [placement.device_uuid for placement in placements]
    return [device if devices.count(device) == 1 else f"{device}:{placement.first_layer}"
            for device, placement in zip(devices, placements)]


class PreparedStage(Protocol):
    """``diagnostics``, if a stage has it, is what its engine tells kernel_report.py about its kernels."""

    placement: StagePlacement

    def reset(self, slot: int = 0) -> None: ...
    def prefill(self, ids, start, outputs, incoming, outgoing) -> Any: ...
    def decode(self, token, position, *, incoming=None, submit_next=None, scored=True, defer_wait=False) -> Any: ...
    def memory_statistics(self) -> dict: ...


class StageBridge(Protocol):
    """A prepared transport. Row handles are private to the compatible stages.

    ``transport`` reports it to users. ``head_placement`` tells which stages score which vocabulary rows.
    """

    def begin_prefill(self) -> None: ...
    def prefill_edge(self, index: int) -> Any: ...
    def prefill_chunks(self, chunks) -> Any: ...
    def decode(self, token: int, position: int, *, greedy: bool, scored: bool) -> Any: ...
    def drain(self) -> None: ...


class PackedStageBridge(StageBridge, Protocol):
    """A transport that can select a prefill slot and batch independent decode rows. ``decode_slots`` takes one row
    per sequence: its token and its position."""

    def prefill_slot(self, slot: int, ids, start: int, outputs) -> Any: ...
    def decode_slots(self, slots, ids, *, positions, greedy: bool) -> Any: ...


class StagedExecution:
    """One ordinary sequence with a shared frontier and backend-local layer state."""

    kv_cache_dtype = "int8-protected"       # a recipe whose stages keep another format says so

    def __init__(self, stages, bridge, processor, *, context_size, batch_size, vocabulary,
                 min_prefill, close, expert_store=None, expert_store_placements=None, prefill_width=None,
                 edge_width=None, kv_cache_dtype=None):
        if kv_cache_dtype is not None:
            self.kv_cache_dtype = kv_cache_dtype
        self.stages: tuple[PreparedStage, ...] = tuple(stages)
        self.expert_store = expert_store
        if expert_store_placements is None:
            expert_store_placements = (stage.placement for stage in self.stages) if expert_store is not None else ()
        self.expert_store_placements = tuple(expert_store_placements)
        self.bridge: StageBridge = bridge
        self.context_size = context_size
        self.batch_size = batch_size
        self.vocabulary = vocabulary
        self.min_prefill = min_prefill
        self.prefill_width = batch_size if prefill_width is None else prefill_width
        # The first and the last batch of a prompt run narrower chunks: the pipeline fills and drains faster, while
        # the batches between keep the full width (fewer, better amortised chunks per stage).
        self.edge_width = edge_width
        self.resources = self
        self._kernels = tuple(KernelReport(getattr(stage, "diagnostics", None), getattr(stage, "placement", None))
                              for stage in self.stages)
        self._processor = processor
        self._close = close
        self._lock = RLock()
        self._leased = False
        self._frontier = 0
        self._begun = 0         # steps that reached a stage
        self._failed = False
        self._failure = None    # the error that failed the first step; later steps report it as their cause

    def tokenize(self, text):
        return self._processor.encode(text)

    def detokenize(self, ids):
        return self._processor.decode(ids)

    def encode_chat(self, messages, options):
        return self._processor.encode("", messages=messages, options=options)

    def is_eos(self, token):
        return self._processor.is_eos(token)

    def capabilities(self, mode):
        if mode != "default":
            raise ValueError("unknown staged mode")
        return {"state_format": "layer-stages", "kv_cache_dtype": self.kv_cache_dtype,
                "capacity": 1, "max_batch_size": self.batch_size,
                "output_capacity": self.batch_size, "vocabulary": self.vocabulary}

    def memory_statistics(self):
        with self._lock:
            stats = {key: stage.memory_statistics()
                     for key, stage in zip(_stage_keys([s.placement for s in self.stages]), self.stages)}
            if self.expert_store is not None:
                stats["shared_expert_store"] = {
                    "backing_bytes": self.expert_store.bytes,
                    "host_bytes": self.expert_store.host_bytes,
                    "host_limit_bytes": self.expert_store.host_limit,
                    "layer_range_bytes": {key: self.expert_store.layer_range_bytes(placement.first_layer)
                                          for key, placement in zip(_stage_keys(self.expert_store_placements),
                                                                    self.expert_store_placements)},
                }
            return stats

    @property
    def screened_head_state(self):
        """Of the last stage, which scores every verified window; only single steps use a head divided among cards (target_head.py)."""
        return getattr(getattr(self.stages[-1], "diagnostics", None), "screened_head_state", None)

    def kernel_paths(self):
        """The kernels each stage chose, for the placement record."""
        return {key: paths for key, report in zip(_stage_keys([r.placement for r in self._kernels]), self._kernels)
                if (paths := report.selected())}

    def kernel_report(self):
        """kernel_report.py for every physical GPU. Takes no lock: a step may be running."""
        return by_device(self._kernels)

    def component_bindings(self):
        """The stages and how rows and the LM head move between them (a bridge's ``transport``)."""
        placed = getattr(self.bridge, "head_placement", None)
        return {"stages": [vars(stage.placement) for stage in self.stages],
                "transport": {**getattr(self.bridge, "transport", {}),
                              **({"lm_head": placed(isinstance(self, PackedStagedExecution))} if placed else {})}}

    def reserve(self, count):
        if type(count) is not int or count < 0:
            raise ValueError("invalid staged sequence lease count")
        with self._lock:
            if count != 1 or self._leased:
                return []
            for stage in self.stages:
                stage.reset()
            self._frontier = 0
            self._leased = True
            return [0]

    def release(self, slots):
        with self._lock:
            slots = tuple(slots)
            if not slots:
                return
            if slots != (0,) or not self._leased:
                raise ValueError("invalid staged sequence lease")
            self.bridge.drain()
            self._leased = False

    def _holds(self, slot):
        return slot == 0 and self._leased

    def attach_media(self, slot, media):
        """The images of a leased sequence's prompt (processing.media): every stage reads the positions, the first the rows."""
        with self._lock:
            if not self._holds(slot):
                raise ValueError("invalid staged sequence lease")
            with self._run_stages():
                self.bridge.drain()             # a stage may still work on another sequence's chunk
                for stage in self.stages:
                    stage.attach_media(slot, media)

    def loan_caches(self):
        """[(device UUID, borrower or None, why not)] of every stage, for memory that something else leaves unused."""
        from .types.memory.cache_arbitration import NATIVE, CacheLoans

        found = []
        for stage in self.stages:
            arbitration = getattr(stage, "arbitration", None)
            borrower = CacheLoans(lambda own=arbitration: own, self._between_steps) if arbitration is not None else None
            reason = "" if borrower else getattr(stage, "no_loans", NATIVE)
            found.append((stage.placement.device_uuid, borrower, reason))
        return found

    @contextmanager
    def _between_steps(self):
        with self._lock, self._run_stages():
            self.bridge.drain()             # a stage may still work on a prompt's last chunk
            yield

    def frontiers(self):
        with self._lock:
            return [self._frontier if self._leased else 0]

    def statistics(self):
        with self._lock:
            return {"capacity": 1, "leased": int(self._leased)}

    def work_mark(self):
        """Changes as soon as a step reaches the first stage, whatever a later one says to it."""
        return self._begun

    def reclaim_memory(self):
        return any([bool(reclaim()) for stage in self.stages if callable(reclaim := getattr(getattr(stage, "execution", None), "reclaim_memory", None))])

    @contextmanager
    def _run_stages(self):
        if self._failed:
            raise RuntimeError("staged execution failed after starting a step") from self._failure
        self._begun += 1
        try:
            yield
        except BaseException as error:
            if not self._failed:
                self._failure = error
            self._failed = True
            raise

    def _validate(self, mode, start, count):
        if self._failed:
            raise RuntimeError("staged execution failed after starting a step") from self._failure
        if (mode != "default" or not self._leased or start != self._frontier or
                not 0 < count <= self.batch_size or start + count > self.context_size):
            raise ValueError("staged execution must extend its leased sequence within context")

    def execute_token(self, token, *, mode):
        with self._lock:
            self._validate(mode, token.position, 1)
            if token.sequence != 0 or not 0 <= token.token < self.vocabulary:
                raise ValueError("invalid staged decode token")
            began = perf_counter()
            greedy = token.request_argmax and not token.return_scores
            with self._run_stages():
                result = self.bridge.decode(token.token, token.position, greedy=greedy, scored=True)
            self._frontier += 1
            elapsed = perf_counter() - began
            return StepResult(_ROW_ZERO, None, elapsed,
                              None if greedy else result, greedy_tokens=(int(result),) if greedy else None)

    def _prefill(self, ids, start, selected):
        width = self.edge_width if self.edge_width and (start == 0 or selected.size) else self.prefill_width
        # With an edge width the staging pipeline also carries a batch of exactly one full-width chunk.
        # A bridge that runs the stages itself (``runs_prefill``) takes every batch.
        wavefront = (len(ids) > width or (bool(self.edge_width) and len(ids) == width)
                     or getattr(self.bridge, "runs_prefill", False))
        # A batch that scores nothing may leave its last chunk running on the second stage: the next batch of the
        # prompt then continues the pipeline instead of draining and refilling it.
        pipelined = wavefront and getattr(self.bridge, "defers_prefill", False)
        if pipelined:
            self.bridge.begin_prefill(pipelined=True)
        else:
            self.bridge.begin_prefill()
        if wavefront:
            boundaries = list(range(0, len(ids), width))
            if boundaries[-1] and len(ids) - boundaries[-1] < self.min_prefill:
                boundaries[-1] = len(ids) - self.min_prefill
            boundaries.append(len(ids))
            chunks = [(ids[first:last], start + first,
                       (selected[(selected >= first) & (selected < last)] - first).tolist())
                      for first, last in zip(boundaries, boundaries[1:])]
            if pipelined:
                return self.bridge.prefill_chunks(chunks, defer=not selected.size)
            return self.bridge.prefill_chunks(chunks)
        for index, stage in enumerate(self.stages):
            incoming = self.bridge.prefill_edge(index - 1) if index else None
            outgoing = self.bridge.prefill_edge(index) if index + 1 < len(self.stages) else None
            scores = stage.prefill(ids, start, selected.tolist(), incoming, outgoing)
        return scores

    def execute_batch(self, batch, *, mode):
        with self._lock:
            tokens, positions, slots, outputs = (np.asarray(getattr(batch, name)) for name in
                                                 ("tokens", "positions", "sequences", "outputs"))
            count = tokens.size
            self._validate(mode, self._frontier, count)
            if (any(a.shape != (count,) or a.dtype.kind not in "iub" for a in (tokens, positions, slots, outputs))
                    or np.any(slots != 0) or np.any(tokens < 0) or np.any(tokens >= self.vocabulary)
                    or not np.array_equal(positions, np.arange(self._frontier, self._frontier + count))):
                raise ValueError("invalid staged execution batch")
            if batch.token_mask is not None or batch.sampling is not None:
                raise NotImplementedError("staged execution supplies unfiltered scores")
            began = perf_counter()
            ids = tokens.tolist()
            selected = np.flatnonzero(outputs).astype(np.int32)
            greedy = batch.request_argmax and not batch.return_scores
            start = self._frontier
            scores = None
            winners = None
            with self._run_stages():
                if count >= self.min_prefill:
                    scores = self._prefill(ids, start, selected)
                    if greedy and selected.size:
                        winners = tuple(map(int, np.argmax(scores, axis=1)))
                else:
                    rows = []
                    for index, token in enumerate(ids):
                        scored = bool(outputs[index])
                        result = self.bridge.decode(token, start + index, greedy=greedy, scored=scored)
                        if scored:
                            rows.append(result if greedy else result[0])
                    if rows:
                        if greedy:
                            winners = tuple(map(int, rows))
                        else:
                            scores = np.stack(rows)
            self._frontier += count
            return StepResult(selected, None, perf_counter() - began,
                              scores if selected.size and not greedy else None, greedy_tokens=winners)

    def close(self):
        with self._lock:
            if self._close is None:
                return
            drained, errors = [], []
            attempt(drained, self.bridge.drain)
            if not attempt(errors, self._close):        # what is left still belongs to this execution: close it again
                raise_first(errors + drained)
            self._close = self.expert_store = self.bridge = self._processor = self._failure = None
            self.stages = self._kernels = ()
            if not self._failed:                        # after a failed step the drain only repeats its error
                raise_first(drained)


class PackedStagedExecution(StagedExecution):
    """Independent sequence frontiers sharing the same prepared layer stages."""

    bridge: PackedStageBridge

    def __init__(self, *args, capacity, **kwargs):
        super().__init__(*args, **kwargs)
        # A prompt chunk is one step here. A stage that is short of memory takes a smaller one than its plan asked for, so
        # the scheduler, which reads ``batch_size``, gets what every prepared stage can run.
        self.batch_size = min(self.batch_size, self.prefill_width, getattr(self.bridge, "max_rows", self.batch_size))
        self.capacity = capacity
        self._positions = [0] * capacity
        self._slots = set()

    def capabilities(self, mode):
        return {**super().capabilities(mode), "capacity": self.capacity}

    def statistics(self):
        with self._lock:
            return {"capacity": self.capacity, "leased": len(self._slots)}

    def reserve(self, count):
        if type(count) is not int or count < 0:
            raise ValueError("invalid staged sequence lease count")
        with self._lock:
            slots = [i for i in range(self.capacity) if i not in self._slots][:count]
            if len(slots) != count:
                return []
            with self._run_stages():
                if slots:
                    self.bridge.drain()         # a stage may still work on another sequence's chunk
                for slot in slots:
                    for stage in self.stages:
                        stage.reset(slot)
                    self._positions[slot] = 0
            self._slots.update(slots)
            return slots

    def release(self, slots):
        with self._lock:
            slots = tuple(slots)
            if len(set(slots)) != len(slots) or not self._slots.issuperset(slots):
                raise ValueError("invalid staged sequence lease")
            self.bridge.drain()
            self._slots.difference_update(slots)

    def frontiers(self):
        with self._lock:
            return [pos if i in self._slots else 0 for i, pos in enumerate(self._positions)]

    def _holds(self, slot):
        return slot in self._slots

    def _prefill_slot(self, slot, ids, start, outputs):
        """One prompt chunk. The stages work on successive chunks at the same time, as they do for a single sequence: a chunk that
        scores nothing may still run on return. Whatever else needs the stages waits for it in the bridge."""
        if getattr(self.bridge, "defers_prefill", False):
            return self.bridge.prefill_chunks([(ids, start, outputs)], defer=not outputs, slot=slot)
        return self.bridge.prefill_slot(slot, ids, start, outputs)

    def _processed(self, slot, tokens, start):
        """Hook: the stages processed `tokens` of `slot` from position `start` (a drafter follows its sequences here)."""

    def execute_token(self, token, *, mode):
        from .contracts import ExecutionBatch
        return self.execute_batch(ExecutionBatch([token.token], [token.position], [token.sequence], [True],
                                                request_argmax=token.request_argmax,
                                                return_scores=token.return_scores), mode=mode)

    def execute_batch(self, batch, *, mode):
        with self._lock:
            if self._failed:
                raise RuntimeError("staged execution failed after starting a step")
            ids, positions, slots, outputs = (np.asarray(getattr(batch, key)) for key in
                                              ("tokens", "positions", "sequences", "outputs"))
            count = ids.size
            if (mode != "default" or not 0 < count <= self.batch_size or
                    any(a.shape != (count,) or a.dtype.kind not in "iub" for a in (ids, positions, slots, outputs))
                    or np.any(ids < 0) or np.any(ids >= self.vocabulary)):
                raise ValueError("invalid packed stage batch")
            if batch.token_mask is not None or batch.sampling is not None:
                raise NotImplementedError("staged execution supplies unfiltered scores")
            groups = []
            for slot in dict.fromkeys(map(int, slots)):
                if slot not in self._slots:
                    raise ValueError("unleased staged sequence")
                at = np.flatnonzero(slots == slot)
                start = self._positions[slot]
                end = start + len(at)
                if end > self.context_size or not np.array_equal(positions[at], np.arange(start, end)):
                    raise ValueError("invalid staged sequence positions")
                groups.append((slot, at, start))
            began = perf_counter()
            greedy = batch.request_argmax and not batch.return_scores
            selected = np.flatnonzero(outputs).astype(np.int32)
            rows = {}
            with self._run_stages():
                # Prefills own a slot. Pack one decode row per independent
                # sequence, preserving the scheduler's original output order.
                pending = []
                for slot, at, start in groups:
                    if len(at) < self.min_prefill:
                        pending.append(at)
                        continue
                    local = np.flatnonzero(outputs[at])
                    values = self._prefill_slot(slot, ids[at].tolist(), start, local.tolist())
                    for i, value in zip(at[local], values, strict=True):
                        rows[i] = int(np.argmax(value)) if greedy else value
                for step in range(max(map(len, pending), default=0)):
                    at = [group[step] for group in pending if step < len(group)]
                    values = self.bridge.decode_slots(slots[at].tolist(), ids[at].tolist(),
                                                      positions=positions[at].tolist(), greedy=greedy)
                    for i, value in zip(at, values, strict=True):
                        if outputs[i]:
                            rows[i] = value
                ordered = tuple(rows[i] for i in selected)
                for slot, at, start in groups:
                    self._positions[slot] += len(at)
                    self._processed(slot, ids[at], start)
            return StepResult(selected, None, perf_counter() - began,
                              None if greedy or not ordered else ordered, greedy_tokens=ordered if greedy else None)
