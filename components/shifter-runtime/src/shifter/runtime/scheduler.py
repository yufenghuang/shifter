"""Conventional continuous batching across recipe-selected executions."""

from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import Future, InvalidStateError
from contextlib import suppress
from dataclasses import dataclass, field, replace
import logging
import os
import threading
import time
from typing import Any

import numpy as np

from shifter.recipes.contracts import BatchFailureScope, CandidateRequest, ExecutionBatch, DecodeToken, FailureReport
from shifter.processing.sampling import GenerationSampler
from . import round_log
from .cleanup import add_note
from .lookup import PromptLookup
from .memory import MemoryLimitError
from .ondemand import AGAIN
from .planning import Operation, StepPlan, WorkBatch, WorkItem
from .regions import ResizeRefused
from .requests import Request, RequestStatus, Started, Terminal, Token
from .resources import ResourceCoordinator
from .state import PrefixIdentity, PrefixIndex, SequenceStatePool

logger = logging.getLogger(__name__)


_AUTO_MIXED_PREFILL_TOKENS = 512
_MEDIA_CHUNK_TOKENS = 128       # least chunk of a prompt with images: narrower steps take text-only paths


def _rows_of(batch, slot):
    """The part of an `ExecutionBatch` that belongs to one sequence."""
    if batch is None:
        return None
    rows = np.flatnonzero(np.asarray(batch.sequences) == slot)
    scored = np.cumsum(np.asarray(batch.outputs, bool)) - 1          # a mask or a sampling request belongs to a scored row
    wanted = [int(scored[row]) for row in rows if batch.outputs[row]]
    part = {name: None if (value := getattr(batch, name)) is None else type(value)(value[i] for i in wanted) if isinstance(value, (list, tuple)) else value[wanted]
            for name in ("token_mask", "sampling")}
    return replace(batch, **{name: np.asarray(getattr(batch, name))[rows] for name in ("tokens", "positions", "sequences", "outputs")}, **part)


class _Choosing:
    """Around the choice of a token. An error in it is the runtime's own: the step before it is whole, so the requests of the step end and no other.
    One object without state for every step; it does something only for an error."""

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        if error is not None and isinstance(error, Exception) and getattr(error, "failure_report", None) is None:
            with suppress(AttributeError):
                error.failure_report = FailureReport(BatchFailureScope.REQUEST, f"{type(error).__name__}: {error}", True, True)


_choosing = _Choosing()


def _execution_failure(error):
    """What a request reports when the engine fails under it. Callers read a ValueError, KeyError and the like as a fault
    in the request (HTTP 4xx); raised by a step they are the engine's own."""
    if not isinstance(error, Exception) or isinstance(error, RuntimeError) and not isinstance(error, NotImplementedError):
        return error
    failure = RuntimeError(f"execution failed: {type(error).__name__}: {error}")
    failure.__cause__ = error
    return failure



def _resolve(future, result, error):
    """Answers a future that its owner may have cancelled meanwhile."""
    try:
        future.set_exception(error) if error is not None else future.set_result(result)
    except InvalidStateError:
        pass


@dataclass
class _Lane:
    execution: Any
    speculation: Any
    max_sequences: int
    max_batch_tokens: int
    prefill_chunk_size: int | None
    chunked_prefill: bool
    state_pool: SequenceStatePool
    prefix_identity: PrefixIdentity
    checkpoint_token_ids: frozenset[int]
    checkpoint_boundaries: frozenset[str]
    checkpoint_interval: int
    verifier: Any = None                # verifies copies of earlier text (runtime/lookup.py), None without prompt lookup
    waiting: deque = field(default_factory=deque)
    running: list = field(default_factory=list)
    iteration: int = 0                  # contested turns of ordinary work: prompts against decoding
    turn: int = 0                       # steps planned so far; `Request.turn` is the last one that a request led or shared
    drafted_last: bool = False          # the last step planned was one of requests that draft


@dataclass(frozen=True)
class RequestProgress:
    number: int
    prompt: int                 # its tokens; ``position`` of them are in the state, ``cached`` of those from a kept prefix
    position: int
    cached: int
    output: int
    limit: int
    first_at: float | None      # when its first token came
    started_at: float | None = None         # when it left the queue, and when its prompt was done
    prefilled_at: float | None = None


@dataclass(frozen=True)
class ServingSnapshot:
    """Counted at the ends of steps, work and time together. A phase's seconds are those of the steps that worked for it, with the planning
    between them: `_count`."""
    at: float
    submitted: int
    prefill: int
    prefill_seconds: float
    prefill_in_flight: bool
    reused: int
    decode: int
    proposed: int
    accepted: int
    running: int
    waiting: int
    slots: int
    decode_seconds: float = 0.0
    rounds: int = 0             # speculative rounds, one for each request of a batch; they gave ``verified`` tokens
    verified: int = 0
    requests: tuple = ()        # RequestProgress of the running ones


@dataclass
class _Round:
    """One speculative round in flight on a lane that overlaps rounds (`_execute_overlapped`)."""
    requests: list
    sessions: tuple
    samplers: tuple
    handle: Any


class SchedulerUnavailable(RuntimeError):
    """The worker is gone: no request can be served in this process any more."""


class SchedulerStalled(RuntimeError):
    """A step has not returned. Its memory may still be in use, so nothing was released; the operator has to end the process."""


STALL_SECONDS = 300.0       # far beyond any step: a prompt chunk with its experts in RAM takes seconds


class ContinuousBatchScheduler:
    """One machine-wide scheduler with recipe-neutral execution lanes.

    A lane is one loaded logical execution. The worker serializes backend calls
    across lanes while forming multi-sequence batches within a lane. Recipe
    resources remain the authority for physical sequence admission.
    """

    _rounds = None          # an optional log of steps and commits (round_log.py)

    def __init__(self, deployments, *, cpus=None, stall_seconds=STALL_SECONDS):
        """``cpus``: where the thread that drives the cards runs (`devices.cpus_beside`); None leaves it to the system.
        ``stall_seconds``: a step that takes longer is reported by `health`; it is never interrupted."""
        self._stall_seconds = stall_seconds
        self._beat = None           # when the step now running began; None while the worker waits for work
        self._failure = None        # what ended the worker
        self._cpus = cpus
        self._condition = threading.Condition(threading.RLock())
        self._lanes: dict[int, _Lane] = {}
        self._lane_order = deque()
        self._requests: dict[str, Request] = {}
        self._closing = False
        self._cancelling = False
        self._tasks = deque()       # (task, future): work on the memory of the loaded models, between two steps
        self._submitted = self._prefill = self._reused = self._decode = 0
        self._prefill_seconds = 0.0
        self._prefill_in_flight = False
        self._proposed = self._accepted = 0
        self._decode_seconds = 0.0
        self._verified_rounds = self._verified = 0
        self._stepped = None        # when the last step ended; None once the worker had nothing to do
        self._chunk_open = 0        # tokens of a part of a prompt that this step took, and that a card may still work on
        self.recoveries = Counter()         # refusals that a request survived, by kind
        self._rounds = round_log.from_environment()
        self.resources = ResourceCoordinator()
        prefix_capacity = 0
        slot_limits, pools = {}, {}
        for deployment in deployments:
            key = id(deployment.execution)
            if key in self._lanes:
                lane = self._lanes[key]
                expected = (
                    frozenset(deployment.recurrent_checkpoints.get("token_ids", [])),
                    frozenset(deployment.recurrent_checkpoints.get("boundaries", [])),
                    deployment.recurrent_checkpoints.get("interval_tokens", 0),
                )
                if expected != (lane.checkpoint_token_ids, lane.checkpoint_boundaries, lane.checkpoint_interval):
                    raise ValueError(
                        "virtual models sharing one execution must use the same "
                        "recurrent checkpoint configuration"
                    )
                continue
            resources = deployment.execution.resources
            if resources is None:
                raise RuntimeError("loaded execution has no sequence resources")
            settings = dict(getattr(deployment, "scheduling", {}) or {})
            capacity = int(getattr(resources, "capacity", 1))
            maximum = settings.get("max_sequences", capacity)
            maximum = capacity if maximum == "auto" else int(maximum)
            batch = settings.get("max_batch_tokens", "auto")
            physical_batch = int(getattr(resources, "batch_size", 1))
            batch = physical_batch if batch == "auto" else min(physical_batch, int(batch))
            chunk = settings.get("prefill_chunk_size", "auto")
            chunk = (getattr(resources, "prefill_chunk_hint", 0) or None) if chunk == "auto" else int(chunk)
            if maximum < 1 or batch < 1 or (chunk is not None and chunk < 1):
                raise ValueError("scheduler capacities must be positive")
            if chunk is not None:
                chunk = min(chunk, batch)
            pool = pools.setdefault(id(resources), SequenceStatePool(resources))    # one owner of its slots and kept states
            checkpoints = dict(getattr(deployment, "recurrent_checkpoints", {}) or {})
            token_ids = frozenset(checkpoints.get("token_ids", []))
            boundaries = frozenset(checkpoints.get("boundaries", []))
            interval = checkpoints.get("interval_tokens", 0)
            if (token_ids or boundaries or interval) and not pool.supports_checkpoints:
                raise ValueError(
                    f"recipe {deployment.recipe_id or '<unknown>'} does not support "
                    "the configured recurrent checkpoints"
                )
            speculation = deployment.execution.speculation()
            if ((token_ids or boundaries or interval) and speculation is not None
                    and not bool(getattr(speculation, "checkpoint_support", False))):
                raise ValueError(
                    "configured recurrent checkpoints require speculative state "
                    "snapshot and restoration support"
                )
            read_capabilities = getattr(deployment.execution, "capabilities", None)
            caps = dict(read_capabilities()) if callable(read_capabilities) else {}
            vocabulary = caps.get("vocabulary")
            if vocabulary is not None and any(token >= int(vocabulary)
                                              for token in token_ids):
                raise ValueError(
                    "recurrent checkpoint token ID is outside the tokenizer vocabulary"
                )
            identity = PrefixIdentity(
                str(deployment.physical_model), str(deployment.recipe_id),
                str(deployment.logical_model), str(deployment.mode),
                str(caps.get("state_format", "default")),
                str(caps.get("state_version", "1")),
                str(caps.get("numerical_provenance", deployment.mode)),
                str(caps.get("input_identity", "text")),
                str(getattr(deployment.execution, "preparation_identity",
                            id(deployment.execution))),
            )
            lane = _Lane(
                deployment.execution, speculation,
                min(maximum, capacity), batch,
                chunk, bool(settings.get("chunked_prefill", True)),
                pool, identity, token_ids, boundaries, interval,
                verifier=self._lookup_verifier(deployment, settings),
            )
            self._lanes[key] = lane
            self._lane_order.append(key)
            self.resources.register(deployment.execution)
            pool_key = id(resources)
            if pool_key not in slot_limits:
                prefix_capacity += capacity
            slot_limits[pool_key] = max(lane.max_sequences, slot_limits.get(pool_key, 0))
        self._slots = sum(slot_limits.values())
        self.prefixes = PrefixIndex(max(1, prefix_capacity))
        self._thread = threading.Thread(
            target=self._run, name="shifter-scheduler", daemon=True
        )
        self._thread.start()

    @staticmethod
    def _lookup_verifier(deployment, settings):
        if not settings.get("prompt_lookup", False):
            return None
        offer = getattr(deployment.execution, "verifier", None)
        verifier = offer() if callable(offer) else None
        if verifier is None or verifier.external is None:
            logger.warning("scheduling.prompt_lookup has no effect on %s: its recipe does not verify supplied tokens on this placement",
                           deployment.id)
            return None
        return verifier

    def submit(self, deployment, tokens, policy, cancellation=None, media=None, media_share=None, number=0):
        """``media_share`` (runtime/allowance.py): the host bytes of ``media``. Once this returns they are the scheduler's to give back,
        when no step can read them any more. The client may be gone long before."""
        request = Request(deployment, tuple(int(x) for x in tokens), policy, cancellation, media=media, media_share=media_share, number=number)
        with self._condition:
            self.require_open()
            if self._cancelling:
                request.cancel()
                request.finish(RequestStatus.CANCELLED)
                self._forget(request)
                return request
            lane = self._lanes[id(deployment.execution)]
            lane.waiting.append(request)
            self._requests[request.id] = request
            self._submitted += 1
            self._condition.notify()
        return request

    def generate(self, request, on_started=None):
        """Yield output tokens while keeping cancellation tied to iteration life."""
        try:
            while True:
                event = request.events.get()
                if isinstance(event, Started):
                    if on_started is not None:
                        on_started(event.at)
                elif isinstance(event, Token):
                    yield event.value
                elif isinstance(event, Terminal):
                    if event.error is not None:
                        raise event.error
                    return
        finally:
            if not request.terminal:
                self.cancel(request)

    def cancel(self, request):
        request.cancel()
        with self._condition:
            self._condition.notify_all()

    def between_steps(self, task):
        """Run ``task`` on this thread while no step of any model runs. Returns its future. A task that returns AGAIN also runs
        at the next boundary, and its future stays open."""
        future = Future()
        with self._condition:
            self.require_open()
            self._tasks.append((task, future))
            self._condition.notify_all()
        return future

    def _copying(self):
        """A copy of earlier text is proposed but not verified yet: its round comes next, before any work on the memory."""
        with self._condition:
            return any(request.copied and not request.cancelled for lane in self._lanes.values() for request in lane.running)

    def _run_tasks(self):
        for _ in range(len(self._tasks)):       # those that return AGAIN wait for the next boundary
            task, future = self._tasks[0]       # stays in the queue, where `_end` finds it, until its future has an answer
            self._beat = time.monotonic()
            result = error = None
            if not future.cancelled():
                try:
                    result = task()
                except BaseException as failure:
                    logger.warning("work between two steps failed: %s", failure)
                    error = failure
            with self._condition:
                self._tasks.popleft()
                if result is AGAIN:
                    self._tasks.append((task, future))
                    continue
            _resolve(future, result, error)

    def cancel_pending(self):
        with self._condition:
            self._cancelling = True
            for request in self._requests.values():
                request.cancel()
            self._condition.notify_all()

    def idle(self):
        with self._condition:
            return all(not lane.waiting and not lane.running for lane in self._lanes.values())

    def _unavailable(self):
        error = SchedulerUnavailable(f"the scheduler has stopped: {type(self._failure).__name__}: {self._failure}")
        error.__cause__ = self._failure
        return error

    def require_open(self):
        if self._failure is not None:
            raise self._unavailable()
        if self._closing:
            raise RuntimeError("scheduler is closed")

    def health(self):
        """Read without a lock: a step that never returns must not hide itself."""
        failure, beat = self._failure, self._beat
        if failure is not None:
            return {"status": "failed", "error": f"{type(failure).__name__}: {failure}"}
        if beat is not None and (seconds := time.monotonic() - beat) > self._stall_seconds:
            return {"status": "stalled", "error": f"a step has been running for {seconds:.0f} s"}
        return {"status": "ready"}

    def check_progress(self):
        """For whoever waits for the worker: raises SchedulerStalled instead of waiting for ever."""
        health = self.health()
        if health["status"] == "stalled":
            raise SchedulerStalled(f"{health['error']} and has not returned; its memory stays reserved, end the process")

    def close(self):
        # Not under the lock alone: a stalled step may hold it.
        while not self._condition.acquire(timeout=.25):
            self.check_progress()
        try:
            self._closing = True
            self._condition.notify_all()
        finally:
            self._condition.release()
        while self._thread.is_alive():
            self._thread.join(.25)
            if self._thread.is_alive():
                self.check_progress()

    def snapshot(self):
        with self._condition:
            return {
                "health": self.health(),
                "waiting": sum(len(x.waiting) for x in self._lanes.values()),
                "running": sum(len(x.running) for x in self._lanes.values()),
                "lanes": len(self._lanes),
                "resources": self.resources.statistics(),
                "prefixes": self.prefixes.statistics(),
                "recoveries": dict(sum((lane.execution.recoveries for lane in self._lanes.values() if hasattr(lane.execution, "recoveries")),
                                       self.recoveries)),
            }

    def serving_settings(self, execution):
        lane = self._lanes[id(execution)]
        chunk = lane.prefill_chunk_size
        return {
            "slots": min(lane.max_sequences, lane.state_pool.capacity),
            "batch_tokens": lane.max_batch_tokens,
            "prefill_chunk": min(chunk, lane.max_batch_tokens) if chunk is not None else None,
            "mixed_prefill_chunk": min(_AUTO_MIXED_PREFILL_TOKENS, lane.max_batch_tokens),
            "chunked_prefill": lane.chunked_prefill,
        }

    def serving_snapshot(self):
        with self._condition:
            return ServingSnapshot(
                time.monotonic(), self._submitted, self._prefill,
                self._prefill_seconds, self._prefill_in_flight, self._reused,
                self._decode, self._proposed, self._accepted,
                sum(len(lane.running) for lane in self._lanes.values()),
                sum(len(lane.waiting) for lane in self._lanes.values()),
                self._slots, self._decode_seconds, self._verified_rounds, self._verified,
                tuple(RequestProgress(request.number, len(request.input_tokens), request.prompt_position, request.cached_prompt_tokens,
                                      len(request.output_tokens), request.policy.max_tokens, request.first_token_at, request.started_at,
                                      request.prefill_finished_at)
                      for lane in self._lanes.values() for request in lane.running),
            )

    def _count(self, started, *, prefill=0, decode=None, proposed=0, accepted=0, rounds=0, verified=0, chunk_open=False):
        """One finished step, under the lock. Its time begins where the last step ended, so that planning belongs to it. A part of a prompt may
        only be submitted in its own step and run during the next one: its tokens count when that one ends, whose time is of prompts too."""
        now = time.monotonic()
        seconds = now - (started if self._stepped is None else self._stepped)
        if prefill or self._chunk_open:
            self._prefill += self._chunk_open + (0 if chunk_open else prefill)
            self._prefill_seconds += seconds
        if decode is not None:
            self._decode += decode
            self._decode_seconds += seconds
            self._proposed += proposed
            self._accepted += accepted
            self._verified_rounds += rounds
            self._verified += verified
        self._stepped, self._chunk_open = now, prefill if chunk_open else 0

    def _run(self):
        try:
            self._work()
        except BaseException as error:
            logger.exception("the scheduler has stopped: every request ends and no new one is accepted")
            self._end(error)

    def _end(self, error):
        """The worker cannot go on. In one step under the lock of `submit`: no request comes in any more, and everybody who waits gets
        an answer. Slots and memory are not given back: what the cards still do is unknown, and the executions are told so."""
        with self._condition:
            self._failure, self._closing, self._beat = error, True, None
            self._prefill_in_flight = False
            for lane in self._lanes.values():
                try:
                    self._record_failure(lane, error)
                except BaseException as another:
                    add_note(error, f"while an execution was told: {another}")
                lane.waiting.clear()
                lane.running.clear()
            failure = self._unavailable()
            for request in self._requests.values():
                if request.finalize_turn and not request._held:     # its answer is whole
                    request.finish()
                request.finish(RequestStatus.FAILED, failure)       # nothing for one that has ended
                if request.media_share is not None:
                    request.media_share.strand()
            self._requests.clear()
            tasks, self._tasks = self._tasks, deque()
            self._condition.notify_all()
        for _, future in tasks:
            _resolve(future, None, failure)

    def _work(self):
        if self._cpus:
            try:
                os.sched_setaffinity(0, self._cpus)     # this thread alone; a round waits for it between two passes
            except OSError:
                pass                                    # the CPUs were taken from the process meanwhile
        while True:
            if self._tasks and not self._copying():
                self._run_tasks()
            with self._condition:
                self._reap_cancellations()
                if self._closing and self.idle():
                    for _, future in self._tasks:
                        future.cancel()
                    self._tasks.clear()
                    if self._rounds is not None:
                        self._rounds.flush()
                    return
                lane = self._next_lane()
                if lane is None:
                    if self._rounds is not None:
                        self._rounds.flush()
                    self._beat = self._stepped = None
                    self._chunk_open = 0
                    self._condition.wait(.05)
                    continue
                self._beat = time.monotonic()
                before = self._work_mark(lane.execution)
                try:
                    self._admit(lane)
                    batch = self._plan(lane)
                except BaseException as error:
                    self._record_failure(lane, error, before)
                    affected, failure = [*lane.running, *lane.waiting], _execution_failure(error)
                    for request in affected:
                        request.finish(RequestStatus.FAILED, failure)
                    self._release_terminal(lane)
                    continue
                prefilling = batch is not None and batch.plan.operation is Operation.PREFILL
                self._prefill_in_flight = prefilling
            if batch is None:
                time.sleep(0)
                continue
            if (len(self._lanes) == 1 and isinstance(batch.execution_batch, DecodeToken)
                    and not lane.checkpoint_token_ids and not lane.checkpoint_boundaries):
                self._run_single_slot_decode(lane, batch)
                continue
            operation = batch.plan.operation
            if (operation is Operation.VERIFY and len(self._lanes) == 1 and len(lane.running) == 1
                    and batch.requests[0].speculative_session is not None):
                self._run_single_slot_rounds(lane, batch)
                continue
            decoding = operation in (Operation.DECODE, Operation.VERIFY)
            if decoding:
                before = sum(len(request.output_tokens) for request in batch.requests)
                if operation is Operation.VERIFY:
                    proposed = sum(request.draft_tokens_produced for request in batch.requests)
                    accepted = sum(request.speculative_accepted for request in batch.requests)
                    rounds = sum(request.speculative_rounds for request in batch.requests)
                    verified = sum(request.speculative_emitted for request in batch.requests)
            if self._rounds is not None:
                live = [x for x in lane.running if not x.terminal and not x.cancelled]
                logged = (time.monotonic(), operation.name.lower(), len(live),
                          sum(x.prompt_position == len(x.input_tokens) for x in live), len(lane.waiting),
                          len(batch.requests), batch.plan.token_count)
            started, done = time.monotonic(), False
            mark = self._work_mark(lane.execution)
            try:
                self._execute(batch)
            except BaseException as error:
                if len(batch.requests) == 1 or not self._execute_apart(batch, error, mark):
                    self._fail_batch(batch, error, mark)
            else:
                done = True
            finally:
                if self._rounds is not None:
                    self._rounds.step(*logged)
                with self._condition:
                    if prefilling:
                        self._prefill_in_flight = False
                        if done:
                            self._count(started, prefill=batch.plan.token_count,
                                        chunk_open=any(r.prompt_position < len(r.input_tokens) for r in batch.requests))
                    if decoding:
                        gained = sum(len(r.output_tokens) for r in batch.requests) - before
                        if operation is Operation.VERIFY:
                            self._count(started, decode=gained, proposed=sum(r.draft_tokens_produced for r in batch.requests) - proposed,
                                        accepted=sum(r.speculative_accepted for r in batch.requests) - accepted,
                                        rounds=sum(r.speculative_rounds for r in batch.requests) - rounds,
                                        verified=sum(r.speculative_emitted for r in batch.requests) - verified)
                        else:
                            self._count(started, decode=gained)
                    self._release_terminal(lane)
                    self._condition.notify_all()

    def _run_single_slot_decode(self, lane, batch):
        # Once this sole slot is admitted, it retains the same resources for
        # successive one-token steps until the request ends or is cancelled. With
        # several slots, a newly waiting request ends the run so it can be admitted.
        request = batch.requests[0]
        lease = None
        try:
            lease = self.resources.acquire(lane.execution, 1, 1, lane.execution.estimate(batch))
            batch = replace(batch, plan=replace(batch.plan, lease=lease))
            while not request.terminal and not request.cancelled:
                previous, started = len(request.output_tokens), time.monotonic()
                self._beat = started
                self._execute_batch(batch)
                if self._rounds is not None:
                    self._rounds.step(started, 'decode', 1, 1, len(lane.waiting), 1, 1)
                with self._condition:
                    self._count(started, decode=len(request.output_tokens) - previous)
                if request.terminal or request.cancelled:
                    break
                if self._tasks or lane.max_sequences > 1 and lane.waiting:
                    break
                if lane.verifier is not None:
                    request.lookup.settle(request.output_tokens[previous:])
                    request.copied = self._copy(lane, request)
                    if request.copied:
                        break
                position = request.history_length - 1
                data = replace(batch.execution_batch, token=request.output_tokens[-1], position=position)
                item = WorkItem(request.id, position, 1, True)
                batch = WorkBatch(StepPlan(lane.execution, Operation.DECODE, (item,), 1, lease=lease),
                                  data, batch.requests)
        except BaseException as error:
            self._fail_batch(batch, error)
        finally:
            self.resources.release(lease)
            with self._condition:
                if request.cancelled and not request.terminal:
                    request.finish(RequestStatus.CANCELLED)
                self._release_terminal(lane)
                self._condition.notify_all()

    def _run_single_slot_rounds(self, lane, batch):
        """Speculative rounds of a sole request, one behind the other, as `_run_single_slot_decode` runs its steps: the card drafts
        the next block meanwhile, and a plan made afresh for every round would come after it."""
        request, plan, lease, begun = batch.requests[0], batch.plan, None, False
        begin = getattr(request.speculative_session, "begin_next", None)

        def ahead(request, visible):
            """Start the next round before this one's tokens are published, if nothing can come in between."""
            nonlocal begun
            interval, position = lane.checkpoint_interval, request.history_length + len(visible) - 1
            if (request.lookup is not None or request.cancelled or self._tasks or lane.max_sequences > 1 and lane.waiting or
                    self._triggered(lane, request, visible) or
                    interval and (position - len(visible)) // interval < position // interval):     # a checkpoint is due
                return
            remaining = request.policy.max_tokens - len(request.output_tokens) - len(visible)
            begun = begin(visible[-1], min(request.speculative_session.depth, max(0, remaining - 1)), request.sampler)

        try:
            key = getattr(lane.execution, "compatibility_key", None)
            lease = self.resources.acquire(lane.execution, 1, plan.token_count, lane.execution.estimate(batch) if callable(
                getattr(lane.execution, "estimate", None)) else {"tokens": plan.token_count, "sequences": 1})
            batch = replace(batch, plan=replace(plan, compatibility_key=key(plan.operation, batch) if callable(key) else None, lease=lease))
            while True:
                before, proposed, accepted = len(request.output_tokens), request.draft_tokens_produced, request.speculative_accepted
                rounds, verified = request.speculative_rounds, request.speculative_emitted
                self._beat = started = time.monotonic()
                begun = False
                self._execute_speculative(request, batch.plan, None if begin is None else ahead)
                if self._rounds is not None:
                    self._rounds.step(started, 'verify', 1, 1, len(lane.waiting), 1, plan.token_count)
                with self._condition:
                    self._count(started, decode=len(request.output_tokens) - before, proposed=request.draft_tokens_produced - proposed,
                                accepted=request.speculative_accepted - accepted, rounds=request.speculative_rounds - rounds,
                                verified=request.speculative_emitted - verified)
                if request.terminal or request.cancelled or request.finalize_turn or request.speculative_session is None:
                    break       # a begun round ends with its session
                if begun:
                    continue
                if self._tasks or lane.max_sequences > 1 and lane.waiting:
                    break
                request.copied = self._copy(lane, request)
                if len(request.copied) >= plan.token_count:     # more rows than the lease was taken for
                    break
        except BaseException as error:
            self._fail_batch(batch, error)
        finally:
            self.resources.release(lease)
            with self._condition:
                if request.cancelled and not request.terminal:
                    request.finish(RequestStatus.CANCELLED)
                self._release_terminal(lane)
                self._condition.notify_all()

    def _next_lane(self):
        for _ in range(len(self._lane_order)):
            key = self._lane_order[0]
            self._lane_order.rotate(-1)
            lane = self._lanes[key]
            if lane.waiting or lane.running:
                return lane
        return None

    def _park_for_admission(self, lane, request, tokens):
        resources = lane.state_pool.resources
        can_park = getattr(resources, "can_park_for", None)
        if request.parked is not None or not callable(can_park):
            return False
        # Let a new request proceed under page pressure while preserving the existing
        # request's sampler and pending token. Each request is parked at most once.
        for victim in reversed(lane.running):
            if (victim.cancelled or victim.terminal or victim.finalize_turn or victim.preemptions
                    or not victim.output_tokens or not can_park(victim.slot, tokens)):
                continue
            # Everything but the pending token, which is consumed when the request goes on.
            checkpoint = self._save(lane, victim, victim.history_length - 1)
            if checkpoint is None:
                continue
            if victim.speculative_session is not None:
                victim.speculative_session.close()
                victim.speculative_session = None
            slot, victim.slot = victim.slot, None
            victim.parked = checkpoint
            victim.preemptions += 1
            victim.status = RequestStatus.WAITING
            lane.running.remove(victim)
            lane.waiting.append(victim)
            try:
                lane.state_pool.release(slot)
            except BaseException as error:      # the parked request is whole; its slot is not
                self._record_failure(lane, error)
                return False
            return True
        return False

    def _refuse(self, lane, error):
        """End the first waiting request."""
        request = lane.waiting.popleft()
        request.finish(RequestStatus.FAILED, error)
        self._forget(request)

    def _admit(self, lane):
        usable = getattr(lane.execution, "check_usable", None)
        if lane.waiting and callable(usable):
            usable()        # a failed execution may never return its slots, so nobody waits for one
        while lane.waiting and len(lane.running) < lane.max_sequences:
            active = sum(
                len(other.running) for other in self._lanes.values()
                if other.execution.resources is lane.execution.resources
            )
            if active >= lane.max_sequences:
                return
            if lane.speculation is not None:
                speculative_active = sum(
                    request.speculative_session is not None for request in lane.running
                )
                if speculative_active >= int(getattr(lane.speculation, "capacity", 1)):
                    return
            request = lane.waiting[0]
            if request.terminal:
                lane.waiting.popleft()
                self._forget(request)
                continue
            if request.cancelled:
                lane.waiting.popleft()
                request.finish(RequestStatus.CANCELLED)
                self._forget(request)
                continue
            tokens = len(request.input_tokens) + request.policy.max_tokens
            lost, before = lane.state_pool.lost, self._work_mark(lane.execution)
            try:
                slot = lane.state_pool.allocate(tokens)
                if slot is None and self._park_for_admission(lane, request, tokens):
                    slot = lane.state_pool.allocate(tokens)
            except ValueError as error:
                self._refuse(lane, error)
                continue
            except BaseException as error:
                # Memory that was refused, with the slot given back, ends this request alone. After anything else the execution decides whether it can go on.
                if lane.state_pool.lost > lost or not isinstance(error, (MemoryLimitError, MemoryError, ResizeRefused)):
                    self._record_failure(lane, error, before)
                self._refuse(lane, _execution_failure(error))
                if callable(usable):
                    usable()
                continue
            if slot is None:
                if lane.state_pool.lost and not active:         # nobody will return a slot: waiting would never end
                    self._refuse(lane, _execution_failure(RuntimeError(
                        f"{lane.state_pool.lost} sequence slot(s) of this model were lost to earlier failures")))
                    continue
                if not active and not self._tasks:              # nothing runs and nothing is under way that could make room
                    self._refuse(lane, RuntimeError(f"no memory for a sequence of {tokens} tokens, although no other request runs"))
                    continue
                return
            lane.waiting.popleft()
            request.slot = slot
            resuming = request.parked is not None
            try:
                if request.media is not None:
                    lane.state_pool.attach_media(slot, request.media)
                if resuming:
                    checkpoint = request.parked
                    if checkpoint.position != request.history_length - 1:
                        raise RuntimeError("the parked state is not the one before the pending token")
                    lane.state_pool.restore(slot, checkpoint, request.history)
                    request.parked = None
                else:
                    checkpoint, divergence = self.prefixes.match(self._prefix_identity(lane, request), request.cache_tokens())
                    if lane.checkpoint_interval:
                        request.checkpoint_branch = divergence
                    if checkpoint is not None:
                        try:
                            lane.state_pool.restore(slot, checkpoint, request.input_tokens)
                        except BaseException:
                            self.prefixes.discard(checkpoint)       # the next request with this text starts afresh
                            raise
                        request.prompt_position = checkpoint.position
                        request.cached_prompt_tokens = checkpoint.position
                if lane.verifier is not None and request.lookup is None and "lookup" not in request.declined:
                    request.lookup = PromptLookup(lane.verifier.external, lane.verifier.depth)
                speculation = lane.speculation
                if speculation is not None and "drafting" not in request.declined:
                    request.speculative_session = speculation.admit(request.slot)
                    if resuming and request.speculative_pending is not None:
                        request.speculative_session.accept_initial(request.speculative_pending)
                    request.speculative_method = f"{getattr(speculation, 'method', 'mtp')}{int(speculation.depth)}"
                elif speculation is None and lane.verifier is not None:
                    request.speculative_method = lane.verifier.method
            except BaseException as error:
                # The request ends here whatever its clean-up does: it is in neither queue, so nobody else would end it.
                request.finish(RequestStatus.FAILED, _execution_failure(error))
                self._retire(lane, request)
                continue
            request.turn = lane.turn        # behind everybody who already waits for a turn
            lane.running.append(request)
            if resuming:
                request.status = RequestStatus.RUNNING
            else:
                self._reused += request.cached_prompt_tokens
                request.emit_started()

    def _plan(self, lane):
        """The next step of the lane. Every request that can run gets one within a bounded number of steps, whatever arrives meanwhile:
        whole answers end first, drafted and ordinary work take turns if both are ready, among ordinary work one contested turn in four goes to
        prompts, and within each kind whoever has waited longest leads. With n slots that is at most 8n steps, plus one for each answer that ends."""
        # A sole live request takes the single-token path. With several slots it yields
        # to the batched path as soon as another request waits.
        if len(lane.running) == 1 and (lane.max_sequences == 1 or not lane.waiting):
            request = lane.running[0]
            if (lane.verifier is not None and request.speculative_session is None and not request.finalize_turn
                    and not request.cancelled and not request.terminal and request.output_tokens
                    and request.prompt_position == len(request.input_tokens)):
                # Without a drafter a copy is a round between ordinary steps, which go on wherever no copy is found.
                request.copied = request.copied or self._copy(lane, request)
                if request.copied:
                    item = WorkItem(request.id, request.history_length - 1, len(request.copied) + 1, True)
                    return WorkBatch(StepPlan(lane.execution, Operation.VERIFY, (item,), item.token_count), None, (request,))
            if (getattr(lane.execution, "supports_decode_token", False)
                    and request.speculative_session is None and not request.finalize_turn
                    and not request.cancelled and not request.terminal and request.output_tokens
                    and request.prompt_position == len(request.input_tokens)):
                position = request.history_length - 1
                item = WorkItem(request.id, position, 1, True)
                plan = StepPlan(lane.execution, Operation.DECODE, (item,), 1)
                argmax = request.sampler.can_reuse_argmax
                batch = DecodeToken(request.output_tokens[-1], position, request.slot, argmax, not argmax)
                return WorkBatch(plan, batch, (request,))
        live = [x for x in lane.running if not x.terminal and not x.cancelled]
        if not live:
            return None
        # First the answers that are whole: one token each, and their slots are free for those who wait.
        finalizing = [x for x in live if x.finalize_turn]
        if finalizing:
            request = finalizing[0]
            position = request.history_length - 1
            item = WorkItem(request.id, position, 1, False)
            plan = StepPlan(lane.execution, Operation.FINALIZE, (item,), 1)
            batch = ExecutionBatch(
                np.asarray([request.output_tokens[-1]], np.int32),
                np.asarray([position], np.int32),
                np.asarray([request.slot], np.int32), np.zeros(1, np.int8),
            )
            return WorkBatch(plan, batch, (request,))
        lane.turn += 1
        live.sort(key=lambda x: x.turn)         # who has waited longest is first; equals keep their order
        speculative = [x for x in live if x.speculative_session is not None]
        ordinary = [x for x in live if x.speculative_session is None] if len(speculative) < len(live) else []
        decode_ready = any(x.prompt_position == len(x.input_tokens) and (x.speculative_session is None or x.speculative_pending is not None)
                           for x in live)
        lane.drafted_last = bool(speculative) and not (ordinary and lane.drafted_last)
        return self._plan_drafted(lane, speculative, decode_ready) if lane.drafted_last else self._plan_ordinary(lane, ordinary, decode_ready)

    def _plan_drafted(self, lane, requests, decode_ready):
        request = requests[0]
        # The turn is the first one's alone: those that share its round keep theirs, so a prompt waits no longer than for each of them once.
        request.turn = lane.turn
        if request.prompt_position == len(request.input_tokens) and request.speculative_pending is not None:
            batched = self._plan_speculative_verification(lane, requests)
            if batched is not None:
                return batched
        if request.prompt_position < len(request.input_tokens):
            remaining = len(request.input_tokens) - request.prompt_position
            if not lane.chunked_prefill and remaining > lane.max_batch_tokens:
                request.finish(RequestStatus.FAILED, ValueError(
                    "unchunked prefill exceeds max_batch_tokens"
                ))
                return None
            budget = self._prefill_budget(lane, decode_ready)
            chunk = lane.prefill_chunk_size or budget
            count = self._checkpoint_chunk(lane, request, min(remaining, chunk, budget)) if lane.chunked_prefill else remaining
            final = request.prompt_position + count == len(request.input_tokens)
            operation, start = Operation.PREFILL, request.prompt_position
        else:
            remaining = request.policy.max_tokens - len(request.output_tokens)
            request.copied = self._copy(lane, request)
            count = max(len(request.copied), min(request.speculative_session.depth, max(0, remaining - 1))) + 1
            final, operation, start = True, Operation.VERIFY, request.history_length - 1
            if count > lane.max_batch_tokens:
                request.finish(RequestStatus.FAILED, ValueError(
                    "speculative verification exceeds max_batch_tokens"
                ))
                return None
        plan = StepPlan(lane.execution, operation,
                        (WorkItem(request.id, start, count, final),), count)
        return WorkBatch(plan, None, (request,))

    def _plan_ordinary(self, lane, requests, decode_ready):
        prefill = [x for x in requests if x.prompt_position < len(x.input_tokens)]
        decode = [x for x in requests if x.prompt_position == len(x.input_tokens)]
        # Decode receives low latency; one in four contested iterations advances
        # prompt work so a steady decode stream cannot starve admission.
        use_prefill = bool(prefill) and (not decode or lane.iteration % 4 == 3)
        lane.iteration += bool(prefill and decode)
        if use_prefill:
            return self._plan_prefill(lane, prefill, self._prefill_budget(lane, decode_ready))
        return self._plan_decode(lane, decode)

    def _prefill_budget(self, lane, decode_ready):
        if not lane.chunked_prefill or lane.prefill_chunk_size is not None:
            return lane.max_batch_tokens
        # Backend calls are serialized across lanes, so a runnable stream in
        # another lane also needs a chance to resume between prompt chunks.
        if decode_ready or any(
            request.prompt_position == len(request.input_tokens)
            and not (request.terminal or request.cancelled or request.finalize_turn)
            and (request.speculative_session is None or request.speculative_pending is not None)
            for other in self._lanes.values() if other is not lane
            for request in other.running
        ):
            return min(_AUTO_MIXED_PREFILL_TOKENS, lane.max_batch_tokens)
        return lane.max_batch_tokens

    @staticmethod
    def _prefix_identity(lane, request):
        """An image prompt's positions are shifted, so only a prompt with the same shift can go on from its state."""
        if request.media is None:
            return lane.prefix_identity
        return replace(lane.prefix_identity, input_identity=request.media.input_identity)

    @staticmethod
    def _checkpoint_chunk(lane, request, count):
        position = request.prompt_position
        if request.media is not None:
            # No checkpoint inside: a chunk that ends for one could be too narrow, or leave too little behind it.
            rest = len(request.input_tokens) - position - count
            if count < min(_MEDIA_CHUNK_TOKENS, count + rest, lane.prefill_chunk_size or lane.max_batch_tokens):
                return 0            # what other requests left of this pass is too little
            if not 0 < rest < _MEDIA_CHUNK_TOKENS:
                return count
            most = count + rest - _MEDIA_CHUNK_TOKENS                   # what leaves a whole chunk behind it
            return most if most >= _MEDIA_CHUNK_TOKENS else (count + rest + 1) // 2
        interval = lane.checkpoint_interval
        if interval:
            count = min(count, interval - position % interval)
        if request.checkpoint_branch > position:
            count = min(count, request.checkpoint_branch - position)
        return count

    def _plan_prefill(self, lane, requests, budget):
        tokens, positions, sequences, outputs = [], [], [], []
        items, selected = [], []
        chunk = lane.prefill_chunk_size or budget
        for request in requests:
            remaining = len(request.input_tokens) - request.prompt_position
            if not lane.chunked_prefill and remaining > budget:
                if remaining > lane.max_batch_tokens:
                    request.finish(RequestStatus.FAILED, ValueError(
                        "unchunked prefill exceeds max_batch_tokens"
                    ))
                continue
            count = self._checkpoint_chunk(lane, request, min(remaining, chunk, budget)) if lane.chunked_prefill else remaining
            if tokens and lane.prefill_chunk_size and count == budget < min(remaining, chunk):
                break                           # other prompts took the rest: a chunk of fixed size ends where it would alone
            if count <= 0:
                break
            start = request.prompt_position
            end = start + count
            part = request.input_tokens[start:end]
            final = end == len(request.input_tokens)
            tokens.extend(part)
            positions.extend(range(start, end))
            sequences.extend([request.slot] * count)
            outputs.extend([0] * (count - 1) + [int(final)])
            items.append(WorkItem(request.id, start, count, final))
            selected.append(request)
            budget -= count
            if budget == 0:
                break
        if not tokens:
            return None
        for request in selected:
            request.turn = lane.turn
        plan = StepPlan(lane.execution, Operation.PREFILL, tuple(items), len(tokens))
        request_argmax = (len(items) == 1 and items[0].output
                          and selected[0].speculative_session is None
                          and selected[0].sampler.can_reuse_argmax)
        batch = ExecutionBatch(
            np.asarray(tokens, np.int32), np.asarray(positions, np.int32),
            np.asarray(sequences, np.int32), np.asarray(outputs, np.int8),
            request_argmax=request_argmax, return_scores=not request_argmax,
        )
        return WorkBatch(plan, batch, tuple(selected))

    def _plan_decode(self, lane, requests):
        if not requests:
            return None
        count = min(len(requests), lane.max_batch_tokens)
        ordered = requests[:count]
        items, tokens, positions, sequences = [], [], [], []
        for request in ordered:
            token = request.output_tokens[-1]
            position = len(request.input_tokens) + len(request.output_tokens) - 1
            request.turn = lane.turn
            tokens.append(token); positions.append(position); sequences.append(request.slot)
            items.append(WorkItem(request.id, position, 1, True))
        plan = StepPlan(lane.execution, Operation.DECODE, tuple(items), count)
        request_argmax = ((count == 1 or getattr(lane.execution, "batch_argmax", False))
                          and all(getattr(request.sampler, "can_reuse_argmax", False) for request in ordered))
        batch = ExecutionBatch(
            np.asarray(tokens, np.int32), np.asarray(positions, np.int32),
            np.asarray(sequences, np.int32), np.ones(count, np.int8),
            request_argmax=request_argmax, return_scores=not request_argmax,
            sampling=None if request_argmax else self._candidates(lane, ordered),
        )
        return WorkBatch(plan, batch, tuple(ordered))

    @staticmethod
    def _candidates(lane, requests):
        """What the device needs to hand back each row's best scores instead of all of them, if every request can draw from those."""
        width = getattr(lane.execution, "candidate_width", 0)
        if not width or not all(callable(check := getattr(request.sampler, "device_candidates", None)) and check(width)
                                for request in requests):
            return None
        return tuple(CandidateRequest(request.verification_history, request.sampler.policy.presence_penalty,
                                      request.sampler.policy.frequency_penalty) for request in requests)

    @staticmethod
    def _copy(lane, request):
        """Earlier text to verify in this round instead of a draft: within the verifier, the context, the output and the batch."""
        if request.lookup is None:
            return ()
        return request.lookup.propose(request.input_tokens, request.output_tokens, min(
            request.policy.max_tokens - len(request.output_tokens), lane.max_batch_tokens,
            request.deployment.context_size - request.history_length) - 1, bool(getattr(request.sampler, "can_reuse_argmax", False)))

    @staticmethod
    def _shared_depth(request):
        """Drafts a request takes in a round with others. Near its last token it keeps the others' window, so that it can stay in their
        round: the commit drops what lies past the limit. Only the end of the context shortens a window."""
        return min(request.speculative_session.depth, max(0, request.deployment.context_size - request.history_length))

    def _plan_speculative_verification(self, lane, requests):
        if not bool(getattr(lane.speculation, "supports_batch_verification", False)):
            return None
        ready = [request for request in requests
                 if request.prompt_position == len(request.input_tokens)
                 and request.speculative_pending is not None]
        if len(ready) < 2:
            return None
        selected, items, budget = [], [], lane.max_batch_tokens
        window = None
        for request in ready:
            count = self._shared_depth(request) + 1
            if count < 2:
                # No room in the context for a draft. It takes the
                # single-request path on its own turn instead of a batched window.
                if request is requests[0]:
                    return None
                continue
            if window is not None and count != window:
                continue
            if count > budget:
                if request is requests[0]:
                    return None         # its own turn says why
                continue
            window = count
            selected.append(request)
            items.append(WorkItem(request.id, request.history_length - 1,
                                  count, True))
            budget -= count
            if len(selected) >= lane.max_sequences:
                break
        if len(selected) < 2:
            return None
        # The queue rotates between steps. Slot order keeps the batch layout stable, so a
        # backend that caches work per layout sees one layout instead of one per rotation.
        order = sorted(range(len(selected)), key=lambda index: selected[index].slot)
        selected = [selected[index] for index in order]
        items = [items[index] for index in order]
        plan = StepPlan(lane.execution, Operation.VERIFY, tuple(items),
                        sum(item.token_count for item in items))
        return WorkBatch(plan, None, tuple(selected))

    def _execute_batch(self, work):
        lane = self._lanes[id(work.plan.execution)]
        lease = work.plan.lease
        if lease is None:
            estimate = work.plan.execution.estimate(work) if callable(
                getattr(work.plan.execution, "estimate", None)) else {
                    "tokens": work.plan.token_count, "sequences": len(work.requests),
                }
            lease = self.resources.acquire(work.plan.execution, len(work.requests),
                                           work.plan.token_count, estimate)
        reservations = []
        try:
            reservations.extend(lane.state_pool.reserve(request.slot, item.token_start, item.token_count)
                                for request, item in zip(work.requests, work.plan.items))
            result = work.plan.execution.execute_batch(work.execution_batch)
            self._wait_completion(getattr(result, "completion", None))
            for reservation in reservations:
                lane.state_pool.commit(reservation)
        except BaseException as error:
            # Every request of the batch ends (`_fail_batch`) and its slot is reset before another uses it, so a resource need not be able to
            # truncate, and a rollback that fails does not hide why.
            for reservation in reservations:
                try:
                    lane.state_pool.rollback(reservation)
                except BaseException as again:
                    add_note(error, f"rollback of slot {reservation.slot} failed: {again}")
            raise
        finally:
            if work.plan.lease is None:
                self.resources.release(lease)
        expected = sum(item.output for item in work.plan.items)
        greedy = getattr(result, "greedy_tokens", None)
        batch = work.execution_batch
        token_only = (greedy is not None and batch.request_argmax and not batch.return_scores)
        if expected and (result.scores is None and not token_only or
                         result.scores is not None and len(result.scores) != expected):
            raise RuntimeError("batch execution returned the wrong number of sampling rows")
        if greedy is not None and len(greedy) != expected:
            raise RuntimeError("batch execution returned the wrong number of greedy tokens")
        drawn = None
        if greedy is None and expected == len(work.requests) > 1:
            with _choosing:
                drawn = GenerationSampler.sample_batch([request.sampler for request in work.requests], result.scores,
                                                       [request.verification_history for request in work.requests])
        score = 0
        for request, item in zip(work.requests, work.plan.items):
            if request.cancelled:
                request.finish(RequestStatus.CANCELLED)
                score += int(item.output)
                continue
            if work.plan.operation is Operation.PREFILL:
                previous = request.prompt_position
                request.prompt_position += item.token_count
                if not item.output:
                    self._publish_prefill_checkpoint(lane, request, previous, False)
            if work.plan.operation is Operation.FINALIZE:
                request.finalize_turn = False
                try:
                    self._publish_checkpoint(lane, request, request.cache_tokens(), request.history_length)
                except BaseException as error:      # the answer is whole; the execution decides whether others can go on
                    self._record_failure(lane, error)
                request.finish()
                continue
            if item.output:
                if work.plan.operation is Operation.PREFILL:
                    request.prefill_finished_at = time.monotonic()
                elif self._triggered(lane, request):
                    self._publish_checkpoint(lane, request, request.cache_tokens(), request.history_length)
                elif work.plan.operation is Operation.DECODE:
                    self._publish_periodic_decode(lane, request, request.history_length, 1)
                if greedy is not None and request.sampler.can_reuse_argmax:
                    token = int(greedy[score])
                elif drawn is not None:
                    token = drawn[score]
                else:
                    with _choosing:
                        token = request.sampler.sample(result.scores[score], request.verification_history)
                score += 1
                request.emit_token(token)
                if self._rounds is not None:
                    self._rounds.commit(request.slot, None, 0, 1)
                if work.plan.operation is Operation.PREFILL:        # behind the token: nobody waits for the copy
                    self._publish_prefill_checkpoint(lane, request, previous, True)
                if self._token_stops(request, token):
                    self._complete_or_finalize(lane, request)

    def _execute_speculative_batch(self, work):
        lane = self._lanes[id(work.plan.execution)]
        compatibility = work.plan.execution.compatibility_key(
            work.plan.operation, work
        ) if callable(getattr(work.plan.execution, "compatibility_key", None)) else None
        estimate = work.plan.execution.estimate(work) if callable(
            getattr(work.plan.execution, "estimate", None)) else {
                "tokens": work.plan.token_count, "sequences": len(work.requests),
            }
        lease = self.resources.acquire(work.plan.execution, len(work.requests),
                                       work.plan.token_count, estimate)
        work = replace(work, plan=replace(work.plan, compatibility_key=compatibility,
                                          estimate=estimate, lease=lease))
        try:
            if len(work.requests) == 1:
                run = self._execute_speculative if work.requests[0].speculative_session is not None else self._execute_copy
                run(work.requests[0], work.plan)
                return
            if self._overlaps_rounds(lane) and self._execute_overlapped(lane, work):
                return
            sessions = tuple(request.speculative_session for request in work.requests)
            pending = tuple(request.speculative_pending for request in work.requests)
            counts = tuple(self._shared_depth(request) for request in work.requests)
            samplers = tuple(request.sampler for request in work.requests)
            combined = getattr(lane.speculation, 'propose_verify_batch', None)
            if callable(combined):
                proposals, verifications = combined(sessions, pending, counts, samplers)
                for request, proposal in zip(work.requests, proposals):
                    request.draft_tokens_produced += len(proposal.tokens)
            else:
                proposals = []
                for request, session, token, count, sampler in zip(
                        work.requests, sessions, pending, counts, samplers):
                    proposal = session.propose(token, count, sampler)
                    request.draft_tokens_produced += len(proposal.tokens)
                    proposals.append(proposal)
                proposals = tuple(proposals)
                verifications = lane.speculation.verify_batch(sessions, proposals)
            if len(proposals) != len(work.requests) or len(verifications) != len(work.requests):
                raise RuntimeError(
                    "batched speculative execution returned the wrong result count"
                )
            if bool(getattr(lane.speculation, 'supports_batch_commit', False)):
                with _choosing:
                    sampled = GenerationSampler.verify_batch(samplers, verifications,
                        [request.verification_history for request in work.requests], proposals)
                if sampled is None: sampled = [None] * len(work.requests)
                decisions = tuple(self._choose_speculative(request, proposal, verification, value)
                                  for request, proposal, verification, value in zip(work.requests, proposals, verifications, sampled))
                # Snapshot cancellation immediately before handing off the commit.
                # Cancellation after this point can suppress delivery and retire
                # the slot once the accepted backend work completes.
                decisions = tuple(None if request.cancelled else decision
                                  for request, decision in zip(work.requests, decisions))
                lane.speculation.commit_batch(sessions, verifications, decisions)
                for request, proposal, decision in zip(work.requests, proposals, decisions):
                    if decision is not None: self._publish_speculative(request, proposal, decision)
            else:
                for request, proposal, verification in zip(work.requests, proposals, verifications):
                    self._commit_speculative(request, proposal, verification)
        finally:
            self.resources.release(lease)

    @staticmethod
    def _overlaps_rounds(lane):
        """Whether the lane's speculation can keep rounds of disjoint sequences in flight together."""
        speculation = lane.speculation
        return (bool(getattr(speculation, "supports_overlapped_rounds", False))
                and bool(getattr(speculation, "supports_batch_commit", False))
                and not (lane.checkpoint_token_ids or lane.checkpoint_boundaries or lane.checkpoint_interval))

    def _begin_round(self, lane, requests):
        """Draft for the requests and queue their verification; None when their windows cannot share a round."""
        sessions = tuple(request.speculative_session for request in requests)
        counts = tuple(self._shared_depth(request) for request in requests)
        if len(set(counts)) != 1 or counts[0] < 1 or any(request.speculative_pending is None for request in requests):
            return None
        samplers = tuple(request.sampler for request in requests)
        pending = tuple(request.speculative_pending for request in requests)
        handle = lane.speculation.begin_round(sessions, pending, counts, samplers)
        return _Round(list(requests), sessions, samplers, handle)

    def _finish_round(self, lane, round, uncommitted):
        """Sample, choose and commit a round whose windows were queued. Its tokens are published once every stage has
        committed it. Until then they are held, so that the next round can start: returns what to wait for, or None."""
        requests = round.requests
        proposals, verifications = lane.speculation.finish_round(round.handle)
        # These windows ran behind the commits of the same requests' last round, so this does not wait for new work.
        self._deliver_committed(uncommitted, requests)
        if len(proposals) != len(requests) or len(verifications) != len(requests):
            raise RuntimeError("batched speculative execution returned the wrong result count")
        for request, proposal in zip(requests, proposals):
            request.draft_tokens_produced += len(proposal.tokens)
        with _choosing:
            sampled = GenerationSampler.verify_batch(round.samplers, verifications,
                                                     [request.verification_history for request in requests], proposals)
        if sampled is None:
            sampled = [None] * len(requests)
        decisions = tuple(self._choose_speculative(request, proposal, verification, value)
                          for request, proposal, verification, value in zip(requests, proposals, verifications, sampled))
        # Cancellation after this point can suppress delivery and retire the slot once the accepted backend work completes.
        decisions = tuple(None if request.cancelled else decision for request, decision in zip(requests, decisions))
        completion = lane.speculation.commit_round(round.sessions, verifications, decisions)
        if completion is not None and (any(decision is None or not decision[2] for decision in decisions) or
                                       any(request.cancelled for request in requests)):
            completion.result()     # a request ends here: nothing after this round could report its failure
            completion = None
        for request, proposal, decision in zip(requests, proposals, decisions):
            if decision is not None:
                self._publish_speculative(request, proposal, decision, held=completion is not None)
        return completion

    @staticmethod
    def _deliver_committed(waiting, requests=()):
        """Deliver the tokens of rounds that every stage has committed. Those of ``requests`` are waited for,
        with the ones before them. Rounds are delivered in order."""
        while waiting:
            if not waiting[0][1].done() and not any(r in requests for members, _ in waiting for r in members):
                return
            owners, completion = waiting[0]
            completion.result()
            waiting.popleft()
            for request in owners:
                request.release_held()

    def _overlap_continues(self, lane, finished, members):
        """Whether the overlapped rounds go on after `finished` published: they stop for anything the regular loop
        handles (a request that ended or was cancelled, an admission, another lane's work, a request outside the rounds)."""
        with self._condition:
            if self._closing or self._cancelling or self._tasks:
                return False
            if any(request.terminal or request.cancelled for request in members):
                return False
            if lane.waiting and len(lane.running) < lane.max_sequences:
                return False
            if any(request not in members for request in lane.running):
                return False
            return not any(other is not lane and (other.waiting or other.running) for other in self._lanes.values())

    def _execute_overlapped(self, lane, work):
        """Keep two groups of sequences in flight: while one group's rounds are sampled and committed, the other group's
        windows run on the verifier's second stage, so neither stage waits for the host between rounds. Returns False
        when the requests cannot be split into rounds (the caller runs the batch as one round)."""
        speculation = lane.speculation
        members = list(work.requests)
        cohorts = max(2, min(int(getattr(speculation, "overlap_cohorts", 2)), len(members)))
        size = -(-len(members) // cohorts)
        inflight = deque()
        uncommitted = deque()       # (requests, completion) of rounds some stage has not committed yet
        stopping = failed = False
        try:
            for first in range(0, len(members), size):
                started = self._begin_round(lane, members[first:first + size])
                if started is None:
                    stopping = True
                    break
                inflight.append(started)
            if not inflight:
                return False
            while inflight:
                finished = inflight.popleft()
                self._deliver_committed(uncommitted)
                completion = self._finish_round(lane, finished, uncommitted)
                self._beat = time.monotonic()       # this loop may go on for minutes: a round that ended is progress
                if completion is not None:
                    uncommitted.append((finished.requests, completion))
                if stopping or not self._overlap_continues(lane, finished.requests, members):
                    stopping = True
                    continue
                started = self._begin_round(lane, finished.requests)
                if started is None:
                    stopping = True
                else:
                    inflight.append(started)
            return True
        except BaseException:
            failed = True
            raise
        finally:
            if failed:
                try:
                    speculation.abandon_rounds()    # queued work that waits for a round that will not commit
                except BaseException:
                    pass
            for pending in inflight:
                try:
                    pending.handle.future.result()
                except BaseException:
                    pass
            try:
                speculation.flush_rounds()
                if not failed:
                    self._deliver_committed(uncommitted, members)
            except BaseException:
                if not failed:      # an error that is already propagating is the one to report
                    raise

    def _execute_speculative(self, request, plan, ahead=None):
        session = request.speculative_session
        policy = request.policy
        if request.speculative_pending is None:
            item = plan.items[0]
            part = list(request.input_tokens[item.token_start:
                                             item.token_start + item.token_count])
            scores = session.prefill_chunk(part, item.token_start, item.output)
            request.prompt_position += item.token_count
            if request.cancelled:
                request.finish(RequestStatus.CANCELLED)
                return
            lane = self._lanes[id(request.deployment.execution)]
            if not item.output:
                self._publish_prefill_checkpoint(lane, request, item.token_start, False)
                return
            with _choosing:
                token = request.sampler.sample(scores, request.history)
                request.sampler.prepare_speculation(session.depth, session.vocabulary)
            session.accept_initial(token)
            request.speculative_pending = token
            request.prefill_finished_at = time.monotonic()
            request.emit_token(token)
            if self._rounds is not None:
                self._rounds.commit(request.slot, None, 0, 1)
            request.speculative_emitted += 1
            self._publish_prefill_checkpoint(lane, request, item.token_start, True)
            if self._token_stops(request, token):
                self._complete_or_finalize(lane, request)
            return
        remaining = policy.max_tokens - len(request.output_tokens)
        count = min(session.depth, max(0, remaining - 1))
        lookup, before = request.lookup, len(request.output_tokens)
        copied, request.copied = request.copied, ()
        combined = getattr(session, 'propose_verify', None)
        try:
            if copied:
                tokens, drafted = copied, ()
                if not lookup.direct:
                    drafted = session.draft(request.speculative_pending, count, request.sampler)
                    # Nothing drafted (MTP's adaptive depth, or no room left) leaves nothing to confirm the copy with: the
                    # target verifies it, as it does a direct one.
                    if drafted and not lookup.confirmed(copied, drafted):
                        tokens, copied = drafted, ()
                try:
                    proposal, verification = session.verify_given(request.speculative_pending, tokens, request.sampler)
                except Exception as error:
                    if not copied or not self._without(request, "lookup", error):
                        raise
                    if not drafted:
                        return      # the next round drafts
                    tokens, copied = drafted, ()
                    proposal, verification = session.verify_given(request.speculative_pending, tokens, request.sampler)
            elif combined is None:
                proposal = session.propose(request.speculative_pending, count, request.sampler)
                verification = session.verify(proposal)
            else:
                proposal, verification = combined(request.speculative_pending, count, request.sampler)
        except Exception as error:
            if not self._without(request, "drafting", error):
                raise
            return      # ordinary steps go on
        request.draft_tokens_produced += len(proposal.tokens)
        self._commit_speculative(request, proposal, verification, ahead)
        if lookup is not None:
            lookup.settle(request.output_tokens[before:], len(copied), len(proposal.tokens) + 1)

    def _execute_copy(self, request, plan):
        """A round of a request without a drafter: verify a copy at its frontier and keep what holds. Then ordinary steps go on."""
        verifier = self._lanes[id(plan.execution)].verifier
        copied, request.copied, before = request.copied, (), len(request.output_tokens)
        session = verifier.admit(request.slot)
        try:
            session.accept_initial(request.output_tokens[-1])
            try:
                proposal, verification = session.verify_given(request.output_tokens[-1], copied, request.sampler)
            except Exception as error:
                if not self._without(request, "lookup", error):
                    raise
                return      # ordinary steps go on
            decision = self._choose_speculative(request, proposal, verification)
            if decision is None or request.cancelled:
                return
            session.commit(verification, *decision)
        finally:
            session.close()
        request.draft_tokens_produced += len(copied)
        self._publish_speculative(request, proposal, decision)
        request.speculative_pending = None
        request.lookup.settle(request.output_tokens[before:], len(copied), len(copied) + 1)

    @staticmethod
    def _failure_report(execution, error, before=None):
        """What the execution can prove about this failure (`FailureReport`). One that says nothing has proven nothing."""
        ask = getattr(execution, "failure_report", None)
        if callable(ask):
            return ask(error, before)
        classify = getattr(execution, "failure_scope_for", None)
        return FailureReport(BatchFailureScope(classify(error) if callable(classify) else getattr(execution, "failure_scope", "preparation")),
                             f"{type(error).__name__}: {error}")

    def _without(self, request, feature, error):
        """End an optional ``feature`` of this request, lookup or drafting, that its execution refused before it began anything. The rest of
        the request goes on, with the same text: both only propose tokens. It keeps its slot and its place among the others (`_plan`), and
        does not try the feature again, also after it was parked. False: nobody can prove that nothing began."""
        execution = request.deployment.execution
        if not self._failure_report(execution, error).refused:
            return False
        if feature == "drafting":
            session, request.speculative_session, request.speculative_pending = request.speculative_session, None, None
            session.close()
        request.lookup = None
        request.declined |= {feature, "lookup"}
        what = {"drafting": "speculative decoding"}.get(feature, feature)
        short = isinstance(error, (MemoryError, MemoryLimitError))
        logger.warning("#%04d  %s\nContinuing %s.", request.number, f"Insufficient memory for {what}." if short else f"{what.capitalize()} stopped for this request.",
                       "with ordinary decoding" if feature == "drafting" else "without it")
        logger.debug("#%04d goes on without %s: %s", request.number, feature, error)
        self.recoveries[f"without {feature}"] += 1
        return True

    def _commit_speculative(self, request, proposal, verification, ahead=None):
        decision = self._choose_speculative(request, proposal, verification)
        if decision is None or request.cancelled:
            return
        request.speculative_session.commit(verification, *decision)
        if ahead is not None and decision[2]:
            ahead(request, decision[0])
        self._publish_speculative(request, proposal, decision)

    def _choose_speculative(self, request, proposal, verification, sampled=None):
        policy = request.policy
        remaining = policy.max_tokens - len(request.output_tokens)
        greedy=getattr(verification,'greedy_tokens',None)
        visible, stopping = [], False
        if greedy is not None and request.sampler.can_reuse_argmax:
            if len(greedy)!=len(proposal.tokens)+1:
                raise RuntimeError('verification returned the wrong number of target argmax ids')
            # Resolve the accepted prefix and terminal extent together. Target
            # IDs already satisfy this neutral greedy policy; never scan or
            # construct a speculative suffix beyond the request's stop/budget.
            accepted = row = 0
            while row is not None and len(visible) < remaining:
                token = int(greedy[row])
                row = proposal.follow(row, token)
                accepted += row is not None
                visible.append(token)
                stopping = self._token_stops(request, token, count_output=False)
                if stopping:
                    break
        else:
            with _choosing:
                committed, accepted = sampled if sampled is not None else request.sampler.verify(
                    verification.scores, request.verification_history, list(proposal.tokens),
                    proposal.draft_probabilities, **({"follow": proposal.follow} if proposal.tree else {}),
                )
            if not request.cancelled:
                for token in committed[:remaining]:
                    visible.append(int(token))
                    if self._token_stops(request, token, count_output=False):
                        stopping = True
                        break
        if request.cancelled:
            request.finish(RequestStatus.CANCELLED)
            return
        if not visible:
            raise RuntimeError("speculative verification emitted no target token")
        cut = self._trigger_end(self._lanes[id(request.deployment.execution)], request, visible)
        if cut < len(visible):
            visible, stopping, accepted = visible[:cut], False, min(accepted, cut - 1)
        continuing = not stopping and len(request.output_tokens) + len(visible) < policy.max_tokens
        return visible, min(accepted, len(visible)), continuing

    @staticmethod
    def _triggered(lane, request, visible=()):
        """Whether the state behind all but the last of the tokens ``visible``, or behind the whole text without them, is one to keep because the
        token before it is one of `token_ids`. A state is kept once such a token of the answer is consumed, at exactly that position."""
        if not lane.checkpoint_token_ids:
            return False
        before = visible[-2:-1] or request.output_tokens[-1:]
        return bool(before) and before[0] in lane.checkpoint_token_ids

    @staticmethod
    def _trigger_end(lane, request, visible):
        """How many tokens of a verified round to commit. Behind a token of `token_ids` a round commits one more, which is pending then: the state
        behind the trigger is the committed one, and it exists only between two rounds. The tokens left out are verified again."""
        if lane.checkpoint_token_ids:
            before = request.output_tokens[-1:]
            for at, token in enumerate(visible, 1):
                if before and before[0] in lane.checkpoint_token_ids:
                    return at
                before = (token,)
        return len(visible)

    def _publish_speculative(self, request, proposal, decision, held=False):
        if request.cancelled:
            request.finish(RequestStatus.CANCELLED)
            return
        visible, accepted, continuing = decision
        lane = self._lanes[id(request.deployment.execution)]
        triggered = self._triggered(lane, request, visible)
        request.speculative_rounds += 1
        request.speculative_proposed += len(proposal.tokens)
        request.speculative_accepted += min(accepted, len(visible))
        request.speculative_emitted += len(visible)
        for token in visible:
            request.emit_token(token, held)
        if self._rounds is not None:
            self._rounds.commit(request.slot, len(proposal.tokens), min(accepted, len(visible)), len(visible), getattr(proposal, "tree", 0))
        request.speculative_pending = visible[-1]
        if triggered:
            position = request.history_length - 1       # the last token is pending
            self._publish_checkpoint(lane, request, request.cache_tokens(position), position)
        if not continuing:
            self._complete_or_finalize(lane, request)
        elif not triggered and lane.checkpoint_interval:
            # The last emitted token is pending for the next verifier call.
            self._publish_periodic_decode(lane, request, request.history_length - 1, len(visible))

    @staticmethod
    def _wait_completion(completion):
        if completion is None:
            return
        for name in ("wait", "synchronize", "result"):
            method = getattr(completion, name, None)
            if callable(method):
                method()
                return
        raise TypeError("backend completion object has no wait operation")

    def _publish_prefill_checkpoint(self, lane, request, previous, final):
        position = request.prompt_position
        branch = position == request.checkpoint_branch
        interval = lane.checkpoint_interval
        periodic = interval and previous // interval < position // interval
        boundary = final and "prefill_end" in lane.checkpoint_boundaries
        if branch or boundary or periodic:
            self._publish_checkpoint(lane, request, request.cache_tokens(position), position,
                                     periodic=bool(periodic and not branch and not boundary))

    def _publish_periodic_decode(self, lane, request, position, count):
        interval = lane.checkpoint_interval
        if interval and (position - count) // interval < position // interval:
            self._publish_checkpoint(lane, request, request.cache_tokens(position), position, periodic=True)

    def _publish_checkpoint(self, lane, request, tokens, position, periodic=False):
        """Keep the state behind the first ``position`` committed tokens under their key ``tokens``."""
        identity, pool = self._prefix_identity(lane, request), lane.state_pool
        if self.prefixes.keep(identity, tokens):
            return
        checkpoint = self._save(lane, request, position)
        if checkpoint is not None:
            self.prefixes.publish(identity, tokens, checkpoint, pool.checkpoint_budget, periodic=periodic, owner=id(pool), held=self._parked(pool))

    def _save(self, lane, request, position):
        """A checkpoint within the allowance of its pool: older kept states make room before anything is copied. None if it cannot fit."""
        pool, slot, budget = lane.state_pool, request.slot, lane.state_pool.checkpoint_budget
        place = self._prefix_identity(lane, request), request.cache_tokens(position)
        parked = self._parked(pool)
        if budget is not None and pool.checkpoint_bytes(slot) is not None and not self.prefixes.make_room(
                *place, lambda: pool.checkpoint_bytes(slot), budget, id(pool), parked):
            return None
        checkpoint = pool.checkpoint(slot, int(position), request.history)
        if checkpoint is None or budget is None:
            return checkpoint
        fits = self.prefixes.make_room(*place, lambda: self._measured(checkpoint, pool), budget, id(pool), parked)
        return checkpoint if fits else None

    def _measured(self, checkpoint, pool):
        """(bytes, bytes that no other kept state of the pool holds) of a checkpoint that is made."""
        parked = self._parked(pool)
        return checkpoint.size_bytes, (self.prefixes.retained_bytes(id(pool), (*parked, checkpoint))
                                       - self.prefixes.retained_bytes(id(pool), parked))

    def _parked(self, pool):
        """The kept states of requests that gave up their slot. They count until the request goes on or ends."""
        return [request.parked for lane in self._lanes.values() if lane.state_pool is pool
                for request in lane.waiting if request.parked is not None]

    def _complete_or_finalize(self, lane, request):
        if "turn_end" in lane.checkpoint_boundaries:
            if request.speculative_session is not None:
                request.speculative_session.close()
                request.speculative_session = None
            request.finalize_turn = True
        else:
            request.finish()

    @staticmethod
    def _token_stops(request, token, *, count_output=True):
        if count_output and len(request.output_tokens) >= request.policy.max_tokens:
            return True
        return token in request.policy.stop_token_ids or (
            not request.policy.ignore_eos and request.deployment.processor.is_eos(token)
        )

    def _execute(self, batch):
        if batch.requests[0].speculative_session is not None or batch.plan.operation is Operation.VERIFY:
            self._execute_speculative_batch(batch)
        else:
            self._execute_batch(batch)

    @staticmethod
    def _work_mark(execution):
        mark = getattr(execution, "work_mark", None)
        return mark() if callable(mark) else None

    def _execute_apart(self, work, error, mark):
        """A step of several requests was refused before any of it began: run each request alone, once, so that only one that is itself refused
        ends. False if something had begun."""
        execution = work.plan.execution
        report = self._failure_report(execution, error, mark)
        if not report.harmless or self._work_mark(execution) != mark or not isinstance(error, (ValueError, MemoryError, MemoryLimitError, ResizeRefused)):
            return False
        if report.refused:
            logger.warning("a step of %d requests was refused before it began (%s): each runs alone", len(work.requests), error)
        else:           # an invalid step: whoever caused it fails alone. If nobody does, the engine composed it wrongly
            logger.error("a step of %d requests was invalid (%s): each runs alone", len(work.requests), error)
        self.recoveries["batch run apart"] += 1
        for request, item in zip(work.requests, work.plan.items):
            if request.terminal:
                continue
            alone = WorkBatch(replace(work.plan, items=(item,), token_count=item.token_count, lease=None),
                              _rows_of(work.execution_batch, request.slot), (request,))
            mark = self._work_mark(execution)
            try:
                self._execute(alone)
            except BaseException as own:
                self._fail_batch(alone, own, mark)
        return True

    def _fail_batch(self, work, error, before=None):
        scope = self._failure_report(work.plan.execution, error, before).scope
        affected = list(work.requests)
        if scope is BatchFailureScope.PREPARATION:
            identity = getattr(work.plan.execution, "preparation_identity", None)
            if identity is None:
                affected = [request for request in self._requests.values()
                            if request.deployment.execution is work.plan.execution]
            else:
                affected = [request for request in self._requests.values()
                            if getattr(request.deployment.execution,
                                       "preparation_identity", None) == identity]
        failure = _execution_failure(error)
        if work.plan.operation is Operation.FINALIZE:       # only a kept state is missing, not a token of the answer
            for request in work.requests:
                request.finish()
        for request in affected:
            request.finish(RequestStatus.FAILED, failure)

    @staticmethod
    def _record_failure(lane, error, before=None):
        """An error outside a step, for example while a slot is taken or returned. The execution decides whether it can go
        on; if not, later requests are refused. ``before``: its mark ahead of the call, without which it assumes the worst."""
        record = getattr(lane.execution, "record_failure", None)
        if callable(record):
            record(error) if before is None else record(error, before)

    def _reap_cancellations(self):
        for lane in self._lanes.values():
            for request in list(lane.waiting):
                if request.terminal:
                    lane.waiting.remove(request)
                    self._forget(request)
                elif request.cancelled:
                    lane.waiting.remove(request)
                    request.finish(RequestStatus.CANCELLED)
                    self._forget(request)
            for request in lane.running:
                if request.cancelled and not request.terminal:
                    request.finish(RequestStatus.CANCELLED)
            self._release_terminal(lane)

    def _release_terminal(self, lane):
        for request in list(lane.running):
            if not request.terminal:
                continue
            lane.running.remove(request)
            self._retire(lane, request)

    def _retire(self, lane, request):
        """Give back what a finished request holds. A failure here is the engine's, not the request's: it is recorded and the slot stays taken."""
        if request.speculative_session is not None:
            try:
                request.speculative_session.close()
            except BaseException as error:
                self._record_failure(lane, error)
            request.speculative_session = None
        released = True
        if request.slot is not None:
            try:
                lane.state_pool.release(request.slot)
            except BaseException as error:      # the slot stays taken: nobody may use it again
                released = False
                self._record_failure(lane, error)
            request.slot = None
        self._forget(request, released)

    def _forget(self, request, released=True):
        """The last use of a request: no step reads its images any more, unless its slot could not be released."""
        self._requests.pop(request.id, None)
        share, request.media, request.media_share = request.media_share, None, None
        if share is not None:
            share.release() if released else share.strand()


__all__ = ["ContinuousBatchScheduler", "SchedulerStalled", "SchedulerUnavailable"]
