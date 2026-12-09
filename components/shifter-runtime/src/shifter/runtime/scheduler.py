"""Conventional continuous batching across recipe-selected executions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import threading
import time
from typing import Any

import numpy as np

from shifter.recipes.contracts import BatchFailureScope, ExecutionBatch, DecodeToken
from shifter.processing.sampling import GenerationSampler
from .planning import Operation, StepPlan, WorkBatch, WorkItem
from .requests import Request, RequestStatus, Started, Terminal, Token
from .resources import ResourceCoordinator
from .state import PrefixIdentity, PrefixIndex, SequenceStatePool


_AUTO_MIXED_PREFILL_TOKENS = 512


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
    waiting: deque = field(default_factory=deque)
    running: list = field(default_factory=list)
    iteration: int = 0
    cursor: int = 0


@dataclass(frozen=True)
class ServingSnapshot:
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


class ContinuousBatchScheduler:
    """One machine-wide scheduler with recipe-neutral execution lanes.

    A lane is one loaded logical execution. The worker serializes backend calls
    across lanes while forming multi-sequence batches within a lane. Recipe
    resources remain the authority for physical sequence admission.
    """

    def __init__(self, deployments):
        self._condition = threading.Condition(threading.RLock())
        self._lanes: dict[int, _Lane] = {}
        self._lane_order = deque()
        self._requests: dict[str, Request] = {}
        self._closing = False
        self._cancelling = False
        self._submitted = self._prefill = self._reused = self._decode = 0
        self._prefill_seconds = 0.0
        self._prefill_in_flight = False
        self._proposed = self._accepted = 0
        self.resources = ResourceCoordinator()
        prefix_capacity = 0
        slot_limits = {}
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
            pool = SequenceStatePool(resources)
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

    def submit(self, deployment, tokens, policy, cancellation=None):
        request = Request(deployment, tuple(int(x) for x in tokens), policy, cancellation)
        with self._condition:
            if self._closing:
                raise RuntimeError("scheduler is closed")
            if self._cancelling:
                request.cancel()
                request.finish(RequestStatus.CANCELLED)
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

    def cancel_pending(self):
        with self._condition:
            self._cancelling = True
            for request in self._requests.values():
                request.cancel()
            self._condition.notify_all()

    def idle(self):
        with self._condition:
            return all(not lane.waiting and not lane.running for lane in self._lanes.values())

    def close(self):
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        self._thread.join()

    def snapshot(self):
        with self._condition:
            return {
                "waiting": sum(len(x.waiting) for x in self._lanes.values()),
                "running": sum(len(x.running) for x in self._lanes.values()),
                "lanes": len(self._lanes),
                "resources": self.resources.statistics(),
                "prefixes": self.prefixes.statistics(),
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
                self._slots,
            )

    def _run(self):
        while True:
            with self._condition:
                self._reap_cancellations()
                if self._closing and self.idle():
                    return
                lane = self._next_lane()
                if lane is None:
                    self._condition.wait(.05)
                    continue
                try:
                    self._admit(lane)
                    batch = self._plan(lane)
                except BaseException as error:
                    affected = [*lane.running, *lane.waiting]
                    for request in affected:
                        request.finish(RequestStatus.FAILED, error)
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
            decoding = operation in (Operation.DECODE, Operation.VERIFY)
            if decoding:
                before = sum(len(request.output_tokens) for request in batch.requests)
                if operation is Operation.VERIFY:
                    proposed = sum(request.draft_tokens_produced for request in batch.requests)
                    accepted = sum(request.speculative_accepted for request in batch.requests)
            prefill_started = time.monotonic() if prefilling else None
            prefill_seconds = 0.0
            try:
                if batch.requests[0].speculative_session is not None:
                    self._execute_speculative_batch(batch)
                else:
                    self._execute_batch(batch)
            except BaseException as error:
                self._fail_batch(batch, error)
            else:
                if prefill_started is not None:
                    prefill_seconds = time.monotonic() - prefill_started
            finally:
                with self._condition:
                    if prefilling:
                        self._prefill_in_flight = False
                        if prefill_seconds > 0:
                            self._prefill += batch.plan.token_count
                            self._prefill_seconds += prefill_seconds
                    if decoding:
                        self._decode += sum(len(r.output_tokens) for r in batch.requests) - before
                        if operation is Operation.VERIFY:
                            self._proposed += sum(r.draft_tokens_produced for r in batch.requests) - proposed
                            self._accepted += sum(r.speculative_accepted for r in batch.requests) - accepted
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
                previous = len(request.output_tokens)
                self._execute_batch(batch)
                with self._condition:
                    self._decode += len(request.output_tokens) - previous
                if request.terminal or request.cancelled:
                    break
                if lane.max_sequences > 1 and lane.waiting:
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
        budget = getattr(resources, "checkpoint_byte_budget", None)
        parked_bytes = sum(item.parked.size_bytes for item in lane.waiting if item.parked is not None)
        if budget is not None and parked_bytes >= budget:
            return False
        # Let a new request proceed under page pressure while preserving the existing
        # request's sampler and pending token. Each request is parked at most once.
        for victim in reversed(lane.running):
            if (victim.cancelled or victim.terminal or victim.finalize_turn or victim.preemptions
                    or not victim.output_tokens or not can_park(victim.slot, tokens)):
                continue
            frontier = resources.frontiers()[victim.slot]
            checkpoint = lane.state_pool.checkpoint(victim.slot, frontier)
            if checkpoint is None or (budget is not None and parked_bytes + checkpoint.size_bytes > budget):
                continue
            if victim.speculative_session is not None:
                victim.speculative_session.close()
                victim.speculative_session = None
            lane.state_pool.release(victim.slot)
            victim.slot = None
            victim.parked = checkpoint
            victim.preemptions += 1
            victim.status = RequestStatus.WAITING
            lane.running.remove(victim)
            lane.waiting.append(victim)
            return True
        return False

    def _admit(self, lane):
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
                self._requests.pop(request.id, None)
                continue
            if request.cancelled:
                lane.waiting.popleft()
                request.finish(RequestStatus.CANCELLED)
                self._requests.pop(request.id, None)
                continue
            tokens = len(request.input_tokens) + request.policy.max_tokens
            try:
                slot = lane.state_pool.allocate(tokens)
                if slot is None and self._park_for_admission(lane, request, tokens):
                    slot = lane.state_pool.allocate(tokens)
            except ValueError as error:
                lane.waiting.popleft()
                request.finish(RequestStatus.FAILED, error)
                self._requests.pop(request.id, None)
                continue
            if slot is None:
                return
            lane.waiting.popleft()
            request.slot = slot
            resuming = request.parked is not None
            try:
                if resuming:
                    lane.state_pool.restore(slot, request.parked)
                    request.parked = None
                else:
                    checkpoint, divergence = self.prefixes.match(lane.prefix_identity, request.input_tokens)
                    if lane.checkpoint_interval:
                        request.checkpoint_branch = divergence
                    if checkpoint is not None:
                        lane.state_pool.restore(slot, checkpoint)
                        request.prompt_position = checkpoint.position
                        request.cached_prompt_tokens = checkpoint.position
                speculation = lane.speculation
                if speculation is not None:
                    request.speculative_session = speculation.admit(request.slot)
                    if resuming and request.speculative_pending is not None:
                        request.speculative_session.accept_initial(request.speculative_pending)
                    request.speculative_method = f"{getattr(speculation, 'method', 'mtp')}{int(speculation.depth)}"
            except BaseException as error:
                try:
                    if request.speculative_session is not None:
                        request.speculative_session.close()
                finally:
                    request.speculative_session = None
                    lane.state_pool.release(request.slot)
                request.slot = None
                request.finish(RequestStatus.FAILED, error)
                self._requests.pop(request.id, None)
                continue
            lane.running.append(request)
            if resuming:
                request.status = RequestStatus.RUNNING
            else:
                self._reused += request.cached_prompt_tokens
                request.emit_started()

    def _plan(self, lane):
        # A sole live request takes the single-token path. With several slots it yields
        # to the batched path as soon as another request waits.
        if len(lane.running) == 1 and (lane.max_sequences == 1 or not lane.waiting):
            request = lane.running[0]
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
        speculative = [x for x in live if x.speculative_session is not None]
        if speculative:
            start = lane.cursor % len(speculative)
            request = speculative[start]
            lane.cursor += 1
            # Bound each admitted request's prefill wait independently of the
            # ready decode batch size. Keep the same round-robin request turn.
            if (request.prompt_position == len(request.input_tokens)
                    and request.speculative_pending is not None):
                ordered = speculative[start:] + speculative[:start]
                batched = self._plan_speculative_verification(lane, ordered)
                if batched is not None:
                    return batched
            if request.prompt_position < len(request.input_tokens):
                remaining = len(request.input_tokens) - request.prompt_position
                if not lane.chunked_prefill and remaining > lane.max_batch_tokens:
                    request.finish(RequestStatus.FAILED, ValueError(
                        "unchunked prefill exceeds max_batch_tokens"
                    ))
                    return None
                decode_ready = any(x.speculative_pending is not None for x in speculative)
                budget = self._prefill_budget(lane, decode_ready)
                chunk = lane.prefill_chunk_size or budget
                count = self._checkpoint_chunk(lane, request, min(remaining, chunk, budget)) if lane.chunked_prefill else remaining
                final = request.prompt_position + count == len(request.input_tokens)
                operation, start = Operation.PREFILL, request.prompt_position
            else:
                remaining = request.policy.max_tokens - len(request.output_tokens)
                count = min(request.speculative_session.depth,
                            max(0, remaining - 1)) + 1
                final, operation, start = True, Operation.VERIFY, request.history_length - 1
                if count > lane.max_batch_tokens:
                    request.finish(RequestStatus.FAILED, ValueError(
                        "speculative verification exceeds max_batch_tokens"
                    ))
                    return None
            plan = StepPlan(lane.execution, operation,
                            (WorkItem(request.id, start, count, final),), count)
            return WorkBatch(plan, None, (request,))
        finalizing = [x for x in live if x.finalize_turn]
        if finalizing:
            request = finalizing[lane.cursor % len(finalizing)]
            lane.cursor += 1
            position = request.history_length - 1
            item = WorkItem(request.id, position, 1, False)
            plan = StepPlan(lane.execution, Operation.FINALIZE, (item,), 1)
            batch = ExecutionBatch(
                np.asarray([request.output_tokens[-1]], np.int32),
                np.asarray([position], np.int32),
                np.asarray([request.slot], np.int32), np.zeros(1, np.int8),
            )
            return WorkBatch(plan, batch, (request,))
        prefill = [x for x in live if x.prompt_position < len(x.input_tokens)]
        decode = [x for x in live if x.prompt_position == len(x.input_tokens)]
        # Decode receives low latency; one in four contested iterations advances
        # prompt work so a steady decode stream cannot starve admission.
        use_prefill = bool(prefill) and (not decode or lane.iteration % 4 == 3)
        lane.iteration += 1
        if use_prefill:
            return self._plan_prefill(lane, prefill, self._prefill_budget(lane, bool(decode)))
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
    def _checkpoint_chunk(lane, request, count):
        position = request.prompt_position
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
        ordered = requests[lane.cursor % len(requests):] + requests[:lane.cursor % len(requests)]
        for request in ordered:
            remaining = len(request.input_tokens) - request.prompt_position
            if not lane.chunked_prefill and remaining > budget:
                if remaining > lane.max_batch_tokens:
                    request.finish(RequestStatus.FAILED, ValueError(
                        "unchunked prefill exceeds max_batch_tokens"
                    ))
                continue
            count = self._checkpoint_chunk(lane, request, min(remaining, chunk, budget)) if lane.chunked_prefill else remaining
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
        lane.cursor += len(selected)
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
        start = lane.cursor % len(requests)
        ordered = (requests[start:] + requests[:start])[:count]
        lane.cursor += count
        items, tokens, positions, sequences = [], [], [], []
        for request in ordered:
            token = request.output_tokens[-1]
            position = len(request.input_tokens) + len(request.output_tokens) - 1
            tokens.append(token); positions.append(position); sequences.append(request.slot)
            items.append(WorkItem(request.id, position, 1, True))
        plan = StepPlan(lane.execution, Operation.DECODE, tuple(items), count)
        request_argmax = count == 1 and getattr(ordered[0].sampler, "can_reuse_argmax", False)
        batch = ExecutionBatch(
            np.asarray(tokens, np.int32), np.asarray(positions, np.int32),
            np.asarray(sequences, np.int32), np.ones(count, np.int8),
            request_argmax=request_argmax, return_scores=not request_argmax,
        )
        return WorkBatch(plan, batch, tuple(ordered))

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
            remaining = request.policy.max_tokens - len(request.output_tokens)
            proposal_count = min(request.speculative_session.depth,
                                 max(0, remaining - 1))
            count = proposal_count + 1
            if count < 2:
                # A request with one token left has nothing to draft. It takes the
                # single-request path on its own turn instead of a batched window.
                if request is requests[0]:
                    return None
                continue
            if window is not None and count != window:
                continue
            if count > budget:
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
        reservations = [lane.state_pool.reserve(request.slot, item.token_start,
                                                 item.token_count)
                        for request, item in zip(work.requests, work.plan.items)]
        lease = work.plan.lease
        if lease is None:
            estimate = work.plan.execution.estimate(work) if callable(
                getattr(work.plan.execution, "estimate", None)) else {
                    "tokens": work.plan.token_count, "sequences": len(work.requests),
                }
            lease = self.resources.acquire(work.plan.execution, len(work.requests),
                                           work.plan.token_count, estimate)
        try:
            result = work.plan.execution.execute_batch(work.execution_batch)
            self._wait_completion(getattr(result, "completion", None))
            for reservation in reservations:
                lane.state_pool.commit(reservation)
        except BaseException:
            for reservation in reservations:
                lane.state_pool.rollback(reservation)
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
        score = 0
        for request, item in zip(work.requests, work.plan.items):
            if request.cancelled:
                request.finish(RequestStatus.CANCELLED)
                score += int(item.output)
                continue
            if work.plan.operation is Operation.PREFILL:
                previous = request.prompt_position
                request.prompt_position += item.token_count
                self._publish_prefill_checkpoint(lane, request, previous, item.output)
            if work.plan.operation is Operation.FINALIZE:
                self._publish_checkpoint(lane, request, request.history,
                                         request.history_length)
                request.finalize_turn = False
                request.finish()
                continue
            if item.output:
                if work.plan.operation is Operation.PREFILL:
                    request.prefill_finished_at = time.monotonic()
                elif (request.output_tokens
                      and request.output_tokens[-1] in lane.checkpoint_token_ids):
                    consumed = request.history
                    self._publish_checkpoint(lane, request, consumed,
                                             len(consumed))
                elif work.plan.operation is Operation.DECODE:
                    self._publish_periodic_decode(lane, request, request.history_length, 1)
                if greedy is not None and request.sampler.can_reuse_argmax:
                    token = int(greedy[score])
                else:
                    token = request.sampler.sample(result.scores[score], request.verification_history)
                score += 1
                request.emit_token(token)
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
                self._execute_speculative(work.requests[0], work.plan)
                return
            sessions = tuple(request.speculative_session for request in work.requests)
            pending = tuple(request.speculative_pending for request in work.requests)
            counts = tuple(min(session.depth, max(0, request.policy.max_tokens - len(request.output_tokens) - 1))
                           for session, request in zip(sessions, work.requests))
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

    def _execute_speculative(self, request, plan):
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
            self._publish_prefill_checkpoint(lane, request, item.token_start, item.output)
            if not item.output:
                return
            token = request.sampler.sample(scores, request.history)
            request.sampler.prepare_speculation(session.depth, session.vocabulary)
            session.accept_initial(token)
            request.speculative_pending = token
            request.prefill_finished_at = time.monotonic()
            request.emit_token(token)
            request.speculative_emitted += 1
            if self._token_stops(request, token):
                self._complete_or_finalize(lane, request)
            return
        remaining = policy.max_tokens - len(request.output_tokens)
        count = min(session.depth, max(0, remaining - 1))
        combined = getattr(session, 'propose_verify', None)
        if combined is None:
            proposal = session.propose(request.speculative_pending, count, request.sampler)
            request.draft_tokens_produced += len(proposal.tokens)
            verification = session.verify(proposal)
        else:
            proposal, verification = combined(request.speculative_pending, count, request.sampler)
            request.draft_tokens_produced += len(proposal.tokens)
        self._commit_speculative(request, proposal, verification)

    def _commit_speculative(self, request, proposal, verification):
        decision = self._choose_speculative(request, proposal, verification)
        if decision is None or request.cancelled:
            return
        request.speculative_session.commit(verification, *decision)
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
            accepted = 0
            for index in range(min(len(greedy), remaining)):
                token = int(greedy[index])
                matched = index < len(proposal.tokens) and token == proposal.tokens[index]
                accepted += int(matched)
                visible.append(token)
                stopping = self._token_stops(request, token, count_output=False)
                if stopping or not matched:
                    break
        else:
            committed, accepted = sampled if sampled is not None else request.sampler.verify(
                verification.scores, request.verification_history, list(proposal.tokens),
                proposal.draft_probabilities,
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
        continuing = not stopping and len(request.output_tokens) + len(visible) < policy.max_tokens
        return visible, min(accepted, len(visible)), continuing

    def _publish_speculative(self, request, proposal, decision):
        if request.cancelled:
            request.finish(RequestStatus.CANCELLED)
            return
        visible, accepted, continuing = decision
        request.speculative_rounds += 1
        request.speculative_proposed += len(proposal.tokens)
        request.speculative_accepted += min(accepted, len(visible))
        request.speculative_emitted += len(visible)
        for token in visible:
            request.emit_token(token)
        request.speculative_pending = visible[-1]
        lane = self._lanes[id(request.deployment.execution)]
        if not continuing:
            self._complete_or_finalize(lane, request)
        elif lane.checkpoint_interval:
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
            self._publish_checkpoint(lane, request, request.input_tokens[:position], position,
                                     periodic=bool(periodic and not branch and not boundary))

    def _publish_periodic_decode(self, lane, request, position, count):
        interval = lane.checkpoint_interval
        if interval and (position - count) // interval < position // interval:
            self._publish_checkpoint(lane, request, request.history[:position], position, periodic=True)

    def _publish_checkpoint(self, lane, request, tokens, position, periodic=False):
        checkpoint = lane.state_pool.checkpoint(request.slot, int(position))
        if checkpoint is not None:
            budget = getattr(lane.state_pool.resources, "checkpoint_byte_budget", None)
            self.prefixes.publish(lane.prefix_identity, tokens, checkpoint, budget, periodic=periodic)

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

    def _fail_batch(self, work, error):
        classify = getattr(work.plan.execution, "failure_scope_for", None)
        scope = (BatchFailureScope(classify(error)) if callable(classify) else
                 BatchFailureScope(getattr(work.plan.execution,
                                           "failure_scope", "preparation")))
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
        for request in affected:
            request.finish(RequestStatus.FAILED, error)

    def _reap_cancellations(self):
        for lane in self._lanes.values():
            for request in list(lane.waiting):
                if request.terminal:
                    lane.waiting.remove(request)
                    self._requests.pop(request.id, None)
                elif request.cancelled:
                    lane.waiting.remove(request)
                    request.finish(RequestStatus.CANCELLED)
                    self._requests.pop(request.id, None)
            for request in lane.running:
                if request.cancelled and not request.terminal:
                    request.finish(RequestStatus.CANCELLED)
            self._release_terminal(lane)

    def _release_terminal(self, lane):
        for request in list(lane.running):
            if not request.terminal:
                continue
            if request.speculative_session is not None:
                try:
                    request.speculative_session.close()
                except BaseException:
                    pass
                request.speculative_session = None
            if request.slot is not None:
                lane.state_pool.release(request.slot)
                request.slot = None
            lane.running.remove(request)
            self._requests.pop(request.id, None)


__all__ = ["ContinuousBatchScheduler"]
