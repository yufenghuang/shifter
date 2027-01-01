"""Shared recipe preparation and mode-bound execution lifecycle.

This module contains no model arithmetic. It owns logical execution views,
shared preparation health and batch/speculative failure boundaries.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping
from contextlib import suppress
from threading import RLock
from traceback import clear_frames, format_tb
from typing import Any

from shifter.runtime.cleanup import add_note, attempt, note
from shifter.runtime.memory import MemoryLimitError
from shifter.runtime.regions import ResizeRefused
from shifter.recipes.contracts import (
    BatchFailureScope,
    DecodeToken,
    ExecutionQuarantinedError,
    FailureReport,
    OperationRefused,
)

logger = logging.getLogger(__name__)
MEMORY_ERRORS = MemoryError, MemoryLimitError, ResizeRefused


class BoundExecution:
    """A logical-model view over one shared prepared backend execution."""

    def __init__(self, owner: "SharedPreparedRecipe", mode: str):
        self._owner = owner
        self._execution = owner.execution
        self.mode = mode
        self.context_size = int(self._execution.context_size)
        self.resources = getattr(
            self._execution,
            "resources",
            getattr(getattr(self._execution, "program", None), "resources", None),
        )
        self.state_pool = self.resources
        self.failure_scope = owner.failure_scope
        self._capabilities = dict(self._execution.capabilities(mode))
        # An execution's `speculation`, whatever drafts. Recipes older than that name call it `mtp`.
        speculative = getattr(self._execution, "speculation", None) or getattr(self._execution, "mtp", None)
        self._speculation = None if speculative is None else BoundSpeculation(self, speculative)
        self.candidate_width = int(getattr(self._execution, "candidate_width", 0))
        self.batch_argmax = bool(getattr(self._execution, "batch_argmax", False))
        self.supports_decode_token = callable(getattr(self._execution, "execute_token", None))
        self._closed = False

    @property
    def preparation_identity(self):
        return id(self._owner)

    def _open(self):
        if self._closed or self._owner.closed:
            raise RuntimeError("loaded execution is closed")
        if self._owner.quarantined:
            raise ExecutionQuarantinedError(
                f"loaded execution is quarantined: {self._owner.quarantine_reason}"
            )

    def execute_batch(self, batch):
        self._open()
        return self._owner.run(self._execute, batch)

    def _execute(self, batch):
        if isinstance(batch, DecodeToken):
            return self._execution.execute_token(batch, mode=self.mode)
        execute = getattr(self._execution, "execute_batch", None)
        if callable(execute):
            return execute(batch, mode=self.mode)
        program = getattr(self._execution, "program", None)
        execute_mode = getattr(program, "execute_mode", None)
        if callable(execute_mode):
            return execute_mode(batch, self.mode)
        raise NotImplementedError(
            "prepared backend has not migrated to the common batch boundary"
        )

    def compatibility_key(self, operation, work=None):
        """Stable batching key; model code does not participate in scheduling."""
        del work
        value = getattr(operation, "value", operation)
        state_format = self._capabilities.get("state_format", "default")
        return (self.preparation_identity, self.mode, str(value), state_format)

    def estimate(self, work):
        plan = getattr(work, "plan", work)
        return {
            "tokens": int(getattr(plan, "token_count", 0)),
            "sequences": len(getattr(plan, "items", ())),
        }

    def speculation(self):
        self._open()
        return self._speculation

    def drafter_record(self):
        """What the bound drafter is, as it says itself; {} without one."""
        self._open()
        record = getattr(self._execution, "drafter_record", None)
        return dict(record() or {}) if self._speculation is not None and callable(record) else {}

    def verifier(self):
        """Verifies tokens from outside a drafter: the speculation if there is one, else what the target alone offers, or None."""
        self._open()
        if self._speculation is not None:
            return self._speculation
        implementation = getattr(self._execution, "verifier", None)
        return None if implementation is None else BoundSpeculation(self, implementation)

    def create_sampler(self, policy):
        """Let a backend handle its scores through the shared request policy."""
        factory = getattr(self._execution, "create_sampler", None)
        if callable(factory):
            self._open()
            return factory(policy)
        return None

    def capabilities(self, mode=None):
        if self._closed or self._owner.closed:
            raise RuntimeError("loaded execution is closed")
        if mode is not None and mode != self.mode:
            raise ValueError("request cannot inspect another execution mode")
        return dict(self._capabilities)

    def memory_statistics(self):
        self._open()
        inspect = getattr(self._execution, "memory_statistics", None)
        result = {} if not callable(inspect) else dict(inspect())
        pool_stats = getattr(self.resources, "statistics", None)
        if callable(pool_stats):
            result.setdefault("resource_pool", pool_stats())
        return self._owner.add_grants(result)

    def observed_bindings(self):
        inspect = getattr(self._execution, "observed_bindings", None)
        return inspect() if callable(inspect) else []

    def component_bindings(self):
        """Inspect the prepared composition without exposing mutable backend state."""
        self._open()
        inspect = getattr(self._execution, 'component_bindings', None)
        return {} if not callable(inspect) else inspect()

    def health(self):
        return self._owner.health()

    def check_usable(self):
        """Raise if no request can run here any more."""
        self._open()

    def record_failure(self, error, before=None):
        """An error outside `execute_batch` and speculation, such as one while a sequence slot changes hands. ``before``: the mark taken ahead of it."""
        return self._owner.record_batch_failure(error, before)

    def failure_report(self, error, before=None):
        return self._owner.failure_report(error, before)

    def work_mark(self):
        return self._owner.work_mark()

    @property
    def recoveries(self):
        return self._owner.recoveries

    def failure_scope_for(self, error):
        return self._owner.failure_report(error).scope

    def speculative_statistics(self):
        self._open()
        read = getattr(self._execution, "speculative_statistics", None)
        return None if not callable(read) else read()

    def benchmark_forward(self, *args):
        self._open()
        if len(args) == 3:
            mode, kind, token_count = args
            seed = 0
        elif len(args) == 4:
            mode, kind, token_count, seed = args
        else:
            raise TypeError("benchmark_forward expects kind, tokens and seed")
        if mode != self.mode:
            raise ValueError("benchmark cannot change a loaded execution's mode")
        return self._execution.benchmark_forward(mode, kind, token_count, seed)

    def close(self):
        self._closed = True


class BoundCompletion:
    """When every stage has committed a round. A failure found here fails the execution like any other."""

    def __init__(self, execution, completion):
        self._execution, self._completion = execution, completion

    def done(self):
        return self._completion.done()

    def result(self):
        return self._execution._owner.run(self._completion.result)


class BoundSpeculation:
    """Bind one shared recipe's speculative implementation to a logical mode."""

    def __init__(self, execution: BoundExecution, implementation: Any):
        self._execution = execution
        self._implementation = implementation
        self.method = getattr(self._implementation, 'method', 'mtp')
        self.depth = int(implementation.depth)
        self.external = getattr(implementation, "external", None)       # ExternalVerification, or None
        self.capacity = int(getattr(implementation, "capacity", 1))
        self.checkpoint_support = bool(getattr(implementation, "checkpoint_support", False))
        self.supports_batch_verification = callable(
            getattr(implementation, "verify_batch", None)
        )
        self.supports_batch_commit = callable(getattr(implementation, "commit_batch", None))
        # Rounds of disjoint sequences that overlap: begin_round / finish_round / commit_round (see MtpExecution).
        self.supports_overlapped_rounds = bool(getattr(implementation, "supports_overlapped_rounds", False))
        self.overlap_cohorts = int(getattr(implementation, "overlap_cohorts", 2)) if self.supports_overlapped_rounds else 2

    def admit(self, target_slot: int):
        self._execution._open()
        session = self._execution._owner.run(self._implementation.admit, target_slot, self._execution.mode)
        return BoundSpeculativeSession(self._execution, session, self.external)

    def verify_batch(self, sessions, proposals):
        self._execution._open()
        if not self.supports_batch_verification:
            raise NotImplementedError("speculative implementation is serial")
        native_sessions = tuple(
            session._session if isinstance(session, BoundSpeculativeSession) else session
            for session in sessions
        )
        return tuple(self._execution._owner.run(self._implementation.verify_batch, native_sessions, proposals))

    def propose_verify_batch(self, sessions, pending, counts, samplers):
        """Optional fused handoff; scheduling and target acceptance stay outside."""
        self._execution._open()
        operation = getattr(self._implementation, 'propose_verify_batch', None)
        if not callable(operation):
            proposals = tuple(session.propose(token, count, sampler)
                              for session, token, count, sampler in zip(sessions, pending, counts, samplers))
            return proposals, self.verify_batch(sessions, proposals)
        native_sessions = tuple(session._session if isinstance(session, BoundSpeculativeSession)
                                else session for session in sessions)
        return self._execution._owner.run(operation, native_sessions, pending, counts, samplers)

    def _native(self, sessions):
        return tuple(session._session if isinstance(session, BoundSpeculativeSession) else session
                     for session in sessions)

    def begin_round(self, sessions, pending, counts, samplers):
        self._execution._open()
        return self._execution._owner.run(self._implementation.begin_round, self._native(sessions), pending, counts, samplers)

    def finish_round(self, handle):
        self._execution._open()
        return self._execution._owner.run(self._implementation.finish_round, handle)

    def commit_round(self, sessions, verifications, decisions):
        self._execution._open()
        completion = self._execution._owner.run(self._implementation.commit_round, self._native(sessions), verifications, decisions)
        return None if completion is None else BoundCompletion(self._execution, completion)

    def abandon_rounds(self):
        return self._implementation.abandon_rounds()

    def flush_rounds(self):
        """Wait for the work of earlier rounds. A quarantined execution takes no new work, but what it has queued must end
        before anyone reuses or frees the slots and buffers of those rounds: this is the wait for it."""
        if self._execution._closed or self._execution._owner.closed:
            raise RuntimeError("loaded execution is closed")
        return self._execution._owner.run(self._implementation.flush_rounds)

    def commit_batch(self, sessions, verifications, decisions):
        self._execution._open()
        if not self.supports_batch_commit:
            raise NotImplementedError('speculative implementation has no batch commit')
        native_sessions = tuple(session._session if isinstance(session, BoundSpeculativeSession)
                                else session for session in sessions)
        return self._execution._owner.run(self._implementation.commit_batch, native_sessions, verifications, decisions)


class BoundSpeculativeSession:
    """Apply the preparation failure contract to speculative operations."""

    def __init__(self, execution: BoundExecution, session: Any, external=None):
        self._execution = execution
        self._session = session
        self.depth = int(session.depth)
        self.vocabulary = int(session.vocabulary)
        self.external = external

    def _call(self, name, *args):
        self._execution._open()
        return self._execution._owner.run(getattr(self._session, name), *args)

    def prefill(self, tokens):
        return self._call("prefill", tokens)

    def prefill_chunk(self, tokens, start, final):
        return self._call("prefill_chunk", tokens, start, final)

    def accept_initial(self, token):
        return self._call("accept_initial", token)

    def propose(self, pending, count, sampler):
        return self._call("propose", pending, count, sampler)

    def propose_verify(self,pending,count,sampler):
        """Forward a resident handoff, or compose the primitive transactions."""
        if callable(getattr(self._session,'propose_verify',None)):
            return self._call('propose_verify',pending,count,sampler)
        proposal=self.propose(pending,count,sampler)
        return proposal,self.verify(proposal)

    def begin_next(self, pending, count, sampler):
        """Start the coming `propose_verify` of these arguments beside the caller; False where the execution cannot."""
        return callable(getattr(self._session, "begin_next", None)) and self._call("begin_next", pending, count, sampler)

    def draft(self, pending, count, sampler):
        return self._call("draft", pending, count, sampler)

    def verify_given(self, pending, tokens, sampler):
        greedy = bool(getattr(sampler, "can_reuse_argmax", False))
        if len(tokens) > self.depth and (self.external is None or len(tokens) + 1 not in self.external.rows(greedy)):
            raise ValueError(f"this execution does not verify {len(tokens) + 1} supplied rows")
        return self._call("verify_given", pending, tokens, sampler)

    def verify(self, proposal):
        return self._call("verify", proposal)

    def commit(self, verification, tokens, accepted, continuing):
        return self._call(
            "commit", verification, tokens, accepted, continuing
        )

    def close(self):
        return self._execution._owner.run(self._session.close)


class SharedPreparedRecipe:
    """Own one shared backend preparation and its logical-mode bindings."""

    def __init__(self, execution: Any, modes: Mapping[str, int | None]):
        if not modes:
            raise ValueError("prepared recipe must expose at least one mode")
        self.execution = execution
        self.modes = dict(modes)
        self._failures: list[BaseException] = []
        self.grants = None      # the MemoryManager this preparation's native budgets were sized from
        self.shared_resources = getattr(
            execution,
            "resources",
            getattr(getattr(execution, "program", None), "resources", None),
        )
        from shifter.processing import PreparedModelProcessor
        self.processor = PreparedModelProcessor(execution)
        self._bindings: dict[str, BoundExecution] = {}
        self._lock = RLock()
        self.closed = False
        declared = getattr(execution, "batch_failure_scope", BatchFailureScope.PREPARATION)
        self.failure_scope = BatchFailureScope(declared)
        self._mark = getattr(execution, "work_mark", None)        # read before every call: one integer; it must not wait for a round that runs ahead
        self.drafter_file = {}
        self.recoveries = Counter()         # what was refused and went on, by kind
        self.quarantined = False
        self.quarantine_reason = None

    def resolved_placements(self):
        placements = getattr(self.execution, "resolved_placements", None)
        return placements() if callable(placements) else {}

    def kernel_paths(self):
        """The kernels each region runs for its weight formats, where the execution reports them."""
        paths = getattr(self.execution, "kernel_paths", None)
        return paths() if callable(paths) else {}

    def kernel_report(self):
        """Per physical GPU: kernels chosen, launched and fallen back from (kernel_report.py). Safe during a step."""
        report = getattr(self.execution, "kernel_report", None)
        return report() if callable(report) else []

    def execution_report(self):
        """One row for each role on each physical GPU: what effectively runs it (execution_report.py)."""
        from .execution_report import execution_rows

        rows = execution_rows(self.execution)
        for row in rows:
            if row["role"] == "drafter":
                row.update(self.drafter_file)       # its family, format and name, which the launch resolved
        return rows

    def cache_targets(self):
        targets = getattr(self.execution, "cache_targets", None)
        return targets() if callable(targets) else {}

    def cache_sizes(self):
        """Device bytes of each cache the execution declared, for the placement record."""
        sizes = getattr(self.execution, "cache_sizes", None)
        return sizes() if callable(sizes) else {}

    def work_mark(self):
        """What the execution has begun so far, or None if it does not say. Two equal marks: nothing was begun or changed between them."""
        return None if self._mark is None else self._mark()

    def failure_report(self, error, before=None):
        """The report of a failed call. ``before``: the mark taken when it began. The first report of an error stands."""
        known = getattr(error, "failure_report", None)
        if isinstance(known, FailureReport):
            return known
        same = None if before is None else before == self.work_mark()
        # An unchanged mark clears the execution of errors in what it was asked. Any other error may be the device's.
        harmless = same and isinstance(error, (ValueError, TypeError, NotImplementedError, *MEMORY_ERRORS))
        scope = BatchFailureScope.UNCHANGED if harmless else self.failure_scope
        began = None if same is None else not same
        report = FailureReport(scope, f"{type(error).__name__}: {error}", began, began, isinstance(error, (OperationRefused, *MEMORY_ERRORS)))
        with suppress(AttributeError):
            error.failure_report = report
        return report

    def run(self, call, *args):
        """Every call into the execution. One that was refused for memory before it began anything is made once more, after the execution gave
        back what it can spare."""
        before = self.work_mark()
        try:
            return call(*args)
        except Exception as error:
            report = self.failure_report(error, before)
            if not (report.refused and isinstance(error, MEMORY_ERRORS) and self._reclaim()):
                self.record_batch_failure(error, before)
                raise
            logger.warning("GPU memory ran short. Caches were released and the step runs again; no request is lost.")
            logger.debug("short before a step began: %s", report.reason)
        try:
            result = call(*args)
        except Exception as error:
            self.recoveries["memory retry failed"] += 1
            self.record_batch_failure(error, before)
            raise
        self.recoveries["memory retry"] += 1
        return result

    def _reclaim(self):
        """Whether the execution released memory that nothing needs now. Its memory regions decide what that is."""
        reclaim = getattr(self.execution, "reclaim_memory", None)
        return callable(reclaim) and bool(reclaim())

    def record_batch_failure(self, error, before=None):
        with self._lock:
            report = self.failure_report(error, before)
            if report.scope is BatchFailureScope.PREPARATION:
                self._failures.append(error)
                if not self.quarantined:
                    self.quarantined = True
                    self.quarantine_reason = report.reason
            return report.scope

    def health(self):
        with self._lock:
            return {
                "status": "closed" if self.closed else "quarantined" if self.quarantined else "ready",
                "failure_scope": self.failure_scope.value,
                "reason": self.quarantine_reason,
            }

    def bind(self, mode: str, configuration=None):
        del configuration
        with self._lock:
            if self.closed:
                raise RuntimeError("prepared recipe is closed")
            if mode not in self.modes:
                raise ValueError(f"unknown prepared recipe mode: {mode}")
            if mode not in self._bindings:
                self._bindings[mode] = BoundExecution(self, mode)
            return self._bindings[mode]

    def memory_statistics(self):
        with self._lock:
            if self.closed:
                return {}
            inspect = getattr(self.execution, "memory_statistics", None)
            result = {} if not callable(inspect) else dict(inspect())
            pool_stats = getattr(self.shared_resources, "statistics", None)
            if callable(pool_stats):
                result.setdefault("resource_pool", pool_stats())
            return self.add_grants(result)

    def add_grants(self, statistics):
        if self.grants is not None:
            statistics["grants"] = {"pools": self.grants.statistics(), "disagreements": self.grants.reconcile()}
        return statistics

    def close(self):
        with self._lock:
            if self.closed:
                return
            for binding in self._bindings.values():
                binding.close()
            self.execution.close()
            _forget_frames(self._failures)
            self.execution = None
            self.shared_resources = None
            self.processor = None
            self.closed = True


def _forget_frames(errors):
    """Drop the frames a failure passed through, after writing them into the error as text. Whoever keeps the error would
    otherwise keep the closed preparation, its device buffers and its mapped files. Clearing the frames' locals is not
    enough: a frame also keeps its function, and with it the function's defaults and closure."""
    seen = set()
    while errors:
        error = errors.pop()
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        if error.__traceback__ is not None:
            add_note(error, "Raised at (most recent call last):\n" + "".join(format_tb(error.__traceback__)))
            clear_frames(error.__traceback__)
            error.__traceback__ = None
        errors += [error.__cause__, error.__context__]


def prepare_execution(execution: Any, modes: Mapping[str, int | None]):
    """Wrap an existing shared executor in the final preparation lifecycle."""

    try:
        return SharedPreparedRecipe(execution, modes)
    except BaseException as error:
        errors = []
        attempt(errors, execution.close)
        note(error, errors)
        raise


__all__ = ["BoundExecution", "SharedPreparedRecipe", "prepare_execution"]
