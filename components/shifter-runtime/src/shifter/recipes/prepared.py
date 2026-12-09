"""Shared recipe preparation and mode-bound execution lifecycle.

This module contains no model arithmetic. It owns logical execution views,
shared preparation health and batch/speculative failure boundaries.
"""

from __future__ import annotations

from collections.abc import Mapping
from threading import RLock
from typing import Any

from shifter.recipes.contracts import (
    BatchFailureScope,
    DecodeToken,
    ExecutionQuarantinedError,
)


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
        mtp = getattr(self._execution, "mtp", None)
        self._speculation = None if mtp is None else BoundSpeculation(self, mtp)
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
        try:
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
        except Exception as error:
            self._owner.record_batch_failure(error)
            raise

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
        return result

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

    def failure_scope_for(self, error):
        return self._owner._classify_batch_failure(error)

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


class BoundSpeculation:
    """Bind one shared recipe's speculative implementation to a logical mode."""

    def __init__(self, execution: BoundExecution, implementation: Any):
        self._execution = execution
        self._implementation = implementation
        self.method = getattr(self._implementation, 'method', 'mtp')
        self.depth = int(implementation.depth)
        self.capacity = int(getattr(implementation, "capacity", 1))
        self.checkpoint_support = bool(getattr(implementation, "checkpoint_support", False))
        self.supports_batch_verification = callable(
            getattr(implementation, "verify_batch", None)
        )
        self.supports_batch_commit = callable(getattr(implementation, "commit_batch", None))

    def admit(self, target_slot: int):
        self._execution._open()
        try:
            session = self._implementation.admit(target_slot, self._execution.mode)
        except Exception as error:
            self._execution._owner.record_batch_failure(error)
            raise
        return BoundSpeculativeSession(self._execution, session)

    def verify_batch(self, sessions, proposals):
        self._execution._open()
        if not self.supports_batch_verification:
            raise NotImplementedError("speculative implementation is serial")
        native_sessions = tuple(
            session._session if isinstance(session, BoundSpeculativeSession) else session
            for session in sessions
        )
        try:
            return tuple(self._implementation.verify_batch(native_sessions, proposals))
        except Exception as error:
            self._execution._owner.record_batch_failure(error)
            raise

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
        try:
            return operation(native_sessions, pending, counts, samplers)
        except Exception as error:
            self._execution._owner.record_batch_failure(error)
            raise

    def commit_batch(self, sessions, verifications, decisions):
        self._execution._open()
        if not self.supports_batch_commit:
            raise NotImplementedError('speculative implementation has no batch commit')
        native_sessions = tuple(session._session if isinstance(session, BoundSpeculativeSession)
                                else session for session in sessions)
        try:
            return self._implementation.commit_batch(native_sessions, verifications, decisions)
        except Exception as error:
            self._execution._owner.record_batch_failure(error)
            raise


class BoundSpeculativeSession:
    """Apply the preparation failure contract to speculative operations."""

    def __init__(self, execution: BoundExecution, session: Any):
        self._execution = execution
        self._session = session
        self.depth = int(session.depth)
        self.vocabulary = int(session.vocabulary)

    def _call(self, name, *args):
        self._execution._open()
        try:
            return getattr(self._session, name)(*args)
        except Exception as error:
            self._execution._owner.record_batch_failure(error)
            raise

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

    def verify(self, proposal):
        return self._call("verify", proposal)

    def commit(self, verification, tokens, accepted, continuing):
        return self._call(
            "commit", verification, tokens, accepted, continuing
        )

    def close(self):
        try:
            return self._session.close()
        except Exception as error:
            self._execution._owner.record_batch_failure(error)
            raise


class SharedPreparedRecipe:
    """Own one shared backend preparation and its logical-mode bindings."""

    def __init__(self, execution: Any, modes: Mapping[str, int | None]):
        if not modes:
            raise ValueError("prepared recipe must expose at least one mode")
        self.execution = execution
        self.modes = dict(modes)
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
        self.quarantined = False
        self.quarantine_reason = None

    def resolved_placements(self):
        placements = getattr(self.execution, "resolved_placements", None)
        return placements() if callable(placements) else {}

    def cache_targets(self):
        targets = getattr(self.execution, "cache_targets", None)
        return targets() if callable(targets) else {}

    def cache_sizes(self):
        """Device bytes of each cache the execution declared, for the placement record."""
        sizes = getattr(self.execution, "cache_sizes", None)
        return sizes() if callable(sizes) else {}

    def _classify_batch_failure(self, error):
        classify = getattr(self.execution, "classify_batch_failure", None)
        if callable(classify):
            return BatchFailureScope(classify(error))
        if isinstance(error, (ValueError, TypeError, NotImplementedError)):
            return BatchFailureScope.UNCHANGED
        return self.failure_scope

    def record_batch_failure(self, error):
        with self._lock:
            scope = self._classify_batch_failure(error)
            if scope is BatchFailureScope.PREPARATION and not self.quarantined:
                self.quarantined = True
                self.quarantine_reason = f"{type(error).__name__}: {error}"
            return scope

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
            return result

    def close(self):
        with self._lock:
            if self.closed:
                return
            for binding in self._bindings.values():
                binding.close()
            self.execution.close()
            self.execution = None
            self.shared_resources = None
            self.processor = None
            self.closed = True


def prepare_execution(execution: Any, modes: Mapping[str, int | None]):
    """Wrap an existing shared executor in the final preparation lifecycle."""

    try:
        return SharedPreparedRecipe(execution, modes)
    except BaseException:
        execution.close()
        raise


__all__ = ["BoundExecution", "SharedPreparedRecipe", "prepare_execution"]
