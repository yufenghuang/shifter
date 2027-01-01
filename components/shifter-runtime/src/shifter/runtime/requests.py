"""Scheduler-owned request and sequence records."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from array import array
import queue
import time
import uuid
from typing import Any

from shifter.processing import GenerationSampler


class RequestCancelled(RuntimeError):
    """The client left, or the server stopped, before the scheduler had the request."""


class RequestStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(frozen=True)
class Started:
    at: float


@dataclass(frozen=True)
class Token:
    value: int
    at: float


@dataclass(frozen=True)
class Terminal:
    status: RequestStatus
    at: float
    error: BaseException | None = None


@dataclass
class Request:
    deployment: Any
    input_tokens: tuple[int, ...]
    policy: Any
    cancellation: Any = None
    id: str = field(default_factory=lambda: "req-" + uuid.uuid4().hex)
    created_at: float = field(default_factory=time.monotonic)
    started_at: float | None = None
    prefill_finished_at: float | None = None
    first_token_at: float | None = None
    last_token_at: float | None = None
    completed_at: float | None = None
    status: RequestStatus = RequestStatus.WAITING
    slot: int | None = None
    prompt_position: int = 0
    cached_prompt_tokens: int = 0
    checkpoint_branch: int = 0
    output_tokens: list[int] = field(default_factory=list)
    sampler: GenerationSampler = field(init=False)
    _cancel_requested: bool = field(default=False, init=False, repr=False, compare=False)
    _packed_history: array | None = field(default=None, init=False, repr=False, compare=False)
    # Unbounded FIFO notification only: no task accounting or producer waits.
    events: queue.SimpleQueue = field(default_factory=queue.SimpleQueue)
    speculative_session: Any = None
    speculative_pending: int | None = None
    speculative_method: str | None = None
    speculative_rounds: int = 0
    speculative_proposed: int = 0
    draft_tokens_produced: int = 0
    speculative_accepted: int = 0
    speculative_emitted: int = 0
    lookup: Any = field(default=None, repr=False)       # PromptLookup, if copies of the text may replace drafts
    copied: tuple = field(default=(), repr=False)       # the copy that the planned round verifies
    declined: set = field(default_factory=set, repr=False)      # optional features that its execution refused: "lookup", "drafting"
    turn: int = 0                                       # the scheduler's last step that this request led or shared
    finalize_turn: bool = False
    parked: Any = field(default=None, repr=False)
    # Tokens of a round that some stage has not committed yet. The request goes on from them, but nobody sees them.
    _held: list[int] = field(default_factory=list, init=False, repr=False, compare=False)
    preemptions: int = 0
    media: Any = field(default=None, repr=False)        # PromptMedia of a prompt with images
    media_share: Any = field(default=None, repr=False)  # its host bytes (runtime/allowance.py)
    number: int = 0                                     # the server's short name for it in the console

    def __post_init__(self):
        if not self.input_tokens:
            raise ValueError("generation requires at least one input token")
        self.sampler = GenerationSampler.for_execution(self.policy,getattr(self.deployment,'execution',None))

    @property
    def history(self):
        return [*self.input_tokens, *self.output_tokens]

    def cache_tokens(self, count=None):
        """The sequence as the prefix cache keys it: equal keys mean equal state."""
        tokens = self.history if count is None or count > len(self.input_tokens) else self.input_tokens
        tokens = tokens if self.media is None else self.media.cache_tokens(tokens)
        return tokens if count is None else tokens[:count]

    @property
    def verification_history(self):
        if not getattr(self.sampler, "uses_packed_history", False):
            return self.history
        packed = self._packed_history
        if packed is None:
            packed = self._packed_history = array("i", self.input_tokens)
            packed.extend(self.output_tokens)
        return packed

    @property
    def history_length(self):
        return len(self.input_tokens) + len(self.output_tokens)

    @property
    def cancelled(self):
        """Not once the answer is whole (`finalize_turn`): whoever reads the tokens may be gone then, the state of the turn is still to be kept."""
        return not self.finalize_turn and (self._cancel_requested or (
            self.cancellation is not None and self.cancellation.is_set()
        ))

    def cancel(self):
        self._cancel_requested = True

    @property
    def terminal(self):
        return self.status in {
            RequestStatus.COMPLETED, RequestStatus.CANCELLED, RequestStatus.FAILED,
        }

    def emit_started(self):
        self.status = RequestStatus.RUNNING
        self.started_at = time.monotonic()
        self.events.put(Started(self.started_at))

    def emit_token(self, token, held=False):
        """With ``held`` the token joins the sequence but is delivered only by `release_held`."""
        token = int(token)
        if self._held and not held:
            raise RuntimeError("a token cannot overtake those that wait for their commit")
        self.output_tokens.append(token)
        if self._packed_history is not None:
            self._packed_history.append(token)
        if held:
            self._held.append(token)
        else:
            self._deliver(token)

    def release_held(self):
        """Every stage has committed what the held tokens depend on."""
        held, self._held = self._held, []
        for token in held:
            self._deliver(token)

    def _deliver(self, token):
        self.last_token_at = time.monotonic()
        self.first_token_at = self.first_token_at or self.last_token_at
        self.events.put(Token(token, self.last_token_at))

    def finish(self, status=RequestStatus.COMPLETED, error=None):
        if self.terminal:
            return
        if self._held:
            if status is RequestStatus.COMPLETED:
                raise RuntimeError("a request cannot complete before its last round is committed")
            del self.output_tokens[-len(self._held):]       # never delivered, so not part of the answer
            self._held, self._packed_history = [], None
        self.status = status
        self.parked = None
        self.completed_at = time.monotonic()
        self.events.put(Terminal(status, self.completed_at, error))


__all__ = [
    "Request", "RequestStatus", "Started", "Terminal", "Token",
]
