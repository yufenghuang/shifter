"""Stable contracts shared by recipe types and model recipes."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable


@dataclass(frozen=True)
class Artifact:
    path: Path
    architecture: str
    progressive: bool
    modes: Mapping[str, int | None]
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RecipeContext:
    artifact: Artifact
    profile: Mapping[str, Any]
    source_dir: Path
    device_reserves: Mapping[str, int] = field(default_factory=dict)     # UUID (hex) -> bytes for something else on the card
    prefill_limit: int = 0      # the widest prompt chunk that the chosen placement has room for, for a split's stages; 0: any


@dataclass(frozen=True)
class MemoryLimits:
    device_bytes: int = 0
    host_bytes: int = 0
    file_offload: bool = False

    @property
    def constrained(self) -> bool:
        return bool(self.device_bytes or self.host_bytes or self.file_offload)


@dataclass(frozen=True)
class RecipePlan:
    recipe_id: str
    runtime_type: str
    architecture: str
    modes: Mapping[str, int | None]
    configuration: Mapping[str, Any]
    provenance: Mapping[str, str]
    recipe: "Recipe"
    memory_limits: MemoryLimits = field(default_factory=MemoryLimits)


@dataclass(frozen=True)
class StepResult:
    rows: Any
    tokens: Any
    native_seconds: float
    scores: Any = None
    completion: Any = None
    # Completed CPU argmax per score row, after backend masks and before policy.
    # Optional: callers must still apply any policy that changes greedy selection.
    greedy_tokens: Any = None


@dataclass(frozen=True, slots=True)
class DecodeToken:
    token: int
    position: int
    sequence: int
    request_argmax: bool
    return_scores: bool


@dataclass(frozen=True, slots=True)
class CandidateRequest:
    """What an execution needs to choose a decode row's best scores on its device: the penalties, and the tokens they count."""

    history: Any            # every token of the sequence, the row's own included
    presence: float
    frequency: float


@dataclass(frozen=True)
class DrafterState:
    """What a drafter with state of its own needs to go on from a kept prefix: the text that it followed and, where it cannot do without, a copy of its
    caches. A block drafter keeps the text only: behind `resume` its context starts at that position, and the target's rows from there on, which have
    read the whole text, fill it."""

    text: tuple[int, ...]
    data: Any = None
    data_bytes: int = 0


@dataclass(frozen=True)
class SequenceCheckpoint:
    """A sequence as a prefix cache keeps it: the target's own checkpoint (with ``position`` and ``size_bytes``) and its drafter's state."""

    target: Any
    drafter: DrafterState | None = None         # None: no drafter, or one whose state is the target's

    @property
    def position(self):
        return self.target.position

    @property
    def size_bytes(self):
        return self.target.size_bytes + (0 if self.drafter is None else 8 * len(self.drafter.text) + self.drafter.data_bytes)

    @classmethod
    def of(cls, target, follower, slot):
        """``follower``: what drafts for the target (`save`, `resume`), or None."""
        return cls.joined(target, None if follower is None else follower.save(slot))

    @classmethod
    def joined(cls, target, state):
        if state is not None and len(state.text) != target.position:
            raise RuntimeError("the drafter does not follow the target's committed tokens")
        return cls(target, state)

    def follows(self, tokens):
        """Whether both parts are the state behind exactly this committed text."""
        tokens, check = tuple(tokens), getattr(self.target, "follows", None)
        return ((self.drafter is None or tuple(self.drafter.text) == tokens)
                and (not callable(check) or bool(check(tokens))))

    def storage(self):
        """(key, bytes) of each piece of host memory. The target names the pieces that its checkpoints share."""
        parts = getattr(self.target, "storage", None)
        parts = list(parts()) if callable(parts) else [(id(self.target), self.target.size_bytes)]
        if self.drafter is not None:
            parts.append((id(self.drafter), self.size_bytes - self.target.size_bytes))
        return parts

    def resume(self, follower, slot):
        """Behind the restore of the target."""
        if self.drafter is not None:
            follower.resume(slot, self.drafter)


@dataclass(frozen=True)
class ExecutionBatch:
    """Backend-neutral token work submitted by the runtime scheduler.

    Arrays remain backend-neutral here. Recipe types validate their concrete
    dtype, layout and capacity requirements during execution.
    """

    tokens: Any
    positions: Any
    sequences: Any
    outputs: Any
    token_mask: Any = None
    # One `CandidateRequest` a row, for an execution that declares `candidate_width`: its scores are then `CandidateScores`.
    sampling: Any = None
    # A neutral greedy consumer may reuse an exact score reduction when provided.
    request_argmax: bool = False
    # A caller that only consumes the requested argmax may let the backend omit scores.
    return_scores: bool = True


@dataclass(frozen=True)
class SpeculativeProposal:
    """Draft tokens plus recipe-private proposal state. ``tokens[i]`` is row i + 1 of the window that the target verifies; row 0 is the
    pending token. ``tree``: the parent row of every row of that window, () for a line (proposals.Window)."""

    tokens: tuple[int, ...]
    draft_probabilities: Any = None
    state: Any = None
    tree: tuple[int, ...] = ()

    def follow(self, row, token):
        """The row that continues the text when the target chose ``token`` behind ``row``; None: it proposed another, and the round ends.
        The children of a row have different tokens, so there is at most one."""
        if not self.tree:
            return row + 1 if row < len(self.tokens) and self.tokens[row] == token else None
        return next((child for child in range(row + 1, len(self.tokens) + 1)
                     if self.tree[child] == row and self.tokens[child - 1] == token), None)

    def path(self, tokens):
        """The rows that the text ``tokens`` takes from the pending token on, row 0 included; ValueError where it leaves the proposal."""
        rows = [0]
        for token in tokens:
            row = self.follow(rows[-1], int(token))
            if row is None:
                raise ValueError("accepted tokens differ from the proposal")
            rows.append(row)
        return tuple(rows)


@dataclass(frozen=True)
class SpeculativeVerification:
    """Target score rows plus uncommitted recipe-private state."""

    proposal: SpeculativeProposal
    scores: Any
    state: Any = None
    # Completed target argmax ids, reusable only for a neutral greedy policy.
    greedy_tokens: Any = None


@dataclass(frozen=True)
class ExternalVerification:
    """What one round of a prepared target can verify when the tokens do not come from its drafter, such as a copy of earlier text.

    Row counts include the pending token, ascend and may have gaps. They say nothing about how the target recovers the accepted
    prefix, nor about how much its drafter proposes. ``round_ms`` gives measured times of a round for some row counts."""

    greedy_rows: tuple[int, ...] = ()
    sampled_rows: tuple[int, ...] = ()
    round_ms: Mapping[int, float] | None = None
    draft_ms: float = 0.0

    def rows(self, greedy):
        return self.greedy_rows if greedy else self.sampled_rows

    def cost(self, rows):
        """Time of a round with so many rows: between the nearest measurements, or a cautious guess in units of one step."""
        if not self.round_ms:
            return 1 + 0.15 * (rows - 1)
        known = sorted(self.round_ms)
        above = next((at for at in known if at >= rows), known[-1])
        below = max((at for at in known if at <= rows), default=known[0])
        low, high = self.round_ms[below], self.round_ms[above]
        if below < rows and above <= below:             # past the widest measurement: no cheaper than in proportion
            return low * rows / below
        return low if above == below else low + (high - low) * (rows - below) / (above - below)

    def costs(self, most):
        """Milliseconds of rounds of 1 to ``most`` rows for a window policy, or () where this target has no measurement."""
        return tuple(self.cost(rows) for rows in range(1, most + 1)) if self.round_ms else ()

    def drafted_costs(self, most):
        """The same with the time of the draft in every round: what a window of a round that drafts is priced by, on every GPU."""
        return tuple(cost + self.draft_ms for cost in self.costs(most))


@runtime_checkable
class SpeculativeSession(Protocol):
    """One admitted speculative state transaction owned by the runtime.

    An implementation may additionally provide propose_verify(pending, count,
    sampler), returning the same proposal/verification pair with one completion
    boundary. Preparation wrappers preserve it or compose the two primitives.
    An implementation that declares `external` (ExternalVerification) also provides
    verify_given(pending, tokens, sampler), the same pair for tokens that did not come
    from its drafter, and draft(pending, count, sampler), a draft alone. The drafter
    must catch up by itself. One without a drafter has depth 0.
    begin_next(pending, count, sampler), also optional, starts the round that
    propose_verify with the same arguments then ends, so that it runs while the last
    round's tokens are published. It returns False where it started nothing.
    close() gives a round up that was begun.
    """

    depth: int
    vocabulary: int

    def prefill(self, tokens: list[int]) -> Any: ...
    def prefill_chunk(
        self, tokens: list[int], start: int, final: bool
    ) -> Any | None: ...
    def accept_initial(self, token: int) -> None: ...
    def propose(self, pending: int, count: int, sampler: Any) -> SpeculativeProposal: ...
    def verify(self, proposal: SpeculativeProposal) -> SpeculativeVerification: ...
    def commit(
        self,
        verification: SpeculativeVerification,
        tokens: list[int],
        accepted: int,
        continuing: bool,
    ) -> None: ...
    def close(self) -> None: ...


@runtime_checkable
class SpeculativeExecution(Protocol):
    """Mode-bound admission point for scheduler-visible speculation.

    Optional propose_verify_batch(sessions, pending, counts, samplers) composes
    proposals and verification behind one native completion boundary. Optional
    commit_batch(sessions, verifications, decisions), advertised through
    supports_batch_commit, applies the engine's independent row decisions in one
    transaction. A decision is (visible_tokens, accepted, continuing), or None
    for a canceled row that must leave its committed state unchanged. The
    implementation validates the complete batch before publishing any state.
    Scheduling, sampling, acceptance and token delivery remain engine-owned.
    """

    depth: int
    capacity: int
    supports_batch_verification: bool

    def admit(self, target_slot: int) -> SpeculativeSession: ...
    def verify_batch(
        self,
        sessions: tuple[SpeculativeSession, ...],
        proposals: tuple[SpeculativeProposal, ...],
    ) -> tuple[SpeculativeVerification, ...]: ...


@dataclass(frozen=True)
class ModelRecipe:
    architecture: str
    layers: int
    vocabulary: int
    state_kind: str
    features: Mapping[str, Any]
    description: str


@dataclass(frozen=True)
class ExecutionPlan:
    backend: str
    prefill: str
    decode: str
    state_layout: str = ""


class BatchFailureScope(str, Enum):
    """State that may be unsafe after a failed batch.

    `UNCHANGED` is used for rejected work that did not enter the backend.
    `REQUEST` permits the runtime to discard only the affected sequence leases.
    `PREPARATION` quarantines the shared preparation and every mode bound to it.
    """

    UNCHANGED = "unchanged"
    REQUEST = "request"
    PREPARATION = "preparation"


class OperationRefused(ValueError):
    """An execution does not do this by its declared limits, and says so before it begins. Only this and a lack of memory let the runtime go on
    another way. An invalid argument, a missing implementation or any other error is a defect: it ends the request and is reported."""


@dataclass(frozen=True)
class FailureReport:
    """What an execution can prove about a call that failed. The shared runtime decides from this, never from the kind of the error alone: on a
    split an earlier stage may have run before a later one refuses.

    ``submitted`` and ``changed`` are False only with evidence (`work_mark`, equal before and after the call), and None if nobody knows.
    """

    scope: BatchFailureScope
    reason: str
    submitted: bool | None = None
    changed: bool | None = None
    declined: bool = False      # the execution said no, by its limits or for memory; False: a defect or a failed device

    @property
    def harmless(self):
        """Nothing was begun: the execution is as it was."""
        return self.scope is BatchFailureScope.UNCHANGED and self.submitted is False and self.changed is False

    @property
    def refused(self):
        """Whatever does not depend on this work can go on, by another way that the recipe declares."""
        return self.harmless and self.declined


class ExecutionQuarantinedError(RuntimeError):
    """Raised when work is submitted to a preparation with uncertain state."""


@runtime_checkable
class LoadedExecution(Protocol):
    """One prepared logical-model execution mode.

    Text processing and request scheduling deliberately do not belong to this
    interface.  A request cannot switch this execution to another weight mode.
    """

    mode: str
    context_size: int
    resources: Any
    state_pool: Any
    failure_scope: BatchFailureScope

    def execute_batch(self, batch: Any) -> StepResult: ...
    def compatibility_key(self, operation: Any, work: Any = None) -> Any: ...
    def estimate(self, work: Any) -> Mapping[str, int]: ...
    def speculation(self) -> SpeculativeExecution | None: ...
    def capabilities(self) -> Mapping[str, Any]: ...
    def memory_statistics(self) -> Mapping[str, Any]: ...
    def health(self) -> Mapping[str, Any]: ...
    def failure_scope_for(self, error: BaseException) -> BatchFailureScope: ...
    def close(self) -> None: ...


@runtime_checkable
class PreparedRecipe(Protocol):
    """Shared preparation from which logical execution modes are bound."""

    modes: Mapping[str, int | None]
    shared_resources: Any
    processor: Any

    def bind(
        self, mode: str, configuration: Mapping[str, Any] | None = None
    ) -> LoadedExecution: ...
    def memory_statistics(self) -> Mapping[str, Any]: ...
    def close(self) -> None: ...


@runtime_checkable
class Recipe(Protocol):
    id: str
    runtime_type: str
    architecture: str
    priority: int

    def supports(self, context: RecipeContext) -> bool: ...
    def resolve(self, context: RecipeContext) -> RecipePlan: ...
    def prepare(self, plan: RecipePlan) -> PreparedRecipe: ...


DEFAULT_SEQUENCES = 1        # requests served together when the profile names no number, on every GPU and in every split
DEFAULT_CONTEXT = 8192       # and the context, where the model has as much


def requested_sequences(profile):
    """The sequences that a profile asks for, or the default of the engine. What a backend can hold is checked against it, never put in its place."""
    asked = profile.get("scheduling", {}).get("max_sequences", "auto")
    return DEFAULT_SEQUENCES if asked == "auto" else asked


def requested_context(profile, limit=None):
    """The context that a profile asks for, or the default of the engine."""
    asked = profile.get("context_size", "auto")
    return (DEFAULT_CONTEXT if limit is None else min(limit, DEFAULT_CONTEXT)) if asked == "auto" else asked


def require_shapes(engine, config, shapes):
    """Refuse a model whose dimensions an engine's kernels were not written for, while only its directory has been read.
    ``shapes``: key of the config -> the value or values that they take, or a test with its description."""
    for key, takes in shapes.items():
        if key not in config:
            continue                # what a directory must hold is its reader's matter
        value = config[key]
        if callable(takes):
            fits, wanted = takes(value), takes.__doc__
        else:
            choices = takes if isinstance(takes, tuple) else (takes,)
            fits, wanted = value in choices, " or ".join(map(str, choices))
        if not fits:
            raise ValueError(f"the {engine} kernels do not run this model: {key} is {value}, and they take {wanted}")
