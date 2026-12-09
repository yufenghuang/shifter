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
    sampling: Any = None
    # A neutral greedy consumer may reuse an exact score reduction when provided.
    request_argmax: bool = False
    # A caller that only consumes the requested argmax may let the backend omit scores.
    return_scores: bool = True


@dataclass(frozen=True)
class SpeculativeProposal:
    """Draft tokens plus recipe-private proposal state."""

    tokens: tuple[int, ...]
    draft_probabilities: Any = None
    state: Any = None


@dataclass(frozen=True)
class SpeculativeVerification:
    """Target score rows plus uncommitted recipe-private state."""

    proposal: SpeculativeProposal
    scores: Any
    state: Any = None
    # Completed target argmax ids, reusable only for a neutral greedy policy.
    greedy_tokens: Any = None


@runtime_checkable
class SpeculativeSession(Protocol):
    """One admitted speculative state transaction owned by the runtime.

    An implementation may additionally provide propose_verify(pending, count,
    sampler), returning the same proposal/verification pair with one completion
    boundary. Preparation wrappers preserve it or compose the two primitives.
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
