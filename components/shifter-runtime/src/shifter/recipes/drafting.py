"""What the engine must know of a drafter and of a verifier before a round: needs, capabilities, costs and placement.

A speculative round has four parts that vary independently:

* the drafter (`Drafter`) is the model's: it knows candidates, their scores, and state of its own per sequence, such as the MTP block's KV cache or a
  block drafter's rings of target features;
* the proposal strategy (`shifter.recipes.proposals`) makes windows of them: a line or a tree, of which candidates, how wide;
* the verifier runs the windows natively, one engine or a chain of stages, and declares what it takes (`VerifierCapability`, `takes_trees`,
  `tree_side_depth`);
* the runtime (`shifter.recipes.speculation`, `staged_speculation`) schedules, accepts, commits and rolls back, the same way for every method.

The drafter sees every token the target processes or commits, so it can keep its own state in step: `extend` after prefill chunks and `commit` after
each verified round. Both are no-ops for drafters whose state lives on the target (the native MTP head follows the target's cache by itself).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from .contracts import ExternalVerification
from .features import FeatureSpec, producers


@dataclass(frozen=True)
class DrafterNeeds:
    """What a drafter asks of the verify target."""

    features: FeatureSpec | None = None    # hidden rows of the target that it reads
    max_window: int = 1                    # rows of the widest window it proposes (pending included)


@dataclass(frozen=True)
class DrafterDeclaration:
    """What preparation must know about a drafter before it exists. It says nothing about how the target verifies."""

    method: str
    needs: DrafterNeeds
    # Backend -> why the drafter cannot run there, or None. One that is not listed has no implementation.
    executors: Mapping[str, str | None]
    # The target layer whose stage holds state the drafter shares, or None for a drafter with weights and state of its own.
    beside_layer: int | None = None
    settings: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DraftRequest:
    """What a profile asks of a drafter, once the model has resolved it."""

    method: str = "none"                # the model's name for it, such as mtp or dflash2
    depth: int = 0
    head: str = "auto"
    draft_model: str = ""
    adaptive: bool | None = None        # None: the engine's default
    depth_costs_ms: tuple = ()
    requested: bool = False             # by the profile, not chosen here
    tree: bool = True                   # rounds verify draft trees; else every window is a line (proposals.WindowRequest)
    rows: int = 0                       # rows of every round where the profile fixes them; 0: chosen round by round

    def __bool__(self):
        return bool(self.depth)

    def record(self):
        return {"method": self.method, "depth": self.depth, "chosen": "requested" if self.requested else "automatic",
                **({"head": self.head} if self.method == "mtp" else {}),
                **({"windows": "draft trees" if self.tree else "lines", "width": f"{self.rows} rows" if self.rows else "adaptive"} if self.depth else {})}


class NoDrafter:
    """The drafter of a target that has none: nothing to follow, and nothing to propose."""

    def draft_batch(self, slots, pending, count):
        raise RuntimeError("this target has no drafter")

    def extend(self, slot, tokens, start):
        pass

    def commit(self, slot, tokens):
        pass

    def reset(self, slot):
        pass

    def save(self, slot):
        return None

    def resume(self, slot, state):
        pass

    def close(self):
        pass


@dataclass(frozen=True)
class VerifierCapability:
    """What one target stage can do with a candidate window, on its backend and at its placement and memory limits.

    It says nothing about drafting: the windows may come from any drafter, or be copies of earlier text. ``round_ms`` is the
    measured time of this stage's part of a round for some row counts. ``reason`` says why the stage cannot take any window."""

    rows: int = 0                          # rows of one pass over several sequences
    window: int = 0                        # rows of one sequence's window; a single sequence may take more rows than several
    recovery: str = ""                     # how rejected rows are taken back; for reports
    sequences: int = 32
    reason: str = ""
    widths: tuple[int, ...] | None = None  # the windows it takes, if not every one up to ``window``
    sampled_window: int | None = None      # the widest window whose scores can be sampled, if below ``window``
    round_ms: Mapping[int, float] | None = None

    def windows(self, greedy: bool = True) -> frozenset[int]:
        """Row counts of one sequence's window, the pending token included."""
        if self.reason:
            return frozenset()
        widest = self.window if greedy or self.sampled_window is None else min(self.window, self.sampled_window)
        return frozenset(rows for rows in (self.widths or range(1, self.window + 1)) if rows <= widest)


def common_verification(capabilities: Sequence[VerifierCapability], draft_ms: float = 0.0) -> ExternalVerification:
    """The windows of supplied tokens that every stage can verify, and what a round of them costs: the stages run one after
    another, so their times add up. If one stage has no measurement, the round has none. No drafter is needed."""
    def shared(greedy):
        return tuple(sorted(rows for rows in frozenset.intersection(*(able.windows(greedy) for able in capabilities)) if rows > 1))

    greedy, sampled = shared(True), shared(False)
    if not greedy or not all(able.round_ms for able in capabilities):
        return ExternalVerification(greedy, sampled)
    parts = [ExternalVerification(round_ms=able.round_ms) for able in capabilities]
    measured = sorted({rows for able in capabilities for rows in able.round_ms if rows <= greedy[-1]})
    return ExternalVerification(greedy, sampled, {rows: sum(part.cost(rows) for part in parts) for rows in measured}, draft_ms)


@dataclass(frozen=True)
class RoundCost:
    """Milliseconds of a round of several sequences on one target, as its backend measured them.

    Whole windows run in passes of at most ``pass_rows`` rows. A pass costs ``pass_ms`` (every matrix is read once), a sequence
    ``sequence_ms`` and a row ``row_ms`` (its own experts). A draft adds ``draft_ms`` and ``draft_sequence_ms`` a sequence. A round of at
    most ``narrow_rows`` rows in all saves ``narrow_ms``, where kernels for few rows take it."""

    pass_ms: float
    sequence_ms: float
    row_ms: float
    pass_rows: int
    draft_ms: float = 0.0
    draft_sequence_ms: float = 0.0
    step_ms: float = 0.0            # a drafter that proposes one token after another: a step, and each sequence in it
    step_sequence_ms: float = 0.0
    narrow_rows: int = 0
    narrow_ms: float = 0.0

    def verified(self, sequences, rows, passes):
        """The passes of a round, without its draft."""
        narrow = self.narrow_ms if sequences * rows <= self.narrow_rows else 0.0
        return passes * self.pass_ms + sequences * (self.sequence_ms + rows * self.row_ms) - narrow

    def __call__(self, sequences, rows, drafted=True):
        passes = -(-sequences // max(self.pass_rows // rows, 1))
        draft = (self.draft_ms + sequences * self.draft_sequence_ms +
                 (rows - 1) * (self.step_ms + sequences * self.step_sequence_ms)) if drafted else 0.0
        return self.verified(sequences, rows, passes) + draft


@dataclass(frozen=True)
class StagedRoundCost:
    """`RoundCost` of a chain of stages, from what each backend measured on a whole model and the share of the layers its stage has.

    A pass takes as many rows as every stage can. The passes of a round follow each other through the stages, so each one after the
    first adds the time of the slowest stage. Overlapped rounds of two groups cost what the busiest stage does for one of them; the
    drafter counts for the stage whose card it shares (``drafter``: its index, or None for a card without layers)."""

    stages: tuple[tuple[RoundCost, float], ...]
    draft: RoundCost
    drafter: int | None
    overlapped: bool = False

    @property
    def pass_rows(self):
        return min(cost.pass_rows for cost, _ in self.stages)

    def __call__(self, sequences, rows, drafted=True):
        together = max(self.pass_rows // rows, 1)
        passes = -(-sequences // together)
        times = [share * cost.verified(sequences, rows, passes) for cost, share in self.stages]
        draft = (self.draft.draft_ms + sequences * self.draft.draft_sequence_ms +
                 (rows - 1) * (self.draft.step_ms + sequences * self.draft.step_sequence_ms)) if drafted else 0.0
        if not self.overlapped:
            return (sum(times) + (passes - 1) * max(times)) / passes + draft
        # The windows of a group are drafted on the last stage's side before they start, so the draft delays that side.
        side = len(times) - 1 if self.drafter is None else self.drafter
        return max(time + (draft if index == side else 0.0) for index, time in enumerate(times))


@dataclass(frozen=True)
class Card:
    """A GPU a drafter may be placed on: its physical identity and the backend that runs there."""

    device: str
    backend: str


def check_verification(needs, stages, capabilities, sequences):
    """Raise unless every stage can verify the drafter's windows. Independent of where the drafter runs."""
    for stage, able in zip(stages, capabilities, strict=True):
        missing = able.reason
        if not missing and needs.max_window > 1 and (needs.max_window > able.rows or needs.max_window not in able.windows(False)):
            missing = f"it verifies windows of up to {min(able.rows, able.window)} rows, not {needs.max_window}"
        if not missing and sequences > able.sequences:
            missing = f"it verifies up to {able.sequences} sequences, not {sequences}"
        if missing:
            raise ValueError(f"speculation is not supported by the stage of layers "
                             f"{stage.first_layer}:{stage.stop_layer}: {missing}")


def place_drafter(declaration, stages, cards, requested="auto", short_of_room=lambda card: None):
    """The one GPU a drafter runs on. ``cards`` are the cards of the stages, in order, then other usable ones.

    A request is honoured or refused, never replaced. Automatic placement takes the last stage's card if the drafter runs
    there, else the nearest earlier one: a simple rule that moves no layer and no head share. ``short_of_room`` says why a
    card's memory limit cannot hold the drafter, or None."""
    def refusal(card):
        if declaration.beside_layer is not None:
            owner = next(i for i, s in enumerate(stages) if s.first_layer <= declaration.beside_layer < s.stop_layer)
            if cards[owner].device != card.device:
                return f"it shares state with layer {declaration.beside_layer}, which runs on {cards[owner].device}"
        if card.backend not in declaration.executors:
            return f"there is no {declaration.method} implementation for {card.backend}"
        return declaration.executors[card.backend] or short_of_room(card)

    if requested not in (None, "auto"):
        card = next((card for card in cards if card.device == requested), None)
        if card is None:
            raise ValueError(f"speculative.device {requested} is not a usable GPU")
        if reason := refusal(card):
            raise ValueError(f"the {declaration.method} drafter cannot run on {card.device} (speculative.device): {reason}")
        return card
    reasons = []
    for card in reversed(cards[:len(stages)]):
        reason = refusal(card)
        if reason is None:
            return card
        reasons.append(f"{card.device}: {reason}")
    raise ValueError(f"no GPU of the split can run the {declaration.method} drafter; "
                     "speculative.device can name another one. " + "; ".join(dict.fromkeys(reasons)))


def check_speculation(declaration, stages, capabilities, sequences, captures: Callable[[int, tuple], str | None]):
    """All of a drafter's demands on the target, checked before anything is loaded."""
    check_verification(declaration.needs, stages, capabilities, sequences)
    if declaration.needs.features is not None:
        producers(declaration.needs.features, stages, captures)


@runtime_checkable
class Drafter(Protocol):
    """Proposes the next tokens of several sequences at once."""

    method: str
    depth: int                             # most proposals per window
    needs: DrafterNeeds
    # True when drafting touches no stream of the verify target, so a round may be drafted on its own thread while the
    # host samples another round (the native MTP head captures graphs on the target's stream: False).
    concurrent: bool

    def draft_batch(self, slots: Sequence[int], pending: Sequence[int], count: int,
                    overlapped: bool = False) -> list[list[int]]: ...
    # `count` is the most proposals; a drafter may return fewer (the same number for every sequence). `overlapped`:
    # the round runs while another round of other sequences runs on the producer stage.
    def extend(self, slot: int, tokens: Sequence[int], start: int) -> None: ...
    def commit(self, slot: int, tokens: Sequence[int]) -> None: ...
    def reset(self, slot: int) -> None: ...
    def close(self) -> None: ...


class NativeMtpDrafter:
    """The CUDA program's own MTP head: its draft cache follows the target natively, so only `draft_batch` acts."""

    method = "mtp"
    concurrent = False

    def __init__(self, program: Any, depth: int, lock: Any = None):
        self.program = program
        self.depth = int(depth)
        self.lock = lock
        self.needs = DrafterNeeds(max_window=self.depth + 1)

    def draft_batch(self, slots, pending, count, overlapped=False):
        if self.lock is None:
            return self.program.draft_batch(list(slots), list(pending), count)
        with self.lock:
            return self.program.draft_batch(list(slots), list(pending), count)

    def extend(self, slot, tokens, start):
        pass

    def commit(self, slot, tokens):
        pass

    def reset(self, slot):
        pass

    def save(self, slot):
        return None

    def resume(self, slot, state):
        pass

    def close(self):
        pass
