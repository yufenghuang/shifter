"""What a model supplies to run on a layer split."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

UPLOAD_CHUNK = 2048             # rows that a stage takes at a time where prompts run as a pipeline


@dataclass(frozen=True)
class SplitGeometry:
    """What the shared code must know of the model's shape."""

    layers: int
    vocabulary: int
    hidden: int                 # elements of one block input, which drafters read
    row_elements: int           # elements that cross between two stages for one token: all residual streams
    first_layers: int = 0       # the first stage holds at least so many layers,
    first_reason: str = ""      # because of this


@dataclass(frozen=True)
class SplitSettings:
    """The profile's settings that decide what a split must hold."""

    slots: int
    context: int
    declaration: Any = None     # `DrafterDeclaration`, or None
    supplied: int = 0           # rows of a window of copied text


@dataclass(frozen=True)
class EngineRounds:
    """What one engine verifies and drafts with this model, as measured on one card with every layer."""

    window: int                                 # rows of one sequence's window with every expert on the card
    pass_rows: int                              # rows of one pass over several sequences, likewise
    recovery: str                               # how it takes rejected rows back
    verify_ms: Mapping[int, float] | None = None        # rows of a window -> a verified and committed round
    costs: Mapping[str, Any] = field(default_factory=dict)      # method -> `RoundCost` of several sequences
    draft_ms: Mapping[str, float] = field(default_factory=dict)         # method -> its drafts of one round,
    draft_token_ms: Mapping[str, float] = field(default_factory=dict)   # or one drafted token

    def drafts(self, method, window):
        """The time of one sequence's drafts for a window. What nobody measured costs nothing, so it gets no credit either."""
        return self.draft_ms.get(method, self.draft_token_ms.get(method, 0.0) * (window - 1))


class Drafting:
    """A model's drafters on a layer split. A model that has none leaves `SplitModel.drafting` out."""

    trial_depths = ()           # draft lengths that several sequences compare by their measured speed
    sampled_window = None       # rows of a sampled window where whole score rows cross to the host

    def resolve(self, profile, config):
        """The profile's request, as a `shifter.recipes.drafting.DraftRequest`."""
        raise NotImplementedError

    def check(self, request, backends):
        """Refuse a request that these stages cannot serve."""

    def declare(self, request, overrides, layers):
        """The `DrafterDeclaration` of a request with a drafter."""
        raise NotImplementedError

    def rounds(self, backend) -> EngineRounds:
        raise NotImplementedError

    def drafter_bytes(self, declaration, artifact, slots):
        """Device memory of a drafter with weights of its own: a bound its ledger enforces."""
        return 0

    def block_bytes(self, config, context, slots):
        """Device memory of a drafter that shares the last stage of an engine whose program does not count it itself."""
        return 0

    def drafter(self, execution, declaration, card, features, depth, speculation, window):
        """The drafter on its card, and the ledger of its memory if it has one of its own."""
        raise NotImplementedError


@dataclass(frozen=True)
class SplitModel:
    recipes: Mapping[str, Any]                  # engine -> the recipe of one stage: `resolve`, `prepare`, `stage_needs`
    geometry: Callable[[Mapping], SplitGeometry]        # of the artifact's config
    layer_sizes: Callable[[Any, SplitSettings], tuple]  # context -> each layer's expert planes in bytes, and its `LayerDemand`
    drafting: Drafting | None = None
    head: str = "lm_head.weight"                # the tensor that scores a row
    backing: Mapping[str, str] = field(default_factory=dict)    # where stages keep the model's own tables
    set_media: Callable | None = None           # (native program, slot, `PromptMedia` or None)
    cache_regions: Callable | None = None       # (Intel weights, slots) -> what the cache arbiter divides
    stage_tokens: Callable | None = None        # (chunk, context, limits in GiB, bounded pools) -> rows of a pipelined prompt step
