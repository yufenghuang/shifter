"""Memory planning for recipes.

A recipe declares what it can place where (``ResourceDeclaration``). From the declaration it
derives its ``Requirements`` (floor and preferred bytes) for the engine, and at preparation it
tries its placement candidates in preference order within the budget the engine gave it
(``prepare_first_fitting``). Declarations have no side effects. Planning never branches on a
resource name or a model family: resource IDs are opaque labels the declaring recipe interprets.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Backing(str, Enum):
    DEVICE = "device"
    HOST = "host"
    FILE = "file"


@dataclass(frozen=True)
class Bytes:
    device: int = 0
    host: int = 0

    def __add__(self, other: "Bytes") -> "Bytes":
        return Bytes(self.device + other.device, self.host + other.host)

    def __sub__(self, other: "Bytes") -> "Bytes":
        return Bytes(self.device - other.device, self.host - other.host)

    def fits(self, limit: "Bytes") -> bool:
        return self.device <= limit.device and self.host <= limit.host


@dataclass(frozen=True)
class PlacementOption:
    """One supported placement. ``minimum`` is what choosing it adds to the resident bytes."""
    binding: str
    backing: Backing
    minimum: Bytes = Bytes()
    # Large RAM offload needs explicit permission; bounded ingress buffers do not.
    requires_host_permission: bool = False


@dataclass(frozen=True)
class MovableResource:
    id: str
    logical_bytes: int
    transfer_unit_bytes: int
    mutable: bool
    options: tuple[PlacementOption, ...]  # preference order, already narrowed by profile settings
    user_selected: bool = False


@dataclass(frozen=True)
class CacheDemand:
    """A device cache that is useful between ``minimum`` and ``maximum`` bytes."""
    id: str
    minimum: int
    maximum: int
    # Expected round time saved per byte, measured or estimated by the recipe.
    value_per_byte: float = 0.0
    # A resizable cache can grow after loading; a fixed one is sized once, at preparation.
    resizable: bool = False
    # The resource the cache serves and the bindings of it that leave the cache idle (a cache
    # of offloaded experts is idle when the experts are resident). Empty: always in use.
    serves: str = ""
    idle_bindings: tuple[str, ...] = ()

    def used_by(self, plan: "Plan") -> bool:
        return not self.serves or plan.binding(self.serves) not in self.idle_bindings


@dataclass(frozen=True)
class ResourceDeclaration:
    resident: Bytes
    resources: tuple[MovableResource, ...] = ()
    # Earlier IDs choose first when options compete for a shared budget.
    priority: tuple[str, ...] = ()
    caches: tuple[CacheDemand, ...] = ()


@dataclass(frozen=True)
class Limits:
    available: Bytes
    host_offload: bool = False
    file_offload: bool = False


class Reason(str, Enum):
    PREFERRED = "preferred placement fits"
    USER = "user setting"
    HOST_DISABLED = "RAM offload is disabled"
    FILE_DISABLED = "SSD offload is disabled"
    DEVICE_LIMIT = "VRAM budget"
    HOST_LIMIT = "host memory budget"
    OTHER_RESOURCES = "shared budget with other required resources"
    PREPARATION_CAPACITY = "capacity check during preparation"


@dataclass(frozen=True)
class Placement:
    resource: str
    option: PlacementOption
    preferred: str
    reason: Reason


@dataclass(frozen=True)
class Plan:
    placements: tuple[Placement, ...]  # declaration order
    minimum: Bytes

    def binding(self, resource: str) -> str:
        return next(p.option.binding for p in self.placements if p.resource == resource)

    def bindings(self) -> dict[str, str]:
        return {p.resource: p.option.binding for p in self.placements}


@dataclass(frozen=True)
class Requirements:
    """What an instance needs from the engine, derived from its declaration.

    ``floor``: the smallest budget it can always serve in (its smallest plan, every cache at its
    minimum). ``preferred``: above this, memory buys nothing (its first plan, every cache it uses
    at its maximum, plus the request reserve). ``reserve``: device memory it keeps free beyond
    what preparation used, for request-time growth (KV pages, index pages, score buffers, graphs).
    """
    floor: Bytes
    preferred: Bytes
    reserve: Bytes = Bytes()
    host_offload: bool = False
    file_offload: bool = False


@dataclass
class Placed:
    """What preparation chose: the plan that fit and the candidates refused before it."""
    plan: Plan
    refused: list[str] = field(default_factory=list)


class CapacityError(RuntimeError):
    """Preparation found less room than planned for a placement."""

    def __init__(self, message: str, missing: int = 0):
        super().__init__(message)
        self.missing = missing


def option_reason(option: PlacementOption, free: Bytes, limits: Limits, user_selected: bool = False) -> Reason:
    # An explicit placement setting authorizes its own tier.
    if option.backing is Backing.FILE and not (limits.file_offload or user_selected):
        return Reason.FILE_DISABLED
    if option.requires_host_permission and not (limits.host_offload or user_selected):
        return Reason.HOST_DISABLED
    if option.minimum.device > free.device:
        return Reason.DEVICE_LIMIT
    if option.minimum.host > free.host:
        return Reason.HOST_LIMIT
    return Reason.PREFERRED


def validate_declaration(declaration: ResourceDeclaration) -> None:
    """A selected or required resource must offer at least one placement."""
    ids = [resource.id for resource in declaration.resources]
    if len(set(ids)) != len(ids):
        raise ValueError("resource declarations need distinct IDs")
    for resource in declaration.resources:
        if not resource.options:
            raise ValueError(f"{resource.id}: the recipe has no compatible binding for this placement")
    for cache in declaration.caches:
        if cache.minimum < 0 or cache.maximum < cache.minimum:
            raise ValueError(f"{cache.id}: a cache minimum exceeds its maximum")


def candidate_plans(declaration: ResourceDeclaration, limits: Limits):
    """Yield every plan that fits ``limits``, most preferred first.

    Resources choose in priority order (then declaration order); each tries its options in
    preference order. A placement records why the preferred option was skipped.
    """
    resources = declaration.resources
    rank = {rid: i for i, rid in enumerate(declaration.priority)}
    order = sorted(range(len(resources)), key=lambda i: rank.get(resources[i].id, len(rank)))
    chosen: list[Placement | None] = [None] * len(resources)

    def visit(position: int, minimum: Bytes):
        if position == len(order):
            yield Plan(tuple(chosen), minimum)
            return
        index = order[position]
        resource = resources[index]
        preferred = resource.options[0]
        skipped = option_reason(preferred, limits.available - minimum, limits, resource.user_selected)
        for option in resource.options:
            if option_reason(option, limits.available - minimum, limits, resource.user_selected) is not Reason.PREFERRED:
                continue
            reason = (Reason.USER if resource.user_selected else Reason.PREFERRED) if option is preferred else skipped
            chosen[index] = Placement(resource.id, option, preferred.binding, reason)
            yielded = 0
            for plan in visit(position + 1, minimum + option.minimum):
                yielded += 1
                yield plan
            if option is preferred:
                # Plans with the preferred option were offered and preparation refused them,
                # or none fit beside the other resources.
                skipped = Reason.PREPARATION_CAPACITY if yielded else Reason.OTHER_RESOURCES

    if declaration.resident.fits(limits.available):
        yield from visit(0, declaration.resident)


def minimum_plan(declaration: ResourceDeclaration, limits: Limits) -> Plan | None:
    """The fitting plan with the fewest device bytes: a profile's floor."""
    best = None
    for plan in candidate_plans(declaration, limits):
        if best is None or plan.minimum.device < best.minimum.device:
            best = plan
    return best


def requirements(declaration: ResourceDeclaration, limits: Limits, reserve: Bytes = Bytes()) -> Requirements:
    """Floor and preferred bytes of a declaration under ``limits`` (capacity and permissions)."""
    floor = preferred = None
    for plan in candidate_plans(declaration, limits):
        low = plan.minimum + Bytes(sum(c.minimum for c in declaration.caches if c.used_by(plan)), 0)
        if floor is None or low.device < floor.device:
            floor = low
        if preferred is None:
            preferred = plan.minimum + Bytes(sum(c.maximum for c in declaration.caches if c.used_by(plan)), 0) + reserve
    if floor is None:
        return None
    return Requirements(floor, preferred, reserve, limits.host_offload, limits.file_offload)


def prepare_first_fitting(declaration: ResourceDeclaration, limits: Limits, prepare, errors=()):
    """Prepare the first candidate plan that fits; ``prepare(plan)`` raises a capacity error to
    refuse one. Returns the prepared object and the ``Placed`` record."""
    refused = []
    for candidate in candidate_plans(declaration, limits):
        try:
            return prepare(candidate), Placed(candidate, refused)
        except (CapacityError,) + tuple(errors) as error:
            chosen = ", ".join(f"{k}={v or 'automatic'}" for k, v in candidate.bindings().items())
            refused.append(f"{chosen}: {error}")
    detail = "; ".join(refused) or "no supported placement fits the profile's memory limits"
    raise CapacityError(f"no placement fits the memory budget: {detail}. "
                        "Check memory.vram_limit_gib, memory.ram_limit_gib and memory.ssd_offload.")


def split_caches(caches: tuple[CacheDemand, ...], room: int) -> tuple[dict[str, int], int]:
    """Grant cache minimums first, then spare bytes by value per byte (declaration order on ties).

    Returns the sizes and the shortfall when the minimums alone do not fit.
    """
    need = sum(cache.minimum for cache in caches)
    if need > room:
        return {cache.id: 0 for cache in caches}, need - room
    sizes = {cache.id: cache.minimum for cache in caches}
    slack = room - need
    for cache in sorted(caches, key=lambda c: -c.value_per_byte):
        extra = min(slack, cache.maximum - cache.minimum)
        sizes[cache.id] += extra
        slack -= extra
    return sizes, 0


def describe(plan: Plan) -> list[str]:
    lines = []
    for placement in plan.placements:
        line = f"{placement.resource}: {placement.option.binding or 'automatic'}"
        if placement.reason in (Reason.PREFERRED, Reason.USER):
            line += " (user setting)" if placement.reason is Reason.USER else " (recipe default)"
        else:
            line += f" (preferred {placement.preferred or 'automatic'} skipped: {placement.reason.value})"
        lines.append(line)
    return lines
