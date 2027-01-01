"""Region contract and the shared service that admits, prepares and closes regions.

A region is a model operation with the memory and state it needs. It declares claims before
anything is allocated, prepares inside the accounts it is granted, and releases them on close.
Execution is the region's own native code and is not part of this contract: a fully resident
region runs its kernels directly, with no call into this module per token.

Optional capabilities, used only by the regions that have them:

- :class:`Resizable` renegotiates its grant at safe boundaries (see runtime/arbitration.py).
- :class:`SequenceState` keeps state per sequence slot.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .cleanup import add_note, raise_first
from .memory import Claim, MemoryManager


@dataclass(frozen=True)
class Demand:
    """Bytes one region needs in one pool. ``minimum`` must suffice for correct execution."""

    pool: str
    minimum: int
    preferred: int = 0


@runtime_checkable
class Region(Protocol):
    name: str

    def declare(self) -> list[Demand]:
        """No side effects: the same answer every time until prepared."""

    def prepare(self, accounts: dict) -> None:
        """Allocate and load inside ``accounts`` (pool key -> Account). Raise to abort admission."""

    def close(self) -> None:
        """Wait for outstanding work and free every allocation. Safe after a failed prepare."""


@dataclass(frozen=True)
class Offer:
    """What a resizable region could do in one pool, reported at a safe boundary."""

    current: int                 # bytes reserved now
    minimum: int                 # never below this. More than ``current``: the rest is owed to it before anybody else gets free bytes
    wanted: int                  # bytes it would use
    gain_per_byte: float = 0.0   # expected seconds saved per round for each byte above current
    loss_per_byte: float = 0.0   # expected seconds lost per round for each byte given up


class ResizeRefused(RuntimeError):
    """A resize that changed nothing it did not finish: the region is whole at the size it reports and stays in use. Every
    other error means that its directory, contents and allocations may disagree."""


@runtime_checkable
class Resizable(Protocol):
    """May also define ``sample(pool)``, called once per arbitration round to close a measurement window."""

    def offer(self, pool: str) -> Offer:
        """No side effects: it may be asked several times in one round."""

    def release(self, pool: str, size: int) -> int:
        """Stop using up to ``size`` bytes, free them once their readers finish, and return how
        many are free now. Returning less than asked is allowed, and so is `ResizeRefused` after freeing a part."""

    def granted(self, pool: str) -> None:
        """The account's reservation grew; the region may allocate it. What it leaves unallocated is
        taken back. `ResizeRefused` says that it is usable at the size it reached; any other error ends its use."""


@runtime_checkable
class SequenceState(Protocol):
    def reset(self, slot: int) -> None: ...


class PreparedRegions:
    """The regions of one preparation and the accounts they hold."""

    def __init__(self, owner, regions, accounts):
        self.owner = owner
        self.regions = list(regions)
        self.accounts = accounts            # region name -> {pool: Account}
        self.closed = False

    def reset(self, slot: int):
        for region in self.regions:
            if isinstance(region, SequenceState):
                region.reset(slot)

    def close(self):
        """Close every region. If some fail, the error is raised, they stay charged, and calling this
        again retries only those."""
        if self.closed:
            return
        errors = _unwind(self.regions, self.accounts)
        if errors:
            raise_first(errors)
        self.closed = True


def _unwind(regions, accounts) -> list:
    """Close in reverse order, attempting every region and account. Removes what closed and returns the
    errors. A region that failed keeps its allocated bytes charged, because they may still be in use,
    and returns only the part of its reservation it never allocated."""
    errors = []
    for region in reversed(list(regions)):
        try:
            region.close()
        except Exception as error:
            errors.append(error)
            for account in accounts.get(region.name, {}).values():
                account.minimum = min(account.minimum, account.allocated)
                account.shrink(max(0, account.available))
            continue
        errors += _close_accounts(accounts, region)
        if region.name not in accounts:
            regions.remove(region)
    return errors


def _close_accounts(accounts, region) -> list:
    errors, held = [], accounts.get(region.name, {})
    for pool, account in list(held.items()):
        try:
            account.close()
            del held[pool]
        except Exception as error:
            errors.append(error)
    if not held:
        accounts.pop(region.name, None)
    return errors


class PreparationError(RuntimeError):
    """A preparation failed and part of it could not be released. ``__cause__`` is the original failure,
    ``remains`` still holds the rest, and ``remains.close()`` retries it."""

    def __init__(self, message, remains):
        super().__init__(message)
        self.remains = remains


def prepare_regions(memory: MemoryManager, owner: str, regions) -> PreparedRegions:
    """Admit all regions' minimums at once, then prepare each. Any failure releases everything
    this call acquired and leaves other preparations as they were; if some of it cannot be released,
    PreparationError keeps the rest."""
    regions = list(regions)
    if len({region.name for region in regions}) != len(regions):
        raise ValueError("region names must be unique within a preparation")
    claims = [Claim(owner, region.name, demand.pool, demand.minimum, demand.preferred)
              for region in regions for demand in region.declare()]
    granted = memory.reserve(claims)
    accounts: dict = {}
    for claim, account in zip(claims, granted):
        accounts.setdefault(claim.region, {})[claim.pool] = account
    prepared = []
    try:
        for region in regions:
            prepared.append(region)          # close() must cope with a partial prepare
            region.prepare(accounts.get(region.name, {}))
    except BaseException as failure:
        errors = []
        for region in regions[len(prepared):]:          # never prepared: only their reservations exist
            errors += _close_accounts(accounts, region)
        errors += _unwind(prepared, accounts)
        if not errors:
            raise
        error = PreparationError(f"{owner} could not be prepared ({failure!r}) and {len(errors)} "
                                 "cleanup steps failed", PreparedRegions(owner, prepared, accounts))
        for other in errors:
            add_note(error, f"cleanup failed: {other!r}")
        raise error from failure
    return PreparedRegions(owner, regions, accounts)


class FixedRegion:
    """Resident weights or state: allocate once on each pool, never renegotiate."""

    def __init__(self, name, sizes: dict, load=None):
        self.name, self.sizes, self._load = name, dict(sizes), load
        self.allocations: list = []
        self.value = None

    def declare(self):
        return [Demand(pool, size, size) for pool, size in self.sizes.items()]

    def prepare(self, accounts):
        for pool, size in self.sizes.items():
            self.allocations.append(accounts[pool].allocate(size))
        if self._load is not None:
            self.value = self._load()

    def close(self):
        self.value = None
        while self.allocations:
            self.allocations[-1].free()
            self.allocations.pop()
