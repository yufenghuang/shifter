"""Physical memory accounting: one pool per GPU and one for system RAM.

A pool is a hard limit. An :class:`Account` is one region's claim on one pool:

``minimum``      needed for correct execution at the admitted workload
``reserved``     promised to the account, including growth it has not allocated yet
``allocated``    committed bytes, never above ``reserved``
``reclaimable``  allocated bytes the region says it can return, never counting leased ones
``preferred``    what the region would use for performance

Pools count reservations, so an unused promise is protected from other accounts. An allocation is
charged once however many stages use it. A lease marks a live reader: freed bytes stay allocated
until the last lease ends, so they cannot be handed to anyone else early.

This module records and refuses. It never allocates device memory and never picks what to evict.
"""
from __future__ import annotations

from dataclasses import dataclass
from threading import RLock

HOST = "host"


class MemoryLimitError(RuntimeError):
    """A request did not fit. ``shortfalls`` maps each full pool to the missing bytes."""

    def __init__(self, message, shortfalls=None):
        super().__init__(message)
        self.shortfalls = dict(shortfalls or {})


def _bytes(value) -> int:
    value = int(value)
    if value < 0:
        raise ValueError("byte counts cannot be negative")
    return value


@dataclass(frozen=True)
class Claim:
    """One account to open: everything in a list of claims is granted together or not at all."""

    owner: str
    region: str
    pool: str
    minimum: int
    preferred: int = 0


class Pool:
    def __init__(self, key, limit, lock):
        self.key = key
        self.limit = _bytes(limit)
        self.accounts: list[Account] = []
        self._lock = lock

    @property
    def reserved(self) -> int:
        return sum(account.reserved for account in self.accounts)

    @property
    def allocated(self) -> int:
        return sum(account.allocated for account in self.accounts)

    @property
    def free(self) -> int:
        """Bytes no account has been promised."""
        return self.limit - self.reserved


class Allocation:
    """Committed bytes. Release it once; leases keep it charged until they end."""

    def __init__(self, account, size, key):
        self.account, self.size, self.key = account, size, key
        self.holders = 1
        self.leases = 0
        self.released = False

    def lease(self) -> "Lease":
        with self.account._lock:
            if self.holders == 0 or self.released:
                raise RuntimeError("cannot lease freed memory")
            self.leases += 1
            account = self.account
            # Bytes with a live reader cannot be returned, whatever the region reported before.
            account.reclaimable = min(account.reclaimable, account.allocated - account.leased)
            return Lease(self)

    def free(self):
        """Drop one holder. The bytes return when no holder and no lease remain."""
        with self.account._lock:
            if self.holders == 0:
                raise RuntimeError("memory freed twice")
            self.holders -= 1
            self._retire()

    def _retire(self):
        if self.holders or self.leases or self.released:
            return
        self.released = True
        account = self.account
        account.allocations.remove(self)
        if self.key is not None:
            del account.manager._shared[(account.pool.key, self.key)]
        account.reclaimable = min(account.reclaimable, account.allocated - account.leased)


class Lease:
    def __init__(self, allocation):
        self._allocation = allocation

    def release(self):
        allocation = self._allocation
        if allocation is None:
            return
        with allocation.account._lock:
            self._allocation = None
            allocation.leases -= 1
            allocation._retire()

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.release()


class Account:
    def __init__(self, manager, pool, claim):
        self.manager, self.pool = manager, pool
        self.owner, self.region = claim.owner, claim.region
        self.minimum = claim.minimum
        self.preferred = max(claim.preferred, claim.minimum)
        self.reserved = claim.minimum
        self.reclaimable = 0
        self.allocations: list[Allocation] = []
        self.measure = None       # set by bind(): the native owner's own byte count
        self.closed = False
        self._lock = manager._lock

    @property
    def name(self) -> str:
        return f"{self.owner}/{self.region}@{self.pool.key}"

    @property
    def allocated(self) -> int:
        if self.measure is not None:
            return _bytes(self.measure())
        return sum(allocation.size for allocation in self.allocations)

    def bind(self, measure):
        """Native code allocates inside this reservation and counts its own bytes; ``measure`` reads the count.
        ``None`` ends the binding once the native owner is closed."""
        with self._lock:
            self._open()
            if self.allocations:
                raise RuntimeError(f"{self.name} already holds allocations made here")
            self.measure = measure

    @property
    def leased(self) -> int:
        return sum(allocation.size for allocation in self.allocations if allocation.leases)

    @property
    def available(self) -> int:
        """Reserved bytes not yet allocated."""
        return self.reserved - self.allocated

    def _open(self):
        if self.closed:
            raise RuntimeError(f"{self.name} is closed")

    def grow(self, size):
        """Reserve more, or raise without changing anything."""
        size = _bytes(size)
        with self._lock:
            self._open()
            if size > self.pool.free:
                short = size - self.pool.free
                raise MemoryLimitError(f"{self.name} cannot reserve {size} more bytes: {self.pool.key} is "
                                       f"{short} bytes short", {self.pool.key: short})
            self.reserved += size

    def shrink(self, size):
        """Return reserved bytes that are not allocated. This is how released memory changes hands."""
        size = _bytes(size)
        with self._lock:
            self._open()
            floor = max(self.minimum, self.allocated)
            if size > self.reserved - floor:
                raise RuntimeError(f"{self.name} can return at most {self.reserved - floor} bytes; "
                                   "the rest is allocated or part of its minimum")
            self.reserved -= size

    def extend(self, size):
        """Add bytes that were set aside outside this pool to the pool and this account, or (negative) take them out again."""
        with self._lock:
            self._open()
            if size < 0 and self.reserved + size < max(self.minimum, self.allocated):
                raise MemoryLimitError(f"{self.name} still uses the {-size} bytes it borrowed")
            self.pool.limit += size
            self.reserved += size

    def allocate(self, size, *, shared=None) -> Allocation:
        """Commit reserved bytes. Equal ``shared`` keys in one pool are one allocation."""
        size = _bytes(size)
        with self._lock:
            self._open()
            if self.measure is not None:
                raise RuntimeError(f"{self.name} is allocated by its native owner")
            if shared is not None and (existing := self.manager._shared.get((self.pool.key, shared))):
                if existing.size != size:
                    raise ValueError(f"shared allocation {shared!r} has {existing.size} bytes, not {size}")
                existing.holders += 1
                return existing
            if size > self.available:
                raise MemoryLimitError(f"{self.name} has {self.available} reserved bytes left, "
                                       f"not {size}", {self.pool.key: size - self.available})
            allocation = Allocation(self, size, shared)
            self.allocations.append(allocation)
            if shared is not None:
                self.manager._shared[(self.pool.key, shared)] = allocation
            return allocation

    def report_reclaimable(self, size):
        size = _bytes(size)
        with self._lock:
            if size > self.allocated - self.leased:
                raise ValueError(f"{self.name} cannot reclaim leased or unallocated bytes")
            self.reclaimable = size

    def close(self):
        """Release the claim. Live allocations or leases make this an error, not a leak."""
        with self._lock:
            if self.closed:
                return
            if self.allocations or self.measure is not None:
                raise RuntimeError(f"{self.name} still holds {self.allocated} allocated bytes")
            self.pool.accounts.remove(self)
            self.reserved = 0
            self.closed = True


class MemoryManager:
    """Hard limits for system RAM and for each physical GPU, shared by every preparation."""

    def __init__(self, host_limit, device_limits):
        self._lock = RLock()
        self._shared: dict = {}
        limits = {HOST: host_limit, **device_limits}
        if len(limits) != len(device_limits) + 1:
            raise ValueError(f"{HOST!r} names the system RAM pool, not a device")
        self.pools = {key: Pool(key, limit, self._lock) for key, limit in limits.items()}

    @classmethod
    def for_inventory(cls, inventory, *, host_limit, device_limits, free_bytes=None):
        """Limits by device selector. Every API view of a card lands in its one pool; a limit above
        what the card has free is cut to that. ``free_bytes(device)`` overrides discovery."""
        limits = {}
        for selector, limit in device_limits.items():
            device = inventory.resolve(selector)
            if device.key in limits:
                raise ValueError(f"two VRAM limits name the same GPU, {device.key}")
            room = free_bytes(device) if free_bytes else device.free_bytes
            limits[device.key] = min(_bytes(limit), device.total_bytes if room is None else room)
        return cls(host_limit, limits)

    def pool(self, key) -> Pool:
        try:
            return self.pools[key]
        except KeyError:
            raise ValueError(f"no memory pool for {key!r}") from None

    def reserve(self, claims) -> list[Account]:
        """Open every claim at its minimum, or open none and report every pool that is short."""
        claims = list(claims)
        with self._lock:
            wanted: dict[str, int] = {}
            names = set()
            for claim in claims:
                self.pool(claim.pool)
                _bytes(claim.minimum), _bytes(claim.preferred)
                name = (claim.owner, claim.region, claim.pool)
                if name in names or any((a.owner, a.region) == name[:2] for a in self.pools[claim.pool].accounts):
                    raise ValueError(f"{claim.owner}/{claim.region} already has an account on {claim.pool}")
                names.add(name)
                wanted[claim.pool] = wanted.get(claim.pool, 0) + claim.minimum
            short = {key: size - self.pools[key].free for key, size in wanted.items() if size > self.pools[key].free}
            if short:
                detail = "; ".join(
                    f"{key} needs {wanted[key]} and has {self.pools[key].free} (" + ", ".join(
                        f"{c.owner}/{c.region} {c.minimum}" for c in claims if c.pool == key) + ")"
                    for key in short)
                raise MemoryLimitError(f"minimum requirements do not fit: {detail}", short)
            accounts = []
            for claim in claims:
                account = Account(self, self.pools[claim.pool], claim)
                self.pools[claim.pool].accounts.append(account)
                accounts.append(account)
            return accounts

    def reconcile(self) -> list[str]:
        """Every disagreement between the grants and what is allocated; empty when they agree."""
        with self._lock:
            found = []
            for pool in self.pools.values():
                if pool.reserved > pool.limit:
                    found.append(f"{pool.key} promised {pool.reserved} of {pool.limit} bytes")
                if pool.allocated > pool.limit:
                    found.append(f"{pool.key} holds {pool.allocated} of {pool.limit} bytes")
                found += [f"{account.name} holds {account.allocated} bytes and was granted {account.reserved}"
                          for account in pool.accounts if account.allocated > account.reserved]
            return found

    def statistics(self) -> dict:
        with self._lock:
            return {key: {"limit": pool.limit, "reserved": pool.reserved, "allocated": pool.allocated,
                          "accounts": {f"{a.owner}/{a.region}": {
                              "minimum": a.minimum, "reserved": a.reserved, "allocated": a.allocated,
                              "leased": a.leased, "reclaimable": a.reclaimable, "preferred": a.preferred}
                              for a in pool.accounts}}
                    for key, pool in self.pools.items()}
