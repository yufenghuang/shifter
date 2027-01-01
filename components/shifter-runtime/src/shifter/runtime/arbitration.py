"""Moves device memory between resizable regions at safe boundaries.

Each region says what it holds, the least it can run with, what it would use and what a byte is
worth to it. The arbiter returns surplus to the pool, then grows the regions that gain the most,
taking from another only when the gain clearly exceeds that region's loss. Bytes change hands only
after the donor confirms they are free.

A round has three steps. ``sample`` closes each region's measurement window once. ``offer`` only
reads, so it can be asked again after a donation. ``release`` and ``granted`` apply the decision, and
the accounts, not the return values, say what moved. Resizing is optional: when a region refuses
(`ResizeRefused`, or `MemoryLimitError` from its own account), unused bytes go back to the pool and
then to the donors, the region is left alone for ``cooldown`` rounds, and the error is kept in
``failures``.

Any other error may have left the region half changed. The arbiter cannot tell from byte counts whether
its contents are right, so it raises `ResizeFailed`, keeps every byte of the region charged and refuses
further rounds. Whoever runs the model must not take another step with it.
"""
from __future__ import annotations

from collections import deque

from .memory import MemoryLimitError
from .regions import Offer, ResizeRefused


class ResizeFailed(RuntimeError):
    """A region may be half changed: the execution that uses it must end. ``__cause__`` is the region's error."""


class Arbiter:
    def __init__(self, memory, margin=1.5, cooldown=8):
        self.memory, self.margin, self.cooldown = memory, margin, cooldown
        self.regions: dict = {}             # pool -> {name: (region, account)}
        self.failures: deque = deque(maxlen=32)      # (pool, region, step, error)
        self.broken = None                  # (pool, region, step, error) of a resize that failed part way
        self._resting: dict = {}            # (pool, region) -> rounds left before it may grow again
        self.statistics = dict.fromkeys(("granted_bytes", "released_bytes", "declined", "failed"), 0)

    def register(self, name, region, account):
        entries = self.regions.setdefault(account.pool.key, {})
        if name in entries:
            raise ValueError(f"{name} is already arbitrated on {account.pool.key}")
        entries[name] = (region, account)

    def unregister(self, name):
        for pool, entries in self.regions.items():
            entries.pop(name, None)
            self._resting.pop((pool, name), None)

    def _failed(self, pool, name, step, error):
        self.statistics["failed"] += 1
        self.failures.append((pool, name, step, error))
        if not isinstance(error, (ResizeRefused, MemoryLimitError)):
            self.broken = (pool, name, step, error)
            self.check()
        self._resting[(pool, name)] = self.cooldown

    def check(self):
        if self.broken is not None:
            pool, name, step, error = self.broken
            raise ResizeFailed(f"{name} on {pool} failed during {step} and may be half changed: {error}") from error

    def _give(self, pool, name, size):
        """Take up to ``size`` bytes. Whatever the region really freed is returned, even if it refused."""
        region, account = self.regions[pool][name]
        spare, before = account.available, account.reserved
        try:
            region.release(pool, size)
        except BaseException as error:
            self._failed(pool, name, "release", error)
        freed = min(max(0, account.available - spare), account.reserved - account.minimum)
        if freed > 0:
            account.shrink(freed)
        self.statistics["released_bytes"] += before - account.reserved
        return before - account.reserved

    def _grow(self, pool, name, size):
        """Grant ``size`` free bytes; what the region did not allocate returns to the pool."""
        region, account = self.regions[pool][name]
        spare, before = account.available, account.reserved
        account.grow(size)
        try:
            region.granted(pool)
        except BaseException as error:
            self._failed(pool, name, "grow", error)
        unused = min(max(0, account.available - spare), account.reserved - before)
        if unused:
            account.shrink(unused)
        got = account.reserved - before
        self.statistics["granted_bytes"] += got
        return got

    def _offers(self, pool) -> dict:
        return {name: region.offer(pool) for name, (region, _) in self.regions.get(pool, {}).items()}

    def _spendable(self, pool):
        """Free bytes that are not owed to a region below its minimum."""
        return self.memory.pool(pool).free - sum(max(0, offer.minimum - offer.current) for offer in self._offers(pool).values())

    def balance(self, pool) -> dict:
        self.check()
        for region, _ in self.regions.get(pool, {}).values():
            if sample := getattr(region, "sample", None):
                sample(pool)
        offers = self._offers(pool)
        changes = dict.fromkeys(offers, 0)
        resting = {name for name in offers if self._resting.get((pool, name))}
        for name in resting:
            self._resting[(pool, name)] -= 1
        for name, offer in offers.items():
            if (surplus := offer.current - max(offer.wanted, offer.minimum)) > 0:
                changes[name] -= self._give(pool, name, surplus)
        # What a region needs to run comes before what any other would like, whatever a byte is worth to them.
        for name, offer in offers.items():
            if (owed := offer.minimum - offer.current) > 0 and name not in resting:
                for donor in sorted(offers, key=lambda other: (offers[other].loss_per_byte, other)):
                    short = owed - self.memory.pool(pool).free
                    if short <= 0:
                        break
                    current = self.regions[pool][donor][0].offer(pool)
                    if (spare := current.current - current.minimum) > 0:
                        changes[donor] -= self._give(pool, donor, min(short, spare))
                if (take := min(owed, self.memory.pool(pool).free)) > 0:
                    changes[name] += self._grow(pool, name, take)
        takers = sorted((name for name, offer in offers.items() if offer.wanted > offer.current and name not in resting),
                        key=lambda name: (-offers[name].gain_per_byte, name))
        for name in takers:
            offer = offers[name]
            need = offer.wanted - offer.current - max(0, changes[name])
            if need <= 0:
                continue
            donors = sorted((other for other, o in offers.items() if other != name and changes[other] <= 0
                             and o.loss_per_byte * self.margin < offer.gain_per_byte),
                            key=lambda other: (offers[other].loss_per_byte, other))
            gave = {}
            for donor in donors:
                short = need - self._spendable(pool)
                if short <= 0:
                    break
                current = self.regions[pool][donor][0].offer(pool)
                spare = current.current - current.minimum
                if spare > 0:
                    gave[donor] = self._give(pool, donor, min(short, spare))
                    changes[donor] -= gave[donor]
            take = min(need, self._spendable(pool))
            got = self._grow(pool, name, take) if take > 0 else 0
            changes[name] += got
            if not got:
                self.statistics["declined"] += 1
            if self._resting.get((pool, name)):         # it failed: the donors may have their bytes back
                for donor, size in gave.items():
                    back = min(size, self.memory.pool(pool).free)
                    if back > 0 and not self._resting.get((pool, donor)):
                        changes[donor] += self._grow(pool, donor, back)
        return changes

    def require(self, pool, size):
        """Make ``size`` bytes unreserved for a mandatory claim, taking optional bytes from regions,
        least valuable first. Raises MemoryLimitError if they cannot give enough."""
        self.check()
        offers = self._offers(pool)
        owed = sum(max(0, o.minimum - o.current) for o in offers.values())      # not free for the claim either
        possible = self.memory.pool(pool).free - owed + sum(max(0, o.current - o.minimum) for o in offers.values())
        for name in sorted(offers, key=lambda n: (offers[n].loss_per_byte, n)):
            short = size + owed - self.memory.pool(pool).free
            if short <= 0 or possible < size:
                break
            spare = offers[name].current - offers[name].minimum
            if spare > 0:
                self._give(pool, name, min(short, spare))
        short = size + owed - self.memory.pool(pool).free
        if short > 0:
            raise MemoryLimitError(f"{pool} cannot free {size} bytes: {short} short", {pool: short})


def _allocate(add, *args):
    """``add`` allocates before it changes anything else, so its failure is a refusal."""
    try:
        add(*args)
    except MemoryLimitError:
        raise
    except (MemoryError, RuntimeError) as error:
        raise ResizeRefused(f"no memory to grow: {error}") from error


class SparseKVBudget:
    """The history cache of a :class:`~shifter.regions.shared.kv.manager.SparseKV` as a resizable
    region. It wants to hold every committed block older than the window, up to ``limit_blocks``."""

    def __init__(self, kv, account, *, limit_blocks, seconds_per_byte):
        self.kv, self.account, self.limit = kv, account, limit_blocks
        self.seconds_per_byte = seconds_per_byte
        self._seen = self._recent = (0, 0)          # totals at the last sample; hits and misses in the last window

    def sample(self, pool):
        now = self.kv.statistics["cache_hits"], self.kv.statistics["misses"]
        self._recent, self._seen = (now[0] - self._seen[0], now[1] - self._seen[1]), now

    def _older_blocks(self):
        kv = self.kv
        return sum(max(0, kv.blocks(slot, layer) - kv.window_blocks)
                   for slot in range(len(kv.sequences)) for layer in range(kv.geometry.layers))

    def offer(self, pool):
        kv, block = self.kv, self.kv.geometry.block_bytes
        chunk = kv.chunk_blocks
        floor = -(-kv.max_selected // chunk) * chunk
        wanted = max(floor, -(-min(self.limit, self._older_blocks()) // chunk) * chunk)
        recent_hits, recent_misses = self._recent
        capacity = kv.cache_capacity
        extra = self.account.reserved - kv.cache_bytes
        return Offer(current=self.account.reserved,
                     minimum=extra + floor * block,
                     wanted=extra + wanted * block,
                     gain_per_byte=recent_misses * block * self.seconds_per_byte / max(1, (wanted - capacity) * block),
                     loss_per_byte=recent_hits * block * self.seconds_per_byte / max(1, capacity * block))

    def release(self, pool, size):
        block = self.kv.geometry.block_bytes
        return self.kv.shrink(-(-size // block)) * block

    def granted(self, pool):
        chunk = self.kv.chunk_blocks * self.kv.geometry.block_bytes
        while self.account.available >= chunk:
            _allocate(self.kv.grow, self.kv.chunk_blocks)


class ExpertBudget:
    """Persistent expert slots of an ExpertResidency as a resizable region. It wants every expert
    resident; a chunk can go only if each of its experts keeps a RAM copy."""

    def __init__(self, experts, account, *, seconds_per_byte):
        self.experts, self.account = experts, account
        self.seconds_per_byte = seconds_per_byte
        self._seen = self._recent = (0, 0)          # totals at the last sample; hits and stagings in the last window

    def sample(self, pool):
        now = self.experts.statistics["hits"], self.experts.statistics["staged"]
        self._recent, self._seen = (now[0] - self._seen[0], now[1] - self._seen[1]), now

    def _releasable(self):
        return {layer: size for layer in self.experts.layers if (size := self.experts.releasable(layer))}

    def offer(self, pool):
        experts = self.experts
        missing = sum((s.spec.experts - len(s.owner)) * s.spec.expert_bytes for s in experts.layers.values())
        held = sum(len(s.owner) * s.spec.expert_bytes for s in experts.layers.values())
        recent_hits, recent_staged = self._recent
        cost = experts.block_bytes * self.seconds_per_byte
        return Offer(current=self.account.reserved,
                     minimum=self.account.reserved - self.experts.releasable_total(),
                     wanted=self.account.reserved + missing,
                     gain_per_byte=recent_staged * cost / max(1, missing),
                     loss_per_byte=recent_hits * cost / max(1, held))

    def release(self, pool, size):
        freed = 0
        while freed < size:
            candidates = self._releasable()
            if not candidates:
                break
            # Shrink the layer with the most slots, so capacity stays even.
            layer = max(candidates, key=lambda n: (len(self.experts.layers[n].owner), n))
            freed += self.experts.release_chunk(layer)
        return freed

    def granted(self, pool):
        while True:
            layers = [n for n, s in self.experts.layers.items()
                      if len(s.owner) < s.spec.experts
                      and min(self.experts.chunk_slots, s.spec.experts - len(s.owner)) * s.spec.expert_bytes
                      <= self.account.available]
            if not layers:
                return
            _allocate(self.experts.add_slots, min(layers, key=lambda n: (len(self.experts.layers[n].owner), n)))
