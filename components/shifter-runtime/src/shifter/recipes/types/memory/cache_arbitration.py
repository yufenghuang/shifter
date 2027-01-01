"""The shared arbiter over a program's expert cache and KV history cache.

A native program (or an adapter over one) measures both caches, resizes them after synchronizing the device, and picks which
experts stay. This module only connects them to runtime/arbitration.py, which decides how many bytes each
holds. Everything else on the card is one mandatory account: when it grows, the caches give way.

Rounds run between steps: when a request is admitted, shortly after its prompt, and every ``interval``
decode steps. Capacity a finished request no longer needs is returned at the next admission, so equal
requests in a row move nothing.

Memory that something else on the card leaves unused can be lent to the caches (runtime/ondemand.py). ``extend(bytes)`` raises
the program's own limits by a loan, or lowers them again; it raises MemoryLimitError if it cannot and changed nothing. They rise by no more than the caches take, so everything else on the
card has exactly the room it had before, and `_settle` never lets it grow into what the caches must return.

The program provides ``cache_bytes``, ``history_cache_bytes``, ``sample_cache_regions(tokens)``,
``settle_cache_regions(after_prompt)``, ``resize_expert_tier(bytes)`` and ``resize_history_cache(bytes)``. A resize
returns the bytes held afterwards; it raises `ResizeRefused` only if the cache is still whole.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from shifter.runtime.arbitration import Arbiter
from shifter.runtime.memory import Claim, MemoryLimitError, MemoryManager
from shifter.runtime.regions import Offer

POOL = "device"
STEP = 32 << 20             # a smaller change does not repay a remap
AFTER_PROMPT = 32           # decode steps before the caches are judged on a new prompt
ADAPT_ROUNDS = 512          # and between later judgements, on every engine, alone or in a split; dev_overrides.expert_adapt_rounds, 0: never


def adapt_rounds(profile):
    return profile.get("dev_overrides", {}).get("expert_adapt_rounds", ADAPT_ROUNDS)


@dataclass
class NativeCache:
    """One native cache as a Resizable region."""
    account: object
    held: object            # () -> bytes the native owner holds
    resize: object          # (bytes) -> bytes held afterwards
    recent: dict = None     # the native sample of the last window

    def offer(self, pool):
        current, wanted = self.account.reserved, self.recent["wanted"]
        if abs(wanted - current) < STEP:
            wanted = current
        # Both caches save bytes on the same link, so bytes stand for seconds.
        return Offer(current=current, minimum=self.recent["minimum"], wanted=wanted,
                     gain_per_byte=self.recent["missed"], loss_per_byte=self.recent["hit"])

    def release(self, pool, size):
        before = self.held()
        self.resize(max(self.recent["minimum"], before - size))
        return before - self.held()

    def granted(self, pool):
        if self.account.reserved - self.held() >= STEP:
            self.resize(self.account.reserved)


class CacheArbitration:
    def __init__(self, program, device_limit, interval, extend=None, account=None):
        self.program, self.interval, self._extend = program, interval, extend
        self.account = account      # the engine's grant that counts this program's memory, if it keeps one
        self.loans = {}             # lender -> bytes the caches must be able to return
        self.memory = MemoryManager(0, {POOL: device_limit})
        self.arbiter = Arbiter(self.memory)
        first = program.sample_cache_regions(1)
        held = {"experts": lambda: program.cache_bytes, "history": lambda: program.history_cache_bytes}
        resize = {"experts": program.resize_expert_tier, "history": program.resize_history_cache}
        self.fixed, *accounts = self.memory.reserve(
            [Claim("model", "fixed", POOL, 0)] + [Claim("model", name, POOL, 0) for name in held])
        self.regions = {}
        for account, name in zip(accounts, held):
            account.grow(held[name]())
            account.bind(held[name])
            self.regions[name] = NativeCache(account, held[name], resize[name], first[name])
            self.arbiter.register(name, self.regions[name], account)
        self.rounds = self.refused = 0
        self.moves = deque(maxlen=64)
        self._left, self._prompt, self._fresh, self._length = None, False, False, 1
        self._settle(first)

    def admitted(self, tokens):
        self._left, self._length = None, int(tokens)
        self.round(tokens, "admission")

    def step(self, tokens, end):
        """Before a forward of ``tokens`` tokens that brings the longest sequence to ``end``."""
        if tokens > 64:
            self._left, self._prompt = AFTER_PROMPT, True
            self._fresh = True
        elif self._left is not None:
            if self._fresh:
                # A prompt streams each expert once per chunk, not once per token, so its routing says nothing
                # about what a decode step fetches. It only says which experts to keep.
                self.program.sample_cache_regions(max(end, self._length))
                self.program.settle_cache_regions(True)
                self._fresh = False
            self._left -= 1
            if self._left <= 0:
                prompt, self._prompt = self._prompt, False
                self._left = self.interval or None
                self.round(max(end, self._length), "prompt" if prompt else "decode")

    def _settle(self, sample):
        """Bring the accounts to what the program holds now; mandatory growth displaces the caches."""
        for region in self.regions.values():
            spare = region.account.available
            if spare > 0:
                region.account.shrink(spare)
            elif spare < 0:
                region.account.grow(-spare)
        pool = self.memory.pool(POOL)
        caches = sum(region.held() for region in self.regions.values())
        fixed = max(0, pool.limit - sample["free"] - caches + sample["headroom"])
        change = fixed - self.fixed.reserved
        if change < 0:
            self.fixed.shrink(-change)
        elif change:
            if change > pool.free:
                try:
                    if change > pool.free + self._spare(sample) - sum(self.loans.values()):
                        raise MemoryLimitError("the rest is borrowed")
                    self.arbiter.require(POOL, change)
                except MemoryLimitError:
                    self.refused += 1       # nothing can be given up safely: the caches stay, the headroom shrinks
            self.fixed.grow(min(change, pool.free))

    def _sample(self, tokens):
        sample = self.program.sample_cache_regions(int(tokens))
        for name, region in self.regions.items():
            region.recent = sample[name]
        return sample

    def _spare(self, sample):
        """Bytes the caches can give up now."""
        return sum(max(0, region.account.reserved - sample[name]["minimum"]) for name, region in self.regions.items())

    def _move_limit(self, size):
        """Change the engine's grant, the local pool and the program's own limit together. ``extend`` comes last: it raises
        MemoryLimitError if it refused and changed nothing, and then the others are put back. After any other error, or if
        putting back fails, the three may disagree: the caches are quarantined and everything lent stays charged."""
        if self.account is not None:
            self.account.extend(size)
        pool = self.memory.pool(POOL)
        pool.limit += size
        try:
            self._extend(size)
        except BaseException as error:
            try:
                pool.limit -= size
                if self.account is not None:
                    self.account.extend(-size)
            except Exception as again:
                self._quarantine(again)
            if not isinstance(error, MemoryLimitError):
                self._quarantine(error)
            raise

    def _quarantine(self, error):
        self.arbiter.broken = (POOL, "limit", "loan", error)
        self.arbiter.failures.append(self.arbiter.broken)
        self.arbiter.check()

    def borrow(self, lender, size):
        """Grow the caches by up to ``size`` bytes of ``lender``. Returns what they took, None before the caches exist."""
        self.arbiter.check()
        if self._extend is None:
            return 0
        if not getattr(self.program, "filled", True):
            return None
        pool, sample = self.memory.pool(POOL), self._sample(self._length)
        wanted = sum(max(0, sample[name]["wanted"] - region.held()) for name, region in self.regions.items())
        size = min(size - getattr(self.program, "move_room", 0), wanted) // STEP * STEP
        if size <= 0:
            return 0
        try:
            self._move_limit(size)
        except MemoryLimitError:
            self.refused += 1
            return self.loans.get(lender, 0)
        self.loans[lender] = self.loans.get(lender, 0) + size
        try:
            self.round(self._length, "loan")
        finally:
            if (unused := min(size, pool.free)) and self.arbiter.broken is None:
                self._return(lender, unused)
        return self.loans.get(lender, 0)

    def _return(self, lender, size):
        """Give free bytes back to ``lender``. If a limit cannot be lowered they stay on loan."""
        try:
            self._move_limit(-size)
        except MemoryLimitError:
            self.refused += 1
            return
        self.loans[lender] -= size
        if not self.loans[lender]:
            del self.loans[lender]

    def repay(self, lender):
        """Shrink the caches by what they borrowed from ``lender``. Returns the bytes they still owe."""
        self.arbiter.check()            # a loan that failed part way may not be on the books
        owed = self.loans.get(lender, 0)
        if not owed:
            return 0
        pool, before = self.memory.pool(POOL), {name: region.held() for name, region in self.regions.items()}
        self._settle(self._sample(self._length))
        try:
            self.arbiter.require(POOL, owed)
        except MemoryLimitError:
            self.refused += 1
        if back := min(owed, pool.free):
            self._return(lender, back)
        self._log("recall", self._length, before)
        return self.loans.get(lender, 0)

    def _log(self, reason, tokens, before):
        after = {name: region.held() for name, region in self.regions.items()}
        if after != before:
            self.moves.append({"round": self.rounds, "reason": reason, "tokens": int(tokens),
                               **{f"{name}_mib": [before[name] >> 20, after[name] >> 20] for name in after}})
        return after

    def round(self, tokens, reason):
        before = {name: region.held() for name, region in self.regions.items()}
        sample = self._sample(tokens)
        self._settle(sample)
        self.arbiter.balance(POOL)
        self.rounds += 1
        if self._log(reason, tokens, before)["experts"] == before["experts"]:
            self.program.settle_cache_regions(False)

    def record(self):
        return {"rounds": self.rounds, "borrowed_bytes": sum(self.loans.values()), "moves": list(self.moves), "refused": self.refused,
                "failures": [f"{name} {step}: {error}" for _, name, step, error in self.arbiter.failures],
                **self.arbiter.statistics,
                "offers": {name: dict(region.recent) for name, region in self.regions.items()},
                "pools": self.memory.statistics(), "disagreements": self.memory.reconcile()}


class CacheLoans:
    """The caches of one program as a borrower of an on-demand grant. ``arbitration`` returns their arbiter, or None before
    they are planned. ``boundary`` is entered around every change: it keeps steps out and waits for work still running."""

    def __init__(self, arbitration, boundary):
        self._arbitration, self._boundary = arbitration, boundary

    def borrow(self, lender, size):
        with self._boundary():
            arbitration = self._arbitration()
            return None if arbitration is None else arbitration.borrow(lender, size)

    def repay(self, lender):
        with self._boundary():
            return self._arbitration().repay(lender)


NATIVE = "memory.arbitration is native: this engine's own cache policy does not return memory on request"
RESIDENT = "every expert is on the card: no cache can grow or give way"


class ArbitratedStage:
    """A stage whose caches may share one grant: the same arbiter whatever the engine."""

    arbitration = None

    def _arbitrate(self, count, start):
        """Runs on whichever thread is about to run this stage, so the program is never resized under a step."""
        if self.arbitration is not None:
            if start == 0:
                self.arbitration.admitted(count)    # a chain learns a request's length chunk by chunk
            self.arbitration.step(count, start + count)
