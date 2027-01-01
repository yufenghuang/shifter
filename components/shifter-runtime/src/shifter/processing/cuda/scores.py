"""Backend-owned BF16 score storage and contiguous views."""

from contextlib import nullcontext
from math import prod
from operator import index


class _Lease:
    def __init__(self, pool, capacity, storage):
        self.pool = pool
        self.capacity = capacity
        self.storage = storage

    def __del__(self):
        self.pool.recycle(self.capacity, self.storage)


class NativeScores:
    def __init__(self, lease, shape, offset=0):
        self._lease = lease
        self.shape = shape
        self._offset = offset

    @property
    def device(self):
        return self._lease.pool.device

    @property
    def producer_stream(self):
        return self._lease.pool.producer_stream

    def data_ptr(self):
        return self._lease.storage.address + 2 * self._offset

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, row):
        row = index(row)
        if row < 0:
            row += len(self)
        if len(self.shape) < 2 or not 0 <= row < len(self):
            raise IndexError("score row outside the view")
        shape = self.shape[1:]
        return NativeScores(self._lease, shape, self._offset + row * prod(shape))

    def view(self, *shape):
        if not shape or any(n < 0 for n in shape) or prod(shape) != prod(self.shape):
            raise ValueError("score view shape does not match storage")
        return NativeScores(self._lease, shape, self._offset)

    def rows(self, first, count):
        """``count`` rows from ``first`` on."""
        if len(self.shape) < 2 or first < 0 or count < 1 or first + count > len(self):
            raise IndexError("score rows outside the view")
        row = prod(self.shape[1:])
        return NativeScores(self._lease, (count, *self.shape[1:]), self._offset + first * row)

    def prefix(self, *shape):
        """The first scores of this view, in another shape."""
        if not shape or any(n < 0 for n in shape) or prod(shape) > prod(self.shape):
            raise ValueError("score prefix exceeds storage")
        return NativeScores(self._lease, shape, self._offset)


REQUEST_REGION = "request buffers"


def request_region(budget):
    """What a request makes on the card is charged to the region that a recipe declared for it, if it declared one."""
    within = getattr(budget, "within", None)
    return within(REQUEST_REGION) if callable(within) else nullcontext()


class NativeScorePool:
    """Reuse one allocation per size class after all views have retired. Reserved buffers serve every smaller request.

    All writes are ordered on the recipe stream. Sampler calls finish reading
    their scores before returning, so a retired lease can be reused there.
    """

    def __init__(self, device, producer_stream, vocabulary, allocation_budget=None, runtime="cuda"):
        self.device = device
        self.runtime = runtime
        self.producer_stream = producer_stream
        self.vocabulary = vocabulary
        self.allocation_budget = allocation_budget
        self._idle = {}
        self._reserved = 0
        self._closed = False

    def reserve(self, count, buffers):
        """Allocate `buffers` buffers of `count` rows now. Requests up to that size then need no memory later, when caches
        have grown into what was free."""
        held = [self.allocate(count) for _ in range(buffers)]
        self._reserved = held[0]._lease.capacity
        del held

    def allocate(self, count):
        from shifter.recipes.types.native_runtime import native_module

        native = native_module(self.runtime)
        capacity = 0 if count == 0 else 1 << (count - 1).bit_length()
        if not self._idle.get(capacity) and capacity <= self._reserved and self._idle.get(self._reserved):
            capacity = self._reserved
        if self._idle.get(capacity):
            storage = self._idle[capacity].pop()
        else:
            args = (self.device, capacity * self.vocabulary)
            with request_region(self.allocation_budget):
                storage = (native.ScoreStorage(*args, self.allocation_budget) if self.allocation_budget is not None
                           else native.ScoreStorage(*args))
        return NativeScores(_Lease(self, capacity, storage), (count, self.vocabulary))

    def recycle(self, capacity, storage):
        if not self._closed:
            idle = self._idle.setdefault(capacity, [])
            if not idle or capacity == self._reserved:
                idle.append(storage)

    def close(self):
        self._closed = True
        self._idle.clear()
        self.allocation_budget = None
