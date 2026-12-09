"""Backend-owned BF16 score storage and contiguous views."""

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


class NativeScorePool:
    """Reuse one allocation per size class after all views have retired.

    All writes are ordered on the recipe stream. Sampler calls finish reading
    their scores before returning, so a retired lease can be reused there.
    """

    def __init__(self, device, producer_stream, vocabulary, allocation_budget=None):
        self.device = device
        self.producer_stream = producer_stream
        self.vocabulary = vocabulary
        self.allocation_budget = allocation_budget
        self._idle = {}
        self._closed = False

    def allocate(self, count):
        from shifter import _cuda

        capacity = 0 if count == 0 else 1 << (count - 1).bit_length()
        storage = self._idle.pop(capacity, None)
        if storage is None:
            args = (self.device, capacity * self.vocabulary)
            storage = (_cuda.ScoreStorage(*args, self.allocation_budget) if self.allocation_budget is not None
                       else _cuda.ScoreStorage(*args))
        return NativeScores(_Lease(self, capacity, storage), (count, self.vocabulary))

    def recycle(self, capacity, storage):
        if not self._closed:
            self._idle.setdefault(capacity, storage)

    def close(self):
        self._closed = True
        self._idle.clear()
        self.allocation_budget = None
