"""Whose turn it is to submit work to one Intel GPU.

A model, its native prefill and a vision encoder on the same physical GPU share that GPU's turn: a model holds it for a step or a
prompt, the encoder for one submission or copy, so the steps of a model go on between them. Every GPU has a turn of its own, and no
GPU ever waits for another's.

Why there is one: the native prefill hands a window's state over between its own thread and the caller's, and only one of the two
may submit meanwhile. It is not needed to keep the driver from stopping: two threads did stop for good in it (compute-runtime
26.44, 2026-12-26), but each while a kernel launch moved memory that the host and the GPU share. The driver does that for the shared
memory of all GPUs under locks of the whole process, so no turn of one GPU could prevent it. The engine therefore allocates no
such memory in the server process (ScratchPool::migrating in qwen4_moe/sycl_native/token_forward.cpp); keep it that way.
"""
from __future__ import annotations

from threading import Lock, get_ident
from time import perf_counter
from uuid import UUID
from weakref import WeakValueDictionary


class Turn:
    """A re-entrant lock that a waiting thread gets before the thread that just released it."""

    REASON = "one thread at a time submits to this GPU"

    def __init__(self):
        self._next, self._device = Lock(), Lock()
        self._owner, self._depth = None, 0
        self._waits, self._waited, self._longest = 0, 0.0, 0.0      # written by the owner only

    def __enter__(self):
        if self._owner != get_ident():
            started = None
            if not self._next.acquire(blocking=False):      # held by the first in line, so whoever releases the device queues behind it
                started = perf_counter()
                self._next.acquire()
            try:
                if not self._device.acquire(blocking=False):
                    started = started or perf_counter()
                    self._device.acquire()
            finally:
                self._next.release()
            self._owner = get_ident()
            if started is not None:
                waited = perf_counter() - started
                self._waits += 1
                self._waited += waited
                self._longest = max(self._longest, waited)
        self._depth += 1
        return self

    def __exit__(self, *_):
        self._depth -= 1
        if not self._depth:
            self._owner = None
            self._device.release()

    def statistics(self):
        """How often and how long a thread waited for another one on this GPU; the clock is read only for a wait."""
        return {"reason": self.REASON, "waits": self._waits, "waited_seconds": self._waited, "longest_wait_seconds": self._longest}


_turns, _lookup = WeakValueDictionary(), Lock()       # physical GPU -> its turn, as long as anything on that GPU holds it


def turn_of(device_uuid) -> Turn:
    """The turn of a physical GPU, for a model or encoder to keep while it is open. Looked up when that opens, never while it runs."""
    key = UUID(str(device_uuid))
    with _lookup:
        turn = _turns.get(key)
        if turn is None:
            turn = _turns[key] = Turn()
        return turn


class TurnTaking:
    """A native object whose methods each run in a turn."""

    def __init__(self, native, turn):
        self._native, self._turn = native, turn

    def __getattr__(self, name):
        method = getattr(self._native, name)
        if not callable(method):
            return method
        turn = self._turn

        def call(*args, **options):
            with turn:
                return method(*args, **options)
        return call
