"""Host memory that requests hold outside the engines' ledger: their bodies, the pixels of their images, the encoded rows.

The memory ledger leaves a headroom to the Python process (memory_ledger.HOST_HEADROOM). An allowance is a fixed part of it that all
requests share. A request takes all it will need of one allowance at once, before it allocates, and waits in line for it. It never waits for
more while it holds some of the same allowance, so the one that holds bytes can always finish and return them.
"""
from __future__ import annotations

from collections import deque
import threading

from .memory import MemoryLimitError


class Share:
    """Bytes of one request. Ends once: `release`, or `strand` if whoever used them may not have stopped."""

    def __init__(self, allowance, size):
        self._allowance, self.size = allowance, size

    def shrink(self, size):
        self._allowance._change(self, min(size, self.size))

    def release(self):
        self._allowance._change(self, 0)

    def strand(self):
        """They stay charged for good."""
        self._allowance._change(self, 0, stranded=True)


class Allowance:
    def __init__(self, name, limit):
        self.name, self.limit = name, limit
        self.held = self.stranded = self.peak = 0
        self._line, self._changed = deque(), threading.Condition()

    def take(self, size, check=lambda: None) -> Share:
        """Waits behind those who came first. ``check`` raises if the request is no longer wanted. One that needs more than the limit
        runs alone: what a single request may need is bounded where it is read (body size, context length)."""
        ticket = object()
        with self._changed:
            self._line.append(ticket)
            try:
                while True:
                    check()
                    if self.stranded and size > self.limit - self.stranded:
                        raise MemoryLimitError(f"{self.name}: {self.stranded >> 20} MiB were lost to a failure, {size >> 20} MiB no longer fit")
                    if self._line[0] is ticket and (not self.held or self.held + self.stranded + size <= self.limit):
                        self.held += size
                        self.peak = max(self.peak, self.held)
                        return Share(self, size)
                    self._changed.wait(.05)
            finally:
                self._line.remove(ticket)
                self._changed.notify_all()

    def _change(self, share, size, stranded=False):
        with self._changed:
            freed, share.size = share.size - size, size
            self.held -= freed
            if stranded:
                self.stranded += freed
            self._changed.notify_all()

    def record(self):
        with self._changed:
            return {"limit_bytes": self.limit, "held_bytes": self.held, "peak_bytes": self.peak, "stranded_bytes": self.stranded,
                    "waiting": len(self._line)}


__all__ = ["Allowance", "Share"]
