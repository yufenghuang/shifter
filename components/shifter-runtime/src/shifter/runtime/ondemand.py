"""Device memory of a component that works only now and then, lent to caches while it is not loaded.

A component such as an image encoder needs its whole working set while it runs and nothing in between. The models on its GPU
are planned without that memory, so they are known to fit beside it. An `OnDemandGrant` then lends it to their caches, and
takes it back before the component is opened again: a cache returns to a size it is known to run with.

A borrower is a cache owner that can grow by a loan and give it back:

- ``borrow(lender, size)`` returns the bytes it took, or None while it cannot tell yet and wants to be asked again;
- ``repay(lender)`` returns the bytes it still owes.

Both run on the thread that runs the models, between two steps (``between_steps``), because only there no command reads the
caches. Whoever asks for the component waits for that without holding anything a model needs.

`OnDemandComponent` opens the component at its first use, keeps it for ``idle_timeout`` seconds after the last one, and closes
it. Without a timeout it stays loaded.

A component's ``close()`` raises if some of its memory was not freed, and may be called again for the rest. Until such a call
succeeds the memory stays charged: nothing of the grant is lent, and the component is not opened a second time beside it.
"""
from __future__ import annotations

from contextlib import contextmanager
import logging
import threading
import time

from .cleanup import attempt, note
from .memory import MemoryLimitError

logger = logging.getLogger(__name__)
AGAIN = object()        # returned by a task that wants to run at the next boundary too


def equal_share(room, borrowers):
    """The bytes to offer the first of ``borrowers``. The rest is offered to the others, with whatever this one leaves."""
    return room // len(borrowers)


class OnDemandGrant:
    """``size`` bytes of one GPU, set aside for a component. ``keep`` bytes of them are never lent."""

    def __init__(self, name, size, keep=0, share=equal_share):
        self.name, self.size, self.keep, self.share = name, size, min(keep, size), share
        self.held = False           # the component has it, or is about to
        self.uncertain = False      # the component failed to close: it may still hold any part of the grant
        self.limits = ()            # why some or all of it is not lent
        self._borrowers, self._between_steps = (), None
        self._loans = {}
        self.statistics = {"recalls": 0, "recall_seconds": 0.0, "refused_recalls": 0, "lent_total_bytes": 0, "peak_lent_bytes": 0}

    @property
    def lent(self):
        return sum(self._loans.values())

    def connect(self, borrowers, between_steps, limits=()):
        self._borrowers, self._between_steps, self.limits = tuple(borrowers), between_steps, tuple(limits)
        if not self.held:
            self._offer()

    def acquire(self):
        """Take the grant back whole. Raises MemoryLimitError if a borrower cannot repay, or if the grant is in doubt."""
        if self.uncertain:
            raise MemoryLimitError(f"{self.name}: its earlier memory was not released")
        self.held = True
        if not self._borrowers:
            return
        began = time.perf_counter()
        try:
            self._between_steps(self._recall).result()
        except BaseException:
            self.statistics["refused_recalls"] += 1
            self.held = False       # what was not returned is still owed; the next attempt asks again
            self._offer()
            raise
        finally:
            self.statistics["recalls"] += 1
            self.statistics["recall_seconds"] += time.perf_counter() - began

    def release(self):
        """The component has freed its memory."""
        if self.uncertain:
            return
        self.held = False
        self._offer()

    def _offer(self):
        if self._borrowers:
            try:
                self._between_steps(self._lend)
            except RuntimeError:            # the server is closing
                pass

    def _lend(self):
        waiting = False
        for index, borrower in enumerate(self._borrowers):
            if self.held:                   # wanted back already; the recall is queued behind this
                return None
            room = self.size - self.keep - self.lent
            if room <= 0:
                break
            if borrower in self._loans:
                continue
            offer = min(room, self.share(room, self._borrowers[index:]))
            try:
                taken = borrower.borrow(self, offer)
            except Exception as error:      # how much it holds is unknown: count all of it until it repays
                logger.warning("%s: a cache failed while it took borrowed memory: %s", self.name, error)
                taken = offer
            if taken is None:
                waiting = True
            elif taken:
                self._loans[borrower] = taken
                self.statistics["lent_total_bytes"] += taken
                self.statistics["peak_lent_bytes"] = max(self.statistics["peak_lent_bytes"], self.lent)
        return AGAIN if waiting else None

    def _recall(self):
        failure = None
        for borrower in tuple(self._loans):
            try:
                owed = borrower.repay(self)
            except Exception as error:      # the others still pay
                failure = failure or error
                continue
            if owed:
                self._loans[borrower] = owed
            else:
                del self._loans[borrower]
        if failure is not None:
            raise failure
        if self.lent:
            raise MemoryLimitError(f"{self.name}: {self.lent >> 20} MiB of its memory are still in use by a model")

    def record(self):
        return {"size_bytes": self.size, "kept_bytes": self.keep, "lent_bytes": self.lent, "held": self.held,
                "uncertain": self.uncertain, "limits": list(self.limits), **self.statistics}


class OnDemandComponent:
    def __init__(self, open_component, *, grant=None, idle_timeout=None, eager=False):
        if idle_timeout is not None and idle_timeout < 0:
            raise ValueError("the idle timeout cannot be negative")
        self._open, self.grant, self.idle_timeout = open_component, grant, idle_timeout
        self._use = threading.Lock()                    # one user at a time; also held to close it
        self._state = threading.Condition()
        self._interest = 0                              # users now and soon
        self._deadline = None
        self._closed = False
        self.current = None
        self._unreleased = None                         # a component whose close() failed
        self.statistics = {"loads": 0, "load_seconds": 0.0, "unloads": 0, "unload_seconds": 0.0}
        self._thread = None
        if eager:
            with self._use:
                self._ready()
            self._idle_from_now()
        if idle_timeout is not None:
            self._thread = threading.Thread(target=self._expire, name="shifter-idle", daemon=True)
            self._thread.start()

    def connect(self, borrowers, between_steps, limits=()):
        """Once the models are prepared. The first idle period starts here."""
        if self.grant is not None:
            self.grant.connect(borrowers, between_steps, limits)
        self._idle_from_now()

    @contextmanager
    def interest(self):
        """Keeps the component from being closed between the uses of one request. Does not open it or renew its idle time."""
        with self._state:
            self._interest += 1
        try:
            yield
        finally:
            with self._state:
                self._interest -= 1
                self._state.notify_all()

    @contextmanager
    def use(self, check=lambda: None):
        """The open component, for this caller alone. ``check`` raises if the caller no longer wants it. A failure inside
        closes it, because what the device holds is then unknown."""
        with self.interest(), self._use:
            check()
            component = self._ready(check)
            try:
                yield component
            except Exception as error:
                failed = []
                attempt(failed, self._shut)
                note(error, failed)
                raise
            finally:
                self._idle_from_now()

    def _idle_from_now(self):
        if self.idle_timeout is not None:
            with self._state:
                self._deadline = time.monotonic() + self.idle_timeout
                self._state.notify_all()

    def _ready(self, check=lambda: None):
        if self._closed:
            raise RuntimeError("server is closed")
        if self.current is None:
            self._reclaim()
            if self.grant is not None:
                self.grant.acquire()
            try:
                check()
                began = time.perf_counter()
                self.current = self._open()
            except BaseException:
                if self.grant is not None:
                    self.grant.release()
                raise
            self.statistics["loads"] += 1
            self.statistics["load_seconds"] += time.perf_counter() - began
        return self.current

    def _shut(self):
        """Close it and hand its memory back. The caller holds ``_use``."""
        component, self.current = self.current, None
        if component is None:
            return
        began = time.perf_counter()
        try:
            component.close()
        except BaseException:
            self._unreleased = component
            if self.grant is not None:
                self.grant.uncertain = True
            raise
        self.statistics["unloads"] += 1
        self.statistics["unload_seconds"] += time.perf_counter() - began
        if self.grant is not None:
            self.grant.release()

    def _reclaim(self):
        """Finish a close that failed. Until that succeeds the component cannot be opened."""
        if self._unreleased is None:
            return
        try:
            self._unreleased.close()
        except Exception as error:
            raise MemoryLimitError("a component cannot be opened again: its earlier memory was not released") from error
        self._unreleased = None
        self.statistics["unloads"] += 1
        if self.grant is not None:
            self.grant.uncertain = False

    def _due(self):
        return self.current is not None and not self._interest and self._deadline is not None and time.monotonic() >= self._deadline

    def _expire(self):
        while True:
            with self._state:
                while not self._closed and not self._due():
                    waits = self.current is None or self._interest or self._deadline is None
                    self._state.wait(None if waits else max(0.0, self._deadline - time.monotonic()))
                if self._closed:
                    return
            with self._use:
                with self._state:
                    due = self._due() and not self._closed
                if due:
                    try:
                        self._shut()
                    except Exception:
                        logger.exception("an idle component failed to close; its memory stays set aside")

    def close(self):
        with self._use:
            self._closed = True
            with self._state:
                self._state.notify_all()
            errors = []
            attempt(errors, self._shut)
            attempt(errors, self._reclaim)              # one more try for what is left
        if self._thread is not None:
            self._thread.join()
        if self._unreleased is not None:
            raise errors[-1]
