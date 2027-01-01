"""Host-mediated transfers: upload, download, completion, and safe buffer reuse.

An :class:`Endpoint` is one GPU seen through one backend. Every copy it submits gets a ticket;
tickets complete in submission order, so ``wait(t)`` also completes everything submitted before
``t`` on that endpoint. A submission signals its ticket; ``done`` and ``wait`` query it.

Memory is freed only when no copy can still access it. A timeout or a failed endpoint does not show
that, so such memory stays mapped and charged (:func:`quarantined`), and other endpoints cannot copy
through it.

Two GPUs never address each other. A handoff is the producer's download into shared host memory,
then the consumer's upload from it (:class:`Handoff`). The host buffer is written only after the
consumer's previous read of that slot has completed.
"""
from __future__ import annotations

import mmap
import weakref
from threading import RLock
from time import monotonic, sleep

import numpy as np

from .cleanup import attempt, raise_first

ALIGNMENT = 2 << 20


class TransferError(RuntimeError):
    pass


class TransferTimeout(TransferError):
    """The copy may still be running: its buffers stay in use until a later wait succeeds."""


class TransferLost(TransferError):
    """The endpoint failed and nothing proves that its copies have stopped. Their memory is never reused."""


_quarantined: dict = {}      # id -> object whose memory a device may still be using; keeps it alive and charged


def quarantined() -> list:
    """The buffers and endpoints whose cleanup could not be completed. Closing one again retries it."""
    return [{"name": item.name, "bytes": item.held_bytes, "reason": reason} for item, reason in _quarantined.values()]


def _hold(item, error):
    _quarantined[id(item)] = (item, str(error))


class HostBuffer:
    """Page-aligned host memory that several backends may pin or import."""

    name = "host buffer"

    def __init__(self, size, account=None):
        if size <= 0:
            raise ValueError("a host buffer needs a positive size")
        self.size = (size + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        self._charge = account.allocate(self.size) if account is not None else None
        try:
            self._map = mmap.mmap(-1, self.size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        except BaseException:
            if self._charge is not None:
                self._charge.free()
            raise
        if hasattr(mmap, "MADV_HUGEPAGE"):
            self._map.madvise(mmap.MADV_HUGEPAGE)
        self.array = np.frombuffer(self._map, dtype=np.uint8)
        self.array[::mmap.PAGESIZE] = 0          # fault the pages in before any backend pins them
        self.users: set = set()                  # endpoints that pinned it or copied through it
        self.registrations: dict = {}            # driver API -> [endpoints sharing its one registration, undo]

    @property
    def held_bytes(self) -> int:
        return self.size

    @property
    def address(self) -> int:
        return self.array.ctypes.data

    def span(self, offset, size) -> int:
        if self._map is None:
            raise ValueError("the host buffer is closed")
        if offset < 0 or size <= 0 or offset + size > self.size:
            raise ValueError("copy outside the host buffer")
        for endpoint in self.users:
            if endpoint.failed is not None and endpoint.touches(self):
                raise TransferLost(f"{endpoint.name} failed and may still access this host buffer")
        return self.address + offset

    def close(self):
        """Unpin and unmap once no endpoint can still access it. Otherwise it stays mapped, charged and
        listed by :func:`quarantined`, and this can be called again. Views a caller still holds keep the
        pages, and their charge, alive until the last view is gone."""
        if self._map is None:
            return
        errors: list = []
        for endpoint in list(self.users):
            attempt(errors, lambda: endpoint.forget(self))
        if errors:
            _hold(self, errors[0])
            raise_first(errors)
        _quarantined.pop(id(self), None)
        mapping, charge = self._map, self._charge
        self._map = self._charge = self.array = None
        try:
            mapping.close()
        except BufferError:
            if charge is not None:      # the mapping dies when the last view drops its reference
                weakref.finalize(mapping, charge.free)
            return
        if charge is not None:
            charge.free()


class DeviceBuffer:
    def __init__(self, endpoint, handle, size, charge):
        self.endpoint, self.handle, self.size, self._charge = endpoint, handle, size, charge

    def check(self, endpoint, offset, size):
        if endpoint is not self.endpoint:
            raise ValueError("the device buffer belongs to another endpoint")
        if self.handle is None:
            raise ValueError("the device buffer is freed")
        if offset < 0 or size <= 0 or offset + size > self.size:
            raise ValueError("copy outside the device buffer")

    def free(self):
        """Free after the endpoint's copies have stopped. On an error it stays allocated and charged."""
        if self.handle is None:
            return
        self.endpoint.drain()
        self.endpoint._free(self.handle)
        self.handle = None
        self.endpoint._buffers.remove(self)
        if self._charge is not None:
            self._charge.free()


class Endpoint:
    """Base class: ticket bookkeeping and argument checks. Backends implement the underscored calls.

    ``completed`` counts copies that succeeded. After a failure the remaining copies never will, and
    ``settled`` says whether the backend proved that they no longer access memory. Only then may their
    buffers be freed. A timeout proves neither.
    """

    api = "none"
    lends = False       # True: an upload lets the consumer read the host slot itself, and ends with release()

    def __init__(self, name):
        self.name = name
        self.submitted = 0
        self.completed = 0
        self.failed = None
        self.settled = False          # after a failure: the device is proven idle
        self.closed = False
        self._pinned: dict = {}       # HostBuffer -> backend handle
        self._touched: dict = {}      # HostBuffer -> last ticket that accesses it
        self._buffers: list = []
        self._lock = RLock()          # two stages' threads may use one endpoint: a producer waits for its consumer

    @property
    def held_bytes(self) -> int:
        return sum(buffer.size for buffer in self._buffers)

    @property
    def state(self) -> str:
        """``ready``, ``busy``, ``failed`` (nothing running), ``lost`` (may be running) or ``closed``."""
        if self.closed:
            return "closed"
        if self.failed is not None:
            return "failed" if self._stopped() else "lost"
        return "ready" if self.completed == self.submitted else "busy"

    def _stopped(self) -> bool:
        return self.settled or self.completed == self.submitted

    # --- memory ---------------------------------------------------------
    def alloc(self, size, account=None) -> DeviceBuffer:
        self.check_usable()
        charge = account.allocate(size) if account is not None else None
        try:
            buffer = DeviceBuffer(self, self._alloc(size), size, charge)
        except BaseException:
            if charge is not None:
                charge.free()
            raise
        self._buffers.append(buffer)
        return buffer

    def register(self, host: HostBuffer) -> bool:
        """Pin ``host`` for asynchronous copies. False leaves the pageable path, which stays correct."""
        if host in self._pinned:
            return True
        self.check_usable()
        handle = self._register(host)
        if handle is None:
            return False
        self._pinned[host] = handle
        host.users.add(self)
        return True

    def pinned(self, host) -> bool:
        return host in self._pinned

    def unregister(self, host):
        """Unpin after this endpoint's copies have stopped. On an error the pin stays recorded."""
        if host in self._pinned:
            self.drain()
            self._unregister(host, self._pinned[host])
            del self._pinned[host]

    def touches(self, host) -> bool:
        """Whether a copy that may still be running accesses ``host``."""
        return not self._stopped() and self._touched.get(host, 0) > self.completed

    def forget(self, host):
        """End every use of ``host``: wait for its copies, then unpin it."""
        if self._touched.get(host, 0) > self.completed:
            self.drain()
        self.unregister(host)
        self._touched.pop(host, None)
        host.users.discard(self)

    # --- copies ---------------------------------------------------------
    def upload(self, host, host_offset, buffer, buffer_offset, size) -> int:
        return self._submit_copy(self._upload, host, host_offset, buffer, buffer_offset, size)

    def download(self, buffer, buffer_offset, host, host_offset, size) -> int:
        return self._submit_copy(self._download, host, host_offset, buffer, buffer_offset, size)

    def _submit_copy(self, submit, host, host_offset, buffer, buffer_offset, size):
        with self._lock:
            self.check_usable()
            address = host.span(host_offset, size)
            buffer.check(self, buffer_offset, size)
            submit(host, address, buffer.handle, buffer_offset, size)
            # From here the device may access both buffers, so the ticket exists whatever happens next.
            self.submitted += 1
            self._touched[host] = self.submitted
            host.users.add(self)
            try:
                self._signal(self.submitted)
            except BaseException as error:
                self.fail(f"the completion of ticket {self.submitted} cannot be observed: {error}")
                raise
            return self.submitted

    # --- completion -----------------------------------------------------
    def done(self, ticket) -> bool:
        """Whether the copy succeeded. Raises once it is certain that it never will."""
        if ticket > self.submitted:
            raise ValueError(f"{self.name} never issued ticket {ticket}")
        if ticket <= self.completed:
            return True
        with self._lock:
            self._observe()
            return ticket <= self.completed

    def _observe(self):
        if not self.settled:
            try:
                self.completed = max(self.completed, self._poll())
            except Exception as error:
                if self.failed is None:
                    self.fail(error)
        if self.failed is None or self.completed == self.submitted:
            return
        self.settled = self.settled or self._idle()
        if self.settled:
            raise TransferError(f"{self.name} failed before its copies completed: {self.failed}")

    def _idle(self) -> bool:
        """After a failure: True only if the device provably runs none of this endpoint's copies."""
        return False

    def wait(self, ticket, timeout=10.0):
        deadline = monotonic() + timeout
        spins = 0
        while not self.done(ticket):
            if monotonic() >= deadline:
                if self.failed is not None:
                    raise TransferLost(f"{self.name} failed ({self.failed}) and ticket {ticket} may still be running")
                raise TransferTimeout(f"{self.name}: ticket {ticket} did not complete in {timeout} s")
            spins += 1
            if spins > 2000:
                sleep(0.00005)

    def drain(self, timeout=30.0):
        """Return once no submitted copy can access memory, whether or not it succeeded."""
        if self._stopped():
            return
        try:
            self.wait(self.submitted, timeout if self.failed is None else min(timeout, 2.0))
        except TransferError:
            if not self._stopped():
                raise

    def fail(self, reason):
        """Stop accepting work: the device or its queue can no longer be trusted. Copies already
        submitted may still be running."""
        if self.failed is None:
            self.failed = str(reason)

    def check_usable(self):
        if self.closed:
            raise TransferError(f"{self.name} is closed")
        if self.failed is not None:
            raise TransferError(f"{self.name} is unusable: {self.failed}")

    def close(self):
        """Free everything the endpoint owns. If its copies cannot be shown to have stopped, or a release
        fails, the rest stays allocated, charged and listed by :func:`quarantined`; close again to retry."""
        if self.closed:
            return
        errors: list = []
        attempt(errors, self.drain)
        if not errors:
            for buffer in list(self._buffers):
                attempt(errors, buffer.free)
            for host in list(self._pinned):
                attempt(errors, lambda: self.unregister(host))
        if not errors:
            attempt(errors, self._close)
        if errors:
            _hold(self, errors[0])
            raise_first(errors)
        self.closed = True
        for host in self._touched:
            host.users.discard(self)
        self._touched.clear()
        _quarantined.pop(id(self), None)

    def _close(self):
        """Destroy the backend's queue and context. Nothing is running and nothing is allocated."""


class EngineRows:
    """The host side of a native engine's boundary: bytes the engine just wrote, or is about to read."""

    def __init__(self, size):
        self.size, self.data = size, None

    def put(self, rows):
        """Rows the engine produced. They must stay unchanged until the next stage step."""
        self.data = np.ascontiguousarray(rows).reshape(-1).view(np.uint8)

    def rows(self, dtype, count):
        return self.data[:count * np.dtype(dtype).itemsize].view(dtype)


class EngineEndpoint(Endpoint):
    """A GPU whose rows only its native engine can address, because the engine owns the device and queue.

    The engine copies its boundary rows itself and returns when they are in host memory (or taken from it). A
    download here is a host copy, complete when the call returns. An upload lends the host slot to the engine:
    its ticket completes at :meth:`release`, after the stage step that reads it. No GPU waits for another one.
    """

    lends = True

    def __init__(self, name, api):
        super().__init__(name)
        self.api = api
        self._signalled = 0
        self._lent = None           # ticket and handle of the slot the engine may be reading

    def _alloc(self, size):
        return EngineRows(size)

    def _free(self, handle):
        handle.data = None

    def _register(self, host):
        return None

    def _upload(self, host, address, handle, offset, size):
        if offset:
            raise ValueError("engine rows start at offset 0")
        if self._lent is not None:
            raise TransferError("the engine still reads the previous payload")
        first = address - host.address
        handle.data = host.array[first:first + size]
        self._lent = (self.submitted + 1, handle)

    def release(self):
        """The engine has finished reading the lent slot."""
        with self._lock:
            if self._lent is not None:
                self._lent[1].data = None
                self._lent = None

    def _download(self, host, address, handle, offset, size):
        if offset or handle.data is None or handle.data.size < size:
            raise ValueError("the engine did not produce these rows")
        first = address - host.address
        host.array[first:first + size] = handle.data[:size]

    def _signal(self, ticket):
        self._signalled = ticket

    def _poll(self):
        return self._signalled if self._lent is None else self._lent[0] - 1

    def _idle(self):
        return self._lent is None


class Handoff:
    """A ring of host slots carrying payloads from one endpoint to another.

    ``send`` downloads from the producer; ``receive`` waits for that download and uploads to the
    consumer. A slot is reused only after the consumer's upload from it has completed, and a
    payload must be received once, in order.
    """

    def __init__(self, producer, consumer, slot_bytes, slots=2, *, pinned=True, account=None, timeout=10.0):
        if slots < 1:
            raise ValueError("a handoff needs at least one slot")
        self.producer, self.consumer = producer, consumer
        self.slot_bytes, self.slots, self.timeout = slot_bytes, slots, timeout
        self.host = HostBuffer(slot_bytes * slots, account)
        self.pinned = (False, False)
        if pinned:
            self.pinned = (producer.register(self.host), consumer.register(self.host))
        self._sent = 0
        self._received = 0
        self._download = [0] * slots        # producer ticket of the slot's current payload
        self._size = [0] * slots
        self._read = [0] * slots            # consumer ticket of the last read of the slot

    def send(self, buffer, offset, size) -> int:
        if not 0 < size <= self.slot_bytes:
            raise ValueError("payload does not fit a handoff slot")
        if self._sent - self._received >= self.slots:
            raise TransferError("every handoff slot holds an unreceived payload")
        slot = self._sent % self.slots
        self.consumer.wait(self._read[slot], self.timeout)          # the previous reader is done
        self._download[slot] = self.producer.download(buffer, offset, self.host, slot * self.slot_bytes, size)
        self._size[slot] = size
        self._sent += 1
        return self._sent - 1

    def receive(self, sequence, buffer, offset) -> int:
        if sequence != self._received or sequence >= self._sent:
            raise TransferError(f"payloads are received in order; next is {self._received}, not {sequence}")
        slot = sequence % self.slots
        self.producer.wait(self._download[slot], self.timeout)      # the payload is visible to the host
        ticket = self.consumer.upload(self.host, slot * self.slot_bytes, buffer, offset, self._size[slot])
        self._read[slot] = ticket
        self._received += 1
        return ticket

    def close(self):
        self.host.close()       # waits for both endpoints' copies through it
