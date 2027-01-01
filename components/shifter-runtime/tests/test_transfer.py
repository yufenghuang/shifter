"""Ticket, pinning and reuse rules, with an endpoint whose copies complete only when told to."""
import ctypes

import pytest

from shifter.runtime.memory import HOST, Claim, MemoryManager
from shifter.runtime.transfer import (Endpoint, Handoff, HostBuffer, TransferError, TransferLost, TransferTimeout,
                                      quarantined)


class FakeEndpoint(Endpoint):
    """Copies are queued and performed only when the queue advances, as a slow device would."""

    def __init__(self, name, *, pins=True, auto=True):
        super().__init__(name)
        self.pins, self.auto = pins, auto
        self.queue = []                 # (ticket, copy)
        self.pending = None
        self.reached = 0
        self.freed = 0

    def _alloc(self, size):
        return ctypes.create_string_buffer(size)

    def _free(self, handle):
        self.freed += 1

    def _register(self, host):
        return True if self.pins else None

    def _unregister(self, host, handle):
        pass

    def _upload(self, host, address, handle, offset, size):
        self.pending = lambda: ctypes.memmove(ctypes.addressof(handle) + offset, address, size)

    def _download(self, host, address, handle, offset, size):
        self.pending = lambda: ctypes.memmove(address, ctypes.addressof(handle) + offset, size)

    def _signal(self, ticket):
        self.queue.append((ticket, self.pending))

    def advance(self, count=None):
        for ticket, copy in self.queue[:count]:
            copy()
            self.reached = ticket
        del self.queue[:count]

    def _poll(self):
        if self.auto:
            self.advance()
        return self.reached


def fill(endpoint, buffer, value):
    ctypes.memset(buffer.handle, value, buffer.size)


def read(buffer):
    return bytes(buffer.handle.raw)


def pair(**consumer):
    producer, target = FakeEndpoint("a"), FakeEndpoint("b", **consumer)
    return producer, target, producer.alloc(64), target.alloc(64)


@pytest.mark.parametrize("pinned", [True, False])
def test_payloads_arrive_in_order_across_many_reuses_of_each_slot(pinned):
    producer, consumer, source, target = pair()
    handoff = Handoff(producer, consumer, 64, slots=2, pinned=pinned)
    for step in range(9):
        fill(producer, source, step)
        ticket = handoff.receive(handoff.send(source, 0, 64), target, 0)
        consumer.wait(ticket)
        assert read(target) == bytes([step]) * 64
    handoff.close()


def test_a_delayed_reader_blocks_reuse_instead_of_reading_the_next_payload():
    producer, consumer, source, target = pair(auto=False)
    handoff = Handoff(producer, consumer, 64, slots=1, timeout=0.05)
    fill(producer, source, 1)
    first = handoff.receive(handoff.send(source, 0, 64), target, 0)      # the upload has not run
    fill(producer, source, 2)
    with pytest.raises(TransferTimeout):
        handoff.send(source, 0, 64)
    consumer.advance()                                                   # the slow read happens now
    consumer.wait(first)
    assert read(target) == bytes([1]) * 64
    second = handoff.receive(handoff.send(source, 0, 64), target, 0)     # and the slot is free again
    consumer.advance()
    consumer.wait(second)
    assert read(target) == bytes([2]) * 64


def test_unreceived_payloads_are_never_overwritten():
    producer, consumer, source, target = pair()
    handoff = Handoff(producer, consumer, 64, slots=2)
    handoff.send(source, 0, 64)
    handoff.send(source, 0, 64)
    with pytest.raises(TransferError, match="unreceived"):
        handoff.send(source, 0, 64)
    with pytest.raises(TransferError, match="in order"):
        handoff.receive(1, target, 0)
    with pytest.raises(TransferError, match="in order"):
        handoff.receive(2, target, 0)


def test_registration_failure_leaves_a_working_pageable_path():
    producer, consumer, source, target = pair(pins=False)
    handoff = Handoff(producer, consumer, 64)
    assert handoff.pinned == (True, False) and not consumer.pinned(handoff.host)
    fill(producer, source, 7)
    consumer.wait(handoff.receive(handoff.send(source, 0, 64), target, 0))
    assert read(target) == bytes([7]) * 64


def test_timeout_keeps_the_copy_outstanding_until_a_later_wait():
    endpoint = FakeEndpoint("slow", auto=False)
    host, buffer = HostBuffer(64), endpoint.alloc(64)
    ticket = endpoint.upload(host, 0, buffer, 0, 64)
    with pytest.raises(TransferTimeout):
        endpoint.wait(ticket, timeout=0.02)
    endpoint.advance()
    endpoint.wait(ticket)
    with pytest.raises(ValueError):
        endpoint.done(ticket + 1)


def test_a_failed_endpoint_refuses_new_work():
    endpoint = FakeEndpoint("lost")
    host, buffer = HostBuffer(64), endpoint.alloc(64)
    endpoint.fail("device lost")
    with pytest.raises(TransferError, match="device lost"):
        endpoint.upload(host, 0, buffer, 0, 64)


def test_copies_outside_either_buffer_are_refused():
    endpoint, other = FakeEndpoint("a"), FakeEndpoint("b")
    host, buffer = HostBuffer(64), endpoint.alloc(64)
    for arguments in ((host, 0, buffer, 1, 64), (host, host.size, buffer, 0, 1), (host, -1, buffer, 0, 1)):
        with pytest.raises(ValueError):
            endpoint.upload(*arguments)
    with pytest.raises(ValueError, match="another endpoint"):
        other.upload(host, 0, buffer, 0, 64)
    buffer.free()
    with pytest.raises(ValueError, match="freed"):
        endpoint.upload(host, 0, buffer, 0, 64)


def test_device_and_host_buffers_are_charged_and_returned():
    memory = MemoryManager(8 << 20, {"a": 100})
    host_account, device_account = memory.reserve(
        [Claim("m", "staging", HOST, 2 << 20), Claim("m", "staging", "a", 100)])
    endpoint = FakeEndpoint("a")
    host = HostBuffer(10, host_account)
    buffer = endpoint.alloc(100, device_account)
    assert memory.pool(HOST).allocated == host.size == 2 << 20 and memory.pool("a").allocated == 100
    endpoint.register(host)
    endpoint.close()
    host.close()
    assert memory.pool(HOST).allocated == memory.pool("a").allocated == 0 and endpoint.freed == 1
    with pytest.raises(Exception):
        endpoint.alloc(101, device_account)
    assert memory.pool("a").allocated == 0


def test_a_closed_host_buffer_stays_charged_while_a_view_is_alive():
    memory = MemoryManager(8 << 20, {})
    (account,) = memory.reserve([Claim("m", "staging", HOST, 2 << 20)])
    host = HostBuffer(4096, account)
    view = host.array[10:20]
    host.close()
    host.close()
    assert account.allocated == 2 << 20
    view[:] = 7                              # still mapped
    del view
    assert account.allocated == 0
    account.close()


# --- failures: a copy that may still run keeps its memory ------------------------------------------

class BrokenEndpoint(FakeEndpoint):
    """Polling fails once ``broken``; ``stopped`` is what the driver can prove about running copies."""

    broken = stopped = refuse_unpin = False

    def _poll(self):
        if self.broken:
            raise RuntimeError("device lost")
        return super()._poll()

    def _idle(self):
        return self.stopped

    def _unregister(self, host, handle):
        if self.refuse_unpin:
            raise RuntimeError("driver refused to unpin")


def outstanding(memory=None):
    """An endpoint that broke with one upload outstanding, and its two buffers."""
    memory = memory or MemoryManager(8 << 20, {"a": 64})
    host_account, device_account = memory.reserve([Claim("m", "s", HOST, 2 << 20), Claim("m", "s", "a", 64)])
    endpoint = BrokenEndpoint("bad", auto=False)
    host, buffer = HostBuffer(64, host_account), endpoint.alloc(64, device_account)
    endpoint.register(host)
    ticket = endpoint.upload(host, 0, buffer, 0, 64)
    endpoint.broken = True
    return memory, endpoint, host, buffer, ticket


def test_memory_of_a_lost_copy_stays_mapped_charged_and_listed_until_it_is_proven_idle():
    memory, endpoint, host, buffer, ticket = outstanding()
    endpoint.fail("device lost")
    assert endpoint.state == "lost"
    for call in (buffer.free, endpoint.close, host.close, lambda: endpoint.unregister(host)):
        with pytest.raises(TransferLost):
            call()
    assert endpoint.pinned(host) and host.array is not None and endpoint.freed == 0
    assert memory.pool("a").allocated == 64 and memory.pool(HOST).allocated == host.size
    assert {entry["name"] for entry in quarantined()} == {"bad", "host buffer"}
    endpoint.stopped = True                          # the driver confirms that nothing runs any more
    endpoint.close(), host.close()
    assert endpoint.freed == 1 and memory.pool("a").allocated == memory.pool(HOST).allocated == 0
    assert endpoint.state == "closed" and not quarantined()


def test_a_failed_copy_never_counts_as_a_valid_payload():
    _, endpoint, host, buffer, ticket = outstanding()
    endpoint.stopped = True
    with pytest.raises(TransferError, match="failed before"):
        endpoint.wait(ticket)
    assert endpoint.state == "failed"
    with pytest.raises(TransferError):               # not even when asked again
        endpoint.done(ticket)
    endpoint.close(), host.close()


def test_other_endpoints_cannot_copy_through_memory_a_lost_one_may_touch():
    _, endpoint, host, _, _ = outstanding()
    healthy, elsewhere = FakeEndpoint("good"), HostBuffer(64)
    target = healthy.alloc(64)
    endpoint.fail("device lost")
    with pytest.raises(TransferLost, match="may still access"):
        healthy.upload(host, 0, target, 0, 64)
    healthy.wait(healthy.upload(elsewhere, 0, target, 0, 64))      # its own work goes on
    healthy.close()
    endpoint.stopped = True
    endpoint.close(), host.close(), elsewhere.close()


def test_a_copy_without_a_completion_signal_is_not_forgotten():
    endpoint = BrokenEndpoint("bad")
    host, buffer = HostBuffer(64), endpoint.alloc(64)

    def refuse(ticket):
        raise RuntimeError("no event")
    endpoint._signal = refuse
    with pytest.raises(RuntimeError, match="no event"):
        endpoint.upload(host, 0, buffer, 0, 64)
    assert endpoint.state == "lost" and endpoint.touches(host)
    endpoint.stopped = True
    endpoint.close(), host.close()


def test_a_refused_unpin_keeps_the_pin_recorded():
    endpoint, host = BrokenEndpoint("a"), HostBuffer(64)
    endpoint.register(host)
    endpoint.refuse_unpin = True
    with pytest.raises(RuntimeError, match="refused"):
        host.close()
    assert endpoint.pinned(host) and host.array is not None and quarantined()
    endpoint.refuse_unpin = False
    host.close()
    assert not endpoint.pinned(host) and not quarantined()


def test_closing_host_memory_waits_for_unpinned_copies_too():
    endpoint = FakeEndpoint("slow", pins=False, auto=False)
    host, buffer = HostBuffer(64), endpoint.alloc(64)
    endpoint.download(buffer, 0, host, 0, 64)
    endpoint.drain = lambda timeout=0.02, drain=endpoint.drain: drain(timeout)
    with pytest.raises(TransferTimeout):
        host.close()
    endpoint.auto = True
    host.close()
    assert host.array is None and not quarantined()


def test_a_closed_endpoint_refuses_work_and_freed_buffers_are_forgotten():
    endpoint = FakeEndpoint("a")
    endpoint.alloc(8).free()
    assert endpoint.held_bytes == 0
    endpoint.close(), endpoint.close()
    with pytest.raises(TransferError, match="closed"):
        endpoint.alloc(8)
