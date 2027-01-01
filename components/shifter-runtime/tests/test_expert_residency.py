"""Every expert computed from any tier gives the resident result; no move ever loses a copy."""
from collections import Counter
import ctypes
from random import Random

import numpy as np
import pytest

from shifter.regions.shared.experts.manager import CoverageError, ExpertResidency, FrequencyPolicy, LayerExperts
from shifter.runtime.memory import Claim, MemoryLimitError, MemoryManager
from shifter.runtime.transfer import HostBuffer, TransferError, TransferTimeout
from test_transfer import FakeEndpoint

LAYERS = [LayerExperts(0, 8, 256), LayerExperts(1, 8, 192)]


def weights(layer, expert, size):
    return np.random.default_rng(layer * 1000 + expert).integers(0, 256, size, dtype=np.uint8)


def expected(layer, expert, size):
    return int(weights(layer, expert, size).astype(np.int64) @ np.arange(1, size + 1))


def execute(endpoint, location, size):
    """A stand-in kernel: reads exactly the device bytes at the location."""
    endpoint.wait(location.ticket)
    raw = np.frombuffer(location.buffer.handle, dtype=np.uint8, count=size, offset=location.offset)
    return int(raw.astype(np.int64) @ np.arange(1, size + 1))


def build(slots, ram_blocks, staging=2, policy=None, account=None, layers=LAYERS, order=None):
    endpoint, reads = FakeEndpoint("gpu"), Counter()

    def read(layer, expert, out):
        reads[layer, expert] += 1
        out[:] = weights(layer, expert, out.size)

    manager = ExpertResidency(layers, endpoint=endpoint, host_buffer=HostBuffer, slots=slots,
                              staging_slots=staging, ram_blocks=ram_blocks, policy=policy, device_account=account)
    manager.load(read, order)
    return manager, endpoint, reads


def run(manager, endpoint, layer, routed):
    size = manager.specs[layer].expert_bytes
    results = {}
    for batch in manager.batches(layer, routed):
        for expert, location in batch.locations.items():
            results[expert] = execute(endpoint, location, size)
        batch.done()
    assert results == {e: expected(layer, e, size) for e in set(routed)}


def test_infeasible_coverage_is_refused_before_loading():
    with pytest.raises(CoverageError, match="16 experts"):
        build({0: 3, 1: 3}, ram_blocks=9)
    build({0: 3, 1: 3}, ram_blocks=10)[0].close()


def test_full_tiers_with_no_duplicate_still_serve_every_miss():
    manager, endpoint, reads = build({0: 3, 1: 3}, ram_blocks=10, staging=1)
    assert manager.coverage() == {"vram": 6, "ram": 10, "duplicated": 0, "missing": 0}
    assert set(reads.values()) == {1}
    for layer in (0, 1):
        run(manager, endpoint, layer, range(8))           # five misses through one staging slot
    assert manager.statistics["staged"] == 10 and manager.statistics["hits"] == 6
    assert manager.coverage()["ram"] == 10                # staging changed no placement


def test_the_four_operations_keep_one_valid_copy_of_each_expert():
    manager, endpoint, reads = build({0: 3, 1: 3}, ram_blocks=12,
                                     order=[(layer, e) for e in range(8) for layer in (0, 1)])
    assert manager.coverage() == {"vram": 4, "ram": 10, "duplicated": 2, "missing": 0}
    loads = sum(reads.values())
    duplicated = next(e for e in range(8) if manager.placement(0, e) == "duplicated")
    only_vram = next(e for e in range(8) if manager.placement(0, e) == "vram")
    absent = [e for e in range(8) if manager.placement(0, e) == "ram"]

    assert manager.move(0, absent[0], duplicated) == "replace"
    assert manager.placement(0, duplicated) == "ram" and manager.placement(0, absent[0]) == "duplicated"
    assert manager.move(0, absent[1], only_vram) == "exchange"
    assert (manager.placement(0, absent[1]), manager.placement(0, only_vram)) == ("vram", "ram")
    for layer in (0, 1):
        run(manager, endpoint, layer, range(8))
    manager.drop_duplicates()
    assert manager.coverage()["duplicated"] == 0 and manager.coverage()["missing"] == 0
    for _ in range(40):                                   # repeated lossless demotion and promotion
        incoming = next(e for e in range(8) if manager.placement(0, e) == "ram")
        victim = next(e for e in range(8) if manager.placement(0, e) == "vram")
        assert manager.move(0, incoming, victim) == "exchange"
    run(manager, endpoint, 0, range(8))
    assert sum(reads.values()) == loads                   # nothing was read from the file again


def test_promotion_uses_a_free_slot_and_keeps_the_ram_copy():
    manager, endpoint, _ = build({0: 2, 1: 2}, ram_blocks=16)
    state = manager.layers[0]
    free = state.owner[0]
    state.owner[0], state.slot_of[free] = -1, -1          # the slot was given back
    assert manager.move(0, free) == "promote" and manager.placement(0, free) == "duplicated"
    run(manager, endpoint, 0, range(8))


def test_random_routing_with_the_default_policy_matches_resident_results():
    manager, endpoint, reads = build({0: 3, 1: 5}, ram_blocks=8, staging=2,
                                     policy=FrequencyPolicy(margin=0.5, moves_per_boundary=2))
    loads, random = sum(reads.values()), Random(3)
    hot = [1, 6, 7]
    for step in range(300):
        layer = step % 2
        routed = [random.choice(hot if random.random() < 0.8 else range(8)) for _ in range(4)]
        if step == 150:
            hot = [0, 2, 3]
        run(manager, endpoint, layer, routed)
        manager.rebalance(layer, Counter(routed))
        coverage = manager.coverage()
        assert coverage["missing"] == 0
    assert manager.statistics["exchanges"] and manager.statistics["hits"] > manager.statistics["staged"]
    assert sum(reads.values()) == loads


def test_placement_decisions_repeat_for_the_same_history():
    def history():
        manager, endpoint, _ = build({0: 3, 1: 3}, ram_blocks=12)
        random = Random(9)
        for _ in range(100):
            routed = [random.randrange(8) for _ in range(4)]
            run(manager, endpoint, 0, routed)
            manager.rebalance(0, Counter(routed))
        return manager.layers[0].slot_of, manager.layers[0].block_of, dict(manager.statistics)

    assert history() == history()


def test_no_move_while_a_batch_reads():
    manager, endpoint, _ = build({0: 3, 1: 3}, ram_blocks=16)
    batches = manager.batches(0, [0, 5])
    batch = next(batches)
    absent = next(e for e in range(8) if manager.placement(0, e) != "vram" and manager.layers[0].slot_of[e] < 0)
    with pytest.raises(RuntimeError, match="live readers"):
        manager.move(0, absent, manager.layers[0].owner[0])
    assert manager.rebalance(0, {absent: 100}) == []
    with pytest.raises(RuntimeError, match="done"):
        next(batches)
    batch.done()


def test_device_allocations_stay_inside_the_account_and_return_on_close():
    memory = MemoryManager(1 << 20, {"a": 4096})
    (account,) = memory.reserve([Claim("m", "experts", "a", 2 * 256 + 3 * 256 + 3 * 192)])
    manager, _, _ = build({0: 3, 1: 3}, ram_blocks=16, account=account)
    assert memory.pool("a").allocated == account.reserved
    manager.close()
    assert account.allocated == 0
    with pytest.raises(MemoryLimitError):
        build({0: 4, 1: 3}, ram_blocks=16, account=account)


# --- failures in the middle of a move ----------------------------------------------------------

class FaultyEndpoint(FakeEndpoint):
    """Fails or stalls chosen copies. ``torn`` writes half the payload first, as a real fault may."""

    def __init__(self):
        super().__init__("gpu")
        self.fault = None                  # (kind, "upload" | "download")

    def _copy(self, direction, copy, torn):
        if self.fault and self.fault[1] == direction:
            kind, _ = self.fault
            self.fault = None
            if kind == "torn":
                torn()
                raise TransferError("submission failed after a partial copy")
            if kind == "stall":
                self.auto = False          # accepted, but nothing completes from now on
        copy()

    def _upload(self, host, address, handle, offset, size):
        self._copy("upload", lambda: super(FaultyEndpoint, self)._upload(host, address, handle, offset, size),
                   lambda: ctypes.memmove(ctypes.addressof(handle) + offset, address, size // 2))

    def _download(self, host, address, handle, offset, size):
        self._copy("download", lambda: super(FaultyEndpoint, self)._download(host, address, handle, offset, size),
                   lambda: ctypes.memmove(address, ctypes.addressof(handle) + offset, size // 2))


def faulty():
    endpoint = FaultyEndpoint()
    manager = ExpertResidency(LAYERS, endpoint=endpoint, host_buffer=HostBuffer, slots={0: 3, 1: 3},
                              staging_slots=2, ram_blocks=10, timeout=0.02)
    manager.load(lambda layer, expert, out: out.__setitem__(slice(None), weights(layer, expert, out.size)))
    incoming = next(e for e in range(8) if manager.placement(0, e) == "ram")
    victim = next(e for e in range(8) if manager.placement(0, e) == "vram")
    return manager, endpoint, incoming, victim


def all_correct(manager, endpoint):
    assert manager.coverage()["missing"] == 0
    for layer in (0, 1):
        run(manager, endpoint, layer, range(8))


@pytest.mark.parametrize("direction", ["upload", "download"])
def test_an_interrupted_exchange_copy_loses_no_expert(direction):
    manager, endpoint, incoming, victim = faulty()
    endpoint.fault = ("torn", direction)
    with pytest.raises(TransferError):
        manager.move(0, incoming, victim)
    # After a torn upload the slot must not pass for the victim.
    assert manager.placement(0, victim) == ("ram" if direction == "upload" else "vram")
    all_correct(manager, endpoint)
    assert manager.recover()
    all_correct(manager, endpoint)
    if direction == "upload":
        assert (manager.placement(0, incoming), manager.placement(0, victim)) == ("vram", "ram")
    other = next(e for e in range(8) if manager.placement(0, e) == "ram")
    manager.move(0, other, next(e for e in range(8) if manager.placement(0, e) == "vram"))
    all_correct(manager, endpoint)


@pytest.mark.parametrize("direction", ["upload", "download"])
def test_a_timed_out_exchange_waits_for_its_outstanding_copy(direction):
    manager, endpoint, incoming, victim = faulty()
    endpoint.fault = ("stall", direction)
    with pytest.raises(TransferTimeout):
        manager.move(0, incoming, victim)
    if direction == "upload":
        assert not manager.recover() and manager.releasable(0) == 0
        with pytest.raises(RuntimeError, match="completing"):
            manager.move(1, 7, 0)
    assert manager.coverage()["missing"] == 0
    with pytest.raises(TransferTimeout):
        endpoint.drain(timeout=0.02)       # so nothing it uses can be freed yet
    endpoint.auto = True                   # the copy lands late
    assert manager.recover()
    assert manager.placement(0, incoming) == ("vram" if direction == "upload" else "ram")
    all_correct(manager, endpoint)
    manager.close()


def test_a_failed_device_invalidates_execution_instead_of_guessing():
    manager, endpoint, incoming, victim = faulty()
    endpoint.fault = ("torn", "upload")
    with pytest.raises(TransferError):
        manager.move(0, incoming, victim)
    endpoint.fail("device lost")
    with pytest.raises(TransferError, match="unusable"):
        manager.recover()
    with pytest.raises(TransferError, match="unusable"):
        run(manager, endpoint, 0, range(8))


def test_a_staging_timeout_can_be_retried():
    manager, endpoint, incoming, _ = faulty()
    batch = next(manager.batches(0, [incoming]))
    endpoint.auto = False
    endpoint.upload(manager.host, 0, manager.staging, 0, 8)
    batch.locations[incoming].ticket = endpoint.submitted
    with pytest.raises(TransferTimeout):
        batch.done()
    assert manager.layers[0].readers == 1
    endpoint.auto = True
    batch.done()
    assert manager.layers[0].readers == 0
