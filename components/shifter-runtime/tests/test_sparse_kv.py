"""Selected history read through the cache equals the history that was written."""
from random import Random

import numpy as np
import pytest

from shifter.regions.shared.kv.manager import Geometry, HistoryInUse, SparseKV
from shifter.runtime.memory import Claim, MemoryLimitError, MemoryManager
from shifter.runtime.transfer import HostBuffer, TransferError, TransferTimeout
from test_transfer import FakeEndpoint

GEOMETRY = Geometry(layers=2, block_tokens=4, token_bytes=8, context_blocks=32)


def token(identity, layer, position):
    return np.random.default_rng((identity, layer, position)).integers(0, 256, GEOMETRY.token_bytes, dtype=np.uint8)


def build(**options):
    endpoint = FakeEndpoint("gpu")
    options.setdefault("mode", "ram")
    return SparseKV(GEOMETRY, endpoint=endpoint, host_buffer=HostBuffer, **options), endpoint


def bytes_at(buffer, offset, size):
    return np.frombuffer(buffer.handle, dtype=np.uint8, count=size, offset=offset)


def append(kv, slot, layer, tokens, identity):
    position = kv.sequences[slot].tokens[layer]
    buffer, offset = kv.append_target(slot, layer, tokens)
    for i in range(tokens):
        bytes_at(buffer, offset + i * GEOMETRY.token_bytes, GEOMETRY.token_bytes)[:] = token(identity, layer, position + i)
    kv.commit(slot, layer, tokens)


def check(kv, endpoint, slot, layer, blocks, identity):
    selection = kv.select(slot, layer, blocks)
    committed = kv.sequences[slot].tokens[layer]
    for block, location in selection.locations.items():
        endpoint.wait(location.ticket)
        start = block * GEOMETRY.block_tokens
        for i, position in enumerate(range(start, min(start + GEOMETRY.block_tokens, committed))):
            got = bytes_at(location.buffer, location.offset + i * GEOMETRY.token_bytes, GEOMETRY.token_bytes)
            assert np.array_equal(got, token(identity, layer, position)), (layer, block, position)
    selection.done()


def test_the_block_being_written_displaces_the_oldest_window_block():
    kv, endpoint = build(window_blocks=2, cache_blocks=8)
    for _ in range(2):
        append(kv, 0, 0, 4, identity=1)
    buffer, offset = kv.append_target(0, 0, 1)
    bytes_at(buffer, offset, GEOMETRY.token_bytes)[:] = 0      # the kernel has started block 2
    check(kv, endpoint, 0, 0, [0, 1], identity=1)
    kv.close()


@pytest.mark.parametrize("mode", ["device", "ram"])
def test_long_random_history_matches_through_eviction_and_resizing(mode):
    kv, endpoint = build(mode=mode, sequences=2, window_blocks=2, cache_blocks=12, chunk_blocks=4, max_selected=4)
    random, identity = Random(5), [10, 20]
    for step in range(600):
        slot, layer = random.randrange(2), random.randrange(2)
        if kv.sequences[slot].tokens[layer] >= 120 or random.random() < 0.004:
            kv.reset(slot)
            identity[slot] += 1                                # new request: different contents
        room = 4 - kv.sequences[slot].tokens[layer] % 4
        append(kv, slot, layer, random.randint(1, room), identity[slot])
        count = kv.blocks(slot, layer)
        check(kv, endpoint, slot, layer, random.sample(range(count), min(4, count)), identity[slot])
        if mode == "ram" and step % 97 == 40:
            kv.shrink(8)
        if mode == "ram" and step % 97 == 80:
            kv.grow(8)
    if mode == "ram":
        assert kv.statistics["cache_hits"] and kv.statistics["evictions"] and kv.statistics["misses"]
    else:
        assert kv.statistics["uploaded_bytes"] == 0
    kv.close()


def test_readers_block_reuse_reset_and_shrink():
    kv, endpoint = build(window_blocks=1, cache_blocks=4, chunk_blocks=4, max_selected=4)
    for _ in range(10):
        append(kv, 0, 0, 4, identity=3)
    held = kv.select(0, 0, [0, 1, 2, 3])
    with pytest.raises(RuntimeError, match="reader"):
        kv.select(0, 0, [4])
    with pytest.raises(RuntimeError, match="readers"):
        kv.reset(0)
    assert kv.shrink(4) == 0
    held.done()
    assert kv.sequences[0].readers == 0                        # the failed selection released too
    check(kv, endpoint, 0, 0, [4, 5, 6, 7], identity=3)
    with pytest.raises(ValueError, match="at most"):
        kv.select(0, 0, range(5))
    with pytest.raises(ValueError, match="outside"):
        kv.select(0, 0, [10])
    kv.close()


def test_every_allocation_is_charged_and_returned():
    block = GEOMETRY.block_bytes
    memory = MemoryManager(1 << 20, {"a": 2 * 2 * block + 8 * block})
    (account,) = memory.reserve([Claim("kv", "history", "a", 2 * 2 * block + 4 * block)])
    kv, _ = build(window_blocks=2, cache_blocks=4, chunk_blocks=4, device_account=account)
    assert account.allocated == account.reserved
    with pytest.raises(MemoryLimitError):
        kv.grow(4)
    account.grow(4 * block)
    assert kv.grow(4) == 4 and kv.cache_capacity == 8
    assert kv.shrink(4) == 4 and kv.cache_capacity == 4
    kv.close()
    assert account.allocated == 0


# --- copies that are still running, and readers that are slow ---------------------------------------

def delayed(blocks=8, **options):
    """History of ``blocks`` blocks on an endpoint whose uploads now complete only when told to."""
    options = {"window_blocks": 1, "cache_blocks": 4, "chunk_blocks": 4, "max_selected": 4, "timeout": 0.02, **options}
    kv, endpoint = build(**options)
    for _ in range(blocks):
        append(kv, 0, 0, 4, identity=3)
    endpoint.auto = False
    return kv, endpoint


def test_every_reader_of_an_outstanding_block_waits_for_its_upload():
    kv, endpoint = delayed()
    first, second = kv.select(0, 0, [0]), kv.select(0, 0, [0, 1])
    ticket = first.locations[0].ticket
    assert ticket and second.locations[0].ticket == ticket and not endpoint.done(ticket)
    assert kv.statistics["cache_hits"] == 1 and kv.statistics["misses"] == 2
    endpoint.advance()
    third = kv.select(0, 0, [0])
    assert third.locations[0].ticket == 0                      # complete: nothing left to wait for
    for selection in (first, second, third):
        selection.done()
    endpoint.auto = True
    check(kv, endpoint, 0, 0, [0, 1], identity=3)
    kv.close()


def test_a_cancelled_reader_releases_nothing_while_its_upload_runs():
    kv, endpoint = delayed()
    cancelled, other = kv.select(0, 0, [0, 1, 2, 3]), kv.select(0, 0, [0])
    with pytest.raises(TransferTimeout):
        cancelled.done()
    with pytest.raises(HistoryInUse):                          # no block may be evicted yet
        kv.select(0, 0, [4])
    with pytest.raises(HistoryInUse):
        kv.reset(0)
    assert kv.shrink(4) == 0
    endpoint.advance()
    cancelled.done()
    assert all(bytes_at(other.locations[0].buffer, other.locations[0].offset, 8) == token(3, 0, 0))
    other.done()
    endpoint.auto = True
    check(kv, endpoint, 0, 0, [4, 5, 6, 0], identity=3)
    kv.reset(0)
    kv.close()


def test_a_selection_that_fails_half_way_is_released_once_its_uploads_land():
    kv, endpoint = delayed()
    upload, calls = endpoint._upload, []

    def second_fails(*args):
        calls.append(1)
        if len(calls) == 2:
            raise TransferError("refused")
        upload(*args)
    endpoint._upload = second_fails
    with pytest.raises(TransferError, match="refused"):
        kv.select(0, 0, [0, 1])
    with pytest.raises(HistoryInUse):
        kv.reset(0)
    endpoint.advance()
    endpoint.auto = True
    check(kv, endpoint, 0, 0, [0, 1, 2, 3], identity=3)
    kv.reset(0)
    kv.close()


def test_an_upload_that_failed_is_never_served_from_the_cache():
    kv, endpoint = delayed()
    held = kv.select(0, 0, [0])

    def lost():
        raise RuntimeError("device lost")
    endpoint._poll, endpoint._idle = lost, lambda: False
    with pytest.raises(TransferError):
        kv.select(0, 0, [0])
    with pytest.raises(TransferError):
        held.done()
    with pytest.raises(TransferError):                         # nothing is freed under a running copy
        kv.close()
    assert endpoint.freed == 0 and kv.sequences[0].history.array is not None
    endpoint._idle = lambda: True
    kv.close()
    assert endpoint.freed == 3


@pytest.mark.parametrize("window", [1, 2, 3])
def test_the_window_does_not_wrap_onto_a_block_with_a_reader(window):
    kv, endpoint = build(window_blocks=window, cache_blocks=4, chunk_blocks=4, max_selected=4)
    append(kv, 0, 0, 4, identity=3)
    append(kv, 0, 0, 1, identity=3) if window > 1 else None
    oldest = 0
    if window == 1:                                            # only the block being written is in the window
        append(kv, 0, 0, 2, identity=3)
        oldest = 1
    reader = kv.select(0, 0, [oldest])
    layer_one = kv.append_target(0, 1, 4)                      # another layer is independent
    assert layer_one
    while kv.sequences[0].tokens[0] < (oldest + window) * 4:   # fill the window up to the leased slot
        append(kv, 0, 0, 1, identity=3)
    with pytest.raises(HistoryInUse, match=f"block {oldest}"):
        kv.append_target(0, 0, 1)
    location = reader.locations[oldest]
    for i in range(2):                                         # the slow reader still sees its own block
        assert np.array_equal(bytes_at(location.buffer, location.offset + i * 8, 8), token(3, 0, oldest * 4 + i))
    reader.done()
    append(kv, 0, 0, 4, identity=3)
    check(kv, endpoint, 0, 0, [oldest], identity=3)            # now served from RAM
    kv.close()


def test_random_overlapping_readers_never_see_other_bytes():
    kv, endpoint = build(window_blocks=2, cache_blocks=12, chunk_blocks=4, max_selected=2)
    endpoint.auto = False
    random, open_readers, refused = Random(11), [], 0

    def verify(selection):
        endpoint.advance()
        for block, location in selection.locations.items():
            assert endpoint.done(location.ticket)
            for i in range(selection.sizes[block]):
                got = bytes_at(location.buffer, location.offset + i * 8, 8)
                assert np.array_equal(got, token(9, 0, block * 4 + i)), block
        selection.done()
    endpoint.wait = lambda ticket, timeout=0, wait=endpoint.wait: (endpoint.advance(), wait(ticket, timeout))
    for _ in range(2000):
        if kv.sequences[0].tokens[0] >= 124:
            while open_readers:
                verify(open_readers.pop())
            kv.reset(0)
        if len(open_readers) > 3 or (open_readers and random.random() < 0.3):
            verify(open_readers.pop(random.randrange(len(open_readers))))
        try:
            room = 4 - kv.sequences[0].tokens[0] % 4
            append(kv, 0, 0, random.randint(1, room), identity=9)
        except HistoryInUse:
            refused += 1
        count = kv.blocks(0, 0)
        if count:
            selection = kv.select(0, 0, random.sample(range(count), min(2, count)))
            committed = kv.sequences[0].tokens[0]
            selection.sizes = {b: min(4, committed - b * 4) for b in selection.locations}
            open_readers.append(selection)
    while open_readers:
        verify(open_readers.pop())
    assert refused and kv.statistics["evictions"]
    kv.close()
