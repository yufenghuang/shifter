"""Memory moves between history and experts only when it is really free."""
from collections import Counter

import pytest

from shifter.runtime.arbitration import Arbiter, ExpertBudget, ResizeFailed, SparseKVBudget
from shifter.runtime.memory import Claim, MemoryLimitError, MemoryManager
from shifter.runtime.regions import ResizeRefused
from shifter.runtime.transfer import HostBuffer
from shifter.regions.shared.experts.manager import ExpertResidency, LayerExperts
from shifter.regions.shared.kv.manager import SparseKV
from test_expert_residency import LAYERS, run, weights
from test_sparse_kv import GEOMETRY, append, check
from test_transfer import FakeEndpoint

POOL = "gpu"
BLOCK = GEOMETRY.block_bytes            # 32 bytes


def build(ram_blocks, spare=0):
    """Experts start with every slot they need for 16 experts; KV starts at its minimum."""
    endpoint = FakeEndpoint("gpu")
    kv_fixed, kv_floor = 2 * 2 * BLOCK, 4 * BLOCK
    expert_bytes = 2 * 256 + 8 * 256 + 8 * 192
    memory = MemoryManager(1 << 20, {POOL: kv_fixed + kv_floor + expert_bytes + spare})
    history, experts_account = memory.reserve([Claim("m", "history", POOL, kv_fixed + kv_floor),
                                               Claim("m", "experts", POOL, expert_bytes)])
    history.minimum = kv_fixed + kv_floor
    experts_account.minimum = 2 * 256                      # staging
    kv = SparseKV(GEOMETRY, endpoint=endpoint, host_buffer=HostBuffer, window_blocks=2, cache_blocks=4,
                  chunk_blocks=4, max_selected=4, device_account=history)
    experts = ExpertResidency(LAYERS, endpoint=endpoint, host_buffer=HostBuffer, slots={0: 8, 1: 8},
                              staging_slots=2, ram_blocks=ram_blocks, device_account=experts_account, chunk_slots=2)
    experts.load(lambda layer, expert, out: out.__setitem__(slice(None), weights(layer, expert, out.size)))
    arbiter = Arbiter(memory)
    arbiter.register("history", SparseKVBudget(kv, history, limit_blocks=48, seconds_per_byte=1e-9), history)
    arbiter.register("experts", ExpertBudget(experts, experts_account, seconds_per_byte=1e-9), experts_account)
    return memory, arbiter, kv, experts, endpoint


def grow_history(kv, endpoint, blocks):
    for _ in range(blocks):
        for layer in range(2):
            append(kv, 0, layer, 4, identity=1)
    for layer in range(2):
        count = kv.blocks(0, layer)
        check(kv, endpoint, 0, layer, range(max(0, count - 6), max(1, count - 2)), identity=1)


def test_long_context_takes_slots_and_completion_returns_them():
    memory, arbiter, kv, experts, endpoint = build(ram_blocks=16)
    slots_before = sum(len(s.owner) for s in experts.layers.values())
    grow_history(kv, endpoint, 14)
    changes = arbiter.balance(POOL)
    assert changes["history"] > 0 > changes["experts"]
    assert kv.cache_capacity > 4 and sum(len(s.owner) for s in experts.layers.values()) < slots_before
    assert memory.pool(POOL).allocated <= memory.pool(POOL).limit
    for layer in (0, 1):
        run(experts, endpoint, layer, range(8))            # every expert still computes correctly
    grow_history(kv, endpoint, 1)
    kv.reset(0)                                            # request completed
    for _ in range(3):
        arbiter.balance(POOL)
    assert kv.cache_capacity == 4
    assert sum(len(s.owner) for s in experts.layers.values()) == slots_before
    kv.close(), experts.close()


def test_with_full_ram_experts_cannot_give_up_their_only_copies():
    memory, arbiter, kv, experts, endpoint = build(ram_blocks=0)
    assert experts.coverage()["vram"] == 16 and experts.releasable(0) == 0
    grow_history(kv, endpoint, 14)
    reserved = memory.pool(POOL).reserved
    assert arbiter.balance(POOL) == {"history": 0, "experts": 0} and arbiter.statistics["declined"] == 1
    assert memory.pool(POOL).reserved == reserved
    with pytest.raises(MemoryLimitError):
        arbiter.require(POOL, BLOCK)
    kv.close(), experts.close()


def test_an_exchange_releases_nothing():
    memory, arbiter, kv, experts, endpoint = build(ram_blocks=8)
    experts.release_chunk(0)
    absent = next(e for e in range(8) if experts.placement(0, e) == "ram")
    victim = next(e for e in range(8) if experts.placement(0, e) == "vram")
    allocated = memory.pool(POOL).allocated
    assert experts.move(0, absent, victim) == "exchange"
    assert memory.pool(POOL).allocated == allocated
    kv.close(), experts.close()


def test_a_prompt_workspace_claim_displaces_only_optional_memory():
    memory, arbiter, kv, experts, endpoint = build(ram_blocks=16)
    arbiter.require(POOL, 1024)
    (workspace,) = memory.reserve([Claim("m", "prompt", POOL, 1024)])
    for layer in (0, 1):
        run(experts, endpoint, layer, range(8))
    with pytest.raises(MemoryLimitError):
        arbiter.require(POOL, 1 << 19)
    workspace.close()
    arbiter.balance(POOL)                                  # experts take the capacity back
    assert memory.pool(POOL).free < 2 * 256 + 1
    for layer in (0, 1):
        run(experts, endpoint, layer, Counter(range(8)))
    kv.close(), experts.close()


# --- resizes that fail --------------------------------------------------------------------------------

def slots(experts):
    return sum(len(s.owner) for s in experts.layers.values())


@pytest.mark.parametrize("after", [0, 1])
def test_a_failed_growth_returns_the_bytes_to_the_donor(after):
    memory, arbiter, kv, experts, endpoint = build(ram_blocks=16)
    grow_history(kv, endpoint, 14)
    before, grow, calls = slots(experts), kv.grow, []

    def limited(blocks):
        calls.append(1)
        if len(calls) > after:
            raise ResizeRefused("the driver is out of memory")
        return grow(blocks)
    kv.grow = limited
    changes = arbiter.balance(POOL)
    history = arbiter.regions[POOL]["history"][1]
    assert changes["history"] == after * 4 * BLOCK and history.available == 0
    assert arbiter.failures[0][1:3] == ("history", "grow") and memory.reconcile() == []
    # The experts got back everything the history did not take, rounded to whole chunks.
    assert before - slots(experts) <= (2 if after else 0)
    for layer in (0, 1):
        run(experts, endpoint, layer, range(8))
        check(kv, endpoint, 0, layer, range(4), identity=1)
    asked = len(calls)
    arbiter.balance(POOL)
    assert len(calls) == asked                             # not asked again at once
    kv.grow = grow
    for _ in range(arbiter.cooldown + 1):
        grow_history(kv, endpoint, 0)
        arbiter.balance(POOL)
    assert kv.cache_capacity > 4 * (1 + after)
    kv.close(), experts.close()


def test_a_release_that_fails_half_way_still_accounts_for_what_it_freed():
    memory, arbiter, kv, experts, endpoint = build(ram_blocks=16)
    grow_history(kv, endpoint, 14)
    release, calls = experts.release_chunk, []

    def once(layer):
        if calls:
            raise ResizeRefused("no room for another copy")
        calls.append(layer)
        return release(layer)
    experts.release_chunk = once
    changes = arbiter.balance(POOL)
    assert changes["experts"] < 0 and changes["history"] > 0 and memory.reconcile() == []
    assert arbiter.failures[0][1:3] == ("experts", "release")
    assert memory.pool(POOL).reserved <= memory.pool(POOL).limit
    experts.release_chunk = release
    for layer in (0, 1):
        run(experts, endpoint, layer, range(8))
    kv.close(), experts.close()


def test_asking_twice_does_not_change_the_offer():
    memory, arbiter, kv, experts, endpoint = build(ram_blocks=16)
    grow_history(kv, endpoint, 14)
    for region, _ in arbiter.regions[POOL].values():
        region.sample(POOL)
        assert region.offer(POOL) == region.offer(POOL)
    assert arbiter.regions[POOL]["history"][0].offer(POOL).gain_per_byte > 0
    kv.close(), experts.close()


def test_a_mandatory_claim_survives_a_donor_that_fails():
    """The next donor is asked; if that is not enough the claim is refused and every byte is still accounted for."""
    memory, arbiter, kv, experts, endpoint = build(ram_blocks=16)
    grow_history(kv, endpoint, 14)
    arbiter.balance(POOL)                                  # the history now holds optional blocks too
    held, release = slots(experts), experts.release_chunk
    history = arbiter.regions[POOL]["history"][1]
    optional = history.reserved - history.minimum

    def refused(layer):
        raise ResizeRefused("no room for another copy")
    experts.release_chunk = refused
    # Both together could give this much, but only the history does.
    with pytest.raises(MemoryLimitError):
        arbiter.require(POOL, memory.pool(POOL).free + optional + 1024)
    assert ("experts", "release") in [f[1:3] for f in arbiter.failures]
    assert slots(experts) == held and memory.reconcile() == []
    arbiter.require(POOL, memory.pool(POOL).free)          # what is free can still be claimed
    experts.release_chunk = release
    arbiter.require(POOL, memory.pool(POOL).free + 512)    # and the donor works once its fault is gone
    for layer in (0, 1):
        run(experts, endpoint, layer, range(8))
        check(kv, endpoint, 0, layer, range(4), identity=1)
    kv.close(), experts.close()


def test_no_memory_for_more_slots_changes_nothing():
    """The regions themselves refuse when an allocation fails, whatever the endpoint raises for it."""
    memory, arbiter, kv, experts, endpoint = build(ram_blocks=16)
    grow_history(kv, endpoint, 14)
    arbiter.balance(POOL)
    held, blocks, alloc = slots(experts), kv.cache_capacity, endpoint.alloc

    def full(*args):
        raise RuntimeError("out of device memory")
    endpoint.alloc = full
    for region, account in arbiter.regions[POOL].values():
        account.reserved += 4096                            # as if granted
        with pytest.raises(ResizeRefused, match="out of device memory"):
            region.granted(POOL)
        account.reserved -= 4096
    endpoint.alloc = alloc
    assert (slots(experts), kv.cache_capacity) == (held, blocks) and memory.reconcile() == []
    for layer in (0, 1):
        run(experts, endpoint, layer, range(8))
        check(kv, endpoint, 0, layer, range(4), identity=1)
    kv.close(), experts.close()


def test_an_unexplained_failure_ends_arbitration_and_keeps_every_byte_charged():
    """A copy that fails while a chunk is given up says nothing about the chunk. No other region may have its bytes."""
    memory, arbiter, kv, experts, endpoint = build(ram_blocks=16)
    grow_history(kv, endpoint, 14)
    release, calls = experts.release_chunk, []

    def once(layer):
        if calls:
            raise OSError("the copy did not finish")
        calls.append(layer)
        return release(layer)
    experts.release_chunk = once
    account = arbiter.regions[POOL]["experts"][1]
    reserved, free = account.reserved, memory.pool(POOL).free
    with pytest.raises(ResizeFailed, match="experts on gpu failed during release") as failure:
        arbiter.balance(POOL)
    assert isinstance(failure.value.__cause__, OSError)
    assert account.reserved == reserved and memory.pool(POOL).free == free
    experts.release_chunk = release
    for again in (lambda: arbiter.balance(POOL), lambda: arbiter.require(POOL, 1)):     # the same target included
        with pytest.raises(ResizeFailed):
            again()
    assert account.reserved == reserved
    kv.close(), experts.close()
