"""Hard limits per physical GPU and for RAM, all-or-nothing admission, and safe reuse."""
from random import Random
from threading import Thread

import pytest

from shifter.runtime.devices import ApiView, build_inventory
from shifter.runtime.memory import HOST, Claim, MemoryLimitError, MemoryManager


def manager(host=1000, **devices):
    return MemoryManager(host, devices or {"a": 100, "b": 200})


def test_failure_on_the_last_gpu_leaves_nothing_reserved():
    memory = manager()
    with pytest.raises(MemoryLimitError) as error:
        memory.reserve([Claim("m", "weights", HOST, 500), Claim("m", "weights", "a", 100),
                        Claim("m", "weights", "b", 201)])
    assert error.value.shortfalls == {"b": 1}
    assert all(pool.reserved == 0 and not pool.accounts for pool in memory.pools.values())


@pytest.mark.parametrize("extra,fits", [(-1, True), (0, True), (1, False)])
def test_limits_are_exact_and_stages_on_one_gpu_add_up(extra, fits):
    memory = manager()
    claims = [Claim("m", "stage0", "a", 60), Claim("m", "stage2", "a", 40 + extra)]
    if fits:
        memory.reserve(claims)
        assert memory.pool("a").free == -extra
    else:
        with pytest.raises(MemoryLimitError):
            memory.reserve(claims)


def test_reserved_growth_is_protected_before_it_is_allocated():
    memory = manager()
    (kv,) = memory.reserve([Claim("m", "kv", "a", 70)])
    (experts,) = memory.reserve([Claim("m", "experts", "a", 10, preferred=90)])
    with pytest.raises(MemoryLimitError):
        experts.grow(21)
    experts.grow(20)
    assert memory.pool("a").free == 0 and kv.allocated == 0 and kv.available == 70


def test_allocations_stay_inside_the_reservation():
    memory = manager()
    (account,) = memory.reserve([Claim("m", "experts", "a", 50)])
    account.allocate(50)
    with pytest.raises(MemoryLimitError):
        account.allocate(1)


def test_a_shared_allocation_is_charged_once():
    memory = manager()
    first, second = memory.reserve([Claim("m", "stage0", HOST, 600), Claim("m", "stage1", HOST, 0)])
    one = first.allocate(600, shared="expert-store")
    two = second.allocate(600, shared="expert-store")
    assert one is two and memory.pool(HOST).allocated == 600
    with pytest.raises(ValueError):
        second.allocate(1, shared="expert-store")
    one.free()
    assert memory.pool(HOST).allocated == 600
    two.free()
    assert memory.pool(HOST).allocated == 0


def test_a_lease_holds_memory_until_the_last_reader():
    memory = manager()
    (experts,) = memory.reserve([Claim("m", "experts", "a", 0)])
    (kv,) = memory.reserve([Claim("m", "kv", "a", 40)])
    experts.grow(60)
    slot = experts.allocate(60)
    first, second = slot.lease(), slot.lease()
    with pytest.raises(ValueError):
        experts.report_reclaimable(1)
    slot.free()                                     # evicted while two graphs still read it
    with pytest.raises(RuntimeError):
        slot.lease()
    for lease in (first, second):
        with pytest.raises(RuntimeError):
            experts.shrink(60)
        with pytest.raises(MemoryLimitError):
            kv.grow(1)
        lease.release()
    first.release()                                 # releasing twice is harmless
    experts.shrink(60)                              # confirmed release, then reassignment
    kv.grow(60)
    assert memory.pool("a").free == 0


def test_close_refuses_to_leak_and_double_free_is_an_error():
    memory = manager()
    (account,) = memory.reserve([Claim("m", "state", "a", 10)])
    block = account.allocate(10)
    with pytest.raises(RuntimeError):
        account.close()
    block.free()
    with pytest.raises(RuntimeError):
        block.free()
    account.close()
    account.close()
    assert memory.pool("a").free == 100
    with pytest.raises(RuntimeError):
        account.grow(1)


def test_every_view_of_a_card_draws_from_one_pool():
    uuid = "b6678f7a-8dc7-2233-1a8c-f86423406257"
    inventory = build_inventory([
        ApiView("cuda", 0, "card", pci="0000:0c:00.0", uuid=uuid, total_bytes=48),
        ApiView("level_zero", 2, "card", pci="0000:0c:00.0", uuid=uuid, total_bytes=48, free_bytes=40),
    ])
    memory = MemoryManager.for_inventory(inventory, host_limit=10, device_limits={"cuda:0": 44})
    assert [key for key in memory.pools if key != HOST] == ["pci-0000:0c:00.0"]
    assert memory.pool("pci-0000:0c:00.0").limit == 40
    with pytest.raises(ValueError, match="same GPU"):
        MemoryManager.for_inventory(inventory, host_limit=10, device_limits={"cuda:0": 4, "level_zero:2": 4})


def test_concurrent_random_use_never_exceeds_a_limit():
    memory = manager(host=10_000, a=1000)
    accounts = memory.reserve([Claim(f"m{i}", "cache", "a", 0) for i in range(4)])
    errors = []

    def work(account, seed):
        random, held = Random(seed), []
        try:
            for _ in range(2000):
                if held and random.random() < 0.5:
                    block, lease = held.pop(random.randrange(len(held)))
                    block.free()
                    lease.release()
                    account.shrink(block.size)
                else:
                    size = random.randrange(1, 100)
                    try:
                        account.grow(size)
                    except MemoryLimitError:
                        continue
                    block = account.allocate(size)
                    held.append((block, block.lease()))
                assert memory.pool("a").reserved <= 1000
            for block, lease in held:
                lease.release()
                block.free()
        except BaseException as error:   # surfaced on the main thread
            errors.append(error)

    threads = [Thread(target=work, args=(account, seed)) for seed, account in enumerate(accounts)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors and memory.pool("a").allocated == 0


def test_a_new_lease_withdraws_bytes_already_reported_reclaimable():
    memory = MemoryManager(1000, {"a": 1000})
    (account,) = memory.reserve([Claim("m", "cache", "a", 300)])
    first, second = account.allocate(100), account.allocate(200)
    account.report_reclaimable(300)
    lease = first.lease()
    assert account.reclaimable == 200
    second.free()
    assert account.reclaimable == 0
    lease.release()
    account.report_reclaimable(100)
    assert account.reclaimable == 100
