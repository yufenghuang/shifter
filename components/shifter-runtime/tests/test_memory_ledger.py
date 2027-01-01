import pytest

from shifter.runtime.memory_ledger import HOST_HEADROOM, UNBOUNDED_HOST_LIMIT, MemoryLedger

G = 1 << 30


@pytest.fixture(autouse=True)
def ram(monkeypatch):
    monkeypatch.setattr("shifter.runtime.memory_ledger.available_memory", lambda: 100 * G)


class FakeNative:
    """The ledger's native surface: device snapshots, device and host ledgers, budgets."""

    def __init__(self, free=30 * G, total=32 * G):
        self.memory = {"free": free, "total": total}

    def device_memory(self, device):
        return dict(self.memory)

    class DeviceLedger:
        def __init__(self, device, ceiling):
            self.device, self.ceiling = device, ceiling

    class HostLedger:
        def __init__(self, limit):
            self.limit, self.used = limit, 0

    class MemoryBudget:
        def __init__(self, device_limit, host_limit, host_offload, file_offload, device_ledger, host_ledger):
            self.device_limit = self.device_target = device_limit
            self.host_limit, self.host_offload, self.file_offload = host_limit, host_offload, file_offload
            self.device_ledger, self.host_ledger = device_ledger, host_ledger
            self.used = 0

        def extend(self, size):
            self.device_limit += size
            self.device_target += size
            self.device_ledger.ceiling += size

        reserve = extend

        def usage(self):
            return {"device": self.used, "host": 0, "overhead": 0}

        def device_available(self):
            return self.device_limit - self.used

        def host_available(self):
            return self.host_limit

        def begin_preparation(self):
            pass

        def end_preparation(self):
            pass


def test_capacity_is_measured_once_and_vram_limits_must_agree():
    native = FakeNative()
    ledger = MemoryLedger({"cuda": native})
    gpu = ledger.gpu("cuda", 0, 24 * G)
    native.memory["free"] = 10 * G
    assert (gpu.baseline, gpu.capacity, gpu.ledger.ceiling) == (2 * G, 24 * G, 26 * G)
    assert ledger.gpu("cuda", 0, 24 * G) is gpu
    with pytest.raises(ValueError, match="same memory.vram_limit_gib"):
        ledger.gpu("cuda", 0, 16 * G)


def test_a_limit_covers_what_the_process_held_before():
    """HIP: the driver tells the process's memory from that of others, which only the free memory counts."""
    native = FakeNative(free=29 * G)            # 2 GiB of others, 1 GiB of this process
    native.memory |= {"held": G, "uncharged": G}
    gpu = MemoryLedger({"hip": native}).gpu("hip", 0, 24 * G)
    assert (gpu.baseline, gpu.capacity, gpu.ledger.ceiling) == (G, 23 * G, 24 * G)
    assert MemoryLedger({"hip": native}).gpu("hip", 0).capacity == 29 * G


@pytest.mark.parametrize("order", [("cuda", "hip"), ("hip", "cuda")])
def test_a_card_is_its_uuid_whatever_the_ordinals_and_the_order_of_the_runtimes(monkeypatch, order):
    """Both runtimes call their first card 0. One UUID has one account, for however many stages."""
    cards = {"cuda": ("a" * 32, "b" * 32), "hip": ("c" * 32,)}
    monkeypatch.setattr("shifter.recipes.types.native_runtime.device_uuids", cards.get)
    natives = {"cuda": FakeNative(free=30 * G), "hip": FakeNative(free=20 * G)}
    ledger = MemoryLedger({name: natives[name] for name in order}, reserves={"c" * 32: 2 * G})
    opened = {(name, i): ledger.gpu(name, i) for name in order for i in range(len(cards[name]))}
    assert {place: (gpu.key, gpu.capacity) for place, gpu in opened.items()} == {
        ("cuda", 0): ("a" * 32, 30 * G), ("cuda", 1): ("b" * 32, 30 * G), ("hip", 0): ("c" * 32, 18 * G)}
    assert ledger.gpu("hip", 0) is opened["hip", 0] and len(ledger.gpus) == 3
    with pytest.raises(ValueError, match="GPU hip:0 requires the same memory.vram_limit_gib"):
        ledger.gpu("hip", 0, 16 * G)


def test_host_limits_follow_permission():
    ledger = MemoryLedger({"cuda": FakeNative()})
    usable = 100 * G - HOST_HEADROOM
    assert ledger.host_limit(ram_limit=8 * G) == 8 * G
    assert ledger.host_limit(host_offload=True) == usable
    assert ledger.host_limit() == UNBOUNDED_HOST_LIMIT
    assert ledger.host_limit(constrained=False) == usable


def test_native_budget_reports_limits_and_usage():
    native = pytest.importorskip("shifter._cuda")
    if not hasattr(native, "DeviceLedger"):
        pytest.skip("binding predates instance budgets")
    budget = native.MemoryBudget(10 * G, G, True, False, native.DeviceLedger(0, 12 * G), native.HostLedger(2 * G))
    assert (budget.device_limit, budget.host_limit, budget.host_offload, budget.file_offload) == (10 * G, G, True, False)
    assert budget.usage() == {"device": 0, "host": 0, "overhead": 0}
    budget.device_limit = 4 * G
    assert budget.device_target == 4 * G
