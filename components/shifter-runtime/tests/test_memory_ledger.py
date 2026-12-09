import pytest

from shifter.runtime.memory_ledger import HOST_HEADROOM, UNBOUNDED_HOST_LIMIT, MemoryLedger

G = 1 << 30


class FakeNative:
    """The ledger's native surface: device snapshots, device and host ledgers, budgets."""

    def __init__(self, free=30 * G, total=32 * G, system=100 * G):
        self.memory = {"free": free, "total": total, "system_available": system}

    def device_memory(self, device):
        return dict(self.memory)

    class DeviceLedger:
        def __init__(self, device, ceiling):
            self.device, self.ceiling = device, ceiling

    class HostLedger:
        def __init__(self, limit):
            self.limit = limit

    class MemoryBudget:
        def __init__(self, device_limit, host_limit, host_offload, file_offload, device_ledger, host_ledger):
            self.device_limit = self.device_target = device_limit
            self.host_limit, self.host_offload, self.file_offload = host_limit, host_offload, file_offload
            self.device_ledger, self.host_ledger = device_ledger, host_ledger
            self.used = 0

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
    ledger = MemoryLedger(native)
    gpu = ledger.gpu(0, 24 * G)
    native.memory["free"] = 10 * G
    assert (gpu.baseline, gpu.capacity, gpu.ledger.ceiling) == (2 * G, 24 * G, 26 * G)
    assert ledger.gpu(0, 24 * G) is gpu
    with pytest.raises(ValueError, match="same memory.vram_limit_gib"):
        ledger.gpu(0, 16 * G)


def test_host_limits_follow_permission():
    ledger = MemoryLedger(FakeNative())
    usable = 100 * G - HOST_HEADROOM
    assert ledger.host_limit(0, ram_limit=8 * G) == 8 * G
    assert ledger.host_limit(0, host_offload=True) == usable
    assert ledger.host_limit(0) == UNBOUNDED_HOST_LIMIT
    assert ledger.host_limit(0, constrained=False) == usable


def test_native_budget_reports_limits_and_usage():
    native = pytest.importorskip("shifter._cuda")
    if not hasattr(native, "DeviceLedger"):
        pytest.skip("binding predates instance budgets")
    budget = native.MemoryBudget(10 * G, G, True, False, native.DeviceLedger(0, 12 * G), native.HostLedger(2 * G))
    assert (budget.device_limit, budget.host_limit, budget.host_offload, budget.file_offload) == (10 * G, G, True, False)
    assert budget.usage() == {"device": 0, "host": 0, "overhead": 0}
    budget.device_limit = 4 * G
    assert budget.device_target == 4 * G
