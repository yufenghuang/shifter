"""Engine memory ledger: the capacity of each GPU and one host ledger for the process.

A GPU's capacity is measured once, when the ledger first opens it: the free memory at that
time, or ``memory.vram_limit_gib`` if smaller. Its usage then (the process's CUDA context and
anything else already resident) is the baseline, never charged to an instance. On HIP the driver
tells what the process itself holds: the limit is on all of that, with what it held before. The
host ledger is the system's available RAM less a headroom for the system and the Python process.
"""
from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from shifter.host.platform import available_memory

HOST_HEADROOM = 2 << 30          # left to the system and the Python process
REQUEST_BODIES = HOST_HEADROOM // 4     # of it, what the bodies of all requests may take (runtime/allowance.py)
REQUEST_IMAGES = HOST_HEADROOM // 2     # and their images: patches until they are encoded, rows until the request has ended
UNBOUNDED_HOST_LIMIT = 1 << 30    # host bytes a profile without RAM permission may use


def model_memory():
    """RAM for models, in bytes: what is free now without the headroom."""
    return max(available_memory() - HOST_HEADROOM, 0)


@dataclass
class Gpu:
    key: str          # the physical card: its UUID
    runtime: str      # the native module that allocates on it, and the card's ordinal there
    ordinal: int
    requested: int    # memory.vram_limit_gib in bytes, 0 if unset
    baseline: int     # usage when the ledger opened the GPU, of this process alone where the driver tells
    capacity: int     # bytes Shifter may use on it
    ledger: object    # the native DeviceLedger (ceiling = baseline + capacity)

    def __str__(self):
        return f"{self.runtime}:{self.ordinal}"


class MemoryLedger:
    """``natives``: runtime name -> its native module, for every runtime the plans use. A card has one account, under its
    UUID, whatever its ordinal is and however many plans or stages run on it. ``reserves``: UUID (hex) -> bytes of a card
    that something beside the served plans holds or will hold."""

    def __init__(self, natives, host_ledger=None, reserves=None):
        self.reserves = dict(reserves or {})
        self._natives = dict(natives)
        self.gpus: dict[str, Gpu] = {}
        self._host = host_ledger
        self._sycl_gpus = {}
        self.sycl_ledger_type = None            # of the SYCL engine, once a plan has brought it

    def gpu(self, runtime: str, ordinal: int, vram_limit: int = 0) -> Gpu:
        """Open a card, or find it again."""
        from shifter.recipes.types.native_runtime import device_key

        key = device_key(runtime, ordinal)
        gpu = self.gpus.get(key)
        if gpu is None:
            native = self._natives[runtime]
            memory = native.device_memory(ordinal)
            baseline = memory.get('held', memory['total'] - memory['free'])
            allowed = min(memory['free'], vram_limit - memory.get('uncharged', 0)) if vram_limit else memory['free']
            capacity = max(0, allowed - self.reserves.get(key, 0))
            gpu = self.gpus[key] = Gpu(key, runtime, ordinal, vram_limit, baseline, capacity,
                                       native.DeviceLedger(ordinal, baseline + capacity))
        elif gpu.requested != vram_limit:
            raise ValueError(f"GPU {runtime}:{ordinal} requires the same memory.vram_limit_gib for all served recipes")
        return gpu

    def host_for_sycl(self, ledger_factory):
        if self._host is None:
            if self._natives:
                return self.host()
            self._host = ledger_factory(model_memory())
        return self._host

    def sycl_gpu(self, plan, backend, cuda_gpu=None):
        from shifter.recipes.types.native_runtime import DRIVER_BYTES

        uuid = plan.configuration["device_uuid"]
        requested = plan.memory_limits.device_bytes
        self.sycl_ledger_type = backend.HostLedger
        if uuid not in self._sycl_gpus:
            free = max(0, backend.device_memory_room(uuid) - DRIVER_BYTES["sycl"])      # nothing charges what the driver itself takes
            capacity = max(0, (min(free, requested) if requested else free) - self.reserves.get(UUID(str(uuid)).hex, 0))
            if cuda_gpu is not None:
                if cuda_gpu.requested != requested:
                    raise ValueError(f"GPU {uuid} requires the same memory.vram_limit_gib for all served recipes")
                capacity = min(capacity, cuda_gpu.capacity)
            ledger = backend.HostLedger(capacity)
            if cuda_gpu is not None:
                cuda_gpu.ledger.shared_account = ledger
            self._sycl_gpus[uuid] = requested, ledger
        original, ledger = self._sycl_gpus[uuid]
        if original != requested:
            raise ValueError(f"GPU {uuid} requires the same memory.vram_limit_gib for all served recipes")
        return ledger

    @property
    def opened_host(self):
        """The host ledger, or None while nothing has asked for one."""
        return self._host

    def host(self):
        """The one RAM ledger. Every native module takes the same type."""
        if self._host is None:
            native = next(iter(self._natives.values()))
            self._host = native.HostLedger(model_memory())
        return self._host

    def host_limit(self, *, ram_limit: int = 0, host_offload: bool = False,
                   constrained: bool = True) -> int:
        """An instance's host limit: memory.ram_limit_gib; all of the ledger with RAM permission
        from an explicit RAM placement, or for a profile that sets no memory limits (preparation
        stages weights through host memory; RAM placements still need permission); otherwise
        ingress buffers only."""
        usable = self.host().limit
        if ram_limit:
            return min(usable, ram_limit)
        return usable if host_offload or not constrained else min(usable, UNBOUNDED_HOST_LIMIT)

    def open(self, gpu: Gpu, device_limit: int, host_limit: int, *, host_offload: bool = False,
             file_offload: bool = False):
        return self._natives[gpu.runtime].MemoryBudget(device_limit, host_limit, host_offload, file_offload,
                                                       gpu.ledger, self.host())
