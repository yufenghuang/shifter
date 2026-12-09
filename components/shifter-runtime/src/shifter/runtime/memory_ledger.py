"""Engine memory ledger: the capacity of each GPU and one host ledger for the process.

A GPU's capacity is measured once, when the ledger first opens it: the free memory at that
time, or ``memory.vram_limit_gib`` if smaller. Its usage then (the process's CUDA context and
anything else already resident) is the baseline, never charged to an instance. The host ledger
is ``MemAvailable`` less a headroom for the system and the Python process.
"""
from __future__ import annotations

from dataclasses import dataclass

HOST_HEADROOM = 2 << 30          # left to the system and the Python process
UNBOUNDED_HOST_LIMIT = 1 << 30    # host bytes a profile without RAM permission may use


@dataclass
class Gpu:
    device: int
    requested: int    # memory.vram_limit_gib in bytes, 0 if unset
    baseline: int     # usage when the ledger opened the GPU
    capacity: int     # bytes Shifter may use on it
    ledger: object    # the native DeviceLedger (ceiling = baseline + capacity)


class MemoryLedger:
    def __init__(self, native):
        self._native = native
        self.gpus: dict[int, Gpu] = {}
        self._host = None

    def gpu(self, device: int, vram_limit: int = 0) -> Gpu:
        gpu = self.gpus.get(device)
        if gpu is None:
            memory = self._native.device_memory(device)
            baseline = memory['total'] - memory['free']
            capacity = min(memory['free'], vram_limit) if vram_limit else memory['free']
            gpu = self.gpus[device] = Gpu(device, vram_limit, baseline, capacity,
                                           self._native.DeviceLedger(device, baseline + capacity))
        elif gpu.requested != vram_limit:
            raise ValueError(f"GPU {device} requires the same memory.vram_limit_gib for all served recipes")
        return gpu

    def host(self, device: int):
        if self._host is None:
            available = self._native.device_memory(device)['system_available']
            self._host = self._native.HostLedger(max(available - HOST_HEADROOM, 0))
        return self._host

    def host_limit(self, device: int, *, ram_limit: int = 0, host_offload: bool = False,
                   constrained: bool = True) -> int:
        """An instance's host limit: memory.ram_limit_gib; all of the ledger with RAM permission
        from an explicit RAM placement, or for a profile that sets no memory limits (preparation
        stages weights through host memory; RAM placements still need permission); otherwise
        ingress buffers only."""
        usable = self.host(device).limit
        if ram_limit:
            return min(usable, ram_limit)
        return usable if host_offload or not constrained else min(usable, UNBOUNDED_HOST_LIMIT)

    def open(self, device: int, device_limit: int, host_limit: int, *, host_offload: bool = False,
             file_offload: bool = False):
        gpu = self.gpus[device]
        return self._native.MemoryBudget(device_limit, host_limit, host_offload, file_offload,
                                         gpu.ledger, self.host(device))
