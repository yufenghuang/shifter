"""Interpret resource limits for the SYCL engine."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryRequest:
    vram_gib: int | None
    ram_gib: int | None
    backing: dict[str, str]
    file_offload: bool = False
    expert_blocks: bool = False       # keep the experts in the RAM block store (upload lane) even when RAM could hold slabs

    @classmethod
    def from_memory(cls, memory):
        memory = memory or {}
        return cls(memory.get("vram_limit_gib"), memory.get("ram_limit_gib"),
                   dict(memory.get("backing", {})), bool(memory.get("ssd_offload")),
                   memory.get("expert_store") == "blocks")

    @property
    def limited(self):
        """The profile limits memory at all: what it does not grant is then not taken."""
        return self.vram_gib is not None or self.ram_gib is not None or self.file_offload

    @staticmethod
    def default_backing(memory, resource, value):
        """`memory` with `resource` backed by `value`, unless the profile chose its backing or SSD offload."""
        memory = dict(memory or {})
        backing = memory.get("backing", {})
        if backing.get(resource, "auto") == "auto" and not memory.get("ssd_offload"):
            memory["backing"] = {**backing, resource: value}
        return memory

    def asks_for_ram(self, *, host_kv=False, expert_slots=False):
        """The profile itself places experts or the KV in RAM."""
        experts = self.backing.get("experts")
        return experts == "ram" or expert_slots and experts == "slots" or host_kv and self.backing.get("kv") == "ram"

    @classmethod
    def with_free_memory(cls, memory, free, **scope):
        """`memory` with the limits that an explicit RAM placement, or a RAM limit alone, leaves out: what the card and the machine have free, as
        on every other card. A RAM limit only permits RAM: what fits stays on the card. ``free()`` gives the bytes of both."""
        placement = cls.from_memory(memory)
        if (not (placement.asks_for_ram(**scope) or placement.ram_gib) or placement.file_offload or "expert_ram_mib" in memory or
                placement.vram_gib is not None and placement.ram_gib is not None):
            return memory
        card, machine = (max(0, value) / (1 << 30) for value in free())
        return {**memory, "vram_limit_gib": card if placement.vram_gib is None else placement.vram_gib,
                "ram_limit_gib": machine if placement.ram_gib is None else placement.ram_gib}

    @classmethod
    def validate(cls, memory, *, host_kv=False, expert_slots=False):
        placement = cls.from_memory(memory)
        if "expert_ram_mib" in memory and (placement.file_offload or not placement.ram_gib or not placement.vram_gib):
            raise ValueError("a bounded expert RAM pool needs memory.vram_limit_gib and memory.ram_limit_gib, without SSD offload")
        if placement.backing.get("engram") == "device":
            raise ValueError("SYCL device token tables require a prepared layer split")
        if placement.backing.get("experts") == "file":
            raise ValueError("SYCL requires a RAM store for offloaded experts")
        if placement.file_offload and (not placement.ram_gib or not placement.vram_gib):
            raise ValueError("SYCL SSD offload requires both memory.vram_limit_gib and memory.ram_limit_gib")
        host_requested = placement.asks_for_ram(host_kv=host_kv, expert_slots=expert_slots)
        if host_requested and not placement.ram_gib:
            raise ValueError("SYCL RAM offload requires memory.ram_limit_gib")
        if (placement.ram_gib or host_requested) and not placement.vram_gib:
            raise ValueError("SYCL RAM offload requires memory.vram_limit_gib")
        return placement
