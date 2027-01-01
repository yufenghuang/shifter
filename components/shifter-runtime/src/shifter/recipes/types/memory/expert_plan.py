"""One declaration and plan for offloadable experts (and their optional sparse KV), shared by every loader.

A loader gives the byte counts and grants; the planner picks the placement and `regime.copy_plan` derives the
copy regime from the grants, so nobody selects a regime by hand (docs/2-front-direction/offloading.md A4).
"""
from __future__ import annotations

from dataclasses import dataclass

from .planner import (Backing, Bytes, Limits, MovableResource, PlacementOption, ResourceDeclaration,
                      candidate_plans, charge_layouts, host_expert_layouts)
from .regime import Regime, copy_plan

EXCEED = "the model's weights and workspace exceed the granted memory"
STORE_SLACK = (256 + 128) << 20      # the store's file staging buffer and its block rounding


@dataclass(frozen=True)
class ExpertPlan:
    binding: str          # "device": experts resident; "slots": host-backed experts cached in device slots
    store_bytes: int      # RAM granted to the expert store; 0 = full host slabs (or device-resident)
    kv_binding: str       # "device" | "streamed" ("device" when there is no KV resource)
    regime: Regime


def plan_experts(expert_bytes: int, required_bytes: int, device_budget: int, ram_grant: int | None,
                 backing: str = "auto", kv_bytes: int = 0, kv_page_bytes: int = 0,
                 kv_backing: str = "auto", entries: int = 256, file_tier: bool = False,
                 blocks: bool = False, block_store_bytes: int | None = None,
                 expert_ram_grant: int | None = None) -> ExpertPlan:
    """`required_bytes`: every other device byte the loader needs (weights outside the experts, working
    memory), excluding the KV pages. `ram_grant`: total host RAM granted, or None when RAM offload is not allowed.
    `entries`: experts of one layer; it only sets the granularity of the copy regime.
    `expert_ram_grant`: the expert store's subgrant when it shares host RAM with other resources."""
    if expert_bytes <= 0 or min(required_bytes, device_budget, kv_bytes) < 0 or (ram_grant or 0) < 0:
        raise ValueError("invalid expert plan inputs")
    if backing not in ("auto", "device", "ram", "slots"):
        raise ValueError(f"unsupported expert placement: {backing}")
    if expert_ram_grant is not None and (ram_grant is None or not 0 < expert_ram_grant <= ram_grant):
        raise ValueError("the expert RAM pool exceeds the host grant")
    pool_grant = expert_ram_grant if expert_ram_grant is not None else ram_grant
    limited = pool_grant is not None and (pool_grant < expert_bytes or blocks)
    if limited and blocks and pool_grant >= expert_bytes:
        # The block store holds every expert (plus its file staging buffer): no expert is left to the file tier, so the
        # device can always gather what its cache lacks, and the grant charged is what the store uses, not the whole RAM.
        pool_grant = min(pool_grant, max(expert_bytes + STORE_SLACK, block_store_bytes or 0))
    options = []
    if backing in ("auto", "device"):
        options.append(PlacementOption("device", Backing.DEVICE, Bytes(expert_bytes)))
    if backing in ("auto", "slots", "ram"):
        charge = (Bytes(host=pool_grant) if limited
                  else charge_layouts(host_expert_layouts("trunk experts", expert_bytes)))
        options.append(PlacementOption("slots", Backing.HOST, charge, True))
    resources = [MovableResource("trunk experts", expert_bytes, 0, False, tuple(options), backing != "auto")]
    priority = ("trunk experts",)
    if kv_bytes:
        kv_options = []
        if kv_backing in ("auto", "device"):
            kv_options.append(PlacementOption("device", Backing.DEVICE, Bytes(kv_bytes)))
        if kv_backing in ("auto", "ram"):
            kv_options.append(PlacementOption("streamed", Backing.HOST, Bytes(host=kv_bytes), True))
        resources.append(MovableResource("sparse KV", kv_bytes, kv_page_bytes, True, tuple(kv_options),
                                         kv_backing != "auto"))
        priority = ("sparse KV", "trunk experts")
    declaration = ResourceDeclaration(Bytes(required_bytes), tuple(resources), priority=priority)
    limits = Limits(Bytes(device_budget, ram_grant if ram_grant is not None else expert_bytes),
                    host_offload=ram_grant is not None)
    for plan in candidate_plans(declaration, limits):
        binding = plan.binding("trunk experts")
        kv_binding = plan.binding("sparse KV") if kv_bytes else "device"
        if binding == "device":
            return ExpertPlan(binding, 0, kv_binding, Regime.RESIDENT)
        device_left = device_budget - required_bytes - (kv_bytes if kv_binding == "device" else 0)
        if limited and device_left + pool_grant < expert_bytes and not file_tier:
            continue
        store = pool_grant if limited else 0
        vram = max(0, device_left) if limited else 0
        regime = copy_plan(entries, expert_bytes // entries, vram, pool_grant or expert_bytes).regime
        return ExpertPlan(binding, store, kv_binding, regime)
    raise ValueError(EXCEED + ": " + _shortage(expert_bytes, required_bytes, device_budget, None if backing == "device" else pool_grant,
                                                kv_bytes, kv_backing, file_tier))


def _shortage(expert_bytes, required_bytes, device_budget, ram_grant, kv_bytes, kv_backing, file_tier):
    """Which grant is too small, by how much, and the setting that changes it."""
    gib = lambda size: f"{size / (1 << 30):.1f} GiB"
    # With RAM offload the KV history may leave the GPU too, unless the profile keeps it there.
    fixed = required_bytes + (kv_bytes if kv_backing == "device" or ram_grant is None else 0)
    granted = f"the GPU grants {gib(device_budget)}"
    if fixed > device_budget:
        return (f"{gib(fixed)} must be on the GPU (dense weights, state and prompt workspace, without experts) and {granted}. "
                "Raise memory.vram_limit_gib, or lower context_size or scheduling.max_sequences")
    if ram_grant is None:
        return (f"with {gib(expert_bytes)} of experts {gib(fixed + expert_bytes)} must be on the GPU and {granted}. "
                "Raise memory.vram_limit_gib, or allow experts in RAM with memory.ram_limit_gib and memory.backing.experts: auto")
    advice = "Raise memory.vram_limit_gib or memory.ram_limit_gib" + ("" if file_tier else ", or allow memory.ssd_offload")
    return (f"the experts take {gib(expert_bytes)}; {granted}, of which {gib(fixed)} are taken by the rest of the model, "
            f"and the RAM left for experts is {gib(ram_grant)}. {advice}")
