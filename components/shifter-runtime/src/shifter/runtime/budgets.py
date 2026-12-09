"""Engine memory budgets: requirements, budgets, preparation inside each budget, record.

Lifecycle: each managed recipe declares its resources (no side effects); the engine derives its
requirements (floor, preferred, request reserve), refuses a GPU whose floors exceed its capacity,
then prepares the instances in configuration order, each inside its own budget. An instance
prepares with the GPU's capacity less what earlier instances hold and the floors of later ones.
When later instances share its GPU, its limit is then settled to its preferred size or its
measured usage plus its request reserve, whichever is larger, before the next one prepares, so
every grant follows the previous holder's settled usage. One instance on a GPU keeps the whole
capacity.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

from shifter.recipes.types.memory.planner import (
    Bytes, CapacityError, Limits, Placed, Requirements, ResourceDeclaration, describe, requirements,
    validate_declaration,
)
from shifter.runtime.memory_ledger import MemoryLedger


@dataclass
class Instance:
    """One prepared profile and its memory budget."""
    plan: object
    owner: object
    device: int | None = None
    budget: object = None
    requirements: Requirements | None = None
    placed: Placed | None = None

    def record(self) -> dict:
        """The structured placement record for reports and /v1/models."""
        if self.budget is None or self.placed is None:
            return {}
        budget, reqs = self.budget, self.requirements
        caches = getattr(self.owner, "cache_sizes", None)
        record = {
            "device": self.device,
            "budget": {"device_limit": budget.device_limit, "device_target": budget.device_target,
                       "host_limit": budget.host_limit, "host_offload": budget.host_offload,
                       "file_offload": budget.file_offload},
            "usage": dict(budget.usage()),
            "requirements": {name: {"device": value.device, "host": value.host}
                             for name, value in (("floor", reqs.floor), ("preferred", reqs.preferred),
                                                 ("reserve", reqs.reserve))},
            "placements": [
                {"resource": p.resource, "binding": p.option.binding or "automatic",
                 "backing": p.option.backing.value, "preferred": p.preferred or "automatic",
                 "reason": p.reason.value}
                for p in self.placed.plan.placements
            ],
            "caches": dict(caches()) if callable(caches) else {},
            "refused": list(self.placed.refused),
        }
        targets = getattr(self.owner, "cache_targets", None)
        if callable(targets) and (target := targets()):
            record["cache_targets"] = dict(target)
        resolved = getattr(self.owner, "resolved_placements", None)
        if callable(resolved):
            record["resolved_placements"] = resolved()
        return record


def managed(plan) -> bool:
    return (plan.runtime_type == "cuda" and "device" in plan.configuration
            and getattr(plan.recipe, "supports_resource_limits", False)
            and callable(getattr(plan.recipe, "declare_resources", None)))


def host_permission(host_bytes: int, declaration: ResourceDeclaration) -> bool:
    """RAM offload is allowed by memory.ram_limit_gib or by an explicitly selected RAM placement."""
    if host_bytes:
        return True
    return any(resource.user_selected and resource.options[0].requires_host_permission
               for resource in declaration.resources)


def budget_limits(budget) -> Limits:
    """A prepared instance's planning limits: what its budget still allows, and its permissions."""
    return Limits(Bytes(budget.device_available(), budget.host_available()),
                  budget.host_offload, budget.file_offload)


def settled_limit(limit: int, used: int, reqs: Requirements) -> int:
    """The limit an instance keeps once later instances on its GPU need room."""
    return min(limit, max(reqs.preferred.device, used + reqs.reserve.device))


@dataclass
class _Entry:
    device: int | None
    requirements: Requirements | None = None
    host_limit: int = 0
    permissions: tuple[bool, bool] = (False, False)
    candidates: list[tuple[object, Requirements]] = field(default_factory=list)


class BudgetEngine:
    def __init__(self, native, *, report=None):
        self.native = native
        self.ledger = MemoryLedger(native)
        self.report = report or (lambda line: None)

    def entries(self, plans) -> list[_Entry]:
        """Each managed plan's requirements on its GPU (metadata only); refuses a GPU whose floors
        exceed its capacity."""
        entries = []
        for plan in plans:
            if not managed(plan):
                entries.append(_Entry(None))
                continue
            config = plan.configuration
            declaration = plan.recipe.declare_resources(plan)
            validate_declaration(declaration)
            limits = plan.memory_limits
            gpu = self.ledger.gpu(config["device"], limits.device_bytes)
            host_offload = host_permission(limits.host_bytes, declaration)
            file_offload = limits.file_offload
            host_limit = self.ledger.host_limit(config["device"], ram_limit=limits.host_bytes,
                                                host_offload=host_offload, constrained=limits.constrained)
            reserve = getattr(plan.recipe, "request_reserve", None)
            alternatives = getattr(plan.recipe, "memory_fallbacks", None)
            limits = Limits(Bytes(gpu.capacity, host_limit), host_offload, file_offload)
            candidates = []
            for candidate in (plan, *(alternatives(plan) if callable(alternatives) else ())):
                declared = declaration if candidate is plan else plan.recipe.declare_resources(candidate)
                reqs = requirements(declared, limits, Bytes(reserve(candidate) if callable(reserve) else 0, 0))
                if reqs is not None:
                    candidates.append((candidate, reqs))
            if not candidates:
                raise CapacityError(f"{plan.recipe_id}: no supported placement fits GPU {config['device']} "
                                    f"({gpu.capacity >> 20} MiB usable). Check memory.vram_limit_gib, "
                                    "memory.ram_limit_gib and memory.ssd_offload.")
            smallest = min((reqs for _, reqs in candidates), key=lambda reqs: reqs.floor.device)
            entries.append(_Entry(config["device"], smallest, host_limit, (host_offload, file_offload), candidates))
        for device in {entry.device for entry in entries if entry.device is not None}:
            floors = [(plan.recipe_id, entry.requirements.floor.device)
                      for plan, entry in zip(plans, entries) if entry.device == device]
            capacity = self.ledger.gpus[device].capacity
            if sum(floor for _, floor in floors) > capacity:
                listed = ", ".join(f"{name} {floor >> 20} MiB" for name, floor in floors)
                raise CapacityError(f"GPU {device} cannot hold the served profiles: their smallest placements need "
                                    f"{listed} of device memory, {capacity >> 20} MiB is usable. "
                                    "Raise memory.vram_limit_gib, serve fewer profiles on this GPU, or allow "
                                    "offload with memory.ram_limit_gib or memory.ssd_offload.")
        return entries

    def prepare(self, plans, prepare) -> list[Instance]:
        """Prepare every plan. ``prepare(plan, index, budget)`` builds one recipe; ``budget`` is None
        for plans the engine does not manage."""
        entries = self.entries(plans)
        held: dict[int, int] = {}
        instances: list[Instance] = []
        try:
            for index, plan in enumerate(plans):
                entry = entries[index]
                if entry.device is None:
                    instances.append(Instance(plan, prepare(plan, index, None)))
                    continue
                instances.append(self._prepare_one(plans, entries, index, held, prepare))
        except BaseException:
            for instance in instances:
                close = getattr(instance.owner, "close", None)
                if callable(close):
                    close()
            raise
        return instances

    def _prepare_one(self, plans, entries, index, held, prepare) -> Instance:
        plan, entry = plans[index], entries[index]
        device = entry.device
        gpu = self.ledger.gpus[device]
        later = [j for j in range(index + 1, len(plans)) if entries[j].device == device]
        floors = sum(entries[j].requirements.floor.device for j in later)
        limit = max(gpu.capacity - held.get(device, 0) - floors, 0)
        host_offload, file_offload = entry.permissions
        budget = self.ledger.open(device, limit, entry.host_limit, host_offload=host_offload,
                                  file_offload=file_offload)
        refusal = None
        for candidate, reqs in entry.candidates:
            if reqs.floor.device > limit:
                continue
            configured = replace(candidate, configuration={**candidate.configuration, "memory_budget": budget})
            budget.begin_preparation()
            try:
                owner = prepare(configured, index, budget)
            except CapacityError as error:
                refusal = error
                self.report(f"Memory budget | {plan.recipe_id} preparation refused on GPU {device}: {error}")
            else:
                break
            finally:
                budget.end_preparation()
        else:
            raise CapacityError(f"{plan.recipe_id} cannot be placed on GPU {device} "
                                f"within {limit >> 20} MiB: {refusal or 'profile floors exceed available memory'}") from refusal
        if candidate is not plan:
            changes = [f"{key} {plan.configuration[key]} → {value}" for key, value in candidate.configuration.items()
                       if key in plan.configuration and value != plan.configuration[key]]
            self.report(f"Memory budget | {plan.recipe_id} selected {', '.join(changes)} on GPU {device}")
        placed = getattr(owner, "placement", None)
        if later:
            usage = budget.usage()
            budget.device_limit = settled_limit(limit, usage["device"] + usage["overhead"], reqs)
        held[device] = held.get(device, 0) + budget.device_limit
        if placed is not None:
            for refusal in placed.refused:
                self.report(f"Offload placement | refused: {refusal}")
            for line in describe(placed.plan):
                self.report("Offload placement | " + line)
        self.report(f"Memory budget | {plan.recipe_id} on GPU {device}: device {budget.device_limit >> 20} MiB "
                    f"(floor {reqs.floor.device >> 20} MiB, preferred {reqs.preferred.device >> 20} MiB), "
                    f"host {budget.host_limit >> 20} MiB")
        return Instance(configured, owner, device, budget, reqs, placed)


def prepare_standalone(native, plan):
    """For direct recipe use (tools, tests): prepare one profile inside a budget as the server would."""
    engine = BudgetEngine(native, report=logging.getLogger(__name__).info)
    return engine.prepare([plan], lambda configured, _, budget: configured.recipe.prepare(configured, budget))[0].owner
