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
from uuid import UUID

from shifter.recipes.types.memory.planner import (
    Bytes, CapacityError, describe, least_need, Limits, Placed, Requirements, requirements, ResourceDeclaration, SLACK,
    validate_declaration,
)
from shifter.runtime.cleanup import Resources
from shifter.runtime.devices import near_host_memory
from shifter.runtime.memory import HOST, Claim, MemoryLimitError, MemoryManager
from shifter.runtime.memory_ledger import MemoryLedger


@dataclass
class Instance:
    """One prepared profile and its memory budget."""
    plan: object
    owner: object
    device: object = None       # the ledger's Gpu
    budget: object = None
    requirements: Requirements | None = None
    placed: Placed | None = None
    account: object = None      # this instance's device grant in the engine's MemoryManager
    passed_over: tuple[str, ...] = ()       # the placements preferred to this one, and why each could not run

    def close(self):
        """Close the recipe, then return its grant. If closing fails, its memory may still be in use and stays charged."""
        close = getattr(self.owner, "close", None)
        if callable(close):
            close()
        self.release()

    def release(self):
        """Return the grant. Call it after closing the owner."""
        if self.account is not None:
            self.account.bind(None)
            self.account.close()
            self.account = None

    def record(self) -> dict:
        """The structured placement record for reports and /v1/models."""
        if self.budget is None or self.placed is None:
            return {}
        budget, reqs = self.budget, self.requirements
        caches = getattr(self.owner, "cache_sizes", None)
        record = {
            "device": self.device.ordinal,
            "backend": self.device.runtime,
            "device_uuid": self.device.key,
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
            "prompt_chunk": self.plan.configuration.get("batch_size"),
            "passed_over": list(self.passed_over),
        }
        targets = getattr(self.owner, "cache_targets", None)
        if callable(targets) and (target := targets()):
            record["cache_targets"] = dict(target)
        resolved = getattr(self.owner, "resolved_placements", None)
        if callable(resolved):
            record["resolved_placements"] = resolved()
        return record


def managed(plan) -> bool:
    return (plan.runtime_type in ("cuda", "hip") and "device" in plan.configuration
            and getattr(plan.recipe, "supports_resource_limits", False)
            and callable(getattr(plan.recipe, "declare_resources", None)))


def _described(plan):
    """A placement candidate in the words of its settings."""
    config = plan.configuration
    backing = config.get("replay_placements") or {}
    return ", ".join([f"{name} on the {'card' if where == 'device' else where}" for name, where in backing.items()]
                     + ([f"prompt chunks of {config['batch_size']}"] if "batch_size" in config else [])) or "the plan's own placement"


def _passed_over(plan, needed, usable):
    return (f"{_described(plan)}: " + (f"needs at least {-(-needed >> 20)} MiB of GPU memory, {usable >> 20} MiB is usable" if needed
                                       else "needs more RAM or permissions than it has"))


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
    device: object      # the ledger's Gpu, or None for a plan the engine does not manage
    requirements: Requirements | None = None
    host_limit: int = 0
    permissions: tuple[bool, bool] = (False, False)
    candidates: list[tuple[object, Requirements]] = field(default_factory=list)
    passed_over: tuple[str, ...] = ()       # better placements that no limit of this machine allows


def shared_limit(available, own, later) -> int:
    """This instance's byte limit when ``later`` instances still have to be placed on the same GPU.

    ``available`` already excludes the later floors. While everyone's preferred size fits, the limit is all of
    it: an instance settles at what it used and returns the rest. When it does not fit, the bytes above the
    floors are divided in proportion to what each instance still wants, so the first one cannot take them all."""
    surplus = available - own.floor.device
    wants = [max(reqs.preferred.device - reqs.floor.device, 0) for reqs in (own, *later)]
    if not later or surplus <= 0 or sum(wants) <= surplus:
        return available
    return own.floor.device + surplus * wants[0] // sum(wants)


def _remedies(offloading):
    """What a user can change when a model does not fit; the settings of a profile have the names of these flags."""
    more = "Allow RAM offloading with --ram-limit-gib" if not offloading else "Raise --ram-limit-gib or allow --ssd-offload"
    return f"{more}, reduce --ctx-size, or raise --vram-limit-gib if it is set."


class BudgetEngine:
    """``divide_surplus``: the plans are parts of one execution, so parts on one GPU divide what is left above
    their floors. Independent profiles keep their order: an earlier one may take its preferred size first.
    ``natives``: runtime name -> native module, for every runtime the plans use."""

    def __init__(self, natives, *, report=None, host_ledger=None, divide_surplus=False, reserves=None, undeclared=None):
        # What loads of a recipe needed beyond their declarations: the next attempt of the same launch does not read the weights to find out again.
        self.undeclared = {} if undeclared is None else undeclared
        self.divide_surplus = divide_surplus
        self.ledger = MemoryLedger(natives, host_ledger, reserves)
        self.memory: MemoryManager | None = None      # every grant of the last prepare()
        self.report = report or (lambda line: None)

    def _known_short(self, plan, declaration, limits):
        """The bytes that a plan needs, if an earlier load showed that it cannot fit; else 0."""
        learned = self.undeclared.get(plan.recipe_id, 0) - SLACK
        need = (least_need(declaration, limits) or 0) + learned
        return need if learned > 0 and need > limits.available.device else 0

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
            gpu = self.ledger.gpu(plan.runtime_type, config["device"], limits.device_bytes)
            host_offload = host_permission(limits.host_bytes, declaration)
            file_offload = limits.file_offload
            host_limit = self.ledger.host_limit(ram_limit=limits.host_bytes,
                                                host_offload=host_offload, constrained=limits.constrained)
            reserve = getattr(plan.recipe, "request_reserve", None)
            alternatives = getattr(plan.recipe, "memory_candidates", None)
            limits = Limits(Bytes(gpu.capacity, host_limit), host_offload, file_offload)
            candidates, declared, passed_over, short = [], [], [], []
            for candidate in (alternatives(plan) if callable(alternatives) else (plan,)):
                declared.append(declaration if candidate is plan else plan.recipe.declare_resources(candidate))
                reqs = requirements(declared[-1], limits, Bytes(reserve(candidate) if callable(reserve) else 0, 0))
                if reqs is not None and (known := self._known_short(plan, declared[-1], limits)):
                    short.append(known)
                    passed_over.append(_passed_over(candidate, known, gpu.capacity))
                elif reqs is not None:
                    candidates.append((candidate, reqs))
                elif not candidates:
                    passed_over.append(_passed_over(candidate, least_need(declared[-1], limits), gpu.capacity))
            if not candidates:
                least = min(short or filter(None, (least_need(each, limits) for each in declared)), default=0)
                needs = f"needs at least {-(-least >> 20) / 1024:.1f} GiB of GPU memory, " if least else "does not fit: "
                raise CapacityError(f"The model {needs}{gpu.capacity / (1 << 30):.1f} GiB is usable on GPU {gpu}. "
                                    f"{_remedies(host_offload)} ({plan.recipe_id})", needed=least, available=gpu.capacity if least else 0)
            smallest = min((reqs for _, reqs in candidates), key=lambda reqs: reqs.floor.device)
            entries.append(_Entry(gpu, smallest, host_limit, (host_offload, file_offload), candidates, tuple(passed_over)))
        for device in self.ledger.gpus.values():
            floors = [(plan.recipe_id, entry.requirements.floor.device)
                      for plan, entry in zip(plans, entries) if entry.device is device]
            capacity = device.capacity
            if sum(floor for _, floor in floors) > capacity:
                listed = ", ".join(f"{name} {floor >> 20} MiB" for name, floor in floors)
                raise CapacityError(f"GPU {device} cannot hold the served profiles: their smallest placements need "
                                    f"{listed} of device memory, {capacity >> 20} MiB is usable. "
                                    "Raise memory.vram_limit_gib, serve fewer profiles on this GPU, or allow "
                                    "offload with memory.ram_limit_gib or memory.ssd_offload.",
                                    needed=sum(floor for _, floor in floors), available=capacity)
        return entries

    def prepare(self, plans, prepare) -> list[Instance]:
        """Prepare every plan. ``prepare(plan, index, budget)`` builds one recipe; ``budget`` is None
        for plans the engine does not manage."""
        entries = self.entries(plans)
        sycl_budgets = {}
        cuda_gpus = self.ledger.gpus
        for index, plan in enumerate(plans):
            backend = getattr(plan.recipe, "sycl_memory_backend", None)
            if backend is not None:
                native = backend()
                host = self.ledger.host_for_sycl(native.HostLedger)
                sycl_budgets[index] = {
                    "host_ledger": host,
                    "device_ledger": self.ledger.sycl_gpu(plan, native, cuda_gpus.get(plan.configuration["device_uuid"])),
                }
        accounts = self._open_accounts(plans, entries, sycl_budgets, cuda_gpus)
        instances: list[Instance] = []
        with Resources() as built:
            for index, plan in enumerate(plans):
                entry = entries[index]
                if entry.device is None:
                    if index in sycl_budgets:
                        plan = replace(plan, configuration={**plan.configuration, **sycl_budgets[index]})
                    with near_host_memory(plan.configuration.get("device_uuid")):
                        instances.append(Instance(plan, prepare(plan, index, None)))
                else:
                    with near_host_memory(str(entry.device)):
                        instances.append(self._prepare_one(plans, entries, index, accounts[index], prepare))
                built.callback(instances[-1].close)
            built.keep()
        for instance in instances:
            # A staged recipe ran its own engine over its stages; its finer grants stay.
            if getattr(instance.owner, "grants", self) is None:
                instance.owner.grants = self.memory
        return instances

    def reserve(self, name, device, size) -> "Reservation":
        """Give ``size`` bytes of the GPU with UUID ``device`` that were left out of its capacity (``reserves``, or a lower limit) an owner."""
        if device not in self.ledger.gpus:          # a card that only SYCL uses: its engine charges a ledger of its own
            return LedgerReservation(self, name, device, size)
        return Reservation(self, name, device, size)

    def _open_accounts(self, plans, entries, sycl_budgets, cuda_gpus) -> dict:
        """One pool per GPU and one for RAM, with every managed plan's floor granted before any is prepared.

        SYCL stages allocate from one ledger per card, so a card has one SYCL account. On a card that CUDA
        plans also use, their shared ledger bounds the sum and the CUDA accounts already cover the card.

        Every plan is told its account (``device_account``), or None where no account of its own counts its memory."""
        limits = {key: gpu.capacity for key, gpu in self.ledger.gpus.items()}
        shared = set(cuda_gpus)
        cards = {plans[index].configuration["device_uuid"]: budget["device_ledger"]
                 for index, budget in sycl_budgets.items()}
        limits.update({uuid: ledger.limit for uuid, ledger in cards.items() if uuid not in shared})
        host = self.ledger.opened_host
        self.memory = MemoryManager(host.limit if host is not None else 0, limits)
        claims = [Claim(f"{plan.recipe_id}#{index}", "recipe", entry.device.key, entry.requirements.floor.device,
                        entry.requirements.preferred.device)
                  for index, (plan, entry) in enumerate(zip(plans, entries)) if entry.device is not None]
        native = [("sycl", uuid, ledger) for uuid, ledger in cards.items() if uuid not in shared]
        if host is not None:
            native.append(("engine", HOST, host))
        opened = self.memory.reserve(claims + [Claim(owner, "native ledger", pool, ledger.limit)
                                               for owner, pool, ledger in native])
        for account, (_, _, ledger) in zip(opened[len(claims):], native):
            account.bind(lambda ledger=ledger: ledger.used)
        owned = {pool: account for account, (_, pool, _) in zip(opened[len(claims):], native)}
        for index, budget in sycl_budgets.items():
            budget["device_account"] = owned.get(plans[index].configuration["device_uuid"])
        managed_plans = [index for index, entry in enumerate(entries) if entry.device is not None]
        return dict(zip(managed_plans, opened))

    def _prepare_one(self, plans, entries, index, account, prepare) -> Instance:
        plan, entry = plans[index], entries[index]
        device = entry.device
        later = [j for j in range(index + 1, len(plans)) if entries[j].device is device]
        available = account.reserved + account.pool.free      # later instances' floors are already promised
        limit = (shared_limit(available, entry.requirements, [entries[j].requirements for j in later])
                 if self.divide_surplus else available)
        account.grow(limit - account.reserved)
        host_offload, file_offload = entry.permissions
        budget = self.ledger.open(device, limit, entry.host_limit, host_offload=host_offload,
                                  file_offload=file_offload)
        refusal, passed_over = None, list(entry.passed_over)
        for candidate, reqs in entry.candidates:
            if reqs.floor.device > limit:
                passed_over.append(_passed_over(candidate, reqs.floor.device, limit))
                continue
            if refusal and (known := self._known_short(plan, plan.recipe.declare_resources(candidate),
                                                       Limits(Bytes(limit, entry.host_limit), host_offload, file_offload))):
                passed_over.append(_passed_over(candidate, known, limit))
                continue
            configured = replace(candidate, configuration={**candidate.configuration, "memory_budget": budget, "device_account": account})
            budget.begin_preparation()
            try:
                owner = prepare(configured, index, budget)
            except CapacityError as error:
                refusal = error
                self.undeclared[plan.recipe_id] = max(self.undeclared.get(plan.recipe_id, 0), getattr(error, "undeclared", 0))
                passed_over.append(f"{_described(candidate)}: {error}")
                self.report(f"Memory budget | {plan.recipe_id} preparation refused on GPU {device}: {error}")
            else:
                break
            finally:
                budget.end_preparation()
        else:
            raise CapacityError(f"{plan.recipe_id} cannot be placed on GPU {device} "
                                f"within {limit >> 20} MiB: {refusal or 'profile floors exceed available memory'}",
                                *(getattr(refusal, name, 0) for name in ("missing", "needed", "available"))) from refusal
        instance = Instance(configured, owner, device, budget, reqs, getattr(owner, "placement", None), account, tuple(passed_over))
        with Resources() as built:
            built.callback(instance.close)
            self._settle(plan, candidate, instance, limit, bool(later))
            built.keep()
        return instance

    def _settle(self, plan, candidate, instance, limit, shared):
        """Reduce the grant to what the instance uses if others still have to be placed on its GPU, and report it."""
        account, budget, reqs, device, placed = (instance.account, instance.budget, instance.requirements,
                                                 instance.device, instance.placed)
        if candidate is not plan:
            changes = [f"{key} {plan.configuration[key]} → {value}" for key, value in candidate.configuration.items()
                       if key in plan.configuration and value != plan.configuration[key] and not isinstance(value, dict)]
            if changes:
                self.report(f"Memory budget | {plan.recipe_id} selected {', '.join(changes)} on GPU {device}")
        if shared:
            usage = budget.usage()
            budget.device_limit = settled_limit(limit, usage["device"] + usage["overhead"], reqs)
            account.shrink(account.reserved - budget.device_limit)

        def measure():
            usage = budget.usage()
            return usage["device"] + usage["overhead"]

        account.bind(measure)
        if placed is not None:
            for refusal in placed.refused:
                self.report(f"Offload placement | refused: {refusal}")
            for line in describe(placed.plan):
                self.report("Offload placement | " + line)
        self.report(f"Memory budget | {plan.recipe_id} on GPU {device}: device {budget.device_limit >> 20} MiB "
                    f"(floor {reqs.floor.device >> 20} MiB, preferred {reqs.preferred.device >> 20} MiB), "
                    f"host {budget.host_limit >> 20} MiB")


def cache_borrowers(owners, uuids):
    """The caches of prepared models on the card with these UUIDs that can borrow memory, and why others cannot. An execution
    names the physical GPU of each of its caches by UUID, whichever backend runs there."""
    borrowers, limits = [], []
    for owner in owners:
        caches = getattr(getattr(owner, "execution", None), "loan_caches", None)
        for uuid, borrower, reason in caches() if callable(caches) else ():
            if UUID(str(uuid)).hex not in uuids:
                continue
            if borrower is None:
                limits.append(reason)
            else:
                borrowers.append(borrower)
    return borrowers, limits


class Reservation:
    """Memory of one GPU that was set aside for a component beside the plans, as an owner of its own: an account in the GPU's
    pool and a native budget on the GPU's ledger. No other owner's limit changes.

    `close` takes the bytes out again. While native code still holds some of them it raises, they stay charged, and it may
    be called again."""

    def __init__(self, engine, name, device, size):
        self.limit = size
        gpu = engine.ledger.gpus[device]
        self.account = engine.memory.reserve([Claim(name, "reserve", gpu.key, 0, size)])[0]
        with Resources() as parts:
            parts.callback(self.account.close)
            self.budget = engine.ledger.open(gpu, 0, engine.ledger.host().limit)
            self.account.extend(size)
            parts.callback(self.account.extend, -size)
            self.budget.reserve(size)            # owed to the component until it has taken it; not a loan
            parts.keep()
        self.account.bind(lambda: self.used)

    @property
    def used(self):
        usage = self.budget.usage()
        return usage["device"] + usage["overhead"]

    def close(self):
        if self.account.closed:
            return
        with self.account._lock:
            if self.used:
                raise MemoryLimitError(f"{self.account.name} still holds {self.used} bytes")
            self.budget.reserve(-self.limit)
            self.account.extend(-self.limit)
            self.account.bind(None)
            self.account.close()


class LedgerReservation:
    """The same for a card that no native budget covers: ``ledger`` is what the SYCL engine charges, and it refuses what goes over ``limit``."""

    def __init__(self, engine, name, device, size):
        ledger_type = engine.ledger.sycl_ledger_type
        if ledger_type is None:
            raise ValueError(f"{name}: no served recipe uses GPU {device}")
        self.name, self.device, self.limit, self.ledger = name, device, size, ledger_type(size)

    @property
    def used(self):
        return self.ledger.used

    def close(self):
        if self.used:
            raise MemoryLimitError(f"{self.name} still holds {self.used} bytes")


def prepare_standalone(native, plan):
    """For direct recipe use (tools, tests): prepare one profile inside a budget as the server would."""
    engine = BudgetEngine({plan.runtime_type: native}, report=logging.getLogger(__name__).info)
    return engine.prepare([plan], lambda configured, _, budget: configured.recipe.prepare(configured, budget))[0].owner
