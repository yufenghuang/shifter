"""Load the stages of a resolved layer split and connect them."""
import logging
from dataclasses import replace

from shifter.recipes.placement import GIB
from shifter.recipes.prepared import prepare_execution
from shifter.recipes.stages import PackedStagedExecution, StagedExecution
from shifter.recipes.types.memory.cache_arbitration import adapt_rounds
from shifter.recipes.types.memory.offload import configure_cuda_residency, offload_parameters
from shifter.recipes.types.native_runtime import NATIVE, TRAITS, VENDORS, device_uuids, native_module
from shifter.runtime.cleanup import Resources
from shifter.runtime.devices import discover

from .kernels import generic_bridge
from .resolve import MIN_STAGE_PREFILL
from .speculation import SpeculativeStages
from .stages import NativeStage, SyclStage

logger = logging.getLogger(__name__)


def prepare_split(plan):
    engines = []
    prepared = _prepare_split(plan, engines)
    prepared.grants = engines[0].memory
    return prepared


def _prepare_split(plan, engines):
    from shifter.installation.native_components import activate_cuda_backend
    from shifter.runtime.budgets import BudgetEngine

    config = plan.configuration
    children = list(config["stage_plans"])
    backends = [stage.backend for stage in config["stages"]]
    cuda = set()
    for index, stage in enumerate(config["stages"]):
        if stage.backend not in NATIVE:
            continue
        available = device_uuids(stage.backend)
        if stage.device_uuid not in available:
            raise ValueError(f"the {stage.backend} stage names GPU {stage.device_uuid}, and {stage.backend} has "
                             + (", ".join(map(str, available)) or "no GPU"))
        ordinal = available.index(stage.device_uuid)
        if stage.backend == "cuda":
            cuda.add(ordinal)
        children[index] = replace(children[index], configuration={**children[index].configuration, "device": ordinal})
    if cuda:
        activate_cuda_backend(sorted(cuda))
    natives = {backend: native_module(backend) for backend in sorted(set(backends) & set(NATIVE))}
    host_ledger = config.get("host_ledger")
    if host_ledger is None:
        ledger = BudgetEngine(natives).ledger
        host_ledger = (ledger.host() if natives else
                       ledger.host_for_sycl(children[0].recipe.sycl_memory_backend().HostLedger))
    granted = sum(stage.host_bytes for stage in config["stages"])
    if host_ledger.limit < granted:
        logger.warning("memory.ram_limit_gib grants %.1f GiB, but the machine has %.1f GiB of RAM for models: loading fails "
                       "if the stages need more than that", granted / GIB, host_ledger.limit / GIB)
    host_ledger = host_ledger.subgrant(granted)
    # The native stages of a split share one prepared store, whose type their modules share. An Intel stage fills its own.
    expert_store = None if config["resident_experts"] or not natives else next(iter(natives.values())).PreparedExpertStore(host_ledger)
    expert_store_placements = []
    stage_plans = []
    for index, (stage, child) in enumerate(zip(config["stages"], children)):
        if expert_store is None or stage.backend == "sycl":
            stage_plans.append(child)
            continue
        grant = stage.host_bytes
        if config["partial"]:
            grant = config["profile"]["layer_split"]["stages"][index]["expert_ram_mib"] << 20
        view = expert_store.add_view(stage.first_layer, stage.stop_layer,
                                     not config["partial"], grant)
        expert_store_placements.append(stage)
        stage_plans.append(replace(child, configuration={**child.configuration, "expert_store_view": view}))
    with Resources() as stack:
        engines.append(BudgetEngine(natives, report=logger.debug, host_ledger=host_ledger, divide_surplus=True,
                                    reserves=config.get("device_reserves")))
        instances = engines[0].prepare(
            stage_plans,
            lambda p, _index, budget: p.recipe.prepare(p, budget) if budget is not None else p.recipe.prepare(p))
        for instance in instances:
            stack.callback(instance.close)
        physical_width = min(instance.plan.configuration["batch_size"] for instance in instances)
        explicit_width = config["profile"]["layer_split"].get("prefill_stage_tokens")
        if explicit_width is not None and physical_width != explicit_width:
            raise ValueError("the device budgets cannot fit the requested physical prefill width")
        planned_width = min(plan.configuration["batch_size"] for plan in stage_plans)
        if physical_width < planned_width:
            logger.warning("Prompts run %d tokens at a time instead of %d: one GPU is short of memory.\nLong prompts take longer.",
                           physical_width, planned_width)
        execution = _connect(config, instances, physical_width, stack, host_ledger, expert_store, expert_store_placements,
                             engines[0])
        unused = getattr(execution.bridge, "head_placement", lambda _: {})(isinstance(execution, PackedStagedExecution)).get("unused")
        if unused:
            logger.warning("The requested LM head split is not in use: the last GPU scores the whole vocabulary.\nReason: %s", unused)
        prepared = prepare_execution(execution, plan.modes)
        execution.device_addresses = _addresses()
        prepared.placement_record = lambda: _stage_records(config, instances)
        stack.keep()
    return prepared


def _addresses():
    """GPU identity -> PCI address, for reports."""
    try:
        return {uuid: device.pci for device in discover() for uuid in device.uuids}
    except (OSError, RuntimeError, ValueError):
        return {}


def _stage_records(config, instances):
    """What each stage holds on its card, and why no more of it."""
    sizes, rows = config["layer_experts"](), []
    for stage, instance in zip(config["stages"], instances, strict=True):
        record, experts = instance.record(), sum(sizes[stage.first_layer:stage.stop_layer])
        weights = getattr(instance.owner, "weights", None)
        held = sum(record.get("caches", {}).values()) if record or weights is None else weights.statistics().get("expert_cache_device_bytes", 0)
        on_card = experts if config["resident_experts"] else min(experts, held)
        rows.append({"layers": [stage.first_layer, stage.stop_layer - 1], "backend": stage.backend, "device_uuid": stage.device_uuid,
                     "expert_bytes": {"on_card": on_card, "elsewhere": experts - on_card},
                     "prompt_chunk": instance.plan.configuration["batch_size"], "device_limit": stage.device_bytes,
                     "device_used": record.get("usage", {}).get("device_used"), "passed_over": record.get("passed_over", [])})
    return rows


def _connect(config, instances, width, stack, host_ledger, expert_store, expert_store_placements, engine):
    """Attach the prepared stages to the shared bridge. ``stack`` owns everything until the execution exists."""
    model, resident, partial = config["model"], config["resident_experts"], config["partial"]
    stages = []
    for placement, instance in zip(config["stages"], instances, strict=True):
        backend, native = placement.backend, placement.backend in NATIVE
        stage = (NativeStage(placement, instance.owner, model.set_media) if native else
                 SyclStage(placement, instance.owner, width))
        stage.final, stage.head_tensor = placement is config["stages"][-1], model.head
        p = stage.program
        if resident and (p.experts_tiered if native else p.weights.cpu_expert_layers):
            raise RuntimeError("resident placement requires device expert weights on every stage")
        if native:
            if not resident:
                vendor = VENDORS[backend]
                configure_cuda_residency(p, offload_parameters(vendor, config["profile"]), False, graph=True, vendor=vendor)
                # With a full RAM copy, the decode of one sequence needs little staging room.
                p._set_compact_layer_decode(not partial and config["capacity"] == 1, False)
            stage.attach(width, config["row_elements"], stage.final, stack)
        stages.append(stage)
    speculation = config["speculation"]
    if speculation:
        stages[-1].speculative = True
        for stage in stages:
            stage.external_drafts = stage is not stages[-1] or speculation["declaration"].beside_layer is None
    for stage in stages:
        backend = stage.placement.backend
        if partial and not TRAITS[backend].pools_at_load:
            stage.prepare_partial()
        elif not partial and not resident and not TRAITS[backend].budgeted:
            p = stage.program                   # keep room for a wide prompt before the expert cache takes the rest
            stage.reserve_decode_cache(p.PARTIAL_WORKSPACE_BYTES)
        if not TRAITS[backend].budgeted and config["profile"].get("memory", {}).get("arbitration") == "shared":
            stage.arbitrate(adapt_rounds(config["profile"]), model.cache_regions)
    bridge = generic_bridge(config, stages, config["row_elements"], width, host_ledger, stack)
    formats = [stage.diagnostics.capabilities("default")["kv_cache_dtype"] for stage in stages]
    options = dict(context_size=config["context_size"], batch_size=config["batch_size"], prefill_width=width,
                   edge_width=config["prefill_edge_width"], vocabulary=config["vocabulary"],
                   # A bulk pass streams experts from RAM, which costs more than a few single steps.
                   min_prefill=2 if config["resident_experts"] else MIN_STAGE_PREFILL,
                   close=stack.close, expert_store=expert_store,
                   expert_store_placements=expert_store_placements,
                   # What the stages keep: one format, or that of each in order.
                   kv_cache_dtype=formats[0] if len(set(formats)) == 1 else ", ".join(formats))
    if speculation:
        last = config["stage_plans"][-1].configuration
        bound = {**speculation, "engine": engine, "model": last["artifact_path"], "drafting": model.drafting}
        return SpeculativeStages(stages, bridge, instances[0].owner.processor, capacity=config["capacity"],
                                 speculation=bound, adaptive=last.get("adaptive_depth", False) and not stages[-1].external_drafts,
                                 account=host_ledger, **options)
    if config["capacity"] == 1:
        return StagedExecution(stages, bridge, instances[0].owner.processor, **options)
    execution = PackedStagedExecution(stages, bridge, instances[0].owner.processor, capacity=config["capacity"], **options)
    if TRAITS[config["stages"][-1].backend].device_sampling:
        from shifter.processing.cuda.stage_sampling import StageSampler

        budget = stages[-1].program._allocation_budget
        execution.create_sampler = lambda policy: StageSampler(policy, False, budget, config["stages"][-1].backend)
    return execution
