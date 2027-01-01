"""From a profile with a layer split to the plans of its stages. Nothing is loaded."""
import logging
from dataclasses import replace
from types import SimpleNamespace
from uuid import UUID

from shifter.recipes.contracts import RecipePlan, requested_context, requested_sequences
from shifter.recipes.drafting import Card, DrafterDeclaration, DrafterNeeds, DraftRequest, check_speculation, common_verification, place_drafter
from shifter.recipes.head import partition_rows
from shifter.recipes.placement import GIB, RESIDENT_CHUNKS, explicit_grants
from shifter.recipes.resolution import resolve_recipe
from shifter.recipes.stages import StagePlacement
from shifter.recipes.types.native_runtime import TRAITS, split_engines_here

from . import rings
from .model import UPLOAD_CHUNK, SplitSettings
from .speculation import BACKENDS, draft_ms, verifier

MIN_STAGE_PREFILL = 33      # the first row count of the bulk kernels
SUPPLIED_ROWS = 32          # the widest window any stage declares: before the split is known, plan for it

logger = logging.getLogger(__name__)


def draft_request(model, profile, config):
    """What the profile asks of a drafter; where it runs (device, backend) is the split's own matter."""
    settings = {k: v for k, v in profile.get("speculative", {}).items() if k not in ("device", "backend")}
    if model.drafting is not None:
        return model.drafting.resolve({**profile, "speculative": settings}, config)
    if settings.get("method") not in (None, "auto", "none") or profile.get("scheduling", {}).get("prompt_lookup"):
        raise ValueError("this model has no speculative decoding on a layer split")
    return DraftRequest(requested=settings.get("method") == "none")


def declare(model, request, overrides, layers):
    if request.method == "none":        # prompt lookup alone: copies of earlier text, which the scheduler proposes
        return DrafterDeclaration("lookup", DrafterNeeds(), dict.fromkeys(BACKENDS))
    return model.drafting.declare(request, overrides, layers)


def split_settings(model, context):
    """Slots, context and the drafter of the profile, as a split resolves them."""
    profile, config = context.profile, context.artifact.metadata["config"]
    scheduling = profile.get("scheduling", {})
    request = draft_request(model, profile, config)
    declaration = declare(model, request, dict(profile.get("dev_overrides", {})), model.geometry(config).layers) if request.method != "none" else None
    return SplitSettings(requested_sequences(profile), requested_context(profile), declaration,
                         SUPPLIED_ROWS if scheduling.get("prompt_lookup") else 0)


def layer_demand(model, context):
    settings = split_settings(model, context)
    planes, demand = model.layer_sizes(context, settings)
    profile = {**context.profile, "context_size": settings.context}
    scheduling = {**profile.get("scheduling", {}), "max_sequences": settings.slots}
    engines = [engine for engine in split_engines_here(context.profile) if engine in model.recipes]

    def declared(scheduling, resident):
        needs = {}
        for engine in engines:
            # Bounded pools are what a tight split ends with; the pool's own size plays no part in what the card holds.
            def needed(drafts):
                stage = stage_profile(model, profile, engine, range(len(planes)), None, scheduling, 0, 0, resident=resident, drafts=drafts,
                                      window=settings.declaration.needs.max_window if settings.declaration else None, supplied=settings.supplied)
                return model.recipes[engine].stage_needs(replace(context, profile=stage), planes)
            needs[engine] = plain = needed(False)
            if settings.declaration is not None and settings.declaration.beside_layer is not None:
                with_drafts = needed(True)
                needs[engine] = replace(plain, drafts=max(0, with_drafts.workspace + with_drafts.staging + with_drafts.state[-1]
                                                          - plain.workspace - plain.staging - plain.state[-1]))
        return demand.declared(needs)
    whole = declared(scheduling, False)
    if profile.get("memory", {}).get("backing", {}).get("experts", "auto") not in ("auto", "device"):
        return whole
    # With every expert in VRAM. An automatic prompt chunk may be narrower for that, as on one card.
    chunks = [(0, scheduling)]
    if scheduling.get("prefill_chunk_size", scheduling.get("max_batch_tokens", "auto")) == "auto":
        chunks += [(chunk, {**scheduling, "prefill_chunk_size": chunk}) for chunk in RESIDENT_CHUNKS if chunk >= profile.get("least_prompt_chunk", 0)]
    return replace(whole, resident=tuple((chunk, declared(each, True)) for chunk, each in chunks))


def head_partition(setting, backends, stops, vocab):
    """The CUDA cut row and per-stage row counts; a scalar is the legacy cut."""
    if type(setting) is int:
        return setting, None
    counts = partition_rows(setting, stops, vocab)
    cut = vocab - counts[backends.index("cuda")] if "cuda" in backends else counts[-1]
    return cut, counts


def missing_features(profile, experts):
    """What the profile asks of a layer split that the shared bridge does not carry yet, in the user's terms."""
    memory, topology = profile.get("memory", {}), profile["layer_split"]
    asked = {
        "experts read from a file while serving (backing.experts: file, ssd_offload)":
            experts == "file" or bool(memory.get("ssd_offload")),
        "token inputs in VRAM (backing.engram: device)": memory.get("backing", {}).get("engram") == "device",
        "experts computed on the CPU (cpu_experts)": bool(memory.get("cpu_experts")),
        "layer_split.retain_wide_expert_staging": bool(topology.get("retain_wide_expert_staging")),
        "conversations kept for their next turn (prefix_cache_mib, recurrent_checkpoints)":
            bool(memory.get("prefix_cache_mib")) or bool(profile.get("recurrent_checkpoints", {}).get("boundaries")),
    }
    return [name for name, wanted in asked.items() if wanted]


def resolve_speculation(model, geometry, context, request, profile, devices, backends, stops, capacity, limits=None, resident=False):
    """Place the drafter and check every stage's part in it. The drafter's card does not depend on who verifies.
    ``limits`` are the stages' memory limits in GiB; the drafter's memory comes out of its card's."""
    overrides = dict(profile.get("dev_overrides", {}))
    settings = profile.get("speculative", {})        # where the drafter goes; `request` is what it does
    declaration = declare(model, request, overrides, stops[-1])
    stages = [SimpleNamespace(first_layer=first, stop_layer=stop) for first, stop in zip([0, *stops], stops)]
    able = [verifier(model.drafting, backend, (stage.stop_layer - stage.first_layer) / stops[-1], resident, stage.stop_layer == stops[-1])
            for backend, stage in zip(backends, stages)]
    # Such a stage is built for the drafter's own windows; rows supplied from elsewhere keep the limits above.
    drafted = [replace(each, window=max(each.window, declaration.needs.max_window)) if TRAITS[backend].built_windows else each
               for backend, each in zip(backends, able)]
    check_speculation(declaration, stages, drafted, capacity,
                      lambda index, layers: rings.unsupported(declaration.needs.features, layers, geometry.hidden))
    cards = [Card(device.hex, backend) for device, backend in zip(devices, backends)]
    requested = settings.get("device", "auto")
    if requested != "auto":
        requested = UUID(str(requested)).hex
        if requested not in {card.device for card in cards}:            # a card that runs no layer: the profile names its engine
            if settings.get("backend") not in BACKENDS:
                raise ValueError("speculative.device names a card without target layers: "
                                 "set speculative.backend to cuda, hip or sycl")
            cards.append(Card(requested, settings["backend"]))
    size = model.drafting.drafter_bytes(declaration, context.artifact.path, capacity)

    def short_of_room(card):
        limit = min((limit for device, limit in zip(devices, limits or ()) if device.hex == card.device), default=None)
        if limit is not None and limit * GIB - size < GIB:
            return f"it needs {size / GIB:.1f} GiB of that card's limit of {limit} GiB, and at least 1 GiB must stay for its layers"

    card = place_drafter(declaration, stages, cards, requested, short_of_room)
    external, saved = None, draft_ms(model.drafting, declaration, card)
    # What a round of drafts costs over all stages, for the drafter's window policy; () where a stage has no measurement.
    round_ms = tuple(ms + saved for ms in common_verification(able).costs(declaration.needs.max_window))
    if profile.get("scheduling", {}).get("prompt_lookup"):      # copies of earlier text, as wide as every stage takes
        external = common_verification(able, saved)
        if not external.greedy_rows:
            raise ValueError("scheduling.prompt_lookup needs stages that share a verification width")
    return {"declaration": declaration, "card": card, "rows": getattr(request, "rows", 0), "bytes": size, "verifiers": able, "external": external, "round_ms": round_ms,
            "supplied": external.greedy_rows[-1] if external else 0, "resident": resident}


def stage_profile(model, profile, backend, layers, device_uuid, scheduling, vram_gib, ram_gib, *, resident, pool=None, window=None, drafts=False, supplied=0):
    """The profile of one stage: a model of its own that holds ``layers``. ``pool``: MiB of its bounded expert pool. ``window``: the rows
    that a round of drafts verifies, if there are rounds; ``drafts``: this stage proposes them itself."""
    memory, backing = profile.get("memory", {}), profile.get("memory", {}).get("backing", {})
    overrides = {**profile.get("dev_overrides", {}), "owned_layers": list(layers)}
    child = {**profile, "recipe": model.recipes[backend].id, "device_uuid": device_uuid, "scheduling": scheduling,
             "speculative": {"method": "none"}, "dev_overrides": overrides,
             "memory": {"vram_limit_gib": vram_gib, "ram_limit_gib": ram_gib, "backing": {"experts": "slots", **model.backing}}}
    child.pop("layer_split", None)
    if resident:
        child["memory"]["backing"].update(experts="device", kv="device")
    else:
        child["memory"].update(expert_store="blocks" if pool is None else "partial", cpu_experts=TRAITS[backend].cpu_experts and pool is None)
    if "kv" in backing:
        child["memory"]["backing"]["kv"] = backing["kv"]
    if pool is not None:
        child["memory"]["expert_ram_mib"] = pool
    if TRAITS[backend].budgeted:
        overrides.setdefault("vram_headroom_mib", 384)
        if pool is not None:
            overrides["expert_ram_mib"] = pool
        if "arbitration" in memory:                 # the other engines get their arbiter when they are connected
            child["memory"]["arbitration"] = memory["arbitration"]
        if window is not None:
            # What the stage has to be ready to verify, whoever proposes it: the rows of a round's window, and of a copy of earlier text.
            child["verification"] = {"rows": window, "supplied": supplied}
            if drafts:
                child["speculative"] = {k: v for k, v in profile.get("speculative", {}).items() if k not in ("device", "backend")}
        child["cuda_graphs"] = (window is not None or resident) and profile.get("cuda_graphs", True)
    return child


def resolve_split(recipe, context):
    model, profile = recipe.model, context.profile
    topology = profile["layer_split"]
    entries = topology["stages"]
    config = context.artifact.metadata["config"]
    geometry = model.geometry(config)
    memory = profile.get("memory", {})
    scheduling = profile.get("scheduling", {})
    capacity = requested_sequences(profile)
    backing = memory.get("backing", {})
    experts = backing.get("experts", "auto")
    missing = missing_features(profile, experts)
    if missing:
        raise ValueError("a layer split does not support this yet: " + "; ".join(missing))
    resident = experts == "device"
    request = draft_request(model, profile, config)
    speculative = bool(request) or bool(scheduling.get("prompt_lookup"))            # or copies of earlier text alone
    host_grant_total = memory.get("ram_limit_gib", 0)
    pools = [entry.get("expert_ram_mib") for entry in entries]
    partial = any(pool is not None for pool in pools)
    if (profile.get("device_uuid") is not None
            or memory.keys() - {"ram_limit_gib", "cpu_experts", "ssd_offload", "backing", "arbitration"}
            or backing.keys() - {"experts", "engram", "kv"}
            or backing.get("kv", "auto") not in ("auto", "device", "ram") or backing.get("engram", "file") != "file"
            or experts not in ("auto", "ram", "device")
            or type(capacity) is not int or not 1 <= capacity <= 32
            or type(host_grant_total) is not int or host_grant_total < len(entries)):
        raise ValueError("a layer split needs memory.ram_limit_gib of at least 1 GiB per stage, compatible backing "
                         "settings, up to 32 sequences, and its devices named by its stages")
    backends = tuple(entry["backend"] for entry in entries)
    if len(entries) < 2 or any(backend not in model.recipes for backend in backends):
        raise ValueError("a layer split needs at least two stages, each with a backend: " + ", ".join(model.recipes))
    device_caps = [entry["vram_limit_gib"] for entry in entries]
    devices = [UUID(entry["device_uuid"]) for entry in entries]
    stops = [entry["stop_layer"] for entry in entries]
    cut, stop = stops[0], stops[-1]
    vocab = geometry.vocabulary
    head_setting = topology.get("head_ratios") or topology.get("head_rows") or {"rows": [0] * (len(entries) - 1) + [vocab]}
    head_rows, head_counts = head_partition(head_setting, backends, stops, vocab)
    first_cut = geometry.first_layers
    if 0 < cut < first_cut:
        raise ValueError(f"the first stage must hold at least the first {first_cut} layers: {geometry.first_reason}; its stop_layer is {cut}")
    # A card may own several stages, but it has one backend.
    if (len(set(zip(devices, backends))) != len(set(devices)) or any(a >= b for a, b in zip(stops, stops[1:]))
            or stop != geometry.layers or not first_cut <= cut < stop or cut == 0
            or (head_counts is None and not 0 < head_rows < vocab) or head_rows % 16 or (vocab - head_rows) % 16):
        raise ValueError("invalid layer coverage, device assignment or vocabulary split")

    if partial and (resident or any(type(pool) is not int or pool <= 256 for pool in pools)):
        raise ValueError("strict partial placement needs bounded expert RAM pools on every stage")
    other_host = 3      # GiB per stage beside its expert pool
    own_grants = [entry.get("ram_limit_gib") for entry in entries]
    if any(own_grants) and (not all(own_grants) or sum(own_grants) > host_grant_total or partial and any(
            grant < (pool + 1023) // 1024 + 1 for grant, pool in zip(own_grants, pools))):
        raise ValueError("ram_limit_gib of the stages must be given for all of them, stay within memory.ram_limit_gib "
                         "and leave each at least 1 GiB beside its expert pool")
    if partial and not any(own_grants):
        spare = host_grant_total - sum((pool + 1023) // 1024 for pool in pools)
        other_host = min(other_host, spare // len(entries))
        if other_host < 1:
            raise ValueError(f"the bounded expert RAM pools leave {spare} GiB of the {host_grant_total} GiB grant "
                             f"for the other host memory of {len(entries)} stages")

    requested = scheduling.get("prefill_chunk_size", scheduling.get("max_batch_tokens", "auto"))
    explicit_width = topology.get("prefill_stage_tokens")
    stage_width = explicit_width
    if stage_width is not None and (not isinstance(requested, int) or stage_width > requested):
        raise ValueError("layer_split.prefill_stage_tokens needs a prefill chunk of at least that width")
    speculation, reserves = None, {}
    if request and not request.requested and (not resident or explicit_width is not None):
        logger.info("Ordinary decoding: drafts are chosen automatically only with every expert in VRAM and no fixed prefill width per stage")
        request, speculative = DraftRequest(), bool(scheduling.get("prompt_lookup"))
    if request:
        model.drafting.check(request, backends)
    if speculative:
        try:
            speculation = resolve_speculation(model, geometry, context, request, profile, devices, backends, stops, capacity, device_caps, resident)
        except ValueError as error:
            if request.requested or scheduling.get("prompt_lookup"):
                raise
            logger.info("Ordinary decoding: these stages cannot take the automatic drafts: %s", error)
            request, speculative = DraftRequest(), False
        if speculation["bytes"] and speculation["card"].device in {device.hex for device in devices}:
            reserves[speculation["card"].device] = speculation["bytes"]         # the drafter's memory comes out of this card's limit
    packed = capacity > 1 or speculative
    if packed and explicit_width is not None:
        raise ValueError("layer_split.prefill_stage_tokens applies to a single active sequence without speculation")
    if stage_width is None and not packed and isinstance(requested, int) and 2 * UPLOAD_CHUNK <= requested <= 8192:
        stage_width = (UPLOAD_CHUNK if model.stage_tokens is None else
                       model.stage_tokens(requested, profile.get("context_size"), device_caps, partial))
    wavefront = stage_width is not None and stage_width < requested
    edge_width = topology.get("prefill_stage_edge_tokens")
    if edge_width is not None and (explicit_width is None or edge_width >= explicit_width or edge_width < 2 * MIN_STAGE_PREFILL - 1):
        raise ValueError("layer_split.prefill_stage_edge_tokens needs a wider layer_split.prefill_stage_tokens "
                         "on a single-sequence layer split")
    wavefront = wavefront or edge_width is not None     # the staging pipeline also carries equal-width batches
    if wavefront and stage_width < 2 * MIN_STAGE_PREFILL - 1:
        raise ValueError("layer_split.prefill_stage_tokens must leave room to rebalance the final prefill chunk")
    stage_scheduling = {**scheduling, "max_sequences": capacity}
    if wavefront:
        stage_scheduling["prefill_chunk_size"] = stage_width
    host_grants = own_grants if any(own_grants) else explicit_grants(
        entries, stops, host_grant_total, pools if partial else None, resident, other_host,
        (lambda: recipe.layer_sizes(context)) if backing.get("kv") == "ram" else None)
    plans = []
    placements = []
    for entry, first, uuid, backend, cap, host_grant in zip(entries, [0] + stops[:-1], devices, backends, device_caps, host_grants):
        last = entry["stop_layer"]
        pool = entry.get("expert_ram_mib")
        own = speculative and last == stop and speculation["declaration"].beside_layer is not None
        child = stage_profile(model, profile, backend, range(first, last), str(uuid), stage_scheduling, cap, host_grant, resident=resident, pool=pool,
                              window=speculation["declaration"].needs.max_window if speculative else None, drafts=own,
                              supplied=speculation["supplied"] if speculative else 0)
        if not resident and pool is None and not child["memory"]["cpu_experts"]:
            logger.info("The %s stage of layers %d-%d copies experts that are not on its card over the bus; its engine does not compute them on the CPU in a split",
                        backend, first, last - 1)
        try:            # the profile's formats and arithmetic hold for every stage, or the split is refused here
            child_plan = resolve_recipe(replace(context, profile=child), [model.recipes[backend]])
        except ValueError as error:
            raise ValueError(f"the {backend} stage of layers {first}-{last - 1}: {error}") from error
        if 0 < context.prefill_limit < child_plan.configuration["batch_size"]:        # on every engine, whatever it would narrow by itself
            child_plan = replace(child_plan, configuration={**child_plan.configuration, "batch_size": context.prefill_limit})
        if backend == "sycl":
            child_plan = replace(child_plan, configuration={**child_plan.configuration,
                                                            "stage_first": first,
                                                            "stage_stop": last if last < stop else None})
        if speculative and not TRAITS[backend].budgeted and last == stop and speculation["declaration"].beside_layer is not None:
            child_plan = replace(child_plan, configuration={
                **child_plan.configuration,
                "draft_block_bytes": model.drafting.block_bytes(config, child_plan.configuration["context_size"], capacity)})
        plans.append(child_plan)
        placements.append(StagePlacement(backend, uuid.hex, first, last, cap * GIB, host_grant * GIB))
    physical_batch = min(p.configuration["batch_size"] for p in plans)
    if explicit_width is not None and physical_batch != explicit_width:
        raise ValueError("the layer stages cannot use the requested physical prefill width")
    return RecipePlan(recipe.id, recipe.runtime_type, recipe.architecture, context.artifact.modes,
                      {"model": model, "head_rows": head_rows, "head_counts": head_counts, "vocabulary": vocab,
                       "stages": tuple(placements), "stage_plans": tuple(plans),
                       "capacity": capacity, "speculation": speculation,
                       "speculation_choice": request.record(),
                       "partial": partial, "resident_experts": resident, "device_reserves": reserves,
                       "layer_experts": lambda: recipe.layer_sizes(context).experts,          # reads the file: for the record alone
                       # Each choice with who made it: the profile ("requested") or the engine ("automatic").
                       "precision": [{"backend": stage.backend, "device_uuid": stage.device_uuid,
                                      "layers": [stage.first_layer, stage.stop_layer - 1], **child.configuration["precision"]}
                                     for stage, child in zip(placements, plans)],
                       "row_elements": geometry.row_elements,
                       "context_size": min(p.configuration["context_size"] for p in plans),
                       "batch_size": requested if wavefront else physical_batch,
                       "prefill_width": physical_batch,
                       "prefill_edge_width": edge_width,
                       "profile": profile},
                      {"topology": "layer-split"}, recipe)
