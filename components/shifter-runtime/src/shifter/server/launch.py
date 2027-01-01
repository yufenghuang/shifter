from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
import logging
import re
from pathlib import Path
from uuid import UUID

from shifter.configuration import validate_generation_defaults
from shifter.processing.generation import DEFAULTS
from shifter.recipes.card import NoCard, cards, choose_card, selector
from shifter.recipes.companions import AutomaticChoice, check_replay, resolve_companions, support_for
from shifter.recipes.contracts import RecipeContext
from shifter.recipes.execution_report import lines as execution_lines
from shifter.recipes.kernel_report import warnings as kernel_warnings
from shifter.recipes.placement import NoRoom
from shifter.recipes.resolution import builtin_recipes, resolve_recipe
from shifter.recipes.types.memory.planner import CapacityError
from shifter.runtime import InferenceService, ModelDeployment
from shifter.runtime.devices import device_uuid, discover
from shifter.weights import inspect_artifact
from shifter.weights.companions import PROJECTOR

from .summary import facts, offload_notice


logger = logging.getLogger(__name__)


def _log_serving_settings(profile, plan, deployment, scheduler):
    """Warn where the engine serves with something else than it was asked for; the rest is for the debug log."""
    config = plan.configuration
    execution = deployment.execution
    caps = execution.capabilities()
    schedule = scheduler.serving_settings(execution)
    speculation = execution.speculation()
    depth = speculation.depth if speculation is not None else 0
    kv = caps.get("kv_cache_dtype")
    graphs = caps.get("cuda_graphs")
    sampler = caps.get("sampling_backend")
    context = deployment.context_size
    comparisons = (
        ("context size", config.get("context_size"), context),
        ("request slots", config.get("capacity"), schedule["slots"]),
        ("batch token budget", profile.scheduling.get("max_batch_tokens", config.get("batch_size")),
         schedule["batch_tokens"]),
        ("prefill chunk size", profile.scheduling.get("prefill_chunk_size"), schedule["prefill_chunk"]),
        ("KV cache dtype", config.get("kv_dtype"), kv),
        ("MTP depth", config.get("mtp_depth"), depth),
        ("CUDA graphs", config.get("cuda_graphs"), graphs),
        ("sampling backend", config.get("sampling_backend"), sampler),
    )
    for name, expected, effective in comparisons:
        if expected not in (None, "auto") and effective is not None and expected != effective:
            asked = name not in ("batch token budget", "prefill chunk size") or profile.scheduling.keys() & {"max_batch_tokens", "prefill_chunk_size"}
            logger.log(logging.WARNING if asked else logging.DEBUG, "Model %s %s resolved to %s but serving uses %s",      # a tighter plan has smaller chunks
                       deployment.physical_model, name, expected, effective)

    kv_label = {
        "int8": "INT8 (Q/K/V Hadamard)",
        "int8-protected": "INT8 (Q/K/V Hadamard, query protection)",
    }.get(kv, (kv or "unknown").upper())
    fields = [f"Context {context:,}", f"Slots {schedule['slots']}", f"KV {kv_label}"]
    block_drafter = config.get("dflash2")       # the CUDA recipe keeps the drafter's own settings here
    record = getattr(execution, "drafter_record", dict)()       # of the bound drafter
    if depth and (block_drafter or getattr(speculation, "method", None) == "dflash2"):
        depth = block_drafter["depth"] if block_drafter else depth
        file = config.get("companions", {}).get("files", {}).get("drafter", {})
        named = " ".join(filter(None, (file.get("family"), file.get("quant"))))
        fields.append(f"DFlash2 (up to {depth} draft tokens{f'; {named}' if named else ''}{f', {file["name"]}' if file.get('name') else ''})")
    elif depth and "head" in record:
        fields.append(f"MTP{depth} ({record['head']}; {'requested' if profile.speculative.get('mtp_draft_head') not in (None, 'auto') else 'automatic'})")
    elif depth:
        head = config.get("mtp_proposal_format") or "LM head"
        pinned = profile.speculative.get("mtp_draft_head") not in (None, "auto")
        gguf_head = config.get("gguf_mtp_proposal_format")
        source = "launch override" if pinned else "GGUF" if gguf_head else "recipe default"
        if pinned and gguf_head and gguf_head != head:
            source += f"; GGUF default {gguf_head}"
        arithmetic = config.get("mtp_draft_arithmetic")
        if arithmetic:
            head += f", {arithmetic.upper()}"
        fields.append(f"MTP{depth} ({head}; {source})")
    else:
        fields.append("Speculation off")
    if graphs is not None:
        fields.append(f"CUDA graphs {'on' if graphs else 'off'}")
    if sampler:
        fields.append(f"Sampler {sampler}")
    if (shi := config.get("shi_execution")) and shi != "artifact":
        fields.append(f"SHI execution {shi} (launch override)")
    public = ascii(deployment.id)[1:-1]
    logger.debug("%s", f"Serving {public} | " + " | ".join(fields))
    if chosen := config.get("companions", {}).get("automatic"):
        what = [name for name, key in (("speculation", "method"), ("context", "context_size")) if key in chosen]
        logger.debug("%s", f"  Chosen automatically: {' and '.join(what)}" + "".join(f" | not {each['plan']}: {each['why']}" for each in chosen["refused"]))

    budget = schedule["batch_tokens"]
    chunk = schedule["prefill_chunk"]
    if not schedule["chunked_prefill"]:
        chunk_label = "disabled"
    elif chunk is not None:
        chunk_label = f"{chunk:,} tokens"
    else:
        chunk_label = f"auto ({budget:,} alone, {schedule['mixed_prefill_chunk']:,} with decode ready)"
    cache = "persistent" if config.get("prepared_cache") else "temporary"
    logger.debug("%s", f"  Batch budget {budget:,} tokens | Prefill chunks {chunk_label} | Prepared weights {cache}")
    precision = config.get("precision") or ()
    for stage in [precision] if isinstance(precision, dict) else precision:
        chosen = [f"{label} {stage[name][0]}{' (requested)' if stage[name][1] == 'requested' else ''}" for name, label in (
            ("prefill", "prompts"), ("decode", "decoding"), ("kv", "KV"), ("indexer", "attention index"))]
        where = f"{stage['backend']} layers {stage['layers'][0]}-{stage['layers'][1]}: " if "layers" in stage else ""
        logger.debug("%s", f"  Precision {where}{', '.join(chosen)}")
    defaults = {**DEFAULTS, **deployment.defaults}
    generation = [
        f"{key}={defaults[key]}" for key in (
            "temperature", "top_k", "top_p", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty",
        )
    ]
    generation.extend((f"max_tokens={defaults.get('max_tokens', 'remaining context')}",
                       f"stream={defaults.get('stream', False)}"))
    if defaults["seed"] is not None:
        generation.append(f"seed={defaults['seed']}")
    if defaults["ignore_eos"]:
        generation.append("ignore_eos=True")
    if defaults["stop"] or defaults["stop_token_ids"]:
        stops = defaults["stop"]
        text_stops = 1 if isinstance(stops, str) else len(stops)
        generation.append(f"stop rules={text_stops} text, "
                          f"{len(defaults['stop_token_ids'])} token")
    if deployment.locks:
        generation.append("locked=" + ", ".join(sorted(deployment.locks)))
    logger.debug("%s", "  Generation defaults " + " | ".join(generation))


def _safe_name(value):
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")
    if not value:
        raise ValueError("model has no usable serving name")
    return value


def _resolve_launches(profiles, startup=None, smaller=None, selections=None):
    """``selections``: index -> the `AutomaticChoice` of a profile that leaves the speculative method or the context open. It outlives one attempt."""
    public_names, selections = set(), {} if selections is None else selections
    for index, profile in enumerate(profiles):
        if profile.recipe_revision is not None or profile.tokenizer is not None:
            raise ValueError("recipe revisions and external tokenizers are unsupported")
        defaults = validate_generation_defaults(profile.defaults)
        bindings = {}
        for name, source in profile.virtual_models.items():
            values = dict(source)
            logical = values.pop("logical_model", None)
            if "execution_mode" in values:
                raise ValueError("explicit virtual execution modes are unsupported")
            locked = {key[1:] for key in values if key.startswith("_")}
            overrides = validate_generation_defaults({
                key.removeprefix("_"): value for key, value in values.items()})
            bindings[name] = (logical, overrides, locked)
        if profile.prepared_deployment is not None:
            from shifter.weights.identity import artifact_identity

            if artifact_identity(profile.model) != profile.prepared_deployment.artifact_identity:
                raise ValueError("prepared deployment belongs to a different artifact")
        artifact = inspect_artifact(profile.model)
        support = support_for(artifact, builtin_recipes())
        settings = profile.model_dump(exclude_unset=True)
        if index not in selections and profile.prepared_deployment is None:     # a replay has made its choice
            if selection := AutomaticChoice.of(artifact, settings, support):
                selections[index] = selection
        while True:
            try:
                companions, plan = _resolve_model(profile, settings, artifact, support, startup, (smaller or {}).get(index, 0), selections.get(index), alone=len(profiles) == 1)
                break
            except (ValueError, LookupError, OSError) as error:
                chosen = selections.get(index)
                # Without the file or the kernels of a method no context helps; a split that has no room says so here too.
                if chosen is None or not (chosen.refuse if isinstance(error, NoRoom) else chosen.refuse_method)(error):
                    raise
        if record := companions.record():
            plan = replace(plan, configuration={**plan.configuration, "companions": record})
        maximum = plan.configuration.get("context_size")
        if isinstance(maximum, int):
            for values in [defaults, *({**defaults, **row[1]} for row in bindings.values())]:
                if values.get("max_tokens", 0) >= maximum:
                    raise ValueError("output token default must leave room for the prompt")
        base = _safe_name(artifact.metadata.get("serving_name") or artifact.path.stem)
        prefix = profile.logical_model_prefix.rstrip("/") + "/" if profile.logical_model_prefix else ""
        logical = {mode: prefix + base + (f"-INT{bits}" if bits is not None else "")
                   for mode, bits in artifact.modes.items()}
        referenced = {row[0] for row in bindings.values()}
        for mode, name in logical.items():
            if name not in referenced:
                public = prefix + profile.served_model_name if (
                    mode == "default" and profile.served_model_name is not None
                ) else name
                if public in bindings:
                    raise ValueError(f"duplicate public model name {public}")
                bindings[public] = (name, {}, set())
        by_name = {name: mode for mode, name in logical.items()}
        resolved = []
        for public, (target, overrides, locked) in bindings.items():
            if target not in by_name:
                raise ValueError(f"virtual model {public} references unknown logical model {target}")
            if public in public_names:
                raise ValueError(f"duplicate virtual model name {public}")
            public_names.add(public)
            resolved.append((public, target, by_name[target], overrides, locked))
        yield profile, plan, base, defaults, resolved


def _resolve_model(profile, settings, artifact, support, startup, smaller, selection, alone=True):
    """The separate files and the plan of one profile, with the plan that ``selection`` stands at."""
    companions = resolve_companions(artifact, settings, support, profile.model, listing=profile._listing, startup=startup, choice=selection)
    if profile.prepared_deployment is not None:
        check_replay(profile.prepared_deployment.companions, companions)
    context = RecipeContext(artifact, companions.profile, Path(__file__).parents[1])
    try:
        context = choose_card(context, builtin_recipes())
    except NoCard:
        resolve_recipe(context)         # a wrong setting is the first thing to report
        raise
    plan = resolve_recipe(context)
    if companions.profile.get("vision", {}).get("enabled"):
        _choose_cuda_code(plan, companions.profile["vision"].get("device_uuid"), alone)
        context, plan = _place_vision(companions, support, context, plan, smaller)
    return companions, plan


def _cuda_ordinals(plan):
    """The NVIDIA GPUs that a plan uses."""
    from shifter.recipes.types.native_runtime import device_uuids

    config = plan.configuration
    found = {config["device"]} if plan.runtime_type == "cuda" and "device" in config else set()
    return found | {device_uuids("cuda").index(stage.device_uuid) for stage in config.get("stages", ()) if stage.backend == "cuda"}


def _choose_cuda_code(plan, vision, alone):
    """Choose the CUDA build before anything asks the native module, as the sizes of an encoder do: the first import decides for the process, and
    a Blackwell card would be left with the portable code. Beside other profiles it has to suit every card."""
    from shifter.installation.native_components import activate_cuda_backend
    from shifter.recipes.types.native_runtime import device_uuids

    try:
        cards = device_uuids("cuda")
        ordinals = (_cuda_ordinals(plan) | {cards.index(uuid) for uuid in [vision] if uuid in cards}) if alone else set(range(len(cards)))
    except (ImportError, OSError, RuntimeError):         # no NVIDIA driver
        return
    if ordinals:
        activate_cuda_backend(ordinals)


def _place_vision(companions, support, context, plan, smaller=0):
    """Choose the encoder's GPU and resolve the plan again with the room that is left on it. `smaller`: how many of its
    placements the model did not fit beside."""
    from shifter.recipes.types.native_runtime import device_uuids
    from shifter.recipes.vision import vision_placements
    from shifter.runtime.devices import discover

    settings, config = companions.profile["vision"], plan.configuration
    if stages := config.get("stages"):
        first = str(stages[0].device_uuid)
    elif plan.runtime_type in ("cuda", "hip"):
        first = str(device_uuids(plan.runtime_type)[config["device"]])
    else:
        first = config.get("device_uuid")
    if settings.get("residency") == "elastic" and "arbitration" not in (memory := context.profile.get("memory", {})):
        # Only the shared arbiter can ask a cache to give memory back.
        context = replace(context, profile={**context.profile, "memory": {**memory, "arbitration": "shared"}})
    # An encoder beside a CUDA model needs that driver only; the others open every vendor's cards to list their own.
    found = discover(("cuda",)) if plan.runtime_type == "cuda" and not settings.get("device_uuid") else discover()
    placements = vision_placements(settings, support.tower(settings.get("max_image_tokens")), found, first)[smaller:]
    for placement in placements:
        try:
            plan = resolve_recipe(replace(context, device_reserves=placement.reserves))
            break
        except ValueError:                  # no room beside this one
            if placement is placements[-1]:
                raise
    context = replace(context, device_reserves=placement.reserves)
    companions.files[PROJECTOR]["placement"] = placement.record()
    return context, replace(plan, configuration={**plan.configuration, "vision": placement})


def _replay_bindings_match(expected, resolved):
    """Verify recorded fields, including the schema version when present."""
    if expected == resolved:
        return True
    if isinstance(expected, dict) and isinstance(resolved, dict) and expected:
        return all(key in resolved and _replay_bindings_match(value, resolved[key])
                   for key, value in expected.items())
    return False


def physical_devices(plan):
    """UUIDs (hex) of every GPU a preparation allocates on: of its stages, of a drafter wherever it runs, or its only one."""
    config = plan.configuration
    used = [stage.device_uuid for stage in config.get("stages", ())]
    if used:
        if speculation := config.get("speculation"):
            used.append(speculation["card"].device)
    elif plan.runtime_type == "sycl":
        used.append(config.get("device_uuid"))
    elif plan.runtime_type in ("cuda", "hip") and "device" in config:
        from shifter.recipes.types.native_runtime import device_key

        return {device_key(plan.runtime_type, config["device"])}
    return {UUID(str(uuid)).hex for uuid in used if uuid is not None}


def check_split_ownership(plans):
    """One preparation may place several parts on a card. A card of a layer split belongs to no other preparation, because
    each accounts for the memory of its cards on its own."""
    owners = [(bool(plan.configuration.get("stages")), physical_devices(plan)) for plan in plans]
    for index, (split, devices) in enumerate(owners):
        for other_split, others in owners[:index]:
            if (split or other_split) and (shared := devices & others):
                raise ValueError("layer-split devices already have an independent preparation in this server: "
                                 + ", ".join(sorted(shared)))


def prepare_profiles(profiles, *, startup=None, acquire=None):
    """Load the profiles. What a launch leaves open makes way where memory lacks: the context first, then the arithmetic of a vision encoder,
    then the drafter. ``acquire``: called once within the first step, to download the target."""
    from shifter.host import gpu_power

    gpu_power.check_gpus_respond()          # the first driver call of the process comes after this
    profiles, smaller, selections, undeclared = list(profiles), {}, {}, {}

    def shorter_contexts(error):
        return any([selection.refuse(error) for selection in selections.values() if selection.shorter])

    def other_drafters(error, last):
        return any([selection.refuse(error) for selection in selections.values()
                    if selection.following is not None and (last or selection.following.method != "none")])

    while True:
        visions = {}
        try:
            first, acquire = acquire, None
            service = _prepare_profiles(profiles, startup, first, visions, smaller, selections, undeclared)
            for selection in selections.values():
                logger.debug("Selected %s", selection.plan)
            return service
        except CapacityError as error:
            shrink = [index for index, vision in visions.items() if getattr(vision, "smaller", 0)]
            if shorter_contexts(error):
                pass
            elif shrink:
                logger.info("The model does not fit beside the vision tower. Checking one that needs less memory.")
                smaller.update({index: smaller.get(index, 0) + 1 for index in shrink})
            elif other_drafters(error, last=False):
                pass
            elif not other_drafters(error, last=True):
                if startup is not None:
                    startup.failed()
                if visions:
                    error.args = (f"{error}. The vision encoder takes a part of it: --vision-quant SQ4 needs the least, --no-mmproj none",)
                raise


def _prepare_profiles(profiles, startup, acquire, placed_visions, smaller=None, selections=None, undeclared=None):
    step = startup.step if startup is not None else lambda _: nullcontext()
    with step("Resolve model"):
        if acquire is not None:
            acquire()
        launches = list(_resolve_launches(profiles, startup, smaller, selections))
    deployments, prepared, visions = [], [], []
    try:
        with startup.step("Prepare and load weights", holds=CapacityError) if startup is not None else nullcontext():
            placed_visions.update((index, plan.configuration["vision"]) for index, (_, plan, *_) in enumerate(launches)
                                  if "vision" in plan.configuration)
            devices = {}
            for _, plan, _, _, _ in launches:
                config = plan.configuration
                if plan.runtime_type in ("cuda", "hip") and "device" in config:
                    devices.setdefault((plan.runtime_type, config["device"]), []).append(plan)
            for (_, device), plans in devices.items():
                caps = {plan.memory_limits.device_bytes for plan in plans}
                if len(caps) > 1:
                    raise ValueError(f"GPU {device} requires the same memory.vram_limit_gib for all served recipes")

            from shifter.installation.native_components import activate_cuda_backend

            stage_devices = [stage for _, plan, _, _, _ in launches
                             for stage in plan.configuration.get("stages", ())]
            from shifter.recipes.types.native_runtime import NATIVE, device_uuids, native_module

            if stage_devices:
                check_split_ownership([plan for _, plan, _, _, _ in launches])
                for stage in stage_devices:
                    if stage.backend in NATIVE and stage.device_uuid not in device_uuids(stage.backend):
                        raise ValueError(f"no {stage.backend} device has the UUID {stage.device_uuid} of a stage")
            activate_cuda_backend(set().union(*(_cuda_ordinals(plan) for _, plan, _, _, _ in launches)))
            from shifter.runtime.budgets import BudgetEngine

            used = {plan.runtime_type for _, plan, _, _, _ in launches} | {stage.backend for stage in stage_devices}
            natives = {backend: native_module(backend) for backend in NATIVE if backend in used}
            reserves = Counter()
            for _, plan, _, _, _ in launches:
                reserves.update(plan.configuration.get("device_reserves", {}))
            engine = BudgetEngine(natives, report=logger.debug, reserves=reserves, undeclared=undeclared)

            def prepare_one(plan, index, budget=None):
                if startup is not None:
                    config = plan.configuration
                    fields = [f"Model {launches[index][2]}", f"Recipe {plan.recipe_id}",
                              f"Backend {plan.runtime_type}"]
                    if version := config.get("gguf_format_version"):
                        fields.append(f"GGUF {version}")
                    if profile_name := config.get("artifact_execution_profile"):
                        fields.append(f"GGUF execution profile {profile_name}")
                    if limit := config.get("gguf_context_limit"):
                        fields.append(f"GGUF context limit {limit:,}")
                    logger.debug("%s", " | ".join(fields))
                if plan.configuration.get("stage_plans"):
                    if natives:
                        ledger = engine.ledger.host()
                    else:
                        backend = plan.configuration["stage_plans"][0].recipe.sycl_memory_backend()
                        ledger = engine.ledger.host_for_sycl(backend.HostLedger)
                    plan = replace(plan, configuration={**plan.configuration, "host_ledger": ledger})
                return plan.recipe.prepare(plan) if budget is None else plan.recipe.prepare(plan, budget)

            plans = [plan for _, plan, _, _, _ in launches]
            placed = [(item.plan, item.owner, item.record()) for item in engine.prepare(plans, prepare_one)]
            prepared.extend(owner for _, owner, _ in placed)
            placements = []
            for plan, owner, record in placed:
                ran = getattr(owner, "plan", plan)          # another placement of the plan, if its first one was refused
                extra = {key: source.configuration[key] for key, source in (("automatic_split", ran), ("companions", plan)) if key in source.configuration}
                if stages := getattr(owner, "placement_record", None):
                    extra["stages"] = stages()
                if file := plan.configuration.get("companions", {}).get("files", {}).get("drafter"):
                    owner.drafter_file = {"family": file.get("family"), "file": file["name"], "file_quant": file.get("quant"),
                                          "chosen": "automatic" if "method" in plan.configuration["companions"].get("automatic", {}) else "requested"}
                placements.append({**(record or {}), **extra} or record)
            for index, (_, owner, _) in enumerate(placed):
                report = getattr(owner, "kernel_paths", None)
                if callable(report) and (paths := report()):
                    placements[index] = {**(placements[index] or {}), "kernels": paths}
                for line in kernel_warnings(getattr(owner, "kernel_report", list)()):
                    logger.warning("%s", line)
            for selection in (selections or {}).values():       # the plan fits: what it gave up is said in the step that tried
                if said := selection.outcome():
                    logger.log(said[0], "%s", said[1])
        with step("Initialize runtime"):
            settings = []
            model_placements = {}
            model_bindings = {}
            for (profile, plan, base, shared_defaults, bindings), owner, record in zip(launches, prepared, placements):
                vision = plan.configuration.get("vision")
                if vision is not None:
                    vision = vision.open()
                    visions.append(vision)
                missing = [name for name in ("bind", "memory_statistics", "close")
                           if not callable(getattr(owner, name, None))]
                if missing:
                    raise RuntimeError(
                        "prepared recipe lacks lifecycle entry points: " + ", ".join(missing)
                    )
                if dict(getattr(owner, "modes", {})) != dict(plan.modes):
                    raise RuntimeError("prepared recipe changed or omitted resolved modes")
                executions = {mode: owner.bind(mode) for mode in plan.modes}
                for mode, execution in executions.items():
                    required = (
                        "execute_batch", "speculation", "capabilities",
                        "compatibility_key", "estimate", "memory_statistics",
                        "health", "failure_scope_for", "close",
                    )
                    absent = [name for name in required
                              if not callable(getattr(execution, name, None))]
                    if absent:
                        raise RuntimeError(
                            f"loaded execution {mode} lacks batch entry points: "
                            + ", ".join(absent)
                        )
                    if getattr(execution, "state_pool", None) is None:
                        raise RuntimeError(
                            f"loaded execution {mode} has no sequence state pool"
                        )
                if replay := profile.prepared_deployment:
                    effective = record.get("resolved_placements", {})
                    if replay.resolved_placements and not _replay_bindings_match(replay.resolved_placements, effective):
                        raise ValueError("replayed deployment resolved different resource backing")
                    if replay.caches and replay.caches != record.get("caches", {}):
                        raise ValueError("replayed deployment resolved different cache sizes")
                    if replay.cache_targets and replay.cache_targets != record.get("cache_targets", {}):
                        raise ValueError("replayed deployment resolved different cache targets")
                if profile.expected_bindings and set(profile.expected_bindings) != {row[0] for row in bindings}:
                    raise ValueError("replayed profile resolved a different set of model identifiers")
                for public, target, mode, overrides, locked in bindings:
                    execution = executions[mode]
                    inspect_bindings = getattr(execution, "component_bindings", None)
                    if callable(inspect_bindings) and (resolved := inspect_bindings()):
                        model_bindings[public] = resolved
                    if profile.expected_bindings and not _replay_bindings_match(
                        profile.expected_bindings[public], model_bindings.get(public, {})
                    ):
                        raise ValueError(f"replayed bindings differ for {public}")
                    defaults = {**shared_defaults, **overrides}
                    locks = frozenset("max_tokens" if key == "max_output_tokens" else key
                                      for key in {*profile.locks, *locked})
                    processor = owner.processor
                    if template := defaults.pop("chat_template_file", None):
                        processor = processor.with_chat_template(Path(template).read_text())
                    capacity = getattr(execution, "context_size", None)
                    context_size = profile.context_size
                    if isinstance(capacity, int) and capacity > 0:
                        context_size = capacity if context_size == "auto" else min(context_size, capacity)
                    if context_size == "auto":
                        raise ValueError("recipe did not resolve context_size")
                    if defaults.get("max_tokens", 0) >= context_size:
                        raise ValueError("output token default must leave room for the prompt")
                    deployment = ModelDeployment(
                        public, target, mode, execution, context_size, defaults, locks,
                        plan.recipe_id, base, processor, dict(profile.scheduling),
                        dict(profile.recurrent_checkpoints), vision,
                        plan.configuration.get("companions", {}).get("reasons", {}).get(PROJECTOR, ""),
                    )
                    deployments.append(deployment)
                    settings.append((profile, plan, deployment))
                    if record:
                        model_placements[deployment.id] = record
            resources = []
            seen = set()
            for owner, record in zip(prepared, placements):
                if id(owner) in seen:
                    continue
                seen.add(id(owner))
                entry = {"kind": "prepared_recipe", "memory": owner.memory_statistics()}
                if record:
                    entry["placement"] = record
                resources.append(entry)
            service = InferenceService(deployments, resources=resources, owners=prepared,
                                       placements=model_placements, bindings=model_bindings)
            try:
                if startup is not None:
                    report = service.execution_report()
                    for line in execution_lines(report):
                        logger.debug("%s", line)
                    found = {device_uuid(card.view.uuid or card.device.key): {"index": index, "selector": selector(card), "total": card.view.total_bytes}
                             for index, card in enumerate(cards(discover()))}
                    for profile, plan, deployment in settings:
                        _log_serving_settings(profile, plan, deployment, service.scheduler)
                    loaded = list({id(entry[1]): entry for entry in settings}.values())         # a model may have several names
                    service.loaded = []
                    for (profile, plan, deployment), resource in zip(loaded, resources):
                        chosen = profile.speculative.get("method") not in (None, "auto") or "automatic" in plan.configuration.get("companions", {})
                        config = {"memory": profile.memory, **plan.configuration, "speculation_asked": chosen, "vision_asked": profile.vision.get("enabled")}
                        service.loaded.append(facts(profile.model, config, deployment, service.scheduler.serving_settings(deployment.execution), report,
                                                    resource["memory"], found, (resource.get("placement") or {}).get("stages", ())))
                        if notice := offload_notice(service.loaded[-1]):
                            getattr(logger, notice[0])("%s", notice[1])
                return service
            except BaseException:
                service.close()
                prepared.clear()
                raise
    except BaseException:
        for vision in visions:
            vision.close()
        for owner in {id(item):item for item in prepared}.values():
            close = getattr(owner, "close", None)
            if callable(close):
                close()
        raise
