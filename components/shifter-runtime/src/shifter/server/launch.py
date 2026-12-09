from __future__ import annotations

from dataclasses import replace

from contextlib import nullcontext
import logging
import re
from pathlib import Path

from shifter.configuration import validate_generation_defaults
from shifter.processing.generation import DEFAULTS
from shifter.recipes.contracts import RecipeContext
from shifter.recipes.resolution import resolve_recipe
from shifter.runtime import InferenceService, ModelDeployment
from shifter.weights import inspect_artifact


logger = logging.getLogger(__name__)


def _report_serving_settings(console, profile, plan, deployment, scheduler):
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
            logger.warning("Model %s %s resolved to %s but serving uses %s",
                           deployment.physical_model, name, expected, effective)

    kv_label = {
        "int8": "INT8 (Q/K/V Hadamard)",
        "int8-protected": "INT8 (Q/K/V Hadamard, query protection)",
    }.get(kv, (kv or "unknown").upper())
    fields = [f"Context {context:,}", f"Slots {schedule['slots']}", f"KV {kv_label}"]
    if depth:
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
        fields.append("MTP disabled")
    if graphs is not None:
        fields.append(f"CUDA graphs {'on' if graphs else 'off'}")
    if sampler:
        fields.append(f"Sampler {sampler}")
    if (shi := config.get("shi_execution")) and shi != "artifact":
        fields.append(f"SHI execution {shi} (launch override)")
    public = ascii(deployment.id)[1:-1]
    console.line(f"Serving {public} | " + " | ".join(fields))

    budget = schedule["batch_tokens"]
    chunk = schedule["prefill_chunk"]
    if not schedule["chunked_prefill"]:
        chunk_label = "disabled"
    elif chunk is not None:
        chunk_label = f"{chunk:,} tokens"
    else:
        chunk_label = f"auto ({budget:,} alone, {schedule['mixed_prefill_chunk']:,} with decode ready)"
    cache = "persistent" if config.get("prepared_cache") else "temporary"
    console.line(f"  Batch budget {budget:,} tokens | Prefill chunks {chunk_label} | Prepared weights {cache}")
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
    console.line("  Generation defaults " + " | ".join(generation))


def _safe_name(value):
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")
    if not value:
        raise ValueError("model has no usable serving name")
    return value


def _resolve_launches(profiles):
    public_names = set()
    for profile in profiles:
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
        context = RecipeContext(artifact, profile.model_dump(exclude_unset=True),
                                Path(__file__).parents[1])
        plan = resolve_recipe(context)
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


def _replay_bindings_match(expected, resolved):
    """Verify recorded fields, including the schema version when present."""
    if expected == resolved:
        return True
    if isinstance(expected, dict) and isinstance(resolved, dict) and expected:
        return all(key in resolved and _replay_bindings_match(value, resolved[key])
                   for key, value in expected.items())
    return False


def prepare_profiles(profiles, *, startup=None, resolved_model=False):
    step = startup.step if startup is not None else lambda _: nullcontext()
    launches = None
    if not resolved_model:
        with step("Resolve model"):
            launches = list(_resolve_launches(profiles))
    deployments, prepared = [], []
    try:
        with step("Prepare and load"):
            if launches is None:
                launches = list(_resolve_launches(profiles))
            devices = {}
            for _, plan, _, _, _ in launches:
                config = plan.configuration
                if plan.runtime_type == "cuda" and "device" in config:
                    devices.setdefault(config["device"], []).append(plan)
            for device, plans in devices.items():
                caps = {plan.memory_limits.device_bytes for plan in plans}
                if len(caps) > 1:
                    raise ValueError(f"GPU {device} requires the same memory.vram_limit_gib for all served recipes")

            from shifter.installation.native_components import activate_cuda_backend

            activate_cuda_backend(plan.configuration["device"] for _, plan, _, _, _ in launches
                                  if plan.runtime_type == "cuda" and "device" in plan.configuration)
            engine = None
            if any(plan.runtime_type == "cuda" for _, plan, _, _, _ in launches):
                from shifter import _cuda
                from shifter.runtime.budgets import BudgetEngine

                engine = BudgetEngine(_cuda, report=(startup.console.line if startup is not None else None))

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
                    startup.console.line(" | ".join(fields))
                return plan.recipe.prepare(plan) if budget is None else plan.recipe.prepare(plan, budget)

            plans = [plan for _, plan, _, _, _ in launches]
            if engine is None:
                placed = [(plan, prepare_one(plan, index), {}) for index, plan in enumerate(plans)]
            else:
                # The engine derives each profile's memory requirements, then prepares each inside
                # its own budget; recipes try their placement candidates within it.
                placed = [(item.plan, item.owner, item.record()) for item in engine.prepare(plans, prepare_one)]
            prepared.extend(owner for _, owner, _ in placed)
            placements = [record for _, _, record in placed]
        with step("Initialize runtime"):
            settings = []
            model_placements = {}
            model_bindings = {}
            for (profile, plan, base, shared_defaults, bindings), owner, record in zip(launches, prepared, placements):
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
                        dict(profile.recurrent_checkpoints),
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
                    for profile, plan, deployment in settings:
                        _report_serving_settings(startup.console, profile, plan, deployment, service.scheduler)
                    for resource in resources:
                        memory = resource["memory"]
                        if "resident_weights_bytes" in memory:
                            sizes = " | ".join(
                                f"{label} {memory[key] / 2**30:.2f} GiB"
                                for label, key in (("weights", "resident_weights_bytes"),
                                                   ("state", "state_bytes"), ("workspace", "workspace_bytes"))
                                if key in memory
                            )
                            startup.console.line(f"GPU allocations | {sizes}")
                        if "managed_host_bytes" in memory:
                            startup.console.line(
                                f"Managed host allocations {memory['managed_host_bytes'] / 2**30:.2f} GiB"
                            )
                return service
            except BaseException:
                service.close()
                prepared.clear()
                raise
    except BaseException:
        for owner in {id(item):item for item in prepared}.values():
            close = getattr(owner, "close", None)
            if callable(close):
                close()
        raise
