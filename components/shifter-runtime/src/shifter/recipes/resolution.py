"""Resolve an artifact to a complete execution recipe."""
import logging
from collections import Counter
from dataclasses import replace

from .catalog import BUNDLED_RECIPES
from .contracts import MemoryLimits

logger = logging.getLogger(__name__)


def builtin_recipes():
    """Return declarations; implementations load only when a recipe is resolved."""
    return BUNDLED_RECIPES

# Settings that ask for nothing: no recipe has to know them.
LIMITS = frozenset(("vram_limit_gib", "ram_limit_gib", "ssd_offload"))        # `resolve_recipe` refuses them where they do not apply
IDLE = (None, False, "auto", "buffered", {}, [], ())
SECTIONS = ("scheduling", "memory", "memory.backing", "region_bindings", "kernel_bindings", "recurrent_checkpoints")


def check_settings(recipe, profile):
    """Refuse by name what a profile asks for and `recipe` would pass over in silence. Its ``settings`` maps a section to the names it reads there; a section
    that is missing has none. A recipe without ``settings`` checks its profile itself."""
    known = getattr(recipe, "settings", None)
    if known is None:
        return
    unread = [name for name in ("sampling_backend",) if profile.get(name) not in IDLE and name not in known]
    for section in SECTIONS:
        values = profile
        for part in section.split("."):
            values = values.get(part) or {}
        unread += [f"{section}.{name}" for name, value in values.items()
                   if value not in IDLE and name not in LIMITS and name not in known.get(section, ()) and f"{section}.{name}" not in SECTIONS]
    if unread:
        raise ValueError(f"{recipe.id} does not support " + ", ".join(sorted(unread)))


def _resident_stages(selected, context):
    """Stages that the profile names, by the rule of an automatic split and of one card: their experts stay in VRAM if every stage holds its own,
    with narrower prompt chunks if it must be. Returns the context, and the profile without that placement if the engine chose it."""
    from shifter.runtime.devices import discover

    from .placement import stages_hold_experts

    profile = context.profile
    stages, recipe = profile["layer_split"]["stages"], selected.load() if hasattr(selected, "load") else selected
    if any(stage.get("expert_ram_mib") for stage in stages) or not hasattr(recipe, "layer_demand"):
        return context, None
    inventory = discover()
    try:
        for stage in stages:
            inventory.resolve(stage["device_uuid"])
    except ValueError:          # not of this machine: whoever prepares the plan names the card
        return context, None
    chunk, why = stages_hold_experts(recipe.layer_demand(context), profile, inventory, context.device_reserves)
    memory = profile.get("memory", {})
    asked = memory.get("backing", {}).get("experts") == "device"
    if chunk is None:
        if not asked:
            logger.debug("Layer split: experts in RAM, they do not all fit in VRAM: %s", why)
        return context, None            # as asked, each stage tries, and says what it lacks
    logger.debug("Layer split: experts in VRAM%s", f", with prompt chunks of {chunk}" if chunk else "")
    context = replace(context, prefill_limit=chunk)
    if asked:
        return context, None
    return replace(context, profile={**profile, "memory": {**memory, "backing": {**memory.get("backing", {}), "experts": "device"}}}), profile


def resolve_recipe(context,recipes=None):
    candidates=tuple(recipes) if recipes is not None else builtin_recipes()
    requested=context.profile.get('recipe','auto')
    if context.profile.get("layer_split") is not None:
        candidates = tuple(r for r in candidates if getattr(r, "layer_stages", False))
        if requested != "auto" and all(r.id != requested for r in candidates):
            raise ValueError(f"{requested} does not run layer stages (layer_split)")
    eligible=[r for r in candidates if (requested=='auto' or r.id==requested) and r.supports(context)]
    if not eligible:raise ValueError(f'no compatible recipe for {context.artifact.architecture}: {requested}')
    selected = max(eligible, key=lambda recipe: recipe.priority)
    memory = context.profile.get('memory', {})
    if memory.keys() & LIMITS and not getattr(selected, 'supports_resource_limits', False):
        raise ValueError(f'{selected.id} does not support the requested memory resource controls')
    split, reason = context.profile.get("layer_split"), None
    if split is not None and split.get("stages") == "auto":
        from shifter.runtime.calibration import layer_seconds
        from shifter.runtime.devices import discover
        from shifter.runtime.memory_ledger import model_memory

        from .card import unusable
        from .placement import automatic_split, describe

        recipe, asked = selected.load() if hasattr(selected, "load") else selected, context.profile
        profile, choice = automatic_split(recipe.layer_demand(context), context.profile, discover(),
                                          layer_seconds(context.artifact), context.device_reserves, model_memory(), unusable)
        context, reason = replace(context, profile=profile, prefill_limit=choice.chunk), describe(choice)
        logger.debug("Automatic layer split: %s", reason)
    lower = None        # the profile to go on with if preparation finds that the experts do not stay in VRAM
    if split is not None and (experts := memory.get("backing", {}).get("experts", "auto")) in ("auto", "device"):
        if reason is None:
            context, lower = _resident_stages(selected, context)
        elif experts == "auto" and choice.experts == "device" and memory.get("ram_limit_gib"):
            lower = {**asked, "memory": {**memory, "backing": {**memory.get("backing", {}), "experts": "ram"}}}
    check_settings(selected, context.profile)
    plan = selected.resolve(context)
    if lower is not None:
        plan = replace(plan, configuration={**plan.configuration, "lower_placement": lambda: resolve_recipe(replace(context, profile=lower, prefill_limit=0), recipes)})
    if reason is not None:
        plan = replace(plan, configuration={**plan.configuration, "automatic_split": {
            "reason": reason, "layer_split": context.profile["layer_split"],
            "memory": context.profile.get("memory", {})}})
    if (getattr(selected, 'explicit_ram_cap_for_experts', False)
            and memory.get('backing', {}).get('experts') == 'ram' and not memory.get('ram_limit_gib')):
        raise ValueError('RAM-backed expert slots require memory.ram_limit_gib')
    if context.device_reserves:
        reserves = Counter(plan.configuration.get("device_reserves", {}))       # a split's drafter
        reserves.update(context.device_reserves)
        plan = replace(plan, configuration={**plan.configuration, "device_reserves": dict(reserves)})
    if dict(plan.modes)!=dict(context.artifact.modes):raise ValueError('recipe changed artifact modes')
    memory = context.profile.get('memory', {})          # an automatic split without a limit states what its stages take
    return replace(plan, memory_limits=MemoryLimits(
        device_bytes=memory.get('vram_limit_gib', 0) << 30,
        host_bytes=memory.get('ram_limit_gib', 0) << 30,
        file_offload=memory.get('ssd_offload', False),
    ))
