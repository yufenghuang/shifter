"""Resolve an artifact to a complete execution recipe."""
from dataclasses import replace

from .catalog import BUNDLED_RECIPES
from .contracts import MemoryLimits

def builtin_recipes():
    """Return declarations; implementations load only when a recipe is resolved."""
    return BUNDLED_RECIPES

def resolve_recipe(context,recipes=None):
    candidates=tuple(recipes) if recipes is not None else builtin_recipes()
    requested=context.profile.get('recipe','auto')
    eligible=[r for r in candidates if (requested=='auto' or r.id==requested) and r.supports(context)]
    if not eligible:raise ValueError(f'no compatible recipe for {context.artifact.architecture}: {requested}')
    selected = max(eligible, key=lambda recipe: recipe.priority)
    memory = context.profile.get('memory', {})
    resource_keys = {'vram_limit_gib', 'ram_limit_gib', 'ssd_offload'}
    if memory.keys() & resource_keys and not getattr(selected, 'supports_resource_limits', False):
        raise ValueError(f'{selected.id} does not support the requested memory resource controls')
    plan = selected.resolve(context)
    if (getattr(selected, 'explicit_ram_cap_for_experts', False)
            and memory.get('backing', {}).get('experts') == 'ram' and not memory.get('ram_limit_gib')):
        raise ValueError('RAM-backed expert slots require memory.ram_limit_gib')
    if dict(plan.modes)!=dict(context.artifact.modes):raise ValueError('recipe changed artifact modes')
    return replace(plan, memory_limits=MemoryLimits(
        device_bytes=memory.get('vram_limit_gib', 0) << 30,
        host_bytes=memory.get('ram_limit_gib', 0) << 30,
        file_offload=memory.get('ssd_offload', False),
    ))
