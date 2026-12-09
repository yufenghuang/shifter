"""Bundled recipe declarations; importing this module loads no implementation."""
from dataclasses import dataclass
from importlib import import_module
from typing import Callable

from shifter.installation.native_components import component_availability


@dataclass(frozen=True)
class RecipeDeclaration:
    id: str
    architecture: str
    entrypoint: str
    runtime_type: str
    priority: int = 100
    inspect_component: Callable[[], dict] | None = None
    artifact_format: str = "shifter"
    supports_resource_limits: bool = False

    def supports(self, context):
        return (context.artifact.architecture == self.architecture
                and context.artifact.metadata.get('artifact_format') == self.artifact_format)

    def load(self):
        from .contracts import Recipe
        module, symbol = self.entrypoint.split(':', 1)
        recipe = getattr(import_module(module), symbol)
        if not isinstance(recipe, Recipe):
            raise TypeError('invalid recipe contract: ' + self.entrypoint)
        if (recipe.id, recipe.architecture, recipe.runtime_type) != (self.id, self.architecture, self.runtime_type):
            raise ValueError('recipe implementation differs from its declaration')
        return recipe

    def resolve(self, context):
        if not self.supports(context):
            raise ValueError('artifact is outside recipe declaration')
        return self.load().resolve(context)


BUNDLED_RECIPES = tuple(
    RecipeDeclaration('shifter/' + arch + '/cuda', arch,
                      'shifter.recipes.shifter.' + arch + '.cuda:RECIPE',
                      runtime_type='cuda', inspect_component=component_availability, supports_resource_limits=True)
    for arch in ('qwen3_5', 'qwen3_5_moe')
)
BUNDLED_RECIPES += (
    RecipeDeclaration(
        'shifter/qwen4_moe/cuda', 'qwen4_moe',
        'shifter.recipes.shifter.qwen4_moe.cuda:RECIPE',
        runtime_type='cuda', artifact_format='qwen4exp-mapped-sq', supports_resource_limits=True,
    ),
)
