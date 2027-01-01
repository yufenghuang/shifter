"""Qwen4 for the shared layer split: the recipe of a stage on each engine (the engine's own, with what a stage adds) and `MODEL`."""

from dataclasses import replace

from shifter.recipes.split.model import UPLOAD_CHUNK, SplitGeometry, SplitModel
from shifter.recipes.types.cuda.devices import resolve_physical_device
from shifter.recipes.types.memory.limits import MemoryRequest

from ..cuda import Qwen4Execution, Qwen4MoeRecipe, set_media
from ..hip import RECIPE as HIP
from ..sycl import RECIPE as SYCL
from ..sycl_cache_regions import SyclCacheRegions
from .demand import first_layers, layer_sizes
from .speculation import Qwen4Drafting


class CudaStageExecution(Qwen4Execution):
    """Bound to its card by UUID: an ordinal that names another card is refused."""

    def __init__(self, plan, program):
        super().__init__(plan, program)
        config = plan.configuration
        self.physical_device = resolve_physical_device(config.get("device", 0), config.get("device_uuid"))


class CudaStageRecipe(Qwen4MoeRecipe):
    execution_class = CudaStageExecution


class NativeStageRecipe:
    """A CUDA or HIP stage: the token tables stay in RAM unless the profile says otherwise, and the plan names its card."""

    supports_resource_limits = True

    def __init__(self, recipe):
        self.recipe, self.id, self.priority, self.supports = recipe, recipe.id, recipe.priority, recipe.supports

    def stage_needs(self, context, planes):
        return self.recipe.stage_needs(self.resolve(context), context.artifact.metadata["config"], planes)

    def resolve(self, context):
        profile = {**context.profile, "memory": MemoryRequest.default_backing(context.profile.get("memory"), "engram", "ram")}
        plan = self.recipe.resolve(replace(context, profile=profile))
        return replace(plan, configuration={**plan.configuration, "device_uuid": profile.get("device_uuid")})


STAGE_RECIPES = {"cuda": NativeStageRecipe(CudaStageRecipe()), "hip": NativeStageRecipe(HIP), "sycl": SYCL}


def geometry(config):
    return SplitGeometry(config["num_hidden_layers"], config["vocab_size"], config["hidden_size"], config["hidden_size"] * config["hc_count"],
                         *first_layers(config))


def stage_tokens(requested, context, limits, bounded):
    """A long prompt over bounded pools: measured at 262,144 tokens, a card of up to 6 GiB fits 2,688 rows."""
    if bounded and context == 262144 and requested >= 8064:
        return 2688 if min(limits) <= 6 else 4096
    return UPLOAD_CHUNK


MODEL = SplitModel(STAGE_RECIPES, geometry, layer_sizes, Qwen4Drafting(), backing={"engram": "file"}, set_media=set_media,
                   cache_regions=SyclCacheRegions, stage_tokens=stage_tokens)
