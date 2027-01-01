"""Qwen4 split by layers over several GPUs, each running its own backend's native engine."""

from shifter.recipes.split.recipe import LayerSplitRecipe
from shifter.weights.adapters.ggml_qwen4 import PROFILE


def _model():
    from .bindings import MODEL

    return MODEL


RECIPE = LayerSplitRecipe("shifter/qwen4_moe/layer-split", "qwen4_moe", PROFILE, _model)
