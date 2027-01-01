"""An engine refuses a model whose shape its kernels do not take while only the file's directory has been read (Review 006, R08)."""
from importlib import import_module

import pytest

from shifter.recipes.contracts import require_shapes
from test_staged_recipe import resident_profile

CONFIG = {"hidden_size": 2048, "hc_count": 4, "hc_lowrank": 256, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
          "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "num_attention_heads": 16,
          "num_key_value_heads": 2, "head_dim": 256, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512, "num_experts": 256,
          "num_experts_per_tok": 8, "ngram_size": 3, "indexer_head_dim": 128, "indexer_n_heads": 4, "indexer_kv_heads": 1}


@pytest.mark.parametrize("engine", ["cuda", "hip", "sycl"])
@pytest.mark.parametrize("key,value", [("hidden_size", 1920), ("hc_count", 3), ("num_experts", 512), ("moe_intermediate_size", 500),
                                       ("linear_conv_kernel_dim", 5), ("indexer_n_heads", 8)])
def test_every_engine_names_the_dimension_it_cannot_run(engine, key, value):
    shapes = import_module(f"shifter.recipes.shifter.qwen4_moe.{'sycl' if engine == 'sycl' else 'cuda'}").KERNEL_SHAPES
    require_shapes(engine, CONFIG, shapes)
    with pytest.raises(ValueError, match=f"{engine} kernels do not run this model: {key} is {value}, and they take"):
        require_shapes(engine, {**CONFIG, key: value}, shapes)


@pytest.mark.parametrize("backend", ["cuda", "hip", "sycl"])
def test_the_refusal_comes_from_the_recipe_of_one_card_and_of_a_split(backend):
    from dataclasses import replace
    from pathlib import Path

    from shifter.recipes.contracts import RecipeContext
    from shifter.recipes.resolution import resolve_recipe

    profile, artifact = resident_profile()
    other = replace(artifact, metadata={**artifact.metadata, "config": {**artifact.metadata["config"], "num_experts": 512}})
    alone = {"model": "model.gguf", "context_size": 4096, "recipe": f"shifter/qwen4_moe/{backend}"}
    for wanted in (alone, profile):
        with pytest.raises(ValueError, match="num_experts is 512"):
            resolve_recipe(RecipeContext(other, wanted, Path(".")))
