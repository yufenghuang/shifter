"""The memory declaration of the Qwen3.5 recipes, for every reader of their published files."""
from types import SimpleNamespace

import pytest

from shifter.recipes.shifter.qwen3_5.cuda import RECIPE as DENSE
from shifter.recipes.shifter.qwen3_5_moe.cuda import RECIPE as MOE

GIB = 1 << 30


@pytest.mark.parametrize("recipe, tensors, resident, experts", [
    # The reader of the SQ4 and SQ8 files gives a size for each entry and nothing else.
    (DENSE, {"text/resources/tokenizer.json": {"bytes": 5}, "text/layers/0/mlp/up:codes": {"bytes": 3 * GIB}, "mtp/final_norm:value": {"bytes": 7}},
     3 * GIB + 7, 0),
    (MOE, {"resources.tokenizer.json": {"name": "resources.tokenizer.json", "bytes": 5},
           "text.layers.0.moe.experts.0.gate.weight": {"name": "text.layers.0.moe.experts.0.gate.weight", "bytes": 2 * GIB},
           "text.norm.weight": {"name": "text.norm.weight", "bytes": 9}}, 9, 2 * GIB),
])
def test_declares_the_weights_of_any_reader(monkeypatch, recipe, tensors, resident, experts):
    from shifter.weights import inspection

    monkeypatch.setattr(inspection, "reader_for", lambda path: SimpleNamespace(tensors=tensors, close=lambda: None))
    declaration = recipe.declare_resources(SimpleNamespace(configuration={"artifact": "model.gguf"}))
    assert declaration.resident.device == resident
    assert [resource.logical_bytes for resource in declaration.resources] == ([experts] if experts else [])
