"""Which path of the HIP recipe a profile selects."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from shifter.configuration import Profile
from shifter.recipes.contracts import RecipeContext
from shifter.recipes.shifter.qwen4_moe import hip
from shifter.recipes.shifter.qwen4_moe.cuda import Qwen4MoeRecipe


def resolve(recipe=hip.RECIPE, **profile):
    artifact = SimpleNamespace(path=Path("model.gguf"), modes=(), architecture="qwen4_moe",
                               metadata={"config": {"max_position_embeddings": 262144, "mtp_draft_layers": 1}})
    return recipe.resolve(RecipeContext(artifact, profile, Path("."))).configuration


def test_the_narrow_pass_is_the_default():
    ordinary = resolve(speculative={"method": "none"})
    assert (ordinary["narrow_pass"], ordinary["row_exact"], ordinary["submission"]) == (2, True, "auto")
    assert not ordinary["tuning_pins"]
    assert ordinary["pass_row_scales"] == 7         # one activation scale a row in every INT8 product of the pass
    assert resolve(dev_overrides={"pass_row_scales": 0}, speculative={"method": "none"})["pass_row_scales"] == 0
    off = resolve(kernel_bindings={"narrow_pass": "disabled"}, speculative={"method": "none"})
    assert (off["narrow_pass"], off["row_exact"]) == (0, False)
    # An override that names the pass sets everything itself: the experiments and the frozen reference.
    pinned = resolve(dev_overrides={"narrow_pass": 1}, speculative={"method": "none"})
    assert (pinned["narrow_pass"], pinned["row_exact"], pinned["tuning_pins"]) == (1, False, ("narrow_pass",))
    assert resolve(dev_overrides={"row_exact": 0}, speculative={"method": "none"})["row_exact"] is False
    assert resolve(precision={"decode": "a8"}, speculative={"method": "none"})["narrow_pass"] == 0
    assert resolve(Qwen4MoeRecipe(), speculative={"method": "none"})["narrow_pass"] == 0
    # Drafts of the model's own layer (MTP, also where no method is named) and another program's verify in the pass too.
    for drafts in ({}, {"speculative": {"method": "mtp"}}, {"verification": {"rows": 8, "supplied": 0}, "speculative": {"method": "none"}}):
        chosen = resolve(**drafts)
        assert chosen["mtp_depth"] and {name: chosen[name] for name in ("narrow_pass", "row_exact", "pass_row_scales")} == {
            "narrow_pass": 2, "row_exact": True, "pass_row_scales": 7}
    # Several sequences share a pass, at its own measured times. The general kernels have neither.
    assert ordinary["pass_rows"] == max(hip.RECIPE.verify_ms) == 8 and "pass_rows" not in off


def test_dflash2_drafts_with_the_chained_kernels(tmp_path):
    draft = tmp_path / "draft.gguf"
    draft.touch()
    speculative = {"method": "dflash2", "draft_model": str(draft)}
    chosen = resolve(speculative=speculative)["dflash2"]["overrides"]
    assert chosen["dflash2_chained"] == 1 and not {"alone_window", "window_row_price", "window_spare_rows"} & set(chosen)
    assert resolve(speculative=speculative)["dflash2"]["rows"] == 0 and resolve(speculative={**speculative, "verify_width": 4})["dflash2"]["rows"] == 4
    with pytest.raises(ValidationError):
        Profile(model="model.gguf", dev_overrides={"verify_window": 4})         # speculative.verify_width took its place
    off = resolve(speculative=speculative, kernel_bindings={"narrow_pass": "disabled"})
    assert not {"dflash2_chained"} & set(off["dflash2"]["overrides"])


def test_only_known_options_are_taken():
    assert resolve(kernel_bindings={"submission": "hip", "g4_sliced": "disabled"})["submission"] == "hip"
    for wrong in ({"submission": "other"}, {"narrow_pass": "on"}, {"other": "auto"}):
        with pytest.raises(ValueError, match="submission: auto or aql or hip"):
            resolve(kernel_bindings=wrong)
    with pytest.raises(ValueError, match="g4_sliced: auto or disabled$"):
        resolve(Qwen4MoeRecipe(), kernel_bindings={"submission": "aql"})
    assert "submission" not in resolve(Qwen4MoeRecipe())


@pytest.mark.parametrize("setting,available,used,note", [
    ("auto", True, "aql", "direct AQL packets"), ("aql", False, "hip", "standard HIP (direct AQL is not available)"),
    ("auto", False, "hip", "standard HIP (direct AQL is not available)"), ("hip", True, "hip", "standard HIP")])
def test_the_path_in_use_is_reported(monkeypatch, caplog, setting, available, used, note):
    asked = []
    native = SimpleNamespace(select_submission=lambda queues: asked.append(queues) or ("aql" if queues and available else "hip"))
    monkeypatch.setattr(hip, "native_module", lambda runtime: native)
    monkeypatch.setattr(Qwen4MoeRecipe, "prepare", lambda self, plan, budget=None: plan.configuration["submission_used"])
    plan = hip.RECIPE.resolve(RecipeContext(SimpleNamespace(
        path=Path("model.gguf"), modes=(), architecture="qwen4_moe",
        metadata={"config": {"max_position_embeddings": 8192}}), {"kernel_bindings": {"submission": setting}, "speculative": {"method": "none"}},
        Path(".")))
    with caplog.at_level("DEBUG", logger=hip.__name__):
        assert hip.RECIPE.prepare(plan) == used
    assert asked == [setting != "hip"]
    assert caplog.messages == [f"HIP submission: {note}"] and (caplog.records[0].levelname == "WARNING") == ("not available" in note)


def test_our_own_queues_on_auto_need_the_narrow_pass():
    ordinary = {"method": "none"}
    queues = hip.RECIPE.own_queues
    assert queues(resolve(speculative=ordinary))
    assert queues(resolve(speculative=ordinary, scheduling={"max_sequences": 4}))
    assert queues(resolve(speculative={"method": "mtp"}))
    assert not queues(resolve(speculative=ordinary, kernel_bindings={"narrow_pass": "disabled"}))
    assert not queues(resolve(speculative=ordinary, kernel_bindings={"submission": "hip"}))
    assert queues(resolve(speculative=ordinary, kernel_bindings={"narrow_pass": "disabled", "submission": "aql"}))


def test_automatic_chunks_of_8192_tokens_need_attention_in_windows():
    def chunk(**profile):
        return resolve(**{"speculative": {"method": "none"}, **profile})["batch_size"]

    assert chunk() == 8192
    assert chunk(kernel_bindings={"narrow_pass": "disabled"}) == 4096
    assert chunk(precision={"prefill": "a16"}) == chunk(precision={"indexer": "bf16"}) == chunk(kv_cache={"dtype": "bf16"}) == 4096
    assert chunk(memory={"backing": {"kv": "ram"}}) == 4096
    assert chunk(dev_overrides={"narrow_pass": 2, "owned_layers": [0, 1, 2, 3]}) == 4096
    assert chunk(speculative={"method": "mtp"}) == 8192     # the draft layer extends its cache window by window too
    # A width that the profile names stays.
    assert chunk(precision={"prefill": "a16"}, scheduling={"prefill_chunk_size": 8192}) == 8192


def test_the_workspace_of_a_windowed_prefill_holds_one_window_of_attention():
    native = pytest.importorskip("shifter._hip")
    model = os.environ.get("SHIFTER_QWEN4_MODEL")
    if not model or not Path(model).exists():
        pytest.skip("Set SHIFTER_QWEN4_MODEL to a Qwen4 release GGUF")

    def workspace(chunk, narrow_pass=2, **options):
        options = {"a8_prefill": True, "kv_format": "int8-protected", **options}
        return native.qwen4_resource_sizes(model, 262144, chunk, 1, 0, "auto", options.pop("kv_format"), False, False,
                                           narrow_pass=narrow_pass, **options)["workspace"]

    whole = workspace(8192, narrow_pass=1)
    assert workspace(8192) < whole / 3
    assert workspace(1024) < workspace(2048) < workspace(4096) < workspace(8192)
    for other in ({"a8_prefill": False}, {"kv_format": "bf16"}, {"index_format": "bf16"}, {"owned_layers": [0, 1, 2, 3]}):
        assert workspace(8192, **other) == whole
    assert workspace(32) <= workspace(32, narrow_pass=1)
