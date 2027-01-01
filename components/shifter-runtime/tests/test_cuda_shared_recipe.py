"""CUDA deployment targets select implementations, never model recipe identity."""
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
from shifter.recipes import resolve_recipe
from shifter.recipes.catalog import BUNDLED_RECIPES
from shifter.recipes.contracts import Artifact, RecipeContext
from shifter.installation.native_components import component_availability


def context(architecture='qwen3_5', profile=None, balanced=False):
    return RecipeContext(Artifact(Path('not-materialized.gguf'), architecture, False, {'default': None}, {
        'artifact_format': 'shifter',
        'weights': [{'codec': 'balanced-shi4-g8-v1' if balanced else 'sq4-g8-a1s1-v1', 'shape': [34816,5120]}],
        'config': {'vocab_size': 256, 'max_position_embeddings': 8192},
        'contract': {'required_features': ['balanced-h512-pre-scale'] if balanced else [],
                     'execution_profile': 'balanced-h512-a8' if balanced else 'portable-sq'},
        'model_components': {'text': {'proposal': {'domain': 'indexed', 'rows': 128}}},
    }), profile or {}, Path('.'))


@pytest.mark.parametrize('architecture', ['qwen3_5', 'qwen3_5_moe'])
def test_model_recipe_identity_is_independent_of_device(monkeypatch, architecture):
    import shifter
    plans = []
    for gpu in ('sm_86', 'sm_120'):
        monkeypatch.setattr(shifter, '_cuda', SimpleNamespace(device_capabilities=lambda _: {'architecture': gpu}), raising=False)
        plans.append(resolve_recipe(context(architecture)))
    assert plans[0].recipe is plans[1].recipe
    assert plans[0].recipe_id == plans[1].recipe_id == f'shifter/{architecture}/cuda'
    assert plans[0].configuration == plans[1].configuration
    assert len([r for r in BUNDLED_RECIPES if r.architecture == architecture]) == 1


@pytest.mark.parametrize('gpu', [[8, 6], [12, 0]])
def test_compatible_device_reaches_artifact_preparation_with_same_recipe(monkeypatch, tmp_path, gpu):
    import shifter
    import shifter.weights.inspection as inspection
    import shifter.installation.native_components as components
    path = tmp_path / 'component.json'
    path.write_text(json.dumps(dict(schema=1, id='shifter/cuda/qwen', backend='cuda',
        compute_capabilities=[[8, 6]], cuda_architectures=['86'],
        features={'tma': False, 'e0m3': False})))
    availability = component_availability(metadata=path, devices=[{'device': 0, 'compute_capability': gpu}])
    monkeypatch.setattr(components, 'component_availability', lambda _: availability)
    monkeypatch.setattr(shifter, '_cuda', SimpleNamespace(device_capabilities=lambda _: {
        'name': 'Test GPU', 'architecture': f'sm_{gpu[0]}{gpu[1]}',
        'compiled_architecture': '86', 'compatible': True}), raising=False)
    class ReachedArtifact(Exception): pass
    def reader(_): raise ReachedArtifact()
    monkeypatch.setattr(inspection, 'reader_for', reader)
    plan = resolve_recipe(context())
    with pytest.raises(ReachedArtifact):
        plan.recipe.prepare(plan)


@pytest.mark.parametrize('status', ['incompatible', 'unavailable'])
def test_unsupported_device_rejected_before_artifact_loading(monkeypatch, status):
    import shifter.installation.native_components as components
    import shifter.weights.inspection as inspection
    monkeypatch.setattr(components, 'component_availability', lambda _: {'status': status, 'reason': 'device rejected'})
    monkeypatch.setattr(inspection, 'reader_for', lambda _: pytest.fail('must not load unsupported model'))
    plan = resolve_recipe(context())
    with pytest.raises(RuntimeError, match='device rejected'):
        plan.recipe.prepare(plan)


def test_balanced_profile_provenance_remains_explicit():
    plan = resolve_recipe(context(balanced=True))
    assert plan.recipe_id == 'shifter/qwen3_5/cuda'
    assert plan.configuration['artifact_execution_profile'] == 'balanced-h512-a8'
    assert plan.configuration['shi_execution'] == 'artifact'
    assert plan.configuration['protected_a8']
    triple = resolve_recipe(context(profile={'shi_execution': 'three-product-dynamic'}, balanced=True))
    assert triple.recipe_id == plan.recipe_id
    assert triple.configuration['shi_execution'] == 'three-product-dynamic'
    assert triple.configuration['artifact_execution_profile'] == 'balanced-h512-a8'


def test_missing_native_build_rejected_before_artifact_loading(monkeypatch):
    import sys
    import shifter
    import shifter.installation.native_components as components
    import shifter.weights.inspection as inspection
    monkeypatch.setattr(components, 'component_availability', lambda _: {'status': 'pending'})
    monkeypatch.delattr(shifter, '_cuda', raising=False)
    monkeypatch.setitem(sys.modules, 'shifter._cuda', None)
    monkeypatch.setattr(inspection, 'reader_for', lambda _: pytest.fail('must not load without a native build'))
    plan = resolve_recipe(context())
    with pytest.raises(RuntimeError, match='requires a native Shifter Engine CUDA build'):
        plan.recipe.prepare(plan)


def test_gdn_record_schedule_is_an_opt_in_profile_binding():
    from shifter.kernels.cuda import GDN_RECORD_ROLE, GDN_RECORD_SHARED_QK

    profile = {"kernel_bindings": {GDN_RECORD_ROLE: GDN_RECORD_SHARED_QK}}
    candidate = resolve_recipe(context("qwen3_5_moe", profile=profile))
    default = resolve_recipe(context("qwen3_5_moe"))

    assert candidate.recipe_id == default.recipe_id
    assert GDN_RECORD_ROLE not in default.configuration["kernel_bindings"]
    assert candidate.configuration["kernel_bindings"][GDN_RECORD_ROLE] == GDN_RECORD_SHARED_QK


@pytest.mark.parametrize("speculative,expected_depth", [
    ({}, 3),
    ({"method": "none"}, 0),
    ({"method": "mtp", "max_tokens": 2}, 2),
    ({"max_tokens": 4}, 4),
])
def test_qwen4_mtp_default_and_explicit_override(speculative, expected_depth):
    from shifter.recipes.shifter.qwen4_moe.cuda import Qwen4MoeRecipe

    artifact = Artifact(Path("model.gguf"), "qwen4_moe", False, {"default": None}, {
        "artifact_format": "qwen4exp-mapped-sq",
        "config": {"max_position_embeddings": 1048576, "mtp_draft_layers": 1},
    })
    plan = Qwen4MoeRecipe().resolve(RecipeContext(artifact, {"speculative": speculative}, Path(".")))
    assert plan.configuration["mtp_depth"] == expected_depth


@pytest.mark.parametrize("speculative", [{}, {"method": "auto"}, {"method": "none"}])
def test_qwen4_without_mtp_uses_ordinary_decode(speculative):
    from shifter.recipes.shifter.qwen4_moe.cuda import Qwen4MoeRecipe

    artifact = Artifact(Path("model.gguf"), "qwen4_moe", False, {"default": None}, {
        "artifact_format": "qwen4exp-mapped-sq",
        "config": {"max_position_embeddings": 1048576, "mtp_draft_layers": 0},
    })
    plan = Qwen4MoeRecipe().resolve(RecipeContext(artifact, {"speculative": speculative}, Path(".")))
    assert plan.configuration["mtp_depth"] == 0


def test_qwen4_strict_partial_requires_a_bounded_profile_and_speculates_only_in_a_split():
    from shifter.configuration import Profile
    from shifter.recipes.shifter.qwen4_moe.cuda import Qwen4MoeRecipe

    artifact = Artifact(Path("model.gguf"), "qwen4_moe", False, {"default": None}, {
        "artifact_format": "qwen4exp-mapped-sq",
        "config": {"max_position_embeddings": 262144, "mtp_draft_layers": 1},
    })
    profile = {
        "scheduling": {"max_sequences": 1},
        "speculative": {"method": "none"},
        "memory": {"expert_ram_mib": 12800, "backing": {"experts": "ram"}},
    }
    profile = Profile.model_validate({"model": "model.gguf", **profile}).model_dump(exclude_unset=True)
    recipe = Qwen4MoeRecipe()
    plan = recipe.resolve(RecipeContext(artifact, profile, Path(".")))
    assert recipe._expert_pool(plan, {"experts": 20 << 30}) == 12800 << 20
    with pytest.raises(ValueError, match="less RAM than the whole expert payload"):
        recipe._expert_pool(plan, {"experts": 10 << 30})
    profile["scheduling"]["max_sequences"] = 2
    assert recipe.resolve(RecipeContext(artifact, profile, Path("."))).configuration["capacity"] == 2
    profile["speculative"] = {"method": "mtp", "max_tokens": 3}
    with pytest.raises(ValueError, match="speculates only in a layer split"):
        recipe.resolve(RecipeContext(artifact, profile, Path(".")))
