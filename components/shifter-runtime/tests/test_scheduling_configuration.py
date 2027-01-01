import pytest
from pydantic import ValidationError

from shifter.configuration import Profile


def test_scheduling_profile_accepts_settled_controls():
    profile = Profile(
        model="model.gguf",
        scheduling={
            "max_sequences": 4,
            "max_batch_tokens": 2048,
            "prefill_chunk_size": 512,
            "chunked_prefill": True,
        },
    )
    assert profile.scheduling["max_sequences"] == 4


@pytest.mark.parametrize("scheduling", [
    {"max_sequences": 0},
    {"max_sequences": "auto"},
    {"max_batch_tokens": False},
    {"prefill_chunk_size": 16, "max_batch_tokens": 8},
    {"prefill_chunk_size": 8, "chunked_prefill": False},
    {"policy": "custom"},
])
def test_scheduling_profile_rejects_invalid_or_unsettled_controls(scheduling):
    with pytest.raises(ValidationError):
        Profile(model="model.gguf", scheduling=scheduling)


def test_recurrent_checkpoint_profile_accepts_settled_triggers():
    profile = Profile(
        model="model.gguf",
        recurrent_checkpoints={
            "token_ids": [13, 42],
            "boundaries": ["prefill_end", "turn_end"],
        },
    )
    assert profile.recurrent_checkpoints["token_ids"] == [13, 42]


@pytest.mark.parametrize("checkpoints", [
    {"token_ids": [-1]},
    {"token_ids": [1, 1]},
    {"token_ids": "1"},
    {"boundaries": ["request_end"]},
    {"boundaries": ["turn_end", "turn_end"]},
    {"interval": 8},
])
def test_recurrent_checkpoint_profile_rejects_ambiguous_controls(checkpoints):
    with pytest.raises(ValidationError):
        Profile(model="model.gguf", recurrent_checkpoints=checkpoints)


def test_memory_profile_preserves_explicit_resource_limits():
    memory = {"vram_limit_gib": 8, "ram_limit_gib": 16, "ssd_offload": True}
    assert Profile(model="model.gguf", memory=memory).memory == memory
    assert Profile(model="model.gguf").memory == {}


@pytest.mark.parametrize("memory", [
    {"vram_limit_gib": 0},
    {"ram_limit_gib": True},
    {"ram_limit_gib": -1},
    {"ssd_offload": "true"},
])
def test_memory_profile_rejects_invalid_resource_limits(memory):
    with pytest.raises(ValidationError):
        Profile(model="model.gguf", memory=memory)


def test_memory_profile_accepts_former_environment_controls():
    memory = {"expert_profile": "routes.bin"}
    overrides = {"vram_headroom_mib": 512}
    profile = Profile(model="model.gguf", memory=memory, dev_overrides=overrides)
    assert profile.memory == memory
    assert profile.dev_overrides == overrides


@pytest.mark.parametrize("memory", [{"expert_profile": ""}, {"vram_headroom_mib": -1}, {"vram_headroom_mib": True}])
def test_memory_profile_rejects_invalid_former_environment_controls(memory):
    with pytest.raises(ValidationError):
        Profile(model="model.gguf", memory=memory)


def test_adaptive_depth_settings_are_recipe_declared():
    from shifter.recipes.types.cuda.configuration import native_speculation_settings

    profile = {"speculative": {"method": "mtp", "adaptive_depth": False, "depth_costs_ms": [0.4, 4, 5, 5.5, 6]}}
    assert native_speculation_settings(profile, adaptive_widths=4)["adaptive_depth"] is False
    with pytest.raises(ValueError, match="unsupported"):
        native_speculation_settings(profile)
    for costs in ([1, 2, 3], [0.4, 4, 5, 5.5, -6], "0.4,4,5,5.5,6"):
        with pytest.raises(ValueError, match="depth_costs_ms"):
            native_speculation_settings({"speculative": {"depth_costs_ms": costs}}, adaptive_widths=4)
    # Another recipe prices as many widths as it declares.
    assert native_speculation_settings({"speculative": {"depth_costs_ms": [1, 2, 3]}}, adaptive_widths=2)
    with pytest.raises(ValueError, match="rounds of 1 to 2 rows"):
        native_speculation_settings(profile, adaptive_widths=2)
