"""A setting that an engine would pass over in silence is refused by name (recipes/resolution.py: check_settings)."""
from types import SimpleNamespace

import pytest

from shifter.recipes.resolution import check_settings

ENGINE = SimpleNamespace(id="tide", settings={"scheduling": ("max_sequences",), "memory": ("cpu_experts",), "memory.backing": ("kv",)})


@pytest.mark.parametrize("profile, named", [
    ({"memory": {"preempt": True}}, "memory.preempt"),
    ({"memory": {"backing": {"mtp_experts": "ram"}}}, "memory.backing.mtp_experts"),
    ({"region_bindings": {"engine.prefill": "x"}}, "region_bindings.engine.prefill"),
    ({"kernel_bindings": {"attention": "x"}, "sampling_backend": "native"}, "kernel_bindings.attention, sampling_backend"),
    ({"scheduling": {"max_output_rows": 2}}, "scheduling.max_output_rows")])
def test_what_nobody_reads_is_refused_by_name(profile, named):
    with pytest.raises(ValueError, match=f"^tide does not support {named}$"):
        check_settings(ENGINE, profile)
    check_settings(SimpleNamespace(id="other"), profile)        # a recipe that checks its profile itself


def test_what_is_read_and_what_asks_for_nothing_passes():
    check_settings(ENGINE, {"scheduling": {"max_sequences": 4, "max_output_rows": None}, "sampling_backend": "auto",
                            "memory": {"vram_limit_gib": 8, "cpu_experts": True, "preempt": False, "backing": {"kv": "ram", "mtp_experts": "auto"}}})


def test_the_intel_engine_says_what_it_reads():
    from shifter.recipes.shifter.qwen4_moe.sycl import Qwen4SyclRecipe

    with pytest.raises(ValueError, match="memory.expert_file_io"):
        check_settings(Qwen4SyclRecipe(), {"memory": {"expert_file_io": "direct"}})
