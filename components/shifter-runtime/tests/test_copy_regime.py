import pytest

from shifter.recipes.types.memory.regime import Regime, copy_plan

GiB = 1 << 30
EXPERT = 1_600_000
EXPERTS = 40 * 256        # SQ3_K_XL routed experts: about 15.2 GiB


def test_everything_in_vram_runs_no_offload():
    plan = copy_plan(EXPERTS, EXPERT, 20 * GiB, 8 * GiB)
    assert plan.regime is Regime.RESIDENT and plan.ram_places == 0 and plan.demotion_copies == "none"


def test_ram_that_holds_everything_is_inclusive():
    plan = copy_plan(EXPERTS, EXPERT, 12 * GiB, 64 * GiB)
    assert plan.regime is Regime.INCLUSIVE
    assert plan.ram_places == EXPERTS and plan.ram_duplicates == plan.vram_entries


def test_the_16_8_profile_is_partial_and_needs_no_file():
    plan = copy_plan(EXPERTS, EXPERT, 12_286_607_616, 8 * GiB)
    assert plan.regime is Regime.PARTIAL and plan.file_entries == 0
    assert plan.ram_only == EXPERTS - plan.vram_entries            # RAM holds exactly what VRAM lacks
    assert 0 < plan.ram_duplicates < plan.vram_entries             # and duplicates the coldest of the rest


def test_too_little_memory_puts_the_coldest_in_the_file():
    plan = copy_plan(EXPERTS, EXPERT, 5 * GiB, 8 * GiB)
    assert plan.regime is Regime.EXCLUSIVE and plan.ram_duplicates == 0
    assert plan.vram_entries + plan.ram_places + plan.file_entries == EXPERTS
    assert plan.demotion_copies == "always"


def test_rejects_nonsense():
    with pytest.raises(ValueError):
        copy_plan(0, EXPERT, GiB, GiB)
