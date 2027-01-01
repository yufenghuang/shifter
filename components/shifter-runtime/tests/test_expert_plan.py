import pytest

from shifter.recipes.types.memory.expert_plan import plan_experts
from shifter.recipes.types.memory.regime import Regime

GIB = 1 << 30


def test_fits_in_vram():
    plan = plan_experts(10 * GIB, 4 * GIB, 16 * GIB, None)
    assert (plan.binding, plan.store_bytes, plan.regime) == ("device", 0, Regime.RESIDENT)


def test_ram_covers_experts_inclusive():
    plan = plan_experts(20 * GIB, 4 * GIB, 16 * GIB, 20 * GIB)
    assert (plan.binding, plan.store_bytes, plan.regime) == ("slots", 0, Regime.INCLUSIVE)
    assert plan_experts(20 * GIB, 4 * GIB, 16 * GIB, 64 * GIB).store_bytes == 0


def test_partial_ram_grant_is_the_store():
    plan = plan_experts(16 * GIB, 4 * GIB, 16 * GIB, 8 * GIB)
    assert (plan.binding, plan.store_bytes, plan.regime) == ("slots", 8 * GIB, Regime.PARTIAL)


def test_block_store_accounts_for_largest_expert_layout():
    plan = plan_experts(10 * GIB, 4 * GIB, 8 * GIB, 16 * GIB, blocks=True, block_store_bytes=12 * GIB)
    assert (plan.binding, plan.store_bytes) == ("slots", 12 * GIB)


def test_block_store_can_share_host_grant_with_streamed_kv():
    plan = plan_experts(10 * GIB, 4 * GIB, 6 * GIB, 16 * GIB, "slots", kv_bytes=3 * GIB,
                        kv_page_bytes=1 << 20, blocks=True, block_store_bytes=12 * GIB)
    assert (plan.store_bytes, plan.kv_binding) == (12 * GIB, "streamed")


def test_partial_coverage_can_require_streamed_kv():
    plan = plan_experts(10 * GIB, 3 * GIB, 7 * GIB, 12 * GIB, "slots", kv_bytes=3 * GIB,
                        kv_page_bytes=1 << 20, expert_ram_grant=7 * GIB)
    assert (plan.store_bytes, plan.kv_binding, plan.regime) == (7 * GIB, "streamed", Regime.PARTIAL)


def test_too_small_raises():
    with pytest.raises(ValueError, match="exceed the granted memory"):
        plan_experts(40 * GIB, 4 * GIB, 16 * GIB, 8 * GIB)
    with pytest.raises(ValueError, match="exceed the granted memory"):
        plan_experts(20 * GIB, 4 * GIB, 16 * GIB, None)


def test_device_policy_never_offloads_and_kv_streams():
    with pytest.raises(ValueError):
        plan_experts(20 * GIB, 4 * GIB, 16 * GIB, 32 * GIB, "device")
    plan = plan_experts(10 * GIB, 4 * GIB, 16 * GIB, 8 * GIB, kv_bytes=4 * GIB, kv_page_bytes=1 << 20)
    assert (plan.binding, plan.kv_binding) == ("slots", "device")


def test_file_tier_lets_the_store_be_smaller_than_the_device_shortfall():
    with pytest.raises(ValueError, match="exceed the granted memory"):
        plan_experts(40 * GIB, 4 * GIB, 16 * GIB, 8 * GIB)
    plan = plan_experts(40 * GIB, 4 * GIB, 16 * GIB, 8 * GIB, file_tier=True)
    assert (plan.binding, plan.store_bytes) == ("slots", 8 * GIB)


@pytest.mark.parametrize("grants, options, named", (
    ((4 * GIB, 8 * GIB), {}, ("6.0 GiB must be on the GPU", "grants 4.0 GiB", "context_size")),
    ((16 * GIB, None), {}, ("26.0 GiB must be on the GPU", "grants 16.0 GiB", "memory.ram_limit_gib")),
    ((16 * GIB, 32 * GIB), {"backing": "device"}, ("26.0 GiB must be on the GPU", "memory.backing.experts: auto")),
    ((8 * GIB, 9 * GIB), {}, ("experts take 20.0 GiB", "RAM left for experts is 9.0 GiB", "memory.ssd_offload")),
))
def test_a_refusal_names_the_short_grant_and_the_setting(grants, options, named):
    with pytest.raises(ValueError, match="exceed the granted memory") as refused:
        plan_experts(20 * GIB, 6 * GIB, *grants, **options)
    assert all(text in str(refused.value) for text in named), refused.value
