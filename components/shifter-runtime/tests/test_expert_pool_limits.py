"""A bounded expert RAM pool is a placement for every card, not only for CUDA."""
import pytest

from shifter.recipes.types.memory.limits import MemoryRequest

POOL = {"vram_limit_gib": 12, "ram_limit_gib": 32, "expert_ram_mib": 9000, "backing": {"experts": "ram"}}


def test_a_single_card_accepts_a_bounded_expert_pool():
    assert MemoryRequest.validate(POOL).ram_gib == 32


@pytest.mark.parametrize("change", [{"vram_limit_gib": None}, {"ram_limit_gib": None}, {"ssd_offload": True}])
def test_a_pool_needs_both_limits_and_no_file_tier(change):
    memory = {k: v for k, v in {**POOL, **change}.items() if v is not None}
    with pytest.raises(ValueError, match="bounded expert RAM pool"):
        MemoryRequest.validate(memory)


def test_partial_preparation_grants_slots_then_fills_them_in_store_order():
    from types import SimpleNamespace

    from shifter.recipes.shifter.qwen4_moe import sycl_weights as intel

    calls = []
    device = SimpleNamespace(prepare_partial_layer=lambda *args: calls.append(args))
    routed = {3: "layer 3", 5: "layer 5"}
    weights = SimpleNamespace(device=device, partial_ready=False, _expert_banks=[[30, 31], [50, 51]],
                              cpu_expert_layers=frozenset({5, 3}), _moe_entry=lambda layer: (0, 0, 256, routed[layer], ()),
                              allocate_decode_cache=calls.append)
    intel.PreparedWeights.prepare_partial(weights, 7)
    assert calls == [7, ([routed[3], routed[5]],)] and weights.partial_ready


@pytest.mark.parametrize("memory", [{"backing": {"kv": "ram"}}, {"backing": {"experts": "ram"}, "vram_limit_gib": 14},
                                    {"backing": {"experts": "slots"}, "ram_limit_gib": 20}, {"backing": {}, "ram_limit_gib": 20}])
def test_a_ram_placement_without_limits_takes_what_is_free(memory):
    scope = dict(host_kv=True, expert_slots=True)
    filled = MemoryRequest.with_free_memory(memory, lambda: (30 << 30, 50 << 30), **scope)
    assert filled["vram_limit_gib"] == memory.get("vram_limit_gib", 30) and filled["ram_limit_gib"] == memory.get("ram_limit_gib", 50)
    assert filled["backing"] == memory["backing"] and MemoryRequest.validate(filled, **scope)


@pytest.mark.parametrize("memory", [{}, {"vram_limit_gib": 12}, {"backing": {"kv": "device"}}, {"backing": {"kv": "ram"}, "ssd_offload": True},
                                    {"backing": {"kv": "ram"}, "vram_limit_gib": 12, "ram_limit_gib": 9}, {k: v for k, v in POOL.items() if k != "ram_limit_gib"}])
def test_other_profiles_keep_their_limits(memory):
    assert MemoryRequest.with_free_memory(memory, lambda: pytest.fail("nothing to look up"), host_kv=True, expert_slots=True) is memory
