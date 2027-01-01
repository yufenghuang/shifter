"""A short first request sizes the expert cache. The long prompt and the drafted rounds after it must still fit the grant."""
from types import SimpleNamespace

import pytest

from shifter.recipes.shifter.qwen4_moe import sycl as intel, sycl_weights as intel_weights

MIB, GIB = 1 << 20, 1 << 30
PACK = 5 * MIB
LAYERS, EXPERTS = 40, 256


class Device:
    """The buffer budget of a native store: what is live, its peak, and idle scratch that a later step takes again."""

    def __init__(self, limit, live):
        self.limit, self.live, self.peak, self.idle, self.cache = limit, live, live, 0, 0

    def allocate(self, size):
        if size > self.limit - self.live:
            raise RuntimeError("SYCL buffer would exceed the configured GPU budget")
        self.live += size
        self.peak = max(self.peak, self.live)

    def scratch(self, size):
        self.allocate(max(0, size - self.idle))
        self.idle = max(self.idle, size)

    def statistics(self):
        return {"device_buffer_peak_bytes": self.peak, "scratch_device_bytes": self.idle, "scratch_cached_bytes": self.idle + 700 * MIB}

    def moe_pack_bytes(self, count, routed, shared):
        return PACK

    def prepare_cpu_expert_activations(self):
        pass

    def configure_expert_cache(self, quota, *rest):
        self.cache = quota


def engine(module, weights_module, program_type, limit_gib):
    device = Device(limit_gib * GIB, 5 * GIB)
    weights = object.__new__(weights_module.PreparedWeights)
    weights.__dict__.update(
        device=device, device_budget=device.limit, expert_bytes=22 * GIB, expert_store_bytes=0, planned_cache=True, strict_partial=False,
        decode_cache_allocated=False, offload_parameters=None, expert_staging_slots=8, owned_layers=None, qsa_pages=0, qsa_page_bytes=0,
        reader=SimpleNamespace(config={"num_experts": EXPERTS, "num_hidden_layers": LAYERS}))
    weights._moe_entry = lambda layer, base=None: (0, 0, EXPERTS, (), ())
    program = object.__new__(program_type)
    program.weights = weights
    return program, device


ENGINE = intel, intel_weights, intel.SyclProgram


def first_grant(program, device, prompt_scratch):
    """The first request's prompt, then its first decode step, which sizes the cache from what is left."""
    device.scratch(prompt_scratch)
    program.weights.allocate_decode_cache(program._later_workspace_bytes(192 * MIB))
    device.allocate(device.cache * program.weights.expert_bytes // EXPERTS)


@pytest.mark.parametrize("first", (64 * MIB, 3 * GIB), ids=("short", "long"))
def test_a_long_prompt_and_drafted_rounds_fit_whatever_came_first(first):
    program, device = engine(*ENGINE, 24)
    first_grant(program, device, first)
    device.allocate(LAYERS * PACK)              # the packs of the fused decode, on the first steps
    device.scratch(3 * GIB)                     # a prompt of whole chunks
    assert device.live <= device.limit
    # Scratch that is idle already is not reserved again: at most the steps' own 192 MiB and part of an expert stay free.
    assert device.limit - device.live < 192 * MIB + 22 * GIB // EXPERTS + 32 * MIB


def test_the_native_sycl_prefill_reserves_its_own_share_once():
    program, device = engine(*ENGINE, 24)
    program.weights.external_prefill_bytes = 4 * GIB
    first_grant(program, device, 64 * MIB)
    device.allocate(LAYERS * PACK)
    device.allocate(4 * GIB - 64 * MIB)
    assert device.limit - device.live < 192 * MIB + 22 * GIB // EXPERTS + 32 * MIB


def test_a_step_beyond_the_grant_allocates_nothing():
    program, device = engine(*ENGINE, 24)
    first_grant(program, device, 64 * MIB)
    before = device.live
    with pytest.raises(RuntimeError, match="exceed the configured GPU budget"):
        device.scratch(8 * GIB)
    assert device.live == before


@pytest.mark.parametrize("reserved, used, expected_mib", ((0, 0, 20096), (847, 0, 19249), (0, 1000, 19096)))
def test_the_driver_headroom_stays_beside_what_shares_the_card(monkeypatch, reserved, used, expected_mib):
    """An encoder's reserve once used up the headroom: the card then held more than memory.vram_limit_gib."""
    from types import SimpleNamespace
    from shifter.recipes.shifter.qwen4_moe import weight_layout as layout

    monkeypatch.setattr(layout, "expert_planes", lambda *_: {})
    reader = SimpleNamespace(config={"layer_types": ["full_attention"], "num_hidden_layers": 1})
    ledger = SimpleNamespace(limit=(20480 - reserved) << 20, used=used << 20)
    plan = layout.plan_offload(reader, [], {}, {"vram_limit_gib": 20}, 0, 1, host_layers={"experts": (0,)}, device_ledger=ledger)
    assert plan.device_bytes == expected_mib << 20
