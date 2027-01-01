"""Which GPU a model without a layer split runs on: one rule for every vendor."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from shifter.recipes import card
from shifter.recipes.contracts import RecipeContext
from shifter.runtime.devices import ApiView, build_inventory

GIB = 2**30
RECIPES = [SimpleNamespace(id=f"m/{name}", runtime_type=name, priority=priority, supports=lambda context: True)
           for name, priority in (("cuda", 100), ("hip", 70), ("sycl", 80), ("layer-split", 10))]
NVIDIA, AMD, INTEL = 0x10DE, 0x1002, 0x8086


def view(api, ordinal, vendor, bus, gib, **more):
    return ApiView(api, ordinal, f"{api} card", pci=f"0000:{bus:02x}:00.0", uuid=f"{bus:032x}", vendor_id=vendor, total_bytes=gib * GIB, **more)


@pytest.fixture
def machine(monkeypatch):
    """The cards of a machine whose installation has every backend; HIP runs on what `amd_ok` lists."""
    monkeypatch.setattr(card, "installed", lambda backend: True)
    state = SimpleNamespace(views=[], amd_ok={0, 1}, asked=[])
    module = SimpleNamespace(device_capabilities=lambda ordinal: {"compatible": ordinal in state.amd_ok})
    monkeypatch.setattr("shifter.recipes.types.native_runtime.native_module", lambda runtime: module)

    def choose(**profile):
        def find(apis=None):
            state.asked.append(apis)
            return build_inventory([v for v in state.views if apis is None or v.api in apis], unavailable={})
        result = card.choose_card(RecipeContext(SimpleNamespace(), profile, Path()), RECIPES, find).profile
        return {key: result[key] for key in ("recipe", "device", "device_uuid") if key in result}

    state.choose = choose
    return state


def test_each_vendor_alone_is_found_without_a_profile(machine):
    machine.views = [view("hip", 0, AMD, 3, 32)]
    assert machine.choose() == {"recipe": "m/hip", "device": 0}
    machine.views = [view("level_zero", 0, INTEL, 4, 32)]
    assert machine.choose() == {"recipe": "m/sycl", "device_uuid": f"{4:032x}"}
    machine.views = [view("cuda", 0, NVIDIA, 5, 24)]
    assert machine.choose() == {"recipe": "m/cuda", "device": 0}


def test_the_largest_supported_card_wins_and_the_first_of_equal_ones(machine):
    machine.views = [view("cuda", 0, NVIDIA, 1, 8), view("hip", 0, AMD, 3, 32), view("level_zero", 0, INTEL, 4, 32)]
    assert machine.choose()["recipe"] == "m/hip"
    machine.amd_ok = set()                      # an AMD card without kernels in this installation
    assert machine.choose()["recipe"] == "m/sycl"
    machine.views = [view("cuda", 0, NVIDIA, 9, 24), view("cuda", 1, NVIDIA, 1, 24), view("level_zero", 0, INTEL, 4, 64, kind="integrated")]
    assert machine.choose() == {"recipe": "m/cuda", "device": 0}


@pytest.mark.parametrize("selector", ["0000:07:00.0", "cuda:1", f"{7:032x}"])
def test_a_named_card_brings_its_backend(machine, selector):
    machine.views = [view("cuda", 0, NVIDIA, 1, 48), view("cuda", 1, NVIDIA, 7, 24), view("hip", 0, AMD, 3, 32)]
    assert machine.choose(device_uuid=selector) == {"recipe": "m/cuda", "device": 1}
    assert machine.choose(device_uuid=selector, recipe="m/cuda") == {"recipe": "m/cuda", "device": 1}
    with pytest.raises(ValueError, match="does not run on"):
        machine.choose(device_uuid=selector, recipe="m/hip")


def test_a_named_recipe_opens_only_its_own_driver(machine):
    machine.views = [view("cuda", 0, NVIDIA, 1, 48), view("hip", 0, AMD, 3, 32)]
    assert machine.choose(recipe="m/hip") == {"recipe": "m/hip", "device": 0} and machine.asked == [("hip",)]


def test_an_index_is_a_cuda_index_as_before(machine):
    assert machine.choose(device=2) == {"recipe": "m/cuda", "device": 2} and machine.asked == []
    machine.views = [view("cuda", 0, NVIDIA, 1, 48), view("cuda", 1, NVIDIA, 7, 24)]
    assert machine.choose(device=0, device_uuid="cuda:1") == {"recipe": "m/cuda", "device": 1}          # the identity decides


def test_a_split_is_left_alone_and_no_card_says_why(machine):
    assert machine.choose(layer_split={"stages": "auto"}) == {}
    machine.views, machine.amd_ok = [view("hip", 0, AMD, 3, 32)], set()
    with pytest.raises(ValueError, match="no GPU here can run this model.*no kernels for its architecture"):
        machine.choose()
