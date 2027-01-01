"""Every GPU a model allocates on belongs to it: the cards of its layers and the card of its drafter."""
from types import SimpleNamespace
from uuid import UUID

import pytest

from shifter.configuration import Profile
from shifter.recipes.contracts import Artifact
from shifter.recipes.drafting import Card
from shifter.server import launch

A, B, C, D = (f"{n:08x}-0000-0000-0600-0000000000ab" for n in (0xa1, 0xb2, 0xc3, 0xd4))
CUDA = (UUID(A).hex, UUID(C).hex)


@pytest.fixture(autouse=True)
def cards(monkeypatch):
    monkeypatch.setattr("shifter.recipes.types.cuda.devices.cuda_device_uuids", lambda: CUDA)


def split(*cards, drafter=None):
    stages = tuple(SimpleNamespace(device_uuid=UUID(card).hex, backend="cuda" if card in (A, C) else "sycl") for card in cards)
    speculation = drafter and {"card": Card(UUID(drafter).hex, "cuda" if drafter in (A, C) else "sycl")}
    return SimpleNamespace(runtime_type="layer-split", configuration={"stages": stages, "speculation": speculation})


def alone(card, ordinal=None):
    if ordinal is not None:
        return SimpleNamespace(runtime_type="cuda", configuration={"device": ordinal})
    return SimpleNamespace(runtime_type="sycl", configuration={"device_uuid": card})


CONFLICTS = {
    "a stage on the drafter's card": (split(A, B, drafter=C), split(C, D)),
    "one card for two drafters": (split(A, drafter=D), split(B, C, drafter=D)),
    "a whole model on the drafter's card": (split(A, B, drafter=D), alone(D)),
    "a whole CUDA model, which names an ordinal": (split(A, B, drafter=C), alone(C, 1)),
    "the same card written another way": (split(A, B, drafter=D), alone(D.upper().replace("-", ""))),
    "a stage and a whole model": (split(A, B), alone(B)),
}


@pytest.mark.parametrize("plans", CONFLICTS.values(), ids=CONFLICTS)
@pytest.mark.parametrize("turned", [False, True])
def test_a_card_of_a_split_belongs_to_no_other_model(plans, turned):
    with pytest.raises(ValueError, match="already have an independent preparation"):
        launch.check_split_ownership(plans[::-1] if turned else plans)


def test_parts_of_one_model_may_share_a_card_and_separate_models_have_their_own():
    launch.check_split_ownership([split(A, B, A, drafter=B), split(C, drafter=D)])
    launch.check_split_ownership([alone(D), alone(D), split(A, B, drafter=C)])     # whole models share by their limits
    assert launch.physical_devices(split(A, B, drafter=B)) == {UUID(A).hex, UUID(B).hex}


@pytest.mark.parametrize("turned", [False, True])
def test_a_server_refuses_the_conflict_before_it_loads_anything_and_can_try_again(turned, monkeypatch):
    plans = CONFLICTS["one card for two drafters"]
    prepared, order = [], iter((plans[::-1] if turned else plans) + (plans[0],))

    class Stop(Exception):
        pass

    def activate(devices):
        prepared.append(devices)
        raise Stop

    def resolved(context):
        plan = next(order)
        return SimpleNamespace(**vars(plan), memory_limits=SimpleNamespace(device_bytes=0))
    monkeypatch.setattr(launch, "inspect_artifact", lambda path: Artifact(path, "synthetic", False, {"default": None}, {"serving_name": str(path)}))
    monkeypatch.setattr(launch, "resolve_recipe", resolved)
    monkeypatch.setattr("shifter.recipes.types.cuda.devices.cuda_device_uuids", lambda: CUDA)
    monkeypatch.setattr("shifter.installation.native_components.activate_cuda_backend", activate)
    with pytest.raises(ValueError, match="independent preparation"):
        launch.prepare_profiles([Profile(model="first"), Profile(model="second")])
    assert not prepared
    with pytest.raises(Stop):                   # the refusal left no claim behind
        launch.prepare_profiles([Profile(model="first")])
    assert len(prepared) == 1
