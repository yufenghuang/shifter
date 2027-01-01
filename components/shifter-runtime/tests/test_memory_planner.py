from dataclasses import replace

import pytest

from shifter.recipes.types.memory.planner import (
    Backing, Bytes, CacheDemand, Limits, MovableResource, PlacementOption, Reason,
    ResourceDeclaration, candidate_plans, minimum_plan, split_caches, validate_declaration,
)

EXPERTS = MovableResource("experts", 100, 10, False, (
    PlacementOption("resident", Backing.DEVICE, Bytes(100, 0)),
    PlacementOption("host slots", Backing.HOST, Bytes(12, 100), True),
    PlacementOption("file slots", Backing.FILE, Bytes(12, 8)),
))
LOOKUP = MovableResource("lookup", 40, 1, False, (
    PlacementOption("RAM rows", Backing.HOST, Bytes(0, 40), True),
    PlacementOption("file rows", Backing.FILE, Bytes(0, 2)),
))
DECLARATION = ResourceDeclaration(Bytes(10, 1), (EXPERTS, LOOKUP))


def first(declaration, limits):
    return next(candidate_plans(declaration, limits), None)


@pytest.mark.parametrize("limits, experts, lookup", [
    (Limits(Bytes(120, 45), True, False), Backing.DEVICE, Backing.HOST),
    (Limits(Bytes(25, 145), True, False), Backing.HOST, Backing.HOST),
    (Limits(Bytes(25, 49), True, True), Backing.FILE, Backing.HOST),
    (Limits(Bytes(25, 11), False, True), Backing.FILE, Backing.FILE),
])
def test_first_plan_prefers_the_fastest_fitting_placement(limits, experts, lookup):
    plan = first(DECLARATION, limits)
    assert [p.option.backing for p in plan.placements] == [experts, lookup]
    assert plan.minimum.fits(limits.available)


def test_no_plan_when_tiers_are_disabled():
    assert first(DECLARATION, Limits(Bytes(25, 150))) is None


def test_priority_lets_a_resource_choose_first_and_records_the_reason():
    limits = Limits(Bytes(25, 105), True, True)
    assert [p.option.backing for p in first(DECLARATION, limits).placements] == [Backing.HOST, Backing.FILE]
    prioritized = ResourceDeclaration(DECLARATION.resident, DECLARATION.resources, priority=("lookup",))
    plan = first(prioritized, limits)
    assert [p.option.backing for p in plan.placements] == [Backing.FILE, Backing.HOST]
    assert plan.placements[0].reason is Reason.DEVICE_LIMIT
    disabled = first(DECLARATION, Limits(Bytes(25, 11), False, True))
    assert disabled.placements[1].reason is Reason.HOST_DISABLED


def test_a_refused_preferred_plan_is_reported_as_a_preparation_limit():
    plans = candidate_plans(DECLARATION, Limits(Bytes(120, 145), True, True))
    assert next(plans).placements[0].option.binding == "resident"
    # The consumer refused every plan with resident experts.
    following = [plan for plan in plans if plan.placements[0].option.binding != "resident"]
    assert following[0].placements[0].reason is Reason.PREPARATION_CAPACITY


def test_a_plan_without_room_to_be_prepared_is_not_offered():
    needs = {"resident": 30, "host slots": 0, "file slots": 0}
    declared = replace(DECLARATION, preparation=lambda bindings: needs[bindings["experts"]])

    def experts(device):
        return [plan.binding("experts") for plan in candidate_plans(declared, Limits(Bytes(device, 145), True, False))]

    assert experts(139) == ["host slots"]
    assert experts(140) == ["resident", "host slots"]
    # The extra room only decides whether a plan is offered; its bytes and the floors stay the plan's own.
    limits = Limits(Bytes(140, 145), True, False)
    assert first(declared, limits).minimum == first(DECLARATION, limits).minimum
    assert minimum_plan(declared, limits).minimum == minimum_plan(DECLARATION, limits).minimum


def test_minimum_plan_is_the_device_floor():
    assert minimum_plan(DECLARATION, Limits(Bytes(120, 145), True, True)).minimum.device == 22


def test_caches_get_minimums_first_then_value_order():
    caches = (CacheDemand("kv", 25, 60, 2.0), CacheDemand("experts", 0, 70, 1.0))
    assert split_caches(caches, 80) == ({"kv": 60, "experts": 20}, 0)
    reordered = (CacheDemand("kv", 25, 60, 1.0), CacheDemand("experts", 0, 70, 2.0))
    assert split_caches(reordered, 80) == ({"kv": 25, "experts": 55}, 0)
    assert split_caches(caches, 15)[1] == 10


def test_declarations_reject_resources_without_bindings():
    with pytest.raises(ValueError, match="no compatible binding"):
        validate_declaration(ResourceDeclaration(Bytes(), (MovableResource("kv", 1, 1, True, ()),)))
    with pytest.raises(ValueError, match="distinct"):
        validate_declaration(ResourceDeclaration(Bytes(), (EXPERTS, EXPERTS)))


@pytest.mark.parametrize("limits, user, reason", [
    (Limits(Bytes(120, 145), True, True), False, Reason.PREFERRED),
    (Limits(Bytes(120, 145), True, True), True, Reason.USER),
    (Limits(Bytes(25, 145), True, True), False, Reason.DEVICE_LIMIT),
    (Limits(Bytes(25, 145), False, True), False, Reason.DEVICE_LIMIT),
])
def test_every_first_choice_reason(limits, user, reason):
    experts = MovableResource("experts", 100, 10, False, EXPERTS.options, user)
    plan = first(ResourceDeclaration(Bytes(10, 1), (experts,)), limits)
    assert plan.placements[0].reason is reason


def test_skipped_preferred_options_name_their_limit():
    host_first = MovableResource("table", 40, 1, False, (
        PlacementOption("RAM", Backing.HOST, Bytes(0, 40), True),
        PlacementOption("file", Backing.FILE, Bytes(0, 2)),
    ))
    file_first = MovableResource("table", 40, 1, False, (
        PlacementOption("file", Backing.FILE, Bytes(0, 2)),
        PlacementOption("device", Backing.DEVICE, Bytes(40, 0)),
    ))
    assert first(ResourceDeclaration(Bytes(), (host_first,)), Limits(Bytes(0, 10), True, True)) \
        .placements[0].reason is Reason.HOST_LIMIT
    assert first(ResourceDeclaration(Bytes(), (file_first,)), Limits(Bytes(50, 10), True, False)) \
        .placements[0].reason is Reason.FILE_DISABLED
    # The preferred option fits alone but not beside a resource that chose first.
    big = MovableResource("big", 30, 1, False, (PlacementOption("device", Backing.DEVICE, Bytes(30, 0)),))
    shared = MovableResource("shared", 30, 1, False, (
        PlacementOption("device", Backing.DEVICE, Bytes(30, 0)),
        PlacementOption("RAM", Backing.HOST, Bytes(0, 30), True),
    ))
    plan = first(ResourceDeclaration(Bytes(), (big, shared), priority=("big",)), Limits(Bytes(40, 40), True, False))
    assert plan.placements[1].reason is Reason.DEVICE_LIMIT


def test_an_explicit_setting_authorizes_its_own_tier():
    slots_only = MovableResource("experts", 100, 10, False, (EXPERTS.options[1],), user_selected=True)
    plan = first(ResourceDeclaration(Bytes(10, 1), (slots_only,)), Limits(Bytes(25, 145)))
    assert plan.placements[0].option.binding == "host slots" and plan.placements[0].reason is Reason.USER
