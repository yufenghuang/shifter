"""Which files a launch uses: roles, quantizations, siblings, overrides, refusals and replay."""
from dataclasses import replace
from pathlib import Path
import struct

import numpy as np
import pytest

from shifter.recipes import companions as recipes
from shifter.recipes.companions import CompanionSupport, check_replay, resolve_companions
from shifter.recipes.contracts import Artifact, RecipePlan
from shifter.weights.companions import DRAFTER, PROJECTOR, DirectoryListing, DrafterFamily, classify, select_companion, select_target
from test_ggml_projection_codecs import string, write_gguf

QWEN4 = ("Qwen4-35B-A3B-SQ2_K_XL.gguf", "Qwen4-35B-A3B-SQ3_K_XL.gguf", "Qwen4-35B-A3B-SQ4_K_S.gguf",
         "dflash2-Qwen4-35B-A3B-RadixArk-SQ4.gguf", "dflash2-Qwen4-35B-A3B-RadixArk-SQ8.gguf",
         "mmproj-Qwen4-35B-A3B-BF16.gguf", "mmproj-Qwen4-35B-A3B-SQ4.gguf", "mmproj-Qwen4-35B-A3B-SQ8.gguf")
NEMO = ("NemoChonk-Nano-95B-A7B-Preview-SQ3_K_XL.gguf", "NemoChonk-Nano-95B-A7B-Preview-SQ4_K_S.gguf",
        "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", "mmproj-NemoChonk-Nano-95B-A7B-Preview-SQ8.gguf",
        "mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", "mtp-NemoChonk-Nano-95B-A7B-Preview-SQ4.gguf",
        "mtp-NemoChonk-Nano-95B-A7B-Preview-SQ8.gguf")


def header(path, architecture):
    write_gguf(path, [("general.architecture", 8, string(architecture)),
                      ("general.alignment", 4, struct.pack("<I", 32))],
               [("w", (4,), 0, np.zeros(4, np.float32).tobytes())])
    return path


@pytest.fixture
def folder(tmp_path):
    for name in QWEN4:
        role = classify(name).role
        header(tmp_path / name, {DRAFTER: "dflash", PROJECTOR: "clip"}.get(role, "qwen4exp"))
    return tmp_path


CHECKED = []
SUPPORT = CompanionSupport(lambda artifact, companion: CHECKED.append(companion.path.name), frozenset({"dflash2"}),
                           lambda artifact: frozenset({"mtp"}), tower=lambda rows: None)


def resolve(folder, profile=None, name=QWEN4[1], support=SUPPORT):
    path = folder / name
    return resolve_companions(Artifact(path, "qwen4", False, {"default": None}), profile or {}, support, path)


@pytest.mark.parametrize("names,variant,target", [
    (QWEN4, "SQ3_K_XL", QWEN4[1]), (QWEN4, "sq4_k_s", QWEN4[2]), (NEMO, "SQ3_K_XL", NEMO[0]), (NEMO, "SQ4_K_S", NEMO[1])])
def test_a_variant_names_a_target_and_never_a_companion(names, variant, target):
    assert select_target(names, variant) == target


@pytest.mark.parametrize("names,variant", [(QWEN4, "SQ4"), (QWEN4, "SQ8"), (QWEN4, "BF16"), (NEMO, "SQ8"), (NEMO, "BF16"), (QWEN4, None),
                                           (QWEN4[3:], None)])
def test_a_companion_is_not_a_target(names, variant):
    with pytest.raises(ValueError):
        select_target(names, variant)


def test_defaults_and_quantizations():
    assert select_companion(QWEN4, QWEN4[0], DRAFTER, method="dflash2") == QWEN4[3]
    assert select_companion(QWEN4, QWEN4[0], DRAFTER, method="dflash2", quant="sq8") == QWEN4[4]
    assert select_companion(NEMO, NEMO[0], DRAFTER, method="dflash2") is None
    assert classify(select_companion(NEMO, NEMO[0], DRAFTER, method="mtp", quant="SQ8")).quant == "SQ8"
    assert select_companion(QWEN4 + NEMO, NEMO[0], PROJECTOR, quant="BF16") == NEMO[2]     # one directory, two models
    with pytest.raises(ValueError, match="available"):
        select_companion(QWEN4, QWEN4[0], DRAFTER, method="dflash2", quant="SQ6")


def test_siblings_of_a_local_file(folder):
    found = resolve(folder, {"vision": {"enabled": True}})
    assert set(found.files) == {PROJECTOR} and found.profile["vision"]["projector"] == str(folder / QWEN4[5])
    assert "speculative" not in found.profile                           # the target's own MTP stays the default
    found = resolve(folder, {"speculative": {"method": "dflash2", "draft_quant": "SQ8"}})
    assert found.profile["speculative"] == {"method": "dflash2", "draft_model": str(folder / QWEN4[4])}


def test_explicit_paths_win_and_must_fit(folder, tmp_path_factory):
    own = header(tmp_path_factory.mktemp("own") / "mmproj-mine.gguf", "clip")
    assert resolve(folder, {"vision": {"projector": str(own)}}).files[PROJECTOR]["path"] == str(own)
    with pytest.raises(ValueError, match="not a"):
        resolve(folder, {"vision": {"projector": str(folder / QWEN4[3])}})
    with pytest.raises(ValueError, match="does not exist"):
        resolve(folder, {"vision": {"projector": str(folder / "none.gguf")}})
    safetensors = folder / "model.safetensors"
    safetensors.write_bytes(b"x")                                       # an existing local input: its own loader checks it
    found = resolve(folder, {"speculative": {"method": "dflash2", "draft_model": str(safetensors)}})
    assert found.profile["speculative"]["draft_model"] == str(safetensors)


def test_a_missing_file_that_was_asked_for_is_an_error(folder):
    for name in QWEN4[3:]:
        (folder / name).unlink()
    with pytest.raises(ValueError, match="no dflash2 drafter"):
        resolve(folder, {"speculative": {"method": "dflash2"}})
    with pytest.raises(ValueError, match="no vision projector"):
        resolve(folder, {"vision": {"enabled": True}})


def test_a_companion_made_for_another_model_is_refused(folder):
    def refuse(artifact, companion):
        raise ValueError("made for another width")

    support = CompanionSupport(refuse, frozenset({"dflash2"}), lambda artifact: frozenset({"mtp"}), tower=lambda rows: None)
    with pytest.raises(ValueError, match="another width"):
        resolve(folder, {"vision": {"projector": str(folder / QWEN4[5])}}, support=support)
    with pytest.raises(ValueError, match="another width"):
        resolve(folder, {"speculative": {"method": "dflash2"}}, support=support)


@pytest.mark.parametrize("settings", [{}, {"vision": {}}, {"vision": {"enabled": False}}])
def test_images_are_off_unless_asked_for_and_nothing_is_fetched(folder, settings):
    CHECKED.clear()

    class Listing(DirectoryListing):
        def acquire(self, name, startup=None):
            raise AssertionError("fetched a file")

    path = folder / QWEN4[1]
    found = resolve_companions(Artifact(path, "qwen4", False, {"default": None}), settings, SUPPORT, path,
                               listing=Listing(folder, QWEN4))
    assert not CHECKED and not found.files and found.profile["vision"] == {"enabled": False} and "--mmproj auto" in found.reasons[PROJECTOR]
    with pytest.raises(ValueError, match="disabled"):
        resolve(folder, {"vision": {"enabled": False, "projector": "x.gguf"}})


def test_several_candidates_need_a_choice(folder):
    header(folder / "dflash2-Qwen4-35B-A3B-Other-SQ4.gguf", "dflash")
    with pytest.raises(ValueError, match="several"):
        resolve(folder, {"speculative": {"method": "dflash2"}})


def test_a_replay_needs_the_same_files(folder):
    images = {"vision": {"enabled": True}}
    first = resolve(folder, images)
    expected = {role: record["identity"] for role, record in first.files.items()}
    check_replay(expected, resolve(folder, images))
    write_gguf(folder / QWEN4[5], [("general.architecture", 8, string("clip"))], [("w", (8,), 0, bytes(32))])
    with pytest.raises(ValueError, match="different"):
        check_replay(expected, resolve(folder, images))


def test_the_reserve_leaves_room_for_an_encoder():
    from shifter.recipes.placement import offered_cards
    from shifter.runtime.devices import ApiView, build_inventory
    from shifter.runtime.memory_ledger import MemoryLedger

    uuid = "00000000-0300-0000-0000-000000000000"
    GIB = 1 << 30
    inventory = build_inventory([ApiView("hip", 0, "card", "0000:03:00.0", uuid, 0x1002, total_bytes=32 * GIB, free_bytes=31 * GIB)])
    plain, = offered_cards(None, inventory)
    held, = offered_cards(None, inventory, reserves={plain.device_uuid: 2 * GIB})
    assert held.reserved == plain.reserved + 2 * GIB and held.bytes == plain.bytes

    class Native:
        HostLedger = staticmethod(lambda limit: limit)
        device_memory_room = staticmethod(lambda uuid: 31 * GIB)

    class Plan:
        configuration = {"device_uuid": uuid}
        class memory_limits:
            device_bytes = 20 * GIB

    assert MemoryLedger({}, reserves={plain.device_uuid: 2 * GIB}).sycl_gpu(Plan, Native) == 18 * GIB


@pytest.mark.parametrize("target", QWEN4[:3])
@pytest.mark.parametrize("vision", ["BF16", "SQ8", "SQ4"])
@pytest.mark.parametrize("draft", ["SQ8", "SQ4"])
def test_target_drafter_and_vision_are_chosen_independently(folder, target, vision, draft):
    found = resolve(folder, {"speculative": {"method": "dflash2", "draft_quant": draft}, "vision": {"quant": vision}}, target)
    assert found.files[DRAFTER]["name"].endswith(f"-{draft}.gguf") and found.files[PROJECTOR]["name"].endswith(f"-{vision}.gguf")
    assert "quant" not in found.profile["vision"] and "draft_quant" not in found.profile["speculative"]


def test_a_vision_quantization_that_is_asked_for_must_exist(folder):
    with pytest.raises(ValueError, match="SQ2"):
        resolve(folder, {"vision": {"quant": "SQ2"}})
    with pytest.raises(ValueError, match="disabled"):
        resolve(folder, {"vision": {"enabled": False, "quant": "SQ8"}})


def test_a_model_without_room_gets_a_smaller_encoder_and_then_says_what_helps(monkeypatch):
    from types import SimpleNamespace

    from shifter.configuration import Profile
    from shifter.recipes.types.memory.planner import CapacityError
    from shifter.server import launch

    seen = []

    def resolved(profiles, startup, smaller, selections):
        seen.append(dict(smaller))
        return [(profiles[0], SimpleNamespace(configuration={"vision": SimpleNamespace(smaller=1 - smaller.get(0, 0))}, runtime_type="sycl"), "m", {}, [])]

    def activate(devices):
        raise CapacityError("needs 9 GiB")

    monkeypatch.setattr(launch, "_resolve_launches", resolved)
    monkeypatch.setattr("shifter.installation.native_components.activate_cuda_backend", activate)
    with pytest.raises(CapacityError, match="needs 9 GiB.*--vision-quant SQ4"):
        launch.prepare_profiles([Profile(model="m", vision={"enabled": True})])
    assert seen == [{}, {0: 1}]


# --- drafter families: alternative checkpoints of one method

FAMILIES = {"dflash2": (DrafterFamily("dblaze-v4", ("SQ4", "SQ8"), ("DBlaze-V4",)), DrafterFamily("radixark", ("SQ4", "SQ8"), ("Radix Source",)))}
FAMILY_SUPPORT = CompanionSupport(lambda artifact, companion: None, frozenset({"dflash2"}), lambda artifact: frozenset({"mtp"}),
                                  FAMILIES, tower=lambda rows: None)
DBLAZE = "dflash2-Qwen4-35B-A3B-DBlaze-V4-{}.gguf"
RADIX = "dflash2-Qwen4-35B-A3B-RadixArk-{}.gguf"


@pytest.fixture
def both(folder):
    for quant in ("SQ4", "SQ8"):
        header(folder / DBLAZE.format(quant), "dflash")
    return folder


def drafter(folder, support=FAMILY_SUPPORT, **settings):
    return resolve(folder, {"speculative": {"method": "dflash2", **settings}}, support=support)


@pytest.mark.parametrize("asked,name", [
    ({}, DBLAZE.format("SQ4")), ({"draft_family": "auto"}, DBLAZE.format("SQ4")), ({"draft_quant": "SQ8"}, DBLAZE.format("SQ8")),
    ({"draft_family": "dblaze-v4", "draft_quant": "SQ8"}, DBLAZE.format("SQ8")), ({"draft_family": "RadixArk"}, RADIX.format("SQ4")),
    ({"draft_family": "radixark", "draft_quant": "SQ8"}, RADIX.format("SQ8"))])
def test_a_family_and_a_quantization_choose_the_drafter(both, asked, name):
    found = drafter(both, **asked)
    record = found.files[DRAFTER]
    assert record["name"] == name and f"{record['family']}-{record['quant']}.gguf" == name.lower().removeprefix("dflash2-qwen4-35b-a3b-").replace("sq", "SQ")
    assert found.profile["speculative"] == {"method": "dflash2", "draft_model": str(both / name)}      # the engine sees a file, not a choice


def test_a_folder_with_the_older_family_alone_works_as_before(folder):
    assert drafter(folder).files[DRAFTER]["name"] == RADIX.format("SQ4") and drafter(folder).files[DRAFTER]["family"] == "radixark"
    with pytest.raises(ValueError, match="no dblaze-v4 dflash2 file; available: .*RadixArk-SQ4"):
        drafter(folder, draft_family="dblaze-v4")


def test_nothing_that_was_asked_for_is_replaced(both):
    (both / DBLAZE.format("SQ8")).unlink()
    with pytest.raises(ValueError, match="no dblaze-v4 dflash2 file in SQ8"):
        drafter(both, draft_family="dblaze-v4", draft_quant="SQ8")
    with pytest.raises(ValueError, match="come in SQ4, SQ8, not SQ6"):
        drafter(both, draft_family="radixark", draft_quant="SQ6")
    with pytest.raises(ValueError, match="unknown to this model; it reads dblaze-v4, radixark"):
        drafter(both, draft_family="other")
    for setting in ({"draft_family": "radixark"}, {"draft_quant": "SQ4"}):
        with pytest.raises(ValueError, match="already names"):
            drafter(both, draft_model=str(both / RADIX.format("SQ4")), **setting)
    for method in ("mtp", "none"):
        with pytest.raises(ValueError, match="separate drafter"):
            resolve(both, {"speculative": {"method": method, "draft_family": "radixark"}}, support=FAMILY_SUPPORT)
    with pytest.raises(ValueError, match="unknown to this model"):          # a recipe that declares no families
        drafter(both, support=SUPPORT, draft_family="radixark")


def test_a_path_brings_its_own_family_and_a_new_family_does_not_displace_a_known_one(both):
    path = both / RADIX.format("SQ8")
    assert drafter(both, draft_model=str(path)).files[DRAFTER]["family"] == "radixark"
    header(both / "dflash2-Qwen4-35B-A3B-Fresh-SQ4.gguf", "dflash")
    assert drafter(both).files[DRAFTER]["name"] == DBLAZE.format("SQ4")
    renamed = header(both / "mine.gguf", "dflash")
    assert drafter(both, draft_model=str(renamed)).files[DRAFTER]["family"] is None


def test_a_file_named_after_another_family_than_it_holds_is_refused(both):
    write_gguf(both / DBLAZE.format("SQ4"), [("general.architecture", 8, string("dflash")), ("general.name", 8, string("Radix Source")),
                                         ("general.alignment", 4, struct.pack("<I", 32))], [("w", (4,), 0, np.zeros(4, np.float32).tobytes())])
    with pytest.raises(ValueError, match="holds a radixark drafter"):
        drafter(both)


@pytest.mark.parametrize("value,asked,name", [
    ("owner/drafts", {}, DBLAZE.format("SQ4")), ("owner/drafts:SQ8", {}, DBLAZE.format("SQ8")), ("owner/drafts", {"draft_family": "radixark"}, RADIX.format("SQ4")),
    ("owner/drafts:SQ8", {"draft_family": "radixark", "draft_quant": "SQ8"}, RADIX.format("SQ8")), ("owner/drafts:SQ8", {"draft_quant": "SQ4"}, None)])
def test_a_repository_gives_one_file_and_downloads_no_other(both, monkeypatch, value, asked, name):
    taken = []

    class Repository(DirectoryListing):
        def acquire(self, chosen, startup=None):
            taken.append(chosen)
            return super().acquire(chosen, startup)
    names = tuple(path.name for path in both.iterdir())
    monkeypatch.setattr("shifter.weights.hub.list_hub_files", lambda repository, *_: Repository(both, names))
    if name is None:
        with pytest.raises(ValueError, match="names SQ8, and the settings ask for SQ4"):
            drafter(both, draft_model=value, **asked)
        return
    assert drafter(both, draft_model=value, **asked).files[DRAFTER]["name"] == name and taken == [name]


def test_the_method_without_a_file_takes_no_notice_of_automatic(both):
    found = resolve(both, {"speculative": {"method": "mtp", "draft_family": "auto"}}, support=FAMILY_SUPPORT)
    assert found.profile["speculative"] == {"method": "mtp"} and DRAFTER not in found.files


def test_qwen4_prefers_dblaze_and_reads_both():
    from shifter.recipes.shifter.qwen4_moe.companions import COMPANIONS

    assert [(family.name, family.quants) for family in COMPANIONS.families["dflash2"]] == [("dblaze-v4", ("SQ4", "SQ8")), ("radixark", ("SQ4", "SQ8"))]


# --- the automatic choice: the recipe's order, by files and by memory

from types import SimpleNamespace  # noqa: E402

from shifter.recipes.companions import AutomaticChoice  # noqa: E402
from shifter.recipes.shifter.qwen4_moe.companions import automatic_methods  # noqa: E402

TARGET = QWEN4[1]
AUTOMATIC = CompanionSupport(lambda artifact, companion: None, frozenset({"dflash2"}), lambda artifact: frozenset({"mtp"}),
                             FAMILIES, tower=lambda rows: None, automatic=automatic_methods)


def selection(support=AUTOMATIC, **profile):
    return AutomaticChoice.of(None, profile, support)


def plans(**profile):
    found = selection(**profile)
    return found and [(plan.method, plan.resident) for plan in found.plans]


def test_an_open_method_is_dflash2_then_mtp_then_ordinary():
    order = [("dflash2", False), ("mtp", False), ("none", False)]
    assert plans() == plans(speculative={"method": "auto"}) == plans(speculative={"draft_family": "auto", "max_tokens": 5}) == order
    held = [("dflash2", True), ("mtp", True), *order]          # memory outside the GPU is allowed: first with none of it
    assert plans(memory={"ram_limit_gib": 24}) == plans(memory={"ssd_offload": True}) == held
    assert plans(memory={"ram_limit_gib": 24, "backing": {"experts": "ram"}}) == order         # the user placed the experts
    assert plans(speculative={"mtp_draft_head": "full"}) == plans(speculative={"max_tokens": 8}) == [("mtp", False), ("none", False)]


@pytest.mark.parametrize("asked", [{"method": "mtp"}, {"method": "dflash2"}, {"method": "none"}, {"draft_model": "x.gguf"}, {"draft_family": "radixark"},
                                   {"draft_quant": "SQ8"}, {"max_tokens": 0}])
def test_a_choice_of_the_user_is_not_followed_by_another(asked):
    assert selection(speculative=asked) is None
    assert selection(support=SUPPORT) is None          # nor does a recipe without a preference get one


def test_the_automatic_drafter_is_the_preferred_file_and_no_other(both):
    chosen = selection()
    found = resolve_companions(None, {}, AUTOMATIC, both / TARGET, choice=chosen)
    assert found.files[DRAFTER]["name"] == DBLAZE.format("SQ4") and found.profile["speculative"]["method"] == "dflash2"
    assert found.record()["automatic"] == {"method": "dflash2", "refused": []}
    (both / DBLAZE.format("SQ4")).unlink()             # SQ8 and the older family are the user's to choose
    with pytest.raises(ValueError, match="no dblaze-v4 dflash2 file in SQ4") as error:
        resolve_companions(None, {}, AUTOMATIC, both / TARGET, choice=chosen)
    assert chosen.refuse(error.value)
    found = resolve_companions(None, {}, AUTOMATIC, both / TARGET, choice=chosen)
    assert found.profile["speculative"] == {"method": "mtp"} and DRAFTER not in found.files
    assert "no dblaze-v4" in found.record()["automatic"]["refused"][0]["why"]


def test_a_broken_download_of_the_automatic_drafter_is_a_reason_and_of_a_chosen_one_an_error(both):
    class Broken(DirectoryListing):
        def acquire(self, name, startup=None):
            raise RuntimeError("the connection broke")
    listing = Broken(both, tuple(path.name for path in both.iterdir() if "mmproj" not in path.name))
    with pytest.raises(LookupError, match="connection broke"):
        resolve_companions(None, {}, AUTOMATIC, both / TARGET, listing=listing, choice=selection())
    with pytest.raises(RuntimeError, match="connection broke"):
        resolve_companions(None, {"speculative": {"method": "dflash2"}}, AUTOMATIC, both / TARGET, listing=listing)


def test_a_chosen_drafter_brings_its_method(both):
    for asked in ({"draft_family": "radixark"}, {"draft_model": str(both / RADIX.format("SQ4"))}):
        found = resolve_companions(None, {"speculative": asked}, AUTOMATIC, both / TARGET)
        assert found.files[DRAFTER]["name"] == RADIX.format("SQ4") and found.profile["speculative"]["method"] == "dflash2"


def test_a_resident_plan_keeps_the_model_in_vram_and_the_last_one_drops_drafter_settings():
    chosen = selection(memory={"ram_limit_gib": 24}, speculative={"verify_width": 4})
    asked = {"memory": {"ram_limit_gib": 24}, "speculative": {"verify_width": 4}}
    assert chosen.apply(asked)["memory"] == {"ram_limit_gib": 24, "backing": {"experts": "device", "kv": "device"}}
    while chosen.following:
        chosen.refuse("no room")
        assert chosen.plan.resident or chosen.apply(asked)["memory"] == asked["memory"]
    assert chosen.apply(asked)["speculative"] == {"method": "none"} and not chosen.refuse("no room")
    assert asked == {"memory": {"ram_limit_gib": 24}, "speculative": {"verify_width": 4}}


@pytest.fixture
def launches(both, monkeypatch):
    """`attempt(fits, **profile)`: what the launch prepares where only ``fits(settings, vision)`` has room."""
    from shifter.configuration import Profile
    from shifter.recipes.types.memory.planner import CapacityError
    from shifter.server import launch

    def attempt(fits, **settings):
        seen = []

        def planned(context):
            images = {"vision": object()} if context.profile.get("vision", {}).get("enabled") else {}
            return RecipePlan("r", "sycl", "m", {"default": None}, {"profile": context.profile, **images}, {}, None)

        def activate(devices):
            settings, images = seen[-1]
            if not fits(settings, images):
                raise CapacityError("needs 9 GiB")
            raise KeyboardInterrupt

        real = launch._resolve_launches

        def recorded(*args):
            rows = list(real(*args))
            config = rows[0][1].configuration
            seen.append((config["profile"], "vision" in config))
            recorded.last = config
            return rows
        artifact = SimpleNamespace(path=both / TARGET, architecture="qwen4", modes={"default": None}, metadata={"config": {"mtp_draft_layers": 1}})
        monkeypatch.setattr(launch, "inspect_artifact", lambda path: artifact)
        monkeypatch.setattr(launch, "support_for", lambda *_: AUTOMATIC)
        monkeypatch.setattr(launch, "choose_card", lambda context, _: context)
        monkeypatch.setattr(launch, "resolve_recipe", planned)
        monkeypatch.setattr(launch, "_place_vision", lambda companions, support, context, plan, smaller: (context, plan))
        monkeypatch.setattr(launch, "_resolve_launches", recorded)
        monkeypatch.setattr("shifter.installation.native_components.activate_cuda_backend", activate)
        try:
            with pytest.raises((KeyboardInterrupt, CapacityError)) as end:
                launch.prepare_profiles([Profile(model=str(both / TARGET), **settings)])
        finally:
            monkeypatch.setattr(launch, "_resolve_launches", real)
        steps = [(profile["speculative"]["method"], profile.get("memory", {}).get("backing", {}).get("experts", "auto"), images) for profile, images in seen]
        return steps, end.type is KeyboardInterrupt, recorded.last["companions"]
    return attempt


def test_memory_moves_the_automatic_choice_and_says_why(launches):
    method = lambda profile: profile["speculative"]["method"]  # noqa: E731
    steps, ran, _ = launches(lambda profile, images: True)
    assert ran and steps == [("dflash2", "auto", False)]
    steps, ran, record = launches(lambda profile, images: method(profile) != "dflash2")
    assert ran and [step[0] for step in steps] == ["dflash2", "mtp"] and record["automatic"]["refused"] == [{"plan": "dflash2", "why": "needs 9 GiB"}]
    # a model that fits with its MTP weights stays in VRAM; one that does not is offloaded with the preferred drafter
    steps, ran, _ = launches(lambda profile, images: method(profile) == "mtp", memory={"ram_limit_gib": 24})
    assert ran and steps == [("dflash2", "device", False), ("mtp", "device", False)]
    steps, ran, _ = launches(lambda profile, images: "backing" not in profile["memory"], memory={"ram_limit_gib": 24})
    assert ran and steps[-1] == ("dflash2", "auto", False) and len(steps) == 3
    steps, ran, _ = launches(lambda profile, images: False)
    assert not ran and [step[0] for step in steps] == ["dflash2", "mtp", "none"]


LONG = CompanionSupport(lambda artifact, companion: None, frozenset({"dflash2"}), lambda artifact: frozenset({"mtp"}),
                        FAMILIES, tower=lambda rows: None, automatic=automatic_methods, contexts=lambda artifact: (262144, 8192))


def test_an_open_context_is_the_longest_that_leaves_the_model_and_its_drafter_in_vram():
    plans = lambda **profile: list(dict.fromkeys((plan.method, plan.resident, plan.context) for plan in AutomaticChoice.of(None, profile, LONG).plans))  # noqa: E731
    assert plans() == [(method, False, context) for method in ("dflash2", "mtp", "none") for context in (262144, 8192)]
    assert plans(memory={"ram_limit_gib": 24}) == [*((method, True, context) for method in ("dflash2", "mtp") for context in (262144, 8192)),
                                                   ("dflash2", False, None), ("mtp", False, None), ("none", False, None)]
    assert plans(speculative={"method": "mtp"}) == [(None, False, 262144), (None, False, 8192)]           # the method stays the user's
    assert plans(context_size=4096) == [("dflash2", False, None), ("mtp", False, None), ("none", False, None)]
    assert AutomaticChoice.of(None, {"context_size": 4096, "speculative": {"method": "none"}}, LONG) is None
    # experts that the user put into RAM want the VRAM that a long context would take
    assert AutomaticChoice.of(None, {"memory": {"ram_limit_gib": 24, "backing": {"experts": "ram"}}, "speculative": {"method": "mtp"}}, LONG) is None


def test_no_context_is_longer_than_the_model():
    from shifter.recipes.shifter.qwen4_moe.companions import automatic_contexts

    of = lambda limit: automatic_contexts(SimpleNamespace(metadata={"config": {"max_position_embeddings": limit}}))  # noqa: E731
    assert of(1 << 20) == (262144, 131072, 65536, 32768, 16384, 8192) and of(32768) == (32768, 16384, 8192) and of(4096) == (4096,)


def test_a_missing_drafter_does_not_shorten_the_context():
    chosen = AutomaticChoice.of(None, {}, LONG)
    assert chosen.shorter and chosen.refuse_method("no file") and (chosen.plan.method, chosen.plan.context) == ("mtp", 262144)
    assert chosen.record() == {"method": "mtp", "context_size": 262144, "refused": [{"plan": "dflash2 with a context of 262,144", "why": "no file"}]}
    assert chosen.refuse("no room") and chosen.refuse("no room") and chosen.plan.context == 8192 and chosen.apply({})["context_size"] == 8192 and not chosen.shorter


def test_an_explicit_method_fails_where_it_does_not_fit(launches):
    for method in ("dflash2", "mtp"):
        steps, ran, record = launches(lambda profile, images: False, speculative={"method": method})
        assert not ran and [step[0] for step in steps] == [method] and "automatic" not in record


def test_images_that_were_asked_for_stay(launches, both):
    header(both / "mmproj-Qwen4-35B-A3B-SQ4.gguf", "clip")
    steps, ran, _ = launches(lambda profile, images: not images, vision={"quant": "SQ4"})
    assert not ran and [(method, images) for method, _, images in steps] == [("dflash2", True), ("mtp", True), ("none", True)]


def test_a_drafter_is_worth_more_than_a_long_context_or_quick_prompts():
    """Four cards of 8 GB hold DFlash2 beside prompt pieces of 1,024 tokens: a floor of 2,048 left them ordinary decoding, 97 tok/s for 220."""
    artifact = SimpleNamespace(metadata={"config": {"mtp_draft_layers": 1}})
    support = replace(LONG, contexts=lambda artifact: (262144, 65536, 8192))
    plans = AutomaticChoice.of(artifact, {}, support).plans
    ladder = [(262144, 2048), (65536, 2048), (262144, 1024), (65536, 1024), (8192, 1024)]
    assert [(plan.context, plan.chunk) for plan in plans if plan.method == "dflash2"] == ladder == [(plan.context, plan.chunk) for plan in plans[5:10]]
    assert (plans[-1].method, plans[-1].context, plans[-1].chunk) == ("none", 8192, 0)              # the last plan takes what there is

    choice = AutomaticChoice.of(artifact, {}, support)
    while choice.plan.chunk != 1024:
        choice.refuse("no room")
    assert choice.plan.method == "dflash2" and choice.apply({})["least_prompt_chunk"] == 1024
    assert choice.outcome() is None and str(choice.plan) == "dflash2 with a context of 262,144 and prompt pieces from 1,024"


def test_the_cuda_build_is_chosen_before_an_encoder_is_placed(both, monkeypatch):
    """The first import of the native module decides for the process: a Blackwell card would run the portable code."""
    from shifter.configuration import Profile
    from shifter.server import launch

    order = []
    artifact = SimpleNamespace(path=both / TARGET, architecture="qwen4", modes={"default": None}, metadata={"config": {"mtp_draft_layers": 1}})
    plan = RecipePlan("r", "cuda", "m", {"default": None}, {"device": 1}, {}, None)
    monkeypatch.setattr(launch, "resolve_companions", lambda *_, **__: SimpleNamespace(profile={"vision": {"enabled": True}}))
    monkeypatch.setattr(launch, "choose_card", lambda context, _: context)
    monkeypatch.setattr(launch, "resolve_recipe", lambda context: plan)
    monkeypatch.setattr(launch, "_place_vision", lambda *args: order.append("vision") or (args[2], args[3]))
    monkeypatch.setattr("shifter.recipes.types.native_runtime.device_uuids", lambda runtime: ("a", "b", "c"))
    monkeypatch.setattr("shifter.installation.native_components.activate_cuda_backend", lambda cards: order.append(set(cards)))
    for alone, cards in ((True, {1}), (False, {0, 1, 2})):
        order.clear()
        launch._resolve_model(Profile(model="m"), {}, artifact, None, None, 0, None, alone=alone)
        assert order == [cards, "vision"]
