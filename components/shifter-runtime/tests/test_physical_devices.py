"""One physical GPU is one resource owner, however many APIs expose it."""
import pytest

from shifter.runtime.devices import ApiView, build_inventory, discover, pci_address, pcie_link

A = "b6678f7a-8dc7-2233-1a8c-f86423406257"
B = "11111111-2222-3333-4444-555555555555"


def view(api, ordinal, pci, uuid=None, **facts):
    facts.setdefault("vendor_id", 0x10DE)
    facts.setdefault("total_bytes", 48 << 30)
    return ApiView(api, ordinal, "card", pci=pci, uuid=uuid, **facts)


def test_two_apis_of_one_card_share_one_owner():
    inventory = build_inventory([
        view("cuda", 0, "0000:0C:00.0", A, total_bytes=47 << 30),
        view("hip", 3, "0000:0c:00.0", A.replace("-", ""), free_bytes=40 << 30),
    ])
    (device,) = inventory
    assert device.apis == ("cuda", "hip") and device.vendor == "nvidia"
    assert inventory.resolve("cuda:0") is inventory.resolve("hip:3") is inventory.resolve(f"GPU-{A}") is device
    assert inventory.resolve("00000000:0C:00.0".lower()) is device
    assert device.total_bytes == 47 << 30 and device.free_bytes == 40 << 30


def test_identical_cards_stay_distinct_and_ordinals_follow_their_own_api():
    inventory = build_inventory([
        view("cuda", 0, "0000:41:00.0", A), view("cuda", 1, "0000:01:00.0", B),
        view("hip", 0, "0000:01:00.0", B), view("hip", 1, "0000:41:00.0", A),
    ])
    assert len(inventory) == 2 and len({d.key for d in inventory}) == 2
    assert inventory.resolve("cuda:0") is inventory.resolve("hip:1")
    assert inventory.resolve("cuda:0") is not inventory.resolve("cuda:1")


def test_apis_may_spell_one_card_with_different_uuids():
    inventory = build_inventory([view("hip", 0, "0000:03:00.0", B, vendor_id=0x1002),
                                 view("level_zero", 0, "0000:03:00.0", A, vendor_id=0x1002)])
    assert len(inventory) == 1 and inventory.resolve(A) is inventory.resolve(B)


def test_a_view_without_an_address_joins_by_uuid_only():
    inventory = build_inventory([view("hip", 0, "0000:01:00.0", A), view("level_zero", 0, None, A),
                                 view("level_zero", 1, None, B)])
    assert [d.apis for d in inventory] == [("hip", "level_zero"), ("level_zero",)]


def test_a_shared_uuid_is_ambiguous_not_merged():
    inventory = build_inventory([view("hip", 0, "0000:01:00.0", A), view("hip", 1, "0000:02:00.0", A)])
    assert len(inventory) == 2
    with pytest.raises(ValueError, match="several GPUs"):
        inventory.resolve(A)
    with pytest.raises(ValueError, match="names several GPUs"):
        build_inventory([view("hip", 0, "0000:01:00.0", A), view("hip", 1, "0000:02:00.0", A),
                         view("cuda", 0, None, A)])


@pytest.mark.parametrize("views", [
    [view("hip", 0, "0000:01:00.0", vendor_id=0x10DE), view("cuda", 0, "0000:01:00.0", vendor_id=0x1002)],
    [view("cuda", 0, "0000:01:00.0"), view("cuda", 1, "0000:01:00.0")],
])
def test_contradictory_reports_are_refused(views):
    with pytest.raises(ValueError):
        build_inventory(views)


def test_capability_checks_use_features_not_model_names():
    (device,) = build_inventory([view("hip", 0, "0000:01:00.0", features={"cooperative_matrix"})])
    assert device.supports("hip", {"cooperative_matrix"})
    assert not device.supports("hip", {"integer_dot"}) and not device.supports("cuda")


def test_unknown_selectors_name_what_is_present():
    inventory = build_inventory([view("cuda", 0, "0000:01:00.0", A)])
    for selector in ("cuda:1", "0000:09:00.0", B, "nonsense"):
        with pytest.raises(ValueError, match="pci-0000:01:00.0"):
            inventory.resolve(selector)
    with pytest.raises(ValueError):
        pci_address("0:0")


def test_a_missing_driver_is_recorded_and_not_fatal(monkeypatch):
    from shifter.installation import gpu_probes

    def absent():
        raise OSError("no such library")

    monkeypatch.setattr(gpu_probes, "PROBES", {"cuda": absent,
                                               "hip": lambda: [view("hip", 0, "0000:01:00.0")]})
    inventory = discover()
    assert len(inventory) == 1 and inventory.unavailable == {"cuda": "no such library"}


def make_path(root, hops):
    """A sysfs-like tree from (address, vendor, speed, width), root port first."""
    node = root / "pci0000:00"
    for address, vendor, speed, width in hops:
        node = node / address
        node.mkdir(parents=True)
        (node / "vendor").write_text(vendor)
        (node / "max_link_speed").write_text(f"{speed} GT/s PCIe")
        (node / "max_link_width").write_text(str(width))
    devices = root / "devices"
    devices.mkdir(exist_ok=True)
    (devices / node.name).symlink_to(node)
    return devices


def test_link_ignores_placeholder_speeds_inside_a_card(tmp_path):
    sysfs = make_path(tmp_path, [("0000:00:01.1", "0x8086", 32.0, 8), ("0000:04:00.0", "0x1002", 32.0, 16),
                                 ("0000:05:01.0", "0x1002", 2.5, 1), ("0000:06:00.0", "0x1002", 2.5, 1)])
    link = pcie_link("0000:06:00.0", sysfs)
    assert (link.gigatransfers, link.width, link.root_port) == (32.0, 8, "0000:00:01.1")


def test_link_is_the_narrowest_hop_above_the_card(tmp_path):
    sysfs = make_path(tmp_path, [("0000:00:1c.4", "0x8086", 8.0, 4), ("0000:0c:00.0", "0x10de", 16.0, 16)])
    link = pcie_link("0000:0c:00.0", sysfs)
    assert (link.gigatransfers, link.width) == (8.0, 4)
    assert link.bytes_per_second == pytest.approx(3.94e9, rel=0.01)
    assert pcie_link("0000:99:00.0", sysfs) is None


def test_a_gpu_scan_configures_the_level_zero_driver_before_its_first_use(monkeypatch):
    from shifter.installation import gpu_probes

    for key in gpu_probes.LEVEL_ZERO_ENV:
        monkeypatch.setenv(key, "")          # restored by monkeypatch afterwards
        monkeypatch.delenv(key)
    seen = {}

    def load(*_):
        seen.update({key: gpu_probes.os.environ.get(key) for key in gpu_probes.LEVEL_ZERO_ENV})
        raise OSError("no driver here")
    monkeypatch.setattr(gpu_probes, "load_driver", load)
    with pytest.raises(OSError):
        gpu_probes.level_zero_views()
    assert seen == gpu_probes.LEVEL_ZERO_ENV
