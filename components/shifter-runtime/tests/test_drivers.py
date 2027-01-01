import pytest

from shifter.host import drivers


def test_every_backend_has_library_names_on_both_systems(monkeypatch):
    monkeypatch.setattr(drivers.ctypes.util, "find_library", lambda name: f"found-{name}")
    for library in ("cuda", "nvml", "hip", "level_zero"):
        assert drivers.candidates(library, windows=False)[0].startswith("found-")
        assert all(name.endswith(".dll") for name in drivers.candidates(library, windows=True))


def test_a_missing_driver_names_what_was_tried(monkeypatch):
    tried = []

    def refuse(name):
        tried.append(name)
        raise OSError("not there")
    monkeypatch.setattr(drivers.ctypes.util, "find_library", lambda _: None)
    monkeypatch.setattr(drivers.ctypes, "CDLL", refuse)
    with pytest.raises(OSError, match="no hip driver library .*libamdhip64.so"):
        drivers.load_driver("hip")
    assert tried == ["libamdhip64.so", "/opt/rocm/lib/libamdhip64.so"]


def test_the_packaged_rocm_runtime_is_the_only_one(monkeypatch, tmp_path):
    packaged = tmp_path / "libamdhip64.so.7"
    monkeypatch.setattr(drivers, "_PACKAGED_HIP", packaged)
    assert str(packaged) not in drivers.candidates("hip", windows=False)
    packaged.touch()
    assert drivers.candidates("hip", windows=False) == (str(packaged),)
