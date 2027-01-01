"""A GPU that never leaves a power transition is named, instead of hanging the first driver call. No device is opened."""

import pytest

from shifter.host import gpu_power
from shifter.runtime import devices
from shifter.server import launch


def card(root, address, state, kind="0x030000"):
    (root / address / "power").mkdir(parents=True, exist_ok=True)
    (root / address / "class").write_text(kind + "\n")
    (root / address / "power" / "runtime_status").write_text(state + "\n")


@pytest.fixture
def machine(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_power, "PCI_DEVICES", tmp_path)
    card(tmp_path, "0000:06:00.0", "suspended")
    card(tmp_path, "0000:01:00.0", "suspending", kind="0x060400")       # a bridge is not a GPU
    return tmp_path


def wait(seconds=5.0, during=lambda now: None):
    now = [0.0]

    def sleep(step):
        now[0] += step
        during(now[0])
    gpu_power.check_gpus_respond(seconds, clock=lambda: now[0], sleep=sleep)
    return now[0]


def test_idle_and_active_gpus_cost_no_wait(machine):
    card(machine, "0000:0c:00.0", "active")
    assert wait() == 0


def test_a_short_transition_is_waited_for(machine):
    card(machine, "0000:03:00.0", "suspending")
    assert 1 <= wait(during=lambda now: now >= 1 and card(machine, "0000:03:00.0", "suspended")) < 1.2


def test_a_gpu_that_goes_on_to_resume_is_not_stuck(machine):
    card(machine, "0000:03:00.0", "suspending")
    assert wait(during=lambda now: card(machine, "0000:03:00.0", "resuming")) < 0.2


def test_a_stuck_gpu_is_named_after_a_few_seconds(machine):
    card(machine, "0000:03:00.0", "suspending")
    (machine / "amdgpu").mkdir()
    (machine / "0000:03:00.0" / "driver").symlink_to(machine / "amdgpu")
    with pytest.raises(RuntimeError, match=r'0000:03:00.0 \(amdgpu\) is stuck in "suspending".*Reset that GPU'):
        wait()


def test_a_system_without_these_files_is_not_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_power, "PCI_DEVICES", tmp_path / "absent")
    assert wait() == 0


def test_no_driver_is_called_while_a_gpu_is_stuck(monkeypatch):
    def stuck():
        raise RuntimeError("0000:03:00.0 is stuck")
    called = []
    monkeypatch.setattr("shifter.installation.gpu_probes.PROBES", {"cuda": lambda: called.append("probe") or []})
    monkeypatch.setattr(launch, "_prepare_profiles", lambda *_, **__: called.append("prepare"))
    monkeypatch.setattr(gpu_power, "check_gpus_respond", stuck)
    for start in (devices.discover, lambda: launch.prepare_profiles([])):
        with pytest.raises(RuntimeError, match="stuck"):
            start()
    assert not called


@pytest.mark.parametrize("runtime, chosen, apis", [("cuda", None, ("cuda",)), ("cuda", "gpu-b", None), ("sycl", None, None)])
def test_an_encoder_beside_a_cuda_model_opens_no_other_vendors_gpus(monkeypatch, runtime, chosen, apis):
    from types import SimpleNamespace

    asked = []

    def discover(apis=None):
        asked.append(apis)
        raise ValueError("enough")
    monkeypatch.setattr(devices, "discover", discover)
    monkeypatch.setattr("shifter.recipes.types.cuda.devices.cuda_device_uuids", lambda: ("gpu-a",))
    settings = {"projector": "p", **({"device_uuid": chosen} if chosen else {})}
    plan = SimpleNamespace(runtime_type=runtime, configuration={"device": 0, "device_uuid": "gpu-a"})
    with pytest.raises(ValueError, match="enough"):
        launch._place_vision(SimpleNamespace(profile={"vision": settings}),
                             SimpleNamespace(tower=lambda tokens: None), SimpleNamespace(profile={}), plan)
    assert asked == [apis]
