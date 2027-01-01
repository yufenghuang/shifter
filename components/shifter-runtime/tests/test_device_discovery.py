"""Binary capability assessment is declarative and separate from model support."""
import json
from shifter.installation.native_components import component_availability


def test_combined_wheel_selects_cuda_backend_for_serving_devices(tmp_path, monkeypatch, caplog):
    import sys
    from types import ModuleType

    import shifter
    from shifter.installation import devices, native_components as components

    general = tmp_path / "general.json"
    optimized = tmp_path / "_cuda_sm120a" / "component.json"
    alternate = tmp_path / "_cuda_sm89" / "component.json"
    optimized.parent.mkdir()
    alternate.parent.mkdir()
    for path, architecture in ((general, "80"), (optimized, "120a"), (alternate, "89-real")):
        path.write_text(json.dumps({
            "schema": 1, "id": "shifter/cuda/qwen", "backend": "cuda",
            "cuda_architectures": [architecture],
        }))
    rows = [{"device": 0, "compute_capability": [8, 6]},
            {"device": 1, "compute_capability": [12, 0]}]
    blackwell = ModuleType("shifter._cuda_sm120a._cuda")
    monkeypatch.setattr(devices, "cuda_devices", lambda: rows)
    monkeypatch.setattr(components, "_general_metadata", general)
    monkeypatch.setattr(components, "_package", tmp_path)
    monkeypatch.setattr(components, "_active_metadata", None)
    monkeypatch.setattr(components, "import_module", lambda name: blackwell)
    monkeypatch.delitem(sys.modules, "shifter._cuda", raising=False)
    monkeypatch.delattr(shifter, "_cuda", raising=False)
    assert component_availability(0)["cuda_architectures"] == ["80"]
    assert component_availability(1)["cuda_architectures"] == ["120a"]
    assert component_availability(2, devices=[{"device": 2, "compute_capability": [8, 9]}])[
        "cuda_architectures"] == ["89-real"]

    components.activate_cuda_backend([0, 1])
    assert components.active_cuda_availability(1)["cuda_architectures"] == ["80"]
    assert "Using the general CUDA backend" in caplog.text
    assert "shifter._cuda" not in sys.modules

    monkeypatch.setattr(components, "_active_metadata", None)
    try:
        components.activate_cuda_backend([1])
        assert components.active_cuda_availability(1)["cuda_architectures"] == ["120a"]
        assert components.active_cuda_availability(0)["status"] == "incompatible"
        assert shifter._cuda is sys.modules["shifter._cuda"] is blackwell
    finally:
        sys.modules.pop("shifter._cuda", None)
        vars(shifter).pop("_cuda", None)


def test_a_blackwell_card_on_portable_code_is_named(tmp_path, monkeypatch, caplog):
    from shifter.installation import devices, native_components as components
    general = tmp_path / "general.json"
    monkeypatch.setattr(devices, "cuda_devices", lambda: [{"device": 0, "compute_capability": [8, 9]}, {"device": 1, "compute_capability": [12, 0]}])
    monkeypatch.setattr(components, "_general_metadata", general)
    monkeypatch.setattr(components, "_package", tmp_path)
    for tma, ordinals, warned in ((False, [1], True), (False, [0], False), (True, [1], False)):
        general.write_text(json.dumps({"schema": 1, "id": "x", "backend": "cuda", "cuda_architectures": ["89-real"], "features": {"tma": tma}}))
        monkeypatch.setattr(components, "_active_metadata", None)
        monkeypatch.setattr(components, "_warned", set())
        caplog.clear()
        components.activate_cuda_backend(ordinals)
        assert ("GPU 1 runs the portable CUDA code" in caplog.text) == warned, (tma, ordinals)
        caplog.clear()
        components.activate_cuda_backend(ordinals)      # several models ask; one warning is enough
        assert not caplog.text


def test_missing_binary_remains_pending(tmp_path):
    result = component_availability(metadata=tmp_path/'absent.json', devices=[])
    assert result['status'] == 'pending'


def test_device_match_does_not_claim_model_qualification(tmp_path):
    p = tmp_path/'component.json'
    p.write_text(json.dumps({'schema': 1, 'id': 'test', 'backend': 'cuda',
                             'compute_capabilities': [[12, 0]]}))
    devices = [{'device': 0, 'compute_capability': [8, 6]},
               {'device': 1, 'compute_capability': [12, 0]}]
    assert component_availability(0, metadata=p, devices=devices)['status'] == 'incompatible'
    result = component_availability(1, metadata=p, devices=devices)
    assert result['status'] == 'compatible'
    assert result['preparation_checks']
    assert component_availability(2, metadata=p, devices=devices)['status'] == 'unavailable'


def test_host_requirements_belong_to_the_installed_artifact(tmp_path):
    p = tmp_path/'component.json'
    p.write_text(json.dumps({'schema': 1, 'id': 'test', 'backend': 'cuda',
        'compute_capabilities': [[12, 0]],
        'host': {'system': 'Linux', 'processor': 'x86_64'}}))
    devices = [{'device': 0, 'compute_capability': [12, 0]}]
    assert component_availability(metadata=p, devices=devices,
        host={'system': 'Windows', 'processor': 'AMD64'})['status'] == 'incompatible'
    assert component_availability(metadata=p, devices=devices,
        host={'system': 'Linux', 'processor': 'AMD64'})['status'] == 'compatible'


import pytest
from shifter.installation.native_components import architecture_supports


@pytest.mark.parametrize('target,device,expected', [
    ('86-real', [8, 6], True), ('86-real', [8, 9], True),
    ('86-real', [8, 0], False), ('86-real', [12, 0], False),
    ('86-virtual', [8, 6], True), ('86-virtual', [12, 0], True),
    ('86', [12, 0], True), ('86', [7, 5], False),
    ('120a', [12, 0], True), ('120a', [12, 1], False),
    ('120a-virtual', [13, 0], False), ('100f-real', [10, 1], False),
])
def test_cuda_target_compatibility(target, device, expected):
    assert architecture_supports(target, device) is expected


@pytest.mark.parametrize('target', [86, 'native', 'all', '86-real-virtual', 'sm_86', ''])
def test_invalid_binary_target_rejected(target):
    with pytest.raises(ValueError, match='architecture declaration'):
        architecture_supports(target, [8, 6])


def test_one_component_accepts_both_devices_without_claiming_same_features(tmp_path):
    path = tmp_path / 'component.json'
    devices = [{'device': 0, 'compute_capability': [8, 6]}, {'device': 1, 'compute_capability': [12, 0]}]
    for architectures, features in [(['86'], {'tma': False, 'e0m3': False}),
                                    (['120a-real'], {'tma': True, 'e0m3': True})]:
        path.write_text(json.dumps(dict(schema=1, id='shifter/cuda/qwen', backend='cuda',
            compute_capabilities=[[8, 6]], cuda_architectures=architectures, features=features)))
        result = component_availability(1, metadata=path, devices=devices)
        assert result['component'] == 'shifter/cuda/qwen'
        assert result['status'] == 'compatible'
        assert result['compiled_features'] == features
        assert result['preparation_checks']
    assert component_availability(0, metadata=path, devices=devices)['status'] == 'incompatible'


@pytest.mark.parametrize('system', ['Linux', 'Windows'])
def test_cuda_target_matching_is_independent_of_host_system(tmp_path, system):
    path = tmp_path / 'component.json'
    path.write_text(json.dumps(dict(schema=1, id='fixture', backend='cuda',
        host={'system': system, 'processor': 'x86_64'}, cuda_architectures=['86'])))
    host = {'system': system, 'processor': 'AMD64'}
    devices = [{'device': 0, 'backend': 'level_zero'},
               {'device': 0, 'backend': 'cuda', 'compute_capability': [8, 6]}]
    result = component_availability(metadata=path, devices=devices, host=host)
    assert result['status'] == 'compatible'
    assert result['device']['backend'] == 'cuda'


def test_host_mismatch_skips_cuda_probe(tmp_path, monkeypatch):
    from shifter.installation import devices

    path = tmp_path / 'component.json'
    path.write_text(json.dumps(dict(schema=1, id='fixture', backend='cuda',
        host={'system': 'Linux'}, cuda_architectures=['86'])))
    monkeypatch.setattr(devices, 'cuda_devices', lambda: pytest.fail('unexpected device probe'))
    result = component_availability(metadata=path, host={'system': 'Darwin'})
    assert result['status'] == 'incompatible'
