"""Discovery is declarative; resolved native bindings are complete and enforced."""
import subprocess
import sys
import pytest
from shifter.regions.shifter.qwen3_5.cuda import Qwen35Regions as CudaRegions, REGION_BINDINGS


def test_recipe_discovery_does_not_import_implementations():
    subprocess.run([sys.executable, '-c', '''
import sys
from shifter.recipes.resolution import builtin_recipes
items = builtin_recipes()
assert {x.architecture for x in items} == {'qwen3_5', 'qwen3_5_moe', 'qwen4_moe'}
assert {x.runtime_type for x in items if x.architecture != 'qwen4_moe'} == {'cuda'}
assert not any(x.startswith('shifter.recipes.shifter.') for x in sys.modules)
assert 'torch' not in sys.modules
assert 'shifter._cuda' not in sys.modules
'''], check=True)


@pytest.mark.parametrize('pins', [{'gdn': 'missing'}, {'unknown': 'missing'}, []])
def test_unsupported_region_pin_rejects_during_resolution(pins):
    if pins == []:
        pins = ['gdn']
    with pytest.raises(ValueError):
        CudaRegions.resolve(pins)


def test_native_region_table_must_match_resolved_plan():
    class Program:
        def bind_regions(self, bindings):
            self.selected = bindings
        def component_bindings(self):
            return self.selected
    p = Program()
    CudaRegions.resolve({'gdn': REGION_BINDINGS['gdn']}).prepare(p)
    assert p.selected == dict(REGION_BINDINGS)
    class WrongProgram(Program):
        def component_bindings(self):
            return {}
    with pytest.raises(RuntimeError, match='differ'):
        CudaRegions.resolve().prepare(WrongProgram())


def test_kernel_bindings_validate_and_are_acknowledged():
    from shifter.kernels.cuda import CudaProjectionKernels, KERNEL_BINDINGS, MOE_EXPERTS_ROLE, MOE_PER_TOKEN
    class Program:
        def bind_kernels(self, value):
            self.selected = value
        def kernel_bindings(self):
            return self.selected
    p = Program()
    CudaProjectionKernels.resolve({'linear': KERNEL_BINDINGS['linear']}).prepare(p)
    assert p.selected == dict(KERNEL_BINDINGS)
    CudaProjectionKernels.resolve({MOE_EXPERTS_ROLE: MOE_PER_TOKEN}).prepare(p)
    assert p.selected == {**KERNEL_BINDINGS, MOE_EXPERTS_ROLE: MOE_PER_TOKEN}
    for pins in ({'linear': 'missing'}, {'unknown': 'missing'}, {MOE_EXPERTS_ROLE: 'missing'}, []):
        with pytest.raises(ValueError):
            CudaProjectionKernels.resolve(pins)


def test_wide_sq_verifier_requires_its_packed_layout():
    from shifter.kernels.cuda import (
        CudaProjectionKernels, PACKED_WEIGHTS_ROLE, PACKED_TILED, SQ_WIDE_TILED,
    )

    pins = {'sq_verifier': SQ_WIDE_TILED}
    with pytest.raises(ValueError, match='packed-tiled-v1'):
        CudaProjectionKernels.resolve(pins)
    pins[PACKED_WEIGHTS_ROLE] = PACKED_TILED
    resolved = dict(CudaProjectionKernels.resolve(pins).bindings)
    assert resolved['sq_verifier'] == SQ_WIDE_TILED
    assert resolved[PACKED_WEIGHTS_ROLE] == PACKED_TILED


def test_joint_qkv_verifier_requires_the_tiled_layout():
    from shifter.kernels.cuda import (
        CudaProjectionKernels, PACKED_ROW_MAJOR, PACKED_TILED, PACKED_WEIGHTS_ROLE,
        QKV_VERIFIER_ROLE, SQ_QKV_JOINT,
    )

    assert QKV_VERIFIER_ROLE not in dict(CudaProjectionKernels.resolve().bindings)
    pins = {QKV_VERIFIER_ROLE: SQ_QKV_JOINT}
    for layout in ({}, {PACKED_WEIGHTS_ROLE: PACKED_ROW_MAJOR}):
        with pytest.raises(ValueError, match='packed-tiled-v1'):
            CudaProjectionKernels.resolve({**pins, **layout})
    resolved = dict(CudaProjectionKernels.resolve({**pins, PACKED_WEIGHTS_ROLE: PACKED_TILED}).bindings)
    assert resolved[QKV_VERIFIER_ROLE] == SQ_QKV_JOINT


def test_fused_gdn_replay_is_an_explicit_kernel_choice():
    from shifter.kernels.cuda import CudaProjectionKernels, GDN_FUSED_REPLAY, GDN_REPLAY_ROLE

    assert GDN_REPLAY_ROLE not in dict(CudaProjectionKernels.resolve().bindings)
    pins = {GDN_REPLAY_ROLE: GDN_FUSED_REPLAY}
    assert dict(CudaProjectionKernels.resolve(pins).bindings)[GDN_REPLAY_ROLE] == GDN_FUSED_REPLAY


def test_signed_product_verifier_is_an_explicit_kernel_choice():
    from shifter.kernels.cuda import (
        CudaProjectionKernels, SIGNED_PRODUCT_VERIFIER_ROLE, SIGNED_PRODUCT_VERIFIER_REGISTER,
    )

    assert SIGNED_PRODUCT_VERIFIER_ROLE not in dict(CudaProjectionKernels.resolve().bindings)
    pins = {SIGNED_PRODUCT_VERIFIER_ROLE: SIGNED_PRODUCT_VERIFIER_REGISTER}
    assert dict(CudaProjectionKernels.resolve(pins).bindings)[SIGNED_PRODUCT_VERIFIER_ROLE] == (
        SIGNED_PRODUCT_VERIFIER_REGISTER
    )
    with pytest.raises(ValueError, match=SIGNED_PRODUCT_VERIFIER_ROLE):
        CudaProjectionKernels.resolve({SIGNED_PRODUCT_VERIFIER_ROLE: 'missing'})


def test_shi4_three_stage_schedule_reports_prepared_and_fallback_projections():
    from shifter.kernels.cuda import (
        CudaProjectionKernels, SHI4_3P_IMPLEMENTATIONS, SHI4_3P_ROLES,
        SHI4_3P_THREE_STAGE_WIDE, prepared_projection_bindings,
    )

    gate_up, down = SHI4_3P_ROLES
    assert gate_up not in dict(CudaProjectionKernels.resolve().bindings)
    pins = dict.fromkeys(SHI4_3P_ROLES, SHI4_3P_THREE_STAGE_WIDE)

    class Program:
        def kernel_bindings(self):
            return dict(CudaProjectionKernels.resolve(pins).bindings)

        def memory(self):
            return {
                gate_up: 4, down: 4, 'shi4_tiled_gate_up': 4,
                'shi4_3p_three_stage_wide_gate_up': 4, 'packed_tiling_budget_limited': True,
            }

    effective = prepared_projection_bindings(Program())
    assert effective[gate_up]['bindings'] == {SHI4_3P_THREE_STAGE_WIDE: 4}
    assert effective[gate_up]['source'] == 'user specification'
    assert effective[down]['bindings'] == {SHI4_3P_IMPLEMENTATIONS[0]: 4}
    assert effective[down]['reason'] == 'Insufficient memory for tiling'


def test_requested_e0m3_reports_packed_a8_if_no_slices_were_prepared():
    from shifter.kernels.cuda import (
        CudaProjectionKernels, KERNEL_BINDINGS, SIGNED_PRODUCTS_E0M3,
        SIGNED_PRODUCTS_ROLE, prepared_projection_bindings,
    )

    pins = {SIGNED_PRODUCTS_ROLE: SIGNED_PRODUCTS_E0M3}

    class Program:
        def kernel_bindings(self):
            return dict(CudaProjectionKernels.resolve(pins).bindings)

        def memory(self):
            return {}

    effective = prepared_projection_bindings(Program())[SIGNED_PRODUCTS_ROLE]
    assert effective['requested'] == SIGNED_PRODUCTS_E0M3
    assert effective['binding'] == KERNEL_BINDINGS['linear']
    assert 'using packed A8' in effective['reason']


def test_cuda_target_helpers_preserve_multiarch_device_image_list(tmp_path):
    from pathlib import Path
    from shutil import which

    cmake = which('cmake')
    if cmake is None:
        pytest.skip('CMake is required for the native build configuration check')
    helpers = Path(__file__).resolve().parents[1] / 'cmake/cuda/Targets.cmake'
    (tmp_path / 'probe.cpp').write_text('')
    (tmp_path / 'CMakeLists.txt').write_text(f'''
cmake_minimum_required(VERSION 3.20)
project(cuda_target_properties LANGUAGES CXX)
include("{helpers.as_posix()}")
set(SHIFTER_NATIVE_CUDA_ARCHITECTURE "100a-real;103a-real;110a-real;120-real;121a-real")
add_library(device_library SHARED probe.cpp)
add_library(device_archive STATIC probe.cpp)
shifter_cuda_library(device_library)
shifter_cuda_non_rdc_archive(device_archive)
foreach(target IN ITEMS device_library device_archive)
  get_target_property(actual ${{target}} CUDA_ARCHITECTURES)
  if(NOT actual STREQUAL SHIFTER_NATIVE_CUDA_ARCHITECTURE)
    message(FATAL_ERROR "${{target}} lost architectures: ${{actual}}")
  endif()
endforeach()
''')
    subprocess.run([cmake, '-S', str(tmp_path), '-B', str(tmp_path / 'build')],
                   check=True, capture_output=True, text=True)
