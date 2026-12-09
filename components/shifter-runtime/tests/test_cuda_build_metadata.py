"""Exercise the actual CMake declarations, generated C++ predicate, and Python.

No CUDA compiler/device is used: this tests deployment compatibility agreement,
not kernel availability, driver JIT support, or model execution correctness.
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
from shifter.installation.native_components import component_availability

ROOT = Path(__file__).resolve().parents[1]
CAPABILITIES = [75, 80, 86, 89, 90, 100, 120, 121, 130]


def generate(tmp_path, targets):
    cmake = shutil.which('cmake')
    if cmake is None:
        bundled = Path(sys.executable).parent / 'cmake'
        cmake = str(bundled) if bundled.is_file() else None
    if cmake is None:
        pytest.skip('CMake is required for generated metadata integration tests')
    script = tmp_path / 'configure.cmake'
    script.write_text(f'''cmake_minimum_required(VERSION 3.28)
set(SHIFTER_SOURCE_ROOT [=[{ROOT}]=])
set(PROJECT_BINARY_DIR [=[{tmp_path}]=])
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
include("${{SHIFTER_SOURCE_ROOT}}/cmake/cuda/Build.cmake")
shifter_native_configure_platform()
''')
    return subprocess.run([cmake, '-DCMAKE_CUDA_ARCHITECTURES=' + ';'.join(targets), '-P', str(script)],
                          text=True, capture_output=True)


def native_answers(tmp_path):
    compiler = shutil.which('g++') or shutil.which('clang++')
    if compiler is None:
        pytest.skip('C++ compiler is required to check generated compatibility predicates')
    source = tmp_path / 'predicate.cpp'
    source.write_text('''#include <cstdlib>
#include <iostream>
#include "shifter/recipes/types/cuda/native/core/platform.h"
int main(int argc, char** argv) {
    std::cout << SHIFTER_NATIVE_HAS_TMA << " " << SHIFTER_NATIVE_HAS_E0M3 << "\\n";
    for (int i=1; i<argc; ++i) {
        const int capability=std::atoi(argv[i]);
        std::cout << bool(SHIFTER_NATIVE_COMPATIBLE_CAPABILITY(capability)) << " ";
    }
}
''')
    binary = tmp_path / 'predicate'
    built = subprocess.run([compiler, '-std=c++17', '-O0', '-I', str(tmp_path / 'generated'),
                            str(source), '-o', str(binary)], text=True, capture_output=True)
    assert built.returncode == 0, built.stdout + built.stderr
    result = subprocess.check_output([str(binary), *map(str, CAPABILITIES)], text=True).splitlines()
    return [bool(int(x)) for x in result[0].split()], [bool(int(x)) for x in result[1].split()]


@pytest.mark.parametrize('targets', [
    ['80'], ['80-real'], ['80-virtual'], ['86'], ['86-real'], ['86-virtual'],
    ['120'], ['120-real'], ['120-virtual'], ['120a'], ['120a-real'], ['120a-virtual'],
    ['80-real', '120a-real'], ['86-real', '120a-real'], ['80-virtual', '120a-real'],
])
def test_cmake_cpp_and_python_agree(tmp_path, targets):
    generated = generate(tmp_path, targets)
    assert generated.returncode == 0, generated.stdout + generated.stderr
    metadata = tmp_path / 'component.json'
    declaration = json.loads(metadata.read_text())
    assert declaration['cuda_architectures'] == targets
    assert declaration['id'] == 'shifter/cuda/qwen'
    features, native = native_answers(tmp_path)
    assert features == [declaration['features'][name] for name in ('tma', 'e0m3')]
    devices = [{'device': i, 'compute_capability': [cap // 10, cap % 10]} for i, cap in enumerate(CAPABILITIES)]
    python = [component_availability(i, metadata=metadata, devices=devices,
              host={'system': 'Linux', 'processor': 'x86_64'})['status'] == 'compatible'
              for i in range(len(CAPABILITIES))]
    assert python == native
    assert not native[0]  # No accepted target may silently admit the older SM75 backend.
    assert native[CAPABILITIES.index(int(targets[0].split('-')[0].rstrip('af')))]


@pytest.mark.parametrize('targets,expected', [
    (['80-real', '120a-real'], {'tma': False, 'e0m3': False}),
    (['86', '120a-real'], {'tma': False, 'e0m3': False}),
    (['90-real', '120a-real'], {'tma': True, 'e0m3': False}),
    (['120a-real'], {'tma': True, 'e0m3': True}),
    (['120-real'], {'tma': True, 'e0m3': False}),
    (['120-real', '120a-real'], {'tma': True, 'e0m3': False}),
])
def test_compiled_features_are_safe_for_every_target(tmp_path, targets, expected):
    generated = generate(tmp_path, targets)
    assert generated.returncode == 0, generated.stdout + generated.stderr
    declaration = json.loads((tmp_path / 'component.json').read_text())
    assert declaration['features'] == expected
    compiled, _ = native_answers(tmp_path)
    assert compiled == [expected[k] for k in ('tma', 'e0m3')]


@pytest.mark.parametrize('targets', [['75'], ['75-real', '120a-real']])
def test_older_target_is_rejected_at_configuration(tmp_path, targets):
    generated = generate(tmp_path, targets)
    assert generated.returncode != 0
    assert 'requires SM80 or later' in generated.stdout + generated.stderr
    assert not (tmp_path / 'component.json').exists()


def test_empty_target_list_rejected_at_configuration(tmp_path):
    generated = generate(tmp_path, [])
    assert generated.returncode != 0
    assert not (tmp_path / 'component.json').exists()
