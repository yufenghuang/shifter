"""Vulkan is gone: no include, symbol, build option, shader or package file of it comes back.

Shifter runs on CUDA, HIP and SYCL. The scan reads every tracked kind of text file of the repository, comments included, and the wheel
check refuses a wheel with Vulkan files or a library that loads it.
"""
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[3]
pytestmark = pytest.mark.skipif(not (ROOT / "tools" / "check_wheel.py").is_file(), reason="needs the repository, not an sdist")

FILES = re.compile(r"\.(?:slang|spv|glsl|comp|vert|frag)$|vulkan", re.IGNORECASE)
WORDS = re.compile(r"vulkan|\bPFN_vk\w*|\bvk(?:Cmd|Create|Destroy|Get|Queue|Allocate|Free|Map|Unmap|Bind|Update|Wait|Reset|Begin|End|Enumerate)\w*"
                   r"|\bVk[A-Z][a-z]\w*|\bVK_[A-Z]\w*|\bSHIFTER_\w*(?:VK|SHADERS?)\b\w*|\bslangc?\b|\.slang\b|\.spv\b", re.IGNORECASE)
TEXT = {".py", ".pyi", ".h", ".hpp", ".cuh", ".inc", ".cpp", ".c", ".cu", ".hip", ".cmake", ".txt", ".toml", ".in", ".json", ".yml", ".yaml", ".sh"}
TREES = ("components", "tools", "CMakeLists.txt", "pyproject.toml", "test.sh", ".github")
# Files that have to say the word, with the reason. The scan checks everything else.
SAYS_IT = {
    "components/shifter-runtime/tests/test_no_vulkan.py": "this test",
    "components/shifter-runtime/tests/test_layering.py": "forbids the include and the import",
    "tools/check_wheel.py": "refuses such a wheel",
}


def files(root):
    for tree in TREES:
        top = root / tree
        for path in [top] if top.is_file() else sorted(top.rglob("*")) if top.is_dir() else ():
            if path.is_file() and not {"__pycache__", ".pytest_cache", "build", ".git"} & set(path.relative_to(root).parts):
                yield path


def violations(root, exempt=()):
    found = []
    for path in files(root):
        name = str(path.relative_to(root))
        if name in exempt:
            continue
        if FILES.search(path.name):
            found.append(f"{name}: the file itself")
        elif path.suffix in TEXT:
            found += [f"{name}:{number}: {match[0]}" for number, line in enumerate(path.read_text(errors="ignore").splitlines(), 1)
                      if (match := WORDS.search(line))]
    return found


def test_no_vulkan_in_source_tools_and_build_files():
    found = violations(ROOT, SAYS_IT)
    assert not found, f"{len(found)} mentions of Vulkan or its shaders:\n" + "\n".join(found[:60])


@pytest.mark.parametrize("name, text", [
    ("components/a/engine.cpp", "#include <vulkan/vulkan.h>"),
    ("components/a/engine.cpp", "    vkCmdDispatch(list, 1, 1, 1);"),
    ("components/a/engine.h", "PFN_vkCreateInstance create;"),
    ("components/a/engine.h", "VkBuffer buffer = VK_NULL_HANDLE;"),
    ("components/a/CMakeLists.txt", "find_package(Vulkan REQUIRED)"),
    ("components/a/CMakeLists.txt", "option(SHIFTER_BUILD_INTEL_SHADERS \"\" OFF)"),
    ("components/a/build.sh", "slangc mix.slang -o mix.spv"),
    ("components/a/mix.slang", ""),
    ("components/a/mix.spv", ""),
    ("pyproject.toml", 'sdist.include = ["vulkan/**"]'),
])
def test_the_scan_sees_each_kind(tmp_path, name, text):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    assert violations(tmp_path)


def test_the_scan_leaves_other_names_alone(tmp_path):
    (tmp_path / "components").mkdir()
    (tmp_path / "components" / "a.cpp").write_text("enum class ConvKernel { A }; template <bool VK> void put(); __spirv_BitFieldSExtract(a, 0, 1);")
    assert not violations(tmp_path)


def test_the_wheel_check_refuses_vulkan_members(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    sys.modules.pop("check_wheel", None)
    from check_wheel import vulkan_members
    with ZipFile(tmp_path / "a.whl", "w") as wheel:
        wheel.writestr("shifter/cli.py", "")
        wheel.writestr("shifter/_sycl_intel.so", b"\x7fELF libze_loader.so.1")
        wheel.writestr("shifter/recipes/types/vulkan/mix.spv", b"")
        wheel.writestr("shifter/_other.so", b"\x7fELF libvulkan.so.1")
    with ZipFile(tmp_path / "a.whl") as wheel:
        assert vulkan_members(wheel) == ["shifter/_other.so", "shifter/recipes/types/vulkan/mix.spv"]
