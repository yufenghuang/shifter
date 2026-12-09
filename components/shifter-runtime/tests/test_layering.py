"""Mechanical checks of the component boundaries (docs/shifter-oss/offloading.md, "Who owns what")."""
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "shifter"
NATIVE = {".cpp", ".cu", ".h", ".cuh", ".hpp"}
INCLUDE = re.compile(r'^\s*#\s*include\s+"shifter/([^"]+)"', re.M)
IMPORT = re.compile(r"^\s*(?:from|import)\s+shifter\.([\w.]+)", re.M)

# layer -> path prefixes (below src/shifter) it must not depend on. The CUDA recipe type's core
# (recipes/types) holds backend mechanisms that kernels and regions may use.
FORBIDDEN = {
    "kernels": ("regions/", "recipes/shifter/", "runtime/", "server/"),
    "regions": ("recipes/shifter/", "runtime/", "server/"),
    "recipes": ("server/",),
}


def dependencies(path: Path):
    text = path.read_text(errors="ignore")
    if path.suffix in NATIVE:
        yield from INCLUDE.findall(text)
    elif path.suffix == ".py":
        yield from (name.replace(".", "/") + "/" for name in IMPORT.findall(text))


@pytest.mark.parametrize("layer", sorted(FORBIDDEN))
def test_layers_depend_only_downward(layer):
    violations = [f"{path.relative_to(SRC)} -> {dep}"
                  for path in (SRC / layer).rglob("*") if path.is_file()
                  for dep in dependencies(path) if dep.startswith(FORBIDDEN[layer])]
    assert not violations, "layer violations:\n" + "\n".join(violations)


# Development switches go through recipes/types/cuda/native/core/dev_overrides; the server
# reads its own launch environment. Build tooling may locate headers.
ENVIRONMENT_READERS = {
    "kernels/cuda/linear/patch_e0m3.py",
}


def test_environment_is_read_only_through_the_override_record():
    native = re.compile(r"\bgetenv\s*\(")
    python = re.compile(r"\bos\.(?:environ|getenv)\b")
    violations = []
    for layer in ("kernels", "regions", "recipes", "weights"):
        for path in (SRC / layer).rglob("*"):
            if not path.is_file() or str(path.relative_to(SRC)) in ENVIRONMENT_READERS:
                continue
            pattern = native if path.suffix in NATIVE else python if path.suffix == ".py" else None
            if pattern and pattern.search(path.read_text(errors="ignore")):
                violations.append(str(path.relative_to(SRC)))
    assert not violations, "environment reads outside the override record:\n" + "\n".join(violations)


# CUDA support belongs in bindings. Keep measurements in comments from being
# mistaken for dispatch conditions.
RECIPE_HARDWARE_CHECK = re.compile(
    r"\b(?:compute_capability|__CUDA_ARCH__|sm_[0-9]+[a-z]?|rtx[ _-]?[0-9]{4}|a6000)\b"
    r"|\bpdl::supported\b",
    re.IGNORECASE,
)


def test_shifter_recipes_leave_cuda_hardware_selection_to_bindings():
    violations = []
    for path in (SRC / "recipes" / "shifter").rglob("*"):
        if path.suffix in NATIVE:
            code = re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.DOTALL)
        elif path.suffix == ".py":
            code = re.sub(r"(?m)^\s*#[^\n]*", "", path.read_text())
        else:
            continue
        if match := RECIPE_HARDWARE_CHECK.search(code):
            violations.append(f"{path.relative_to(SRC)} -> {match[0]}")
    assert not violations, "recipe hardware checks:\n" + "\n".join(violations)


RECIPE_RAW_MEMORY = re.compile(
    r"\bdevice_memory_snapshot\s*\(|\bcuda(?:MemGetInfo|Malloc(?:Async|Managed|Host)?|HostAlloc)\s*\("
    r"|\bcudaFree(?:Async|Host)?\s*\((?!\s*nullptr\s*\))"
)
REGION_HOST_IO = re.compile(r"\b(?:std::(?:[io]?fstream|thread|jthread)|(?:pread|fopen)\s*\()")


def native_violations(root, pattern):
    return [path for path in root.rglob("*") if path.suffix in NATIVE
            and pattern.search(re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.DOTALL))]


@pytest.mark.parametrize(("layer", "pattern", "violation"), [
    ("recipes/shifter", RECIPE_RAW_MEMORY, "cudaMalloc(&p, 4096);"),
    ("recipes/shifter", RECIPE_RAW_MEMORY, "cudaMemGetInfo(&free, &total);"),
    ("recipes/shifter", RECIPE_RAW_MEMORY, "device_memory_snapshot(device);"),
    ("regions", REGION_HOST_IO, "std::ifstream input(path);"),
    ("regions", REGION_HOST_IO, "std::jthread worker(prefetch);"),
])
def test_native_boundaries_reject_direct_mechanisms(tmp_path, layer, pattern, violation):
    assert not native_violations(SRC / layer, pattern)
    planted = tmp_path / "violation.cpp"
    planted.write_text("// " + violation)
    assert not native_violations(tmp_path, pattern)
    planted.write_text(violation)
    assert native_violations(tmp_path, pattern) == [planted]


def test_model_recipes_do_not_parse_profile_memory_limits(tmp_path):
    raw_limits = re.compile(r"""["'](?:vram_limit_gib|ram_limit_gib|ssd_offload)["']""")

    def violations(root):
        return [path for path in root.rglob("*.py") if raw_limits.search(path.read_text())]

    assert not violations(SRC / "recipes" / "shifter")
    planted = tmp_path / "recipe.py"
    planted.write_text("limit = memory.get('ram_limit_gib')\n")
    assert violations(tmp_path) == [planted]
