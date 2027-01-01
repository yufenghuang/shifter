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


def test_shared_mechanisms_do_not_depend_on_a_recipe():
    """A second recipe uses these without the first one."""
    shared = ("recipes/shared/native/common/residency_driver.h", "recipes/types/cuda/native/experts",
              "recipes/types/cuda/native/core", "recipes/types/memory", "recipes/split")
    violations = [f"{path.relative_to(SRC)} -> {dep}"
                  for entry in shared for path in ([SRC / entry] if (SRC / entry).is_file() else (SRC / entry).rglob("*"))
                  if path.is_file() for dep in dependencies(path) if dep.startswith("recipes/shifter/")]
    assert not violations, "shared code that needs a recipe:\n" + "\n".join(violations)


def test_the_shared_split_names_no_model():
    """A model reaches it as a `SplitModel`. Relative imports count too; the catalogue alone lists recipes, by name."""
    shared = [*(SRC / "recipes" / "split").glob("*.py"), *(SRC / "recipes" / "types").rglob("*.py"),
              *(path for path in (SRC / "recipes").glob("*.py") if path.name != "catalog.py")]
    named = [str(path.relative_to(SRC)) for path in shared
             if re.search(r"^\s*(?:from|import)\s+[\w.]*(?:recipes\.shifter|\.shifter\.|qwen|mistral|nemo)", path.read_text(), re.M | re.I)]
    assert not named


# Development switches go through recipes/types/cuda/native/core/dev_overrides; the server
# reads its own launch environment. Build tooling may locate headers.
ENVIRONMENT_READERS = {
    "kernels/cuda/linear/patch_e0m3.py",
}


# Violations that came with the native engines this repository started from (7ceea04). They are known debt, not
# exceptions: a file that joins them fails, and so does one that no longer belongs here, so the lists only shrink.
INHERITED_ENVIRONMENT = set("""
kernels/cuda/linear/pquant/materialize.cu
kernels/sycl/linear/bf16_project.h
kernels/sycl/linear/pquant/dense_a8_esimd.cpp
kernels/sycl/linear/pquant/moe_prefill_esimd.cpp
kernels/sycl/linear/pquant/packed_rows.cpp
kernels/sycl/linear/pquant/prepare_a8_esimd.cpp
kernels/sycl/linear_attention/gated_delta.cpp
kernels/sycl/linear_attention/gated_delta_chunked.cpp
recipes/shifter/qwen4_moe/sycl_prefill.py
recipes/shifter/qwen4_moe/sycl.py
recipes/shifter/qwen4_moe/sycl_weights.py
recipes/shifter/qwen4_moe/native/execution/forward.cpp
recipes/shifter/qwen4_moe/native/execution/layers.cpp
recipes/shifter/qwen4_moe/native/program.cpp
recipes/shifter/qwen4_moe/native/program_impl.h
recipes/shifter/qwen4_moe/sycl_native/inprocess_module.cpp
recipes/shifter/qwen4_moe/sycl_native/main.cpp
recipes/shifter/qwen4_moe/sycl_native/token_forward.cpp
recipes/shifter/qwen4_moe/sycl_dflash2.py
recipes/shifter/qwen4_moe/sycl_sampling.py
recipes/types/sycl/intel/kernels/dflash_xmx.cpp
recipes/types/sycl/intel/kernels/hcdense_hcf.cpp
recipes/types/sycl/intel/kernels/hcdense_proj.cpp
recipes/types/sycl/intel/kernels/hcdense_xmx.cpp
regions/shared/cuda/expert_slots.cu
regions/shifter/qwen4_moe/sycl/attention.cpp
regions/shifter/qwen4_moe/sycl/attention_sparse_xmx.cpp
regions/shifter/qwen4_moe/sycl/attention_xmx.cpp
regions/shifter/qwen4_moe/sycl/engram.cpp
regions/shifter/qwen4_moe/sycl/gdn.cpp
regions/shifter/qwen4_moe/sycl/mixer_prefill.cpp
regions/shifter/qwen4_moe/sycl/mixer_prefill.h
regions/shifter/qwen4_moe/sycl/mixer_prefill_up.cpp
regions/shifter/qwen4_moe/sycl/qsa_gpu.cpp
regions/shifter/qwen4_moe/sycl/qsa_scores_esimd.cpp
regions/shifter/qwen4_moe/sycl/streams.cpp
""".split())
INHERITED_REGION_HOST_IO = {"regions/shared/cuda/expert_notice_service.h"}      # its thread answers a kernel's requests for experts
INHERITED_MEMORY_LIMITS = set()


# The HIP backend mirrors the CUDA sources file by file and shares their debt.
def mirrored(files):
    return {hip for name in files for hip in (name.replace("qwen4_moe/native/", "qwen4_moe/hip_native/")
                                              .replace("/cuda/", "/hip/"),) if hip != name and (SRC / hip).is_file()}


INHERITED_ENVIRONMENT |= mirrored(INHERITED_ENVIRONMENT) - {"kernels/hip/linear/pquant/materialize.cu"}     # reads none
INHERITED_REGION_HOST_IO |= mirrored(INHERITED_REGION_HOST_IO)


def test_speculative_rounds_know_no_backend_and_no_model():
    for name in ("speculation", "staged_speculation", "drafting", "features", "contracts"):
        text = (SRC / f"recipes/{name}.py").read_text()
        assert not re.search(r"^\s*(?:from|import) .*(?:cuda|vulkan|sycl|qwen)", text, re.M), name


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
    changed = set(violations) ^ INHERITED_ENVIRONMENT
    assert not changed, "environment reads outside the override record, new or gone:\n" + "\n".join(sorted(changed))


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
    known = INHERITED_REGION_HOST_IO if pattern is REGION_HOST_IO else set()
    assert {str(path.relative_to(SRC)) for path in native_violations(SRC / layer, pattern)} == known
    planted = tmp_path / "violation.cpp"
    planted.write_text("// " + violation)
    assert not native_violations(tmp_path, pattern)
    planted.write_text(violation)
    assert native_violations(tmp_path, pattern) == [planted]


def test_model_recipes_do_not_parse_profile_memory_limits(tmp_path):
    raw_limits = re.compile(r"""["'](?:vram_limit_gib|ram_limit_gib|ssd_offload)["']""")

    def violations(root):
        return [path for path in root.rglob("*.py") if raw_limits.search(path.read_text())]

    assert {str(path.relative_to(SRC)) for path in violations(SRC / "recipes" / "shifter")} == INHERITED_MEMORY_LIMITS
    planted = tmp_path / "recipe.py"
    planted.write_text("limit = memory.get('ram_limit_gib')\n")
    assert violations(tmp_path) == [planted]


# The host tier and the miss assignment decide without any device API: a primary supplies only mechanics
# (recipes/types/sycl/intel/engine/expert_store_glue.h, CUDA's expert slots).
DEVICE_FREE = ("host_store.h", "expert_tier.h", "miss_assignment.h", "assignment_cost.h", "residency_policy.h",
               "residency_driver.h", "expert_admission.h", "expert_flags.h", "slot_directory.h")
DEVICE_API = re.compile(r'^\s*#\s*include\s+[<"](?:vulkan/|cuda|cu[a-z]*_|sycl|hip|shifter/recipes/types/|shifter/recipes/shifter/|'
                        r'shifter/regions/shared/cuda|shifter/kernels/)', re.M)


@pytest.mark.parametrize("name", DEVICE_FREE)
def test_shared_expert_decisions_include_no_device_api(name):
    text = (SRC / "recipes" / "shared" / "native" / "common" / name).read_text()
    assert not DEVICE_API.findall(text), f"{name} includes a device API or a primary's header"


# The Intel engine: which files may name SYCL or Level Zero. The engine (engine/) works through gpu/gpu.h and sees neither, also not
# through a header. Beside the device layer's own sources these headers and the pass code launch kernels themselves.
INTEL = SRC / "recipes" / "types" / "sycl" / "intel"
SYCL_HEADER = re.compile(r'^\s*#\s*include\s*[<"]((?:sycl/|CL/|level_zero|ze_|zes_)[^>"]*)', re.M)
ANY_INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)
SYCL_FILES = {"kernel.h", "round_clock.h", "gpu/work.h", "native/core/lanes.h", "native/core/launch.h", "native/core/replay.cpp",
              "native/pass/linked.h"}


def test_sycl_headers_stay_in_the_device_layer_and_the_kernels():
    found = {str(path.relative_to(INTEL)) for path in INTEL.rglob("*") if path.suffix in NATIVE | {".inc"}
             and SYCL_HEADER.search(path.read_text(errors="ignore"))}
    layer = {name for name in found if name.startswith("kernels/") or re.fullmatch(r"gpu/\w+\.cpp", name)}
    assert found - layer == SYCL_FILES


def sycl_headers_reached(path):
    """[file, ..., SYCL header] for every SYCL or Level Zero header `path` reaches through the quoted includes of this tree."""
    chains, seen, waiting = [], {path}, [(path, (path.name,))]
    while waiting:
        file, chain = waiting.pop()
        text = file.read_text(errors="ignore")
        chains += [chain + (name,) for name in SYCL_HEADER.findall(text)]
        for name in ANY_INCLUDE.findall(text):
            target = next((p.resolve() for p in (file.parent / name, INTEL / name, SRC.parent / name) if p.is_file()), None)
            if target and target not in seen:
                seen.add(target)
                waiting.append((target, chain + (name,)))
    return chains


def test_the_intel_engine_reaches_no_sycl_header():
    files = [path.resolve() for path in (INTEL / "engine").iterdir() if path.suffix in NATIVE | {".inc"}] + [INTEL / "gpu" / "gpu.h"]
    assert len(files) > 2
    assert not [" > ".join(chain) for path in files for chain in sycl_headers_reached(path)]
    assert sycl_headers_reached(INTEL / "gpu" / "run.cpp")          # the walk follows includes
