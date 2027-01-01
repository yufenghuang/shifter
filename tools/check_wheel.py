"""Check that a combined Shifter wheel carries its CLI, SDK and notices."""

import argparse
from configparser import ConfigParser
from email.parser import BytesParser
import json
from pathlib import Path
import re
from zipfile import ZipFile

CUDA_METADATA = "shifter/recipes/types/cuda/component.json"
BLACKWELL_DIR = "shifter/_cuda_sm120a/"
BLACKWELL_METADATA = BLACKWELL_DIR + "component.json"
CUDA_LIBRARIES = (
    "libshifter_native_core.so", "libshifter_native_cpu.so",
    "libshifter_native_ops.so", "libshifter_native_pquant_e0.so",
)
SYCL_MODULES = ("_sycl_intel", "_sycl_intel_prefill", "_transfer_sycl")
QUANT_BLACKWELL = "shifter_quant/libshifter_quant_e0m3.so"


def blackwell_members(wheel, metadata_path):
    declaration = json.loads(wheel.read(metadata_path))
    if declaration.get("cuda_architectures") not in (["120a"], ["120a-real"]):
        raise ValueError("Blackwell backend requires a dedicated SM120a build")
    features = declaration.get("features", {})
    if not all(features.get(name) is True for name in ("tma", "e0m3")):
        raise ValueError("Blackwell backend is missing optimized CUDA features")
    names = set(wheel.namelist())
    bindings = {name for name in names if name.startswith(BLACKWELL_DIR + "_cuda.") and name.endswith(".so")}
    required = {BLACKWELL_DIR + name for name in CUDA_LIBRARIES} | {QUANT_BLACKWELL}
    if len(bindings) != 1 or not required <= names:
        raise ValueError("missing Blackwell CUDA binding or libraries")
    return required | bindings


# Shifter runs on CUDA, HIP and SYCL. A wheel holds no Vulkan code, compiled shaders or loader dependency.
VULKAN_MEMBER = re.compile(r"vulkan|\.(?:spv|slang|glsl|comp)$", re.IGNORECASE)
VULKAN_BINARY = re.compile(rb"libvulkan|vkGetInstanceProcAddr|vkCreateInstance|vkCreateDevice")


def vulkan_members(wheel):
    """Members of an open wheel that name Vulkan, are shaders, or are libraries that use its loader."""
    return sorted(name for name in wheel.namelist() if VULKAN_MEMBER.search(name)
                  or (re.search(r"\.(?:so|pyd|dll)(?:\.[\d.]+)?$", name) and VULKAN_BINARY.search(wheel.read(name))))


def check_wheel(path: Path, *, cuda: bool, blackwell: bool = False, runtime_only: bool = False, hip: bool = False, sycl: bool = False) -> str:
    with ZipFile(path) as wheel:
        names = set(wheel.namelist())
        (metadata_path,) = (name for name in names if name.endswith(".dist-info/METADATA"))
        info = metadata_path.removesuffix("METADATA")
        metadata = BytesParser().parsebytes(wheel.read(metadata_path))
        if metadata["Name"] != "shifter-runtime":
            raise ValueError("expected the combined shifter-runtime distribution")
        runtime_dependencies = {"nvidia-cuda-runtime", "nvidia-cublas", "intel-sycl-rt"}
        requirements = {
            re.split(r"[ ;<>=!~\[(]", requirement, maxsplit=1)[0].lower().replace("_", "-")
            for requirement in metadata.get_all("Requires-Dist", [])
        }
        expected = ({"nvidia-cuda-runtime", "nvidia-cublas"} if cuda else set()) | ({"intel-sycl-rt"} if sycl else set())
        if requirements & runtime_dependencies != expected:
            raise ValueError("vendor runtime dependencies do not match the requested wheel type")

        entry_points = ConfigParser()
        entry_points.read_string(wheel.read(info + "entry_points.txt").decode("utf-8"))
        expected_scripts = {"shifter-runtime": "shifter.cli:runtime_main"}
        if not runtime_only:
            expected_scripts["shifter"] = "shifter_launcher.cli:main"
        if dict(entry_points["console_scripts"]) != expected_scripts:
            raise ValueError("unexpected Shifter CLI entry points")
        has_launcher = any(name.startswith("shifter_launcher/") for name in names)
        if has_launcher == runtime_only:
            raise ValueError("launcher payload does not match the requested wheel type")

        required = {
            "shifter/cli.py",
            "shifter_quant/_binding.py",
            "shifter_quant/include/shifter_quant/shifter_quant.h",
            info + "licenses/LICENSE",
            info + "licenses/THIRD_PARTY_NOTICES",
            info + "licenses/components/shifter-runtime/third_party/attribution/basalt-LICENSE",
            info + "licenses/components/shifter-runtime/third_party/attribution/strata-LICENSE",
            info + "licenses/components/shifter-runtime/third_party/attribution/radiance-LICENSE",
            info + "licenses/components/shifter-runtime/third_party/attribution/radiance-NOTICE",
            info + "licenses/components/shifter-runtime/NOTICE",
            info + "licenses/components/shifter-quant/NOTICE",
            info + "licenses/components/shifter-runtime/third_party/attribution/native-cuda-LICENSE",
        }
        if cuda:
            required.add(CUDA_METADATA)
            required.update("shifter/" + name for name in CUDA_LIBRARIES)
        missing = required - names
        if missing:
            raise ValueError("missing wheel files: " + ", ".join(sorted(missing)))

        if found := vulkan_members(wheel):
            raise ValueError("Vulkan files in the wheel: " + ", ".join(found))

        libraries = {name for name in names if name.endswith((".so", ".pyd"))}
        if not any(name.startswith("shifter_quant/_shifter_quant.") for name in libraries):
            raise ValueError("missing native Quant library")
        if any(name.startswith("shifter/_cuda.") for name in libraries) != cuda:
            raise ValueError("CUDA extension does not match the requested wheel type")
        for wanted, name, modules in ((hip, "HIP", ("_hip",)), (sycl, "SYCL", SYCL_MODULES)):
            for module in modules:
                if any(library.startswith(f"shifter/{module}.") for library in libraries) != wanted:
                    raise ValueError(f"{name} extension {module} does not match the requested wheel type")
        if blackwell:
            blackwell_members(wheel, BLACKWELL_METADATA)
        return metadata["Version"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--hip", action="store_true")
    parser.add_argument("--sycl", action="store_true")
    parser.add_argument("--blackwell", action="store_true", help="require both CUDA backends")
    parser.add_argument("--runtime-only", action="store_true", help="require only the direct runtime command")
    args = parser.parse_args()
    print(f"Verified Shifter {check_wheel(args.wheel, cuda=args.cuda or args.blackwell, blackwell=args.blackwell, runtime_only=args.runtime_only, hip=args.hip, sycl=args.sycl)} wheel")
