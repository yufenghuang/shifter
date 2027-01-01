"""The CUDA and HIP modules are built from the same C++ types and load into one process for a split of both vendors."""
from pathlib import Path
import re

SOURCES = Path(__file__).resolve().parents[1] / "src/shifter"
REGISTERED = re.compile(r'py::(?:class_|enum_)<[^\n]*>\(\s*m\s*,\s*"(\w+)"([^\n]*)')


def test_each_vendors_module_keeps_its_types_to_itself():
    """If one module registers a type for the whole process, pybind11 refuses None for it in the other, a default None included."""
    for vendor, models in (("cuda", "native"), ("hip", "hip_native")):
        found = 0
        folders = [SOURCES / f"recipes/types/{vendor}/bindings", SOURCES / f"processing/{vendor}/native"]
        for source in [*(file for folder in folders for file in folder.rglob("*.cpp")), *SOURCES.glob(f"recipes/shifter/*/{models}/bindings.cpp")]:
            for name, options in REGISTERED.findall(source.read_text()):
                found += 1
                assert "py::module_local()" in options, f"{source.name}: {name}"
        shared = (SOURCES / f"recipes/types/{vendor}/bindings/{vendor}.cpp").read_text()
        assert "qwen4_moe" not in shared        # a model binds its program beside its recipe
        assert found > 9
