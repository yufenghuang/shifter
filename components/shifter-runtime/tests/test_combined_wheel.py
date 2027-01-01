"""tools/combine_backend_wheels.py joins the backends of several wheels and keeps the first one's metadata."""
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import combine_backend_wheels as tool  # noqa: E402

NAME, INFO = "shifter_runtime-1-cp312-cp312-linux_x86_64.whl", "shifter_runtime-1.dist-info/"
MODULES = {"cuda": [tool.CUDA_METADATA, "shifter/_cuda.so"], "hip": ["shifter/_hip.so"], "sycl": [f"shifter/{name}.so" for name in tool.SYCL_MODULES]}

METADATA = {name: "Name: shifter-runtime\nRequires-Dist: numpy\n" + vendor + 'Requires-Dist: pytest; extra == "test"\n\ntext\n' for name, vendor in
            {"cuda": "Requires-Dist: nvidia\n", "hip": "", "sycl": "Requires-Dist: intel\n"}.items()}


@pytest.fixture
def wheels(tmp_path, monkeypatch):
    checked = []
    monkeypatch.setattr(tool, "check_wheel", lambda path, **held: checked.append(held))

    def make(backend, shared=b"same"):
        path = tmp_path / backend / NAME
        path.parent.mkdir()
        with ZipFile(path, "w") as wheel:
            for name, data in ("shifter/cli.py", shared), *((name, backend) for name in MODULES[backend]), (INFO + "METADATA", METADATA[backend]), (INFO + "RECORD", ""):
                wheel.writestr(name, data)
        return path
    return make, checked, tmp_path / "out"


def test_the_combined_wheel_holds_every_backend_and_what_each_requires(wheels):
    make, checked, out = wheels
    path = tool.combine([make("cuda"), make("hip"), make("sycl")], out)
    with ZipFile(path) as wheel:
        names = wheel.namelist()
        assert sorted(names) == sorted({"shifter/cli.py", *sum(MODULES.values(), []), INFO + "METADATA", INFO + "RECORD"})
        assert wheel.read(INFO + "METADATA").decode() == METADATA["cuda"].replace("nvidia\n", "nvidia\nRequires-Dist: intel\n")
        assert {line.split(",")[0] for line in wheel.read(INFO + "RECORD").decode().splitlines()} == set(names)
    assert checked[-1] == {"cuda": True, "hip": True, "sycl": True, "blackwell": False}


def test_the_blackwell_backend_stays_in_the_combined_wheel(wheels, monkeypatch):
    make, checked, out = wheels
    monkeypatch.setitem(MODULES, "cuda", [*MODULES["cuda"], tool.BLACKWELL_METADATA, "shifter/_cuda_sm120a/_cuda.so"])
    with ZipFile(tool.combine([make("cuda"), make("hip")], out)) as wheel:
        assert {tool.BLACKWELL_METADATA, "shifter/_cuda_sm120a/_cuda.so"} <= set(wheel.namelist())
    assert checked[-1]["blackwell"]


def test_wheels_of_different_sources_are_refused(wheels):
    make, _, out = wheels
    with pytest.raises(ValueError, match="differ in shifter/cli.py"):
        tool.combine([make("hip"), make("sycl", b"other")], out)


def test_the_order_of_the_wheels_is_free(wheels):
    make, checked, out = wheels
    with ZipFile(tool.combine([make("hip"), make("cuda")], out)) as wheel:
        assert "Requires-Dist: nvidia\n" in wheel.read(INFO + "METADATA").decode()
    assert checked[-1]["cuda"] and checked[-1]["hip"]


def test_the_wheel_requires_what_the_runtime_package_does():
    """Its list is one of its own (pyproject.toml at the top): Pillow was added to the package's alone, and an installed runtime had no images."""
    import re
    import tomllib
    from pathlib import Path

    runtime = Path(__file__).parents[1] / "pyproject.toml"
    listed = lambda path: tomllib.loads(path.read_text())  # noqa: E731
    name = lambda line: re.match(r"[A-Za-z0-9-]+", line)[0].lower()  # noqa: E731
    (wheel,) = listed(runtime.parents[2] / "pyproject.toml")["tool"]["dynamic-metadata"]
    needed = {name(line) for line in listed(runtime)["project"]["dependencies"]} - {"shifter-quant"}       # which the wheel holds
    assert needed <= {name(line) for line in wheel["base"]}
