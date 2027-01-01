"""A backend that is not part of the installation is an error that says how to get it."""
import sys

import pytest

from shifter.installation import native_components


@pytest.mark.parametrize("name, switch", list(native_components._BUILD_SWITCH.items()))
def test_a_backend_that_was_not_built_names_its_build_switch(name, switch, monkeypatch):
    monkeypatch.delattr(sys.modules["shifter"], name, raising=False)
    monkeypatch.delitem(sys.modules, f"shifter.{name}", raising=False)
    monkeypatch.setattr(sys.modules["shifter"], "__path__", [])
    with pytest.raises(RuntimeError, match=f"{switch}=ON"):
        native_components.compiled_module(name)


def test_a_missing_runtime_library_is_not_reported_as_a_missing_backend(monkeypatch):
    def fail(name):
        raise ImportError("libsycl.so.9: cannot open shared object file")

    monkeypatch.setattr(native_components, "import_module", fail)
    monkeypatch.delattr(sys.modules["shifter"], "_sycl_intel", raising=False)
    with pytest.raises(RuntimeError, match="SYCL backend cannot be loaded: libsycl"):
        native_components.compiled_module("_sycl_intel")


def test_an_older_cpp_library_is_explained(monkeypatch):
    def fail(name):
        raise ImportError("libstdc++.so.6: version `GLIBCXX_3.4.31' not found")

    monkeypatch.setattr(native_components, "import_module", fail)
    monkeypatch.delattr(sys.modules["shifter"], "_sycl_intel", raising=False)
    with pytest.raises(RuntimeError, match="older C\\+\\+ library"):
        native_components.compiled_module("_sycl_intel")
