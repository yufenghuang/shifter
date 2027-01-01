"""Select matching native code and runtime requirements for the combined wheel."""

from contextlib import contextmanager
from contextvars import ContextVar
import os
import platform
import sys

from scikit_build_core import build
from scikit_build_core.builder.builder import get_cmake_args_from_settings
from scikit_build_core.builder.cmake_args import iter_cmake_defines
from scikit_build_core.settings.skbuild_read_settings import SettingsReader


_backends = ContextVar("backends", default=())       # of this wheel that need runtime packages

build_sdist = build.build_sdist
get_requires_for_build_sdist = build.get_requires_for_build_sdist
get_requires_for_build_wheel = build.get_requires_for_build_wheel
get_requires_for_build_editable = build.get_requires_for_build_editable


def dynamic_metadata(settings, project):
    return {"dependencies": settings["base"] + [requirement for name in _backends.get() for requirement in settings[name]]}


def dynamic_wheel(settings):
    return {"dependencies": True}


def _option(settings, name, default):
    """A boolean CMake option, as this build sets it."""
    value = settings.cmake.define.get(name, default)
    for define in iter_cmake_defines(get_cmake_args_from_settings(settings, os.environ)):
        if define.name == name:
            value = define.value
    normalized = str(value).upper()
    if normalized in {"ON", "TRUE", "YES", "Y", "1"}:
        return True
    if normalized in {"OFF", "FALSE", "NO", "N", "0", ""}:
        return False
    raise ValueError(f"{name} must be a boolean CMake option, got {value!r}")


@contextmanager
def _wheel_config(config_settings, state):
    config = dict(config_settings or {})
    reader = SettingsReader.from_file("pyproject.toml", config, state=state)
    settings = reader.settings
    cuda_default = sys.platform == "linux" and platform.machine().lower() in {
        "x86_64", "amd64", "aarch64", "arm64",
    }
    cuda = _option(settings, "SHIFTER_BUILD_CUDA", cuda_default)
    sycl = _option(settings, "SHIFTER_BUILD_SYCL", False)

    mode = "ON" if cuda else "OFF"
    config["cmake.define.SHIFTER_BUILD_CUDA"] = mode
    config["cmake.define.SHIFTER_WHEEL_CUDA"] = mode
    token = _backends.set(tuple(name for name, wanted in (("cuda", cuda), ("sycl", sycl)) if wanted))
    try:
        yield config
    finally:
        _backends.reset(token)


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    with _wheel_config(config_settings, "metadata_wheel") as config:
        return build.prepare_metadata_for_build_wheel(metadata_directory, config)


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    with _wheel_config(config_settings, "wheel") as config:
        return build.build_wheel(wheel_directory, config, metadata_directory)


def prepare_metadata_for_build_editable(metadata_directory, config_settings=None):
    with _wheel_config(config_settings, "metadata_editable") as config:
        return build.prepare_metadata_for_build_editable(metadata_directory, config)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    with _wheel_config(config_settings, "editable") as config:
        return build.build_editable(wheel_directory, config, metadata_directory)
