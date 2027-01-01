"""Install and run the Shifter runtime from a public GitHub release."""
import argparse
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
from importlib.util import find_spec
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen

RELEASES = "https://github.com/yufenghuang/shifter/releases"
TAG = re.compile(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
ASSET = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*")
PYTHON_ARCHIVE = re.compile(r"shifter-python-(3\.12\.[0-9]+)-linux-x86_64\.tar\.gz")
WHEEL_SUFFIX = "-cp312-cp312-manylinux_2_35_x86_64.whl"


def runtime_root():
    cache = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return Path(os.environ.get("SHIFTER_RUNTIME_HOME") or cache / "shifter/runtime").expanduser().resolve()


def parse_tag(tag):
    match = TAG.fullmatch(tag)
    if match is None:
        raise ValueError("expected a stable version such as v0.2.0")
    return tuple(map(int, match.groups()))


def read_state(root):
    path = root / "state.json"
    if not path.exists():
        return {}
    state = json.loads(path.read_text())
    if not isinstance(state, dict):
        raise ValueError("invalid managed runtime state")
    for name in state.values():
        if not isinstance(name, str) or not ASSET.fullmatch(name):
            raise ValueError("invalid managed runtime state")
    return state


def write_state(root, state):
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as stream:
        path = Path(stream.name)
        json.dump(state, stream)
    try:
        path.replace(root / "state.json")
    finally:
        path.unlink(missing_ok=True)


@contextmanager
def install_lock(root):
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / "install.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def check_platform():
    libc = os.confstr("CS_GNU_LIBC_VERSION") if sys.platform == "linux" else None
    if (
        sys.platform != "linux"
        or platform.machine() != "x86_64"
        or not libc
        or not libc.startswith("glibc ")
        or tuple(map(int, libc.split()[1].split("."))) < (2, 35)
    ):
        raise ValueError("the managed runtime requires Linux x86-64 with glibc 2.35 or newer")


def release_manifest(requested):
    location = "latest/download" if requested is None else f"download/{requested}"
    with urlopen(f"{RELEASES}/{location}/runtime-manifest.json", timeout=30) as response:
        manifest = response.read(65537)
    if len(manifest) > 65536:
        raise ValueError("the runtime manifest exceeds 64 KiB")
    data = json.loads(manifest)
    if data["schema"] != 1:
        raise ValueError("unsupported runtime manifest, update the Shifter launcher with pip")
    tag = data["tag"]
    parse_tag(tag)
    if requested is not None and tag != requested:
        raise ValueError("runtime manifest version differs from the requested release")
    entry = data["targets"]["linux-x86_64-cuda"]
    return tag, entry


def fetch_asset(tag, entry, directory):
    filename = entry["name"]
    digest = entry["sha256"]
    if not ASSET.fullmatch(filename) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("invalid runtime asset metadata")
    output = directory / filename
    hasher = hashlib.sha256()
    with urlopen(f"{RELEASES}/download/{tag}/{filename}", timeout=60) as response, output.open("xb") as stream:
        while (chunk := response.read(1024 * 1024)):
            hasher.update(chunk)
            stream.write(chunk)
    if hasher.hexdigest() != digest:
        raise ValueError(f"checksum mismatch for {filename}")
    return output


def child_env():
    return {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}


def run_python(python, *args):
    return subprocess.run([python, "-I", *args], env=child_env(), check=True, text=True)


def install_runtime(root, tag, entry):
    expected = f"shifter_runtime-{tag[1:]}{WHEEL_SUFFIX}"
    python_version = PYTHON_ARCHIVE.fullmatch(entry["python"]["name"])
    if entry["wheel"]["name"] != expected or python_version is None:
        raise ValueError("release does not contain the expected CPython 3.12 runtime assets")
    if not hasattr(tarfile, "data_filter"):
        raise ValueError("update the launcher Python to a security-patched release with tar extraction filters")
    runtimes = root / "versions"
    runtimes.mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=tag + "-", dir=runtimes))
    installed = False
    try:
        with tempfile.TemporaryDirectory(dir=root) as staging:
            staging = Path(staging)
            archive = fetch_asset(tag, entry["python"], staging)
            wheel = fetch_asset(tag, entry["wheel"], staging)
            with tarfile.open(archive, "r:gz") as bundle:
                bundle.extractall(directory, filter="data")
            python = directory / "python/bin/python3.12"
            run_python(python, "-c",
                       "import platform, sys; assert platform.python_version() == sys.argv[1]",
                       python_version[1])
            run_python(python, "-m", "venv", str(directory / "env"))
            interpreter = directory / "env/bin/python"
            run_python(interpreter, "-m", "pip", "install", "--disable-pip-version-check", "--only-binary=:all:", str(wheel))
            run_python(interpreter, "-m", "pip", "check")
            run_python(interpreter, "-m", "shifter.cli", "--version")
        (directory / "tag").write_text(tag)
        installed = True
        return directory.name
    finally:
        if not installed:
            shutil.rmtree(directory)


def manage(root, command, requested=None):
    check_platform()
    if requested is not None:
        parse_tag(requested)
    with install_lock(root):
        state = read_state(root)
        current = state.get("current")
        if command == "rollback":
            previous = state.get("previous")
            if not previous or not (root / "versions" / previous / "env/bin/python").is_file():
                raise ValueError("no previous runtime is available")
            write_state(root, {"current": previous, "previous": current})
            print("Switched to", (root / "versions" / previous / "tag").read_text())
            return
        if current and not (root / "versions" / current / "env/bin/python").is_file():
            current = None
        if current and command == "init" and requested is None:
            print("Shifter is already initialized. Run 'shifter update' to check for a newer runtime.")
            return
        if not current and command == "update":
            raise ValueError("no Shifter runtime is installed. Run 'shifter init' first")
        tag, entry = release_manifest(requested)
        if current:
            current_tag = (root / "versions" / current / "tag").read_text()
            if current_tag == tag:
                print(f"Shifter runtime {tag} is already installed.")
                return
            if command == "update" and parse_tag(tag) < parse_tag(current_tag):
                raise ValueError(f"installed runtime {current_tag} is newer than the latest release {tag}")
        installed = install_runtime(root, tag, entry)
        new_state = {"current": installed}
        if current:
            new_state["previous"] = current
        write_state(root, new_state)
        print(f"Shifter runtime {tag} is ready.")


def bundled_engine():
    if find_spec("shifter") is not None and find_spec("shifter.cli") is not None:
        from shifter.cli import main

        return main
    return None


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        engine = bundled_engine()
        if args == ["--launcher-version"]:
            distribution = "shifter-runtime" if engine else "shifter-launcher"
            print(f"shifter launcher {version(distribution)}")
            return 0
        if engine:
            if args and args[0] in {"init", "update", "rollback"}:
                if args == ["init"]:
                    print("The locally installed engine is ready.")
                    return 0
                raise ValueError("the local engine is updated by rebuilding it from source")
            return engine(args)
        root = runtime_root()
        if args and args[0] in {"init", "update", "rollback"}:
            parser = argparse.ArgumentParser(prog=f"shifter {args[0]}")
            if args[0] == "init":
                parser.add_argument("--version", metavar="TAG", help="initialize from a specific stable release")
            settings = parser.parse_args(args[1:])
            manage(root, args[0], getattr(settings, "version", None))
            return 0
        state = read_state(root)
        current = state.get("current")
        if not args or args in (["--help"], ["-h"]):
            print("Run shifter serve to start the engine and initialize it on first use.\n"
                  "Use shifter init to initialize in advance, shifter update to upgrade, "
                  "or shifter rollback to switch back.")
            return 0
        python = root / "versions" / current / "env/bin/python" if current else None
        if python is None or not python.is_file():
            if args[0] != "serve":
                raise ValueError("no usable Shifter runtime is installed. Run 'shifter init' first")
            if "-h" in args[1:] or "--help" in args[1:]:
                print("Usage: shifter serve MODEL [options]\n"
                      "Run shifter init to make the full engine help available.")
                return 0
            print("Initializing the Shifter runtime for first use.", file=sys.stderr, flush=True)
            manage(root, "init")
            current = read_state(root)["current"]
            python = root / "versions" / current / "env/bin/python"
        os.execve(str(python), [str(python), "-I", "-m", "shifter.cli", *args], child_env())
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError, subprocess.CalledProcessError) as error:
        print(f"shifter: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
