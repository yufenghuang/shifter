"""Verify the exact release files and exercise the installed wheel on runners with NVIDIA, AMD and Intel GPUs."""

import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
import tomllib
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from check_wheel import CUDA_METADATA, check_wheel

PLATFORM = "manylinux_2_35_x86_64"
SYSTEM_SOURCES = "shifter-system-sources.tar.gz"
RUNTIME_PYTHON = "3.12"
GITHUB_ASSET_LIMIT = 2 * 2**30
BACKENDS = {"sm8x": ("cuda",), "sm120a": ("cuda",), "hip": ("hip",), "sycl": ("level_zero",), "mixed": ("cuda", "hip", "level_zero")}
VENDOR_TOOLS = ("nvcc", "hipcc", "icpx", "ocloc")
SYMBOL_LIMITS = {"GLIBC": (2, 35), "GLIBCXX": (3, 4, 30), "CXXABI": (1, 3, 13)}


def check_baseline(newer=False):
    """The release is built and tested on glibc 2.35. With an Intel GPU it is tested on a newer one, which Intel's driver needs."""
    name, version = platform.libc_ver()
    if platform.machine() != "x86_64" or name != "glibc" or version != "2.35" and not (newer and tuple(map(int, version.split("."))) > (2, 35)):
        raise RuntimeError("release packaging and qualification require Linux x86-64 with glibc 2.35")


def interpreter(root, version):
    return root / f"cpython-{version}-linux-x86_64-gnu/bin/python{version}"


def wheel_set(output, version):
    paths = {f"runtime/shifter_runtime-{version}-cp312-cp312-{PLATFORM}.whl"}
    found = {str(path.relative_to(output)) for path in output.rglob("*.whl")}
    if found != paths:
        raise ValueError(f"unexpected release wheels: missing {paths - found}, extra {found - paths}")
    return [output / path for path in sorted(paths)]


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def native_symbols(path):
    output = subprocess.check_output(["readelf", "--version-info", path], text=True)
    return re.findall(r"Name: (GLIBCXX|GLIBC|CXXABI)_([0-9.]+)\b", output)


def wheel_contents(wheel, version):
    if wheel.stat().st_size >= GITHUB_ASSET_LIMIT:
        raise ValueError(f"{wheel.name} must be under 2 GiB")
    if check_wheel(wheel, cuda=True, blackwell=True, hip=True, sycl=True, runtime_only=True) != version:
        raise ValueError(f"{wheel.name} has an unexpected version")
    with ZipFile(wheel) as archive, TemporaryDirectory() as directory:
        names = archive.namelist()
        (record,) = (name for name in names if name.endswith(".dist-info/RECORD"))
        rows = list(csv.reader(io.StringIO(archive.read(record).decode())))
        if len(names) != len(rows) or {row[0] for row in rows} != set(names):
            raise ValueError(f"{wheel.name} has an incomplete RECORD")
        expected_tag = "-".join(wheel.stem.rsplit("-", 3)[-3:])
        wheel_meta = archive.read(record.removesuffix("RECORD") + "WHEEL").decode()
        if re.findall(r"^Tag: (.+)$", wheel_meta, re.M) != [expected_tag]:
            raise ValueError(f"{wheel.name} has an unexpected internal Python or platform tag")
        if "shifter/_rocm/lib/libamdhip64.so.7" not in names:
            raise ValueError(f"{wheel.name} is missing the ROCm runtime")
        system = "shifter/_rocm/licenses/system/"
        required = {system + path for path in ("LGPL-2.1", "LGPL-3", "GPL-2", "GPL-3",
                                              "libelf1/copyright", "libnuma1/copyright")}
        required.add(record.removesuffix("RECORD") + "licenses/components/shifter-runtime/third_party/attribution/kfd-ioctl-LICENSE")
        if missing := required.difference(names):
            raise ValueError(f"missing redistribution notices: {sorted(missing)}")
        if "80" not in json.loads(archive.read(CUDA_METADATA))["cuda_architectures"]:
            raise ValueError(f"{wheel.name} is missing the general CUDA path")
        python_tag = expected_tag.split("-", 1)[0][2:]
        modules = set()
        for name, digest, size in rows:
            if name == record:
                if digest or size:
                    raise ValueError("RECORD must omit its own checksum")
                continue
            with archive.open(name) as stream:
                actual = hashlib.file_digest(stream, "sha256").digest()
            encoded = base64.urlsafe_b64encode(actual).rstrip(b"=").decode()
            if digest != "sha256=" + encoded or int(size) != archive.getinfo(name).file_size:
                raise ValueError(f"{wheel.name} RECORD mismatch for {name}")
            if re.search(r"\.so(\.[0-9.]+)?$", name):
                lib = Path(directory) / "native.so"
                with archive.open(name) as source, lib.open("wb") as target:
                    shutil.copyfileobj(source, target)
                for namespace, symbol in native_symbols(lib):
                    if tuple(map(int, symbol.split("."))) > SYMBOL_LIMITS[namespace]:
                        raise ValueError(f"{wheel.name}: {name} requires {namespace}_{symbol}")
                filename = Path(name).name
                if filename.startswith(("_cuda.", "_shifter_quant.")):
                    if f".cpython-{python_tag}-" not in filename:
                        raise ValueError(f"{wheel.name} has a mismatched native binding: {name}")
                    modules.add(str(Path(name).parent))
        if modules != {"shifter", "shifter/_cuda_sm120a", "shifter_quant"}:
            raise ValueError(f"{wheel.name} is missing a native binding")


def verify(output, version, revision):
    files = {}
    for wheel in wheel_set(output, version):
        wheel_contents(wheel, version)
        files[str(wheel.relative_to(output))] = {"sha256": sha256_file(wheel), "bytes": wheel.stat().st_size}
        print(f"Verified {wheel.name} ({wheel.stat().st_size:,} bytes)", flush=True)
    manifest = {"revision": revision, "version": version, "platform": PLATFORM, "wheels": files}
    manifest["system_sources_sha256"] = sha256_file(output / SYSTEM_SOURCES)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def read_manifest(output):
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest.get("system_sources_sha256") != sha256_file(output / SYSTEM_SOURCES):
        raise ValueError("system library sources changed after verification")
    wheels = wheel_set(output, manifest["version"])
    if manifest["platform"] != PLATFORM or set(manifest["wheels"]) != {str(wheel.relative_to(output)) for wheel in wheels}:
        raise ValueError("release manifest does not match the configured platform and wheels")
    for wheel in wheels:
        archive = manifest["wheels"][str(wheel.relative_to(output))]
        if archive != {"sha256": sha256_file(wheel), "bytes": wheel.stat().st_size}:
            raise ValueError(f"release artifact changed after verification: {wheel.name}")
    return manifest, wheels


def check_cuda(python, backend):
    code = """
import json
from shifter.installation.native_components import activate_cuda_backend
activate_cuda_backend([0])
from shifter import _cuda
from shifter_quant._binding import lib
assert lib.shq_abi_version() == 3
print(json.dumps(_cuda.device_capabilities(0)))
"""
    device = json.loads(subprocess.check_output([python, "-c", code], text=True).splitlines()[-1])
    arch = device["architecture"]
    if backend == "sm120a":
        expected = arch == "sm_120" and device["compiled_architecture"] in ("120a", "120a-real")
    else:
        expected = arch.startswith("sm_8") and device["compiled_architecture"] == "80"
    if not expected or not device["compatible"]:
        raise ValueError(f"unexpected CUDA backend for {backend}: {device}")
    return device


def check_devices(python, apis):
    """The GPUs the installed runtime sees, by backend. Each backend must find one; what the machine lacks must not stop the others."""
    code = """
import json
from shifter.runtime.devices import discover
found = discover()
print(json.dumps([{"name": d.name, "gpu": d.pci or d.key, "apis": d.apis} for d in found]))
"""
    devices = json.loads(subprocess.check_output([python, "-c", code], text=True).splitlines()[-1])
    chosen = {api: next((device for device in devices if api in device["apis"]), None) for api in apis}
    if missing := [api for api, device in chosen.items() if device is None]:
        raise ValueError(f"the installed runtime finds no GPU for {', '.join(missing)}: {devices}")
    return chosen


def exercise_server(python, model, log_path, devices):
    with log_path.open("w") as log:
        server = subprocess.Popen(
            [python.with_name("shifter-runtime"), "serve", str(model), "--context-size", "8192", "--port", "0",
             "--speculative", "mtp", "--speculative-tokens", "3", "--device", ",".join(devices)],
            stdout=log, stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline and server.poll() is None:
            ready = next((line for line in log_path.read_text().splitlines() if line.startswith('{"status": "ready"')), None)
            if ready:
                break
            time.sleep(0.2)
        else:
            raise RuntimeError(f"server failed to start, see {log_path}")
        url = f"http://127.0.0.1:{json.loads(ready)['port']}"
        with urlopen(url + "/v1/models", timeout=10) as response:
            model_id = json.load(response)["data"][0]["id"]
        payload = {
            "model": model_id, "temperature": 0, "max_tokens": 16,
            "messages": [{"role": "user", "content": "Reply with only the capital of France."}],
            "chat_template_kwargs": {"enable_thinking": False},
            "include_performance": True,
        }

        def completion():
            return urlopen(Request(url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                   headers={"Content-Type": "application/json"}), timeout=30)

        with completion() as response:
            result = json.load(response)
        text = result["choices"][0]["message"]["content"]
        spec = result["shifter"]["performance"]["speculative"]
        if "Paris" not in text or spec["method"] != "mtp3":
            raise ValueError(f"unexpected SQ4 generation result: {text!r}, {spec}")
        payload["stream"] = True
        parts = []
        with completion() as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise ValueError("expected streaming event data")
            for line in response:
                if line.startswith(b"data:"):
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    parts.extend(choice["delta"].get("content") or "" for choice in json.loads(data)["choices"])
            else:
                raise ValueError("stream did not terminate")
        if "Paris" not in "".join(parts):
            raise ValueError("unexpected streaming generation result")
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def qualify(output, python_root, model, backend, reports):
    check_baseline(newer="level_zero" in BACKENDS[backend])
    if found := [tool for tool in VENDOR_TOOLS if shutil.which(tool)]:
        raise RuntimeError(f"qualification must run without vendor compilers on PATH: {', '.join(found)}")
    manifest, wheels = read_manifest(output)
    reports.mkdir(parents=True, exist_ok=True)
    results = {}
    for wheel in wheels:
        with TemporaryDirectory(prefix="shifter-release-") as temporary:
            subprocess.run([interpreter(python_root, RUNTIME_PYTHON), "-m", "venv", temporary], check=True)
            python = Path(temporary) / "bin/python"
            subprocess.run([python, "-m", "pip", "install", "--only-binary", ":all:", wheel], check=True)
            subprocess.run([python, "-m", "pip", "check"], check=True)
            devices = check_devices(python, BACKENDS[backend])
            if backend in ("sm8x", "sm120a"):
                devices["cuda"]["build"] = check_cuda(python, backend)
            for api, device in devices.items():
                exercise_server(python, model, reports / f"{wheel.stem}-{api}.log", [device["gpu"]])
            if len(devices) > 1:            # one model over the GPUs of several vendors
                exercise_server(python, model, reports / f"{wheel.stem}-split.log", [device["gpu"] for device in devices.values()])
        name = str(wheel.relative_to(output))
        results[name] = {"sha256": manifest["wheels"][name]["sha256"], "devices": devices}
        print(f"Installed and served with {wheel.name} on {', '.join(device['name'] for device in devices.values())}", flush=True)
    (reports / "qualification.json").write_text(json.dumps(
        {"revision": manifest["revision"], "backend": backend, "wheels": results}, indent=2,
    ) + "\n")


def confirm(output, reports, revision):
    manifest, _ = read_manifest(output)
    if manifest["revision"] != revision:
        raise ValueError("release manifest belongs to a different revision")
    digests = {name: wheel["sha256"] for name, wheel in manifest["wheels"].items()}
    for backend in BACKENDS:
        path = reports / f"qualification-{backend}/qualification.json"
        if not path.is_file():
            raise ValueError(f"{backend} qualification receipt is missing")
        receipt = json.loads(path.read_text())
        if (receipt["revision"] != revision or receipt["backend"] != backend
                or {name: wheel["sha256"] for name, wheel in receipt["wheels"].items()} != digests):
            raise ValueError(f"{backend} did not qualify the exact release wheels")
    print(f"Every backend qualified the runtime wheel for {revision}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("verify", "qualify", "confirm"):
        command = sub.add_parser(action)
        command.add_argument("--output", type=Path, required=True)
        if action in ("verify", "confirm"):
            command.add_argument("--revision", required=True)
        if action in ("qualify", "confirm"):
            command.add_argument("--reports", type=Path, required=True)
        if action == "qualify":
            command.add_argument("--python-root", type=Path, default=Path("/opt/python"))
            command.add_argument("--model", type=Path, required=True)
            command.add_argument("--backend", choices=tuple(BACKENDS), required=True)
    args = parser.parse_args()
    if args.action == "verify":
        with (ROOT / "pyproject.toml").open("rb") as stream:
            version = tomllib.load(stream)["project"]["version"]
        verify(args.output, version, args.revision)
    elif args.action == "confirm":
        confirm(args.output, args.reports, args.revision)
    else:
        qualify(args.output, args.python_root, args.model.resolve(strict=True), args.backend, args.reports)


if __name__ == "__main__":
    main()
