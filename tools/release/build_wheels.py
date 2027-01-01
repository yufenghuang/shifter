"""Build the compact GitHub and PyPI artifacts inside the Ubuntu 22.04 release image.

The CUDA backends are built here. The AMD and Intel ones come as wheels of the same revision, built in the same image with
their vendor's compiler (docs/install.md), and join the CUDA wheel: `--hip-wheel HIP.whl --sycl-wheel SYCL.whl`. The ROCm runtime goes
into the wheel. Those of NVIDIA and Intel are packages that it requires."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
from ctypes import CDLL, c_int, c_size_t, c_void_p, create_string_buffer
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from combine_backend_wheels import combine as combine_backends
from combine_cuda_wheels import combine
from rocm_runtime import add_runtime
from verify_wheels import PLATFORM, RUNTIME_PYTHON, SYSTEM_SOURCES, check_baseline, interpreter, sha256_file, verify

OPS = "libshifter_native_ops.so"
# Libraries that come with the machine: NVIDIA's from pip, AMD's with ROCm, Intel's with the oneAPI runtime.
PROVIDED = ("libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13", "libcuda.so.1",
            "libamdhip64.so.7", "libhsa-runtime64.so.1", "libhipblas.so.3", "libhipblaslt.so.1", "librocprofiler-sdk-roctx.so.1",
            "libsycl.so.9", "libsvml.so", "libirng.so", "libimf.so", "libintlc.so.5")


def run(args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def runpath(path):
    dynamic = subprocess.check_output(["readelf", "-d", path], text=True)
    return re.search(r"\(RUNPATH\).*?\[(.*?)\]", dynamic)[1]


def any_rocm(value):
    """The run path without the ROCm version of the build machine: every 7.x installation links itself to /opt/rocm."""
    return re.sub(r"/opt/rocm-[0-9.]+/", "/opt/rocm/", value)


def set_runpath(path, value):
    run(["patchelf", "--set-rpath", value, path])


def build_arch(arch, native_dir, wheel_dir, args):
    env = dict(os.environ, CC="/usr/bin/gcc-12", CXX="/usr/bin/g++-12",
               CMAKE_BUILD_PARALLEL_LEVEL=str(max(1, args.jobs // 2)))
    python = interpreter(args.python_root, RUNTIME_PYTHON)
    pybind = subprocess.check_output([python, "-m", "pybind11", "--cmakedir"], text=True).strip()
    command = [
        python, "-m", "pip", "wheel",
        "--no-build-isolation", "--no-deps", "-v", "-w", wheel_dir, ROOT,
        f"-Cbuild-dir={native_dir}", f"-Ccmake.define.CMAKE_CUDA_ARCHITECTURES={arch}",
        f"-Ccmake.define.SHIFTER_STAGE_BLACKWELL_WHEEL={'ON' if arch == '120a' else 'OFF'}",
        "-Ccmake.define.CMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12",
        f"-Ccmake.define.CUDAToolkit_ROOT={args.cuda_home}",
        f"-Ccmake.define.pybind11_DIR={pybind}",
    ]
    if args.cutlass_include:
        command.append(f"-Ccmake.define.SHIFTER_NATIVE_CUTLASS_INCLUDE_DIR={args.cutlass_include}")
    log = wheel_dir.parent / f"build-{arch}.log"
    try:
        with log.open("w") as file:
            run(command, cwd=ROOT, env=env, stdout=file, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"CUDA {arch} build failed. See {log}") from error
    wheel, = wheel_dir.glob("*.whl")
    print(f"Built CUDA {arch}", flush=True)
    return wheel


def ninja_commands(native_dir, target):
    return subprocess.check_output(["ninja", "-t", "commands", target],
                                   cwd=native_dir, text=True).splitlines()


def link_arguments(line):
    return shlex.split(line.removeprefix(": && ").split(" && ", 1)[0])


def compact_ops(arch, native_dir, output):
    """Keep the SM80 PTX fallback and the optimized SM120a cubins."""
    device, host = ninja_commands(native_dir, "shifter_native_ops")[-2:]
    device, host = shlex.split(device), link_arguments(host)
    if "-dlink" not in device or not host[host.index("-o") + 1].endswith("/" + OPS):
        raise ValueError("unexpected CUDA link commands")
    native_only = arch == "120a"
    selector = ["--arch", "sm_120a"] if native_only else ["-gencode", "arch=compute_80,code=compute_80"]
    output.mkdir(parents=True, exist_ok=True)

    objects = [item for item in host if item.endswith(".cu.o") and "/shifter_native_ops.dir/" in item]

    def prune_object(item):
        path = output / item
        path.parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(["nvprune", "--no-relocatable-elf", *selector, native_dir / item, "-o", path],
                                capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"nvprune failed for {item}: {result.stderr}")
        return item, str(path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        replacements = dict(pool.map(prune_object, objects))
    if native_only:
        archive, = (item for item in host if item.endswith("/libshifter_native_ops_non_rdc.a"))
        native_archive = output / "sm120a-ops.a"
        run(["nvprune", "--arch", "sm_120a", native_dir / archive, "-o", native_archive])
        replacements[archive] = str(native_archive)

    old_object = device[device.index("-o") + 1]
    device_object = output / "cmake_device_link.o"
    replacements[old_object] = str(device_object)
    device[device.index("-o") + 1] = str(device_object)
    if native_only:
        device = [item.replace("[compute_120a,sm_120a]", "sm_120a") for item in device]
    run([device[0], "--compress-mode=size", *device[1:]], cwd=native_dir)

    lib = output / OPS
    host = [replacements.get(arg, arg) for arg in host if not arg.startswith("-Wl,--dependency-file=")]
    host[host.index("-o") + 1] = str(lib)
    run(host, cwd=native_dir)
    return lib


def rewrite_wheel(source, target, transform, compact=False):
    with zipfile.ZipFile(source) as base, zipfile.ZipFile(
        target, "w", zipfile.ZIP_DEFLATED, compresslevel=12 if compact else 1,
    ) as out:
        record, = (name for name in base.namelist() if name.endswith(".dist-info/RECORD"))
        table = StringIO(newline="")
        rows = csv.writer(table, lineterminator="\n")
        for entry in base.infolist():
            if entry.is_dir() or entry.filename == record:
                continue
            transformed = transform(entry.filename, base.read(entry))
            if transformed is None:
                continue
            name, data = transformed
            out.writestr(name, data)
            digest = base64.urlsafe_b64encode(sha256(data).digest()).rstrip(b"=").decode()
            rows.writerow([name, "sha256=" + digest, len(data)])
        rows.writerow([record, "", ""])
        out.writestr(record, table.getvalue())


def enable_compact_zip():
    # CPython 3.12's zipfile writer accepts a raw DEFLATE compressor. Keep
    # ordinary ZIP files and use libdeflate only at the release compression level.
    lib = CDLL("libdeflate.so.0")
    lib.libdeflate_alloc_compressor.argtypes = [c_int]
    lib.libdeflate_alloc_compressor.restype = c_void_p
    lib.libdeflate_deflate_compress_bound.argtypes = [c_void_p, c_size_t]
    lib.libdeflate_deflate_compress_bound.restype = c_size_t
    lib.libdeflate_deflate_compress.argtypes = [c_void_p, c_void_p, c_size_t, c_void_p, c_size_t]
    lib.libdeflate_deflate_compress.restype = c_size_t
    lib.libdeflate_free_compressor.argtypes = [c_void_p]
    default_compressor = zipfile._get_compressor

    class RawDeflate:
        def compress(self, data):
            self.data = data
            return b""

        def flush(self):
            handle = lib.libdeflate_alloc_compressor(12)
            if not handle:
                raise MemoryError("libdeflate allocation failed")
            try:
                bound = lib.libdeflate_deflate_compress_bound(handle, len(self.data))
                buffer = create_string_buffer(bound)
                size = lib.libdeflate_deflate_compress(handle, self.data, len(self.data), buffer, bound)
                if not size:
                    raise ValueError("libdeflate failed")
                return buffer[:size]
            finally:
                lib.libdeflate_free_compressor(handle)

    def compressor(kind, level=None):
        return RawDeflate() if level == 12 else default_compressor(kind, level)

    zipfile._get_compressor = compressor


def runtime_payload(name, data):
    if name.startswith("shifter_launcher/") or "/licenses/components/shifter-launcher/" in name:
        return None
    if name.endswith(".dist-info/entry_points.txt"):
        data = b"[console_scripts]\nshifter-runtime = shifter.cli:runtime_main\n"
    if name.endswith(".dist-info/METADATA"):
        data = data.replace(b"License-File: components/shifter-launcher/LICENSE\n", b"")
    return name, data


def compact_wheel(source, target, libraries):
    with TemporaryDirectory() as directory:
        tmp = Path(directory) / "lib.so"

        def transform(name, data):
            if not name.endswith(".so"):
                return runtime_payload(name, data)
            tmp.write_bytes(data)
            if name in libraries:
                path = runpath(tmp)
                shutil.copyfile(libraries[name], tmp)
                set_runpath(tmp, path)
            elif b"/opt/rocm-" in data and (path := runpath(tmp)) != any_rocm(path):
                set_runpath(tmp, any_rocm(path))
            run(["strip", "--strip-unneeded", tmp])
            return name, tmp.read_bytes()

        rewrite_wheel(source, target, transform, compact=True)


def package_system_sources(wheel, output, sources):
    """Match the auditwheel inputs and include every file listed by Ubuntu's source descriptors."""
    files = {sources / "packages.txt"}
    packages = (sources / "packages.txt").read_text().splitlines()
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    for binary, library in (("libelf1", "libelf"), ("libnuma1", "libnuma")):
        package = subprocess.check_output(
            ["dpkg-query", "-W", "-f=${source:Package}=${source:Version}", binary], text=True)
        if package not in packages:
            raise ValueError(f"missing matching source for {package}")
        # auditwheel names each copy with the first eight digits of the original SHA-256.
        paths = subprocess.check_output(["dpkg-query", "-L", binary], text=True).splitlines()
        original, = (Path(p) for p in paths if Path(p).name == library + ".so.1")
        # auditwheel can name the copy after the SONAME or the resolved file.
        digest = sha256_file(original)[:8]
        expected = set()
        for filename in (original.name, original.resolve(strict=True).name):
            stem, suffix = filename.split(".", 1)
            expected.add(f"shifter_runtime.libs/{stem}-{digest}.{suffix}")
        if not expected.intersection(names):
            raise ValueError(f"wheel does not contain the expected {package} library: {sorted(expected)}")
        name, version = package.split("=")
        descriptor = sources / f"{name}_{version.split(':')[-1]}.dsc"
        files.add(descriptor)
        checksums = re.search(r"^Checksums-Sha256:\n((?: [^\n]+\n)+)", descriptor.read_text(), re.M)
        if not checksums:
            raise ValueError(f"missing source checksums in {descriptor}")
        for row in checksums[1].splitlines():
            digest, size, filename = row.split()
            path = sources / filename
            if path.name != filename or path.stat().st_size != int(size) or sha256_file(path) != digest:
                raise ValueError(f"invalid source file: {filename}")
            files.add(path)
    with tarfile.open(output / SYSTEM_SOURCES, "w:gz") as archive:
        for path in sorted(files):
            archive.add(path, arcname=path.name)


def package_runtime(source, args):
    with TemporaryDirectory(prefix="runtime-", dir=args.work) as directory:
        tmp = Path(directory)
        env = dict(os.environ)
        audit_lib_dirs = [str(args.cuda_home / "lib64"), *args.audit_lib_dir]
        if env.get("LD_LIBRARY_PATH"):
            audit_lib_dirs.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = ":".join(audit_lib_dirs)
        with (args.work / "audit-runtime.log").open("w") as log:
            run([sys.executable, "-m", "auditwheel", "repair", "--plat", PLATFORM, "--only-plat",
                 "-z", "1", "-w", tmp / "audited",
                 *(word for soname in PROVIDED for word in ("--exclude", soname)), source],
                env=env, stdout=log, stderr=subprocess.STDOUT)
        audited, = (tmp / "audited").glob("*.whl")
        package_system_sources(audited, args.output, args.system_sources)
        wheel = args.output / "runtime" / audited.name
        rewrite_wheel(audited, wheel, lambda name, data: (name, data), compact=True)
        print(f"Packaged {wheel.name} ({wheel.stat().st_size:,} bytes)", flush=True)


def one_wheel(value):
    path = Path(value).resolve()
    found = list(path.glob("*.whl")) if path.is_dir() else [path]
    if len(found) != 1 or not found[0].is_file():
        raise argparse.ArgumentTypeError(f"expected one wheel at {path}")
    return found[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--system-sources", type=Path, default=Path("/opt/shifter-system-sources"),
                        help="Ubuntu source packages collected by the release Dockerfile")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 2))
    parser.add_argument("--python-root", type=Path, default=Path("/opt/python"))
    parser.add_argument("--cuda-home", type=Path, default=Path("/usr/local/cuda"))
    parser.add_argument("--cutlass-include", type=Path)
    parser.add_argument("--audit-lib-dir", action="append", default=[])
    parser.add_argument("--hip-wheel", type=one_wheel, required=True, help="the wheel, or the folder that holds it")
    parser.add_argument("--sycl-wheel", type=one_wheel, required=True)
    parser.add_argument("--rocm-home", type=Path, default=Path("/opt/rocm"))
    args = parser.parse_args()
    check_baseline()
    if sys.version_info[:2] != (3, 12):
        parser.error("run the release builder with CPython 3.12")
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision) or args.jobs < 1:
        parser.error("provide a full commit ID and at least one build job")
    cuda_version = subprocess.check_output([args.cuda_home / "bin/nvcc", "--version"], text=True)
    if "release 13.2," not in cuda_version:
        parser.error("release builds require CUDA 13.2")
    args.work, args.output = args.work.resolve(), args.output.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    (args.output / "runtime").mkdir(parents=True)
    for name in ("combined-wheel", "hip-with-runtime", "all-backends"):         # of an earlier run; the native builds are reused
        shutil.rmtree(args.work / name, ignore_errors=True)
    native_dirs = {"80": args.work / "general-native", "120a": args.work / "blackwell-native"}
    enable_compact_zip()
    with ThreadPoolExecutor(max_workers=min(args.jobs, 2)) as pool:
        jobs = [pool.submit(build_arch, arch, path, args.work / f"{arch}-wheel", args)
                for arch, path in native_dirs.items()]
        general, blackwell = [job.result() for job in jobs]
        combined = combine(general, blackwell, args.work / "combined-wheel")
        paths = {"80": f"shifter/{OPS}", "120a": f"shifter/_cuda_sm120a/{OPS}"}
        jobs = {arch: pool.submit(compact_ops, arch, path, args.work / f"{arch}-compact")
                for arch, path in native_dirs.items()}
        libraries = {paths[arch]: job.result() for arch, job in jobs.items()}
    hip = args.hip_wheel
    with zipfile.ZipFile(hip) as wheel:
        if not any(name.startswith("shifter/_rocm/lib/") for name in wheel.namelist()):
            hip = add_runtime(hip, args.rocm_home, args.work / "hip-with-runtime")
    combined = combine_backends([combined, hip, args.sycl_wheel], args.work / "all-backends")
    compact = args.work / combined.name
    compact_wheel(combined, compact, libraries)
    package_runtime(compact, args)
    with (ROOT / "pyproject.toml").open("rb") as stream:
        version = tomllib.load(stream)["project"]["version"]
    verify(args.output, version, args.revision)
    run([sys.executable, "-m", "twine", "check", "--strict",
         *sorted((args.output / "runtime").glob("*.whl"))])


if __name__ == "__main__":
    main()
