"""Put the ROCm runtime that the HIP backend uses into its wheel, so that a machine needs only the amdgpu kernel driver.

    python tools/release/rocm_runtime.py HIP.whl --rocm-home /opt/rocm --output-dir dist

AMD publishes no Python packages of it. The libraries go to shifter/_rocm/lib with their notices, the BLAS kernels only for the GPUs that
the wheel supports. Take ROCm from the release image: a library cannot run on a system older than the one it was built for."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_wheel import check_wheel
from combine_backend_wheels import write_wheel

ROOTS = "libamdhip64.so.7", "libhsa-runtime64.so.1", "libhipblas.so.3", "libhipblaslt.so.1", "librocprofiler-sdk-roctx.so.1"
# hipBLAS wants its functions at load time, for solvers which the engine never calls. The library would add 0.9 GB: a stand-in has the names.
SOLVER = "librocsolver.so.0"
NOT_IMPLEMENTED = 2         # rocblas_status_not_implemented
KERNELS = "rocblas", "hipblaslt"
HIP_METADATA = "shifter/recipes/types/hip/component.json"
NOTICES = {"libamdhip64": "hip", "libhsa-runtime64": "hsa-rocr", "libamd_comgr": "amd_comgr", "libhipblas": "hipblas", "librocblas": "rocblas",
           "libhipblaslt": "hipblaslt", "librocroller": "hipblaslt", "librocprofiler-register": "rocprofiler-register",
           "librocprofiler-sdk-roctx": "rocprofiler-sdk-roctx", "libroctx64": "roctracer"}

# What those need of the system beside the C and C++ runtime: `auditwheel` puts the build machine's into the wheel. Library -> Ubuntu package
SYSTEM = {"libelf": "libelf1", "libdrm": "libdrm2", "libdrm_amdgpu": "libdrm-amdgpu1", "libnuma": "libnuma1", "libzstd": "libzstd1"}
SYSTEM_DOC = Path("/usr/share/doc")


def needed(path):
    return re.findall(r"\(NEEDED\).*?\[(.*?)\]", subprocess.check_output(["readelf", "-d", path], text=True))


def solver_stand_in(hipblas, work):
    """A library with every solver function that ``hipblas`` names. Each of them answers that it is not implemented."""
    symbols = subprocess.check_output(["readelf", "-W", "--dyn-syms", hipblas], text=True)
    names = sorted(set(re.findall(r"\bUND (rocsolver_\w+)", symbols)))
    source, library = work / "solver.c", work / SOLVER
    source.write_text("".join(f"int {name}(void) {{ return {NOT_IMPLEMENTED}; }}\n" for name in names))
    compiler = next(filter(None, map(shutil.which, ("gcc-12", "gcc", "cc"))))
    subprocess.run([compiler, "-shared", "-fPIC", "-O1", f"-Wl,-soname,{SOLVER}", "-o", library, source], check=True)
    return library


def runtime_files(home, architectures, work):
    """(name in the wheel, file) of the runtime below ``home``."""
    lib, queue, libraries, system = home / "lib", list(ROOTS), [], set()
    while queue:
        name = queue.pop()
        if name in libraries or name == SOLVER:
            continue
        if not (lib / name).exists():
            system.add(name.partition(".so")[0])
            continue
        libraries.append(name)
        queue += needed(lib / name)
    if missing := set(ROOTS) - set(libraries):
        raise ValueError(f"no {', '.join(sorted(missing))} in {lib}")
    for name in sorted(libraries):
        copy = work / name
        shutil.copyfile((lib / name).resolve(), copy)
        subprocess.run(["patchelf", "--set-rpath", "$ORIGIN", copy], check=True)
        if SOLVER in needed(copy):
            yield f"shifter/_rocm/lib/{SOLVER}", solver_stand_in(copy, work)
        yield f"shifter/_rocm/lib/{name}", copy
    for component in KERNELS:
        folder, own = lib / component / "library", 0
        for path in sorted(folder.iterdir()):
            other = re.search(r"gfx[0-9a-f]+", path.name)
            if path.is_file() and (other is None or other[0] in architectures):
                own += other is not None
                yield f"shifter/_rocm/lib/{component}/library/{path.name}", path
        if not own:
            raise ValueError(f"{folder} has no kernels for {', '.join(architectures)}")
    for name in sorted({NOTICES[name.partition(".so")[0]] for name in libraries}):
        found = [path for path in sorted((home / "share/doc" / name).glob("*")) if path.is_file() and re.match("licen[sc]e|notice|copyright", path.name, re.I)]
        if not found:
            raise ValueError(f"no license of {name} in {home / 'share/doc'}")
        for path in found:
            yield f"shifter/_rocm/licenses/{name}/{path.name}", path
    for package in sorted(SYSTEM[name] for name in system & SYSTEM.keys()):
        yield f"shifter/_rocm/licenses/system/{package}/copyright", SYSTEM_DOC / package / "copyright"
    # Ubuntu copyright files refer to these by absolute path on the build host.
    for name in ("LGPL-2.1", "LGPL-3", "GPL-2", "GPL-3"):
        yield f"shifter/_rocm/licenses/system/{name}", Path("/usr/share/common-licenses") / name


def add_runtime(wheel, home, output_dir):
    check_wheel(wheel, cuda=False, hip=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / wheel.name
    with ZipFile(wheel) as source, TemporaryDirectory() as work:
        (record,) = (name for name in source.namelist() if name.endswith(".dist-info/RECORD"))
        architectures = json.loads(source.read(HIP_METADATA))["hip_architectures"]
        files = ((entry.filename, source.read(entry)) for entry in source.infolist() if not entry.is_dir() and entry.filename != record)
        runtime = ((name, path.read_bytes()) for name, path in runtime_files(home, architectures, Path(work)))
        write_wheel(target, record, (item for part in (files, runtime) for item in part))
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--rocm-home", type=Path, default=Path("/opt/rocm"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(add_runtime(args.wheel, args.rocm_home, args.output_dir))
