"""Build the AMD or Intel wheel of a release inside Ubuntu 22.04 (targets `rocm` and `oneapi` of the Dockerfile beside this file).

    python tools/release/build_backend.py hip --work /tmp/build --output dist
    python tools/release/build_backend.py sycl --work /tmp/build --output dist

The kernels are compiled ahead of time for the supported GPUs. The HIP wheel gets the ROCm runtime. build_wheels.py joins the results
with the CUDA backends."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from check_wheel import check_wheel
from rocm_runtime import add_runtime
from verify_wheels import check_baseline

DEFINES = {
    "hip": {"SHIFTER_BUILD_CUDA": "OFF", "SHIFTER_BUILD_HIP": "ON", "CMAKE_HIP_ARCHITECTURES": "gfx1201"},
    "sycl": {"SHIFTER_BUILD_CUDA": "OFF", "SHIFTER_BUILD_SYCL": "ON", "SHIFTER_SYCL_AOT_DEVICE": "bmg-g31"},
}


def build(backend, args):
    env, defines = dict(os.environ, CMAKE_BUILD_PARALLEL_LEVEL=str(args.jobs), CMAKE_GENERATOR="Ninja"), dict(DEFINES[backend])
    if backend == "hip":
        clang = args.rocm_home / "llvm/bin/clang"
        env.update(CC=str(clang), CXX=f"{clang}++", CMAKE_PREFIX_PATH=str(args.rocm_home))
        defines["CMAKE_HIP_COMPILER"] = f"{clang}++"
    else:
        icpx = shutil.which("icpx")
        if icpx is None:
            raise RuntimeError("icpx is not on the path: source oneAPI's setvars.sh first")
        env.update(CC="/usr/bin/gcc-12", CXX=icpx, CXXFLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/12")
    defines["pybind11_DIR"] = subprocess.check_output([sys.executable, "-m", "pybind11", "--cmakedir"], text=True).strip()
    work = args.work / backend
    work.mkdir(parents=True, exist_ok=True)
    log = work / "build.log"
    with log.open("w") as file:
        done = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps", "-v", "-w", work / "dist", ROOT,
                               f"-Cbuild-dir={work / 'native'}", *(f"-Ccmake.define.{name}={value}" for name, value in defines.items())],
                              cwd=ROOT, env=env, stdout=file, stderr=subprocess.STDOUT)
    if done.returncode:
        raise RuntimeError(f"the {backend} build failed, see {log}:\n" + "\n".join(log.read_text().splitlines()[-20:]))
    wheel, = (work / "dist").glob("*.whl")
    output = args.output / backend
    output.mkdir(parents=True, exist_ok=True)
    if backend == "hip":
        return add_runtime(wheel, args.rocm_home, output)
    check_wheel(wheel, cuda=False, sycl=True)
    return Path(shutil.copy(wheel, output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("backend", choices=sorted(DEFINES))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 2))
    parser.add_argument("--rocm-home", type=Path, default=Path("/opt/rocm"))
    args = parser.parse_args()
    check_baseline()
    args.work, args.output = args.work.resolve(), args.output.resolve()
    print(build(args.backend, args))
