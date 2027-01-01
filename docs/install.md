# Install Shifter

Use the launcher for the simplest setup. It installs one prebuilt runtime with
NVIDIA CUDA, AMD HIP, and Intel SYCL. You can use GPUs from different vendors
in the same server without compiling anything.

[Requirements](#requirements) · [Launcher](#install-the-launcher) · [Direct wheel](#install-the-runtime-wheel-directly) · [Troubleshooting](#troubleshooting) · [Source builds](#build-from-source)

## Requirements

The prebuilt runtime runs on **Linux x86-64 with glibc 2.35 or newer**.
The launcher needs Python 3.10 or newer and manages its own Python 3.12
environment for the runtime. Install the driver for each GPU you plan to use.

| GPU | Backend | What the host needs |
|---|---|---|
| NVIDIA RTX 3090, A6000, 4090, 5090 | CUDA | NVIDIA driver compatible with CUDA 13 |
| AMD Radeon AI PRO R9700 | HIP | `amdgpu` kernel driver and access to `/dev/kfd` and the GPU render node |
| Intel Arc Pro B70 | SYCL | Intel GPU driver, compute runtime with Level Zero, and graphics compiler (`libigc`) |

These are the [tested GPUs](../README.md#hardware-support). Check [model support](../README.md#supported-models)
before choosing a backend. Reserve disk space for the runtime, model, and any
drafter or vision projector. The [Qwen4 model guide](models/qwen4-35b-a3b.md#available-quantizations)
lists download sizes.

## Install the launcher

```sh
pip install shifter-launcher
shifter serve hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL
```

The first `serve` downloads the runtime from GitHub Releases, then the selected
model from Hugging Face. Later launches reuse the environment and cached files.
Once the server is ready, [send a chat request](serving.md#quick-start).

### Check your GPUs before downloading a model

On a fresh launcher installation, initialize the runtime first. This lets you
check device detection without downloading weights.

```sh
shifter init
shifter devices
```

Look for `ready` beside each GPU you want to use. Copy the device identifiers
into [your serving command](serving.md#choose-your-gpus).

### Update or roll back

| Command | Effect |
|---|---|
| `shifter update` | Update the managed runtime to the latest stable release. |
| `shifter rollback` | Switch back to the previous runtime. |
| `pip install -U shifter-launcher` | Update the launcher itself. |

## Install the runtime wheel directly

To manage the engine yourself, download the [runtime wheel from GitHub Releases](https://github.com/yufenghuang/shifter/releases/latest).
In a Python 3.12 environment, run the following from the directory containing
the downloaded wheel.

```sh
python -m pip install ./shifter_runtime-*.whl
shifter-runtime devices
shifter-runtime serve hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL
```

Use `shifter-runtime` in place of `shifter` in the [serving guide](serving.md).
To update, install the newer wheel in the same environment.

## Troubleshooting

| Symptom | What to check |
|---|---|
| `shifter devices` asks for a runtime | Run `shifter init` once after installing the launcher. |
| A GPU is missing or unavailable | Read the reason in `shifter devices`. A missing driver for a vendor you don't use is harmless. In a container, check that the GPU devices are visible inside it. |
| NVIDIA GPU unavailable | Check that `nvidia-smi` lists the card and that the driver supports CUDA 13. |
| AMD GPU unavailable | Check `ls -l /dev/kfd /dev/dri/renderD*` and confirm the account running Shifter has access to both devices. |
| Intel GPU unavailable | Check access to `/dev/dri/renderD*` and verify the Intel compute runtime, Level Zero driver, and `libigc` are installed. |
| Wrong command or environment | Run `python -m pip show shifter-launcher shifter-runtime`. The launcher's managed runtime lives in its own environment. |
| Disk space runs out | Check the [model cache and temporary directories](serving.md#model-files-and-storage). |
| Model runs out of memory | Reduce `--context-size` or `--parallel`, choose a smaller quant, or [allow offloading](serving.md#qwen4-memory-limits). |

## Build from source

Run these commands from the repository root in a separate Python environment.
Use Python 3.10+, C and C++20 compilers, CMake 3.28+, and the toolkit for
your backend. The full build installs the launcher, runtime, and Quant together.
Use `shifter serve` as usual. Rebuild with the same options after updating the source.

Keep separate build directories when switching compilers or GPU backends.
For a launcher-only install from a checkout, use `pip install ./components/shifter-launcher`.

### AMD HIP

For the Radeon AI PRO R9700, install ROCm and use its Clang toolchain.

```sh
CC=/opt/rocm/llvm/bin/clang CXX=/opt/rocm/llvm/bin/clang++ python -m pip install . -Cbuild-dir=build/hip \
  -Ccmake.define.SHIFTER_BUILD_CUDA=OFF -Ccmake.define.SHIFTER_BUILD_HIP=ON \
  -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx1201
```

### Intel SYCL

For the Arc Pro B70, activate the oneAPI compiler environment and install
Intel's GPU compute runtime, Level Zero, and graphics compiler (`libigc`).

```sh
CXX=icpx python -m pip install . -Cbuild-dir=build/sycl \
  -Ccmake.define.SHIFTER_BUILD_CUDA=OFF -Ccmake.define.SHIFTER_BUILD_SYCL=ON \
  -Ccmake.define.SHIFTER_SYCL_AOT_DEVICE=bmg-g31
```

### Build from source on Linux CUDA

Use CUDA Toolkit 13.2 or later in the 13.x series on Linux x86-64 or AArch64.
The CUDA build targets compute capability 8.0 or later. Pip installs the CUDA
runtime and cuBLAS dependencies.

```sh
python -m pip install . -Cbuild-dir=build/cuda
shifter --version
```

### Choose a GPU architecture

We target `80` by default and include forward-compatible PTX. Build for your
GPU to use its architecture-specific kernels.

| GPU | Value for `CMAKE_CUDA_ARCHITECTURES` |
|---|---|
| RTX 3090 or RTX A6000 | `86` |
| RTX 4090 | `89` |
| RTX 5090 | `120a` |

For the optimized RTX 5090 build:

```sh
python -m pip install . -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=120a
```

Architecture suffixes follow CMake conventions.
Unsuffixed generic targets such as `86` emit a binary and PTX, while
`86-real` emits a binary only. Quote a semicolon-separated list when building
for several targets. Feature selection takes the common capabilities of the
list, so a dedicated build can enable features that a mixed-target build
leaves disabled. See the [Engine architecture notes](../components/shifter-runtime/README.md#building-from-source)
for the portable Blackwell build example.

### Multiple NVIDIA architectures

Run this command from the repository root. It builds one portable wheel with
device images for SM86, SM89 and SM120a. Use `120a-real` alone for the optimized
Blackwell build.

```sh
python -m pip wheel --no-deps -w dist . \
  -C 'cmake.define.CMAKE_CUDA_ARCHITECTURES=86-real;89-real;120a-real'
python tools/check_wheel.py --cuda dist/*.whl
```

Use `NVCC_PREPEND_FLAGS='--threads 3'` to compile architecture variants in
parallel. The mixed build shares a conservative feature set across its targets.
The dedicated Blackwell build enables TMA, E0M3 and dependent launches.

## Install options

Pass CMake cache options to pip as `-Ccmake.define.NAME=value`.

| Option | Default | Use |
|---|---|---|
| `CMAKE_CUDA_ARCHITECTURES` | `80` for the CUDA build | Select the generated GPU code as described above. |
| `SHIFTER_BUILD_CUDA` | `ON` on supported Linux hosts, `OFF` otherwise | Use `OFF` for a host-only install. The host-only wheel omits NVIDIA runtime dependencies and CUDA serving. |
| `SHIFTER_BUILD_HIP` or `SHIFTER_BUILD_SYCL` | `OFF` | Enable the corresponding backend with CUDA disabled. |
| `SHIFTER_NATIVE_CUTLASS_INCLUDE_DIR` | Unset | Point an SM8x build to a local CUTLASS 4.2.1 `include` directory. When unset, CMake fetches the pinned headers. |

## Install individual components for development

Run these commands from the repository root. Follow the component guides for
build prerequisites and flags.

| Component | Command |
|---|---|
| [Launcher](../components/shifter-launcher/README.md) | `pip install ./components/shifter-launcher` |
| [Runtime with CUDA](../components/shifter-runtime/README.md#standalone-cuda-development) | `SHIFTER_QUANT_CUDA=1 pip install './components/shifter-quant[cuda13]' './components/shifter-runtime[cuda]' -Ccmake.define.SHIFTER_BUILD_CUDA=ON` |
| [Quant](../components/shifter-quant/docs/development.md) | `pip install ./components/shifter-quant` |

The standalone runtime build uses the separate Quant package and exposes
`shifter-runtime`. The prebuilt runtime wheel and full source build already
include Quant.

### Host-only development and testing

```sh
python -m pip install '.[test]' -Ccmake.define.SHIFTER_BUILD_CUDA=OFF
./test.sh -q
```

The `test` extra installs pytest. To test CUDA, omit the `OFF` setting on a
supported Linux host. See the [contribution guide](../CONTRIBUTING.md) for GPU
qualification and test reporting.

### Environment and build controls

| Setting | Effect |
|---|---|
| `CUDAToolkit_ROOT` or `CUDACXX` | Select a toolkit root or CUDA compiler before configuring the build. Use a new build directory after changing compilers. |
| `CC`, `CXX` | Select the C and C++ compilers for a fresh build. |
| `CMAKE_BUILD_PARALLEL_LEVEL` | Limit concurrent build jobs if compilation runs short on memory. |
| `-Ccmake.build-type=Release` | Set the wheel's CMake build type. The default is `Release`; use it for performance measurements. |
| `-Cbuild-dir=/path/to/build` | Set a separate scikit-build-core build directory for another toolkit or target. |
| `LD_LIBRARY_PATH` | Optional Linux loader override for advanced setups. Leave it unset for a normal install. Compatible libraries on this path can take precedence over the wheel's dependencies. |
| `TMPDIR` | Choose temporary storage. Set it before launching Shifter when default model preparation needs space on another filesystem. |

Use pip build isolation for a standard install. See the
[contribution guide](../CONTRIBUTING.md#checking-a-wheel) for wheel verification.

For CUDA configuration errors, check `nvcc --version` and `nvidia-smi`. If
the CUTLASS download fails, set `SHIFTER_NATIVE_CUTLASS_INCLUDE_DIR` to
the local header directory.
