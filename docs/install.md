# Install Shifter

For most users, install the launcher from PyPI. It provides the `shifter`
command and sets up the engine on first use.

| Installation path | What pip installs | Command |
|---|---|---|
| `pip install shifter-launcher` | Launcher from PyPI | `shifter` |
| `pip install ./components/shifter-launcher` | Launcher from a checkout | `shifter` |
| [Install a GitHub wheel](#install-the-runtime-wheel-directly) | Prebuilt runtime with Quant | `shifter-runtime` |
| `pip install .` | Launcher, runtime, and Quant built from source | `shifter` and `shifter-runtime` |

## Build for Qwen4 and multiple GPU architectures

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
See [portable validation](serving.md#portable-validation) for runtime checks.

## Install the launcher

Run these commands in your active Python environment:

```sh
pip install shifter-launcher
shifter serve hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL --ram-limit-gib 24 --engram-backing file
```

The Qwen4 command requires a runtime release with Qwen4 GGUF support. The
launcher runs on Python 3.11 or newer. The prebuilt runtime requires
Linux x86-64, glibc 2.35 or newer, and a compatible NVIDIA driver. On first
serve, Shifter downloads the runtime from GitHub Releases and sets up its own
Python 3.12 environment. Later runs reuse that environment. The model
downloads separately on first use.

Run `shifter init` to set up the runtime in advance, `shifter update` to update
it, or `shifter rollback` to switch to the previous runtime. Update the launcher
itself with `pip install -U shifter-launcher`.

From the repository root, use `pip install ./components/shifter-launcher` to
install the same launcher from the checkout. Both launcher paths skip CUDA
compilation. Use separate Python environments if you also want a full source
build.

## Install the runtime wheel directly

Download the [runtime wheel from GitHub Releases](https://github.com/yufenghuang/shifter/releases/latest)
if you want to manage the engine directly in your own Python 3.12 environment.
The prebuilt runtime requires Linux x86-64, glibc 2.35 or newer, and a compatible
NVIDIA driver. It includes both the general CUDA and optimized Blackwell
backends and selects the backend at startup.

```sh
pip install ./shifter_runtime-*.whl
shifter-runtime serve hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL --ram-limit-gib 24 --engram-backing file
```

You can serve immediately after installation. To update a direct install,
download the newer runtime wheel and install it with pip in the same environment.

## Build from source on Linux CUDA

From the repository root, in the Python environment where you want to run
Shifter:

```sh
python -m pip install .
shifter --version
```

The source build packages the launcher, engine, and Quant together. The
`shifter` command uses that engine in your active Python environment. The
`shifter-runtime` command calls the engine directly. To update a source build,
pull the source changes and rerun the same install command and build options.
For your first inference request, see the [README quickstart](../README.md#quickstart).

| Requirement | Supported configuration |
|---|---|
| Host | Linux x86-64 or AArch64 |
| Python | 3.10 or later |
| Build tools | C and C++20 compilers, CMake 3.28 or later, CUDA Toolkit 13.2 or later in the 13.x series |
| GPU | NVIDIA compute capability 8.0 or later and a driver compatible with the toolkit |

The source build uses the installed CUDA Toolkit and compiler. Pip installs
the CUDA runtime and cuBLAS for the resulting CUDA wheel. The installed
package discovers those libraries from the Python environment.

## Choose a GPU architecture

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

## Install options

Pass CMake cache options to pip as `-Ccmake.define.NAME=value`.

| Option | Default | Use |
|---|---|---|
| `CMAKE_CUDA_ARCHITECTURES` | `80` for the CUDA build | Select the generated GPU code as described above. |
| `SHIFTER_BUILD_CUDA` | `ON` on supported Linux hosts, `OFF` otherwise | Use `OFF` for a host-only install. The host-only wheel omits NVIDIA runtime dependencies and CUDA serving. |
| `SHIFTER_NATIVE_CUTLASS_INCLUDE_DIR` | Unset | Point an SM8x build to a local CUTLASS 4.2.1 `include` directory. When unset, CMake fetches the pinned headers. |

## Install individual components for development

Run these commands from the repository root. Follow the component guides for
build prerequisites and flags.

| Component | Command |
|---|---|
| [Launcher](../components/shifter-launcher/README.md) | `pip install ./components/shifter-launcher` |
| [Runtime with CUDA](../components/shifter-runtime/README.md#building-from-source) | `pip install ./components/shifter-quant './components/shifter-runtime[cuda]'` |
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

## Troubleshooting

- **CUDA configuration fails.** Check `nvcc --version` and `nvidia-smi`.
  Confirm that the toolkit meets the version requirement and that the
  installed driver can access the GPU.
- **CUTLASS download fails.** Supply the local include directory using the
  option above. A fully offline build also needs a local source for Python
  build and runtime packages.
- **The CLI is missing or imports the wrong package.** Verify the active
  environment with `python -m pip show shifter-launcher shifter-runtime`.
  Use separate environments for a launcher-only install and a source build.
- **Model loading fails.** Run `shifter inspect /path/to/model.gguf` with the
  launcher or `shifter-runtime inspect /path/to/model.gguf` with a direct
  install. Check the artifact format and available VRAM. Lower
  `--context-size` or `--parallel` if request state exceeds available VRAM.
- **Startup runs out of disk space.** Downloads, temporary preparation, and
  the optional persistent prepared cache have separate storage requirements.
  See [serving storage settings](serving.md#model-files-and-storage).
