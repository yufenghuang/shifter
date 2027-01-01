# Contributing to Shifter

We welcome documentation fixes, bug fixes, and test reports from your
hardware. Search existing issues and pull requests first. If you're proposing
a new backend, a model family, or a change to default behavior, open an issue
to discuss the use case and tradeoffs with us before starting implementation.

## Multi-GPU inference

Shifter runs on a single machine. Qwen4 can split contiguous groups of layers
across NVIDIA, AMD, and Intel GPUs in the same process. Each GPU runs its
layers with its native backend. Activations pass through system RAM between
stages. See [GPU selection and layer splitting](docs/serving.md#choose-your-gpus)
for examples and the limits of output-head splitting.

Keep scheduling and placement policy shared across backends. Put device-specific
kernels, transfers, and synchronization in the native backend. If a change
affects stage boundaries, compare a single-GPU run with a split run when
hardware permits. Report the device order, split ratios, and memory settings.

Please open an issue before starting work on a new parallel execution path.

## Development setup

Run these commands from the repository root in an active Python environment:

```sh
pip install '.[test]' -Ccmake.define.SHIFTER_BUILD_CUDA=OFF
./test.sh -q
```

This builds the host-only package without GPU runtime dependencies.

For GPU development, follow the [source build instructions](docs/install.md#build-from-source)
for CUDA, HIP, or SYCL. Replace `pip install .` with `pip install '.[test]'`
and keep the backend's compiler settings and build flags. Use separate build
directories for each backend.

## Component boundaries

We split model execution and numerical operations between two components.

- [Engine](components/shifter-runtime/README.md) owns model execution, recipes,
  scheduling, and serving. It consumes Quant's SDK.
- [Quant](components/shifter-quant/docs/development.md) owns numerical formats
  and operations. Keep format identities and byte interpretations stable.
  Document API ownership, shape, and aliasing rules.

Keep component-specific tests and examples near the code they cover. Validate
changes at the component boundary and through the combined package when they
affect installation or serving. Use a separate Python environment for
standalone component installs.

## Issues and pull requests

For a bug report, include the smallest command or request that reproduces the
problem, the expected and observed behavior, and relevant logs as text. For
serving or performance issues, include the Shifter commit, GPU, driver,
toolkit, exact checkpoint revision, and serving flags. Send security reports
through [SECURITY.md](SECURITY.md).

Keep each pull request focused on one change. Explain the problem and the
behavior you changed, link the issue if there is one, and include the exact
test commands and their results. Say which relevant checks still need to run,
including any hardware you couldn't test. Update the relevant docs when you
change user-facing behavior.

### Performance and numerical changes

- **Performance.** Compare the baseline and your change on the same GPU,
  checkpoint, and workload. Record the settings, commands, warmup, and how
  many times you ran each measurement.
- **Kernels.** Compare outputs against a numerical reference using relevant
  model shapes. Include an end-to-end serving benchmark if you claim a
  serving speedup.
- **Arithmetic.** If the change affects precision or rounding, report a
  relevant quality check. For example, compare WikiText-2 KL against the
  same BF16 reference when changing model quantization.

## Checking a wheel

Build a wheel with `python -m pip wheel --no-deps -w dist .` using the
[same backend flags as your source build](docs/install.md#build-from-source).
Pass one wheel at a time to `tools/check_wheel.py`. The flags describe the
backends you expect the wheel to contain.

| Wheel contents | Check flags |
|---|---|
| Host only | No flags |
| General CUDA | `--cuda` |
| General and optimized Blackwell CUDA | `--blackwell` |
| HIP | `--hip` |
| SYCL | `--sycl` |
| Prebuilt runtime with all three vendors | `--blackwell --hip --sycl --runtime-only` |

For example, to inspect a single HIP wheel in `dist/`, run
`python tools/check_wheel.py --hip dist/*.whl`. This checks the package
contents. Verify serving separately on the target hardware.

## Building a CUDA development wheel for multiple architectures

Use the same checkout, Python interpreter, and Linux toolchain for both builds.
The staged SM120a wheel supplies the optimized CUDA backend to the assembler.
For distribution, see [Preparing release wheels](#preparing-release-wheels).

```sh
python -m pip wheel --no-deps -w dist/general . \
  -Cbuild-dir=build/wheel-sm80 \
  -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=80
python -m pip wheel --no-deps -w dist/blackwell . \
  -Cbuild-dir=build/wheel-sm120a \
  -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=120a \
  -Ccmake.define.SHIFTER_STAGE_BLACKWELL_WHEEL=ON
python tools/combine_cuda_wheels.py dist/general/*.whl dist/blackwell/*.whl --output-dir dist/combined
python tools/check_wheel.py --blackwell dist/combined/*.whl
```

Install the combined wheel and verify that startup reports the SM120a build on
the RTX 5090 and the general build on an SM8x GPU.

## Preparing release wheels

Run [Build release wheels](.github/workflows/release.yml) from the release
commit in GitHub Actions. The workflow builds HIP and SYCL in separate
containers, then combines them with the general and optimized Blackwell CUDA
builds in one Python 3.12 runtime wheel for Linux x86-64.

### Qualification runners

Each job needs a self-hosted Linux x64 runner with Docker access to the
listed GPUs. Use the corresponding runner label in addition to `self-hosted`,
`linux`, and `x64`.

| Runner label | Required GPU access | Runtime container |
|---|---|---|
| `sm8x` | NVIDIA SM 8.x with the general CUDA build | Ubuntu 22.04 |
| `sm120a` | NVIDIA SM 12.0 with the optimized Blackwell build | Ubuntu 22.04 |
| `hip` | AMD HIP with `/dev/kfd` and `/dev/dri` | Ubuntu 22.04 |
| `sycl` | Intel Level Zero with `/dev/dri` | Ubuntu 24.04 |
| `mixed` | NVIDIA, AMD, and Intel together on one machine | Ubuntu 24.04 |

Set the GitHub Actions variable `SHIFTER_QWEN4_MODEL` to the same
readable local GGUF path on every runner. Use a Qwen4 SQ4 checkpoint with
embedded MTP support. The workflow mounts only that file, and the verifier
requests and checks MTP3. The older CUDA-only models cannot qualify the other backends.

Each job installs the candidate wheel, checks device discovery, and exercises
chat generation and streaming. The mixed job runs each vendor separately
and then splits one model across all three GPUs. The workflow checks the
reported wheel hashes against the release candidate before staging assets.

### Release artifacts

The launcher lives in `components/shifter-launcher`. The root source build
includes both commands. The GitHub runtime wheel exposes only `shifter-runtime`,
and the PyPI launcher exposes only `shifter`.

The `qualified-release` artifact contains the runtime wheel, pinned Python
archive, and runtime manifest in `github/`, and the pure Python launcher
wheel in `pypi/`. Publish the GitHub assets together under the versioned
runtime tag, verify the stable manifest URL, then publish the launcher wheel
to PyPI. Publishing is a separate manual step.

### Launcher tests

Run the launcher tests locally from the repository root.

```sh
PYTHONPATH=components/shifter-launcher/src python -m unittest discover -s components/shifter-launcher/tests
```
