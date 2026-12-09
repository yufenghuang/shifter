# Shifter Quant

We built Shifter Quant to work with portable low-bit integer tensors from C,
C++, and Python. We provide parameterized SQ and SHI formats, calibration-free
weight fitting, signed H512 transforms, and CUDA linear operations. We keep
packed numerical data independent of GPU execution layouts.

## Format families

**`SQx-Gy-AmSn` is a parameterized family, not a list of fixed codecs.**
`x` is the signed base width, `y` is the group size, `m` is the number of shared
append bits and `n` is the number of shared shift-selector bits. **SHI is the
zero-shift case**, with an explicitly signed or unsigned shared additive field.

| Family | Supported representation |
|---|---|
| SQ2–SQ6 | Power-of-two groups 1–4096, append widths 0–4, shift-selector widths 0–3 |
| SHI2–SHI6 | Same descriptor with zero shift bits; signed corrections or unsigned appends |
| INT8 auxiliary | Signed INT8 with BF16 channel scales |

Descriptors specify low-bit reduction and optional saturation. Their complete
integer range must fit the INT8 reconstruction target. Append and shift widths
must total at most 7 bits. Invalid combinations are rejected, rather than wrapped.
The [numerical contract](docs/numerical-contract.md) defines these rules precisely.
Existing names such as `shi4-g8-v1` and `sq6-g8-a1s1-v1` are **presets** whose
bytes retain their original meaning; they do not restrict the format families.

## Operations

| Operation | Interface |
|---|---|
| Pack, unpack, reconstruct INT8 operands | C / C++ / Python |
| Dequantize to ordinary floating-point arrays | C / C++ / Python |
| Calibration-free weight quantization | Python; CUDA fitter also exposed in C |
| Signed normalized H512, explicit signs | C / Python |
| CUDA A8 and A16 linear operations | All supported integer descriptors |
| CUDA SHI2/SHI3/SHI4 A4 linear operations | One-, two- and three-product profiles |
| CUDA SQ2-G8A3S1 A4 linear operations | Two-product profile |

A4 execution has an explicit numerical contract. The current symmetric profile
uses operands in `[-7,7]`; it does not silently claim the full signed INT4 range.
On a qualified RTX 50 device it can use E0M3 instructions. An INT8 widening
implementation reproduces the same profile on other supported CUDA devices.
See [compute profiles](docs/compute-profiles.md) and [support](docs/support.md).

## Standalone Python installation

Build prerequisites: Linux, CMake, a C++17 compiler.
CUDA builds additionally require a supported CUDA toolkit.

```sh
python -m pip install .
# To include CUDA 13 and its runtime dependencies on Linux:
SHIFTER_QUANT_CUDA=1 python -m pip install '.[cuda13]'
```

Linux CUDA wheels can load a system installation of the matching CUDA runtime
and cuBLAS, or find NVIDIA's runtime packages in the same Python environment.
When building with another CUDA major version, supply the corresponding
runtime libraries.

```python
import numpy as np
import shifter_quant as sq

weights = np.random.default_rng(0).normal(size=(128, 512)).astype(np.float32)
fmt = sq.Format.sq(3, group=16, append=2, shift=2)
packed = sq.quantize(weights, fmt)  # CUDA when available; CPU reference otherwise
ordinary = packed.dequantize()

# Additive, zero-shift SHI3 with a shared signed 3-bit correction:
shi = sq.quantize(weights, sq.Format.shi(3, group=8))
from shifter_quant.cuda import Linear
with Linear(shi, activation="a4", passes=3) as linear:
    output = linear(np.ones((32, 512), dtype=np.float32))
```

The default H512 rotation requires a last dimension divisible by 512. Supply
`rotation=False` for identity rotation. Signs are explicit numerical companions; execution
does not depend on a random seed. See the [API guide](docs/api.md).

## C and C++

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
# Add -DSHIFTER_QUANT_ENABLE_CUDA=ON for CUDA operations.
cmake --build build
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/install"
```

Consumers include `<shifter_quant/shifter_quant.h>` and link the installed
`ShifterQuant::shifter_quant` CMake target. `shq_make_codec` constructs a validated
parameterized descriptor. Owning C++ tensors are in `tensor.hpp`, and CUDA
operation plans are in `cuda.h`.

CUDA source consumers can also include the headers under
`shifter_quant/cuda/`. These headers use borrowed device operands and scratch
on the caller's CUDA stream. They let Shifter Engine compile the same
quantized projection kernels into standalone and fused launches. Build against
the matching source SDK using C++20 and the intended CUDA architecture. The
header interface is versioned with the consumer, separately from the C ABI.
The headers, Blackwell preparation sources and exporters, and instruction
specializer ship in CMake installs and Python wheels.

Static builds use `-DBUILD_SHARED_LIBS=OFF`. GCC/Clang sanitizers are available via
`-DSHIFTER_QUANT_SANITIZE=ON`. Python tests use `pytest`; native tests use CTest.

## Compatibility and license

Native ABI revisions and numerical codec versions are distinct. Rebuild consumers when the ABI changes. Existing codec
bytes cannot be reinterpreted under the same version. The library operates on
in-memory numerical buffers and descriptors. Applications own persistence and
model-artifact integration.

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).

For compatibility inspection without a weight upload, use
`shifter_quant.cuda.capabilities(format, rows, columns)`. Plans expose the
selected route through `execution(tokens)` and separate resident/scratch sizes.
The [development guide](docs/development.md) covers build checks and benchmarks.

An optional [PyTorch consumer example](examples/torch_linear.py) demonstrates
device-pointer inference and CUDA graph replay without a PyTorch dependency
in the core package.
