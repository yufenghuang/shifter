# Shifter Runtime

`shifter-runtime` serves quantized language models through an OpenAI-compatible
API. The runtime schedules requests and manages their state. Model recipes
connect that shared machinery to native CUDA, HIP, and SYCL implementations.

[Installation](../../docs/install.md) · [Serving guide](../../docs/serving.md) · [Supported models](../../README.md#supported-models) · [Contributing](../../CONTRIBUTING.md)

## How a request runs

1. The [server](src/shifter/server/) validates the request and resolves the
   model and generation settings.
2. The [scheduler](src/shifter/runtime/scheduler.py) admits requests, batches
   prompt and decoding work, and tracks which tokens each request commits.
3. The [prepared recipe](src/shifter/recipes/contracts.py) executes the batch
   using the model's weights, sequence state, and native kernels.
4. The runtime returns committed tokens to the client and releases request
   resources on completion or cancellation.

### Where to make a change

| Area | Responsibility |
|---|---|
| [Runtime](src/shifter/runtime/) | Scheduling, request state, memory budgets, and transfers between devices. |
| [Recipes](src/shifter/recipes/) | Model preparation, placement, execution order, and the choice of native implementations. |
| [Regions](src/shifter/regions/) | Groups of operations such as attention or a feed-forward block. Keep model-specific state and dataflow with the architecture. |
| [Kernels](src/shifter/kernels/) | Backend-specific arithmetic, memory access, and fused operations. |
| [Weights](src/shifter/weights/) | Read GGUF metadata and tensor layouts and prepare the operands a recipe needs. |
| [Shifter Quant](../shifter-quant/README.md) | Define quantized formats, transforms, and numerical operations independently of the model container. |

Keep request policy in the shared runtime. A recipe can fuse operations or
choose a different kernel for each backend while preserving the same request
and state semantics. See the [native interfaces](src/shifter/native/README.md)
and [numerical library binding](docs/numerical-library-binding.md).

## Bundled recipes

The [recipe catalog](src/shifter/recipes/catalog.py) maps checkpoint
architectures to implementations. Recipe IDs use the architecture name,
which can differ from the published model name.

| Model | Recipe IDs | Concurrent slots |
|---|---|---:|
| [Qwen4-35B-A3B](../../docs/models/qwen4-35b-a3b.md) | `shifter/qwen4_moe/cuda`, `shifter/qwen4_moe/hip`, `shifter/qwen4_moe/sycl`, `shifter/qwen4_moe/layer-split` | Up to 32 |
| [Qwen3.6-35B-A3B](../../docs/models/qwen3.6-35b-a3b.md) | `shifter/qwen3_5_moe/cuda` | Up to 8 |
| [Qwen3.8-27B](../../docs/models/qwen3.8-27b.md) | `shifter/qwen3_5/cuda` | Up to 8 |

Available memory and context size determine how many slots fit. Inspect a
local checkpoint and list matching recipes before loading weights onto a GPU.

```sh
shifter-runtime inspect ./model.gguf
shifter-runtime recipes list --model ./model.gguf
shifter-runtime devices
```

### Qwen4 execution

- **Multiple GPUs.** The [layer-split recipe](src/shifter/recipes/shifter/qwen4_moe/staged/)
  assigns contiguous layers to each GPU. The [transfer layer](src/shifter/runtime/transfer.py)
  passes activations through host memory. A staging buffer can be reused
  only after the receiving GPU finishes reading it.
- **Memory.** The runtime accounts for model weights, caches, and working
  buffers. Routed experts and the KV cache can use system RAM when VRAM
  is limited. See [memory settings](../../docs/serving.md#qwen4-memory-limits).
- **Speculative decoding.** Automatic selection prefers DFlash2 with the
  DBlaze-V4 SQ4 drafter, then embedded MTP, then ordinary decoding as memory
  allows. Tree verification can check several candidate branches. Adaptive
  width controls how many rows to verify each round. [Prompt lookup](../../docs/serving.md#prompt-lookup)
  is optional and off by default.
- **Vision.** Text-only serving is the default. The [vision encoder](src/shifter/recipes/shifter/qwen4_moe/vision.py)
  can stay resident or release memory while idle. See [image input](../../docs/serving.md#accept-images)
  for projector selection and request examples.

## Building from source

For a full engine build, follow the [CUDA, HIP, or SYCL instructions](../../docs/install.md#build-from-source)
from the repository root. The [prebuilt runtime](../../docs/install.md#install-the-runtime-wheel-directly)
includes all three backends in one wheel.

### Standalone CUDA development

To work on the runtime and Quant as separate packages, use a fresh Python 3.10+
environment with the [CUDA prerequisites](../../docs/install.md#build-from-source-on-linux-cuda).
The standalone package and the combined runtime share the `shifter-runtime`
distribution name. Run the following commands from `components/shifter-runtime/`.

```sh
SHIFTER_QUANT_CUDA=1 python -m pip install '../shifter-quant[cuda13]'
python -m pip install '.[cuda,test]' -Ccmake.define.SHIFTER_BUILD_CUDA=ON
```

The `cuda` extra installs Python dependencies. The CMake flag enables native
CUDA compilation. CMake looks for Quant's CUDA headers in the sibling
checkout. For another location, set
`-Ccmake.define.SHIFTER_QUANT_CUDA_INCLUDE_DIR=/path/to/include`.

The default CUDA target is SM80 with forward-compatible PTX. A build with
several targets uses their common feature set. Use a dedicated `120a` build
for the optimized RTX 50 path. A portable Blackwell build can target several
architectures with one quoted CMake setting.

```sh
python -m pip install '.[cuda,test]' -Cbuild-dir=build/portable \
  -Ccmake.define.SHIFTER_BUILD_CUDA=ON \
  '-Ccmake.define.CMAKE_CUDA_ARCHITECTURES=100a-real;103a-real;110a-real;120-real;121a-real'
```

## CUDA implementation notes

- **Projections.** CUDA recipes can compile Quant's source headers into
  fused kernels or call the numerical library on a recipe-owned stream.
  The recipe manages workspace and CUDA graph replay. A supported operation
  alone does not establish checkpoint compatibility.
- **Dense Qwen3.5 architecture.** The default `shi_execution: artifact`
  preserves stored clipping factors. The optional `three-product-dynamic`
  approximation changes activation arithmetic for SHI4 G8 gate/up and down
  projections with 5120/17408 geometry on SM120a. This specialization does
  not imply support for every published SHI4 file.
- **Qwen3.5 MoE architecture.** Eligible short batches can reuse packed
  expert weights. To compare against the per-token schedule, set
  `kernel_bindings.moe_experts` to `shifter/kernels/cuda/moe-expert-per-token-v1`
  in the profile. Omit the override for automatic selection.
- **Qwen3.5 dense and MoE attention.** With `kv_cache.dtype: int8` and
  `kv_cache.rotation: qkv`, each full K/V head vector has one FP16 scale.
  QK uses INT8 products with INT32 accumulation, softmax uses FP32, and
  PV uses FP16 inputs with FP32 accumulation. This affects attention
  arithmetic independently of the weight format.

## Examples and tests

Run these commands from `components/shifter-runtime/` after installation.
Use an MTP-capable checkpoint for the draft examples.

```sh
python examples/generate.py ./model.gguf --mtp 3 --max-tokens 64
python examples/benchmark.py ./model.gguf --lengths 1 4 8 17 128 512 2048 8192
python examples/benchmark_concurrency.py ./model.gguf --concurrency 1 2 4 8 --mtp 3
python -m pytest tests
```

The forward benchmark reports input tokens per second. Generation includes
prefill, and the concurrency benchmark includes the time from starting a
batch of requests until the last request finishes. Compare results only
when the timing boundaries match.

The [two-slot CUDA serving test](tests/test_serving_gpu.py) requires the
OpenAI Python client. Set `SHIFTER_TEST_SERVING_MODEL` to a dense Qwen3.5
architecture MTP GGUF or `SHIFTER_TEST_SERVING_MOE_MODEL` to its MoE
counterpart. For cross-vendor release checks, see
[wheel qualification](../../CONTRIBUTING.md#qualification-runners).

## License and attribution

Shifter Runtime is licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE)
for contributions from NInfer, vLLM, and Radiance, and the
[third-party notices](../../THIRD_PARTY_NOTICES) for licenses and attributions.
