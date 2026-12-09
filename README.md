# Shifter

Shifter serves quantized language models on local NVIDIA GPUs through an OpenAI-compatible API. Its SQ, SHI, and SIQ formats keep model weights compact and use hardware-native integer kernels for inference.

Shifter currently supports single-GPU text inference on Linux with NVIDIA CUDA.

[Read the Shifter Quantization paper](https://arxiv.org/abs/2611.33080)

## Quick start

Install the launcher and serve Qwen4-35B-A3B:

```bash
pip install shifter-launcher

shifter serve hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL \
  --ram-limit-gib 24 \
  --engram-backing file
```

The first launch downloads the selected GGUF and prepares it for the GPU. Once the server is ready, send a request from another terminal:

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 48,
    "temperature": 0
  }'
```

See the [serving guide](docs/serving.md) for context size, concurrency, MTP, and memory settings.

## Qwen4 quantization quality

At comparable stored weight sizes, Shifter’s Qwen4 quants achieved **9–18% lower mean KL divergence** than the corresponding Unsloth UD quants on this WikiText-2 evaluation.

![Qwen4 quantization quality versus stored weight size](docs/images/qwen4-quant-quality.png)

| Shifter quant | Shifter KL ↓ | Unsloth comparison | Unsloth KL ↓ | Shifter KL reduction |
|---|---:|---|---:|---:|
| SQ2_K_XL | 0.09928 | UD-Q2_K_XL | 0.11789 | 15.8% |
| SQ3_K_XL | 0.06351 | UD-Q3_K_XL | 0.06989 | 9.1% |
| SQ4_K_S | 0.04630 | UD-Q4_K_S | 0.05627 | 17.7% |

*Mean KL divergence against BF16 over 100 WikiText-2 windows. Shifter’s plotted quality measurements use A16. Weight sizes in the figure exclude token embeddings and Engram; they are not total download sizes or peak memory usage.*

## Qwen4-35B-A3B performance

SQ3_K_XL inference speeds, in tokens per second:

| GPU | 7,691-token prefill | 260,107-token prefill | Structured MTP3 | MTP3 C=1 | MTP3 C=8 |
|---|---:|---:|---:|---:|---:|
| RTX 5090 | 37,810 tok/s | 29,704 tok/s | 607.6 tok/s | 470.0 tok/s | 1,623.1 tok/s |
| RTX 4090 | 27,943 tok/s | 23,425 tok/s | 423.5 tok/s | 341.5 tok/s | 1,194.8 tok/s |
| RTX 3090 | 14,453 tok/s | 11,827 tok/s | 322.7 tok/s | 245.0 tok/s | 878.0 tok/s |
| RTX A6000 | 13,252 tok/s | 10,540 tok/s | 265.8 tok/s | 202.6 tok/s | 730.7 tok/s |
| RTX 4080 | 4,043 tok/s | 3,899 tok/s | 160.3 tok/s | 177.2 tok/s | 514.4 tok/s |

Structured MTP3 is the average of JSONL, CSV, and SQL generation rates. C=1 and C=8 are steady-state output rates; C=8 is aggregated across eight requests. Prefill and decoding are measured separately. The 4080 results used shorter runs; see the full results for measurement settings.

### RTX 5090 by quant

| Quant | 7,691-token prefill | 260,107-token prefill | Structured MTP3 | MTP3 C=1 | MTP3 C=8 |
|---|---:|---:|---:|---:|---:|
| SQ2_K_XL | 40,138 tok/s | 30,654 tok/s | 624.0 tok/s | 470.8 tok/s | 1,674.8 tok/s |
| SQ3_K_XL | 37,810 tok/s | 29,704 tok/s | 607.6 tok/s | 470.0 tok/s | 1,623.1 tok/s |
| SQ4_K_S | 37,779 tok/s | 29,573 tok/s | 466.1 tok/s | 418.1 tok/s | 1,570.8 tok/s |

All rates are tokens per second.

### Performance across GPUs

The following plots compare SQ3_K_XL throughput with GPU specifications. The dashed lines are linear fits across the four displayed GPUs.

<img src="docs/images/qwen4-sq3-prefill-vs-int8-tops.png" alt="Qwen4 SQ3 prefill throughput versus peak dense INT8 throughput" width="49%"> <img src="docs/images/qwen4-sq3-decode-vs-bandwidth.png" alt="Qwen4 SQ3 C=1 MTP3 decode throughput versus peak memory bandwidth" width="49%">

The plots compare end-to-end inference rates with reference specifications; they do not measure GPU utilization. Detailed per-quant results and measurement settings are kept in the release records.

## Models

### Qwen4-35B-A3B

The Qwen4 GGUF repository contains:

- `SQ2_K_XL`
- `SQ3_K_XL`
- `SQ4_K_S`

Choose a quant by appending its name to the repository ID, for example:

```bash
shifter serve hif1000/qwen4-35b-a3b-gguf:SQ4_K_S \
  --ram-limit-gib 24 \
  --engram-backing file
```

### Previous models

RTX 5090 results for earlier Shifter releases:

| Model | Quant | Prefill | Structured MTP3 | WikiText-2 KL ↓ |
|---|---|---:|---:|---:|
| Qwen3.8-27B | [SQ2](https://huggingface.co/hif1000/Qwen3.8-27B-SQ2-GGUF) | 8,378.4 tok/s | — | 0.15322 |
| Qwen3.8-27B | [SHI2](https://huggingface.co/hif1000/Qwen3.8-27B-SHI2-GGUF) | 11,662.4 tok/s | — | 0.15537 |
| Qwen3.8-27B | [SQ4](https://huggingface.co/hif1000/Qwen3.8-27B-SQ4-GGUF) | 8,221.9 tok/s | 242.6 tok/s | 0.01970 |
| Qwen3.8-27B | [SHI4](https://huggingface.co/hif1000/Qwen3.8-27B-SHI4-GGUF) | 10,252.3 tok/s | 212.1 tok/s | 0.01373 |
| Qwen3.8-27B | [SQ8](https://huggingface.co/hif1000/Qwen3.8-27B-SQ8-GGUF) | 9,206.3 tok/s | — | 0.00211 |
| Qwen3.6-35B-A3B | [SQ4](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF) | 32,039.0 tok/s | 784.0 tok/s | 0.01828 |

*Qwen3.8 SQ2, SHI2, and SQ8 prefill measurements use 4,096-token prompts. Qwen3.8 SQ4 and SHI4, and Qwen3.6 SQ4, use 7,680-token prompts.*

Shifter GGUFs contain SQ, SHI, and SIQ tensor formats that require a compatible loader. Stock llama.cpp cannot load these formats yet.

## Requirements

| Requirement | Supported configuration |
|---|---|
| Host | Linux x86-64 or AArch64 |
| GPU | One NVIDIA GPU with compute capability 8.0 or later and a compatible driver |
| Python | Launcher: Python 3.11 or later; see the [installation guide](docs/install.md) for runtime requirements |
| Source build | C and C++20 compilers, CMake 3.28 or later, and CUDA Toolkit 13.2 or later in the 13.x series |
| Memory | Sufficient GPU and, if enabled, host memory for the selected model, context, and concurrency |

Qwen4 has been tested on RTX 5090, 4090, 4080, 3090, and A6000 GPUs. Available memory and offloading settings determine which quant and context length fit.

## Build from source

Clone the repository with your Python environment active:

```bash
git clone https://github.com/yufenghuang/shifter.git
cd shifter
```

For RTX 50-series GPUs, use the optimized Blackwell build:

```bash
pip install . -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=120a
```

For other supported NVIDIA GPUs:

```bash
pip install .
```

See the [installation guide](docs/install.md) for GPU-specific builds and troubleshooting.

## Acknowledgments

We thank the following projects for their contributions and inspiration:

- [Unsloth](https://github.com/unslothai/unsloth) for quantization allocations.
- [ExLlamaV3](https://github.com/turboderp-org/exllamav3) for inspiration for self-calibration traces.
- [NInfer](https://github.com/Neroued/ninfer) for kernel ideas and inference measurements.
- [Strata](https://github.com/Niko1221/Strata) and [Basalt](https://github.com/jesdga95/basalt) for offloading ideas.

See [third-party notices](THIRD_PARTY_NOTICES) for source attributions and licenses.

## Learn more

- [Install and troubleshoot](docs/install.md)
- [Configure serving and memory](docs/serving.md)
- [Contribute](CONTRIBUTING.md)
- [Release notes](CHANGELOG.md)
- [Security reporting](SECURITY.md)
- [Shifter Quantization paper](https://arxiv.org/abs/2611.33080)

Shifter is released under the [Apache License 2.0](LICENSE).
