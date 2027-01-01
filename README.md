# Shifter

**A native cross-vendor inference engine powered by hardware-optimized Shifter Quantization (SQ).**

Run language models locally on NVIDIA, AMD, and Intel GPUs. Use one card or split a model across different vendors in the same machine. Connect through an OpenAI-compatible API.

[Quick start](#quick-start) · [Supported models](#supported-models) · [Multiple GPUs](#multiple-gpus) · [Documentation](#documentation) · [Paper](https://arxiv.org/abs/2611.33080)

## Performance

**Qwen4-35B-A3B** · Single GPU · Tokens per second

![Single-stream speculative decoding and prefill rates for six GPUs. Decoding reaches 1,104 tok/s on RTX 5090, 431 on R9700, and 382 on Arc Pro B70.](docs/images/qwen4-throughput.svg)

We measured single-stream speculative decoding over six prompts using the DBlaze-V4 SQ4 drafter. Prefill includes time to first token on uncached prompts of 7,691 and 260,107 tokens.

¹ On the 24 GiB RTX 4090 and 3090, only the 260K run used `-c 262144 --ram-limit-gib 40`. [See all results by GPU and quant](docs/models/qwen4-35b-a3b.md#performance).

## Quick start

On Linux x86-64 with Python 3.10+ and a [supported GPU](#hardware-support), install the launcher and start the server.

```bash
pip install shifter-launcher
shifter serve hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL
```

The first launch downloads the runtime and the 29.29 GiB model. Shifter also downloads the drafter if it selects DFlash2. Check the startup log for the GPU, context size, and decoding method.

Once the server is ready, try a request from another terminal.

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

Qwen4 thinks before it answers by default. This request turns thinking off. If you leave it on, the thinking appears in `content` before `</think>`.

### Common flags

Append these options to the `shifter serve` command above. You can combine them, for example `-c 8192 --parallel 4`.

| To | Add |
|---|---|
| Choose a GPU | `--device cuda:0`, `--device hip:0`, or `--device level_zero:0` |
| Let Shifter choose a [multi-GPU split](#multiple-gpus) | `--device all` |
| Set the context per request | `-c 32768` |
| Serve four requests at once | `--parallel 4` |
| Allow up to 40 GiB of system RAM for offloading | `--ram-limit-gib 40` |
| Use embedded MTP or disable speculative decoding | `--speculative mtp` or `--speculative none` |
| Enable image input | `--vision-quant SQ4` |
| Change the server port | `--port 8080` |

Run `shifter serve --help` for all flags or see the [serving guide](docs/serving.md) for examples.

## Supported models

| Model | Shifter quants | GPUs | Speculative decoding | Images |
|---|---|---|---|---|
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | [SQ2 through SQ8](https://huggingface.co/hif1000/qwen4-35b-a3b-gguf) | NVIDIA, AMD, Intel | DFlash2, MTP | Yes |
| [Qwen3.6-35B-A3B](docs/models/qwen3.6-35b-a3b.md) | [SQ4](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF) | NVIDIA | MTP | No |
| [Qwen3.8-27B](docs/models/qwen3.8-27b.md) | [SQ2](https://huggingface.co/hif1000/Qwen3.8-27B-SQ2-GGUF), [SHI2](https://huggingface.co/hif1000/Qwen3.8-27B-SHI2-GGUF), [SQ4](https://huggingface.co/hif1000/Qwen3.8-27B-SQ4-GGUF), [SQ8](https://huggingface.co/hif1000/Qwen3.8-27B-SQ8-GGUF) | NVIDIA | MTP where available | No |

For Qwen4, Shifter prefers DFlash2, then embedded MTP, then ordinary decoding as memory allows. See the [model guide](docs/models/qwen4-35b-a3b.md) for download sizes, memory use, and other options.

## Multiple GPUs

Use `shifter devices` to list the GPUs on your machine. Pass their IDs in the order you want the layers to run. For example, this command splits Qwen4's 40 layers across three GPUs in a 4:3:3 ratio.

```bash
shifter serve hif1000/qwen4-35b-a3b-gguf:SQ4_K_S \
  --device cuda:0,hip:0,level_zero:0 -ts 4,3,3
```

![NVIDIA runs layers 0–15, AMD runs layers 16–27, and Intel runs layers 28–39. Activations pass through system RAM between GPUs.](docs/images/layer-split.svg)

Each GPU keeps its own layers and passes activations through system RAM to the next GPU. If the model or context exceeds available VRAM, Shifter can also [offload experts and KV cache](docs/serving.md#qwen4-memory-limits) to RAM.

## Shifter Quantization

SQ and SIQ pack low-bit weights in layouts designed for native GPU kernels. Smaller groups let the quantizer adjust to local differences in the weights. The chart shows how closely each Qwen4 quant reproduces the BF16 model at a given backbone size.

![Qwen4 quantization quality versus backbone size](docs/images/qwen4-kl-vs-size.png)

Lower KL divergence means closer agreement with BF16. We measured the first 100 WikiText-2 test windows. [Quality and size table](docs/models/qwen4-35b-a3b.md#available-quantizations) · [Quantization paper](https://arxiv.org/abs/2611.33080)

## Hardware support

One prebuilt Linux x86-64 runtime includes all three backends. It requires glibc 2.35 or newer and the drivers for the GPUs you use.

| Backend | Tested GPUs | Driver |
|---|---|---|
| NVIDIA CUDA | RTX 3090, RTX A6000, RTX 4090, RTX 5090 | NVIDIA driver compatible with CUDA 13 |
| AMD HIP | Radeon AI PRO R9700 | ROCm-compatible AMD driver |
| Intel SYCL | Arc Pro B70 | Intel compute runtime with Level Zero |

## Documentation

- [Installation and troubleshooting](docs/install.md) · [Build from source](docs/install.md#build-from-source)
- [Serving, concurrency, and memory](docs/serving.md)
- Model guides · [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) · [Qwen3.6-35B-A3B](docs/models/qwen3.6-35b-a3b.md) · [Qwen3.8-27B](docs/models/qwen3.8-27b.md)
- [Release notes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## Acknowledgments

We thank the following projects for their contributions and inspiration:

- [Unsloth](https://github.com/unslothai/unsloth) for quantization allocations.
- [ExLlamaV3](https://github.com/turboderp-org/exllamav3) for inspiration for self-calibration traces.
- [NInfer](https://github.com/Neroued/ninfer) for kernel ideas and inference measurements.
- [Strata](https://github.com/Niko1221/Strata) and [Basalt](https://github.com/jesdga95/basalt) for offloading ideas.

See [third-party notices](THIRD_PARTY_NOTICES) for source attributions and licenses.

## License

Shifter is released under the [Apache License 2.0](LICENSE).
