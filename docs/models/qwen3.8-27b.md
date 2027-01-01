# Qwen3.8-27B

[Qwen3.8-27B SQ4 on Hugging Face](https://huggingface.co/hif1000/Qwen3.8-27B-SQ4-GGUF) · [Quantization paper](https://arxiv.org/abs/2611.33080)

Qwen3.8-27B is a dense model. Shifter supports text generation on a single NVIDIA GPU using CUDA.

## Quick start

```sh
pip install shifter-launcher
shifter serve hif1000/Qwen3.8-27B-SQ4-GGUF
```

Start with SQ4 for a balance of speed and quality. Each quant has its own repository. To try another, replace `SQ4` in the command with `SQ2`, `SHI2`, or `SQ8`.

For a [first chat request](../serving.md#quick-start), set the request's `model` to `hif1000/Qwen3.8-27B-SQ4-GGUF`, or the repository ID you selected.

## Quantization quality and performance

These measurements come from an earlier Shifter release. Lower WikiText-2 KL divergence means closer agreement with BF16. All rates are in tokens per second.

| Quant | WikiText-2 KL ↓ | Prompt tokens | RTX 5090 prefill | RTX 5090 structured MTP3 | RTX A6000 structured MTP3 |
|---|---:|---:|---:|---:|---:|
| [SQ2](https://huggingface.co/hif1000/Qwen3.8-27B-SQ2-GGUF) | 0.15322 | 4,096 | 8,378.4 | — | 109.7 |
| [SHI2](https://huggingface.co/hif1000/Qwen3.8-27B-SHI2-GGUF) | 0.15537 | 4,096 | 11,662.4 | — | 108.5 |
| [SQ4](https://huggingface.co/hif1000/Qwen3.8-27B-SQ4-GGUF) | 0.01970 | 7,680 | 8,221.9 | 242.6 | 95.7 |
| SHI4¹ | 0.01373 | 7,680 | 10,252.3 | 212.1 | 87.3 |
| [SQ8](https://huggingface.co/hif1000/Qwen3.8-27B-SQ8-GGUF) | 0.00211 | 4,096 | 9,206.3 | — | 59.8 |

¹ The published SHI4 checkpoint is incompatible with Shifter 0.3.0. Its results are included for historical comparison only.

The [paper](https://arxiv.org/abs/2611.33080) reports KL and RTX 5090 throughput. A dash means the paper did not report that measurement. The RTX A6000 column was measured separately from the cross-GPU benchmark below.

## SQ4 performance across GPUs

We used a 7,680-token needle-retrieval prompt for prefill. Structured MTP3 is the average single-request decoding rate across JSONL, CSV, and SQL generation with three draft tokens per round.

| GPU | Prefill (tok/s) | Structured MTP3 (tok/s) |
|---|---:|---:|
| RTX 5090 | 8,221.9 | 242.6 |
| RTX 4090 | 6,098.7 | 148.9 |
| RTX 3090 | 2,915.7 | 111.5 |
| RTX A6000 | 2,723.8 | 97.0 |

[Compare SQ4 performance across both models](../images/sq4-cross-gpu.png)

## Common options

Append these options to `shifter serve` as needed.

| To | Add |
|---|---|
| Disable speculative decoding | `--speculative none` |
| Set an 8,192-token context per request | `-c 8192` |
| Serve two requests concurrently | `--parallel 2` |

[Installation](../install.md) · [Serving guide](../serving.md) · [Supported models](../../README.md#supported-models)
