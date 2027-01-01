# Qwen3.6-35B-A3B

[Qwen3.6-35B-A3B SQ4 on Hugging Face](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF) · [Quantization paper](https://arxiv.org/abs/2611.33080)

Qwen3.6-35B-A3B is a mixture-of-experts model. Shifter supports text generation on a single NVIDIA GPU using CUDA.

## Quick start

```sh
pip install shifter-launcher
shifter serve hif1000/Qwen3.6-35B-A3B-SQ4-GGUF
```

The SQ4 checkpoint includes MTP weights. Shifter can use them automatically for speculative decoding.

For a [first chat request](../serving.md#quick-start), set the request's `model` to `hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`.

## Quantization quality

[SQ4](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF) measured **0.01828 mean KL divergence** against BF16 on WikiText-2. Lower KL means closer agreement with BF16.

## SQ4 performance across GPUs

These results come from an earlier Shifter release. We used a 7,680-token needle-retrieval prompt for prefill. Structured MTP3 is the average single-request decoding rate across JSONL, CSV, and SQL generation with three draft tokens per round.

| GPU | Prefill (tok/s) | Structured MTP3 (tok/s) |
|---|---:|---:|
| RTX 5090 | 32,039.0 | 784.0 |
| RTX 4090 | 23,093.3 | 532.3 |
| RTX 3090 | 11,354.8 | 391.9 |
| RTX A6000 | 10,828.8 | 331.0 |

On the RTX 5090, eight concurrent requests reached **1,721.5 tok/s** in aggregate in the concurrent MTP3 benchmark.

[Compare SQ4 performance across both models](../images/sq4-cross-gpu.png)

## Common options

Append these options to `shifter serve` as needed.

| To | Add |
|---|---|
| Disable speculative decoding | `--speculative none` |
| Set an 8,192-token context per request | `-c 8192` |
| Serve two requests concurrently | `--parallel 2` |
| Keep routed experts in system RAM | `--experts-backing ram` |

[Installation](../install.md) · [Serving guide](../serving.md) · [Supported models](../../README.md#supported-models)
