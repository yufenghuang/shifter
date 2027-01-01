# Qwen4-35B-A3B

[Shifter GGUFs](https://huggingface.co/hif1000/qwen4-35b-a3b-gguf) · [Original model](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Quantization paper](https://arxiv.org/abs/2611.33080)

Shifter 0.3.0 serves Qwen4-35B-A3B on NVIDIA, AMD, and Intel GPUs. Use one
GPU or split the model across several, including GPUs from different vendors.

## Quick start

Start with `SQ3_K_XL` for a good balance of speed, quality, and memory use.

```bash
pip install shifter-launcher
shifter serve hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL
```

Shifter downloads the model and selects a decoding method based on available
memory. It prefers DFlash2 with the DBlaze-V4 SQ4 drafter, followed by
embedded MTP and ordinary decoding. Image input is off by default.

## Available quantizations

| Quant | Download (GiB) | Backbone (GiB) | Mean KL ↓ | Top-1 agreement ↑ |
|---|---:|---:|---:|---:|
| SQ2_K_XL | 26.15 | 14.22 | 0.09928 | 87.68% |
| SQ3_K_XL | 29.29 | 17.35 | 0.06351 | 89.93% |
| SQ4_K_S | 34.70 | 20.23 | 0.04630 | 91.28% |
| SQ4_K_XL | 34.05 | 22.13 | 0.038427 | 92.102% |
| SQ5_K_XL | 41.77 | 24.92 | 0.028033 | 93.471% |
| SQ6_K_XL | 47.59 | 26.92 | 0.025145 | 93.800% |
| SQ8 | 54.63 | 33.97 | 0.021738 | 94.243% |

Replace `SQ3_K_XL` in the command above to try another quant. The backbone
excludes token embeddings, Engram, and MTP weights. Leave extra VRAM for
the KV cache, workspace, and any drafter or vision projector.

![Qwen4 quantization quality versus backbone size](../images/qwen4-kl-vs-size.png)

KL divergence and top-1 agreement compare each quant with BF16 on the first
100 WikiText-2 test windows.

## Performance

| GPU | Quant | Speculative decoding | 7,691-token prefill | 260,107-token prefill |
|---|---|---:|---:|---:|
| RTX 5090 | SQ3_K_XL | 1,104 | 40,235 | 36,673 |
| RTX 5090 | SQ4_K_S | 1,025 | 39,476 | 36,319 |
| RTX 4090 | SQ4_K_S | 575 | 24,074 | 18,649¹ |
| RTX 3090 | SQ4_K_S | 454 | 11,736 | 9,558¹ |
| RTX A6000 | SQ4_K_S | 443 | 12,831 | 11,027 |
| Radeon AI PRO R9700 | SQ3_K_XL | 431 | 14,987 | 14,151 |
| Radeon AI PRO R9700 | SQ4_K_S | 368 | 15,035 | 14,159 |
| Arc Pro B70 | SQ3_K_XL | 364 | 13,742 | 12,544 |
| Arc Pro B70 | SQ4_K_S | 382 | 13,409 | 12,251 |

¹ On the 24 GiB RTX 4090 and 3090, `SQ4_K_S` selected 65,536 tokens by
default. Only the 260K column used `-c 262144 --ram-limit-gib 40`.

All rates are in tokens per second. We measured single-stream speculative
decoding with DBlaze-V4 SQ4 on six prompts (Python, JSONL, SQL, CSV, math,
and prose). Prefill uses uncached prompts and includes time to first token.

## Common options

Append these options to `shifter serve` as needed.

| To | Add |
|---|---|
| Use embedded MTP | `--speculative mtp` |
| Disable speculative decoding | `--speculative none` |
| Enable images | `--vision-quant SQ4` |
| Allow up to 40 GiB of system RAM for offloading | `--ram-limit-gib 40` |
| Split layers across two NVIDIA GPUs | `--device cuda:0,cuda:1` |
| Split layers across NVIDIA, AMD, and Intel GPUs | `--device cuda:0,hip:0,level_zero:0 -ts 4,3,3` |

Run `shifter devices` to find your GPU identifiers. See [Installation](../install.md)
and [Serving](../serving.md) for setup and API examples.

## Appendix — Multi-GPU benchmarks

| GPUs | Quant | Shifter | Decode (tok/s) | 7,691-token prefill (tok/s) | 260,107-token prefill (tok/s) |
|---|---|---|---:|---:|---:|
| [2× RTX 5070 Ti](#dual-rtx-5070-ti) | SQ4_K_XL | 0.3.0 | 517.7 | 22,595 | 24,532 |

### Dual RTX 5070 Ti

We ran one benchmark round with a single stream, a 262,144-token context
and two 16 GiB cards at 300 W each. To use the same configuration:

```bash
shifter serve hif1000/qwen4-35b-a3b-gguf:SQ4_K_XL \
  --device cuda:0,cuda:1 -c 262144
```

Shifter split the layers automatically and kept all experts and the KV
history on the GPUs. It used INT8 prefill, BF16 decoding and DFlash2 tree
verification with the DBlaze-V4 SQ4 drafter.

| GPU | Layers | Allocated VRAM | Output head | Drafter |
|---|---|---:|---:|---|
| CUDA 0 | 0–21 | 13.9 GiB | 0% | — |
| CUDA 1 | 22–39 | 13.2 GiB | 100% | DBlaze-V4 SQ4 |

#### Single-stream decoding

| Prompt | Output tokens | Run 1 (tok/s) | Run 2 (tok/s) |
|---|---:|---:|---:|
| Python | 199 | 498.8 | 551.4 |
| JSONL | 256 | 683.0 | 726.9 |
| SQL | 99 | 440.0 | 440.5 |
| CSV | 256 | 501.8 | 523.3 |
| Math | 256 | 559.8 | 592.4 |
| Prose | 256 | 348.0 | 368.5 |

After warm-up, we ran each prompt twice at temperature 0 with a 256-token
limit. Both runs produced identical text for each prompt. We took the faster
run per prompt and divided total tokens after the first token of each response
by total decoding time. That gave **517.7 tok/s**, averaging 3.94 tokens per
speculative round and 7.61 ms per round.

#### Uncached prefill

| Prompt tokens | Median time to first token | Prefill (tok/s) | Retrieval results |
|---:|---:|---:|---|
| 7,691 | 340.4 ms | 22,595 | 4 correct, including warm-up |
| 260,107 | 10.60 s | 24,532 | 1 correct, 1 refusal |

Prefill throughput is the prompt length divided by median time to first
token. We timed the last three short requests and both long requests.
All six requests had zero cached tokens. On one long request, the model
identified the planted line as a possible prompt injection and declined
to return the code.
