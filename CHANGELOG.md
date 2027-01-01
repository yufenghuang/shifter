# Shifter changelog

## 0.3.0

- Add native AMD HIP and Intel SYCL support alongside NVIDIA CUDA.
- Run a single model across multiple GPUs, including mixed vendors.
- Add DFlash2 speculative decoding, tree verification and prompt lookup.
- Support image inputs with BF16, SQ4 and SQ8 vision projectors.
- Improve expert and KV cache offloading, memory management and concurrent inference.
- Improve prefill and decoding performance and add live throughput reporting.

## 0.2.0

- Add Qwen4-35B-A3B serving with SQ and SIQ quantization and MTP decoding.
- Select a quantized GGUF directly from a Hugging Face repository.
- Support memory limits and RAM or file-backed offloading for larger models.
- Improve inference across NVIDIA Ampere, Ada, and Blackwell GPUs.
- Add llama.cpp-compatible spellings for MTP options.

## 0.1.0

Shifter runs SQ and SHI quantized language models on local NVIDIA GPUs and
serves them through an OpenAI-compatible API with streaming.

- Support Qwen3.5-family dense and MoE models with native CUDA.
- Load the six published Shifter GGUF checkpoints by Hugging Face repository
  ID or local path. Upgrade Shifter and the checkpoint together when
  replacing an earlier download.
- Enable MTP on compatible checkpoints and configure context size and
  concurrent requests.
- Save and reuse prepared weights with the optional `--prepared-cache` flag.
- Install Engine and Quant together with one source install and the `shifter` CLI.
