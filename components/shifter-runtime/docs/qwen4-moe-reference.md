# Qwen4 MoE native CUDA text inference

The `shifter/qwen4_moe/cuda` recipe loads a local Qwen4 MoE development directory containing the model manifest, packed weight banks, model configuration, and tokenizer. It uses the native CUDA runtime and the `qwen4` tokenizer extra.

The recipe runs the model's stream mixing, per-layer embeddings, Gated DeltaNet, query-aware sparse attention, shared experts, and routed experts. It reuses the native convolution, Gated DeltaNet, paged KV cache, and attention operations used in the Qwen3.5 family. Qwen4 applies a sigmoid output gate to normalized Gated DeltaNet output. Layer types come from the model configuration.

Token and n-gram embeddings stay packed in host RAM. The recipe uploads the selected rows for each batch. The projection and expert banks stay packed on the GPU. Single-token execution reads the packed weights directly. Multi-token execution reconstructs bounded tiles for grouped expert GEMMs. The text route currently supports one sequence with BF16 KV and ordinary decoding.

## Gated DeltaNet decode projections

For single-token decode, compatible SQ8 QKV, Z, and output projections use the shared channel-scaled INT8 GEMV with BF16 activations. The loader places QKV and Z codes in one packed allocation and keeps both tensor views for prefill. QKV, Z, and the A/B control projection share one BF16 H512 activation when their rotation signs match. The shared fused GDN control kernel reads a prepared BF16 A/B weight bank in the rotated basis and computes decay and beta in FP32. The output projection rotates its own input after the recurrent update. The GDN input and output projections use this BF16-activation binding even when the decode profile selects protected A8 for other projections.

## Sparse attention

When the selection covers every visible token, the recipe uses the shared causal attention region. Once the context exceeds the selection budget, the indexer keeps the selected microblocks and the incomplete causal tail. Each GPU selection row carries a valid-token count, so the attention kernel can skip padded work during both prefill and CUDA Graph replay.

The sparse region uses paged KV directly and runs one cooperative query-head group per KV head and split. Its native CUDA schedule uses the interleaved split-K approach from [vLLM's paged QSA](https://github.com/vllm-project/vllm/blob/a3c49484e71c8ade419e2a202c09ee28c04a00a1/vllm/models/qwen4_exp/nvidia/ops/qsa.py) and the in-place access pattern used by [SGLang's paged chunk prefill](https://github.com/sgl-project/sglang/blob/5b777f84df0f2a1953379d0986afb15d0b93dd50/python/sglang/srt/layers/attention/qsa/sparse_attn.py). The binding limits the split count based on the workload and device parallelism. It merges the FP32 partials and applies the output gate while preserving the recipe's BF16 rounding at the gate boundary.

## Multi-token prediction

The single-sequence CUDA recipe supports the checkpoint's trained MTP block. Set the serving profile's `speculative` field to `{"method":"mtp","max_tokens":3}` for MTP3. Ordinary decode is the default. The loader prepares draft weights and a separate draft attention cache when MTP is enabled.

The draft block combines the next token embedding with the target's four residual streams before the final mixer. It reuses the token embedding and language model head. The shared Shifter scheduler uses the native CUDA sampler on BF16 target logits held in device memory. Verification records one recurrent, convolution, and Engram state per candidate prefix. Commit publishes the selected states and advances the logical token frontier. The fused expert and hyperconnection kernels process verifier columns together. Routing, Engram, GDN, and attention retain the ordinary decode arithmetic for each position. The draft input construction follows [vLLM](https://github.com/vllm-project/vllm/blob/a3c49484e71c8ade419e2a202c09ee28c04a00a1/vllm/models/qwen4_exp/nvidia/mtp.py) and [SGLang](https://github.com/sgl-project/sglang/blob/5b777f84df0f2a1953379d0986afb15d0b93dd50/python/sglang/srt/models/qwen4_exp_mtp.py).

## Verify

From `components/shifter-runtime`, install the package with the `qwen4` extra and run the checker against the local model directory.

```sh
python -m pip install -e '.[qwen4]'
python examples/verify_qwen4_moe.py /path/to/Qwen4-35B-A3B-SQ4_K_S-dev
```

The checker runs two text prompts, compares the next-token predictions from batched and incremental forward passes, and checks that the runtime imports neither PyTorch nor Transformers. Pass `--prefill 512 7680 --decode 48 --cuda-graphs` for single-sequence timings.

```sh
shifter-runtime serve /path/to/Qwen4-35B-A3B-SQ4_K_S-dev --served-model-name qwen4
```
