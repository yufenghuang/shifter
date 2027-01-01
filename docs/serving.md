# Serve a model

[Quick start](#quick-start) · [GPUs](#choose-your-gpus) · [Speculative decoding](#speculative-decoding) · [Images](#accept-images) · [Concurrency](#serve-multiple-requests) · [Memory](#qwen4-memory-limits) · [API](#http-and-diagnostics) · [Profiles](#profiles-and-advanced-options)

## Quick start

After [installation](install.md), start a local OpenAI-compatible server.
The examples use [Qwen4-35B-A3B](models/qwen4-35b-a3b.md) and give it the
short API name `qwen4`. Each `serve` example starts a separate server. Stop
the previous one before reusing its port.

```sh
shifter serve hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL --alias qwen4
```

From another terminal, send a streaming chat request.

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4",
    "messages": [{"role": "user", "content": "Explain a solar eclipse in two sentences."}],
    "stream": true,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

Qwen4 thinks before it answers by default. This request turns thinking off. If
you leave it on, the thinking appears in the message content before `</think>`.

Check the startup log for the selected GPUs, context size, memory placement,
and decoding method. Use `curl http://127.0.0.1:8000/v1/models` to see the
model IDs available to clients.

## Choose your GPUs

By default, Shifter chooses the supported GPU with the most memory. To list
devices before the first launch, run `shifter init` once with the launcher,
then `shifter devices`. Use the IDs printed on your machine.

```sh
shifter serve hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL --device hip:0
```

### Split layers across GPUs

For Qwen4, list GPUs in execution order. The following example assigns 16 of
40 layers to NVIDIA, 12 to AMD, and 12 to Intel. Omit `-ts` to let Shifter
divide layers according to GPU memory.

```sh
shifter serve hif1000/qwen4-35b-a3b-gguf:SQ4_K_S \
  --device cuda:0,hip:0,level_zero:0 -ts 4,3,3
```

| Option | Effect |
|---|---|
| `--device cuda:0,cuda:1` | Split layers across two NVIDIA GPUs. You can also use PCI addresses or UUIDs. |
| `--device all` | Let Shifter choose GPUs and their order. |
| `--tensor-split`, `-ts` | Give one positive share per device. Shifter assigns whole layers in those proportions. |

### Split the output head

The output head scores vocabulary tokens. By default the last GPU scores
the full vocabulary. For a single greedy request with speculative decoding
disabled, you can divide vocabulary rows across the GPUs.

```sh
shifter serve hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL \
  --device cuda:0,hip:0 --head-split even --speculative none --temperature 0
```

Use `--head-split last`, `even`, `layers`, or a list of relative shares such
as `2,1,0` for three GPUs. A zero share excludes that GPU from scoring.
Other decoding modes use the full head on the last GPU.

## Speculative decoding

A drafter proposes tokens and the main model verifies them. Leave
`--speculative auto` in place to let Shifter choose. For Qwen4 it prefers
DFlash2 with DBlaze-V4 SQ4, then embedded MTP, then ordinary decoding as
memory allows. Other models use MTP when available. An explicit method
must be available for that launch.

To request the SQ8 drafter instead, run

```sh
shifter serve hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL \
  --speculative dflash2 --draft-family dblaze-v4 --draft-quant SQ8
```

| Option | What it controls |
|---|---|
| `--speculative auto`, `dflash2`, `mtp`, or `none` | Select a method. Use `none` to measure ordinary decoding. |
| `--draft-family NAME` | Choose `auto`, `dblaze-v4`, or `radixark` for Qwen4. |
| `--draft-quant QUANT` | Select the matching SQ4 (default) or SQ8 drafter alongside the model. |
| `--model-draft FILE`, `-md FILE` | Supply a specific drafter file or Hugging Face repository with an optional `:QUANT` suffix. |
| `--speculative-tokens N` | Maximum draft length per round. Defaults are 3 for MTP and 7 for DFlash2. |
| `--draft-tree`, `--no-draft-tree` | Verify branches when the drafter offers several candidates (default), or verify a single sequence. |
| `--verify-width adaptive` or `--verify-width N` | Choose the number of verification rows each round (default), or set a fixed width. This is independent of tree selection. |

### Prompt lookup

For tasks that reuse passages from the prompt or earlier output, Shifter
can propose matching text for verification with or without a drafter.
Lookup is off by default. To enable it, add `prompt_lookup: true` under
`scheduling` in a [profile](#profiles-and-advanced-options).

```yaml
model: ./models/model.gguf
scheduling:
  prompt_lookup: true
```

## Accept images

Serving starts in text-only mode. For Qwen4, add `--vision-quant SQ4` to
load the smallest projector. The example keeps the same API name as the
quick start.

```sh
shifter serve hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL --alias qwen4 --vision-quant SQ4
```

Send a local PNG as an inline data URL. This example reads `image.png`
from the current directory and streams the JSON body to curl.

```sh
python - <<'PY' | curl -sS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' --data-binary @-
import base64, json
from pathlib import Path

data = base64.b64encode(Path("image.png").read_bytes()).decode("ascii")
parts = [
    {"type": "text", "text": "Describe this image."},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
]
print(json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": parts}]}))
PY
```

| Option | What it controls |
|---|---|
| `--mmproj auto` or `--mmproj FILE` | Enable the matching BF16 projector or supply a specific file. |
| `--vision-quant BF16`, `SQ8`, or `SQ4` | Choose a matching projector by format. |
| `--vision-device GPU` | Place the encoder on a GPU. Defaults to the first stage's GPU. |
| `--vision-residency resident` or `elastic` | Keep the encoder loaded (default) or let model caches reuse its memory while idle. |
| `--vision-load eager` or `lazy` | Load at startup or on the first image. Resident defaults to eager, elastic to lazy. |
| `--vision-idle-timeout N` | In elastic mode, release the encoder after N idle seconds (default 120). Use 0 to release it immediately after use. |
| `--max-image-tokens N` | Scale down images that would exceed the token limit. |

## Serve multiple requests

Start with four concurrent slots and a context of 8,192 tokens per request.
Each slot needs memory for its own state, so reduce the context or slot count
if the server cannot fit the requested configuration.

```sh
shifter serve hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL --parallel 4 -c 8192
```

| Option | What it controls |
|---|---|
| `--parallel N`, `-np N` | Concurrent slots, default 1. Qwen4 supports up to 32 and older CUDA recipes up to 8, subject to memory. |
| `--context-size N`, `-c N` | Prompt and output tokens combined per slot. Qwen4 automatically chooses 262,144, 65,536, or 8,192 depending on memory. Other models default to 8,192. |
| `--max-batch-tokens N`, `-b N` | Total tokens per scheduler step across prompts, decoding, and verification. Default `auto`. |
| `--prefill-chunk-size N`, `-ub N` | Maximum tokens from one prompt per step. Default `auto`. |
| `--no-chunked-prefill` | Require each prompt to fit one scheduler step. |

## Monitor throughput

The live prefill rate divides completed prompt tokens by the time spent
executing those batches. The decode rate divides committed output tokens by
the elapsed reporting interval. Peaks are the highest observed rates since
launch from complete reporting intervals. A prefill interval needs at least
half a second of measured prefill work to qualify for a peak. Use per-request
timings for end-to-end latency.

Ctrl+C cancels active and queued requests. Shifter finishes the current GPU
batch and releases its resources before exiting. SIGTERM lets requests finish
before shutting down.

## Model files and storage

Use Shifter to run these GGUF checkpoints. They contain SQ, SHI, and SIQ tensor
formats that require a compatible reader.

See [supported models](../README.md#supported-models) for download links.
Launch commands and benchmarks are available for [Qwen4-35B-A3B](models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md), and [Qwen3.8-27B](models/qwen3.8-27b.md).

For a direct launch, pass a repository ID that resolves to one GGUF. For a
repository containing multiple GGUFs, append `:QUANT`, such as
`hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL`. Shifter pins the Hub revision before
downloading the selected file into your Hugging Face cache. The exact model
argument is the default API model ID; use `--served-model-name my-model` to
choose a different ID.

You can also serve a specific local GGUF. Prefix a relative path with `./` if it
looks like a repository ID. YAML and JSON profiles take local paths.

| Storage | Option | Behavior |
|---|---|---|
| Downloaded checkpoints | `HF_HOME` or `HF_HUB_CACHE` | Select the Hugging Face cache location. The Hub manages downloaded snapshots. |
| Temporary preparation | `TMPDIR` | Choose temporary scratch before launching. The default serving path prepares weights for the running process. |
| Persistent prepared weights | `--prepared-cache --cache-dir PATH` | Save or reuse a compatible cache. If enabled without a directory, the default is `~/.cache/shifter-runtime`. This is separate from the downloaded GGUF. |

## Qwen4 memory limits

Shifter tries to keep routed experts in VRAM. To allow up to 40 GiB of
host memory for offloading, run

```sh
shifter serve hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL --ram-limit-gib 40
```

Check startup placement to see what actually moved to RAM. A memory cap
limits engine allocations. It does not reserve that amount or include the
operating system's file cache.

| Option | Purpose |
|---|---|
| `--vram-limit-gib N` | Cap GPU allocations. Profiles sharing a GPU must agree on an explicit cap. |
| `--ram-limit-gib N` | Bound host memory for weights and KV. Leave memory for the OS and other programs. |
| `--experts-backing` | Choose `auto`, `device`, `ram`, or `file`. File-backed experts require `--ssd-offload`. |
| `--kv-backing`, `--mtp-experts-backing` | Choose `auto`, `device`, or `ram` for the KV cache or MTP experts. |
| `--engram-backing` | Choose `auto`, `ram`, or `file` for the Engram table. |
| `--ssd-offload` | Allow cold weights to be read from model files. Pinned staging buffers count against a supplied RAM cap. |

For explicit placement in a local profile, use the `memory` mapping.

```yaml
model: ./models/Qwen4-35B-A3B-SQ4_K_S.gguf
context_size: 8192
speculative:
  method: mtp
  max_tokens: 3
memory:
  vram_limit_gib: 12
  ram_limit_gib: 64
  backing:
    experts: ram
    kv: auto
    engram: file
```

## Portable validation

The single-profile option `--export-profile replay.json` writes launch inputs
and the prepared binding expectations. Launch with `--profile replay.json`
to verify that the settings resolve to the same bindings. Supply a new file
path for each export. Server authentication settings are excluded.

## Additional serving flags

| Flag | Behavior |
|---|---|
| `-m MODEL`, `--model MODEL` | Equivalent to the positional model argument. |
| `--alias NAME`, `--served-model-name NAME` | Override the API model ID. |
| `--host HOST`, `--port PORT` | Bind to `127.0.0.1:8000` by default. |
| `--profile FILE [FILE ...]` | Load YAML or JSON profiles. |
| `--kv-cache-dtype auto\|int8-protected\|int8\|bf16\|bfloat16` | Default `auto` uses `int8-protected`. Both INT8 modes use the same full-head rotated KV cache. Explicitly setting rotation to `none` with `auto` selects BF16. |
| `--kv-cache-rotation none\|qk\|v\|qkv` | Native CUDA uses full-head `qkv` rotation for INT8 and `none` for BF16. The default follows the selected precision. |
| `--mtp-draft-head HEAD` | `auto` uses the checkpoint's declaration when present and otherwise reuses the language-model head. `full` always reuses that head. A compatible `SQx-GyAmSn` or `INTx-Hy` selects a generated proposal head. The unqualified integer format uses H512. |
| `--mtp-draft-arithmetic int8\|bf16` | Arithmetic for a generated proposal head, default `int8`. Applies only when the recipe generates a proposal head. |
| `--recipe ID` | Default `auto` selects a compatible bundled recipe. Use `shifter recipes list --model PATH` to see candidates. |
| `--logical-model-prefix PREFIX` | Prefix the model IDs advertised by the server. |
| `--activation-dtype auto` | The current recipe selects activation precision automatically. To constrain particular projections, use the profile's `precision.projections` mapping. |

`int8-protected` preserves the largest-magnitude rotated query value in the
grouped attention kernel, including ordinary decode, MTP verification, and
drafting. Large tiled prefill uses the standard INT8 query path. Use
`--kv-cache-dtype int8` for rotated INT8 KV with standard query quantization,
or select BF16 explicitly.

```sh
shifter serve -m ./models/model.gguf --kv-cache-dtype bf16
```

## Generation defaults and overrides

CLI flags set defaults for requests. Unless locked, a request can replace its
generation settings. Profile `defaults` uses the same keys shown in the
second column.

| CLI flag | Request or profile key | Default and accepted values |
|---|---|---|
| `--max-output-tokens N` | `max_tokens` | Remaining context if absent. A positive limit must fit after the prompt. Chat also accepts `max_completion_tokens`; use one spelling per request. |
| `--temperature X` | `temperature` | `1.0`, finite and nonnegative. Use `0` for greedy sampling. |
| `--top-k N` | `top_k` | `0` disables top-k. Positive integers limit the candidate count. |
| `--top-p X` | `top_p` | `1.0`, in `(0, 1]`. |
| `--min-p X` | `min_p` | `0.0`, in `[0, 1]`. |
| `--seed N` | `seed` | Unset, or an unsigned 64-bit integer. |
| `--repeat-penalty X` | `repeat_penalty` | `1.0`, finite and positive. |
| `--frequency-penalty X` | `frequency_penalty` | `0.0`, in `[-2, 2]`. |
| `--presence-penalty X` | `presence_penalty` | `0.0`, in `[-2, 2]`. |
| `--repeat-last-n N` | `repeat_last_n` | `-1` uses all eligible history; `0` disables the window; a positive integer sets its length. |
| `--stop TEXT` | `stop` | Empty list. Repeat the CLI flag for several strings. Requests can use a string or array of nonempty strings. |
| `--stop-token-ids JSON` | `stop_token_ids` | Empty list, or a JSON array of nonnegative integers. |
| `--ignore-eos` | `ignore_eos` | `false`. Continue when the model emits its usual EOS token. Explicit stops and output limits still apply. |
| `--stream` | `stream` | `false`. Stream server-sent events by default when enabled. |
| `--chat-template-file PATH` | Profile `defaults.chat_template_file` | Local template override. The default is the checkpoint's embedded chat template. This option is set at launch. |
| `--chat-template-kwargs JSON` | `chat_template_kwargs` | Model-specific template arguments as a JSON object, such as `'{"enable_thinking":false}'`. The argument is sent only to the chat template. |
| `--lock NAME` | Profile `locks` | Repeat to pin an explicitly supplied default. Use a generation key such as `temperature` or `max_tokens`; requests with a different value are rejected. |

## HTTP and diagnostics

| Flag | Default and behavior |
|---|---|
| `--api-key KEY` | Unset. When configured, API routes require `Authorization: Bearer KEY`. The local health route stays available without credentials. |
| `--log-level debug\|info\|warning\|error` | `info`. Controls server logging. Startup preparation progress appears on stderr. |
| `-h`, `--help` | Print help for the command. |
| `shifter --version` | Print the installed version. |

| Command | Purpose |
|---|---|
| `shifter inspect PATH [--projections]` | Inspect local checkpoint metadata and optionally show projection uses. |
| `shifter recipes [list] [--model PATH]` | List bundled recipes, optionally filtered by local checkpoint compatibility. |
| `shifter profiles [list] [--directory DIR] [--model PATH]` | Discover local profiles, optionally filtered by model. Repeat `--directory` to search more than one directory. |
| `shifter profile PATH` | Validate and display one profile with credentials redacted. |

Use `GET /health` for readiness, `GET /v1/models` for model IDs, and
`GET /v1/stats` for server and model statistics. Both generation routes
accept JSON with a `model` ID. `POST /v1/completions` takes a text `prompt`.
`POST /v1/chat/completions` takes `messages` with `system`, `user`, or
`assistant` roles and text content. A vision-enabled server also accepts inline images in user messages. Both accept the request-side options in
the generation table, `n: 1`, and `include_performance: true` for Shifter
timings. Use `stream_options: {"include_usage": true}` with streaming to
receive token counts. The request body limit is 16 MiB for text servers and 64 MiB for image-enabled servers. The server allows 64 open connections and uses a 15-second
deadline for reading request bodies and a 15-second socket idle timeout.

## Profiles and advanced options

```yaml
model: ./models/model.gguf
context_size: 8192
scheduling:
  max_sequences: 2
speculative:
  method: mtp
defaults:
  max_tokens: 256
  temperature: 0
locks:
  temperature: 0
server:
  port: 8000
```

Save this as `profile.yaml` and run `shifter serve --profile profile.yaml`.
Relative model, cache, and template paths resolve from the profile's
directory. With profiles, CLI server overrides are limited to supported
server settings such as `--host`, `--port`, `--api-key`, and `--log-level`.
Other model and generation options belong in the profile.

| Profile settings | Meaning |
|---|---|
| `model`, `recipe`, `context_size`, `logical_model_prefix`, `prepared_cache`, `cache_dir` | Profile equivalents of direct model options. `context_size` also accepts `auto`. |
| `served_model_name` | Set the API model ID. Profiles default to the artifact name, with the file stem as a fallback. |
| `server.{host,port,api_key,log_level}` | Listener settings from the CLI reference. Profiles sharing a listener must agree unless the CLI overrides a field. |
| `scheduling.{max_sequences,max_batch_tokens,prefill_chunk_size,chunked_prefill}` | Slot and token limits from the concurrency table. `chunked_prefill: false` corresponds to `--no-chunked-prefill`. |
| `kv_cache.{dtype,rotation}` | Same KV settings as the CLI. The profile also accepts `hadamard` as the INT8 full-head rotation spelling. |
| `speculative.{method,max_tokens,mtp_draft_head,mtp_draft_arithmetic}` | Draft settings. DFlash2 also supports `draft_family` and `draft_quant`. `max_tokens` in this section means draft depth and also accepts `auto`. |
| `defaults`, `locks` | Default generation settings and the keys that callers cannot override. Put locked keys in `defaults` too. |
| `virtual_models` | Map public model IDs to entries with a `logical_model` target and optional generation defaults. Prefix an override key with `_` to lock it for that virtual model. |
| `device` | GPU identifier. See `shifter devices` for available GPUs. |
| `cuda_graphs` | Enable CUDA graph replay, default `true`. |
