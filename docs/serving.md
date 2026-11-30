# Serve a model

## Quick start

Start with our [first request in the README](../README.md#quickstart). Choose
either command below to launch a server.

```sh
shifter serve hif1000/Qwen3.8-27B-SQ4-GGUF
shifter serve -m ./models/model.gguf --context-size 8192 --parallel 2
```

| Start here | Default | What it controls |
|---|---|---|
| `MODEL`, `-m MODEL`, `--model MODEL` | Required for a direct launch | Local Shifter GGUF path or Hugging Face repository ID. Use either the positional argument or the flag. |
| `--served-model-name NAME` | The supplied repository ID or local path | Set the model ID returned by `/v1/models` and used in inference requests. |
| `--context-size N` | 8,192 tokens | Capacity per request for the prompt and generated output together, up to the model's context limit. |
| `--parallel N`, `-np N`, `--max-sequences N` | 1 | Concurrent request slots for this model. Native CUDA accepts 1–8, subject to available VRAM. |
| `--speculative mtp\|none` | MTP3 when the GGUF has an MTP draft block | Use `none` to disable multi-token prediction. |
| `--host HOST`, `--port PORT` | `127.0.0.1:8000` | Set the listening address and port. A port of `0` lets the OS choose a port. |
| `--prepared-cache` | Off | Persist prepared weights for reuse on subsequent launches. |
| `--profile FILE [FILE ...]` | Direct launch | Use one or more YAML or JSON profiles instead of direct model configuration. |

Ctrl+C cancels active and queued requests. Shifter finishes the current GPU
batch and releases its resources before exiting. SIGTERM lets requests finish
before shutting down.

Startup reports the GGUF and recipe, GPU, resolved context and KV settings,
MTP draft head, batching, generation defaults, and prepared GPU allocations.
Warnings identify settings that could not be honored and the effective choice
when available. Use `--log-level debug` to inspect prepared kernel bindings
and per-request timings.

Startup progress updates in place on a terminal, with elapsed time and a rate
and ETA when measurable. Completed progress bars stay in the terminal
history. When weight caching is disabled, preparation shows the flag for
reusing prepared weights on future launches. Redirected output and live
serving logs use newline-terminated entries.

The live prefill rate divides completed prompt tokens by the time spent
executing those batches. The decode rate divides committed output tokens by
the elapsed reporting interval. Peaks are the highest observed rates since
launch from complete reporting intervals. A prefill interval needs at least
half a second of measured prefill work to qualify for a peak. Use per-request
timings for end-to-end latency.

## Model files and storage

Use Shifter to run these GGUF checkpoints. They contain SQ and SHI tensor
formats that require a compatible reader.

| Model | Hugging Face repository |
| --- | --- |
| Qwen3.8-27B SQ2 | [hif1000/Qwen3.8-27B-SQ2-GGUF](https://huggingface.co/hif1000/Qwen3.8-27B-SQ2-GGUF) |
| Qwen3.8-27B SHI2 | [hif1000/Qwen3.8-27B-SHI2-GGUF](https://huggingface.co/hif1000/Qwen3.8-27B-SHI2-GGUF) |
| Qwen3.8-27B SQ4 | [hif1000/Qwen3.8-27B-SQ4-GGUF](https://huggingface.co/hif1000/Qwen3.8-27B-SQ4-GGUF) |
| Qwen3.8-27B SHI4 | [hif1000/Qwen3.8-27B-SHI4-GGUF](https://huggingface.co/hif1000/Qwen3.8-27B-SHI4-GGUF) |
| Qwen3.8-27B SQ8 | [hif1000/Qwen3.8-27B-SQ8-GGUF](https://huggingface.co/hif1000/Qwen3.8-27B-SQ8-GGUF) |
| Qwen3.6-35B-A3B SQ4 | [hif1000/Qwen3.6-35B-A3B-SQ4-GGUF](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF) |

For a direct launch, pass a repository ID that resolves to exactly one GGUF. We
pin the Hub revision before downloading the file into your Hugging Face cache.
By default, we use your exact model argument as the API model ID.
For example, `hif1000/Qwen3.8-27B-SQ4-GGUF` and `./models/model.gguf` are valid
IDs for their respective launches. Use `--served-model-name my-model` to choose
an ID independently of the source.

Use a local path to serve a specific file, including files from repositories
with multiple GGUFs. Prefix a relative path with `./` if it looks like a
repository ID. YAML and JSON profiles take local paths.

| Storage | Option | Behavior |
|---|---|---|
| Downloaded checkpoints | `HF_HOME` or `HF_HUB_CACHE` | Select the Hugging Face cache location. The Hub manages downloaded snapshots. |
| Temporary preparation | `TMPDIR` | Choose temporary scratch before launching. The default serving path prepares weights for the running process. |
| Persistent prepared weights | `--prepared-cache --cache-dir PATH` | Save or reuse a compatible cache. If enabled without a directory, the default is `~/.cache/shifter-runtime`. This is separate from the downloaded GGUF. |

## Scheduling, KV, and MTP

| Flag | Accepted values and defaults |
|---|---|
| `--max-batch-tokens N\|auto` | Cap tokens per scheduler step within prepared capacity. The default is automatic, with 4,096 tokens of prepared batch capacity when no size is pinned. If this option sets the prepared capacity, use a positive multiple of 128. |
| `--prefill-chunk-size N\|auto` | Default `auto`. Shifter chooses chunk sizes based on the active workload. A pinned CUDA preparation size must be a positive multiple of 128 and fit an explicit batch cap. |
| `--no-chunked-prefill` | Require each prompt to fit one scheduler step. A larger prompt fails; omit an explicit chunk size when using this switch. |
| `--kv-cache-dtype auto\|int8-protected\|int8\|bf16\|bfloat16` | Default `auto` uses `int8-protected`. Both INT8 modes use the same full-head rotated KV cache. Explicitly setting rotation to `none` with `auto` selects BF16. |
| `--kv-cache-rotation none\|qk\|v\|qkv` | Native CUDA uses full-head `qkv` rotation for INT8 and `none` for BF16. The default follows the selected precision. |
| `--speculative mtp\|none` | Default `mtp`. If the GGUF has no NextN draft block, Shifter warns at startup and uses standard decode. Use `none` to disable MTP explicitly. |
| `--speculative-tokens N` | MTP draft depth from 1 to 5; default 3. |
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
`assistant` roles and text content. Both accept the request-side options in
the generation table, `n: 1`, and `include_performance: true` for Shifter
timings. Use `stream_options: {"include_usage": true}` with streaming to
receive token counts. We cap JSON bodies at 16 MiB and open connections at 64. We use a 15-second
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
| `scheduling.{max_sequences,max_batch_tokens,prefill_chunk_size,chunked_prefill}` | Slot and token limits from the scheduling table. `chunked_prefill: false` corresponds to `--no-chunked-prefill`. |
| `kv_cache.{dtype,rotation}` | Same KV settings as the CLI. The profile also accepts `hadamard` as the INT8 full-head rotation spelling. |
| `speculative.{method,max_tokens,mtp_draft_head,mtp_draft_arithmetic}` | MTP options from the scheduling table. `max_tokens` in this section means draft depth and also accepts `auto`. |
| `defaults`, `locks` | Default generation settings and the keys that callers cannot override. Put locked keys in `defaults` too. |
| `virtual_models` | Map public model IDs to entries with a `logical_model` target and optional generation defaults. Prefix an override key with `_` to lock it for that virtual model. |
| `device` | CUDA device index, default `0`. |
| `cuda_graphs` | Enable CUDA graph replay, default `true`. |

## Splitting layers across two GPUs (experimental)

A dense Qwen3.5 checkpoint that does not fit one GPU can run with its text
layers split between two devices. The first device runs the leading layers,
the second device runs the remaining layers, and the hidden state crosses the
boundary once per forward pass. Each device keeps the KV cache and recurrent
state of its own layers.

| Environment variable | Meaning |
|---|---|
| `SHIFTER_TAIL_DEVICE` | CUDA index of the second device. Unset runs on one device as before. |
| `SHIFTER_TAIL_FIRST_LAYER` | Index of the first text layer placed on the second device. Required with `SHIFTER_TAIL_DEVICE`. |
| `SHIFTER_TAIL_TABLES` | When set, the token embedding and output head also live on the second device, which leaves room for more layers on the first one. |
| `SHIFTER_HOST_CONTEXT_BYTES` | Size of the pinned host Context buffer. WSL2 rejects a single pinned allocation of 8 GB or more, so set `0` there. |

```sh
SHIFTER_TAIL_DEVICE=1 SHIFTER_TAIL_FIRST_LAYER=52 SHIFTER_TAIL_TABLES=1   shifter-runtime serve -m ./models/model.gguf --context-size 30720   --speculative none --max-batch-tokens 2048
```

The split requires `--speculative none`, runs without CUDA graphs, and serves
text only. Put as many layers as fit on the faster device. When the two GPUs
belong to different families, build with a `CMAKE_CUDA_ARCHITECTURES` value
that both can run.
