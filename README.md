<p align="center">
  <img alt="Qwen4-35B-A3B on one NVIDIA DGX Spark, v1.6.0: 103 tok/s on agent turns, 3.15x faster than v1.0.0 with the same quality (v1.0.0 32.8 tok/s, this recipe 103.3 tok/s). 92 tok/s on prose and 109 tok/s on code at temperature 0, 288 tok/s total across 8 concurrent requests." src="media/header.jpg">
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> · <a href="#speed">Speed</a> · <a href="#quality">Quality</a> · <a href="#fast-mode-hibana-opt-in">Fast mode</a> · <a href="CHANGELOG.md">Changelog</a>
</p>

# Qwen4-35B-A3B on a Single NVIDIA DGX Spark

<p align="center">
  <a href="https://x.com/iamprestonlogan"><img alt="Follow @iamprestonlogan on X" src="https://img.shields.io/badge/Follow-%40iamprestonlogan-000000?style=for-the-badge&logo=x&logoColor=white"></a>
</p>

Serve [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
(35B total, 3B active MoE, natively multimodal, 262K context) on **one NVIDIA
DGX Spark (GB10, Grace Blackwell, 128 GB unified memory)** with vLLM, exposed as
an OpenAI-compatible API.

Verified working: chat with thinking on/off, tool calls with round trip, SSE
streaming, and image input. Release history is in the [changelog](CHANGELOG.md).

## Speed

Output tokens per second for the current release (v1.6.0), one request at a time unless noted. v1.0.0 is the minimal recipe
that serves the original checkpoint with no speedups.

| Workload | Settings | This recipe | v1.0.0 | Speedup |
|---|---|---:|---:|---:|
| Agent turns | Sampled, thinking on, tool calls | **103.3** | 32.8 | 3.15× |
| Prose | Temperature 0 | **91.6** | 33.5 | 2.73× |
| Code | Temperature 0 | **109.1** | 33.3 | 3.28× |
| Prose about an image | Temperature 0 | **101.8** | 33.2 | 3.07× |
| Prose | Sampled, temperature 1.0 | **84.7** | 32.7 | 2.59× |
| Code | Sampled, temperature 1.0 | **100.3** | 32.6 | 3.08× |
| Prose about an image | Sampled, temperature 1.0 | **98.8** | 32.0 | 3.09× |
| 4 requests at once | Sampled, total of all 4 | **212.5** | 110.9 | 1.92× |
| 8 requests at once | Sampled, total of all 8 | **288.4** | 172.2 | 1.67× |
| 4K-token prompt | Sampled | **140.1** | not measured | |
| 32K-token prompt | Sampled | **115.3** | not measured | |
| 100K-token prompt | Sampled | **101.2** | not measured | |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/speed-chart-dark.png">
  <img alt="Bar chart of output tokens per second on one DGX Spark, v1.0.0 then this recipe (v1.6.0). Agent turns, sampled with tools, 32.8 and 103.3. English prose 33.5 and 91.6. Code 33.3 and 109.1. Prose about an image 33.2 and 101.8. 4 requests at once, total, 110.9 and 212.5. 8 requests at once, total, 172.2 and 288.4." src="media/speed-chart-light.png">
</picture>

## Quality

Quality must never drop below v1.0.0, which serves the original checkpoint
unchanged. This recipe matches or beats it on every fixed test.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/quality-chart-dark.png">
  <img alt="Bar chart of quality tests passed, v1.0.0 then this recipe (v1.6.0). 60-step chain 10 of 10 and 10 of 10. Math 5 of 5 and 5 of 5. Code 3 of 4 and 3 of 4. Tool calls 5 of 6 and 6 of 6. Long-context needle 3 of 3 and 3 of 3. 300-item list copy 6 of 10 and 8 of 10." src="media/quality-chart-light.png">
</picture>

<details><summary><b>How these were measured</b></summary>

Frozen, hash-checked bench in `bench/` (`FREEZE.sha256`), same Spark,
2026-12-04, after a cold restart. Prose, code and image: `bench_quick.py`,
first turn, median of runs. Agent turns: `bench_realistic.py`, multi-turn with
tool calls (8 of 8 valid). Concurrency and long prompts: `bench_matrix.py`,
reporting the API's actual prompt length; every long-context needle was
found. Quality: graded gate v2 (`gate_quality.py`), 10 sampled runs for the
chain and list tests, compared against a fresh v1.0.0 run; 0 thinking loops in
38 runs for both. Chart sources: `media/*.html`.
</details>

## Quickstart

```bash
cp .env.example .env   # optional; defaults work without edits
./start.sh             # fetch the drafter if needed, then start Compose
./tools/check.py       # verify every capability, exits nonzero on failure
```

The server listens on `http://127.0.0.1:8000/v1` (change `PORT` in `.env`).

The recipe serves the stock RadixArk snapshot directly; all weight
quantization happens online at load time, so no derived checkpoint is written
to disk. The first start downloads the pinned DFlash2 drafter
(`RadixArk/Qwen4-35B-A3B-Dflash2`, about 0.8 GB) into `HF_CACHE` unless it is
already cached. Set `HF_HUB_OFFLINE=1` to run offline from a complete cached
snapshot.

## Fast mode (Hibana, opt-in)

`MODE=fast` serves the same model with the [Hibana](https://github.com/sharar-project/hibana)
engine instead of vLLM, with the routed experts at 3 bits. It is roughly
1.6x faster on agent turns, at the cost of a different engine and a small
quality tradeoff on long exact copying.

```bash
echo MODE=fast >> .env
./start.sh              # clone Hibana, fetch the 3-bit experts, start, wait for health
./tools/check.py
./tools/stop-fast.sh    # stop fast mode
```

What it installs, all pinned:

- Hibana from the fork [prestonlogan/hibana](https://github.com/prestonlogan/hibana)
  at `88815b3` (Qwen4 support on top of upstream), into `~/.cache/qwen4-hibana/hibana`
  with `uv sync`. Needs `uv`, `git` and the CUDA 13 toolkit in `/usr/local/cuda`;
  the first start compiles kernels for a few minutes.
- The 3-bit routed experts, [prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana](https://huggingface.co/prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana)
  at `4c786e3` (about 13 GB, GPTQ-calibrated). Everything else (trunk,
  attention, vision, drafter) comes from the stock RadixArk checkpoints in your
  `HF_CACHE`, shared with standard mode.
- Settings in `tools/hibana-fast.env`: Hibana's `fast` profile, DFlash2
  drafting plus n-gram drafts, NVFP4 trunk, NVFP4 KV cache, vision on.

The API is the same: OpenAI-compatible on `PORT`, model name `SERVED_MODEL_NAME`.
Standard mode and fast mode refuse to start while the other is running.

| | Standard (v1.6.0, vLLM) | Fast (Hibana) |
|---|---:|---:|
| Agent turns, sampled with tools | 103.3 | **168.6** |
| Prose, temperature 0 | 91.6 | **118.6** |
| Code, temperature 0 | 109.1 | **178.3** |
| Prose about an image, temperature 0 | 101.8 | **129.6** |
| Quality gate v2 (v1.0.0: 32/38) | 35/38 | 34/38 |
| 60-step chain | 10/10 | 10/10 |
| 300-item list copy | 8/10 | **6/10** |
| Thinking loops | 0 | 0 |

Fast mode passes the same rule as every release: it is not below v1.0.0 on
the frozen gate. Its weak spot is copying very long lists exactly (6 of 10,
the same as v1.0.0, down from 8 of 10 in standard mode), which comes from the
3-bit experts. Prefill runs at about 5,300 tokens/s (a 128K prompt takes about
24 s).

These numbers were measured with the same frozen `bench/` on a DGX Spark
lent by the Hibana team, 2026-12-07 (agent turns: median of 3 cold boots).
A fresh install on a second DGX Spark (2026-12-07, clean clone, `MODE=fast`)
passed all 9 `tools/check.py` checks and measured agent turns 174.2 tok/s
(8/8 tool calls, 0 degenerated), prose / code / image 128.9 / 203.5 / 137.5
tok/s at temperature 0; the table keeps the lower first-Spark numbers. Thanks to the Hibana team at sharar-project
for the engine and the hardware.

## Settings

All knobs live in `.env`.

**Speculative decoding** (`SPECULATIVE_CONFIG`). Empty by default, which uses
the pinned DFlash2 drafter proposing 3 tokens per round:

```json
{"method":"dflash","model":"<DFLASH_MODEL>","num_speculative_tokens":3,"draft_sample_method":"probabilistic","rejection_sample_method":"block","draft_lm_head_quantization":"fp8","quantization_config":{"targets":{"re:.*\\.mlp\\.(gate_up_proj|down_proj)$":"nvfp4_weight_only","re:.*\\.fc$":"nvfp4_weight_only"}}}
```

To use the model's built-in MTP head instead (no drafter download):

```json
{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}
```

Set `SPECULATIVE_CONFIG=off` to disable speculation, or pass your own JSON.

**Online weight quantization** (`TARGET_QUANTIZATION_CONFIG`). Empty by
default, which applies Marlin NVFP4 weight-only to the 60 GDN and 80 shared
expert projections and FP8 per-channel to the 20 attention projections (the
indexer stays BF16):

```json
{"targets":{"re:.*\\.linear_attn\\.(in_proj_qkvz|out_proj)$":"nvfp4_weight_only","re:.*\\.mlp\\.shared_expert\\.(gate_up_proj|down_proj)$":"nvfp4_weight_only","re:.*\\.self_attn\\.(qkv_proj|o_proj)$":"fp8_per_channel"}}
```

Set it to `off` to load the checkpoint weights unchanged. `GDN_FP8=1` builds
and serves the older offline block-FP8 GDN checkpoint (v1.5.0 and earlier)
instead.

**MoE backend** (`MOE_BACKEND`). `marlin` by default (W4A16 experts). Set
`auto` to let vLLM choose.

**Prefix caching** (`ENABLE_PREFIX_CACHING`). On by default; set `0` to turn
it off.

Setting `SPECULATIVE_CONFIG=off`, `TARGET_QUANTIZATION_CONFIG=off`,
`MOE_BACKEND=auto` and `ENABLE_PREFIX_CACHING=0` gives the v1.0.0 settings.

The default KV cache holds 1,893,582 tokens, about 7.2 full 262K contexts.

## Exact versions and pins

| Component | Pin |
|---|---|
| Image | `vllm/vllm-openai:qwen4-arm64-cu132` |
| Image digest | `sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67` |
| Model | `RadixArk/Qwen4-35B-A3B-NVFP4` @ `7d83fac3c8f038eebf69d6373e332853fb5001a7` |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` @ `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |
| vLLM | `0.1.dev26393+gf247de72b` |
| PyTorch | 2.14.0+cu132 |
| CUDA | 13.2 |
| FlashInfer | 0.7.6 |
| Triton | 3.8.0 |
| Transformers | 5.24.1 |
| fastsafetensors | 0.5.0 |
| GPU | NVIDIA GB10, compute capability 12.1 (SM121) |
| Host driver / kernel | NVIDIA 580.178.04 / Linux 7.0.0-1025-nvidia (aarch64) |

`vllm/vllm-openai:qwen4` on arm64 resolves to the same digest; this recipe pins
the explicit `-arm64-cu132` tag plus digest anyway.

## API examples

### Chat, thinking on (default)

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": "What is 17*23?"}],
  "max_tokens": 256
}'
```

Reasoning returns in `reasoning_content`; the answer returns in `content`.

### Thinking off

Either of these works:

```jsonc
{"chat_template_kwargs": {"enable_thinking": false}}
{"reasoning_effort": "none"}
```

### Tool calling

```jsonc
{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": "Schedule a dentist appointment on 2026-12-10 at 3pm."}],
  "tools": [{"type": "function", "function": {
    "name": "create_event",
    "description": "Create a calendar event",
    "parameters": {"type": "object",
      "properties": {"title": {"type": "string"}, "date": {"type": "string"}, "time": {"type": "string"}},
      "required": ["title", "date"]}}}],
  "tool_choice": "auto"
}
```

`--enable-auto-tool-choice --tool-call-parser qwen4` is enabled by default.

### Image input

```jsonc
{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}},
    {"type": "text", "text": "Describe this image."}
  ]}]
}
```

Pass images as inline base64 `data:` URLs for offline and local use.

## GB10 unified memory safety

The GB10 has 128 GB of memory shared between CPU and GPU. Loading a 44 GB
checkpoint fills the page cache and can drive `MemFree` low enough to hard
freeze the host even while `MemAvailable` still looks fine. This recipe
therefore:

- refuses `GPU_MEMORY_UTILIZATION > 0.68` in `start.sh` (set `ALLOW_HIGH_UTIL=1`
  to override at your own risk; the default is 0.60)
- drops the Linux page cache before boot via `docker run --rm --privileged
  busybox:1` (no sudo needed; `docker pull busybox:1` once enables it)
- defaults `ENGRAM_DISK_OFFLOAD=true` so the PLE (engram) embedding table lives
  on host RAM and may spill to disk rather than GPU memory
- uses a BF16 main KV cache: `nvfp4` KV needs CAKE QSA kernels that are not
  built for sm_121a in this image, so `KV_CACHE_DTYPE=auto` (BF16) plus a bf16
  sparse-indexer cache is the supported combination

## Layout

- `compose.yaml`, `.env`, `.env.example`: the recipe and every knob
- `start.sh`: guarded one-command start
- `tools/serve.sh`: maps env vars to `vllm serve` flags
- `tools/prepare-gdn-fp8.sh`, `tools/quantize_trunk_fp8.py`: build the optional offline GDN FP8 checkpoint (`GDN_FP8=1`)
- `tools/health.sh`: container healthcheck
- `tools/fast-mode.sh`, `tools/stop-fast.sh`, `tools/hibana-fast.env`: opt-in fast mode (Hibana)
- `tools/check.py`: stdlib-only functional verification
- `bench/`: frozen, hash-checked benchmark and quality gates
- `media/`: header image and speed and quality charts (chart HTML sources, PNG/JPEG outputs)
- `CHANGELOG.md`: release notes with measured numbers

## Follow along

Star or watch this repo for updates. My earlier recipe for the same hardware:
[Qwen3.8-Flash-Next on a Single DGX Spark](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast).

---

Keywords: Qwen4, Qwen4-35B, Qwen4-35B-A3B, Qwen 4, DGX Spark, NVIDIA DGX Spark, single DGX Spark, GB10, Grace Blackwell, local LLM, MoE, multimodal, NVFP4, Docker, OpenAI-compatible API, inference recipe.
