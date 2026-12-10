<p align="center">
  <img alt="Qwen4-35B-A3B on one NVIDIA DGX Spark, v1.8.0: 196 tok/s on agent turns in fast mode, 5.98x faster than v1.0.0 (v1.0.0 32.8 tok/s, standard mode 106.5 tok/s, fast mode 195.8 tok/s). Fast mode: 140 tok/s on prose and 175 tok/s on code at temperature 0, 320 tok/s total across 8 concurrent requests." src="media/header.jpg">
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

Two modes: **standard** (vLLM, the default) and opt-in **[fast mode](#fast-mode-hibana-opt-in)** (Hibana engine, 3-bit experts, up to 6x v1.0.0).

Verified working in both: chat with thinking on/off, tool calls with round trip, SSE
streaming, and image input. Release history is in the [changelog](CHANGELOG.md).

## Speed

Output tokens per second, one request at a time unless noted. Both modes are
new in v1.8.0. v1.0.0 is the minimal
recipe that serves the original checkpoint with no speedups. Speedups are
fast mode vs v1.0.0.

| Workload | Settings | Fast mode | Standard | v1.0.0 | Speedup |
|---|---|---:|---:|---:|---:|
| Agent turns | Sampled, thinking on, tool calls | **195.8** | 106.5 | 32.8 | 5.98× |
| Prose | Temperature 0 | **140.5** | 95.4 | 33.5 | 4.20× |
| Code | Temperature 0 | **175.2** | 120.4 | 33.3 | 5.27× |
| Prose about an image | Temperature 0 | **151.5** | 106.0 | 33.2 | 4.56× |
| Prose | Sampled, temperature 1.0 | **131.1** | 87.8 | 32.7 | 4.01× |
| Code | Sampled, temperature 1.0 | **193.5** | 105.1 | 32.6 | 5.93× |
| Prose about an image | Sampled, temperature 1.0 | **138.8** | 109.9 | 32.0 | 4.34× |
| 4 requests at once | Sampled, total of all 4 | **235.6** | 219.0 | 110.9 | 2.12× |
| 8 requests at once | Sampled, total of all 8 | **320.3** | 293.2 | 172.2 | 1.86× |
| 4K-token prompt | Sampled | **237.4** | 157.3 | not measured |  |
| 32K-token prompt | Sampled | **171.5** | 110.3 | not measured |  |
| 100K-token prompt | Sampled | **144.7** | 107.4 | not measured |  |

Fast mode now leads on every row, including 8 requests at once (v1.7.0 fast
mode was slower there than standard mode).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/speed-chart-dark.png">
  <img alt="Bar chart of output tokens per second on one DGX Spark: v1.0.0, standard mode, fast mode. Agent turns 32.8, 106.5, 195.8. English prose 33.5, 95.4, 140.5. Code 33.3, 120.4, 175.2. Prose about an image 33.2, 106.0, 151.5. 4 requests at once, total, 110.9, 219.0, 235.6. 8 requests at once, total, 172.2, 293.2, 320.3." src="media/speed-chart-light.png">
</picture>

## Quality

Standard mode must never drop below v1.0.0, which serves the original
checkpoint unchanged, and it matches or beats it on every fixed test. Fast mode
beats v1.0.0 on tool calls and the 300-item list copy and ties on the 60-step
chain, math, code and the long-context needle. v1.7.0 fast mode scored 4 of 4
on code and 31 of 40 on the list copy; v1.8.0 scores 3 of 4 and 28 of 40, still
at or above v1.0.0.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/quality-chart-dark.png">
  <img alt="Bar chart of quality tests passed: v1.0.0, standard mode, fast mode. 60-step chain 10 of 10 for all. Math 5 of 5 for all. Code 3 of 4, 4 of 4, 3 of 4. Tool calls 5 of 6, 6 of 6, 6 of 6. Long-context needle 3 of 3 for all. 300-item list copy 6 of 10, 8 of 10, 28 of 40." src="media/quality-chart-light.png">
</picture>

<details><summary><b>How these were measured</b></summary>

Frozen, hash-checked bench in `bench/` (`FREEZE.sha256`), after a cold
restart: v1.0.0 (2026-12-04) and standard mode (2026-12-05) on one Spark, fast
mode (2026-12-09) on a second DGX Spark lent by the Hibana team, with the same
bench files (hashes match). Prose, code and image: `bench_quick.py`,
first turn, median of runs. Agent turns: `bench_realistic.py`, multi-turn with
tool calls (8 of 8 valid). Concurrency and long prompts: `bench_matrix.py`,
reporting the API's actual prompt length; every long-context needle was
found. Quality: graded gate v2 (`gate_quality.py`), 10 sampled runs for the
chain and list tests, compared against a fresh v1.0.0 run; 0 thinking loops in
38 runs for all three. Fast mode's list copy adds 30 more runs (seeds 810-839)
to the gate's 10, so its result covers 40 runs; 2 of the 40 looped. Fast-mode long-prompt rows are labeled by the
bench's target size: Hibana reports about twice as many prompt tokens as
vLLM for the same text. Chart sources: `media/*.html`.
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
engine instead of vLLM, with the routed experts at 3 bits. It is about
1.84x faster than standard mode on agent turns (196 vs 106 tok/s) and about
1.3x to 1.8x faster on single requests, at the cost of a different engine.

```bash
echo MODE=fast >> .env
./start.sh              # clone Hibana, fetch the 3-bit experts, start, wait for health
./tools/check.py
./tools/stop-fast.sh    # stop fast mode
```

What it installs, all pinned:

- Hibana from the fork [prestonlogan/hibana](https://github.com/prestonlogan/hibana)
  at `4073e1f` (Qwen4 support on top of upstream), into `~/.cache/qwen4-hibana/hibana`
  with `uv sync`. Needs `uv`, `git` and the CUDA 13 toolkit in `/usr/local/cuda`;
  the first start compiles kernels for a few minutes.
- The 3-bit routed experts, [prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana](https://huggingface.co/prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana)
  at `4c786e3` (about 13 GB, GPTQ-calibrated). Everything else (trunk,
  attention, vision, drafter) comes from the stock RadixArk checkpoints in your
  `HF_CACHE`, shared with standard mode.
- Settings in `tools/hibana-fast.env`: Hibana's `fast` profile, DFlash2
  drafting plus n-gram drafts, NVFP4 trunk, NVFP4 KV cache, vision on, and
  exact verification of sampled drafts (`HIBANA_ACCEPT_SOFT=0`). The `fast`
  profile's default soft acceptance was about 20% faster on agent turns but
  dropped the 300-item list copy to 21 of 40. The expert budget (`HIBANA_MOE_BUDGET`)
  lets a decode pass skip low-ranked experts, so output is close to, not
  identical with, full routing.
- Optional prose and image profile, `tools/hibana-fast-prose.env`: adds
  sibling-leaf tree verification and a smaller expert budget (16:64). On the
  same bench: prose 158 / 147 tok/s (temperature 0 / sampled), code 200 at
  temperature 0, sampled image 166 (mean of 16 runs), but agent turns 173
  instead of 196, and output moves a little further from full routing. Start it with
  `HIBANA_CONFIG_FILE=tools/hibana-fast-prose.env ./start.sh`.

The API is the same: OpenAI-compatible on `PORT`, model name `SERVED_MODEL_NAME`.
Standard mode and fast mode refuse to start while the other is running.

Speed and quality for both modes are in [Speed](#speed) and [Quality](#quality).
Tradeoffs to know:

- **Long list copy is good, not perfect.** On the 300-item list copy, fast
  mode passed 28 of 40 runs (70%), above v1.0.0's 6 of 10 and below standard
  mode's 8 of 10, and 2 of those 40 runs fell into a repeat loop.
- **Code at temperature 0 is slower than v1.7.0** (175 vs 204 tok/s); sampled
  code is faster (193 vs 144).
- **Different engine.** Hibana is not vLLM: the API is the same, but flags,
  logs and edge cases differ. Hibana reports about twice as many prompt tokens
  in `usage` as vLLM for the same text.

Fast mode passed all 9 `tools/check.py` checks from a fresh clone on two Sparks.
Thanks to the Hibana team at sharar-project for the engine and for lending the
Spark the mode was first built and measured on.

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

With the default FP8 KV cache, DFlash2 boots only at 3 draft tokens per round.
Other values such as 8 stop at startup with `QSA ring capacity 12 must divide
the attention block size 2240`. To run 8, also set `KV_CACHE_DTYPE=auto` (BF16
KV, the v1.7.0 setting), which booted and ran cleanly in testing.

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

**Shell overrides.** Variables set in your shell win over `.env`, so
`SPECULATIVE_CONFIG=off ./start.sh` works without editing the file.
`EXTRA_VLLM_ARGS` is split like a shell command line, so quote JSON values
that contain spaces.

**Repeatability at temperature 0.** Standard mode does not repeat bit-exact at
`temperature: 0`, with or without the drafter. Two runs of the same 8 fixed
prompts differed on 7 to 8 of them in every setup tested: drafter on or off,
and `VLLM_MARLIN_USE_ATOMIC_ADD` at 1 (default) or 0, even on the same server
with no restart. The drafter is not the cause, so a temperature-0 comparison
of drafter on vs off can't show whether the drafter changes output.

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
- `tools/fast-mode.sh`, `tools/stop-fast.sh`, `tools/hibana-fast.env`, `tools/hibana-fast-prose.env`: opt-in fast mode (Hibana)
- `tools/check.py`: stdlib-only functional verification
- `bench/`: frozen, hash-checked benchmark and quality gates
- `media/`: header image and speed and quality charts (chart HTML sources, PNG/JPEG outputs)
- `CHANGELOG.md`: release notes with measured numbers

## Follow along

Star or watch this repo for updates. My earlier recipe for the same hardware:
[Qwen3.8-Flash-Next on a Single DGX Spark](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast).

---

Keywords: Qwen4, Qwen4-35B, Qwen4-35B-A3B, Qwen 4, DGX Spark, NVIDIA DGX Spark, single DGX Spark, GB10, Grace Blackwell, local LLM, MoE, multimodal, NVFP4, Docker, OpenAI-compatible API, inference recipe.
