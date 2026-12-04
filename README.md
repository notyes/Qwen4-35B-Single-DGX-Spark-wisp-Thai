<p align="center">
  <img alt="Qwen4-35B-A3B on one NVIDIA DGX Spark, v1.4.0: 71 tok/s on agent turns, 2.16x faster than v1.0.0 with the same quality (v1.0.0 32.8 tok/s, this recipe 70.9 tok/s). 63 tok/s on prose and 83 tok/s on code at temperature 0, 227 tok/s total across 8 concurrent requests." src="media/header.jpg">
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> · <a href="#speed-measured-on-the-recipe-defaults">Speed</a> · <a href="CHANGELOG.md">Changelog</a>
</p>

# Qwen4-35B-A3B on a Single NVIDIA DGX Spark

<p align="center">
  <a href="https://x.com/iamprestonlogan"><img alt="Follow @iamprestonlogan on X" src="https://img.shields.io/badge/Follow-%40iamprestonlogan-000000?style=for-the-badge&logo=x&logoColor=white"></a>
</p>

**v1.4.0**: serve [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
(35B total, 3B active MoE, natively multimodal, 262K context) on **one NVIDIA
DGX Spark (GB10, Grace Blackwell, 128 GB unified memory)** with vLLM, exposed as
an OpenAI-compatible API.

Verified working: chat with thinking on/off, tool calls with round trip, SSE
streaming, and image input.

v1.4.0 replaces native MTP=1 with the external
[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
drafter (`k=3`, block rejection) via a hash-checked startup patch
(`tools/apply_dflash2_taps.py`) that taps each target layer's mixed attention
input with zero extra hyper-connection compute. It reaches **70.89 tok/s**
after a cold restart on realistic agent turns (73.46 tok/s first screen),
**7.6% faster than v1.3.0** and **2.16x v1.0.0**, with **83.35 tok/s** greedy
code and **77.33 to 92.65 tok/s** on 4K to 100K long-context decode. Full fixed
quality passed against the v1.0.0 baseline (code 4/4, tools 6/6, needles 3/3,
0 loops).

v1.3.0 adds an FP8 copy of the MTP draft LM head, leaving the BF16 target
head unchanged. It reaches **65.89 tok/s** after a cold restart on
realistic agent turns, **12.7% faster than v1.2.0** and 2.01x v1.0.0. All fixed greedy model
payloads matched v1.2.0; the only raw difference was a generated tool-call
ID. The full fixed quality gate matched v1.2.0 as well.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/speed-chart-dark.png">
  <img alt="Bar chart of output tokens per second on one DGX Spark, v1.0.0, v1.1.0, v1.2.0, v1.3.0, then v1.4.0. English prose 33.5, 49.0, 53.3, 58.7, 62.9. Code 33.3, 52.8, 59.2, 66.0, 83.4. Prose about an image 33.2, 50.7, 57.5, 65.2, 70.6. Agent turns, sampled with tools, 32.8, 51.7, 58.5, 65.9, 70.9. 4 requests at once, total, 110.9, 137.8, 146.8, 152.1, 160.1. 8 requests at once, total, 172.2, 209.6, 224.2, 227.9, 226.8." src="media/speed-chart-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/quality-chart-dark.png">
  <img alt="Bar chart of quality tests passed, v1.0.0, v1.1.0, v1.2.0, v1.3.0, then v1.4.0. 60-step chain 3 of 3 for all. Math 5 of 5 for all. Code 3 of 4 for v1.0.0 to v1.3.0, 4 of 4 for v1.4.0. Tool calls 5 of 6, then 6 of 6 for the rest. Long-context needle 3 of 3 for all. 300-item list copy 0 of 3, 0 of 3, 1 of 3, 1 of 3, 0 of 3." src="media/quality-chart-light.png">
</picture>

## Quickstart

```bash
cp .env.example .env   # optional; defaults work without edits
./start.sh             # prepare GDN FP8 weights, then start Compose
./tools/check.py       # verify every capability, exits nonzero on failure
```

The first start builds a local derived checkpoint from the pinned RadixArk
snapshot using the recipe image and CPU only. It rewrites five shards, links
the untouched shards back to `HF_CACHE`, and caches the result in
`DERIVED_MODEL_CACHE` (`~/.cache/qwen4-vllm/derived` by default). Keep the
original Hugging Face snapshot available. Allow about 25 GiB of additional
disk space beyond the original checkpoint. `./start.sh` skips conversion
on subsequent starts.

For the v1.1.0 BF16-trunk behavior or a custom `MODEL_PATH`, set `GDN_FP8=0`
in `.env` and run `./start.sh`. If a conversion was interrupted, choose a
fresh `DERIVED_MODEL_CACHE` directory to retry without touching the
incomplete build or the source snapshot. Set `HF_HUB_OFFLINE=1` when using
a complete cached snapshot offline. Use `docker compose up -d --wait`
directly only after the derived checkpoint has been prepared, or with GDN
FP8 disabled.

The first start also downloads the pinned DFlash2 drafter
(`RadixArk/Qwen4-35B-A3B-Dflash2`, about 0.8 GB) into `HF_CACHE` unless it is
already cached.

The server listens on `http://127.0.0.1:8000/v1` (change `PORT` in `.env`).

## Speed (measured on the recipe defaults)

| Metric | v1.0.0 | v1.1.0 | v1.2.0 | v1.3.0 | v1.4.0 |
|---|---|---|---|---|---|
| Decode, greedy (prose / code / image) | 33.45 / 33.27 / 33.22 | 48.96 / 52.78 / 50.71 | 53.26 / 59.17 / 57.53 | 58.71 / 65.96 / 65.20 | **62.89 / 83.35 / 70.59 tok/s** |
| Decode, sampled T=1.0 (prose / code / image) | 32.67 / 32.63 / 32.03 | 45.61 / 47.28 / 48.88 | 50.78 / 55.16 / 55.86 | 57.16 / 61.93 / 60.29 | **58.49 / 71.44 / 74.09 tok/s** |
| Realistic agent turns (sampled, thinking on, tools) | 32.76 tok/s | 51.72 tok/s | 58.49 tok/s | 65.89 tok/s | **70.89 tok/s** |
| 4 / 8 requests at once, total | 110.86 / 172.20 | 137.77 / 209.59 | 146.83 / 224.20 | 152.05 / 227.93 | **160.09 / 226.76 tok/s** |
| GPU KV cache capacity (tokens) | 2,078,574 | 1,752,706 | 1,788,269 | 1,765,915 | **1,843,650** |
| Agent tool calls | 8/8 | 8/8 | 8/8 | 8/8 | **8/8** |

Matched uncached prompt lengths (decode tok/s; all needles found):

| Actual input tokens | v1.1.0 | v1.2.0 | v1.3.0 | v1.4.0 |
|---:|---:|---:|---:|---:|
| 4,008 | 52.09 | 59.55 | 64.35 | **92.65** |
| 32,004 | 48.69 | 59.36 | 60.72 | **82.22** |
| 99,949 | 48.53 | 58.08 | 61.53 | **77.33** |

<details><summary><b>Method</b></summary>

Frozen, hash-checked bench in `bench/` (`FREEZE.sha256`), same Spark,
2026-12-03 and 2026-12-04. Quick bench (`bench_quick.py`): first turn, medians,
cold start. Realistic bench (`bench_realistic.py`, the promotion metric):
sampled, thinking on, multi-turn agent turns with tool calls. Long-context and
concurrent numbers: `bench_matrix.py`, sampled, reporting the API's actual
prompt length. v1.2.0 scored 6/6 tools and 3/3 long-context needles, with
1/3 on the 300-item list copy (from 0/3) and zero flagged loops (from one).
The full GDN/QSA/shared-expert FP8 variant was rejected after repeated
unwanted tool calls; it is not the recipe default. Quality: `gate_quality.py`;
lossless check: `gate_lossless.py`. Against v1.0.0, v1.1.0 matched 2/8 raw
greedy outputs. In the v1.1.0 cold self-replay, 7/8 matched byte for byte;
the only difference was an opaque tool-call ID, not the name or arguments.
Chart sources: `media/*.html`.
</details>

### Speculative decoding knob

DFlash2 (`k=3`, block rejection) is on by default. Leaving `SPECULATIVE_CONFIG`
empty in `.env` resolves the pinned `RadixArk/Qwen4-35B-A3B-Dflash2` snapshot
and uses:

```json
{"method":"dflash","model":"<DFLASH_MODEL>","num_speculative_tokens":3,"draft_sample_method":"probabilistic","rejection_sample_method":"block"}
```

To use the v1.3.0 built-in MTP=1 head instead (no external drafter download),
set `SPECULATIVE_CONFIG` in `.env` to:

```json
{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}
```

Set `SPECULATIVE_CONFIG=off` to disable speculation independently of GDN
quantization, or pass your own JSON. To return to the v1.0.0 settings, disable
both speculation and `GDN_FP8`. The v1.4.0 KV pool (1,843,650 tokens) fits
about 7.0 full 262K contexts.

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
- `tools/prepare-gdn-fp8.sh`, `tools/quantize_trunk_fp8.py`: build the local GDN FP8 checkpoint
- `tools/health.sh`: container healthcheck
- `tools/check.py`: stdlib-only functional verification
- `bench/`: frozen, hash-checked benchmark and quality gates
- `media/`: header image and speed and quality charts (HTML sources, `render-header.sh`, PNG/JPEG outputs)
- `CHANGELOG.md`: release notes with measured numbers

## Follow along

Star or watch this repo for updates. My earlier recipe for the same hardware:
[Qwen3.8-Flash-Next on a Single DGX Spark](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast).

---

Keywords: Qwen4, Qwen4-35B, Qwen4-35B-A3B, Qwen 4, DGX Spark, NVIDIA DGX Spark, single DGX Spark, GB10, Grace Blackwell, local LLM, MoE, multimodal, NVFP4, Docker, OpenAI-compatible API, inference recipe.
