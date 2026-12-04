<p align="center">
  <img alt="Qwen4-35B-A3B on one NVIDIA DGX Spark, v1.1.0: 52 tok/s on agent turns, 1.58x faster than v1.0.0 with the same quality (v1.0.0 32.8 tok/s, this recipe 51.7 tok/s). 49 tok/s on prose and 53 tok/s on code at temperature 0, 210 tok/s total across 8 concurrent requests." src="media/header.jpg">
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> · <a href="#speed-measured-on-the-recipe-defaults">Speed</a> · <a href="CHANGELOG.md">Changelog</a>
</p>

# Qwen4-35B-A3B on a Single NVIDIA DGX Spark

<p align="center">
  <a href="https://x.com/iamprestonlogan"><img alt="Follow @iamprestonlogan on X" src="https://img.shields.io/badge/Follow-%40iamprestonlogan-000000?style=for-the-badge&logo=x&logoColor=white"></a>
</p>

**v1.1.0**: serve [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
(35B total, 3B active MoE, natively multimodal, 262K context) on **one NVIDIA
DGX Spark (GB10, Grace Blackwell, 128 GB unified memory)** with vLLM, exposed as
an OpenAI-compatible API.

Verified working: chat with thinking on/off, tool calls with round trip, SSE
streaming, and image input.

v1.1.0 turns on the model's built-in MTP head for speculative decoding: about
**1.58x faster** than v1.0.0 on realistic agent turns (51.7 vs 32.8 tok/s), with
the same quality and effectively identical outputs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/speed-chart-dark.png">
  <img alt="Bar chart of output tokens per second on one DGX Spark, v1.0.0 then v1.1.0. English prose 33.5 and 49.0. Code 33.3 and 52.8. Prose about an image 33.2 and 50.7. Agent turns, sampled with tools, 32.8 and 51.7. 229K-token prompt 31.0 and 46.3. 4 requests at once, total, 110.9 and 137.8. 8 requests at once, total, 172.2 and 209.6." src="media/speed-chart-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/quality-chart-dark.png">
  <img alt="Bar chart of quality tests passed, v1.0.0 then v1.1.0. 60-step chain 3 of 3 and 3 of 3. Math 5 of 5 and 5 of 5. Code 3 of 4 and 3 of 4. Tool calls 5 of 6 and 6 of 6. Long-context needle 3 of 3 and 3 of 3. 300-item list copy 0 of 3 and 0 of 3." src="media/quality-chart-light.png">
</picture>

## Quickstart

```bash
cp .env.example .env   # optional; defaults are already sane
./start.sh             # freeze protection + docker compose up -d --wait
./tools/check.py       # verifies every capability, exits nonzero on failure
```

Equivalent without the helper: `docker compose up -d --wait`.

The server listens on `http://127.0.0.1:8000/v1` (change `PORT` in `.env`).
On first boot it loads the pinned local snapshot path from `.env`
(`MODEL_PATH`) if present, otherwise `MODEL_ID` + `MODEL_REVISION` (downloaded
unless `HF_HUB_OFFLINE=1`).

## Speed (measured on the recipe defaults)

| Metric | v1.0.0 | v1.1.0 |
|---|---|---|
| Decode, greedy (prose / code / image) | 33.5 / 33.3 / 33.2 tok/s | **49.0 / 52.8 / 50.7 tok/s** |
| Decode, sampled T=1.0 (prose / code / image) | 32.7 / 32.6 / 32.0 tok/s | **45.6 / 47.3 / 48.9 tok/s** |
| Realistic agent turns (sampled, thinking on, tools) | 32.76 tok/s | **51.72 tok/s** |
| 9.2K / 73K / 229K-token prompt | 32.7 / 32.6 / 31.0 tok/s | **53.1 / 49.6 / 46.3 tok/s** |
| 4 / 8 requests at once, total | 110.9 / 172.2 tok/s | **137.8 / 209.6 tok/s** |
| MTP draft acceptance | n/a | 90.4% |
| GPU KV cache capacity | 2,078,574 tokens (45.09 GiB) | 1,752,706 tokens (43.37 GiB) |
| Tool call success | 8/8 | 8/8 |
| Cold boot to `/health` 200 | ~2 min (warm kernel caches) | ~2 min |

<details><summary><b>Method</b></summary>

Frozen, hash-checked bench in `bench/` (`FREEZE.sha256`), same Spark,
2026-12-03 and 2026-12-04. Quick bench (`bench_quick.py`): first turn, medians,
cold start. Realistic bench (`bench_realistic.py`, the promotion metric):
sampled, thinking on, multi-turn agent turns with tool calls. Long-context and
concurrent numbers: `bench_matrix.py`, sampled. Quality: `gate_quality.py`;
lossless check: `gate_lossless.py` (greedy outputs on 8 fixed prompts match
v1.0.0 except the random tool-call id). Chart sources: `media/*.html`.
</details>

### Speculative decoding knob

MTP is on by default (`SPECULATIVE_CONFIG` empty in `.env`, which means
`{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}`).
Set `SPECULATIVE_CONFIG=off` to get the v1.0.0 behavior, or pass your own JSON.
MTP costs about 325K tokens of KV cache capacity; 1.75M tokens is still 6.7x a
full 262K context.

## Exact versions and pins

| Component | Pin |
|---|---|
| Image | `vllm/vllm-openai:qwen4-arm64-cu132` |
| Image digest | `sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67` |
| Model | `RadixArk/Qwen4-35B-A3B-NVFP4` @ `7d83fac3c8f038eebf69d6373e332853fb5001a7` |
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
