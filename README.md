# Qwen4-35B-A3B on a Single NVIDIA DGX Spark

<p align="center">
  <a href="https://x.com/iamprestonlogan"><img alt="Follow @iamprestonlogan on X" src="https://img.shields.io/badge/Follow-%40iamprestonlogan-000000?style=for-the-badge&logo=x&logoColor=white"></a>
</p>

**v1.0.0**: serve [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
(35B total, 3B active MoE, natively multimodal, 262K context) on **one NVIDIA
DGX Spark (GB10, Grace Blackwell, 128 GB unified memory)** with vLLM, exposed as
an OpenAI-compatible API.

Verified working: chat with thinking on/off, tool calls with round trip, SSE
streaming, and image input.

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

| Metric | Value |
|---|---|
| Cold boot to `/health` 200 | ~2 min (warm kernel caches) |
| GPU KV cache capacity | 2,078,574 tokens (45.09 GiB, BF16) |
| Decode, greedy (median) | 33.2 to 33.5 tok/s |
| Decode, sampled T=1.0 (median) | 32.0 to 32.7 tok/s |
| Agent trajectory decode (median) | 32.76 tok/s |
| TTFT (short prompt) | 0.072 to 0.144 s |
| Tool call success | 8/8 |
| Degenerated runs | 0 |

All numbers come from measured runs on a DGX Spark; see `CHANGELOG.md` for the
method.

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
- `CHANGELOG.md`: release notes with measured numbers

## Follow along

Star or watch this repo for updates. My earlier recipe for the same hardware:
[Qwen3.8-Flash-Next on a Single DGX Spark](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast).

---

Keywords: Qwen4, Qwen4-35B, Qwen4-35B-A3B, Qwen 4, DGX Spark, NVIDIA DGX Spark, single DGX Spark, GB10, Grace Blackwell, local LLM, MoE, multimodal, NVFP4, Docker, OpenAI-compatible API, inference recipe.
