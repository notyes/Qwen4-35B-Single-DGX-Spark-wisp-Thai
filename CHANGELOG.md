# Changelog

## v1.1.0 (2026-12-04)

MTP speculative decoding on by default: about 1.58x faster on realistic agent
turns, same quality.

- New `SPECULATIVE_CONFIG` knob (`.env`, `compose.yaml`, `tools/serve.sh`).
  Empty = `{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}`
  using the checkpoint's built-in 1-layer MTP head; `off` disables it; any
  other value is passed verbatim. Nothing else changed.
- Frozen benchmark and quality gates added in `bench/`; charts in `media/`.

Measured on the recipe defaults (frozen bench, hash-verified, 2026-12-04, same
Spark as v1.0.0):

- Realistic agent turns (sampled, thinking on, tools): 51.72 tok/s (sd 0.90),
  up from 32.76 (+58%), reproduced after a cold start. Tool calls 8/8.
- Quick bench, greedy: 48.96 prose, 52.78 code, 50.71 image (from 33.45,
  33.27, 33.22). Sampled: 45.61 prose, 47.28 code, 48.88 image.
- Long prompts: 53.12 tok/s at 9.2K tokens, 49.57 at 73K, 46.28 at 229K.
- Concurrency (sampled): 137.77 tok/s total at 4 requests, 209.59 at 8.
- MTP draft acceptance 90.4% (37,496 of 41,478).
- KV cache: 1,752,706 tokens (43.37 GiB), 6.69x concurrency at 262K.
- Quality (`gate_quality.py`): chain 3/3, math 5/5, code 3/4, tools 6/6 (v1.0.0
  5/6), needle 3/3, 300-item list 0/3 (same as v1.0.0), one flagged loop run
  (same as v1.0.0). Lossless check: greedy outputs on 8 fixed prompts match
  v1.0.0 except the random tool-call id.

## v1.0.0 (2026-12-03)

First working release: Qwen4-35B-A3B (RadixArk NVFP4 checkpoint, 44 GB) served on
one NVIDIA DGX Spark (GB10, 128 GB unified memory) with the pinned
`vllm/vllm-openai:qwen4-arm64-cu132` image.

- Docker Compose recipe (`compose.yaml`, `.env`, `start.sh`, `tools/serve.sh`,
  `tools/health.sh`, `tools/check.py`) with zero secrets and pinned image digest
  and model revision.
- Verified capabilities: chat with thinking on and off (both
  `chat_template_kwargs.enable_thinking: false` and `reasoning_effort: "none"`),
  tool calls with round trip, SSE streaming, and image input.
- PLE (engram) embeddings on host RAM with `disk_offload` enabled by default.
- GB10 freeze protection: `start.sh` refuses `GPU_MEMORY_UTILIZATION > 0.68`
  and drops the page cache before boot via `busybox:1 --privileged`.
- KV cache: BF16 main KV (`nvfp4` KV needs CAKE kernels not built for sm_121a),
  bf16 sparse-indexer KV.

Measured on the recipe defaults (frozen bench suite, hash-verified,
2026-12-03 on a DGX Spark):

- Startup: about 2 minutes from container start to `/health` 200 with warm
  kernel caches (Rust frontend serving, health latency ~20 microseconds).
- KV cache: 2,078,574 tokens (45.09 GiB, BF16), 7.93x concurrency at 262K ctx.
- Decode (bench_quick, median): 33.45 tok/s prose greedy, 33.27 code greedy,
  33.22 image greedy, 32.67 prose sampled, 32.63 code sampled, 32.03 image
  sampled. TTFT 0.072 to 0.144 s. Zero degenerated runs.
- Realistic agent trajectories (bench_realistic, median): 32.76 tok/s decode,
  8/8 tool calls, zero degenerated trajectories, turn-2 TTFT 0.245 s.
- Lossless reference outputs captured to `v1.0.0_lossless_ref.json`.
- The Rust frontend warns that `enable_auto_tool_choice` has no effect, but
  tool calls and the tool round trip pass anyway (the qwen4 parser handles
  them).
