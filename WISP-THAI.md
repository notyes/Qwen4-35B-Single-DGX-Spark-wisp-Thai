# Wisp Thai for Preston vLLM (experimental)

This opt-in trial reads optional `wisp/local.env` or the older `.env.wisp`, never the regular Preston `.env` or sojufx files. It uses a separate container, port and workspace (default `~/preston-wisp`). Use `./run.sh` for Wisp Thai; `./start.sh` is Preston’s original launcher. Do not run two model servers simultaneously on one Spark. Wisp continues to use its pinned vLLM runtime, even when the regular Preston `.env` sets `MODE=fast`. That setting selects Hibana only for Preston's `./start.sh` and does not apply the Wisp Thai weights.

When switching modes, stop the current server first. Use `./.stop.sh` before starting either Preston mode. Before starting Wisp, stop Preston standard with `docker compose stop vllm`, or Preston fast with `./tools/stop-fast.sh`. Wisp refuses to start if Preston's Hibana PID file points to a live process; it does not stop Hibana itself. Preston's own scripts remain unchanged and do not check for the Wisp container.

## Prepare and run on the Spark

Prerequisites: Docker with Compose and NVIDIA Container Toolkit, Python 3.11+ with venv, Hugging Face `hf` CLI, Git, curl, Rust/Cargo with a working C build toolchain, and at least 110 GiB free before preparing. Pause inference during the CPU edit if memory is constrained.

```bash
bash wisp.sh prepare
bash wisp.sh config
./run.sh
curl -fsS http://127.0.0.1:18892/v1/models
python3 tools/check.py --url http://127.0.0.1:18892 --model Qwen4-35B-A3B-WispThai
```

`prepare` downloads the pinned RadixArk NVFP4 snapshot (~47 GB), builds the pinned Wisp tool, and fetches a ~9 MB calibration file and only the first 16 MiB of the source GGUF for tokenizer verification. It validates pinned inputs and creates separate weights with only the BF16 output head edited. It never overwrites the stock weights or an existing Wisp output. `./run.sh` selects Wisp Thai, downloads the pinned draft only if absent, and starts DFlash2 at 131,072 context. If this exact Wisp server is already running, it stops only that service once the draft files are ready. It never stops normal Preston or sojufx. Override the context with `WISP_CONTEXT=98304 ./run.sh` when needed. For the target-only smoke without a draft checkpoint, use `bash wisp.sh start` (16K by default).

```bash
bash wisp.sh logs
./.stop.sh
```

`start` checks known running Qwen4 containers, TCP port occupancy, checkpoint shard presence, and 100 GiB available RAM before starting. This is a conservative check, not a guarantee of capacity. It never stops other services or flushes host caches. Stop/log affect only the separate test Compose project. New Wisp container logs use Thailand time (ICT, UTC+7) without changing the host clock. The Wisp launcher drops successful Rust frontend `GET /health` (HTTP 200) lines before Docker stores them, without passing a vLLM CLI flag. Health checks, failed probes, other requests and throughput logs are unchanged. Previously stored log lines are not rewritten.

The default log viewer also hides these lines from historical logs. To keep successful probes after a restart, use `WISP_LOG_HEALTH=1 ./run.sh` and read with `bash wisp.sh logs --raw` or `docker logs`. This override is a shell variable, not an entry in the LAN settings file.

## Optional LAN access

Without a local config, Wisp listens on `127.0.0.1:18892`. For direct access from a trusted LAN, opt in once:

```bash
cp -n wisp/local.env.example wisp/local.env
bash wisp.sh config
```

The example sets `WISP_HOST=0.0.0.0` and `WISP_PORT=18892`. Git ignores `wisp/local.env`. An existing root `.env.wisp` still works if the new file is absent. To keep existing settings in the ignored path without overwriting a new file, run `mv -n .env.wisp wisp/local.env` if the old file exists. The root file is no longer ignored by the repository; do not stage it. Use plain, unquoted values on separate lines. Shell values such as `WISP_HOST=127.0.0.1 bash wisp.sh start` override the local file. If Wisp is running, stop and start it to apply the new bind. From LiteLLM on another machine use the Spark's LAN IP and port, not `0.0.0.0`. Do not forward this port publicly.

## Verify quality before comparing speed

1. Compare the edited and stock head with the same prompts, sampling and tools. Test the stock snapshot using `WISP_VARIANT=stock bash wisp.sh start` after stopping the previous trial. The shipped `tools/check.py` is a functional smoke test; add a Thai thinking-on prompt and a complete tool call/result round trip.
2. If both pass, compare again with `bash wisp.sh draft` (pinned RadixArk DFlash2, ~0.8 GB) and then `WISP_DFLASH=1 bash wisp.sh start` after stopping the previous trial. Preston's default DFlash2 path can quantize the verifier head to FP8 and trim the drafter vocabulary. Compare stock and Wisp within the same mode; track acceptance and Thai output separately.
3. The default 16,384 context cap is only for smoke tests. For 50K/90K, set `WISP_CONTEXT=131072` on both and leave room for output and tool schemas. Use `WISP_PORT` for another free port or `WISP_HOME` for an absolute path with enough disk space. If setting a custom home, use the same value for preparation and runtime.

The existing Wisp output editor comes from [notyes/wispThai at 8806ef4](https://github.com/notyes/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe/tree/8806ef46ef2ee33e92afbb3440cf04756fb2c1f0) and ports the [Centillex Wisp program](https://github.com/centillex-labs/wisp/blob/26e1aa48fabbd3b409659c8e664ded53326d078d/examples/qwen4_thai_fix.wisp). This is not the published GGUF build. This branch supplies offline/mock validation; a full Spark run and Thai quality remain to be validated.

## Merging updates from Preston

Wisp does not edit files tracked by the Preston baseline. The pinned Wisp entrypoint, probe and DFlash2 helper live in `wisp/runtime/`. They are based on Preston commit [`2020f8c`](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark/commit/2020f8c51f7de00775e4025660fffc49d3cfcbda) and stay paired with the pinned Wisp image. Review image and helper updates separately. An upstream addition at the same path as a Wisp file (e.g. `run.sh`) can still conflict.

## Local tests (no GPU)

```bash
bash -n wisp.sh
python3 -m unittest discover -s tests -p test_preston_wisp.py -v
# After installing gguf==0.18.0 in a test venv:
python3 -m unittest discover -s tests -p test_wisp_head.py -v
```
