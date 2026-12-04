# Qwen4-35B-A3B Optimization Status (release/v1.1)

Updated: 2026-12-03 11:20 PM ET
Active branch: `release/v1.1` (`v1.1.0 (unreleased)`)
Shipped on `main`: `v1.0.0` (PR #1, commit `1052fe1`)

## Current Best Recipe

- **Version:** `v1.0.0` (Phase 1 baseline; Phase 2 trials starting now)
- **Realistic single-stream decode (promotion metric):** `32.76 tok/s` (sampled T=1.0, thinking on, multi-turn agent turns with tools, 8/8 tool calls, 0 loops)
- **Quick bench medians:** prose T0 `33.45`, code T0 `33.27`, image T0 `33.22`, prose T1 `32.67`, code T1 `32.63`, image T1 `32.03` tok/s
- **Long-context decode (unique uncached prefixes, needles 3/3 found):** 9.2K `32.72 tok/s` (prefill 4,293), 73.2K `32.59 tok/s` (prefill 3,991), 228.7K `30.96 tok/s` (prefill 3,635)
- **Concurrency (sampled, thinking on):** c4 `110.86 tok/s` aggregate (`27.79`/req), c8 `172.20 tok/s` aggregate (`21.61`/req)
- **Last keep:** `T00` (`v1.0.0` baseline merged to `main`)
- **Next trial:** Capture `v1.0.0` full quality baseline (`gate_quality.py`), then run `T01` (MTP=1 with `index_share_for_mtp_iteration: true`)

## Public GB10 Survey (2026-12-03, next re-survey in 6h)

| Source | Checkpoint | Engine / Config | Single-Stream | Multi-Stream | Quality Gate |
|---|---|---|---:|---:|---|
| `tonyd2wild/Qwen4-35B-A3B-DGX-Spark` | `Qwen/Qwen4-35B-A3B-FP8` | `vllm/vllm-openai:qwen4`, MTP=1 (MTP=0: 30.6, MTP=1: 41 to 43, MTP=3: 35.0), disk_offload PLE, FP8 KV + FP8 indexer | 42.8 tok/s | 104 tok/s (c4) | None reported |
| This repo (`v1.0.0`, no MTP yet) | `RadixArk/Qwen4-35B-A3B-NVFP4` | `vllm/vllm-openai:qwen4-arm64-cu132`, no MTP, disk_offload PLE, BF16 KV, Rust frontend | 32.76 realistic / 33.45 greedy | 110.86 (c4) / 172.20 (c8) | 9/9 functional, 8/8 agent tools, 3/3 long needles |
| Qwen3.6-35B-A3B comparator (same MoE/GDN shapes) | `nvidia/Qwen3.6-35B-A3B-NVFP4` | vLLM Marlin + `VLLM_MARLIN_USE_ATOMIC_ADD=1` + FlashInfer + FP8 KV + MTP=3 | ~97 to 113 tok/s | 320 to 365 tok/s (c8 to c10) | Arena / local |

## Ceiling Summary (see `bench/CEILINGS.md`)

- Measured practical GB10 bandwidth: ~250 GB/s (273 GB/s spec).
- Stock `RadixArk/Qwen4-35B-A3B-NVFP4` decode bytes:
  - No MTP: 5.36 GB/tok -> **46.6 tok/s** practical ceiling (`v1.0.0` achieves 71.8% of ceiling).
  - MTP-1 (`a = 1.71`): ~6.95 GB/round -> **61.5 tok/s** practical ceiling.
  - MTP-3 (`a = 3.0`, BF16 draft LM head): 10.48 GB/round -> **71.6 tok/s** practical ceiling.
  - Phase 3 target (quantized/pruned draft LM head + FP8/W6 dense GDN/QSA trunk + MTP): ~6.5 to 7.2 GB/round -> **104 to 127 tok/s** practical ceiling.

## Phase 2 Plan (Single-Lever Tests Against Baseline)

1. `T01` to `T04`: MTP `num_speculative_tokens` in `{1, 2, 3, 4}` with `index_share_for_mtp_iteration: true` (and `moe_backend: triton` check).
2. `T05` to `T06`: MoE backend `marlin` (`VLLM_MARLIN_USE_ATOMIC_ADD=1`) vs `flashinfer_cutlass` (skip `flashinfer_b12x`).
3. `T07`: `--attention-backend flashinfer`.
4. `T08`: `--enable-chunked-prefill --async-scheduling --enable-prefix-caching --load-format fastsafetensors`.
5. `T09`: `--max-num-batched-tokens 8192` vs `32768`.
6. `T10`: `--kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8` (lossy: requires full `gate_quality.py`).
7. `T11`: In-RAM PLE (`ENGRAM_DISK_OFFLOAD=false`) vs disk_offload default.
8. `T12`: Autotune enabled vs `--disable-flashinfer-autotune`, and Python vs Rust frontend.
