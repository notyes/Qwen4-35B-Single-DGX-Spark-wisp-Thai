# Qwen4-35B-A3B Optimization Status (release/v1.1)

Updated: 2026-12-04 4:49 AM ET
Active branch: `release/v1.1` (`v1.3.0`, unreleased)
Shipped on `main`: `v1.2.0` (PR #4, commit `5865c11`)

## Current Best Recipe

- **Version and last keep:** `T08`, `v1.3.0` candidate, GDN-only FP8 and an FP8 MTP draft LM head with index sharing and BF16 target head/KV.
- **Realistic single-stream decode:** `65.58` first boot and `65.89 tok/s` cold replay versus `58.49 tok/s` on v1.2.0 (+12.7%). Full quality scores matched; fixed greedy payloads matched except an API-generated tool-call ID in the raw comparison.
- **Quick bench, cold replay:** prose, code and image `58.71`, `65.96`, `65.20` tok/s greedy; `57.16`, `61.93`, `60.29` sampled.
- **Long-context decode, cold replay:** `64.35`, `60.72`, `61.53` tok/s at actual uncached lengths 4,008, 32,004 and 99,949 tokens; all needles found. c4/c8 aggregates `152.05`/`227.93` tok/s.
- **Last trials:** `T04`, MTP=3, reached `50.53 tok/s`, below T01. `T03`, block FP8 dense trunk, reached `61.52 tok/s` (+18.9%) but regressed tool quality to 5/6. Neither qualifies.
- **FP8 KV:** `T05` passed full quality and reached 3.19M cache tokens versus T01's 1.75M, but realistic speed did not improve (51.40 versus 51.72 tok/s). Not kept as the speed default.
- **Matched public workload:** T01 BF16 KV measured `48.07` tok/s c1 and `142.36` c4 on the 512-token thinking-off benchmark; T05 main FP8 KV measured `46.62` and `138.59`. These are separate from the realistic agent benchmark and do not reproduce the competitor's exact memory and sequence caps.
- **T03 re-check (2026-12-04 2:15 AM ET inbox request):** T01 30/30, T03 25/30 across five alternating cold pairs. On the no-tool case T01 passed 5/5; T03 answered correctly but added an unwanted `create_event` call on all five replays (0/5). Both arms passed every other case 5/5. T03 remains rejected.
- **DFlash2 (2026-12-04 4:05 AM ET inbox request):** Stock vLLM rejects this Qwen4Exp combination. A local overlay serves and passes all 9 functional checks. Learned next-attention taps reached 67.60 realistic tok/s, +2.6% vs native MTP, with 4/8 generated greedy matches against a same-target no-spec control. Experimental only; not kept.
- **Next:** `T13` tests MTP depth 2 on the new GDN and draft-head FP8 baseline. v1.3.0 still defaults to MTP depth 1.
- **Competitor inbox:** Read the 2026-12-04 12:50 AM ET entry and its 1:05 AM ET correction. Official FP8 weights leave the target projections in BF16; they are not used for T03.

## Public GB10 Survey (2026-12-03, next re-survey in 6h)

| Source | Checkpoint | Engine / Config | Single-Stream | Multi-Stream | Quality Gate |
|---|---|---|---:|---:|---|
| `tonyd2wild/Qwen4-35B-A3B-DGX-Spark` | `Qwen/Qwen4-35B-A3B-FP8` | `vllm/vllm-openai:qwen4`, MTP=1 (MTP=0: 30.6, MTP=1: 41 to 43, MTP=3: 35.0), disk_offload PLE, FP8 KV + FP8 indexer | 42.8 tok/s | 104 tok/s (c4) | None reported |
| `tonyd2wild/Qwen4-35B-A3B-DGX-Spark` | `RadixArk/Qwen4-35B-A3B-NVFP4` | MTP=1, FP8 KV, 512-token outputs with thinking off | 48.1 tok/s | 140.9 tok/s (c4) | None reported |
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

1. `T01` kept. `T02` (depth 2) not kept: marginal speed gain and one extra quality-suite loop. `T03` FP8 trunk failed the gate. `T04` (depth 3) failed speed. Retest depth 2 only if the control configuration changes. Depth 4 and `moe_backend: triton` remain separate trials.
2. Compare MoE backends `marlin` (`VLLM_MARLIN_USE_ATOMIC_ADD=1`) and `flashinfer_cutlass` (skip `flashinfer_b12x`).
3. Test `--attention-backend flashinfer`.
4. Test `--enable-chunked-prefill --async-scheduling --enable-prefix-caching --load-format fastsafetensors`.
5. Compare `--max-num-batched-tokens 8192` vs `32768`.
6. `T05`: `--kv-cache-dtype fp8` with BF16 indexer (lossy: requires full `gate_quality.py`). Test FP8 indexer separately.
7. Compare in-RAM PLE (`ENGRAM_DISK_OFFLOAD=false`) and the disk_offload default.
8. Test autotune enabled vs disabled, and Python vs Rust frontend separately.
