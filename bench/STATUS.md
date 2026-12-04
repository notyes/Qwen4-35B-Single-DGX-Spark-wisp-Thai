# Qwen4-35B-A3B Optimization Status (release/v1.1)

Updated: 2026-12-04 7:50 AM ET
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
- **Depth 2 rejected:** `T13` cold-reproduced at 71.84 realistic tok/s but regressed the list-copy and loop checks. v1.3.0 still defaults to MTP depth 1.
- **2026-12-04 4:55 AM ET inbox follow-up:** `T14` confirmed all 81 DFlash2 draft tensors bit for bit, the mask and shared head, and at least 1,792 greedy tokens matching the block verifier's own argmax. No-spec parity remains 4/8.
- **DFlash2 block screen:** `T18` reached 74.18 realistic tok/s with 30.8% acceptance, but called tools in 7/8 trajectories and did not qualify. Greedy/sampled code estimated 3.38/2.81 emitted tokens per round.
- **DFlash2 diagnosis:** `T21` restored parity on both traces with Triton GDN and no scheduled drafts. In `T22`, adding only one verified proposal changed target ranks despite zero accepted tokens. No parity fix or production change.
- **Marlin not kept:** `T23` reached 65.69 realistic tok/s versus 65.89 on FlashInfer CUTLASS and changed five greedy model payloads.
- **Scheduler budget:** `T24` and `T25` retained greedy payloads and lowered 100K TTFT from 24.85 to 19.35 and 18.40 s, respectively. Neither improved realistic decode. At 32,768 batched tokens, KV capacity fell 12.5%.
- **NVFP4 draft head:** `T26` preserved greedy payloads and reached 66.24 tok/s, below the speed floor.
- **FP8 QSA weights rejected:** `T27` reached 68.28 tok/s but failed the calendar round trip and list-copy scores. The abstention case passed.
- **FP8 indexer cache:** `T28` reached 65.97 tok/s versus 65.89 on BF16, with 3/3 needles and 1.5% more KV capacity. No keep.
- **CUTLASS GDN:** `T29` reached 63.73 tok/s, below DeepGEMM, and changed five greedy payloads. No keep.
- **Host PLE:** `T30` reached 67.26 tok/s (+2.08%) but lost 78.8% of KV capacity and slowed greedy text. Keep disk offload.
- **Python frontend:** `T31` matched normalized greedy outputs but only reached 66.78 tok/s (+1.35%). Keep Rust.
- **FlashInfer autotune:** `T32` reached 66.97 tok/s (+1.64%) with only 2/8 fixed greedy payloads matching. No keep.
- **Profile:** `T33` measured 4.34 ms per iteration under instrumentation for a GEMM matching the BF16 verifier head.
- **Running:** `T34` reached 72.34 realistic tok/s (+9.8%) using the existing FP8 draft head for verification. Functional 9/9, realistic tools 8/8. This is lossy; full fixed quality and cold reproduction are pending.
- **Competitor inbox:** Read through the 2026-12-04 4:55 AM ET DFlash2 follow-up. The weight audit, verifier checks and separate code and realistic acceptance measurements are recorded in the ledger. The exact model-card training runtime commit could not be verified.

## Public GB10 Survey (2026-12-04 5:54 AM ET)

| Source | Checkpoint | Engine / Config | Single-Stream | Multi-Stream | Quality Gate |
|---|---|---|---:|---:|---|
| `tonyd2wild/Qwen4-35B-A3B-DGX-Spark` | `Qwen/Qwen4-35B-A3B-FP8` | `vllm/vllm-openai:qwen4`, MTP=1 (MTP=0: 30.6, MTP=1: 41 to 43, MTP=3: 35.0), disk_offload PLE, FP8 KV + FP8 indexer | 42.8 tok/s | 104 tok/s (c4) | None reported |
| `tonyd2wild/Qwen4-35B-A3B-DGX-Spark` | `RadixArk/Qwen4-35B-A3B-NVFP4` | MTP=1, FP8 KV, 512-token outputs with thinking off | 48.1 tok/s | 140.9 tok/s (c4) | None reported |
| [vLLM recipe PR #71760](https://github.com/vllm-project/vllm/pull/71760) | `Qwen/Qwen4-35B-A3B-FP8` | vLLM, FP8 KV and indexer, MTP=3, 256-token outputs with thinking off | 32.2 tok/s | 134 (c8) / 209 (c32) | Functional and needle checks |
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
