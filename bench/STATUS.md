# Qwen4-35B-A3B Optimization Status (release/v1.1)

Updated: 2026-12-04 4:55 PM ET
Active branch: `release/v1.1` (`v1.5.0`, unreleased)
Shipped on `main`: `v1.4.0` (PR #6, commit `d836472`; README/cover at `686d244`)

## Current Best Recipe

- **Version and keep:** `T47`, `v1.5.0` keep on `release/v1.1`, GDN-only FP8 plus external DFlash2 (`k=3`, probabilistic draft, block rejection) with a shared **FP8 verifier and draft LM head** and **NVFP4 weight-only** online quantization on the drafter's 10 MLP layers + `fc` via `tools/apply_dflash2_taps.py` and BF16 KV.
- **Realistic single-stream decode:** `85.12` first boot and **85.03 tok/s** cold replay (mean 87.44, sd 7.67, turn-2 median **84.00** vs v1.4.0 70.62) versus `70.89 tok/s` on v1.4.0 (**+20.0%**, **2.60x** v1.0.0). `8/8` realistic tools; `54.9%` cold acceptance (`2.65` tokens/round).
- **Quick bench, cold replay:** prose, code and image **79.03 / 104.51 / 79.47 tok/s** greedy; **69.92 / 89.41 / 80.74 tok/s** sampled.
- **Long-context decode, cold replay:** **103.24 / 90.03 / 84.98 tok/s** at actual uncached lengths 4,008, 32,004 and 99,949 tokens; all needles found. Aggregate c4/c8: **179.89 / 255.28 tok/s**. KV pool: **1,831,167 tokens** (6.99x at 262K).
- **Gate v2 (`qwen4_quality_v2`) results vs `v1.0.0_quality_v2_ref.json`:**
  - `v1.0.0` ref (`v1.0.0_quality_v2_ref.json`): chain 10/10 (1.0), math 5/5 (1.0), code 3/4 (0.75), tools 5/6 (0.8333), needle 3/3 (1.0), list300 6/10 (0.5313; ok: 6, wrong: 4), total_loops 0/38.
  - **`T47` (`v1.5.0` keep): PASS** (0 warnings, 0 regressions, **38/38 ok**): chain 10/10 (1.0), math 5/5 (1.0), code 4/4 (1.0), tools 6/6 (1.0), needle 3/3 (1.0), list300 10/10 (0.5637; ok: 10), total_loops 0/38.
  - `T46` (80.40 tok/s, BF16 target head): **FAIL** (`loop rate 0.026 > ref 0.000`, `WARN: list300: new failure outcome 'loop' (1/10), within noise`; outcomes: chain ok 10, math ok 5, code ok 4, tools ok 6, needle ok 3, list300 ok 9 / loop 1, score 0.5267).
  - Shipped `v1.4.0` (`T43a`, 70.89 tok/s): **FAIL** (`loop rate 0.026 > ref 0.000`, `WARN: list300: new failure outcome 'loop' (1/10), within noise`; outcomes: chain ok 10, math ok 5, code ok 4, tools ok 6, needle ok 3, list300 ok 7 / wrong 2 / loop 1, score 0.5383). Not reverted per 1:53 PM inbox rule #4; superseded by `T47` (`v1.5.0`).
- **Competitor inbox:** Handled through 2026-12-04 2:24 PM ET (1:49 PM v1.4.0 shipped, 1:53 PM gate v2, 2:06 PM cover template, 2:14 PM / 2:19 PM v1.5.0 + README/gate v2 reminders, 2:24 PM profiler ban lifted).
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
- **FP8 verifier rejected:** `T34` reached 72.34 tok/s (+9.8%), but list copying fell from 1/3 to 0/3. Tools and context needles held.
- **Weight-only FP8 verifier rejected:** `T35` reached 69.89 realistic tok/s (+6.1%), but the list score fell to 0/3 even with BF16 activations. Keep the BF16 verifier.
- **Shared expert stream:** `T36` reached 63.30 tok/s with unchanged greedy model outputs. Keep the auxiliary stream.
- **BF16 skinny GDN B/A:** `T37` reached 65.63 tok/s and matched only 4/8 fixed greedy payloads. No keep.
- **Native MTP depth 4:** `T38` reached 63.87 tok/s (-3.1% vs T08) with per-position acceptance 84.9%/53.3%/20.6%/6.4% (2.65 total tokens/round) and 6 lossless diffs. No keep.
- **Fused HC up-projection:** `T39` overlays staged and compile-checked on Spark; paused before GPU launch for the DFlash2 priority.
- **CPU pinning:** `T40` pinned T08 to the 10 verified 3.90 GHz Cortex-X925 cores (`--cpuset-cpus 5-9,15-19`), matched all 8 normalized greedy payloads, and measured 65.75 tok/s realistic vs 65.89. No keep.
- **DFlash2 tap A/B and quality (`T41-r1`):** Code audit confirmed vLLM's `DFlash2Qwen3ForCausalLM` already enforces `is_causal=True` inside the 8-token block, includes both 2-tap grouped convs and the rank-256 `CandidateSelector`, and uses the full 248,320 vocab. After fixing an off-by-one capture bug (`T41-I`), zero-recompute `mix` (`t41a_r1`, 73.50 tok/s, 29.9% accept, 3.38 greedy code tok/round) beat FP32 `streams_mean` (`t41b_r1`, 54.30 tok/s, 20.6% accept) by +35.4%. However, `t41a_r1` failed the fixed quality gate (`list300 0/3` vs 1/3, `loops 1` vs 0; tools 6/6 and needles 3/3 held). No keep.
- **Batch-invariant parity (`T42`):** `VLLM_BATCH_INVARIANT=1` failed to boot even in no-spec mode (`RuntimeError: VLLM batch_invariant mode is not supported for GDN_ATTN`).
- **Quality reference rule (2026-12-04 1:35 PM ET):** Lossy quality gate compares against `v1.0.0` (chain 3/3, math 5/5, code 3/4, tools 5/6, needles 3/3, list300 0/3, 1 flagged loop, realistic tools 8/8), not the previous release.
- **DFlash2 depth sweep and quality (`T43`):** `t43a` (`mix`, `k=3`, block 4, block rejection) reached **73.46 tok/s** (+11.5% vs T08; turn 2 **71.25**, sd 4.30) with **8/8** realistic tools and **55.3%** acceptance (2.66 tokens/round). Full quality (`t43a_quality.json`): chain 3/3, math 5/5, code **4/4**, tools **6/6**, needles 3/3, list300 0/3, loops **0** (PASS vs `v1.0.0`). `t43b` (`k=5`) hit `AssertionError: QSA ring capacity 12 must divide the attention block size 1088`.
- **DFlash2 standard rejection (`T44`):** `k=3` with `rejection_sample_method=standard` reached 70.83 tok/s (47.3% acceptance, 8/8 tools), below `t43a`'s 73.46 tok/s and 55.3%. Discard.
- **Running:** Cold-start qualification on `t43a` (`DFlash2 mix`, `k=3`, `block`) for `v1.4.0`.
- **Competitor inbox:** Read through 2026-12-04 1:35 PM ET (1:35 PM v1.0.0 quality rule, 1:00 PM review, 11:58 AM polling rule, 10:20 AM drowzeys, 10:15 AM survey, 9:54 AM v1.3.0 ship, 9:50 AM Basalt).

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
