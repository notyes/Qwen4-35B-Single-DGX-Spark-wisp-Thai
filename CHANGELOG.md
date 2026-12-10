# Changelog

## v1.8.1 (2026-12-10)

Fixes and docs only. Default settings and speeds are unchanged from v1.8.0.

- `start.sh` no longer lets empty `.env` keys override shell variables
  (`SPECULATIVE_CONFIG=off ./start.sh` now boots without DFlash2).
- `tools/serve.sh` splits `EXTRA_VLLM_ARGS` with Python `shlex.split`, so
  quoted JSON flags with spaces pass through intact.
- `.env.example` lists `VLLM_MARLIN_USE_ATOMIC_ADD`, `SPECULATIVE_CONFIG` and
  `EXTRA_VLLM_ARGS`.
- README documents temperature-0 repeatability: 7 to 8 of 8 fixed prompts
  differ run to run with the drafter on or off, with atomic add at 1 or 0.
- Verified on one GB10: all boots healthy, check.py 9/9 with atomic add 1 and 0.
- README notes that DFlash2 with the default FP8 KV cache boots only at 3
  draft tokens; 8 needs `KV_CACHE_DTYPE=auto` (QSA ring capacity assertion).

## v1.8.0 (2026-12-09)

### Fast mode (Hibana)

Move fast mode to fork `prestonlogan/hibana` at `4073e1f` (was `88815b3`) and
new settings in `tools/hibana-fast.env` (pod keep `T197`: speculation depth
12, expert budget `20:64` with 4 edge layers, n-gram drafting). Same 3-bit
expert checkpoint (`4c786e3`), nothing new to download. `HIBANA_CONFIG_FILE`
now picks the settings file.

- Realistic agent decode: **195.77 tok/s** median (191.03 mean, sd 20.66),
  up **31%** from v1.7.0 (149.2) and **5.98x** v1.0.0. Tool calls 8/8, zero
  degenerated trajectories.
- Quick prose/code/image medians: **140.49 / 175.20 / 151.53 tok/s** greedy
  (v1.7.0: 129.0 / 203.9 / 137.7) and **131.09 / 193.48 / 138.82 tok/s**
  sampled (v1.7.0: 112.3 / 143.9 / 130.2). Sampled image over 16 seeds:
  157.6 mean; v1.7.0's 168 was not reproduced.
- Context decode: **237.42 / 171.45 / 144.73 tok/s** at 4K / 32K / 100K
  target tokens (all needles found). Aggregate c4/c8: **235.56 / 320.31
  tok/s** (v1.7.0: 234.4 / 232.4), now ahead of standard mode at c8.
- Graded quality gate v2 **PASSED** against v1.0.0 with 0 loops in 38 runs:
  chain 10/10, math 5/5, code 3/4, tools 6/6, needles 3/3, list300 8/10.
  List300 over 40 runs: 28 pass (70%), 2 loops (v1.7.0: 31/40, 3 loops).
- New opt-in prose profile `tools/hibana-fast-prose.env` (pod Keep #15:
  depth 9, budget `16:64`, draft fuse, sibling-leaf verification): greedy
  prose/code 158.1 / 199.6 tok/s, but agent turns 172.6.
- Measured 2026-12-09 on a second DGX Spark lent by the Hibana team, with
  bench files hash-identical to `bench/FREEZE.sha256`.

### Standard mode (vLLM)

Stack three keeps on top of `v1.6.0` (`T65b`):
1. Quantize both the full 248,320-row verifier LM head (`T68`) and the
   98,304-row trimmed draft LM head (`T69a`) to **Marlin NVFP4 weight-only**.
2. Enable **`--kv-cache-dtype fp8`** (`T69b`/`T69c`) and
   **`--attention-config.indexer_kv_dtype fp8`** (`T70b`), raising realistic
   agent decode, long-context decode, prefill (>5,100 tok/s), c4/c8, and KV
   capacity (2.07M tokens).

- Realistic agent decode: 107.07 median / 109.25 mean first screen and
  **106.49 tok/s** median (**108.84** mean, sd 7.19, all 8/8 trajectories over
  100 tok/s) after a cold restart, up **3.1%** median (**6.7%** mean) from
  v1.6.0 and **3.25x** v1.0.0. Tool calls 8/8, zero degenerated trajectories.
- Cold quick prose/code/image medians: **95.40 / 120.38 / 105.95 tok/s**
  greedy and **87.84 / 105.12 / 109.93 tok/s** sampled.
- Cold context decode: **157.33 / 110.28 / 107.37 tok/s** at 4,008 / 32,004 /
  99,949 uncached tokens (all 3 needles found; prefill 4,766 / 5,157 / 5,114
  tok/s). Aggregate c4/c8: **218.96 / 293.21 tok/s** (296.8 peak at c8).
- GPU KV cache capacity: **2,071,367 tokens** (7.90x concurrency at 262K).
- Graded quality gate v2 (`qwen4_quality_v2`) **PASSED** against the v1.0.0
  v2 reference with **0 loops, 0 warnings, 36/38 ok**: chain 10/10 (1.00),
  math 5/5 (1.00), code **4/4** (1.00 vs v1.0.0 3/4), tools **6/6** (1.00 vs
  v1.0.0 5/6), needles 3/3 (1.00), list300 **8/10** (score **0.5543**, ok 8 /
  wrong 2 vs v1.0.0 6/10, score 0.5313). Functional checks passed 9/9 on both
  boots.

## v1.7.0 (2026-12-07)

Add opt-in **fast mode** (`MODE=fast`): serves with the Hibana engine (fork
`prestonlogan/hibana` at `88815b3`) and GPTQ-calibrated 3-bit routed experts
(`prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana` at `4c786e3`). Standard
(vLLM) mode keeps the v1.6.0 settings and stays the default.

- Agent turns: **149.23 tok/s** median (151.89 mean, sd 20.77) after a cold
  restart, **4.56x** v1.0.0 and 1.44x standard mode. Tool calls 8/8.
- Cold quick prose/code/image medians: **128.95 / 203.89 / 137.70 tok/s**
  greedy and **112.34 / 143.86 / 130.19 tok/s** sampled.
- Concurrency: **234.38 tok/s** total at c4, 232.39 at c8 (standard mode stays
  ahead at c8, 288.38).
- Context decode: 249.66 / 132.54 / 109.05 tok/s at the 4K / 32K / 100K bench
  sizes, all needles found.
- Gate v2 vs v1.0.0: PASS, 0/38 loops, chain 9/10 (one truncated, within
  noise), math 5/5, code 4/4, tools 6/6, needle 3/3, list300 10/10 (score
  0.541 vs v1.0.0 0.531). With 30 more list runs: **31/40**, mean score 0.566,
  3 of the 40 looped.
- Sampled drafts verify exactly (`HIBANA_ACCEPT_SOFT=0`). Hibana's `fast`
  profile default (soft acceptance, s=0.5) reached 181.24 tok/s on agent turns
  but scored 21/40 on list300, below v1.0.0, so it is off.
- New: `tools/fast-mode.sh`, `tools/stop-fast.sh`, `tools/hibana-fast.env`;
  `start.sh` and the vLLM path refuse to start while the other mode runs; fast
  mode keeps its own Triton cache.
- Cover, speed and quality charts now show v1.0.0, standard and fast mode.

## v1.6.0 (2026-12-04)

Stack five keeps on top of `v1.5.0` (`T47`) to reach **103.3 tok/s** on
realistic agent turns, **212.5 tok/s** at c4, and **288.4 tok/s** at c8 with
zero offline checkpoint conversion:
1. Trim the DFlash2 drafter's FP8 LM head from 248,320 rows to **98,304 rows**
   (top 98,028 BPE merge ranks plus all 276 special tokens, `T51a`) while
   keeping the target verifier on the full 248,320-row FP8 LM head via
   `tools/apply_dflash2_taps.py`.
2. Replace offline GDN FP8 checkpoint rewriting with online **Marlin NVFP4
   weight-only** quantization (`--quantization-config`, `T55b`) on all 60 GDN
   projections (`linear_attn.{in_proj_qkvz,out_proj}`) and all 80 shared
   expert projections (`mlp.shared_expert.{gate_up_proj,down_proj}`) directly
   on the stock `RadixArk/Qwen4-35B-A3B-NVFP4` snapshot. No derived checkpoint
   on disk is required, and engine init drops by ~23 s.
3. Enable `VLLM_MARLIN_USE_ATOMIC_ADD=1` (`T56a`) for all Marlin NVFP4 kernels.
4. Add online **`fp8_per_channel`** quantization on the 20 QSA attention
   projections (`self_attn.{qkv_proj,o_proj}`, keeping `indexer` in BF16) plus
   `--enable-prefix-caching` (`T62b`).
5. Switch routed MoE experts to **`--moe-backend marlin`** (`MarlinExperts`
   W4A16 with BF16 activations and `VLLM_MARLIN_USE_ATOMIC_ADD=1`, `T65b`).

- Realistic agent decode: 104.10 median / 104.20 mean first screen and
  **103.31 tok/s** median (**101.97** mean, sd 4.13) after a cold restart, up
  **21.5%** from v1.5.0 and **3.15x** v1.0.0. Tool calls 8/8, zero degenerated
  trajectories.
- Cold quick prose/code/image medians: **91.55 / 109.07 / 101.77 tok/s** greedy
  and **84.73 / 100.31 / 98.83 tok/s** sampled.
- Cold context decode: **140.13 / 115.25 / 101.17 tok/s** at 4,008 / 32,004 /
  99,949 uncached tokens (all 3 needles found). Aggregate c4/c8:
  **212.51 / 288.38 tok/s**.
- GPU KV cache capacity: **1,893,582 tokens** (7.22x concurrency at 262K).
- Graded quality gate v2 (`qwen4_quality_v2`) **PASSED** against the v1.0.0
  v2 reference with **0 loops, 0 warnings, 35/38 ok**: chain 10/10 (1.00),
  math 5/5 (1.00), code 3/4 (0.95, matching v1.0.0), tools **6/6** (1.00 vs
  v1.0.0 5/6), needles 3/3 (1.00), list300 **8/10** (score 0.4807, ok 8 /
  wrong 2 vs v1.0.0 6/10, ok 6 / wrong 4). Functional checks passed 9/9 on
  both boots.

## v1.5.0 (2026-12-04)

Quantize the shared DFlash2 and target verifier LM head to FP8 (T45 + T47)
and apply **NVFP4 weight-only** online quantization to the DFlash2 drafter's
10 MLP matrices plus `fc` (T46) via `tools/apply_dflash2_taps.py`. Target
trunk weights (GDN-only FP8) and BF16 KV cache are unchanged.

- Realistic agent decode: 85.12 tok/s first screen and **85.03 tok/s** after a
  cold restart (mean 87.44, sd 7.67, turn-2 median **84.00** vs 70.62), up
  **20.0%** from v1.4.0 and **2.60x** v1.0.0. Tool calls 8/8, zero degenerated
  trajectories, 54.9% proposal acceptance (2.65 emitted tokens/round).
- Cold quick prose/code/image medians: **79.03 / 104.51 / 79.47 tok/s** greedy
  and **69.92 / 89.41 / 80.74 tok/s** sampled.
- Cold context decode: **103.24 / 90.03 / 84.98 tok/s** at 4,008 / 32,004 /
  99,949 uncached tokens (all 3 needles found). Aggregate c4/c8:
  **179.89 / 255.28 tok/s** (from 160.09 / 226.76).
- GPU KV cache capacity: **1,831,167 tokens** (6.99x concurrency at 262K).
- Note: under gate v2, v1.4.0 had 1 thinking loop in 38 runs (v1.0.0: 0), which
  gate v2 counts as a regression. v1.5.0 has 0 and replaces it.
- Graded quality gate v2 (`qwen4_quality_v2`) **PASSED** against the v1.0.0
  v2 reference with **38/38 ok, 0 loops, 0 warnings**: chain 10/10 (1.00),
  math 5/5 (1.00), code **4/4** (1.00 vs v1.0.0 3/4), tools **6/6** (1.00 vs
  v1.0.0 5/6), needles 3/3 (1.00), list300 **10/10** (score 0.5637 vs v1.0.0
  6/10, 0.5313). Functional checks passed 9/9 on both boots.

## v1.4.0 (2026-12-04)

Switch the default speculative decoder from built-in MTP=1 to the external
[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
drafter (`k=3`, probabilistic draft sampling, block rejection) using a
hash-checked zero-recompute next-attention tap patch
(`tools/apply_dflash2_taps.py`) applied at container startup. Target weights
(GDN-only FP8), BF16 target LM head, and BF16 KV cache are unchanged.

- Realistic agent decode: 73.46 tok/s first screen and **70.89 tok/s** after a
  cold restart (mean 70.50, sd 2.87, turn-2 median 70.62 vs 64.08), up **7.6%**
  from v1.3.0 and **2.16x** v1.0.0. Tool calls 8/8, zero degenerated
  trajectories, 52.7% proposal acceptance (2.58 emitted tokens/round).
- Cold quick prose/code/image medians: **62.89 / 83.35 / 70.59 tok/s** greedy
  (from 58.71 / 65.96 / 65.20) and **58.49 / 71.44 / 74.09 tok/s** sampled
  (from 57.16 / 61.93 / 60.29).
- Cold context decode: **92.65 / 82.22 / 77.33 tok/s** at 4,008 / 32,004 /
  99,949 uncached tokens (all 3 needles found), up 26% to 44% vs v1.3.0.
  Aggregate c4/c8: **160.09 / 226.76 tok/s**.
- GPU KV cache capacity: **1,843,650 tokens** (7.03x concurrency at 262K).
- Full fixed quality gate passed against the v1.0.0 baseline: chain 3/3,
  math 5/5, code **4/4** (v1.0.0 3/4), tools **6/6** (v1.0.0 5/6), needles 3/3,
  list300 0/3 (v1.0.0 0/3), and **0** flagged loops (v1.0.0 1). Functional
  checks passed 9/9 on both boots.
- To revert to v1.3.0 native MTP=1 without the external drafter, set
  `SPECULATIVE_CONFIG` in `.env` to the v1.3.0 JSON.

## v1.3.0 (2026-12-04)

Quantize only the built-in MTP draft LM head to FP8. The target LM head
and KV stay BF16, and the GDN-only conversion is unchanged.

- Realistic decode: 65.58 tok/s first run and 65.89 tok/s after a cold
  restart, up 12.7% from v1.2.0. Turn-2 median: 64.08 vs 57.17 tok/s.
- Cold quick prose/code/image medians: 58.71/65.96/65.20 tok/s greedy and
  57.16/61.93/60.29 tok/s sampled.
- Cold context decode: 64.35/60.72/61.53 tok/s at 4,008/32,004/99,949
  tokens, all needles found. Aggregate c4/c8: 152.05/227.93 tok/s.
- Full fixed quality scores matched v1.2.0; 9/9 functional checks.
  All eight fixed greedy model payloads matched. One opaque API-generated
  tool-call ID differed in the raw comparator.

## v1.2.0 (2026-12-04)

GDN-only block FP8 with the v1.1.0 built-in MTP=1 defaults. The pinned
image and original RadixArk checkpoint are unchanged. `./start.sh` builds
and caches a derived checkpoint with 90 large GDN projection matrices
converted to FP8. NVFP4 routed experts, QSA, shared experts and BF16 KV
stay unchanged. Set `GDN_FP8=0` in `.env` for the v1.1.0 model path.

- Realistic agent decode: 58.58 tok/s first run, 58.49 after a cold restart
  (+13.1% vs v1.1.0). Cold turn-2 median: 57.17 vs 51.18 tok/s.
- Cold quick medians: 53.26 / 59.17 / 57.53 tok/s for greedy prose, code and
  image; 50.78 / 55.16 / 55.86 sampled.
- Cold matrix: 59.55 / 59.36 / 58.08 tok/s at 4,008 / 32,004 / 99,949 actual
  input tokens, with all three needles found; 146.83 / 224.20 tok/s total
  at four and eight concurrent requests. KV capacity: 1,788,269 tokens.
- Full fixed quality gate passed against v1.1.0: tools 6/6, chain 3/3,
  math 5/5, code 3/4, needles 3/3, list copy 1/3 (was 0/3), loops 0 (was 1).
  Functional checks passed 9/9 on both boots. The no-tool case correctly
  answered without a tool on both boots.
- Full dense-trunk FP8 was rejected: it failed the no-tool case on all five
  paired cold replays. The shipped conversion excludes QSA and shared experts.

## v1.1.0 (2026-12-04)

MTP speculative decoding on by default: about 1.58x faster on realistic agent
turns, with no regression in the fixed quality category scores.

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
  (same as v1.0.0). Greedy comparison: 2/8 raw outputs matched v1.0.0.
  In a v1.1.0 cold self-replay, 7/8 matched byte for byte; the only
  difference was an opaque tool-call ID.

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
