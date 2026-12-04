# Theoretical Ceilings: Qwen4-35B-A3B-NVFP4 on NVIDIA DGX Spark (GB10)

Computed 2026-12-03 directly from the 11 safetensors headers of `RadixArk/Qwen4-35B-A3B-NVFP4` at revision `7d83fac3c8f038eebf69d6373e332853fb5001a7`.

## 1. Hardware Baseline (DGX Spark GB10, sm_121)

- Unified LPDDR5X memory: 128 GB nominal (123 GiB OS total, 116 GiB MemAvailable idle).
- Memory bandwidth: 273 GB/s theoretical spec; ~243 to 250 GB/s practical sustained copy bandwidth on GB10 (from prior Spark measurements in `reference/lessons/vllm-gb10.md`). We use **250 GB/s** as the practical bandwidth ceiling and **273 GB/s** as the absolute spec ceiling.
- Operating safety floor: keep `MemAvailable >= 12 GiB` at all times.

## 2. Exact Checkpoint Byte Breakdown

Total checkpoint size on disk: **46,861.19 MB (43.643 GiB)** across 124,267 tensors.

| Component | Dtype | Total Size (MB) | Placement | Read per 1-token Target Step (MB) |
|---|---|---:|---|---:|
| PLE n-gram table (layer 2) | FP8 E4M3 | 20,480.46 | Pinned host RAM (gather ~16 rows/tok) | ~0.03 |
| PLE dense projections (conv1d, k/v proj) | BF16 | 42.06 | GPU | 42.06 |
| Routed MoE experts (40 layers, 256E, top-8, N=512) | NVFP4 U8 + FP8 scales | 18,119.40 | GPU | 566.23 (8/256) |
| GDN linear attention (30 layers) | BF16 | 2,023.11 | GPU | 2,023.11 |
| Hyper-connections (40 layers, 4 streams, rank 256) | BF16 | 686.05 | GPU | 686.05 |
| QSA attention + indexer (10 layers) | BF16 | 571.49 | GPU | 571.49 |
| Shared expert + router gate (40 layers) | BF16 | 293.77 | GPU | 293.77 |
| Token embeddings (`embed_tokens`, 248,320 x 2048) | BF16 | 1,017.12 | GPU (1 row lookup) | ~0.004 |
| LM head (`lm_head`, 248,320 x 2048) | BF16 | 1,017.12 | GPU | 1,017.12 |
| MTP layer dense weights (1 layer) | BF16 | 106.64 | GPU (draft only) | 0 (target) |
| MTP layer routed experts (256E, top-8, BF16) | BF16 | 1,610.61 | GPU (draft only) | 0 (target) |
| Vision tower (27 blocks) | BF16 | 893.14 | GPU (images only) | 0 (text decode) |

## 3. State and KV Cache Footprint

- **GDN recurrent state (30 layers):** 32 value heads x 128 x 128 x 4 bytes (FP32) = 2.0 MiB per layer, so 60 MiB per sequence. Read + write per step = **120 MB**.
- **QSA KV cache (10 full-attention layers, 2 KV heads, head_dim 256):**
  - BF16 KV: `10 * 2 * 2 * 256 * 2 = 20,480 bytes/tok` (20 KiB/tok). At 262,144 tokens: **5.0 GiB/seq**. At 1,048,576 tokens: **20.0 GiB/seq**.
  - FP8 KV: `10,240 bytes/tok` (10 KiB/tok). At 262,144 tokens: **2.5 GiB/seq**. At 1,048,576 tokens: **10.0 GiB/seq**.
  - Sparse decode read cap: QSA selects at most 512 blocks of 4 tokens = 2,048 tokens per layer, so decode KV read saturates at **41.9 MB** (BF16) or **21.0 MB** (FP8) regardless of total context length.
  - Indexer K cache: 10 layers x 1 head x 128 dim / 4 tokens per block = 320 B/tok (FP8) or 640 B/tok (BF16). At 100K context: 32 MB (FP8) or 64 MB (BF16) read per step.
- **Total Memory Budget on 123 GiB Unified Memory:**
  - Host PLE table: 19.1 GiB.
  - GPU weights (with vision + MTP): 24.5 GiB.
  - Combined weights: **43.6 GiB**.
  - At `--gpu-memory-utilization 0.55` (~67.6 GiB GPU budget: 24.5 GiB weights + ~43 GiB KV/graphs/activations) + 19.1 GiB host PLE = ~86.7 GiB total, leaving ~29 GiB `MemAvailable` (well above the 12 GiB floor).

## 4. Single-Stream Decode Ceilings (Short Context, 250 GB/s Practical / 273 GB/s Spec)

### A. Stock RadixArk NVFP4 Checkpoint (BF16 dense trunk, NVFP4 experts, BF16 LM head, BF16 MTP)

1. **No speculation (k = 0):**
   - Bytes/token = 3,616 MB (dense trunk) + 566 MB (8/256 experts) + 1,017 MB (lm_head) + 120 MB (GDN state R+W) + ~42 MB (KV) = **5.36 GB/tok**.
   - Ceiling: **46.6 tok/s** (at 250 GB/s) / **50.9 tok/s** (at 273 GB/s).

2. **MTP-3 (k = 3, 4 verify positions, BF16 draft LM head):**
   - Union of experts across 4 positions: `1 - (248/256)^4 = 11.92%` -> `0.1192 * 18,119 MB = 2,160 MB`.
   - Target verify pass: 3,616 MB (dense) + 2,160 MB (experts) + 1,017 MB (lm_head) + 120 MB (GDN) + 42 MB (KV) = **6.96 GB**.
   - Draft passes (3 steps, 1 MTP layer + full BF16 lm_head): `3 * (107 MB dense + 50 MB BF16 experts + 1,017 MB lm_head) = 3.52 GB`.
   - Total per MTP-3 round: **10.48 GB**.
   - At accepted length `a = 2.5` (hard sampled agent turns): `4.19 GB/tok` -> **59.6 tok/s** (250 GB/s) / **65.1 tok/s** (273 GB/s).
   - At accepted length `a = 3.0` (typical thinking/code): `3.49 GB/tok` -> **71.6 tok/s** (250 GB/s) / **78.2 tok/s** (273 GB/s).
   - At accepted length `a = 3.5` (high-accept code/greedy): `2.99 GB/tok` -> **83.5 tok/s** (250 GB/s) / **91.2 tok/s** (273 GB/s).

### B. Where the Headroom Lives (Phase 3 High-Impact Levers)

Look at what dominates the 10.48 GB MTP-3 round:
1. **BF16 dense trunk (GDN 2.02 GB + HC 0.69 GB + QSA 0.57 GB + shared_expert 0.29 GB = 3.57 GB, 34% of round):**
   - Quantizing GDN + QSA + shared_expert (2.89 GB BF16) to FP8 saves **1.44 GB/round** (~16% faster); to W6/NVFP4 saves **1.8 to 2.17 GB/round** (~20 to 26% faster).
2. **Draft LM head across 3 MTP steps (3 x 1.02 GB = 3.05 GB, 29% of round):**
   - Quantizing draft LM head to FP8 (`draft_lm_head_quantization: fp8`) saves **1.53 GB/round** (~17% faster) with zero change to target verification!
   - Pruning/shortlisting draft LM head vocab to 64K-96K rows (or INT4/W6) saves **2.0 to 2.5 GB/round** (~25% faster) while keeping exact verification!
3. **Combined Phase 3 ceiling (FP8/W6 GDN+QSA+shared + FP8/pruned draft LM head + MTP-3):**
   - Round bytes drop from 10.48 GB to **~6.5 to 7.2 GB**.
   - At `a = 3.0`: **104 to 115 tok/s** practical ceiling at 250 GB/s!
   - At `a = 3.3`: **115 to 127 tok/s** practical ceiling at 250 GB/s!

## 5. Multi-Stream Concurrency Ceiling (c=4, c=8)

At concurrency N with MTP-3, dense trunk (3.62 GB) and LM head (1.02 GB) are amortized across all N streams, while routed expert union saturates toward ~18.1 GB (at c=8 with MTP-3 = 32 rows, `1 - (248/256)^32 = 63.8%` = 11.6 GB).
- At c=4, MTP-3 (`a = 3.0`, 12 emitted tok/round): ~16.5 GB/round -> **~180 to 200 aggregate tok/s** (higher with quantized trunk/draft head).
- At c=8, MTP-3 (`a = 3.0`, 24 emitted tok/round): ~22.5 GB/round -> **~265 to 300 aggregate tok/s** (higher with quantized trunk/draft head).
