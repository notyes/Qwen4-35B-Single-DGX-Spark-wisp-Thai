#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (NVFP4) on one DGX Spark via vllm serve.
# All knobs come from environment variables (see .env.example).
set -euo pipefail

MODEL_ID="${MODEL_ID:-RadixArk/Qwen4-35B-A3B-NVFP4}"
MODEL_REVISION="${MODEL_REVISION:-7d83fac3c8f038eebf69d6373e332853fb5001a7}"
MODEL_PATH="${MODEL_PATH:-}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen4-35B-A3B}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.60}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-bf16}"
ENGRAM_DISK_OFFLOAD="${ENGRAM_DISK_OFFLOAD:-true}"
DISABLE_FLASHINFER_AUTOTUNE="${DISABLE_FLASHINFER_AUTOTUNE:-1}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"
# MTP speculative decoding (built-in 1-layer MTP head). Empty = recipe default;
# "off" disables it; any other value is passed verbatim as JSON.
DEFAULT_SPECULATIVE_CONFIG='{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}'
SPECULATIVE_CONFIG="${SPECULATIVE_CONFIG:-$DEFAULT_SPECULATIVE_CONFIG}"

# Prefer a local snapshot path when it exists; otherwise serve the hub id.
args=()
if [ -n "$MODEL_PATH" ] && [ -f "$MODEL_PATH/config.json" ]; then
  MODEL_TARGET="$MODEL_PATH"
else
  MODEL_TARGET="$MODEL_ID"
  args+=(--revision "$MODEL_REVISION")
fi

args+=(
  "$MODEL_TARGET"
  --served-model-name "$SERVED_MODEL_NAME"
  --host "$HOST" --port "$PORT"
  --trust-remote-code
  --dtype bfloat16
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --max-model-len "$MAX_MODEL_LEN"
  --enable-auto-tool-choice
  --tool-call-parser qwen4
  --reasoning-parser qwen4
)

if [ -n "$INDEXER_KV_DTYPE" ]; then
  args+=(--attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE")
fi
if [ "$ENGRAM_DISK_OFFLOAD" = "true" ] || [ "$ENGRAM_DISK_OFFLOAD" = "1" ]; then
  args+=(--engram-config '{"disk_offload":true}')
fi
if [ "$DISABLE_FLASHINFER_AUTOTUNE" = "1" ] || [ "$DISABLE_FLASHINFER_AUTOTUNE" = "true" ]; then
  args+=(--disable-flashinfer-autotune)
fi
case "$SPECULATIVE_CONFIG" in
  off|none|false|0) ;;
  *) args+=(--speculative-config "$SPECULATIVE_CONFIG") ;;
esac
if [ -n "$EXTRA_VLLM_ARGS" ]; then
  # Deliberate word split so .env can carry several flags in one string.
  read -r -a extra <<< "$EXTRA_VLLM_ARGS"
  args+=("${extra[@]}")
fi

echo "serve.sh: exec vllm serve ${args[*]}"
exec vllm serve "${args[@]}"
