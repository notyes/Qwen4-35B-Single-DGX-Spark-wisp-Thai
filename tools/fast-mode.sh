#!/usr/bin/env bash
# Fast mode: serve Qwen4-35B-A3B with the Hibana engine and 3-bit routed experts.
# Called by start.sh when MODE=fast (start.sh has already loaded .env).
set -euo pipefail
cd "$(dirname "$0")/.."
RECIPE_DIR="$PWD"

HIBANA_REPO="${HIBANA_REPO:-https://github.com/prestonlogan/hibana.git}"
HIBANA_REV="${HIBANA_REV:-4073e1ff7abb5bf0632420f66b09fe9a9e75f5a0}"
HIBANA_DIR="${HIBANA_DIR:-~/.cache/qwen4-hibana/hibana}"
HIBANA_DIR="${HIBANA_DIR/#\~/$HOME}"
W3_REPO="${W3_REPO:-prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana}"
W3_REVISION="${W3_REVISION:-4c786e3ed901beeb9f6b9c5f6fcf13f19f45fb68}"
W3_DIR="${W3_DIR:-~/.cache/qwen4-hibana/w3-${W3_REVISION:0:12}}"
W3_DIR="${W3_DIR/#\~/$HOME}"
STATE_DIR="$HOME/.cache/qwen4-hibana"
PIDFILE="$STATE_DIR/hibana.pid"
LOG="$STATE_DIR/hibana.log"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"

die() { echo "fast-mode: $*" >&2; exit 1; }

command -v uv >/dev/null || die "uv is required (https://docs.astral.sh/uv/)"
command -v git >/dev/null || die "git is required"
[ -x /usr/local/cuda/bin/nvcc ] || die "CUDA 13 toolkit not found at /usr/local/cuda (Hibana compiles its kernels)"

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  die "Hibana is already running (pid $(cat "$PIDFILE")); ./tools/stop-fast.sh first"
fi
if docker ps -q --filter name='^qwen4-35b-vllm$' 2>/dev/null | grep -q .; then
  die "the vLLM container qwen4-35b-vllm is running; docker compose down first (both modes need the GPU memory)"
fi
mkdir -p "$STATE_DIR"

# 1. Hibana, pinned.
if [ ! -d "$HIBANA_DIR/.git" ]; then
  git clone --quiet "$HIBANA_REPO" "$HIBANA_DIR"
fi
if [ "$(git -C "$HIBANA_DIR" rev-parse HEAD)" != "$HIBANA_REV" ]; then
  git -C "$HIBANA_DIR" fetch --quiet origin
  git -C "$HIBANA_DIR" checkout --quiet --detach "$HIBANA_REV"
fi
(cd "$HIBANA_DIR" && uv sync --quiet)

# 2. The 3-bit expert checkpoint, pinned (about 13 GB).
if [ ! -f "$W3_DIR/manifest.json" ] || [ "$(cat "$W3_DIR/.revision" 2>/dev/null)" != "$W3_REVISION" ]; then
  offline="${HF_HUB_OFFLINE:-0}"
  [ "$offline" = "1" ] && die "HF_HUB_OFFLINE=1 but $W3_DIR is missing or incomplete"
  echo "fast-mode: downloading $W3_REPO@${W3_REVISION:0:12} to $W3_DIR"
  uvx --from 'huggingface_hub[hf_xet]' hf download "$W3_REPO" \
    --revision "$W3_REVISION" --local-dir "$W3_DIR" >/dev/null
  [ -f "$W3_DIR/manifest.json" ] || die "download finished without manifest.json"
  echo "$W3_REVISION" > "$W3_DIR/.revision"
fi

# 3. Same freeze protection as the vLLM path: drop the page cache before loading.
sync
if docker image inspect busybox:1 >/dev/null 2>&1; then
  docker run --rm --privileged busybox:1 \
    sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' \
    && echo "fast-mode: dropped page cache" \
    || echo "fast-mode: drop_caches failed (continuing anyway)" >&2
else
  echo "fast-mode: busybox:1 image not present; skipping cache drop" >&2
fi

# 4. Serve. HF_HOME follows HF_CACHE so the RadixArk snapshot is shared with vLLM mode.
HF_CACHE="${HF_CACHE:-~/.cache/huggingface}"
export HF_HOME="${HF_CACHE/#\~/$HOME}"
HIBANA_CONFIG_FILE="${HIBANA_CONFIG_FILE:-tools/hibana-fast.env}"
case "$HIBANA_CONFIG_FILE" in /*) ;; *) HIBANA_CONFIG_FILE="$RECIPE_DIR/$HIBANA_CONFIG_FILE" ;; esac
[ -f "$HIBANA_CONFIG_FILE" ] || die "config file $HIBANA_CONFIG_FILE not found"
export HIBANA_CONFIG_FILE
export HIBANA_W3_CHECKPOINT="$W3_DIR"
export HIBANA_MODEL_ALIAS="${SERVED_MODEL_NAME:-Qwen4-35B-A3B}"
# Own compile cache: a ~/.triton left root-owned by an earlier container run
# would otherwise stop the first kernel build.
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$STATE_DIR/triton}"
mkdir -p "$TRITON_CACHE_DIR"
[ -f "$LOG" ] && mv -f "$LOG" "$LOG.1"
cd "$HIBANA_DIR"
nohup uv run hibana serve qwen4 --host "$HOST" --port "$PORT" >"$LOG" 2>&1 &
echo $! >"$PIDFILE"
echo "fast-mode: Hibana starting (pid $(cat "$PIDFILE"), log $LOG)"
echo "fast-mode: the first start compiles kernels (a few minutes)"

# 5. Wait for health.
for _ in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
    echo
    echo "Qwen4-35B-A3B (fast mode, Hibana) serving at http://127.0.0.1:${PORT}/v1"
    echo "Run ./tools/check.py to verify all capabilities; ./tools/stop-fast.sh stops it."
    exit 0
  fi
  kill -0 "$(cat "$PIDFILE")" 2>/dev/null || { tail -n 40 "$LOG" >&2; rm -f "$PIDFILE"; die "Hibana exited during startup"; }
  sleep 5
done
die "not healthy after 15 minutes; see $LOG"
