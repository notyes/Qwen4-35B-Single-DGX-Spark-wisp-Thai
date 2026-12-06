#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
die() { printf '%s\n' "$*" >&2; exit 1; }

export WISP_HOME="${WISP_HOME:-$HOME/preston-wisp}"
[[ "$WISP_HOME" == /* && "$WISP_HOME" != / ]] || die 'WISP_HOME must be an absolute path other than /.'
base="$WISP_HOME/models/Qwen4-35B-A3B-NVFP4"
thai="$WISP_HOME/models/Qwen4-35B-A3B-NVFP4-WispThai"
draft="$WISP_HOME/models/Qwen4-35B-A3B-Dflash2"
model_rev=7d83fac3c8f038eebf69d6373e332853fb5001a7
draft_rev=cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
file_host=127.0.0.1
file_port=18892
if [[ -f .env.wisp ]]; then
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    case "$line" in
      ''|\#*) ;;
      WISP_HOST=*) file_host="${line#*=}" ;;
      WISP_PORT=*) file_port="${line#*=}" ;;
      *) die '.env.wisp supports only unquoted WISP_HOST and WISP_PORT settings.' ;;
    esac
  done < .env.wisp
fi
export WISP_PORT="${WISP_PORT:-$file_port}" WISP_HOST="${WISP_HOST:-$file_host}"
export WISP_CONTEXT="${WISP_CONTEXT:-16384}"
[[ "$WISP_PORT" =~ ^[1-9][0-9]{0,4}$ ]] && (( WISP_PORT <= 65535 )) || die 'Invalid WISP_PORT.'
[[ "$WISP_CONTEXT" =~ ^[1-9][0-9]{0,5}$ ]] && (( WISP_CONTEXT <= 262144 )) || die 'Invalid WISP_CONTEXT.'
case "$WISP_HOST" in 127.0.0.1|0.0.0.0) ;; *) die 'Use WISP_HOST=127.0.0.1 or 0.0.0.0.';; esac

case "${WISP_VARIANT:-thai}" in
  thai) export WISP_MODEL_PATH="/models/${thai##*/}" WISP_API_MODEL=Qwen4-35B-A3B-WispThai; target="$thai" ;;
  stock) export WISP_MODEL_PATH="/models/${base##*/}" WISP_API_MODEL=Qwen4-35B-A3B-Stock; target="$base" ;;
  *) die 'Use WISP_VARIANT=thai or stock.' ;;
esac
case "${WISP_DFLASH:-0}" in
  0) export WISP_SPECULATIVE_CONFIG=off ;;
  1) export WISP_SPECULATIVE_CONFIG='' ;;
  *) die 'Use WISP_DFLASH=0 or 1.' ;;
esac
compose=(docker compose --env-file /dev/null -p qwen4-wisp -f compose.wisp.yaml)
require_target() {
    [[ -s "$target/config.json" && -s "$target/model.safetensors.index.json" ]] ||
      die "Missing target: $target. Run bash wisp.sh prepare first."
    python3 - "$target" <<'PY'
import json
from pathlib import Path
import re
import sys

target = Path(sys.argv[1])
shards = set(json.loads((target / "model.safetensors.index.json").read_text())["weight_map"].values())
if len(shards) != 11 or any(not re.fullmatch(r"model-\d{5}-of-00011\.safetensors", name)
                           or not (target / name).is_file() or (target / name).stat().st_size == 0
                           for name in shards):
    sys.exit("Missing or invalid checkpoint shards.")
PY
}
draft_ready() {
  [[ -s "$draft/config.json" && -s "$draft/model.safetensors" ]]
}
download_draft() {
    command -v hf >/dev/null || die 'Missing command: hf'
    mkdir -p "$WISP_HOME/models"
    HF_HOME="$WISP_HOME/cache/huggingface" hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision "$draft_rev" --local-dir "$draft"
}
check_running() {
  running=$(docker ps --format '{{.Names}}') || die 'Cannot inspect running containers.'
  if grep -Exq 'qwen4-sglang|qwen4-35b-vllm' <<< "$running"; then
    die 'Another Qwen4 server is running. Pause it yourself before starting Wisp.'
  fi
}
action="${1:-help}"
case "$action" in
  prepare)
    [[ ! -e "$thai" && ! -L "$thai" ]] || die "Wisp weights already exist: $thai"
    for cmd in hf python3 git curl cargo; do command -v "$cmd" >/dev/null || die "Missing command: $cmd"; done
    mkdir -p "$WISP_HOME/models"
    cache_free=$(df -Pk "$WISP_HOME" | awk 'NR==2{print $4}')
    [[ "$cache_free" =~ ^[0-9]+$ ]] && (( cache_free >= 110*1024*1024 )) || die 'Allow at least 110 GiB free for weights and the build.'
    work=$(mktemp -d "$WISP_HOME/build.XXXXXX")
    printf 'Build files: %s\n' "$work"
    HF_HOME="$WISP_HOME/cache/huggingface" hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision "$model_rev" --local-dir "$base"
    wisp_rev=26e1aa48fabbd3b409659c8e664ded53326d078d
    git init -q "$work/wisp"
    git -C "$work/wisp" fetch --depth 1 https://github.com/centillex-labs/wisp.git "$wisp_rev"
    git -C "$work/wisp" checkout --detach FETCH_HEAD
    [[ "$(git -C "$work/wisp" rev-parse HEAD)" == "$wisp_rev" ]] || die 'Unexpected Wisp source revision.'
    CARGO_TARGET_DIR="$work/wisp/target" cargo build --manifest-path "$work/wisp/Cargo.toml" --locked --release -p wisp-cli --bin wisp --no-default-features
    python3 -m venv "$work/venv"
    "$work/venv/bin/python" -m pip install 'gguf==0.18.0'
    curl -fL --retry 3 -o "$work/activations.gguf" \
      'https://huggingface.co/centillex/Qwen4-35B-A3B-TH-GGUF/resolve/307d0ebb81350a2af5159f11bc8dc00daec7a438/qwen4_thai_activations.gguf'
    curl -fL --retry 3 --max-filesize 16777216 --range 0-16777215 -o "$work/source-header.bin" \
      'https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF-old/resolve/139730111990ae9f6dee8c4660d15a3b7a127c95/Qwen4-35B-A3B-Q4_K_M.gguf'
    args=(--model "$base" --source-gguf "$work/source-header.bin" --activations "$work/activations.gguf"
          --wisp-bin "$work/wisp/target/release/wisp" --wisp-program "$work/wisp/examples/qwen4_thai_fix.wisp" --out "$thai")
    "$work/venv/bin/python" wisp/wisp_thai.py "${args[@]}"
    ;;
  draft) download_draft ;;
  fast-start)
    [[ "${WISP_DFLASH:-0}" == 1 ]] || die 'Use ./start.sh for the DFlash2 preset.'
    require_target
    check_running
    if ! draft_ready; then
      download_draft
      draft_ready || die 'Downloaded DFlash2 snapshot is incomplete.'
    fi
    check_running
    if grep -Fxq 'qwen4-35b-vllm-wisp' <<< "$running"; then
      "${compose[@]}" stop vllm
    fi
    exec bash ./wisp.sh start
    ;;
  config) "${compose[@]}" config ;;
  start)
    require_target
    if [[ "${WISP_DFLASH:-0}" == 1 ]]; then
      draft_ready || die 'Missing DFlash2 snapshot. Run bash wisp.sh draft first.'
    fi
    command -v ss >/dev/null || die 'Missing command: ss'
    listeners=$(ss -H -ltn "sport = :$WISP_PORT") || die 'Cannot check test port.'
    [[ -z "$listeners" ]] || die "Port $WISP_PORT is in use. Stop only the intended test server or choose another port."
    check_running
    if grep -Fxq 'qwen4-35b-vllm-wisp' <<< "$running"; then
      die 'The existing Qwen4 Wisp server is running. Stop it before starting another.'
    fi
    avail=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
    [[ "$avail" =~ ^[0-9]+$ ]] && (( avail >= 100*1024*1024 )) ||
      die 'Need at least 100 GiB available before this test. Stop other inference manually.'
    mkdir -p "$WISP_HOME/cache"/{huggingface,vllm,flashinfer,triton}
    "${compose[@]}" up -d --wait
    printf 'Test API: http://127.0.0.1:%s/v1   model: %s\n' "$WISP_PORT" "$WISP_API_MODEL"
    ;;
  stop) "${compose[@]}" stop vllm ;;
  logs)
    case "${2:-}" in
      --raw) "${compose[@]}" logs --tail=100 -f vllm ;;
      '')
        "${compose[@]}" logs --tail=100 -f vllm 2>&1 | awk '
          BEGIN { ansi = sprintf("%c", 27) "[[][0-9;]*m" }
          {
            line = $0
            gsub(ansi, "", line)
            if (line ~ /\(RustFrontend pid=[0-9]+\)[[:space:]]+INFO[[:space:]]/ &&
                line ~ /\[access_log\.rs:[0-9]+\][[:space:]]+HTTP response[[:space:]]/ &&
                line ~ /[[:space:]]method=GET[[:space:]]+uri="\/health"[[:space:]]/ &&
                line ~ /[[:space:]]status=200([[:space:]]|$)/) next
            print
            fflush()
          }'
        ;;
      *) die 'Usage: bash wisp.sh logs [--raw]' ;;
    esac
    ;;
  help|-h|--help) printf '%s\n' 'Usage: bash wisp.sh {prepare|draft|config|start|stop|logs}' ;;
  *) die "Unknown command: $action" ;;
esac
