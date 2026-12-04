#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
HF_CACHE="${HF_CACHE:-~/.cache/huggingface}"
HF_CACHE="${HF_CACHE/#\~/$HOME}"
DERIVED_MODEL_CACHE="${DERIVED_MODEL_CACHE:-~/.cache/qwen4-vllm/derived}"
DERIVED_MODEL_CACHE="${DERIVED_MODEL_CACHE/#\~/$HOME}"
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:qwen4-arm64-cu132@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67}"
GDN_MODEL=radixark-7d83fac3c8f0-gdn-fp8
if [ -f "$DERIVED_MODEL_CACHE/$GDN_MODEL/config.json" ] && \
   [ -f "$DERIVED_MODEL_CACHE/$GDN_MODEL/model.safetensors.index.json" ]; then
  exit 0
fi
mkdir -p "$HF_CACHE" "$DERIVED_MODEL_CACHE"
docker run --rm -i --user "$(id -u):$(id -g)" --entrypoint python3 \
  -e HOME=/tmp -e HF_HOME=/hf-cache -e "HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}" \
  -v "$HF_CACHE:/hf-cache" -v "$DERIVED_MODEL_CACHE:/derived-models" \
  -v "$PWD/tools:/tools:ro" "$VLLM_IMAGE" - "$GDN_MODEL" <<'PY'
import json
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

sys.path.insert(0, "/tools")
from quantize_trunk_fp8 import REVISION, convert

repo = "RadixArk/Qwen4-35B-A3B-NVFP4"
try:
    source = Path(snapshot_download(repo, revision=REVISION, local_files_only=True))
except LocalEntryNotFoundError:
    source = Path(snapshot_download(repo, revision=REVISION))
index = source / "model.safetensors.index.json"
if not index.is_file():
    source = Path(snapshot_download(repo, revision=REVISION))
else:
    shard_names = set(json.loads(index.read_text())["weight_map"].values())
    if any(not (source / name).is_file() for name in shard_names):
        source = Path(snapshot_download(repo, revision=REVISION))
torch.set_num_threads(4)
convert(source, Path("/derived-models") / sys.argv[1], "gdn")
PY
