#!/usr/bin/env python3
"""Enable DFlash2 auxiliary hidden-state taps on the pinned Qwen4 vLLM image.

Idempotent and hash-checked against the pinned image's config.py and model.py.
Captures each tapped layer's mixed single-stream attention input (block_input)
in place with zero extra hyper-connection compute. When aux_hidden_state_layers
is empty (no speculation, MTP, or ngram), forward() returns the plain tensor.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

SITE = Path("/usr/local/lib/python3.14/dist-packages/vllm")
CONFIG_PATH = SITE / "model_executor/models/config.py"
MODEL_PATH = SITE / "models/qwen4_exp/nvidia/model.py"

CONFIG_SHA256 = "307e3633a8449cf0f401e976e3247a69504f9061be2eb7894b62b5af5e03848a"
MODEL_SHA256 = "7231086ca7f183da3806f30ffc9eb4f9e697c81e6471c206a715fcd2dd8a18cb"
MARKER = "# [qwen4-spark-dflash2-taps]"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected 1 match for {label}, found {count}")
    return text.replace(old, new, 1)


def patch_config() -> None:
    text = CONFIG_PATH.read_text()
    if MARKER in text:
        return
    digest = sha256_file(CONFIG_PATH)
    if digest != CONFIG_SHA256:
        raise RuntimeError(
            f"Unexpected config.py sha256: {digest} (expected {CONFIG_SHA256})"
        )
    text = replace_once(
        text,
        '            "mtp",\n            "ngram",\n            "ngram_gpu",\n        }:',
        '            "mtp",\n            "ngram",\n            "ngram_gpu",\n'
        f'            "dflash",  {MARKER}\n        }}:',
        "config.py dflash whitelist",
    )
    compile(text, str(CONFIG_PATH), "exec")
    CONFIG_PATH.write_text(text)


def patch_model() -> None:
    text = MODEL_PATH.read_text()
    if MARKER in text:
        return
    digest = sha256_file(MODEL_PATH)
    if digest != MODEL_SHA256:
        raise RuntimeError(
            f"Unexpected model.py sha256: {digest} (expected {MODEL_SHA256})"
        )
    text = replace_once(
        text,
        "    SupportsReplaySSM,\n    _require_is_multimodal,\n)",
        "    SupportsReplaySSM,\n    _require_is_multimodal,\n"
        f"    EagleModelMixin,  {MARKER}\n    SupportsEagle3,\n)",
        "model.py interface imports",
    )
    text = replace_once(
        text,
        "        ngram_context: torch.Tensor | None,\n"
        "    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:",
        "        ngram_context: torch.Tensor | None,\n"
        "        aux_hidden_states: list[torch.Tensor] | None = None,\n"
        "    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:",
        "model.py decoder layer signature",
    )
    text = replace_once(
        text,
        "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
        '        if self.layer_type == "linear_attention":',
        "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
        "        if aux_hidden_states is not None:\n"
        "            aux_hidden_states.append(block_input.clone())\n"
        '        if self.layer_type == "linear_attention":',
        "model.py block_input tap capture",
    )
    text = replace_once(
        text,
        "class Qwen4ExpModel(nn.Module):",
        "class Qwen4ExpModel(nn.Module, EagleModelMixin):",
        "model.py Qwen4ExpModel EagleModelMixin",
    )
    text = replace_once(
        text,
        "        block_output = None\n        injection = None\n        last_layer = None\n",
        "        block_output = None\n        injection = None\n        last_layer = None\n"
        "        aux_hidden_states: list[torch.Tensor] = []\n",
        "model.py aux_hidden_states init",
    )
    text = replace_once(
        text,
        "                ngram_context=ngram_context,\n            )",
        "                ngram_context=ngram_context,\n"
        "                aux_hidden_states=(\n"
        "                    aux_hidden_states\n"
        "                    if layer_idx in self.aux_hidden_state_layers\n"
        "                    else None\n"
        "                ),\n"
        "            )",
        "model.py aux_hidden_states pass-through",
    )
    text = replace_once(
        text,
        "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
        "        return sample_hidden_states",
        "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
        "        if self.aux_hidden_state_layers:\n"
        "            return sample_hidden_states, aux_hidden_states\n"
        "        return sample_hidden_states",
        "model.py aux_hidden_states return",
    )
    text = replace_once(
        text,
        "    IsHybrid,\n    SupportsReplaySSM,\n):",
        "    IsHybrid,\n    SupportsReplaySSM,\n    SupportsEagle3,\n):",
        "model.py SupportsEagle3",
    )
    compile(text, str(MODEL_PATH), "exec")
    MODEL_PATH.write_text(text)


def main() -> None:
    patch_config()
    patch_model()
    print("apply_dflash2_taps.py: DFlash2 taps ready")


if __name__ == "__main__":
    main()
