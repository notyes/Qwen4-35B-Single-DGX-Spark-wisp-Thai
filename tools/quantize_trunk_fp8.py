"""Build a scoped mixed checkpoint from the pinned RadixArk snapshot on Spark."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import struct

from safetensors import safe_open
import torch


REVISION = "7d83fac3c8f038eebf69d6373e332853fb5001a7"
SCOPE = re.compile(
    r"model\.language_model\.layers\.\d+\.(?:"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)|"
    r"self_attn\.(?:[qkvo]_proj|indexer\.index_qk_proj)|"
    r"mlp\.shared_expert\.(?:down_proj|gate_proj|up_proj))\.weight"
)
BLOCK = 128
FP8 = torch.float8_e4m3fn
MAX_FP8 = torch.finfo(FP8).max
EXPECTED = {
    "trunk": {"linear_attn": 90, "self_attn": 50, "mlp": 120},
    "gdn": {"linear_attn": 90},
}


def quantize(weight):
    rows, cols = weight.shape
    if weight.dtype != torch.bfloat16 or rows % BLOCK or cols % BLOCK:
        raise ValueError(f"expected block-aligned BF16, got {weight.shape} {weight.dtype}")
    blocks = weight.float().reshape(rows // BLOCK, BLOCK, cols // BLOCK, BLOCK)
    amax = blocks.abs().amax(dim=(1, 3), keepdim=True)
    if not torch.isfinite(amax).all():
        raise ValueError("nonfinite input")
    scales = torch.where(amax == 0, 1.0, amax / MAX_FP8).contiguous()
    encoded = (blocks / scales).clamp(-MAX_FP8, MAX_FP8).to(FP8).reshape(rows, cols)
    return encoded.contiguous(), scales


def load_json(path):
    return json.loads(path.read_text())


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n")


def scale_key(name):
    return name.removesuffix(".weight") + ".weight_scale"


def rewrite_shard(source, dest, selected):
    with source.open("rb") as src, safe_open(source, framework="pt", device="cpu") as tensors:
        header_len = struct.unpack("<Q", src.read(8))[0]
        old = json.loads(src.read(header_len))
        new = {}
        if "__metadata__" in old:
            new["__metadata__"] = old.pop("__metadata__")
        if not selected <= old.keys():
            raise ValueError(f"index/header mismatch for {source}")
        offset = 0

        def entry(name, dtype, shape, size):
            nonlocal offset
            new[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
            offset += size

        def ordered(item):
            return item[1]["data_offsets"]

        layout = sorted(old.items(), key=ordered)
        for name, info in layout:
            start, end = info["data_offsets"]
            shape = info["shape"]
            if name not in selected:
                entry(name, info["dtype"], shape, end - start)
                continue
            rows, cols = shape
            if info["dtype"] != "BF16" or rows % BLOCK or cols % BLOCK:
                raise ValueError(f"unexpected dtype/shape for {name}: {info}")
            if end - start != 2 * rows * cols or scale_key(name) in old:
                raise ValueError(f"unexpected layout for {name}")
            scale_shape = [rows // BLOCK, 1, cols // BLOCK, 1]
            entry(name, "F8_E4M3", shape, rows * cols)
            entry(scale_key(name), "F32", scale_shape, 4 * math.prod(scale_shape))

        header = json.dumps(new, separators=(",", ":"), ensure_ascii=True).encode()
        header += b" " * (-len(header) % 8)
        with dest.open("xb") as out:
            out.write(struct.pack("<Q", len(header)))
            out.write(header)
            for name, info in layout:
                if name in selected:
                    weight, scales = quantize(tensors.get_tensor(name))
                    out.write(memoryview(weight.view(torch.uint8).numpy()).cast("B"))
                    out.write(memoryview(scales.numpy()).cast("B"))
                else:
                    start, end = info["data_offsets"]
                    src.seek(8 + header_len + start)
                    remaining = end - start
                    while remaining:
                        data = src.read(min(remaining, 8 << 20))
                        if not data:
                            raise ValueError(f"short read for {name}")
                        out.write(data)
                        remaining -= len(data)
            if out.tell() != 8 + len(header) + offset:
                raise ValueError(f"byte count mismatch for {dest}")

    with safe_open(dest, framework="pt", device="cpu") as result:
        if set(result.keys()) != set(old) | {scale_key(name) for name in selected}:
            raise ValueError(f"unexpected keys in {dest}")
        for name in selected:
            weight = result.get_slice(name)
            scale = result.get_tensor(scale_key(name))
            if weight.get_dtype() != "F8_E4M3" or scale.shape != tuple(new[scale_key(name)]["shape"]):
                raise ValueError(f"bad FP8 round trip for {name}")
            if not torch.isfinite(scale).all() or not (scale > 0).all():
                raise ValueError(f"bad scales for {name}")
    return offset - sum(info["data_offsets"][1] - info["data_offsets"][0] for info in old.values())


def convert(source, output, scope):
    if source.name != REVISION:
        raise ValueError(f"expected source revision {REVISION}")
    index_file = "model.safetensors.index.json"
    config_file = "config.json"
    modelopt_file = "hf_quant_config.json"
    index = load_json(source / index_file)
    cfg = load_json(source / config_file)
    modelopt = load_json(source / modelopt_file)
    weights = index["weight_map"]
    expected = EXPECTED[scope]
    selected = {
        name for name in weights
        if SCOPE.fullmatch(name) and name.split(".")[4] in expected
    }
    counts = {block: sum(name.split(".")[4] == block for name in selected) for block in expected}
    if counts != expected:
        raise ValueError(f"unexpected selection: {counts}")
    for quant, ignored in (
        (cfg["quantization_config"], "ignore"),
        (modelopt["quantization"], "exclude_modules"),
    ):
        if quant["quant_algo"] != "MIXED_PRECISION":
            raise ValueError("expected ModelOpt mixed precision")
        modules = {name.removesuffix(".weight") for name in selected}
        if modules & quant["quantized_layers"].keys():
            raise ValueError("selected module was already quantized")
        quant["quantized_layers"].update({name: {"quant_algo": "FP8_PB_WO"} for name in sorted(modules)})
        scopes = {
            ".".join(name.split(".")[:5]) + "*"
            if ".mlp." not in name else name.split(".shared_expert.")[0] + ".shared_expert*"
            for name in modules
        }
        if not scopes <= set(quant[ignored]):
            raise ValueError(f"missing expected ignore scopes in {ignored}")
        quant[ignored] = [name for name in quant[ignored] if name not in scopes]

    stage = output.with_name(output.name + ".building")
    if output.exists():
        raise FileExistsError(output)
    stage.mkdir()
    by_shard = {}
    for name in selected:
        shard = weights[name]
        by_shard.setdefault(shard, set()).add(name)
        scales = scale_key(name)
        if scales in weights:
            raise ValueError(f"unexpected existing scale: {scales}")
        weights[scales] = shard
    delta = 0
    for path in sorted(source.iterdir()):
        if not path.is_file() or path.name in {index_file, config_file, modelopt_file}:
            continue
        if path.name in by_shard:
            saved = -rewrite_shard(path, stage / path.name, by_shard[path.name])
            delta += saved
            print(f"{path.name}: {len(by_shard[path.name])} matrices, {saved} bytes saved", flush=True)
        else:
            (stage / path.name).symlink_to(path.resolve())
    index["metadata"]["total_size"] -= delta
    if any(not (stage / shard).is_file() for shard in set(weights.values())):
        raise ValueError("index contains missing shard")
    write_json(stage / index_file, index)
    write_json(stage / config_file, cfg)
    write_json(stage / modelopt_file, modelopt)
    os.rename(stage, output)
    print(f"{counts}: saved {delta} bytes, checkpoint at {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scope", choices=EXPECTED, default="trunk")
    args = parser.parse_args()
    torch.set_num_threads(4)
    convert(args.source, args.output, args.scope)
