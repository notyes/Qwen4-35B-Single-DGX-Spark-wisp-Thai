import base64
from pathlib import Path
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "wisp"))
import wisp_thai as wisp


class HeadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)

    def checkpoint(self, data, overlap=False):
        h = {"lm_head.weight": {"dtype": "BF16", "shape": [2, 32], "data_offsets": [2, 130]},
             "unrelated": {"dtype": "U8", "shape": [2], "data_offsets": [129, 131] if overlap else [0, 2]}}
        header = json.dumps(h).encode()
        data.write_bytes(struct.pack("<Q", len(header)) + header + b"xy" + b"A" * 128 + b"tail")

    def test_roundtrip_preserves_other_bytes(self):
        model = self.path / "model"
        model.mkdir()
        old = model / "model.safetensors"
        self.checkpoint(old)
        (model / "config.json").write_text("{}")
        old_bytes = old.read_bytes()
        offset, size = wisp.safetensor_head(old, "lm_head.weight", (2, 32))
        source = self.path / "replacement"
        source.write_bytes(b"B" * size)
        result = self.path / "tiny.gguf"
        wisp.write_mini_head(result, source, 0, (2, 32))
        start, length = wisp.gguf_head(result, (2, 32))
        self.assertEqual(result.read_bytes()[start:start + length], b"B" * 128)
        dest = self.path / "dest"
        wisp.stage_snapshot(model, dest, old.name, result, start, offset, length)
        self.assertEqual(old.read_bytes(), old_bytes)
        self.assertEqual((dest / old.name).read_bytes(),
                         old_bytes[:offset] + b"B" * size + old_bytes[offset + size:])
        self.assertEqual((dest / "config.json").read_text(), "{}")
        with self.assertRaisesRegex(ValueError, "new output"):
            wisp.stage_snapshot(model, dest, old.name, result, start, offset, length)

    def test_unmodified_head_does_not_publish(self):
        model = self.path / "model"
        model.mkdir()
        old = model / "model.safetensors"
        self.checkpoint(old)
        offset, size = wisp.safetensor_head(old, "lm_head.weight", (2, 32))
        dest = self.path / "dest"
        with self.assertRaisesRegex(ValueError, "unchanged"):
            wisp.stage_snapshot(model, dest, old.name, old, offset, offset, size)
        self.assertFalse(dest.exists())

    def test_rejects_overlap_and_wrong_width(self):
        p = self.path / "bad"
        self.checkpoint(p, overlap=True)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            wisp.safetensor_head(p, "lm_head.weight", (2, 32))
        with self.assertRaisesRegex(ValueError, "Expected BF16"):
            wisp.safetensor_head(p, "lm_head.weight", (2, 16))

    def test_native_token_rows_and_reserved(self):
        ranks = self.path / "tiktoken.model"
        ranks.write_bytes(b"QQ== 0\n" + base64.b64encode(b" ") + b" 1\n")
        config = {"added_tokens_decoder": {"2": {"content": "<end>"}}}
        wisp.compare_vocab(ranks, config, ["A", "Ġ", "<end>", "[PAD3]"], [1, 1, 3, 5])
        for strings, regex in [(["Ġ", "A", "<end>", "[PAD3]"], "byte sequence"),
                               (["A", "Ġ", "<other>", "[PAD3]"], "Special token"),
                               (["A", "Ġ", "<end>", "live"], "unused placeholder")]:
            with self.subTest(strings=strings), self.assertRaisesRegex(ValueError, regex):
                wisp.compare_vocab(ranks, config, strings, [1, 1, 3, 5])

    def test_profile_rejects_mxfp8(self):
        layers = {"model.mlp.experts": {"quant_algo": "NVFP4"}, "ple": {"quant_algo": "FP8"}}
        config = {"quantization": {"quantized_layers": layers}}
        wisp.check_profile(config)
        layers["dense"] = {"quant_algo": "MXFP8"}
        with self.assertRaisesRegex(ValueError, "original"):
            wisp.check_profile(config)

    def test_wisp_transform(self):
        src = "function xy()\nend\n// Main Pipeline\noriginal();"
        self.assertNotIn("original();", wisp.patch_program(src))
        self.assertIn("'BF16'", wisp.patch_program(src))
        with self.assertRaisesRegex(ValueError, "marker"):
            wisp.patch_program("")

    def test_rejects_wrong_metadata_digest(self):
        source = self.path / "source"
        source.write_bytes(b"example")
        with patch.object(wisp, "TRUNK_PREFIX_SIZE", 7):
            with self.assertRaisesRegex(ValueError, "pinned GGUF"):
                wisp.metadata_only(source, self.path / "out")


