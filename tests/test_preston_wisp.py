import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.bin = self.home / "bin"
        self.bin.mkdir()
        self.log = self.home / "calls"
        self.env = {**os.environ, "WISP_HOME": str(self.home), "CALLS": str(self.log),
                    "PATH": f"{self.bin}:{os.environ['PATH']}"}
        self.stub("docker", """if [[ "$1" == ps ]]; then
  printf '%s' "${RUNNING:-}"
else
  printf '%s|%s|%s|%s\\n' "$*" "$WISP_MODEL_PATH" "$WISP_SPECULATIVE_CONFIG" "$WISP_API_MODEL" >> "$CALLS"
fi""")
        self.stub("ss", 'printf "%s" "${LISTENER:-}"')
        self.stub("awk", 'printf "%s\\n" "${MEM_KIB:-120000000}"')

    def stub(self, name, body):
        path = self.bin / name
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + body + "\n")
        path.chmod(0o755)

    def run_wisp(self, action, **env):
        return subprocess.run(["bash", str(ROOT / "wisp.sh"), action],
                              env={**self.env, **env}, capture_output=True, text=True)

    def model(self, mode="WispThai", missing=False):
        name = "Qwen4-35B-A3B-NVFP4" + (f"-{mode}" if mode else "")
        d = self.home / "models" / name
        d.mkdir(parents=True)
        shards = [f"model-{n:05d}-of-00011.safetensors" for n in range(1, 12)]
        (d / "config.json").write_text("{}")
        (d / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {str(i): v for i, v in enumerate(shards)}}))
        for name in shards[:-1] if missing else shards:
            (d / name).write_text("fixture")

    def assert_blocked(self, diagnostic, **env):
        r = self.run_wisp("start", **env)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(diagnostic, r.stderr)
        self.assertFalse(self.log.exists())

    def test_help_does_not_touch_docker(self):
        self.assertEqual(self.run_wisp("help").returncode, 0)
        self.assertFalse(self.log.exists())

    def test_invalid_port_and_context(self):
        self.assert_blocked("Invalid WISP_PORT", WISP_PORT="65536")
        self.assert_blocked("Invalid WISP_CONTEXT", WISP_CONTEXT="0")
        self.assert_blocked("Invalid WISP_PORT", WISP_PORT="00")

    def test_absent_and_partial_models(self):
        self.assert_blocked("Missing target")
        self.model(missing=True)
        self.assert_blocked("Missing or invalid checkpoint shards")

    def test_port_running_or_low_memory(self):
        self.model()
        self.assert_blocked("Port 18892 is in use", LISTENER="LISTEN")
        self.assert_blocked("existing Qwen4 server", RUNNING="qwen4-sglang")
        self.assert_blocked("at least 100 GiB", MEM_KIB="1000")

    def test_target_only_defaults(self):
        self.model()
        r = self.run_wisp("start")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--env-file /dev/null -p qwen4-wisp -f compose.wisp.yaml up -d --wait"
                      "|/models/Qwen4-35B-A3B-NVFP4-WispThai|off|Qwen4-35B-A3B-WispThai", self.log.read_text())

    def test_stock_and_draft_are_explicit(self):
        self.model(mode="")
        self.assert_blocked("Missing DFlash2 snapshot", WISP_VARIANT="stock", WISP_DFLASH="1")
        draft = self.home / "models" / "Qwen4-35B-A3B-Dflash2"
        draft.mkdir()
        (draft / "config.json").write_text("{}")
        (draft / "model.safetensors").write_text("fixture")
        r = self.run_wisp("start", WISP_VARIANT="stock", WISP_DFLASH="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("|/models/Qwen4-35B-A3B-NVFP4||Qwen4-35B-A3B-Stock", self.log.read_text())

    def test_stop_scopes_to_test_project(self):
        self.assertEqual(self.run_wisp("stop").returncode, 0)
        self.assertIn("-p qwen4-wisp -f compose.wisp.yaml stop vllm", self.log.read_text())
