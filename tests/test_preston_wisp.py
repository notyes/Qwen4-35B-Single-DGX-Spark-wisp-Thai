import json
import os
import select
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.checkout = self.home / "checkout"
        self.checkout.mkdir()
        self.launcher = self.checkout / "wisp.sh"
        self.launcher.write_text((ROOT / "wisp.sh").read_text())
        (self.checkout / "wisp/runtime").mkdir(parents=True)
        for name in ("serve.sh", "wisp-health-log.py"):
            shutil.copyfile(ROOT / "wisp/runtime" / name, self.checkout / "wisp/runtime" / name)
        self.start = self.checkout / "run.sh"
        self.start.write_text((ROOT / "run.sh").read_text())
        self.bin = self.home / "bin"
        self.bin.mkdir()
        self.log = self.home / "calls"
        self.running_file = self.home / "running"
        self.log_input = self.home / "docker-output"
        self.log_input.touch()
        self.env = {**os.environ, "HOME": str(self.home), "WISP_HOME": str(self.home), "CALLS": str(self.log), "LOG_INPUT": str(self.log_input), "RUNNING_FILE": str(self.running_file),
                    "PATH": f"{self.bin}:{os.environ['PATH']}"}
        self.env.pop("WISP_HOST", None)
        self.env.pop("WISP_PORT", None)
        self.env.pop("WISP_CONTEXT", None)
        self.env.pop("WISP_DFLASH", None)
        self.env.pop("WISP_VARIANT", None)
        self.stub("docker", """if [[ "$1" == ps ]]; then
  if [[ -f "$RUNNING_FILE" ]]; then cat "$RUNNING_FILE"; else printf '%s' "${RUNNING:-}"; fi
elif [[ "$*" == *" logs "* ]]; then
  cat "$LOG_INPUT"
  exit "${LOG_EXIT:-0}"
else
  printf '%s|%s|%s|%s\\n' "$*" "$WISP_MODEL_PATH" "$WISP_SPECULATIVE_CONFIG" "$WISP_API_MODEL" >> "$CALLS"
  printf '%s:%s context=%s\\n' "$WISP_HOST" "$WISP_PORT" "$WISP_CONTEXT" >> "$CALLS"
  if [[ "$*" == *" stop vllm" ]]; then : > "$RUNNING_FILE"; fi
fi""")
        self.stub("ss", 'printf "%s" "${LISTENER:-}"')
        self.stub("awk", 'case "${!#}" in /proc/meminfo) printf "%s\\n" "${MEM_KIB:-120000000}" ;; *) exec /usr/bin/awk "$@" ;; esac')

    def stub(self, name, body):
        path = self.bin / name
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + body + "\n")
        path.chmod(0o755)

    def run_wisp(self, action, *args, **env):
        return subprocess.run(["bash", str(self.launcher), action, *args],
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
        self.assert_blocked("Another Qwen4 server", RUNNING="qwen4-sglang")
        self.assert_blocked("at least 100 GiB", MEM_KIB="1000")

    def test_hibana_live_pid_blocks_wisp_without_touching_it(self):
        self.model()
        pidfile = self.home / ".cache/qwen4-hibana/hibana.pid"
        pidfile.parent.mkdir(parents=True)
        with subprocess.Popen(["sleep", "30"]) as hibana:
            try:
                pidfile.write_text(f"{hibana.pid}\n")
                self.assert_blocked("./tools/stop-fast.sh")
                r = subprocess.run(["bash", str(self.start)], env=self.env,
                                   capture_output=True, text=True)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("./tools/stop-fast.sh", r.stderr)
                self.assertFalse(self.log.exists())
                self.assertIsNone(hibana.poll())
                self.assertEqual(pidfile.read_text(), f"{hibana.pid}\n")
            finally:
                hibana.terminate()

    def test_invalid_hibana_pid_does_not_block_wisp(self):
        self.model()
        pidfile = self.home / ".cache/qwen4-hibana/hibana.pid"
        pidfile.parent.mkdir(parents=True)
        for value in ("0", "-1", "not-a-pid"):
            with self.subTest(value=value):
                pidfile.write_text(f"{value}\n")
                r = self.run_wisp("start")
                self.assertEqual(r.returncode, 0, r.stderr)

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

    def test_stop_entrypoint_only_targets_wisp_from_another_directory(self):
        launcher = self.checkout / ".stop.sh"
        shutil.copy2(ROOT / ".stop.sh", launcher)
        result = subprocess.run([str(launcher)], cwd=self.home, env=self.env,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.log.read_text().splitlines()
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].split("|")[0],
                         "compose --env-file /dev/null -p qwen4-wisp -f compose.wisp.yaml stop vllm")

    def test_stop_entrypoint_help_and_invalid_args_do_not_touch_docker(self):
        launcher = self.checkout / ".stop.sh"
        shutil.copy2(ROOT / ".stop.sh", launcher)
        for argument, expected in (("--help", 0), ("unexpected", 2)):
            with self.subTest(argument=argument):
                result = subprocess.run([str(launcher), argument], env=self.env,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, expected)
                self.assertIn("./.stop.sh", result.stdout + result.stderr)
                self.assertFalse(self.log.exists())

    def test_lan_file_and_override(self):
        (self.checkout / ".env.wisp").write_bytes(b"# LAN\r\nWISP_HOST=0.0.0.0\r\nWISP_PORT=19992")
        r = self.run_wisp("config")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("0.0.0.0:19992", self.log.read_text())
        r = self.run_wisp("config", WISP_HOST="127.0.0.1", WISP_PORT="19993")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("127.0.0.1:19993", self.log.read_text())

    def test_new_local_env_takes_priority_over_legacy_without_changing_it(self):
        legacy = self.checkout / ".env.wisp"
        legacy.write_text("WISP_HOST=0.0.0.0\nWISP_PORT=19993\n")
        (self.checkout / "wisp/local.env").write_text("WISP_HOST=127.0.0.1\nWISP_PORT=19994\n")
        r = self.run_wisp("config")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("127.0.0.1:19994", self.log.read_text())
        self.assertIn("WISP_PORT=19993", legacy.read_text())

    def test_normal_env_ignored(self):
        (self.checkout / ".env").write_text("WISP_HOST=0.0.0.0\nWISP_PORT=9000\n")
        r = self.run_wisp("config")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("127.0.0.1:18892", self.log.read_text())

    def test_config_is_not_sourced(self):
        marker = self.home / "must-not-exist"
        (self.checkout / ".env.wisp").write_text(f'touch "{marker}"\n')
        self.assert_blocked("supports only unquoted")
        self.assertFalse(marker.exists())

    def test_invalid_file_values_do_not_reach_docker(self):
        (self.checkout / ".env.wisp").write_text("WISP_HOST=127.0.0.1\nWISP_PORT=70000\n")
        self.assert_blocked("Invalid WISP_PORT")

    def test_logs_filter_only_successful_rust_health(self):
        rust = '(RustFrontend pid=218) INFO 12-06 15:20 [access_log.rs:47] HTTP response'
        health = f'{rust} client=127.0.0.1:44252 method=GET uri="/health" version=HTTP/1.1 status=200 latency=21µs'
        fail = health.replace("status=200", "status=503")
        request = health.replace('uri="/health"', 'uri="/v1/models"')
        similar = health.replace('uri="/health"', 'uri="/healthz"')
        color = "\x1b[32m" + health + "\x1b[0m"
        structural = "application says: " + health.replace("[access_log.rs:47]", "[other.rs:47]")
        self.log_input.write_text("\n".join([health, color, fail, request, similar, structural]) + "\n")
        r = self.run_wisp("logs")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), [fail, request, similar, structural])
        raw = self.run_wisp("logs", "--raw")
        self.assertEqual(raw.stdout, self.log_input.read_text())

    def run_serve_fixture(self, filter_setting=None, missing_filter=False):
        health = '(RustFrontend pid=23) INFO 12-07 11:00:14 [access_log.rs:47] HTTP response method=GET uri="/health" status=200'
        failure = health.replace("status=200", "status=503")
        other = health.replace('method=GET uri="/health"', 'method=POST uri="/v1/chat/completions"')
        self.stub("vllm", """printf '%s\\n' "$@" > "$CALLS"
printf '%s\\n' "$HEALTH" "$OTHER" "$(date +%z)"
printf '%s\\n' "$HEALTH" "$FAILURE" >&2
exit 42""")
        if missing_filter:
            (self.checkout / "wisp/runtime" / "wisp-health-log.py").unlink()
        env = {**self.env, "TZ": "ICT-7", "HEALTH": health, "FAILURE": failure, "OTHER": other,
               "SPECULATIVE_CONFIG": "off", "MODEL_PATH": str(self.home), "TARGET_QUANTIZATION_CONFIG": "off"}
        env.pop("WISP_LOG_HEALTH", None)
        if filter_setting is not None:
            env["WISP_LOG_HEALTH"] = filter_setting
        (self.home / "config.json").write_text("{}")
        result = subprocess.run(["bash", str(self.checkout / "wisp/runtime" / "serve.sh")],
                                env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 42)
        self.assertNotIn("--disable-access-log-for-endpoints", self.log.read_text())
        self.assertIn(other, result.stdout)
        self.assertIn("+0700", result.stdout.splitlines())
        self.assertIn(failure, result.stderr)
        return result, health

    def test_container_output_hides_only_successful_health_logs(self):
        result, health = self.run_serve_fixture(filter_setting="0")
        self.assertNotIn(health, result.stdout + result.stderr)

    def test_container_output_can_keep_raw_logs(self):
        for setting in (None, "1"):
            with self.subTest(setting=setting):
                result, health = self.run_serve_fixture(filter_setting=setting)
                self.assertIn(health, result.stdout)
                self.assertIn(health, result.stderr)

    def test_missing_filter_does_not_block_server(self):
        result, health = self.run_serve_fixture(filter_setting="0", missing_filter=True)
        self.assertIn("filter unavailable", result.stderr)
        self.assertIn(health, result.stdout)

    def test_container_logs_arrive_while_server_is_still_running(self):
        self.stub("vllm", """echo 'engine ready'
echo 'stderr ready' >&2
read -r done
""")
        (self.home / "config.json").write_text("{}")
        env = {**self.env, "MODEL_PATH": str(self.home), "WISP_LOG_HEALTH": "0",
               "SPECULATIVE_CONFIG": "off", "TARGET_QUANTIZATION_CONFIG": "off"}
        command = ["bash", str(self.checkout / "wisp/runtime" / "serve.sh")]
        with subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, bufsize=0) as server:
            try:
                self.assertIn(b"serve.sh: exec", server.stdout.readline())
                for stream, expected in ((server.stdout, b"engine ready"), (server.stderr, b"stderr ready")):
                    self.assertTrue(select.select([stream], [], [], 3)[0],
                                    f"{expected!r} was buffered while the server was live")
                    self.assertEqual(stream.readline().strip(), expected)
                self.assertIsNone(server.poll())
            finally:
                server.stdin.write(b"stop\n")
                server.stdin.close()
                server.wait(timeout=10)

    def test_log_viewer_preserves_compose_error(self):
        self.log_input.write_text("compose diagnostic\n")
        r = self.run_wisp("logs", LOG_EXIT="42")
        self.assertEqual(r.returncode, 42)
        self.assertIn("compose diagnostic", r.stdout)

    def run_start(self, *args, **env):
        return subprocess.run(["bash", str(self.start), *args],
                              env={**self.env, **env}, capture_output=True, text=True)

    def mock_draft_download(self):
        self.stub("hf", """printf '%s\\n' "$*" >> "$CALLS"
[[ "${DOWNLOAD_FAIL:-0}" == 0 ]] || exit 19
dir="${!#}"
mkdir -p "$dir"
printf '{}' > "$dir/config.json"
printf 'fixture' > "$dir/model.safetensors"
""")

    def test_fast_start_downloads_once_then_restarts_only_wisp(self):
        self.model()
        self.mock_draft_download()
        self.running_file.write_text("qwen4-35b-vllm-wisp\n")
        r = self.run_start()
        self.assertEqual(r.returncode, 0, r.stderr)
        log = self.log.read_text()
        self.assertIn("--revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7", log)
        self.assertLess(log.index("download"), log.index("stop vllm"))
        self.assertLess(log.index("stop vllm"), log.index("up -d --wait"))
        self.assertIn("|/models/Qwen4-35B-A3B-NVFP4-WispThai||Qwen4-35B-A3B-WispThai", log)
        self.assertIn("context=131072", log)
        self.log.unlink()
        r = self.run_start(WISP_CONTEXT="90000")
        self.assertEqual(r.returncode, 0, r.stderr)
        log = self.log.read_text()
        self.assertNotIn("download", log)
        self.assertNotIn("stop vllm", log)
        self.assertIn("context=90000", log)

    def test_fast_start_failed_download_does_not_stop(self):
        self.model()
        self.mock_draft_download()
        self.running_file.write_text("qwen4-35b-vllm-wisp\n")
        r = self.run_start(DOWNLOAD_FAIL="1")
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("stop vllm", self.log.read_text())
        self.assertEqual(self.running_file.read_text(), "qwen4-35b-vllm-wisp\n")

    def test_fast_start_blocks_other_servers_and_missing_model(self):
        self.mock_draft_download()
        r = self.run_start()
        self.assertIn("Missing target", r.stderr)
        self.model()
        r = self.run_start(RUNNING="qwen4-sglang")
        self.assertIn("Another Qwen4 server", r.stderr)
        self.assertFalse(self.log.exists())
