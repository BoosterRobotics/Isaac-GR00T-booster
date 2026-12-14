"""Launcher integration checks with fake tmux and no GPU or robot processes."""

from http.client import HTTPConnection
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


LAUNCHER = Path(__file__).resolve().parents[3] / "scripts/deployment/start_t2_motion_token.sh"
sys.path.insert(0, str(LAUNCHER.parent))

T2MotionTokenWebServer = importlib.import_module("t2_motion_token_web").T2MotionTokenWebServer


class DeploymentConflict(ValueError):
    pass


class LightweightDashboardTests(unittest.TestCase):
    def setUp(self):
        self.controls = SimpleNamespace(
            page=Mock(
                side_effect=lambda page: page.replace(
                    "</aside>", '<section id="deployment-controls"></section></aside>', 1
                )
            ),
            snapshot=Mock(return_value={"phase": "waiting_robot"}),
            javascript=Mock(return_value=b"function installDeploymentControls() {}"),
            request=Mock(return_value={"phase": "starting"}),
            conflict_error=DeploymentConflict,
        )
        self.server = T2MotionTokenWebServer(
            bind="127.0.0.1",
            port=0,
            title="VLA only",
            state=SimpleNamespace(status_snapshot=lambda: {"token": {"age_ms": None}}),
            prompt_control=SimpleNamespace(snapshot=lambda: {"requested": "fold cloth"}),
            deployment_controls=self.controls,
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close)

    def close(self):
        self.server.httpd.shutdown()
        self.thread.join(timeout=3)

    def request(self, path, body=None, origin=None):
        connection = HTTPConnection("127.0.0.1", self.server.httpd.server_port, timeout=3)
        headers = {"Content-Type": "application/json"}
        if origin:
            headers["Origin"] = origin
        try:
            connection.request(
                "GET" if body is None else "POST",
                path,
                body=None if body is None else json.dumps(body),
                headers=headers,
            )
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def test_same_page_serves_selection_controls_status_and_script_without_launching(self):
        self.assertIn(b'id="deployment-controls"', self.request("/")[1])
        self.assertEqual(json.loads(self.request("/api/deployment")[1]), {"phase": "waiting_robot"})
        self.assertIn(b"installDeploymentControls", self.request("/deployment.js")[1])
        self.assertEqual(self.request("/api/prompt")[0], 200)
        self.controls.request.assert_not_called()

    def test_robot_registration_and_launch_are_served_on_existing_http_port(self):
        self.assertEqual(self.request("/api/deployment/robot", {"action": "register"})[0], 200)
        self.controls.request.assert_called_with("/api/deployment/robot", {"action": "register"})
        self.assertEqual(self.request("/api/deployment/launch", {"model": "1016"})[0], 202)
        self.controls.request.assert_called_with("/api/deployment/launch", {"model": "1016"})

    def test_cross_origin_and_non_object_json_are_rejected_without_launch(self):
        self.assertEqual(
            self.request("/api/deployment/launch", {"model": "1016"}, "http://attacker")[0], 403
        )
        self.assertEqual(self.request("/api/deployment/launch", ["1016"])[0], 400)
        self.controls.request.assert_not_called()

    def test_conflicts_and_invalid_models_are_reported_without_crashing_server(self):
        self.controls.request.side_effect = DeploymentConflict("already running")
        self.assertEqual(self.request("/api/deployment/launch", {"model": "1016"})[0], 409)
        self.controls.request.side_effect = ValueError("invalid model")
        self.assertEqual(self.request("/api/deployment/launch", {"model": "unknown"})[0], 400)


class ConsoleLauncherTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        launcher = self.root / "gr00t/scripts/deployment/start_t2_motion_token.sh"
        launcher.parent.mkdir(parents=True)
        self.hardware = self.root / "hardware"
        self.hardware.mkdir()
        self.sys_hardware = self.root / "sys-hardware"
        self.sys_hardware.mkdir()
        launcher.write_text(
            LAUNCHER.read_text()
            .replace("/proc/device-tree", str(self.hardware))
            .replace("/sys/firmware/devicetree/base", str(self.sys_hardware))
        )
        self.launcher = launcher
        self.teleop = self.root / "booster_whole_body_teleoperation"
        hook = self.teleop / "scripts/data_collection/ensure_vla_console.py"
        hook.parent.mkdir(parents=True)
        hook.touch()
        controls = self.teleop / "booster_deploy/data_collection/deployment_controls.py"
        controls.parent.mkdir(parents=True)
        controls.touch()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.write_executable(
            self.bin / "nvidia-smi",
            """
import os
print(os.environ.get('MOCK_GPU_NAME', 'NVIDIA RTX 5090'))
""",
        )
        self.log = self.root / "calls.jsonl"
        model = self.root / "model"
        model.mkdir()
        for filename in ("config.json", "processor_config.json", "model.safetensors"):
            (model / filename).write_text("{}")
        self.write_executable(
            self.bin / "tmux",
            """
import json, os, sys
with open(os.environ['CALL_LOG'], 'a') as output:
    output.write(json.dumps({'tmux': sys.argv[1:]}) + '\\n')
if sys.argv[1] == 'has-session':
    target = sys.argv[-1]
    exists = target == '=t2-motion-token' and os.environ.get('POLICY_EXISTS') == '1'
    sys.exit(0 if exists else 1)
""",
        )
        self.write_executable(
            self.teleop / ".venv_data_collection/bin/python",
            """
import json, os, sys
names = ('ROBOT_IP', 'TASK_PROMPT', 'T2_VLA_MONITOR_URL', 'T2_ROBOT_OBS_PORT', 'T2_MODEL_SELECTION')
with open(os.environ['CALL_LOG'], 'a') as output:
    output.write(json.dumps({'console': sys.argv[1:], 'env': {name: os.environ.get(name) for name in names}}) + '\\n')
sys.exit(int(os.environ.get('CONSOLE_EXIT', '0')))
""",
        )
        self.env = {
            name: value
            for name, value in os.environ.items()
            if not name.startswith(("T2_", "BOOSTER_"))
        }
        self.env.update(
            PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
            CALL_LOG=str(self.log),
            T2_GR00T_MODEL=str(model),
            T2_TMUX_ATTACH="0",
        )

    def write_executable(self, filename, source):
        filename.parent.mkdir(parents=True, exist_ok=True)
        filename.write_text(f"#!{sys.executable}\n" + source)
        filename.chmod(0o755)

    def launch(self, **overrides):
        result = subprocess.run(
            ["bash", str(self.launcher), "192.0.2.2", "fold 'cloth'; safely"],
            env=dict(self.env, **overrides),
            capture_output=True,
            text=True,
            timeout=10,
        )
        calls = (
            [json.loads(line) for line in self.log.read_text().splitlines()]
            if self.log.exists()
            else []
        )
        return result, calls

    def test_original_entry_starts_console_before_policy_and_forwards_configuration(self):
        result, calls = self.launch(
            T2_VLA_WEB_PORT="9001", T2_ROBOT_OBS_PORT="6000", T2_MODEL_SELECTION="off"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("console", calls[0])
        self.assertEqual(
            calls[0]["env"],
            {
                "ROBOT_IP": "192.0.2.2",
                "TASK_PROMPT": "fold 'cloth'; safely",
                "T2_VLA_MONITOR_URL": "http://127.0.0.1:9001",
                "T2_ROBOT_OBS_PORT": "6000",
                "T2_MODEL_SELECTION": "off",
            },
        )
        self.assertEqual(calls[0]["console"][-2:], ["--session", "t2-motion-token-console"])
        self.assertEqual(calls[1]["tmux"], ["has-session", "-t", "=t2-motion-token"])
        self.assertTrue(any(call.get("tmux", [None])[0] == "new-session" for call in calls))
        self.assertIn("http://<server-ip>:8090", result.stdout)
        self.assertIn("internal adapter API", result.stdout)

    def test_console_failure_prevents_starting_or_attaching_policy(self):
        result, calls = self.launch(CONSOLE_EXIT="7")
        self.assertEqual(result.returncode, 7)
        self.assertEqual(len(calls), 1)
        self.assertIn("console", calls[0])

    def test_existing_policy_checks_console_without_restarting_inference(self):
        result, calls = self.launch(POLICY_EXISTS="1")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(len(calls), 2)
        self.assertIn("console", calls[0])
        self.assertIn("already exists", result.stderr)

    def test_disabled_api_is_forwarded_as_off(self):
        result, calls = self.launch(T2_VLA_WEB_MONITOR="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls[0]["env"]["T2_VLA_MONITOR_URL"], "off")

    def test_thor_model_auto_disables_exporter_without_collector_environment(self):
        (self.hardware / "model").write_bytes(b"NVIDIA Jetson AGX Thor Developer Kit\0")
        shutil.rmtree(self.teleop / ".venv_data_collection")
        result, calls = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any("console" in call for call in calls))
        self.assertIn("platform: thor; exporter=0", result.stdout)
        self.assertIn("no exporter or collector environment required", result.stdout)
        self.assertIn("http://<server-ip>:8090", result.stdout)
        adapter = next(
            call["tmux"][-1] for call in calls if call.get("tmux", [None])[0] == "split-window"
        )
        self.assertIn("--web-port 8090", adapter)
        self.assertIn("--web-bind 0.0.0.0", adapter)
        self.assertTrue(
            any(
                call.get("tmux", [None])[0] == "set-environment"
                and call["tmux"][-2] == "T2_VLA_MODEL_SELECTION_ROOT"
                and call["tmux"][-1] == str(self.teleop)
                for call in calls
            )
        )

    def test_thor_compatible_detected_even_with_custom_robot_model(self):
        (self.hardware / "model").write_bytes(b"Booster T2\0")
        (self.hardware / "compatible").write_bytes(b"nvidia,p3834-0008\0nvidia,tegra264\0")
        result, calls = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any("console" in call for call in calls))

    def test_sysfs_device_tree_is_used_when_proc_device_tree_is_missing(self):
        (self.sys_hardware / "compatible").write_bytes(b"nvidia,tegra264\0")
        result, calls = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any("console" in call for call in calls))

    def test_gpu_name_fallback_detects_thor_without_device_tree(self):
        result, calls = self.launch(MOCK_GPU_NAME="NVIDIA Thor")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any("console" in call for call in calls))

    def test_other_jetson_is_not_mistaken_for_thor(self):
        (self.hardware / "model").write_bytes(b"NVIDIA Jetson AGX Orin\0")
        (self.hardware / "compatible").write_bytes(b"nvidia,tegra234\0")
        result, calls = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("console", calls[0])
        self.assertIn("platform: host; exporter=1", result.stdout)

    def test_explicit_recording_overrides_thor_detection(self):
        (self.hardware / "model").write_bytes(b"NVIDIA Jetson AGX Thor\0")
        result, calls = self.launch(T2_VLA_RECORD="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("console", calls[0])
        self.assertIn("platform: thor; exporter=1", result.stdout)

    def test_explicit_recording_on_thor_requires_collector_environment(self):
        (self.hardware / "model").write_bytes(b"NVIDIA Jetson AGX Thor\0")
        shutil.rmtree(self.teleop / ".venv_data_collection")
        result, calls = self.launch(T2_VLA_RECORD="1")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Missing collector environment", result.stderr)
        self.assertEqual(calls, [])

    def test_explicit_off_on_host_does_not_check_collector_environment(self):
        shutil.rmtree(self.teleop / ".venv_data_collection")
        result, calls = self.launch(T2_VLA_RECORD="0", BOOSTER_DATA_ENV="/nonexistent")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any("console" in call for call in calls))

    def test_no_web_explicit_model_deployment_needs_no_teleop_repo(self):
        shutil.rmtree(self.teleop)
        result, calls = self.launch(
            T2_VLA_RECORD="0", T2_MODEL_SELECTION="off", T2_VLA_WEB_MONITOR="0"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any("console" in call for call in calls))

    def test_invalid_recording_setting_fails_before_starting_services(self):
        result, calls = self.launch(T2_VLA_RECORD="sometimes")
        self.assertEqual(result.returncode, 2)
        self.assertIn("auto, 0, or 1", result.stderr)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
