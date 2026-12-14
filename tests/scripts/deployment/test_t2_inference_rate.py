import argparse
from collections import deque
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest


DEPLOYMENT_DIR = Path(__file__).resolve().parents[3] / "scripts/deployment"
sys.path.insert(0, str(DEPLOYMENT_DIR))

import t2_gr00t_token_adapter as token_adapter  # noqa: E402


@pytest.mark.parametrize(
    "arguments, expected",
    [([], 0.0), (["--inference-hz", "0"], 0.0), (["--inference-hz", "5"], 5.0)],
)
def test_cli_defaults_to_uncapped_and_keeps_explicit_caps(monkeypatch, arguments, expected):
    adapter = MagicMock()
    constructor = MagicMock(return_value=adapter)
    monkeypatch.setattr(token_adapter, "Adapter", constructor)
    monkeypatch.setattr(token_adapter.signal, "signal", lambda *args: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "adapter",
            "--robot-connect",
            "tcp://robot:5560",
            "--control-connect",
            "tcp://robot:5565",
            "--prompt",
            "test",
            *arguments,
        ],
    )
    token_adapter.main()
    assert constructor.call_args.args[0].inference_hz == expected
    assert constructor.call_args.args[0].coalesce_camera_frames is True
    assert constructor.call_args.args[0].timing_log_interval_s == 5.0
    adapter.run.assert_called_once()


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "-inf"])
def test_cli_rejects_invalid_rates_before_connecting(monkeypatch, value):
    constructor = MagicMock()
    monkeypatch.setattr(token_adapter, "Adapter", constructor)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "adapter",
            "--robot-connect",
            "tcp://robot:5560",
            "--control-connect",
            "tcp://robot:5565",
            "--prompt",
            "test",
            f"--inference-hz={value}",
        ],
    )
    with pytest.raises(SystemExit) as error:
        token_adapter.main()
    assert error.value.code == 2
    constructor.assert_not_called()


@pytest.mark.parametrize("rate", [0.0, 3.0])
@pytest.mark.parametrize("initial_wait", ["none", "paused", "missing_observation"])
@pytest.mark.parametrize("receive_delay_s", [0.0, 0.03])
@pytest.mark.parametrize(
    "timing_interval_s, expected_samples",
    [(0.0, [False] * 3), (0.1, [True, False, True]), (5.0, [True, False, False])],
)
def test_run_loop_uncaps_inference_without_busy_waiting_when_idle(
    monkeypatch, rate, initial_wait, receive_delay_s, timing_interval_s, expected_samples, capsys
):
    if rate > 0 and timing_interval_s == 0.1:
        expected_samples = [True] * 3
    adapter = object.__new__(token_adapter.Adapter)
    adapter.args = argparse.Namespace(
        inference_hz=rate,
        rtc_mode="off",
        prompt="test",
        token_topic="t2.motion_token",
        timing_log_interval_s=timing_interval_s,
    )
    adapter.stop = False
    adapter.paused = False
    adapter.revision = 0
    adapter.web_server = None
    adapter.web_state = MagicMock()
    adapter.robot_control = None
    adapter.prompt_control = None
    adapter.hand_override = None
    adapter.states = deque(
        [SimpleNamespace(seq=1, observation_session_id="test", source_monotonic_ns=0)]
    )
    adapter.sub = MagicMock()
    adapter.control = MagicMock()
    adapter.pub = MagicMock()
    adapter.context = MagicMock()
    clock = SimpleNamespace(now=0.0, iteration=0)
    timeouts = []
    starts = []
    timing_samples = []

    def poll(timeout):
        timeouts.append(timeout)
        clock.now += timeout / 1000
        clock.iteration += 1
        assert clock.iteration < 100

    poller = MagicMock()
    poller.poll.side_effect = poll
    monkeypatch.setattr(token_adapter.zmq, "Poller", lambda: poller)
    monkeypatch.setattr(token_adapter.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(token_adapter.time, "monotonic_ns", lambda: int(clock.now * 1e9))

    def receive_control():
        adapter.paused = initial_wait == "paused" and clock.iteration == 1

    def observation():
        if initial_wait == "missing_observation" and clock.iteration == 1:
            return None
        return {}, 1, 0

    def infer(*args, **kwargs):
        starts.append(clock.now)
        timing_samples.append(kwargs["options"]["return_timing"])
        clock.now += 0.18
        if len(starts) == 3:
            adapter.stop = True
        info = {
            "timing_ms": {
                "preprocess": 20.0,
                "model_and_transfer": 150.0,
                "decode": 1.0,
                "total": 171.0,
            }
        }
        return {}, info if timing_samples[-1] else {}

    def receive():
        clock.now += receive_delay_s
        return token_adapter.ReceiveStats(
            packets=9,
            camera_received=9,
            camera_decoded=3,
            camera_decode_attempts=3,
            camera_skipped=6,
            camera_decode_ms=receive_delay_s * 500,
        )

    adapter._receive = receive
    adapter._receive_control = receive_control
    adapter._observation = observation
    adapter._rtc_options = lambda source: {}
    adapter.policy = MagicMock()
    adapter.policy.get_action.side_effect = infer
    chunks = np.zeros((1, 40, 64)), np.zeros((1, 40, 6)), np.zeros((1, 40, 6))
    monkeypatch.setattr(token_adapter, "_action_chunk", lambda action: chunks)
    monkeypatch.setattr(token_adapter, "_reference_chunk", lambda action: None)
    monkeypatch.setattr(token_adapter, "encode_token", lambda **kwargs: b"token")

    adapter.run()

    assert len(starts) == 3
    assert timing_samples == expected_samples
    if rate == 0:
        assert np.diff(starts) == pytest.approx([0.18 + receive_delay_s] * 2)
        assert timeouts[-2:] == [0, 0]
    else:
        assert all(interval >= 1 / rate for interval in np.diff(starts))
    if initial_wait != "none":
        assert timeouts[:2] == [20, 20]
    adapter.pub.send_multipart.assert_called()
    recorded = adapter.web_state.record_vla_inference.call_args.kwargs
    timing = recorded["timing_ms"]
    assert timing["rpc"] == pytest.approx(180.0)
    if expected_samples[-1]:
        assert timing["policy_preprocess"] == 20.0
        assert timing["policy_model_and_transfer"] == 150.0
    else:
        assert not any(stage.startswith("policy_") for stage in timing)
    assert timing["receive"] == pytest.approx(receive_delay_s * 1000)
    assert timing["camera_decode"] == pytest.approx(receive_delay_s * 500)
    assert timing["cycle"] == pytest.approx(
        sum(timing[stage] for stage in ("poll", "receive", "observation", "rpc", "publish"))
    )
    assert timing["interval"] == pytest.approx((starts[-1] - starts[-2]) * 1000)
    assert recorded["latency_ms"] == timing["rpc"]
    assert recorded["input_stats"]["camera_decoded"] == 3
    assert capsys.readouterr().out.count("timing_ms") == sum(expected_samples)
    adapter.policy.close.assert_called_once()


@pytest.mark.parametrize("rate, expected", [(None, "0"), ("0", "0"), ("5", "5")])
@pytest.mark.parametrize("coalesce", [None, "0", "1"])
def test_launcher_defaults_to_uncapped_and_forwards_override(tmp_path, rate, expected, coalesce):
    model = tmp_path / "checkpoint"
    model.mkdir()
    for filename in ("config.json", "processor_config.json", "model.safetensors"):
        (model / filename).write_text("test")
    mock_bin = tmp_path / "bin"
    mock_bin.mkdir()
    call_log = tmp_path / "tmux-calls"
    tmux = mock_bin / "tmux"
    tmux.write_text("""#!/bin/bash
printf '%s\\n' "$*" >> "$CALL_LOG"
if [[ "$1" == has-session ]]; then
    exit 1
fi
""")
    tmux.chmod(0o755)
    teleop = tmp_path / "teleop"
    console_hook = teleop / "scripts/data_collection/ensure_vla_console.py"
    console_hook.parent.mkdir(parents=True)
    console_hook.touch()
    console_python = teleop / ".venv_data_collection/bin/python"
    console_python.parent.mkdir(parents=True)
    console_python.symlink_to("/bin/true")
    environment = {key: value for key, value in os.environ.items() if not key.startswith("T2_")}
    environment.update(
        PATH=f"{mock_bin}:{os.environ['PATH']}",
        CALL_LOG=str(call_log),
        T2_GR00T_MODEL=str(model),
        T2_GR00T_PYTHON="/bin/true",
        T2_TMUX_ATTACH="0",
        T2_TELEOP_ROOT=str(teleop),
        BOOSTER_DATA_ENV=str(teleop / ".venv_data_collection"),
    )
    if rate is not None:
        environment["T2_GR00T_INFERENCE_HZ"] = rate
    if coalesce is not None:
        environment["T2_GR00T_COALESCE_CAMERA_FRAMES"] = coalesce
        environment["T2_GR00T_TIMING_LOG_INTERVAL_S"] = "2.5"
        environment["T2_GR00T_TRT_EXECUTION_PROFILE"] = "baseline"
        environment["T2_GR00T_TRT_VIT_PRECISION"] = "fp32"
        environment["T2_GR00T_CPU_THREADS"] = "4"
        environment["T2_GR00T_TRT_LLM_CUDA_GRAPH"] = coalesce
    result = subprocess.run(
        ["bash", str(DEPLOYMENT_DIR / "start_t2_motion_token.sh"), "127.0.0.1", "test"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert f"--inference-hz {expected} --rtc-mode" in call_log.read_text()
    assert ("--no-coalesce-camera-frames" in call_log.read_text()) is (coalesce == "0")
    assert f"--timing-log-interval-s {'5' if coalesce is None else '2.5'}" in call_log.read_text()
    assert (
        f"--trt-execution-profile {'auto' if coalesce is None else 'baseline'}"
        in call_log.read_text()
    )
    assert f"--trt-vit-precision {'bf16' if coalesce is None else 'fp32'}" in call_log.read_text()
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        assert f"{variable}={'8' if coalesce is None else '4'}" in call_log.read_text()
    assert f"GROOT_TRT_LLM_CUDA_GRAPH={coalesce or '0'}" in call_log.read_text()
