import argparse
import base64
from collections import deque
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import zmq


DEPLOYMENT_DIR = Path(__file__).resolve().parents[3] / "scripts/deployment"
sys.path.insert(0, str(DEPLOYMENT_DIR))

import t2_gr00t_token_adapter as token_adapter  # noqa: E402
import t2_motion_token_web as token_web  # noqa: E402


def camera_packet(stream, value):
    success, jpeg = cv2.imencode(".jpg", np.full((8, 8, 3), value, dtype=np.uint8))
    assert success
    frame = {
        "protocol": "booster.t2.data.v3",
        "kind": "camera",
        "stream": stream,
        "source_wall_ns": value,
        "jpeg_b64": base64.b64encode(jpeg).decode(),
    }
    return [b"t2.camera", json.dumps(frame).encode()]


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setattr(token_adapter.time, "time_ns", lambda: 1000)
    monkeypatch.setattr(token_adapter.time, "monotonic_ns", lambda: 2000)
    instance = object.__new__(token_adapter.Adapter)
    instance.args = argparse.Namespace(coalesce_camera_frames=True)
    instance.observation_contract = SimpleNamespace(video_delta_indices=(0,))
    instance.cameras = {stream: deque(maxlen=128) for stream in token_adapter.T2_VIDEO_KEYS}
    instance.states = deque()
    instance.hand_states = {"left": deque(), "right": deque()}
    instance.sub = MagicMock()
    return instance


def test_coalescing_decodes_once_per_camera_and_preserves_timestamps(adapter):
    packets = [camera_packet(stream, value) for value in (10, 20, 30) for stream in adapter.cameras]
    adapter.sub.recv_multipart.side_effect = [*packets, zmq.Again()]

    stats = adapter._receive()

    assert stats.packets == 9
    assert stats.camera_received == 9
    assert stats.camera_decoded == stats.camera_decode_attempts == 3
    assert stats.camera_skipped == 6
    assert not stats.budget_reached
    for history in adapter.cameras.values():
        assert len(history) == 1
        frame = history[-1]
        np.testing.assert_array_equal(frame.image, 30)
        assert frame.source_ns == 30
        assert frame.received_ns == 1000
        assert frame.received_monotonic_ns == 2000


def test_background_packets_keep_original_arrival_time(adapter):
    from t2_observation_receiver import ReceivedObservation

    topic, payload = camera_packet("ego_view", 20)
    item = ReceivedObservation(topic, json.loads(payload), 123, 456)
    adapter.receiver = SimpleNamespace(
        take=lambda limit: ([item], 2),
        active_endpoint="tcp://127.0.0.1:5568",
        pending_count=7,
    )
    stats = adapter._receive()
    assert stats.background_dropped == 2
    assert stats.background_pending == 7
    assert stats.input_endpoint == "tcp://127.0.0.1:5568"
    assert adapter.cameras["ego_view"][-1].received_ns == 123
    assert adapter.cameras["ego_view"][-1].received_monotonic_ns == 456
    adapter.sub.recv_multipart.assert_not_called()


@pytest.mark.parametrize("offset", [0, -1])
def test_history_contract_switches_receiver_to_full_stream(adapter, monkeypatch, offset):
    contract = SimpleNamespace(
        state_delta_indices=(offset, 0),
        video_delta_indices=(0,),
        video_keys=("ego_view",),
        language_delta_indices=(0,),
    )
    adapter.args.rtc_mode = "off"
    adapter.policy = MagicMock()
    adapter.receiver = MagicMock()
    adapter.web_state = None
    adapter.observation_contract = None
    adapter.observation_contract_error = None
    adapter.states.append("existing")
    monkeypatch.setattr(
        token_adapter, "resolve_t2_gr00t_observation_contract", lambda config: contract
    )
    assert adapter._ensure_observation_contract() is (offset == 0)
    if offset:
        adapter.receiver.require_history.assert_called_once()
        assert not adapter.states
    else:
        adapter.receiver.require_history.assert_not_called()
        assert adapter.states


@pytest.mark.parametrize("mode", ["disabled", "history", "unknown", "without_video"])
def test_decode_all_is_preserved_when_coalescing_is_unsafe_or_disabled(adapter, mode):
    if mode == "disabled":
        adapter.args.coalesce_camera_frames = False
    elif mode == "history":
        adapter.observation_contract.video_delta_indices = (-20, 0)
    elif mode == "without_video":
        adapter.observation_contract.video_delta_indices = ()
    else:
        adapter.observation_contract = None
    adapter.sub.recv_multipart.side_effect = [
        camera_packet("ego_view", 10),
        camera_packet("ego_view", 20),
        zmq.Again(),
    ]

    stats = adapter._receive()

    assert stats.camera_decoded == stats.camera_decode_attempts == 2
    assert stats.camera_skipped == 0
    assert [frame.source_ns for frame in adapter.cameras["ego_view"]] == [10, 20]


def test_invalid_latest_jpeg_falls_back_to_latest_valid_queued_frame(adapter, capsys):
    malformed = json.loads(camera_packet("ego_view", 30)[-1])
    malformed["jpeg_b64"] = "not base64!"
    adapter.sub.recv_multipart.side_effect = [
        camera_packet("ego_view", 10),
        camera_packet("ego_view", 20),
        [b"t2.camera", json.dumps(malformed).encode()],
        zmq.Again(),
    ]

    stats = adapter._receive()

    assert stats.camera_decode_attempts == 2
    assert stats.camera_decoded == 1
    assert stats.camera_skipped == 1
    assert adapter.cameras["ego_view"][-1].source_ns == 20
    assert "dropped observation" in capsys.readouterr().out


def test_invalid_jpeg_does_not_refresh_previous_frame_freshness(adapter):
    previous = token_adapter.CameraFrame(np.zeros((8, 8, 3), np.uint8), 1, 2, 3)
    adapter.cameras["ego_view"].append(previous)
    malformed = json.loads(camera_packet("ego_view", 30)[-1])
    malformed["jpeg_b64"] = ""
    adapter.sub.recv_multipart.side_effect = [
        [b"t2.camera", json.dumps(malformed).encode()],
        zmq.Again(),
    ]

    stats = adapter._receive()

    assert stats.camera_decoded == 0
    assert adapter.cameras["ego_view"][-1] is previous


def test_receive_budget_prevents_continuous_publisher_starving_inference(adapter, monkeypatch):
    monkeypatch.setattr(token_adapter, "MAX_RECEIVE_PACKETS", 4)
    adapter.sub.recv_multipart.side_effect = lambda **kwargs: camera_packet("ego_view", 10)

    stats = adapter._receive()

    assert adapter.sub.recv_multipart.call_count == 4
    assert stats.budget_reached
    assert stats.camera_decoded == 1
    assert stats.camera_skipped == 3


def test_camera_coalescing_keeps_state_and_hand_packets(adapter):
    state = {
        "protocol": "booster.t2.data.v3",
        "kind": "state",
        "seq": 1,
        "received_monotonic_ns": 20,
        "observation_session_id": "session",
        "source_wall_ns": 20,
        "joint_pos_control": [0] * 31,
        "joint_vel_control": [0] * 31,
        "rpy": [0] * 3,
        "gyro": [0] * 3,
    }
    hand = {
        "protocol": "booster.t2.data.v3",
        "kind": "hand_state",
        "seq": 1,
        "side": "left",
        "source_wall_ns": 20,
        "position": [0] * 6,
        "joint_names": list(token_adapter.HAND_JOINT_NAMES["left"]),
        "velocity": [0] * 6,
        "effort": [0] * 6,
    }
    adapter.initial_yaw_inverse = None
    adapter._retired_observation_sessions = deque(maxlen=16)
    adapter.sub.recv_multipart.side_effect = [
        camera_packet("ego_view", 10),
        [b"t2.state", json.dumps(state).encode()],
        [b"t2.feedback.hand", json.dumps(hand).encode()],
        camera_packet("ego_view", 20),
        zmq.Again(),
    ]

    stats = adapter._receive()

    assert stats.camera_decoded == 1
    assert adapter.states[-1].seq == 1
    assert adapter.hand_states["left"][-1].seq == 1
    assert stats.state_received == stats.hand_received == 1


def test_session_restart_discards_pending_cameras_from_old_session(adapter):
    adapter.states.append(token_adapter.StateFrame(100, 1, 1, np.zeros(71), 1, 10, "old"))
    adapter.initial_yaw_inverse = np.array([1.0, 0.0, 0.0, 0.0])
    adapter._retired_observation_sessions = deque(maxlen=16)
    adapter.rtc_previous_normalized_action = np.ones((1, 40, 2))
    adapter.rtc_previous_source_ns = 10
    adapter.rtc_delays_ns = deque([1])
    state = {
        "protocol": "booster.t2.data.v3",
        "kind": "state",
        "seq": 1,
        "received_monotonic_ns": 20,
        "observation_session_id": "new",
        "source_wall_ns": 20,
        "joint_pos_control": [0] * 31,
        "joint_vel_control": [0] * 31,
        "rpy": [0] * 3,
        "gyro": [0] * 3,
    }
    adapter.sub.recv_multipart.side_effect = [
        camera_packet("ego_view", 10),
        [b"t2.state", json.dumps(state).encode()],
        camera_packet("wrist_left", 20),
        zmq.Again(),
    ]

    stats = adapter._receive()

    assert stats.camera_decoded == 1
    assert stats.camera_skipped == 1
    assert not adapter.cameras["ego_view"]
    assert adapter.cameras["wrist_left"][-1].source_ns == 20
    assert adapter.rtc_previous_normalized_action is None


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "-inf"])
def test_timing_log_interval_is_validated_before_connecting(monkeypatch, value):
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
            f"--timing-log-interval-s={value}",
        ],
    )

    with pytest.raises(SystemExit) as error:
        token_adapter.main()

    assert error.value.code == 2
    constructor.assert_not_called()


def test_cli_can_disable_coalescing_and_timing_logs(monkeypatch):
    constructor = MagicMock()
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
            "--no-coalesce-camera-frames",
            "--timing-log-interval-s=0",
        ],
    )

    token_adapter.main()

    args = constructor.call_args.args[0]
    assert args.coalesce_camera_frames is False
    assert args.timing_log_interval_s == 0


def test_dashboard_exposes_stage_timings_without_mutable_aliases(monkeypatch):
    monkeypatch.setattr(token_web.zmq, "Context", MagicMock())
    monkeypatch.setattr(token_web.threading, "Thread", MagicMock())
    state = token_web.T2MotionTokenWebState("tcp://robot:5560", action_horizon=40)
    assert state.status_snapshot()["inference"]["timing_ms"] == {}
    assert state.status_snapshot()["inference"]["input_stats"] == {}
    timings = {"rpc": 180.0, "receive": 20.0, "cycle": 200.0}
    stats = {"camera_received": 9, "camera_decoded": 3, "camera_skipped": 6}

    state.record_vla_inference(180.0, "training-time", timing_ms=timings, input_stats=stats)
    timings["rpc"] = 0.0
    stats["camera_decoded"] = 0
    snapshot = state.status_snapshot()["inference"]

    assert snapshot["latency_ms"] == 180.0
    assert snapshot["rtc_mode"] == "training-time"
    assert snapshot["timing_ms"]["rpc"] == 180.0
    assert snapshot["input_stats"]["camera_decoded"] == 3
    snapshot["timing_ms"]["rpc"] = 1.0
    snapshot["input_stats"]["camera_decoded"] = 1
    assert state.status_snapshot()["inference"]["timing_ms"]["rpc"] == 180.0
    assert state.status_snapshot()["inference"]["input_stats"]["camera_decoded"] == 3

    state.record_vla_inference(200.0, "off")
    assert state.status_snapshot()["inference"]["timing_ms"] == {}
    state.close()
